#include "ggml-metal-ops.h"

#ifdef TOSH_ENABLE_DYNAMIC_MOE
#include "tosh-dmoe.h"
#endif

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-metal-impl.h"
#include "ggml-metal-common.h"
#include "ggml-metal-device.h"
#include "ggml-metal-fusion.h"
#include "ggml-metal-tuning.h"

#include <mutex>
#include <cassert>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <cmath>
#include <unordered_map>
#include <unordered_set>
#include <string>

// threadgroups needed to fill the GPU
// TODO: dedup
static constexpr int64_t GGML_METAL_MIN_THREADGROUPS = 128;

static ggml_metal_buffer_id ggml_metal_get_buffer_id(const ggml_tensor * t) {
    if (!t) {
        return { nullptr, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t) buffer->context;

    return ggml_metal_buffer_get_id(ctx, t);
}

static ggml_metal_buffer_id ggml_metal_get_host_buffer_id(
        ggml_metal_device_t dev, const ggml_tensor * t) {
    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    // The canonical CPU buffer type intentionally has no device pointer in ggml. Detect the
    // property we actually need instead: whether the storage is host-addressable.
    if (!ggml_backend_buffer_is_host(buffer)) {
        return ggml_metal_get_buffer_id(t);
    }

    // Wrap the whole CPU allocation once. The expert tensors are slices of this allocation;
    // mapping them independently duplicates address ranges and eventually exhausts Metal's
    // resource table on large models.
    void * const base = ggml_backend_buffer_get_base(buffer);
    const size_t size = ggml_backend_buffer_get_size(buffer);
    const size_t off  = (const char *) t->data - (const char *) base;

    size_t offs = 0;
    void * metal = ggml_metal_device_wrap_host(dev, base, size, &offs);
    if (metal == nullptr) {
        // A driver can reject a single allocation larger than maxBufferLength. Keep a bounded
        // compatibility fallback for smaller tensors; never mistake this for a VRAM budget.
        metal = ggml_metal_device_wrap_host(dev, t->data, ggml_nbytes(t), &offs);
        GGML_ASSERT(metal != nullptr && "failed to wrap the Dynamic MoE CPU bank for Metal");
        return { metal, offs };
    }

    return { metal, offs + off };
}

struct ggml_metal_op {
    ggml_metal_op(
        ggml_metal_device_t dev,
        ggml_metal_cmd_buf_t cmd_buf,
        ggml_cgraph * gf,
        ggml_metal_fusion_info * finfo,
        int  idx_start,
        int  idx_end,
        bool use_concurrency,
        bool use_capture,
        int  debug_graph) {
        this->dev             = dev;
        this->lib             = ggml_metal_device_get_library(dev);
        this->cmd_buf         = cmd_buf;
        this->enc             = ggml_metal_encoder_init(cmd_buf, use_concurrency);
        this->mem_ranges      = ggml_mem_ranges_init(debug_graph);
        this->finfo           = finfo;
        this->idx_start       = idx_start;
        this->idx_end         = idx_end;
        this->use_concurrency = use_concurrency;
        this->use_capture     = use_capture;
        this->debug_graph     = debug_graph;
        this->gf              = gf;

        idxs.reserve(gf->n_nodes);

        // filter empty nodes
        // TODO: this can be removed when the allocator starts filtering them earlier
        //       https://github.com/ggml-org/llama.cpp/pull/16130#issuecomment-3327905830
        for (int i = idx_start; i < idx_end; i++) {
            if (!ggml_op_is_empty(gf->nodes[i]->op) && !ggml_is_empty(gf->nodes[i])) {
                idxs.push_back(i);
            }
        }
    }

    ~ggml_metal_op() {
        if (this->enc) {
            ggml_metal_encoder_end_encoding(this->enc);
            ggml_metal_encoder_free(this->enc);
        }
        ggml_mem_ranges_free(this->mem_ranges);
    }

    int n_nodes() const {
        return idxs.size();
    }

    ggml_tensor * node(int i) const {
        assert(i >= 0 && i < (int) idxs.size());
        return ggml_graph_node(gf, idxs[i]);
    }

    const ggml_cgraph * graph() const {
        return gf;
    }

    int graph_index(int i) const {
        return idxs[i];
    }

    bool has_n_uses(int i, int n) const {
        assert(i >= 0 && i < (int) idxs.size());
        return ggml_node_has_n_uses(gf, idxs[i], n);
    }

    // fixed op sequence starting at i0, for the fusions that are not in the table
    bool can_fuse(int i0, const ggml_op * ops, int n_ops) const {
        assert(use_fusion());
        assert(i0 >= 0 && i0 < n_nodes());

        if (i0 + n_ops > n_nodes()) {
            return false;
        }

        if (!ggml_can_fuse_ext(gf, idxs.data() + i0, ops, n_ops)) {
            return false;
        }

        // do not swallow a residual add or hc_post that holds an armed peer partial
        for (int j = 0; j < n_ops; ++j) {
            const ggml_tensor * nd = node(i0 + j);
            if (nd->op == GGML_OP_ADD &&
                (ggml_metal_fb_residual_armed(dev, nd->src[0]) || ggml_metal_fb_residual_armed(dev, nd->src[1]))) {
                return false;
            }
            if (nd->op == GGML_OP_DSV4_HC_POST && ggml_metal_fb_residual_armed(dev, nd->src[0])) {
                return false;
            }
        }

        return true;
    }

    // consult the fusion table for the longest pattern starting at i0
    // returns the matching pattern (nullptr if no fusion) and sets *n_out to the number of nodes
    const ggml_metal_fusion * can_fuse(int i0, enum ggml_metal_fusion_mode mode, int * n_out) const {
        assert(use_fusion());
        assert(i0 >= 0 && i0 < n_nodes());

        const ggml_metal_fusion * fusion = ggml_metal_fusion_next(gf, idxs.data(), (int) idxs.size(), i0, mode, n_out);
        if (fusion != nullptr) {
            const enum ggml_metal_fusion_id fid = ggml_metal_fusion_get_id(fusion);
            for (int j = 0; j < *n_out; ++j) {
                const ggml_tensor * nd = node(i0 + j);
                if (nd->op == GGML_OP_ADD &&
                    (ggml_metal_fb_residual_armed(dev, nd->src[0]) || ggml_metal_fb_residual_armed(dev, nd->src[1]))) {
                    *n_out = 1;
                    return nullptr;
                }
                if (nd->op == GGML_OP_DSV4_HC_POST &&
                    fid != GGML_METAL_FUSION_SIG_SCALE_HC_POST &&
                    fid != GGML_METAL_FUSION_HC_POST_NORM_MUL &&
                    ggml_metal_fb_residual_armed(dev, nd->src[0])) {
                    *n_out = 1;
                    return nullptr;
                }
            }
        }

        return fusion;
    }

    // whether to attempt fusion; the toggle lives in the shared fusion debugging context owned
    // by the device (initialized from GGML_METAL_FUSION_DISABLE, overridable by the test)
    bool use_fusion() const {
        return ggml_metal_fusion_info_enabled(finfo);
    }

    // record that a fusion fired, indexed by the matching table entry
    void count_fusions(const ggml_metal_fusion * fusion) const {
        ggml_metal_fusion_info_count_fusion(finfo, fusion);
    }

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;
    ggml_metal_cmd_buf_t cmd_buf;
    ggml_metal_encoder_t enc;
    ggml_mem_ranges_t    mem_ranges;

    // shared fusion debugging context
    ggml_metal_fusion_info * finfo;

    bool use_concurrency;
    bool use_capture;

    int debug_graph;

    struct moe_bmap_cache {
        bool     valid          = false;
        bool     map_valid      = false;
        bool     read_in_flight = false;
        void *   ids_metal      = nullptr;
        size_t   ids_offs       = 0;
        size_t   ids_size       = 0;
        int32_t  ne02           = 0;
        int32_t  ne20           = 0;
        int32_t  ne21           = 0;
        uint64_t nb21           = 0;
        int32_t  emit_tail      = 0;
        int32_t  tile_m[3]      = { 0, 0, 0 };
        int32_t  cut[2]         = { 0, 0 };
        void *   scr_metal      = nullptr;
        size_t   scr_offs       = 0;
        size_t   scr_size       = 0;
        size_t   sorted_offs    = 0;
        size_t   sorted_size    = 0;
        size_t   off_offs       = 0;
        size_t   off_size       = 0;
        size_t   map_offs       = 0;
        size_t   map_size       = 0;
        size_t   map_bucket_offs[3] = { 0, 0, 0 };
        size_t   ind_offs       = 0;
        uint32_t ind_grid_x[12] = {};
    } moe_cache;

    int                      gdn_plan_idx = -1;
    ggml_metal_gdn_plan      gdn_plan     = {};
    int                      ssm_plan_idx = -1;
    ggml_metal_ssm_scan_plan ssm_plan     = {};

private:
    ggml_cgraph * gf;

    int idx_start;
    int idx_end;

    // non-empty node indices
    std::vector<int> idxs;
};

ggml_metal_op_t ggml_metal_op_init(
        ggml_metal_device_t dev,
        ggml_metal_cmd_buf_t cmd_buf,
        ggml_cgraph * gf,
        ggml_metal_fusion_info * finfo,
        int idx_start,
        int idx_end,
        bool use_concurrency,
        bool use_capture,
        int debug_graph) {
    ggml_metal_op_t res = new ggml_metal_op(
        dev,
        cmd_buf,
        gf,
        finfo,
        idx_start,
        idx_end,
        use_concurrency,
        use_capture,
        debug_graph);

    return res;
}

void ggml_metal_op_free(ggml_metal_op_t ctx) {
    delete ctx;
}

ggml_metal_encoder_t ggml_metal_op_detach_encoder(ggml_metal_op_t ctx) {
    ggml_metal_encoder_t enc = ctx->enc;
    ctx->enc = nullptr;
    return enc;
}

int ggml_metal_op_n_nodes(ggml_metal_op_t ctx) {
    return ctx->n_nodes();
}

static bool ggml_metal_op_concurrency_reset(ggml_metal_op_t ctx) {
    ctx->moe_cache.read_in_flight = false;

    if (!ctx->mem_ranges) {
        return true;
    }

    ggml_metal_encoder_memory_barrier(ctx->enc);

    ggml_mem_ranges_reset(ctx->mem_ranges);

    return true;
}

static bool ggml_metal_range_overlaps(void * m0, size_t lo0, size_t hi0, void * m1, size_t lo1, size_t hi1) {
    return m0 != nullptr && m0 == m1 && lo0 < hi1 && lo1 < hi0;
}

static bool ggml_metal_op_moe_cache_range_hits(const ggml_metal_op_t ctx, void * metal, size_t lo, size_t hi) {
    if (!ctx->moe_cache.valid || metal == nullptr || lo >= hi) {
        return false;
    }
    const auto & mc = ctx->moe_cache;
    return ggml_metal_range_overlaps(metal, lo, hi, mc.ids_metal, mc.ids_offs, mc.ids_offs + mc.ids_size) ||
           ggml_metal_range_overlaps(metal, lo, hi, mc.scr_metal, mc.scr_offs, mc.scr_offs + mc.scr_size);
}

static bool ggml_metal_op_moe_cache_tensor_hits(const ggml_metal_op_t ctx, const ggml_tensor * t) {
    if (!ctx->moe_cache.valid || !t) {
        return false;
    }
    const ggml_tensor * base = t;
    while (base->view_src) {
        base = base->view_src;
    }
    ggml_backend_buffer_t buf = base->buffer;
    if (!buf || ggml_backend_buffer_is_host(buf)) {
        return false;
    }
    const ggml_metal_buffer_id bid = ggml_metal_get_buffer_id(base);
    const size_t sz = ggml_backend_buft_get_alloc_size(buf->buft, base);
    return ggml_metal_op_moe_cache_range_hits(ctx, bid.metal, bid.offs, bid.offs + sz);
}

static bool ggml_metal_op_moe_cache_op_writes_hit(const ggml_metal_op_t ctx, const ggml_tensor * nd) {
    if (!ctx->moe_cache.valid || !nd) {
        return false;
    }
    if (ggml_metal_op_moe_cache_tensor_hits(ctx, nd)) {
        return true;
    }
    if (nd->op == GGML_OP_OPT_STEP_ADAMW) {
        return ggml_metal_op_moe_cache_tensor_hits(ctx, nd->src[0]) ||
               ggml_metal_op_moe_cache_tensor_hits(ctx, nd->src[2]) ||
               ggml_metal_op_moe_cache_tensor_hits(ctx, nd->src[3]);
    }
    if (nd->op == GGML_OP_OPT_STEP_SGD) {
        return ggml_metal_op_moe_cache_tensor_hits(ctx, nd->src[0]);
    }
    return false;
}

static bool ggml_metal_op_concurrency_check(ggml_metal_op_t ctx, const ggml_tensor * node) {
    if (!ctx->mem_ranges) {
        return false;
    }

    return ggml_mem_ranges_check(ctx->mem_ranges, node);
}

static bool ggml_metal_op_concurrency_add(ggml_metal_op_t ctx, const ggml_tensor * node) {
    if (!ctx->mem_ranges) {
        return true;
    }

    return ggml_mem_ranges_add(ctx->mem_ranges, node);
}

static int32_t ggml_metal_use_count(const ggml_cgraph * gf, const ggml_tensor * t);
static const ggml_tensor * ggml_metal_unwrap_reshape(const ggml_cgraph * gf, const ggml_tensor * t);
static int ggml_metal_op_rms_norm_fwht(ggml_metal_op_t ctx, int idx);
static bool ggml_metal_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b);
static bool ggml_metal_gdn_state_fusion_on(ggml_metal_op_t ctx);
static bool ggml_metal_gdn_state_skip(ggml_metal_op_t ctx, int idx);
static bool ggml_metal_ssm_scan_fusion_on(ggml_metal_op_t ctx);
static bool ggml_metal_ssm_scan_skip(ggml_metal_op_t ctx, int idx);
static int  ggml_metal_encode_convolve_silu_dec(ggml_metal_op_t ctx, int idx, const ggml_metal_fusion * fusion, int n);

static int ggml_metal_op_encode_impl(ggml_metal_op_t ctx, int idx) {
    struct ggml_tensor * node = ctx->node(idx);

    //GGML_LOG_INFO("%s: encoding node %3d, op = %8s\n", __func__, idx, ggml_op_name(node->op));

    if (ggml_is_empty(node)) {
        return 1;
    }

    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
            {
                // noop -> next node
                if (ctx->debug_graph > 0) {
                    GGML_LOG_DEBUG("%s: node[%5d] - %-12s %s\n", __func__, idx, ggml_op_name(node->op), "(noop)");
                }
            } return 1;
        default:
            {
            } break;
    }

    // A tensor split hands a device an empty slice when the weight has fewer whole
    // quantization blocks than there are devices. The op then contributes nothing, but
    // its result still enters the sum across devices, so write zeros rather than abort.
    if (!ggml_is_empty(node)) {
        bool empty_src = false;
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (node->src[i] && ggml_is_empty(node->src[i])) {
                empty_src = true;
                break;
            }
        }
        if (empty_src && (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID)) {
            if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                return 1;
            }
            ggml_metal_pipeline_with_params pz = ggml_metal_library_get_pipeline(ctx->lib, "kernel_zero_bytes");
            if (!pz.pipeline) {
                ggml_metal_cv_t cv = ggml_metal_cv_init();
                pz = ggml_metal_library_compile_pipeline(ctx->lib, "kernel_zero_bytes", "kernel_zero_bytes", cv);
                ggml_metal_cv_free(cv);
            }
            if (pz.pipeline) {
                if (ctx->moe_cache.valid && ggml_metal_op_moe_cache_tensor_hits(ctx, node)) {
                    if (ctx->moe_cache.read_in_flight) {
                        ggml_metal_op_concurrency_reset(ctx);
                    }
                    ctx->moe_cache.valid = false;
                }
                if (ctx->use_concurrency) {
                    ggml_metal_op_concurrency_reset(ctx);
                }
                const uint64_t n = ggml_nbytes(node);
                const int nth = std::min<int>(256, ggml_metal_pipeline_max_theads_per_threadgroup(pz));
                ggml_metal_encoder_set_pipeline(ctx->enc, pz);
                ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(node), 0);
                ggml_metal_encoder_set_bytes   (ctx->enc, (void *) &n, sizeof(n), 1);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) ((n + nth - 1)/nth), 1, 1, nth, 1, 1);
                if (ctx->use_concurrency) {
                    ggml_metal_op_concurrency_reset(ctx);
                }
                return 1;
            }
        }
    }

    if (!ggml_metal_device_supports_op(ctx->dev, node)) {
        GGML_LOG_ERROR("%s: error: unsupported op '%s'\n", __func__, ggml_op_desc(node));
        GGML_ABORT("unsupported op");
    }

    if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return 1;
    }

    int n_fuse = 1;

    // check if the current node can run concurrently with other nodes before it
    // the condition is that:
    //  - the current node cannot write to any previous src or dst ranges
    //  - the current node cannot read from any previous dst ranges
    //
    // if the condition is not satisfied, we put a memory barrier and clear all ranges
    // otherwise, we add the new ranges to the encoding context and process the node concurrently
    //
    {
        bool is_concurrent = ggml_metal_op_concurrency_check(ctx, node);

        if (is_concurrent && ctx->use_fusion()) {
            int n_fuse_chk = 1;
            const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n_fuse_chk);
            if (fusion) {
                // every node of the group contributes sources and destinations, check all of them
                for (int j = 0; j < n_fuse_chk; ++j) {
                    if (!ggml_mem_ranges_check(ctx->mem_ranges, ctx->node(idx + j))) {
                        is_concurrent = false;
                        break;
                    }
                }
            }
        }

        // invalidate cached MoE scatter/blockmap if a non-MUL_MAT_ID write aliases its buffers;
        // on concurrent encoders, force a barrier if an in-flight kernel is still reading scratch
        if (ctx->moe_cache.valid && node->op != GGML_OP_MUL_MAT_ID) {
            bool hits_cache = ggml_metal_op_moe_cache_op_writes_hit(ctx, node);
            if (!hits_cache && ctx->use_fusion()) {
                int n_fuse_chk = 1;
                if (ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n_fuse_chk)) {
                    for (int j = 1; j < n_fuse_chk; ++j) {
                        if (ggml_metal_op_moe_cache_op_writes_hit(ctx, ctx->node(idx + j))) {
                            hits_cache = true;
                            break;
                        }
                    }
                }
            }
            if (hits_cache) {
                if (ctx->moe_cache.read_in_flight) {
                    is_concurrent = false;
                }
                ctx->moe_cache.valid = false;
            } else if (ctx->use_concurrency && is_concurrent && ctx->moe_cache.read_in_flight && ctx->use_fusion()) {
                // guard non-table custom fusions (up to 6-node tosh_topk_moe) with a barrier only;
                // actual invalidation for fused nodes happens after dispatch once n_fuse is known
                const int n_look = std::min(ctx->n_nodes() - idx, 6);
                for (int j = 1; j < n_look; ++j) {
                    if (ggml_metal_op_moe_cache_op_writes_hit(ctx, ctx->node(idx + j))) {
                        is_concurrent = false;
                        break;
                    }
                }
            }
        }

        if (!is_concurrent) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        if (ctx->debug_graph > 0) {
            GGML_LOG_DEBUG("%s: node[%5d] - %-12s %-12s %s\n", __func__, idx, ggml_op_name(node->op), ggml_get_name(node), is_concurrent ? "(concurrent)" : "");
        }
        if (ctx->debug_graph > 1) {
            GGML_TENSOR_LOCALS( int64_t, ne0, node->src[0], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb0, node->src[0], nb);
            GGML_TENSOR_LOCALS( int64_t, ne1, node->src[1], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb1, node->src[1], nb);
            GGML_TENSOR_LOCALS( int64_t, ne2, node->src[2], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb2, node->src[2], nb);
            GGML_TENSOR_LOCALS( int64_t, ne3, node->src[3], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb3, node->src[3], nb);
            GGML_TENSOR_LOCALS( int64_t, ne,  node,         ne);
            GGML_TENSOR_LOCALS(uint64_t, nb,  node,         nb);

            if (node->src[0]) {
                GGML_LOG_DEBUG("%s: src0 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[0]->type), ne00, ne01, ne02, ne03, nb00, nb01, nb02, nb03,
                        ggml_is_contiguous(node->src[0]), node->src[0]->name);
            }
            if (node->src[1]) {
                GGML_LOG_DEBUG("%s: src1 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[1]->type), ne10, ne11, ne12, ne13, nb10, nb11, nb12, nb13,
                        ggml_is_contiguous(node->src[1]), node->src[1]->name);
            }
            if (node->src[2]) {
                GGML_LOG_DEBUG("%s: src2 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[2]->type), ne20, ne21, ne22, ne23, nb20, nb21, nb22, nb23,
                        ggml_is_contiguous(node->src[2]), node->src[2]->name);
            }
            if (node->src[3]) {
                GGML_LOG_DEBUG("%s: src3 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[3]->type), ne30, ne31, ne32, ne33, nb30, nb31, nb32, nb33,
                        ggml_is_contiguous(node->src[3]), node->src[3]->name);
            }
            if (node) {
                GGML_LOG_DEBUG("%s: node - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], 1, %s\n", __func__, ggml_type_name(node->type), ne0, ne1, ne2, ne3, nb0, nb1, nb2, nb3,
                        node->name);
            }
        }
    }

    if ((node->op == GGML_OP_GET_ROWS || node->op == GGML_OP_CPY ||
         node->op == GGML_OP_RMS_NORM || node->op == GGML_OP_SCALE ||
         node->op == GGML_OP_UNARY    || node->op == GGML_OP_ADD ||
         node->op == GGML_OP_MUL) &&
        ggml_metal_gdn_state_fusion_on(ctx) && ggml_metal_gdn_state_skip(ctx, idx)) {
        return 1;
    }

    if ((node->op == GGML_OP_CONT || node->op == GGML_OP_ADD ||
         node->op == GGML_OP_CPY  || node->op == GGML_OP_MUL ||
         node->op == GGML_OP_GLU) &&
        ggml_metal_ssm_scan_fusion_on(ctx) && ggml_metal_ssm_scan_skip(ctx, idx)) {
        return 1;
    }

    const int n_norm_fwht =
        (node->op == GGML_OP_RMS_NORM ||
         (node->op == GGML_OP_ADD && !ggml_metal_fb_residual_armed(ctx->dev, node->src[0]) && !ggml_metal_fb_residual_armed(ctx->dev, node->src[1]))) &&
        ctx->use_fusion() && !ctx->use_concurrency
            ? ggml_metal_op_rms_norm_fwht(ctx, idx)
            : 0;

    const int n_fwht = n_norm_fwht == 0 && ctx->use_fusion() && (node->op == GGML_OP_MUL || node->op == GGML_OP_CONT) ?
        ggml_metal_op_fwht_fused(ctx, idx) : 0;

    if (n_norm_fwht > 0) {
        n_fuse = n_norm_fwht;
    } else if (n_fwht > 0) {
        n_fuse = n_fwht;
    } else
    switch (node->op) {
        case GGML_OP_CONCAT:
            {
                n_fuse = ggml_metal_op_concat(ctx, idx);
            } break;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            {
                n_fuse = ggml_metal_op_bin(ctx, idx);
            } break;
        case GGML_OP_ADD_ID:
            {
                n_fuse = ggml_metal_op_add_id(ctx, idx);
            } break;
        case GGML_OP_REPEAT:
            {
                n_fuse = ggml_metal_op_repeat(ctx, idx);
            } break;
        case GGML_OP_ACC:
            {
                n_fuse = ggml_metal_op_acc(ctx, idx);
            } break;
        case GGML_OP_SCALE:
        case GGML_OP_FILL:
        case GGML_OP_CLAMP:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
        case GGML_OP_UNARY:
            {
                n_fuse = ggml_metal_op_tosh_gate_add(ctx, idx);
                if (n_fuse == 0) {
                    n_fuse = ggml_metal_op_unary(ctx, idx);
                }
            } break;
        case GGML_OP_SILU_BACK:
            {
                n_fuse = ggml_metal_op_silu_back(ctx, idx);
            } break;
        case GGML_OP_GLU:
            {
                n_fuse = ggml_metal_op_glu(ctx, idx);
            } break;
        case GGML_OP_SUM:
            {
                n_fuse = ggml_metal_op_sum(ctx, idx);
            } break;
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
            {
                n_fuse = ggml_metal_op_sum_rows(ctx, idx);
            } break;
        case GGML_OP_CUMSUM:
            {
                n_fuse = ggml_metal_op_cumsum(ctx, idx);
            } break;
        case GGML_OP_LIGHTNING_INDEXER:
            {
                n_fuse = ggml_metal_op_lightning_indexer(ctx, idx);
            } break;
        case GGML_OP_TOP_K_MASK:
            {
                n_fuse = ggml_metal_op_top_k_mask(ctx, idx);
            } break;
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            {
                n_fuse = ggml_metal_op_dsv4_hc(ctx, idx);
            } break;
        case GGML_OP_SOFT_MAX:
            {
                n_fuse = ggml_metal_op_tosh_topk_moe(ctx, idx);
                if (n_fuse == 0) {
                    n_fuse = ggml_metal_op_soft_max(ctx, idx);
                }
            } break;
        case GGML_OP_SSM_CONV:
            {
                n_fuse = ggml_metal_op_ssm_conv(ctx, idx);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                n_fuse = ggml_metal_op_ssm_scan(ctx, idx);
            } break;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_RWKV_WKV7:
            {
                n_fuse = ggml_metal_op_rwkv(ctx, idx);
            } break;
        case GGML_OP_GATED_DELTA_NET:
            {
                n_fuse = ggml_metal_op_gated_delta_net(ctx, idx);
            } break;
        case GGML_OP_GATED_DELTA_NET_BACK:
            {
                n_fuse = ggml_metal_op_gated_delta_net_back(ctx, idx);
            } break;
        case GGML_OP_OUT_PROD:
            {
                n_fuse = ggml_metal_op_out_prod(ctx, idx);
            } break;
        case GGML_OP_TURBO_WHT:
            {
                n_fuse = ggml_metal_op_turbo_wht(ctx, idx);
            } break;
        case GGML_OP_SOLVE_TRI:
            {
                n_fuse = ggml_metal_op_solve_tri(ctx, idx);
            } break;
        case GGML_OP_MUL_MAT:
            {
                n_fuse = ggml_metal_op_mul_mat(ctx, idx);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                n_fuse = ggml_metal_op_mul_mat_id(ctx, idx);
            } break;
#ifdef TOSH_ENABLE_DYNAMIC_MOE
        case GGML_OP_TOSH_DMOE_PUBLISH:
            {
                n_fuse = ggml_metal_op_tosh_dmoe_publish(ctx, idx);
            } break;
        case GGML_OP_TOSH_DMOE_JOIN:
            {
                n_fuse = ggml_metal_op_tosh_dmoe_join(ctx, idx);
            } break;
        case GGML_OP_TOSH_DMOE_OBSERVE:
            {
                n_fuse = ggml_metal_op_tosh_dmoe_observe(ctx, idx);
            } break;
#endif
        case GGML_OP_GET_ROWS:
            {
                n_fuse = ggml_metal_op_get_rows(ctx, idx);
            } break;
        case GGML_OP_SET_ROWS:
            {
                n_fuse = ggml_metal_op_set_rows(ctx, idx);
            } break;
        case GGML_OP_DIAG:
            {
                n_fuse = ggml_metal_op_diag(ctx, idx);
            } break;
        case GGML_OP_L2_NORM:
            {
                n_fuse = ggml_metal_op_l2_norm(ctx, idx);
            } break;
        case GGML_OP_GROUP_NORM:
            {
                n_fuse = ggml_metal_op_group_norm(ctx, idx);
            } break;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
            {
                n_fuse = ggml_metal_op_norm(ctx, idx);
            } break;
        case GGML_OP_RMS_NORM_BACK:
            {
                n_fuse = ggml_metal_op_rms_norm_back(ctx, idx);
            } break;
        case GGML_OP_SOFT_MAX_BACK:
            {
                n_fuse = ggml_metal_op_soft_max_back(ctx, idx);
            } break;
        case GGML_OP_REPEAT_BACK:
            {
                n_fuse = ggml_metal_op_repeat_back(ctx, idx);
            } break;
        case GGML_OP_CROSS_ENTROPY_ROWS:
        case GGML_OP_CROSS_ENTROPY_ROWS_BACK:
            {
                n_fuse = ggml_metal_op_cross_entropy_rows(ctx, idx);
            } break;
        case GGML_OP_COUNT_EQUAL_MASKED:
            {
                n_fuse = ggml_metal_op_count_equal_masked(ctx, idx);
            } break;
        case GGML_OP_FLASH_ATTN_EXT_BACK:
            {
                n_fuse = ggml_metal_op_flash_attn_ext_back(ctx, idx);
            } break;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            {
                n_fuse = ggml_metal_op_rope(ctx, idx);
            } break;
        case GGML_OP_IM2COL:
            {
                n_fuse = ggml_metal_op_im2col(ctx, idx);
            } break;
        case GGML_OP_CONV_2D:
            {
                n_fuse = ggml_metal_op_conv_2d(ctx, idx);
            } break;
        case GGML_OP_CONV_2D_DW:
            {
                n_fuse = ggml_metal_op_conv_2d_dw(ctx, idx);
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                n_fuse = ggml_metal_op_conv_transpose_1d(ctx, idx);
            } break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                n_fuse = ggml_metal_op_conv_transpose_2d(ctx, idx);
            } break;
        case GGML_OP_COL2IM_1D:
            {
                n_fuse = ggml_metal_op_col2im_1d(ctx, idx);
            } break;
        case GGML_OP_CONV_3D:
            {
                n_fuse = ggml_metal_op_conv_3d(ctx, idx);
            } break;
        case GGML_OP_UPSCALE:
            {
                n_fuse = ggml_metal_op_upscale(ctx, idx);
            } break;
        case GGML_OP_PAD:
            {
                n_fuse = ggml_metal_op_pad(ctx, idx);
            } break;
        case GGML_OP_PAD_REFLECT_1D:
            {
                n_fuse = ggml_metal_op_pad_reflect_1d(ctx, idx);
            } break;
        case GGML_OP_ROLL:
            {
                n_fuse = ggml_metal_op_roll(ctx, idx);
            } break;
        case GGML_OP_ARANGE:
            {
                n_fuse = ggml_metal_op_arange(ctx, idx);
            } break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            {
                n_fuse = ggml_metal_op_timestep_embedding(ctx, idx);
            } break;
        case GGML_OP_ARGSORT:
            {
                n_fuse = ggml_metal_op_tosh_topk_moe(ctx, idx);
                if (n_fuse == 0) {
                    n_fuse = ggml_metal_op_argsort(ctx, idx);
                }
            } break;
        case GGML_OP_TOP_K:
            {
                n_fuse = ggml_metal_op_top_k(ctx, idx);
            } break;
        case GGML_OP_TRI:
            {
                n_fuse = ggml_metal_op_tri(ctx, idx);
            } break;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                n_fuse = ggml_metal_op_flash_attn_ext(ctx, idx);
            } break;
        case GGML_OP_SET:
            {
                n_fuse = ggml_metal_op_set(ctx, idx);
            } break;
        case GGML_OP_DUP:
        case GGML_OP_CPY:
        case GGML_OP_CONT:
            {
                n_fuse = ggml_metal_op_cpy(ctx, idx);
            } break;
        case GGML_OP_POOL_1D:
            {
                n_fuse = ggml_metal_op_pool_1d(ctx, idx);
            } break;
        case GGML_OP_POOL_2D:
            {
                n_fuse = ggml_metal_op_pool_2d(ctx, idx);
            } break;
        case GGML_OP_ARGMAX:
            {
                n_fuse = ggml_metal_op_argmax(ctx, idx);
            } break;
        case GGML_OP_OPT_STEP_ADAMW:
            {
                n_fuse = ggml_metal_op_opt_step_adamw(ctx, idx);
            } break;
        case GGML_OP_OPT_STEP_SGD:
            {
                n_fuse = ggml_metal_op_opt_step_sgd(ctx, idx);
            } break;
        case GGML_OP_COUNT_EQUAL:
            {
                n_fuse = ggml_metal_op_count_equal(ctx, idx);
            } break;
        default:
            {
                GGML_LOG_ERROR("%s: error: node %3d, op = %8s not implemented\n", __func__, idx, ggml_op_name(node->op));
                GGML_ABORT("fatal error");
            }
    }

    if (ctx->debug_graph > 0) {
        if (n_fuse > 1) {
            GGML_LOG_DEBUG("%s:               fuse %d ops\n", __func__, n_fuse);
        }
    }

    // update the mem ranges in the encoding context
    for (int i = 0; i < n_fuse; ++i) {
        const ggml_tensor * nd = ctx->node(idx + i);
        if (i > 0 && ctx->moe_cache.valid && nd->op != GGML_OP_MUL_MAT_ID &&
            ggml_metal_op_moe_cache_op_writes_hit(ctx, nd)) {
            ctx->moe_cache.valid = false;
        }
        if (!ggml_metal_op_concurrency_add(ctx, nd)) {
            ggml_metal_op_concurrency_reset(ctx);
        }
    }

    return n_fuse;
}


// TOSH_OPPROF=1: CPU time spent encoding each op kind, to compare dispatch cost across engines
#include <time.h>
static uint64_t g_opprof_ns[GGML_OP_COUNT];
static uint64_t g_opprof_n [GGML_OP_COUNT];
static bool tosh_opprof_on(void) {
    static int v = -1;
    if (v < 0) { v = TOSH_ENV("TOSH_OPPROF") != nullptr; }
    return v;
}
static void tosh_opprof_dump(void) {
    if (!tosh_opprof_on()) return;
    for (int i = 0; i < GGML_OP_COUNT; i++) {
        if (g_opprof_n[i] == 0) continue;
        fprintf(stderr, "TOSH_OPPROF %-22s n=%-7llu total_us=%-10.1f us/op=%.3f\n",
                ggml_op_name((enum ggml_op) i),
                (unsigned long long) g_opprof_n[i],
                g_opprof_ns[i]/1e3, (double) g_opprof_ns[i]/g_opprof_n[i]/1e3);
    }
}

int ggml_metal_op_encode(ggml_metal_op_t ctx, int idx) {
    if (ctx->use_capture) {
        ggml_metal_encoder_debug_group_push(ctx->enc, ggml_op_desc(ctx->node(idx)));
    }

    static bool reg = false;
    if (!reg && tosh_opprof_on()) { reg = true; atexit(tosh_opprof_dump); }
    const enum ggml_op prof_op = ctx->node(idx)->op;
    const uint64_t prof_t0 = tosh_opprof_on() ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;

    int res = ggml_metal_op_encode_impl(ctx, idx);

    if (prof_t0) {
        g_opprof_ns[prof_op] += clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - prof_t0;
        g_opprof_n [prof_op] += 1;
    }
    if (idx + res > ctx->n_nodes()) {
        GGML_ABORT("fusion error: nodes spanning multiple encoders have been fused. this indicates a bug in the fusion logic %s",
                "https://github.com/ggml-org/llama.cpp/pull/14849");
    }

    if (ctx->use_capture) {
        ggml_metal_encoder_debug_group_pop(ctx->enc);
    }

    return res;
}

static int ggml_metal_op_attn_res_mix(ggml_metal_op_t ctx, int idx, int n, bool has_rms) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    int pos = 0;
    const ggml_tensor * rms = has_rms ? ctx->node(idx + pos++) : nullptr;
    const ggml_tensor * cat = ctx->node(idx + pos++);
    const bool has_rep = ctx->node(idx + pos)->op == GGML_OP_REPEAT;
    const ggml_tensor * rep = has_rep ? ctx->node(idx + pos++) : nullptr;
    const ggml_tensor * mm1 = ctx->node(idx + pos++);
    const ggml_tensor * sm  = ctx->node(idx + pos++);
    pos++; // CONT
    const ggml_tensor * mm2 = ctx->node(idx + pos++);
    GGML_ASSERT(pos == n);

    const ggml_tensor * prev = cat->src[0];
    const ggml_tensor * cur  = has_rms ? rms->src[0] : cat->src[1];
    const ggml_tensor * qry  = has_rep ? rep->src[0] : mm1->src[1];
    const ggml_tensor * dst  = mm2;

    const ggml_metal_buffer_id bid_prev = ggml_metal_get_buffer_id(prev);
    const ggml_metal_buffer_id bid_cur  = ggml_metal_get_buffer_id(cur);
    const ggml_metal_buffer_id bid_qry  = ggml_metal_get_buffer_id(qry);
    const ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(dst);

    const uint64_t q_nb2 = qry->ne[2] == 1 ? 0 : qry->nb[2];
    const bool c4 = (cat->ne[0] % 4 == 0) &&
                    (bid_prev.offs % 16 == 0) && (prev->nb[1] % 16 == 0) && (prev->ne[2] == 1 || prev->nb[2] % 16 == 0) &&
                    (bid_cur.offs  % 16 == 0) && (cur->ne[2]  == 1 || cur->nb[2]  % 16 == 0) &&
                    (bid_qry.offs  % 16 == 0) && (qry->nb[1]  % 16 == 0) && (q_nb2 % 16 == 0) &&
                    (bid_dst.offs  % 16 == 0) && (dst->nb[1]  % 16 == 0) && (dst->ne[2]  == 1 || dst->nb[2]  % 16 == 0);

    const char * kname = c4 ? "kernel_attn_res_mix_f32_4" : "kernel_attn_res_mix_f32";
    auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
    if (!pipeline.pipeline) {
        pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
    }

    const ggml_metal_device_props * props = ggml_metal_device_get_props(ctx->dev);
    const int nth    = 256;
    const int nsg    = nth / props->simd_width;
    const int stride = 1 + (int) qry->ne[1] * ((int) prev->ne[1] + 1);
    const size_t smem = GGML_PAD((size_t) (nsg + 1) * (size_t) stride * sizeof(float), 16);

    ggml_metal_kargs_attn_res_mix margs = {
        /*.ne00     =*/ c4 ? (int32_t) (cat->ne[0] / 4) : (int32_t) cat->ne[0],
        /*.d_orig   =*/ (int32_t) cat->ne[0],
        /*.n_prev   =*/ (int32_t) prev->ne[1],
        /*.n_qry    =*/ (int32_t) qry->ne[1],
        /*.prev_nb1 =*/ prev->nb[1],
        /*.prev_nb2 =*/ prev->nb[2],
        /*.cur_nb2  =*/ cur->nb[2],
        /*.q_nb1    =*/ qry->nb[1],
        /*.q_nb2    =*/ q_nb2,
        /*.dst_nb1  =*/ dst->nb[1],
        /*.dst_nb2  =*/ dst->nb[2],
        /*.eps      =*/ has_rms ? ggml_get_op_params_f32(rms, 0) : 0.0f,
        /*.scale    =*/ ggml_get_op_params_f32(sm, 0),
        /*.do_rms   =*/ has_rms ? 1 : 0,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &margs, sizeof(margs), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_prev, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_cur,  2);
    ggml_metal_encoder_set_buffer  (enc, bid_qry,  3);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  4);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, (int) cat->ne[2], 1, 1, nth, 1, 1);

    return n;
}

static int ggml_metal_op_attn_res_mix_norm(ggml_metal_op_t ctx, int idx, int n, bool has_rms) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    int pos = 0;
    const ggml_tensor * rms = has_rms ? ctx->node(idx + pos++) : nullptr;
    const ggml_tensor * cat = ctx->node(idx + pos++);
    const bool has_rep = ctx->node(idx + pos)->op == GGML_OP_REPEAT;
    const ggml_tensor * rep = has_rep ? ctx->node(idx + pos++) : nullptr;
    const ggml_tensor * mm1 = ctx->node(idx + pos++);
    const ggml_tensor * sm  = ctx->node(idx + pos++);
    pos++; // CONT
    pos++; // mm2
    const int base_n = pos;
    const int Q = (n - base_n) / 2;
    GGML_ASSERT(Q == 1 || Q == 3);

    const ggml_tensor * prev = cat->src[0];
    const ggml_tensor * cur  = has_rms ? rms->src[0] : cat->src[1];
    const ggml_tensor * qry  = has_rep ? rep->src[0] : mm1->src[1];

    const ggml_tensor * rn_arr[3];
    const ggml_tensor * mw_arr[3];
    const ggml_tensor * w_arr[3];
    for (int q = 0; q < Q; ++q) {
        rn_arr[q] = ctx->node(idx + base_n + 2 * q);
        mw_arr[q] = ctx->node(idx + base_n + 2 * q + 1);
        w_arr[q]  = mw_arr[q]->src[0] == rn_arr[q] ? mw_arr[q]->src[1] : mw_arr[q]->src[0];
    }
    for (int q = Q; q < 3; ++q) {
        rn_arr[q] = rn_arr[0];
        mw_arr[q] = mw_arr[0];
        w_arr[q]  = w_arr[0];
    }

    const ggml_metal_buffer_id bid_prev = ggml_metal_get_buffer_id(prev);
    const ggml_metal_buffer_id bid_cur  = ggml_metal_get_buffer_id(cur);
    const ggml_metal_buffer_id bid_qry  = ggml_metal_get_buffer_id(qry);
    const ggml_metal_buffer_id bid_w0   = ggml_metal_get_buffer_id(w_arr[0]);
    const ggml_metal_buffer_id bid_w1   = ggml_metal_get_buffer_id(w_arr[1]);
    const ggml_metal_buffer_id bid_w2   = ggml_metal_get_buffer_id(w_arr[2]);
    const ggml_metal_buffer_id bid_d0   = ggml_metal_get_buffer_id(mw_arr[0]);
    const ggml_metal_buffer_id bid_d1   = ggml_metal_get_buffer_id(mw_arr[1]);
    const ggml_metal_buffer_id bid_d2   = ggml_metal_get_buffer_id(mw_arr[2]);

    const uint64_t q_nb2 = qry->ne[2] == 1 ? 0 : qry->nb[2];
    const bool c4 = (cat->ne[0] % 4 == 0) &&
                    (bid_prev.offs % 16 == 0) && (prev->nb[1] % 16 == 0) && (prev->ne[2] == 1 || prev->nb[2] % 16 == 0) &&
                    (bid_cur.offs  % 16 == 0) && (cur->ne[2]  == 1 || cur->nb[2]  % 16 == 0) &&
                    (bid_qry.offs  % 16 == 0) && (qry->nb[1]  % 16 == 0) && (q_nb2 % 16 == 0) &&
                    (bid_w0.offs   % 16 == 0) && (bid_w1.offs % 16 == 0) && (bid_w2.offs % 16 == 0) &&
                    (bid_d0.offs   % 16 == 0) && (mw_arr[0]->ne[1] == 1 || mw_arr[0]->nb[1] % 16 == 0) &&
                    (bid_d1.offs   % 16 == 0) && (mw_arr[1]->ne[1] == 1 || mw_arr[1]->nb[1] % 16 == 0) &&
                    (bid_d2.offs   % 16 == 0) && (mw_arr[2]->ne[1] == 1 || mw_arr[2]->nb[1] % 16 == 0);

    const char * kname = c4 ? "kernel_attn_res_mix_norm_f32_4" : "kernel_attn_res_mix_norm_f32";
    auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
    if (!pipeline.pipeline) {
        pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
    }

    const ggml_metal_device_props * props = ggml_metal_device_get_props(ctx->dev);
    const int nth    = 256;
    const int nsg    = nth / props->simd_width;
    const int stride = 1 + Q * ((int) prev->ne[1] + 1);
    const size_t smem = GGML_PAD((size_t) (nsg + 1) * (size_t) std::max(stride, 4) * sizeof(float), 16);

    ggml_metal_kargs_attn_res_mix_norm margs = {
        /*.ne00     =*/ c4 ? (int32_t) (cat->ne[0] / 4) : (int32_t) cat->ne[0],
        /*.d_orig   =*/ (int32_t) cat->ne[0],
        /*.n_prev   =*/ (int32_t) prev->ne[1],
        /*.n_qry    =*/ Q,
        /*.prev_nb1 =*/ prev->nb[1],
        /*.prev_nb2 =*/ prev->nb[2],
        /*.cur_nb2  =*/ cur->nb[2],
        /*.q_nb1    =*/ qry->nb[1],
        /*.q_nb2    =*/ q_nb2,
        /*.dst0_nb1 =*/ mw_arr[0]->nb[1],
        /*.dst1_nb1 =*/ mw_arr[1]->nb[1],
        /*.dst2_nb1 =*/ mw_arr[2]->nb[1],
        /*.eps      =*/ has_rms ? ggml_get_op_params_f32(rms, 0) : 0.0f,
        /*.scale    =*/ ggml_get_op_params_f32(sm, 0),
        /*.do_rms   =*/ has_rms ? 1 : 0,
        /*.out_eps  =*/ ggml_get_op_params_f32(rn_arr[0], 0),
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &margs, sizeof(margs), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_prev, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_cur,  2);
    ggml_metal_encoder_set_buffer  (enc, bid_qry,  3);
    ggml_metal_encoder_set_buffer  (enc, bid_w0,   4);
    ggml_metal_encoder_set_buffer  (enc, bid_w1,   5);
    ggml_metal_encoder_set_buffer  (enc, bid_w2,   6);
    ggml_metal_encoder_set_buffer  (enc, bid_d0,   7);
    ggml_metal_encoder_set_buffer  (enc, bid_d1,   8);
    ggml_metal_encoder_set_buffer  (enc, bid_d2,   9);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, (int) cat->ne[2], 1, 1, nth, 1, 1);

    return n;
}

static int ggml_metal_op_kv_norm_store(ggml_metal_op_t ctx, int idx, int n, bool is_l2) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * nrm  = ctx->node(idx);
    const ggml_tensor * sc   = is_l2 ? ctx->node(idx + 1) : nullptr;
    const ggml_tensor * sr   = ctx->node(idx + n - 1);
    const ggml_tensor * x    = nrm->src[0];
    const ggml_tensor * idxs = sr->src[1];

    const char * kname =
        sr->type == GGML_TYPE_F16  ? "kernel_kv_norm_store_f16_f32" :
        sr->type == GGML_TYPE_F32  ? "kernel_kv_norm_store_f32_f32" :
                                     "kernel_kv_norm_store_q8_0_f32";
    auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
    if (!pipeline.pipeline) {
        pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
    }

    const int64_t D = x->ne[0];
    const int64_t H = x->ne[1];
    const int64_t T = x->ne[2];
    const uint64_t head_bytes = (uint64_t) ggml_row_size(sr->type, D);

    ggml_metal_kargs_kv_norm_store kargs = {
        /*.ne00       =*/ (int32_t) (D / 4),
        /*.d_orig     =*/ (int32_t) D,
        /*.n_head     =*/ (int32_t) H,
        /*.n_tok      =*/ (int32_t) T,
        /*.nb_x1      =*/ x->nb[1],
        /*.nb_x2      =*/ x->nb[2],
        /*.nb_i0      =*/ idxs->nb[0],
        /*.nb_d1      =*/ sr->nb[1],
        /*.head_bytes =*/ head_bytes,
        /*.eps        =*/ ggml_get_op_params_f32(nrm, 0),
        /*.out_scale  =*/ is_l2 ? ggml_get_op_params_f32(sc, 0) : 1.0f,
        /*.is_l2      =*/ is_l2 ? 1 : 0,
        /*.is_i32     =*/ idxs->type == GGML_TYPE_I32 ? 1 : 0,
    };

    const int nth = ggml_metal_device_get_props(ctx->dev)->simd_width;
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &kargs, sizeof(kargs), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),    1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(idxs), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sr),   3);
    ggml_metal_encoder_dispatch_threadgroups(enc, (int) H, (int) T, 1, nth, 1, 1);

    return n;
}

static int ggml_metal_op_unary_mul(ggml_metal_op_t ctx, int idx, int n, bool has_cont) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * c    = has_cont ? ctx->node(idx) : nullptr;
    const ggml_tensor * u    = ctx->node(idx + (has_cont ? 1 : 0));
    const ggml_tensor * m    = ctx->node(idx + (has_cont ? 2 : 1));
    const ggml_tensor * g_in = has_cont ? c->src[0] : u->src[0];
    const ggml_tensor * x    = m->src[0] == u ? m->src[1] : m->src[0];

    const ggml_metal_buffer_id bid_g = ggml_metal_get_buffer_id(g_in);
    const ggml_metal_buffer_id bid_x = ggml_metal_get_buffer_id(x);
    const ggml_metal_buffer_id bid_d = ggml_metal_get_buffer_id(m);

    const bool g_bcast0 = (g_in->ne[0] == 1 && m->ne[0] > 1);
    const bool c4 = (m->ne[0] % 4 == 0) &&
                    (g_bcast0 || ((bid_g.offs % 16 == 0) && (g_in->ne[1] == 1 || g_in->nb[1] % 16 == 0) && (g_in->ne[2] == 1 || g_in->nb[2] % 16 == 0) && (g_in->ne[3] == 1 || g_in->nb[3] % 16 == 0))) &&
                    (bid_x.offs % 16 == 0) && (x->ne[1]    == 1 || x->nb[1]    % 16 == 0) && (x->ne[2]    == 1 || x->nb[2]    % 16 == 0) && (x->ne[3]    == 1 || x->nb[3]    % 16 == 0) &&
                    (bid_d.offs % 16 == 0) && (m->ne[1]    == 1 || m->nb[1]    % 16 == 0) && (m->ne[2]    == 1 || m->nb[2]    % 16 == 0) && (m->ne[3]    == 1 || m->nb[3]    % 16 == 0);

    const char * kname = c4 ? "kernel_unary_mul_f32_4" : "kernel_unary_mul_f32";
    auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
    if (!pipeline.pipeline) {
        pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
    }

    const int32_t ne0_t = c4 ? (int32_t) (m->ne[0] / 4) : (int32_t) m->ne[0];
    ggml_metal_kargs_unary_mul uargs = {
        /*.ne0      =*/ ne0_t,
        /*.ne1      =*/ (int32_t) m->ne[1],
        /*.ne2      =*/ (int32_t) m->ne[2],
        /*.is_silu  =*/ ggml_get_unary_op(u) == GGML_UNARY_OP_SILU ? 1 : 0,
        /*.nb_g1    =*/ g_in->nb[1],
        /*.nb_g2    =*/ g_in->nb[2],
        /*.nb_g3    =*/ g_in->nb[3],
        /*.nb_x1    =*/ x->nb[1],
        /*.nb_x2    =*/ x->nb[2],
        /*.nb_x3    =*/ x->nb[3],
        /*.nb_d1    =*/ m->nb[1],
        /*.nb_d2    =*/ m->nb[2],
        /*.nb_d3    =*/ m->nb[3],
        /*.g_bcast0 =*/ g_bcast0 ? 1 : 0,
        /*.pad0     =*/ 0,
    };

    const int nth = std::min(256, std::max(1, (int) ne0_t));
    const int nk0 = (ne0_t + nth - 1) / nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &uargs, sizeof(uargs), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_g, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_x, 2);
    ggml_metal_encoder_set_buffer  (enc, bid_d, 3);
    ggml_metal_encoder_dispatch_threadgroups(enc, nk0 * (int) m->ne[1], (int) m->ne[2], (int) m->ne[3], nth, 1, 1);

    return n;
}

static int ggml_metal_encode_convolve_silu_dec(
        ggml_metal_op_t           ctx,
        int                       idx,
        const ggml_metal_fusion * fusion,
        int                       n) {
    ctx->count_fusions(fusion);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool has_gr  = ctx->node(idx)->op == GGML_OP_GET_ROWS;
    const int  cat_off = has_gr ? 1 : 0;
    const bool is_rb   = ctx->node(idx + cat_off + 1)->op == GGML_OP_ARANGE;
    const int  st_off  = is_rb ? 4 : 1;
    const bool has_b   = ctx->node(idx + cat_off + st_off + 2)->op == GGML_OP_ADD;

    const ggml_tensor * gr    = has_gr ? ctx->node(idx) : nullptr;
    const ggml_tensor * cat   = ctx->node(idx + cat_off);
    const ggml_tensor * store = ctx->node(idx + cat_off + st_off);
    const ggml_tensor * conv  = ctx->node(idx + cat_off + st_off + 1);
    const ggml_tensor * add   = has_b ? ctx->node(idx + cat_off + st_off + 2) : nullptr;
    const ggml_tensor * silu  = ctx->node(idx + n - 1);

    const ggml_tensor * past_t = cat->src[0];
    const ggml_tensor * cur_v  = cat->src[1];
    const ggml_tensor * cell   = is_rb ? store : store->src[1];
    const ggml_tensor * w      = conv->src[1];

    auto is_same_view = [](const ggml_tensor * t, const ggml_tensor * base) {
        return t == base || (t && t->op == GGML_OP_RESHAPE && t->view_src == base && t->view_offs == 0 &&
                             ggml_nelements(t) == ggml_nelements(base));
    };
    const ggml_tensor * bias = has_b ? (is_same_view(add->src[0], conv) ? add->src[1] : add->src[0]) : w;
    const ggml_tensor * past = has_gr ? gr->src[0] : past_t;
    const ggml_tensor * rows = has_gr ? gr->src[1] : w;

    const int64_t  nc           = w->ne[0];
    const int32_t  n_tok        = (int32_t) cur_v->ne[0];
    const int32_t  n_slots      = is_rb ? (int32_t) store->src[1]->ne[0] : 1;
    const uint64_t past_nb1     = has_gr ? (uint64_t) (nc - 1) * sizeof(float) : past_t->nb[1];
    const uint64_t past_nb2     = has_gr ? past->nb[1] : past_t->nb[2];
    const uint64_t cell_nb_slot = is_rb ? cell->nb[1] : 0;
    const uint64_t cell_nb_ch   = is_rb ? cell->nb[2] : (uint64_t) (nc - 1) * sizeof(float);
    const uint64_t cell_nb_seq  = is_rb ? cell->nb[3] : cell->nb[1];

    const char * kname = "kernel_convolve_silu_decode_f32";
    auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
    if (!pipeline.pipeline) {
        pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
    }

    ggml_metal_kargs_conv_silu_decode dargs = {
        /*.ne01         =*/ cat->ne[1],
        /*.nc           =*/ nc,
        /*.n_tok        =*/ n_tok,
        /*.n_slots      =*/ n_slots,
        /*.has_bias     =*/ has_b  ? 1 : 0,
        /*.has_rows     =*/ has_gr ? 1 : 0,
        /*.past_nb1     =*/ past_nb1,
        /*.past_nb2     =*/ past_nb2,
        /*.cur_nb0      =*/ cur_v->nb[0],
        /*.cur_nb1      =*/ cur_v->nb[1],
        /*.cur_nb2      =*/ cur_v->nb[2],
        /*.cell_nb_slot =*/ cell_nb_slot,
        /*.cell_nb_ch   =*/ cell_nb_ch,
        /*.cell_nb_seq  =*/ cell_nb_seq,
        /*.w_nb1        =*/ w->nb[1],
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &dargs, sizeof(dargs), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(past),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cur_v), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),     3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(bias),  4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rows),  5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cell),  6);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(silu),  7);

    const int nth  = 64;
    const int ntgx = (int) ((cat->ne[1] + nth - 1) / nth);
    ggml_metal_encoder_dispatch_threadgroups(enc, ntgx, 1, (int) cat->ne[2], nth, 1, 1);

    return n;
}

int ggml_metal_op_concat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_CONVOLVE_DEC) {
            ctx->count_fusions(fusion);

            const bool is_rb     = ctx->node(idx + 1)->op == GGML_OP_ARANGE;
            const int  store_idx = is_rb ? 4 : 1;

            const ggml_tensor * store = ctx->node(idx + store_idx);
            const ggml_tensor * conv  = ctx->node(idx + store_idx + 1);
            const ggml_tensor * add1  = ctx->node(idx + store_idx + 2);
            const ggml_tensor * sc    = ctx->node(idx + store_idx + 3);
            const ggml_tensor * add2  = n == store_idx + 5 ? ctx->node(idx + store_idx + 4) : nullptr;

            auto is_conv_out = [conv](const ggml_tensor * t) {
                return t == conv || (t->op == GGML_OP_RESHAPE && t->view_src == conv);
            };
            const ggml_tensor * past  = op->src[0];
            const ggml_tensor * cur_v = op->src[1];
            const ggml_tensor * cell  = is_rb ? store : store->src[1];
            const ggml_tensor * w     = conv->src[1];
            const ggml_tensor * r1    = is_conv_out(add1->src[0]) ? add1->src[1] : add1->src[0];
            const ggml_tensor * r2    = add2 ? (add2->src[0] == sc ? add2->src[1] : add2->src[0]) : r1;
            const ggml_tensor * dst   = add2 ? add2 : sc;

            const int64_t  nc           = w->ne[0];
            const int32_t  n_tok        = (int32_t) cur_v->ne[0];
            const int32_t  n_slots      = is_rb ? (int32_t) store->src[1]->ne[0] : 1;
            const uint64_t cell_nb_slot = is_rb ? cell->nb[1] : 0;
            const uint64_t cell_nb_ch   = is_rb ? cell->nb[2] : (uint64_t) (nc - 1) * sizeof(float);
            const uint64_t cell_nb_seq  = is_rb ? cell->nb[3] : cell->nb[1];

            const char * kname = "kernel_convolve_decode_f32";
            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }

            ggml_metal_kargs_conv_decode dargs = {
                /*.ne01         =*/ op->ne[1],
                /*.nc           =*/ nc,
                /*.n_tok        =*/ n_tok,
                /*.n_slots      =*/ n_slots,
                /*.past_nb1     =*/ past->nb[1],
                /*.past_nb2     =*/ past->nb[2],
                /*.cur_nb0      =*/ cur_v->nb[0],
                /*.cur_nb1      =*/ cur_v->nb[1],
                /*.cur_nb2      =*/ cur_v->nb[2],
                /*.cell_nb_slot =*/ cell_nb_slot,
                /*.cell_nb_ch   =*/ cell_nb_ch,
                /*.cell_nb_seq  =*/ cell_nb_seq,
                /*.w_nb1        =*/ w->nb[1],
                /*.scale        =*/ ggml_get_op_params_f32(sc, 0),
                /*.has_res2     =*/ add2 != nullptr ? 1 : 0,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &dargs, sizeof(dargs), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(past),  1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cur_v), 2);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),     3);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(r1),    4);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(r2),    5);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cell),  6);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst),   7);

            const int nth  = 64;
            const int ntgx = (int) ((op->ne[1] + nth - 1) / nth);
            ggml_metal_encoder_dispatch_threadgroups(enc, ntgx, 1, (int) op->ne[2], nth, 1, 1);

            return n;
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_CONVOLVE_SILU_DEC) {
            return ggml_metal_encode_convolve_silu_dec(ctx, idx, fusion, n);
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_CONVOLVE_DYN_DEC) {
            ctx->count_fusions(fusion);

            const bool is_rb     = ctx->node(idx + 1)->op == GGML_OP_ARANGE;
            const int  store_idx = is_rb ? 4 : 1;

            const ggml_tensor * store   = ctx->node(idx + store_idx);
            const ggml_tensor * conv    = ctx->node(idx + store_idx + 1);
            const ggml_tensor * cont0   = ctx->node(idx + store_idx + 2);
            const ggml_tensor * mul0    = ctx->node(idx + store_idx + 3);
            const ggml_tensor * acc_end = ctx->node(idx + store_idx + 13);
            const ggml_tensor * add_res = ctx->node(idx + store_idx + 14);
            const ggml_tensor * sc      = ctx->node(idx + store_idx + 15);

            const ggml_tensor * past  = op->src[0];
            const ggml_tensor * cur_v = op->src[1];
            const ggml_tensor * cell  = is_rb ? store : store->src[1];
            const ggml_tensor * w     = conv->src[1];
            const bool m0_is_win = mul0->src[0] == cont0 ||
                (mul0->src[0]->op == GGML_OP_RESHAPE && mul0->src[0]->view_src == cont0);
            const ggml_tensor * tap0   = m0_is_win ? mul0->src[1] : mul0->src[0];
            const ggml_tensor * dyn_3d = tap0->src[0];
            const ggml_tensor * r1     = add_res->src[0] == acc_end ? add_res->src[1] : add_res->src[0];

            const int64_t  nc           = w->ne[0];
            const int32_t  n_tok        = (int32_t) cur_v->ne[0];
            const int32_t  n_slots      = is_rb ? (int32_t) store->src[1]->ne[0] : 1;
            const uint64_t cell_nb_slot = is_rb ? cell->nb[1] : 0;
            const uint64_t cell_nb_ch   = is_rb ? cell->nb[2] : (uint64_t) (nc - 1) * sizeof(float);
            const uint64_t cell_nb_seq  = is_rb ? cell->nb[3] : cell->nb[1];

            const char * kname = "kernel_convolve_dyn_decode_f32";
            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }

            ggml_metal_kargs_conv_dyn_decode dargs = {
                /*.ne01         =*/ op->ne[1],
                /*.nc           =*/ nc,
                /*.head_dim     =*/ (int32_t) (op->ne[1] / dyn_3d->ne[1]),
                /*.n_tok        =*/ n_tok,
                /*.n_slots      =*/ n_slots,
                /*.pad0         =*/ 0,
                /*.past_nb1     =*/ past->nb[1],
                /*.past_nb2     =*/ past->nb[2],
                /*.cur_nb0      =*/ cur_v->nb[0],
                /*.cur_nb1      =*/ cur_v->nb[1],
                /*.cur_nb2      =*/ cur_v->nb[2],
                /*.cell_nb_slot =*/ cell_nb_slot,
                /*.cell_nb_ch   =*/ cell_nb_ch,
                /*.cell_nb_seq  =*/ cell_nb_seq,
                /*.w_nb1        =*/ w->nb[1],
                /*.dyn_nb1      =*/ dyn_3d->nb[1],
                /*.dyn_nb2      =*/ dyn_3d->nb[2],
                /*.scale        =*/ ggml_get_op_params_f32(sc, 0),
                /*.pad1         =*/ 0,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &dargs, sizeof(dargs), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(past),   1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cur_v),  2);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),      3);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dyn_3d), 4);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(r1),     5);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cell),   6);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sc),     7);

            const int nth  = 64;
            const int ntgx = (int) ((op->ne[1] + nth - 1) / nth);
            ggml_metal_encoder_dispatch_threadgroups(enc, ntgx, 1, (int) op->ne[2], nth, 1, 1);

            return n;
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_ATTN_RES_MIX_NORM) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_attn_res_mix_norm(ctx, idx, n, false);
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_ATTN_RES_MIX) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_attn_res_mix(ctx, idx, n, false);
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_CONCAT_RMS_MM) {
            ctx->count_fusions(fusion);

            const ggml_tensor * a   = op->src[0];
            const ggml_tensor * b   = op->src[1];
            const ggml_tensor * rms = ctx->node(idx + 1);
            const ggml_tensor * mm  = ctx->node(idx + 2);
            const ggml_tensor * w   = mm->src[0];

            const ggml_type wt = w->type;
            const char * kname =
                wt == GGML_TYPE_F32  ? "kernel_concat_rms_mm_f32_f32"  :
                wt == GGML_TYPE_F16  ? "kernel_concat_rms_mm_f16_f32"  :
                wt == GGML_TYPE_Q8_0 ? "kernel_concat_rms_mm_q8_0_f32" :
                (ggml_metal_library_bf16_manual(lib) ? "kernel_concat_rms_mm_bf16e_f32"
                                                     : "kernel_concat_rms_mm_bf16_f32");

            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }

            ggml_metal_kargs_concat_rms_mm rargs = {
                /*.d      =*/ (int32_t) a->ne[0],
                /*.n_rows =*/ (int32_t) w->ne[1],
                /*.n_tok  =*/ (int32_t) a->ne[2],
                /*.eps    =*/ ggml_get_op_params_f32(rms, 0),
                /*.nb_a2  =*/ a->nb[2],
                /*.nb_b2  =*/ b->nb[2],
                /*.nb_w1  =*/ w->nb[1],
                /*.nb_d1  =*/ mm->nb[1],
            };

            const int sw   = ggml_metal_device_get_props(ctx->dev)->simd_width;
            const int nmax = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
            const int nsg  = std::min(4, std::min(std::max(1, nmax / sw), std::max(1, (int) ((rargs.d / 4 + sw - 1) / sw))));
            const int nth  = nsg * sw;

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &rargs, sizeof(rargs), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(a),  1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(b),  2);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),  3);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mm), 4);
            ggml_metal_encoder_dispatch_threadgroups(enc, rargs.n_rows, rargs.n_tok, 1, nth, 1, 1);

            return n;
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_CONCAT_RMS) {
            ctx->count_fusions(fusion);

            const ggml_tensor * a   = op->src[0];
            const ggml_tensor * b   = op->src[1];
            const ggml_tensor * rms = ctx->node(idx + 1);

            const ggml_metal_buffer_id bid_a   = ggml_metal_get_buffer_id(a);
            const ggml_metal_buffer_id bid_b   = ggml_metal_get_buffer_id(b);
            const ggml_metal_buffer_id bid_rms = ggml_metal_get_buffer_id(rms);

            const bool c4 = (op->ne[0] % 4 == 0) &&
                            (bid_a.offs   % 16 == 0) && (a->nb[1]   % 16 == 0) && (a->ne[2]   == 1 || a->nb[2]   % 16 == 0) &&
                            (bid_b.offs   % 16 == 0) && (b->nb[1]   % 16 == 0) && (b->ne[2]   == 1 || b->nb[2]   % 16 == 0) &&
                            (bid_rms.offs % 16 == 0) && (rms->nb[1] % 16 == 0) && (rms->ne[2] == 1 || rms->nb[2] % 16 == 0);

            const int32_t ne00 = c4 ? (int32_t) (op->ne[0] / 4) : (int32_t) op->ne[0];
            const ggml_metal_device_props * props = ggml_metal_device_get_props(ctx->dev);
            const bool use_1sg = ne00 <= props->simd_width;

            const char * kname = use_1sg
                ? (c4 ? "kernel_concat_rms_norm_f32_4_1sg" : "kernel_concat_rms_norm_f32_1sg")
                : (c4 ? "kernel_concat_rms_norm_f32_4"     : "kernel_concat_rms_norm_f32");
            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }

            ggml_metal_kargs_concat_rms_norm rargs = {
                /*.ne00   =*/ ne00,
                /*.ne01_a =*/ (int32_t) a->ne[1],
                /*.ne01_b =*/ (int32_t) b->ne[1],
                /*.nb_a1  =*/ a->nb[1],
                /*.nb_a2  =*/ a->nb[2],
                /*.nb_b1  =*/ b->nb[1],
                /*.nb_b2  =*/ b->nb[2],
                /*.nb_d1  =*/ rms->nb[1],
                /*.nb_d2  =*/ rms->nb[2],
                /*.eps    =*/ ggml_get_op_params_f32(rms, 0),
            };

            int nth = props->simd_width;
            if (!use_1sg) {
                const int nmax = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline),
                                          props->simd_width * props->simd_width);
                while (nth < ne00 && nth < nmax) {
                    nth *= 2;
                }
                nth = std::max(props->simd_width, (std::min(nth, nmax) / props->simd_width) * props->simd_width);
            }

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &rargs, sizeof(rargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_a,   1);
            ggml_metal_encoder_set_buffer  (enc, bid_b,   2);
            ggml_metal_encoder_set_buffer  (enc, bid_rms, 3);
            if (!use_1sg) {
                ggml_metal_encoder_set_threadgroup_memory_size(enc, (size_t) props->simd_width * sizeof(float), 0);
            }
            ggml_metal_encoder_dispatch_threadgroups(enc, (int) op->ne[1], (int) op->ne[2], 1, nth, 1, 1);

            return n;
        }
    }

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t dim = ((const int32_t *) op->op_params)[0];

    // a short state ahead of a transposed f32 view (the conv input of the recurrent models)
    const ggml_metal_device_props * props_cat = ggml_metal_device_get_props(ctx->dev);
    if ((props_cat->simd_width == 32 || props_cat->simd_width == 64) && !props_cat->has_unified_memory && dim == 0 &&
        op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
        nb0 == sizeof(float) && nb11 == sizeof(float) && nb10 > nb11 && ne00 <= 64 && ne10 >= 32 && ne1 >= 32 &&
        TOSH_ENV("TOSH_CONCAT_TRANSPOSE_DISABLE") == nullptr) {
        ggml_metal_kargs_concat args = {
            /*.ne00 =*/ ne00, /*.ne01 =*/ ne01, /*.ne02 =*/ ne02, /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00, /*.nb01 =*/ nb01, /*.nb02 =*/ nb02, /*.nb03 =*/ nb03,
            /*.ne10 =*/ ne10, /*.ne11 =*/ ne11, /*.ne12 =*/ ne12, /*.ne13 =*/ ne13,
            /*.nb10 =*/ nb10, /*.nb11 =*/ nb11, /*.nb12 =*/ nb12, /*.nb13 =*/ nb13,
            /*.ne0  =*/ ne0,  /*.ne1  =*/ ne1,  /*.ne2  =*/ ne2,  /*.ne3  =*/ ne3,
            /*.nb0  =*/ nb0,  /*.nb1  =*/ nb1,  /*.nb2  =*/ nb2,  /*.nb3  =*/ nb3,
            /*.dim  =*/ dim,
            /*.nc0  =*/ 1,
        };
        ggml_metal_pipeline_with_params pipeline = ggml_metal_library_get_pipeline(lib, "kernel_concat_t0_f32");
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(lib, "kernel_concat_t0_f32", "kernel_concat_t0_f32", nullptr);
        }
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*33*sizeof(float), 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (ne10 + 31)/32, (ne1 + 31)/32, ne2*ne3, 32, 8, 1);
        return 1;
    }

    const bool is_q = ggml_is_quantized(op->type);

    // for quantized types, concat is done at the block level (nb0 == type_size == block size)
    int32_t ne00_arg = ne00;
    int32_t ne10_arg = ne10;
    int32_t ne0_arg  = ne0;
    if (is_q) {
        const int32_t blck = ggml_blck_size(op->type);
        GGML_ASSERT(ne00 % blck == 0);
        GGML_ASSERT(ne10 % blck == 0);
        GGML_ASSERT(ne0  % blck == 0);
        ne00_arg = ne00/blck;
        ne10_arg = ne10/blck;
        ne0_arg  = ne0/blck;
    }

    int nth = std::min(256, ne0_arg);

    // when rows are small, we can batch them together in a single threadgroup
    int nrptg = 1;
    if (nth < 256) {
        nrptg = std::min((256 + nth - 1) / nth, ne1);
        if (nrptg * nth > 256) {
            nrptg = 256 / nth;
        }
    }

    const int nw0 = (ne1 + nrptg - 1) / nrptg;

    // split long rows across threadgroups when there are too few rows to fill the GPU
    const int64_t n_rows = (int64_t) nw0*ne2*ne3;

    int nc0 = 1;
    if (nrptg == 1) {
        nc0 = (int) std::max<int64_t>(1, std::min<int64_t>((ne0_arg + nth - 1)/nth, (GGML_METAL_MIN_THREADGROUPS + n_rows - 1)/n_rows));
    }

    ggml_metal_kargs_concat args = {
        /*.ne00 =*/ ne00_arg,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10_arg,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0_arg,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.dim  =*/ dim,
        /*.nc0  =*/ nc0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_concat(lib, op->type);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*nc0, ne2, ne3, nth, nrptg, 1);

    return 1;
}

int ggml_metal_op_repeat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // TODO: optimize for degenerate cases such as ggml_nelements(op->src[0]) == 1 and others

    auto pipeline = ggml_metal_library_get_pipeline_repeat(lib, op->type);

    ggml_metal_kargs_repeat args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_acc(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous_rows(op->src[1]));

    const size_t pnb1 = ((const int32_t *) op->op_params)[0];
    const size_t pnb2 = ((const int32_t *) op->op_params)[1];
    const size_t pnb3 = ((const int32_t *) op->op_params)[2];
    const size_t offs = ((const int32_t *) op->op_params)[3];

    const bool inplace = (bool) ((const int32_t *) op->op_params)[4];

    if (!inplace) {
        // run a separate kernel to cpy src->dst
        // not sure how to avoid this
        // TODO: make a simpler cpy_bytes kernel

        //const id<MTLComputePipelineState> pipeline = ctx->pipelines[GGML_METAL_PIPELINE_TYPE_CPY_F32_F32].obj;
        auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[0]->type, op->type, false);

        ggml_metal_kargs_cpy args = {
            /*.nk0  =*/ ne00,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.ne2  =*/ ne2,
            /*.ne3  =*/ ne3,
            /*.nb0  =*/ nb0,
            /*.nb1  =*/ nb1,
            /*.nb2  =*/ nb2,
            /*.nb3  =*/ nb3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

        // the cpy kernel copies one value per thread, so a long row takes several threadgroups
        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00);
        const int nw0 = (ne00 + nth - 1)/nth;

        ggml_metal_encoder_dispatch_threadgroups(enc, nw0*ne01, ne02, ne03, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    ggml_metal_kargs_bin args = {
        /*.ne00 =*/ ne10,
        /*.ne01 =*/ ne11,
        /*.ne02 =*/ ne12,
        /*.ne03 =*/ ne13,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ pnb1,
        /*.nb02 =*/ pnb2,
        /*.nb03 =*/ pnb3,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne10,
        /*.ne1  =*/ ne11,
        /*.ne2  =*/ ne12,
        /*.ne3  =*/ ne13,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ pnb1,
        /*.nb2  =*/ pnb2,
        /*.nb3  =*/ pnb3,
        /*.offs =*/ offs,
        /*.o1   =*/ { 0 },
    };

    auto pipeline = ggml_metal_library_get_pipeline_bin_one(lib, GGML_OP_ADD);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    int nth = 1;

    while (2*nth < args.ne0 && nth < nth_max) {
        nth *= 2;
    }

    ggml_metal_encoder_dispatch_threadgroups(enc, ne11, ne12, ne13, nth, 1, 1);

    return 1;
}

// sigmoid -> mul -> add [-> add]: a gated shared expert joining the routed sum and the residual. Three
// small dispatches per MoE layer become one; unified memory keeps the separate ones, unmeasured there.
int ggml_metal_op_tosh_gate_add(ggml_metal_op_t ctx, int idx) {
    static const bool disabled = TOSH_ENV("TOSH_GATE_ADD_FUSION_DISABLE") != nullptr;
    if (disabled || !ctx->use_fusion() || idx + 2 >= ctx->n_nodes() ||
        ggml_metal_device_get_props(ctx->dev)->has_unified_memory) {
        return 0;
    }

    ggml_tensor * sig = ctx->node(idx);
    ggml_tensor * mul = ctx->node(idx + 1);
    ggml_tensor * add = ctx->node(idx + 2);
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
        mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD) {
        return 0;
    }

    ggml_tensor * g = sig->src[0];
    ggml_tensor * x = mul->src[0] == sig ? mul->src[1] : mul->src[1] == sig ? mul->src[0] : nullptr;
    ggml_tensor * y = add->src[0] == mul ? add->src[1] : add->src[1] == mul ? add->src[0] : nullptr;
    if (!x || !y) {
        return 0;
    }
    if ((mul->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (add->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (sig->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || (mul->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return 0;
    }
    if (ggml_metal_fb_residual_armed(ctx->dev, mul)) {
        return 0;
    }
    const bool y_armed = ggml_metal_fb_residual_armed(ctx->dev, y);

    int n_fuse = 3;
    ggml_tensor * dst = add;
    ggml_tensor * r   = nullptr;
    bool r_armed = false;
    if (idx + 3 < ctx->n_nodes() && ctx->node(idx + 3)->op == GGML_OP_ADD && ctx->has_n_uses(idx + 2, 1) &&
        (add->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && (ctx->node(idx + 3)->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
        !ggml_metal_fb_residual_armed(ctx->dev, add)) {
        ggml_tensor * add2 = ctx->node(idx + 3);
        ggml_tensor * res  = add2->src[0] == add ? add2->src[1] : add2->src[1] == add ? add2->src[0] : nullptr;
        const bool res_armed = res != nullptr && ggml_metal_fb_residual_armed(ctx->dev, res);
        if (res && res != add && !(y_armed && res_armed) && ggml_are_same_shape(res, add2) && ggml_are_same_shape(add2, add) &&
            res->type == GGML_TYPE_F32 && ggml_is_contiguous(res)) {
            n_fuse  = 4;
            dst     = add2;
            r       = res;
            r_armed = res_armed;
        }
    }

    auto f32c = [](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && (uintptr_t) t->data % 16 == 0;
    };
    // the inputs the kernel streams may share dst's memory only in place; g is read across rows
    auto apart = [dst](const ggml_tensor * t) { return t->data == dst->data || !ggml_metal_ranges_overlap(t, dst); };

    const bool ok =
        f32c(g) && f32c(sig) && f32c(x) && f32c(mul) && f32c(y) && f32c(add) && f32c(dst) && (!r || f32c(r)) &&
        g->ne[0] == 1 && ggml_are_same_shape(g, sig) &&
        ggml_are_same_shape(x, mul) && ggml_are_same_shape(y, add) && ggml_are_same_shape(mul, add) &&
        g->ne[1] == x->ne[1] && g->ne[2] == x->ne[2] && g->ne[3] == x->ne[3] &&
        x->ne[0] % 4 == 0 &&
        ctx->has_n_uses(idx, 1) && ctx->has_n_uses(idx + 1, 1) &&
        !ggml_metal_ranges_overlap(g, dst) && apart(x) && apart(y) && (!r || apart(r));
    if (!ok) {
        return 0;
    }

    auto pipeline = ggml_metal_library_get_pipeline(ctx->lib, "tosh_gate_add_f32");
    if (!pipeline.pipeline) {
        pipeline = ggml_metal_library_compile_pipeline(ctx->lib, "tosh_gate_add_f32", "tosh_gate_add_f32", nullptr);
    }
    if (!pipeline.pipeline) {
        return 0;
    }

    for (int i = 1; i < n_fuse; ++i) {
        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
            ggml_metal_op_concurrency_reset(ctx);
            break;
        }
    }

    const ggml_metal_buffer_id bid_y = ggml_metal_get_buffer_id(y);
    ggml_metal_buffer_id bid_peers[3] = { bid_y, bid_y, bid_y };
    bool peer_f16 = false;
    int  n_peers  = 0;
    if (y_armed) {
        n_peers = ggml_metal_fb_residual_take_n_ex(ctx->dev, y, bid_peers, 3, &peer_f16);
    } else if (r_armed) {
        n_peers = ggml_metal_fb_residual_take_n_ex(ctx->dev, r, bid_peers, 3, &peer_f16);
    }

    struct {
        int32_t ne0_4;
        int32_t n_4;
        int32_t has_res;
        int32_t has_peer;
    } args = {
        (int32_t) (x->ne[0]/4),
        (int32_t) (ggml_nelements(dst)/4),
        r ? 1 : 0,
        n_peers | (peer_f16 ? 4 : 0),
    };

    ggml_metal_encoder_t enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(g),       1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),       2);
    ggml_metal_encoder_set_buffer  (enc, bid_y,                             3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(r ? r : y), 4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst),     5);
    ggml_metal_encoder_set_buffer  (enc, bid_peers[0],                      6);
    ggml_metal_encoder_set_buffer  (enc, bid_peers[1],                      7);
    ggml_metal_encoder_set_buffer  (enc, bid_peers[2],                      8);

    const int nth = 256;
    ggml_metal_encoder_dispatch_threadgroups(enc, (args.n_4 + nth - 1)/nth, 1, 1, nth, 1, 1);

    return n_fuse;
}

static int ggml_metal_op_sig_scale_hc_post(ggml_metal_op_t ctx, int idx, int n, const ggml_metal_fusion * fusion) {
    ctx->count_fusions(fusion);

    const ggml_tensor * op      = ctx->node(idx);
    const bool          has_pre = (n == 4);
    const ggml_tensor * sc      = ctx->node(idx + (has_pre ? 2 : 1));
    const ggml_tensor * hc      = ctx->node(idx + (has_pre ? 3 : 2));
    const ggml_tensor * raw     = op->src[0];
    const ggml_tensor * x       = hc->src[0];
    const ggml_tensor * res     = hc->src[1];

    const char * kname = "kernel_dsv4_hc_post_nocomb_sig_f32";
    auto pipeline = ggml_metal_library_get_pipeline(ctx->lib, kname);
    if (!pipeline.pipeline) {
        pipeline = ggml_metal_library_compile_pipeline(ctx->lib, kname, kname, nullptr);
    }

    ggml_metal_buffer_id bid_x = ggml_metal_get_buffer_id(x);
    ggml_metal_buffer_id bid_peers[3] = { bid_x, bid_x, bid_x };
    bool peer_f16 = false;
    const int n_peers = ggml_metal_fb_residual_take_n_ex(ctx->dev, x, bid_peers, 3, &peer_f16);

    ggml_metal_kargs_dsv4_hc_post_sig hargs = {
        /*.n_embd     =*/ (int32_t) x->ne[0],
        /*.n_tokens   =*/ (int32_t) x->ne[1],
        /*.nb_x0      =*/ x->nb[0],
        /*.nb_x1      =*/ x->nb[1],
        /*.nb_r0      =*/ res->nb[0],
        /*.nb_r1      =*/ res->nb[1],
        /*.nb_r2      =*/ res->nb[2],
        /*.nb_p0      =*/ raw->nb[0],
        /*.nb_p1      =*/ raw->nb[1],
        /*.nb_d0      =*/ hc->nb[0],
        /*.nb_d1      =*/ hc->nb[1],
        /*.nb_d2      =*/ hc->nb[2],
        /*.pre_scale  =*/ has_pre ? ggml_get_op_params_f32(op, 0) : 1.0f,
        /*.post_scale =*/ ggml_get_op_params_f32(sc, 0),
        /*.has_peer   =*/ n_peers | (peer_f16 ? 4 : 0),
    };

    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes   (ctx->enc, &hargs, sizeof(hargs), 0);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_x, 1);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(res), 2);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(raw), 3);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(hc),  4);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_peers[0], 5);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_peers[1], 6);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_peers[2], 7);

    const int nth = 128;
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (hargs.n_embd + nth - 1)/nth, hargs.n_tokens, 1, nth, 1, 1);

    return n;
}

static int ggml_metal_op_hc_post_norm_mul(ggml_metal_op_t ctx, int idx, int n, const ggml_metal_fusion * fusion) {
    ctx->count_fusions(fusion);

    const ggml_tensor * op      = ctx->node(idx);
    const bool          has_pre = (n == 6);
    const int           hc_pos  = has_pre ? 3 : 2;
    const ggml_tensor * sc      = ctx->node(idx + (has_pre ? 2 : 1));
    const ggml_tensor * hc      = ctx->node(idx + hc_pos);
    const ggml_tensor * rn      = ctx->node(idx + hc_pos + 1);
    const ggml_tensor * mw      = ctx->node(idx + hc_pos + 2);
    const ggml_tensor * raw     = op->src[0];
    const ggml_tensor * x       = hc->src[0];
    const ggml_tensor * res     = hc->src[1];
    const ggml_tensor * w       = mw->src[0] == rn ? mw->src[1] : mw->src[0];

    ggml_metal_buffer_id bid_x   = ggml_metal_get_buffer_id(x);
    ggml_metal_buffer_id bid_res = ggml_metal_get_buffer_id(res);
    ggml_metal_buffer_id bid_raw = ggml_metal_get_buffer_id(raw);
    ggml_metal_buffer_id bid_w   = ggml_metal_get_buffer_id(w);
    ggml_metal_buffer_id bid_hc  = ggml_metal_get_buffer_id(hc);
    ggml_metal_buffer_id bid_mw  = ggml_metal_get_buffer_id(mw);

    ggml_metal_buffer_id bid_peers[3] = { bid_x, bid_x, bid_x };
    bool peer_f16 = false;
    const int n_peers = ggml_metal_fb_residual_take_n_ex(ctx->dev, x, bid_peers, 3, &peer_f16);

    const size_t p_align = peer_f16 ? 8 : 16;
    bool peers_aligned = true;
    for (int p = 0; p < n_peers; ++p) {
        if (bid_peers[p].offs % p_align != 0) {
            peers_aligned = false;
        }
    }

    const bool c4 = (x->ne[0] % 4 == 0) && peers_aligned &&
                    (bid_x.offs   % 16 == 0) && (x->ne[1]   == 1 || x->nb[1]   % 16 == 0) &&
                    (bid_res.offs % 16 == 0) && (res->nb[1] % 16 == 0) && (res->ne[2] == 1 || res->nb[2] % 16 == 0) &&
                    (bid_w.offs   % 16 == 0) && (w->ne[1]   == 1 || w->nb[1]   % 16 == 0) && (w->ne[2]   == 1 || w->nb[2]   % 16 == 0) &&
                    (bid_hc.offs  % 16 == 0) && (hc->nb[1]  % 16 == 0) && (hc->ne[2]  == 1 || hc->nb[2]  % 16 == 0) &&
                    (bid_mw.offs  % 16 == 0) && (mw->nb[1]  % 16 == 0) && (mw->ne[2]  == 1 || mw->nb[2]  % 16 == 0);

    const char * kname = c4 ? "kernel_dsv4_hc_post_norm_mul_f32_4" : "kernel_dsv4_hc_post_norm_mul_f32";
    auto pipeline = ggml_metal_library_get_pipeline(ctx->lib, kname);
    if (!pipeline.pipeline) {
        pipeline = ggml_metal_library_compile_pipeline(ctx->lib, kname, kname, nullptr);
    }

    const int32_t ne00_t = c4 ? (int32_t) (x->ne[0] / 4) : (int32_t) x->ne[0];
    const ggml_metal_device_props * props = ggml_metal_device_get_props(ctx->dev);
    const int sgw  = props->simd_width;
    const int nmax = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), sgw * sgw);
    int nth = sgw;
    while (nth < ne00_t && nth < nmax) {
        nth *= 2;
    }
    nth = std::max(sgw, (std::min(nth, nmax) / sgw) * sgw);
    nth = std::min(nth, 256);

    ggml_metal_kargs_dsv4_hc_post_norm hargs = {
        /*.n_embd     =*/ (int32_t) x->ne[0],
        /*.ne00_t     =*/ ne00_t,
        /*.n_tokens   =*/ (int32_t) x->ne[1],
        /*.has_peer   =*/ n_peers | (peer_f16 ? 4 : 0),
        /*.w_ne1      =*/ (int32_t) w->ne[1],
        /*.w_ne2      =*/ (int32_t) w->ne[2],
        /*.nb_x1      =*/ x->nb[1],
        /*.nb_r1      =*/ res->nb[1],
        /*.nb_r2      =*/ res->nb[2],
        /*.nb_p0      =*/ raw->nb[0],
        /*.nb_p1      =*/ raw->nb[1],
        /*.nb_d1      =*/ hc->nb[1],
        /*.nb_d2      =*/ hc->nb[2],
        /*.nb_w1      =*/ w->nb[1],
        /*.nb_w2      =*/ w->nb[2],
        /*.nb_xn1     =*/ mw->nb[1],
        /*.nb_xn2     =*/ mw->nb[2],
        /*.pre_scale  =*/ has_pre ? ggml_get_op_params_f32(op, 0) : 1.0f,
        /*.post_scale =*/ ggml_get_op_params_f32(sc, 0),
        /*.eps        =*/ ggml_get_op_params_f32(rn, 0),
        /*.pad0       =*/ 0,
    };

    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes   (ctx->enc, &hargs, sizeof(hargs), 0);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_x,        1);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_res,      2);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_raw,      3);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_w,        4);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_hc,       5);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_mw,       6);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_peers[0], 7);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_peers[1], 8);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_peers[2], 9);
    ggml_metal_encoder_set_threadgroup_memory_size(ctx->enc, (size_t) sgw * sizeof(float), 0);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, 4, hargs.n_tokens, 1, nth, 1, 1);

    return n;
}

static int ggml_metal_op_hc_up_pre_gated(ggml_metal_op_t ctx, int idx, int n, const ggml_metal_fusion * fusion) {
    const ggml_metal_device_props * props = ggml_metal_device_get_props(ctx->dev);
    if (props->simd_width != 64 || !props->wave64_decode) {
        return 0;
    }

    const ggml_tensor * sc   = ctx->node(idx);
    const ggml_tensor * mm   = ctx->node(idx + 2);
    const ggml_tensor * pre  = ctx->node(idx + 3);
    const ggml_tensor * lo   = sc->src[0];
    const ggml_tensor * w_up = mm->src[0];
    const ggml_tensor * xn   = pre->src[0];

    const ggml_type wt = w_up->type;
    const char * tname =
        wt == GGML_TYPE_Q4_K ? "q4_K" :
        wt == GGML_TYPE_Q5_K ? "q5_K" :
        wt == GGML_TYPE_Q6_K ? "q6_K" :
        wt == GGML_TYPE_Q8_0 ? "q8_0" :
        wt == GGML_TYPE_F32  ? "f32"  :
        wt == GGML_TYPE_F16  ? "f16"  :
        wt == GGML_TYPE_BF16 ? "bf16e" : nullptr;
    if (!tname) {
        return 0;
    }

    const bool align = props->needs_aligned_loads;
    const bool uses_align = (wt == GGML_TYPE_Q6_K || wt == GGML_TYPE_Q8_0);
    char base[96], name[128];
    snprintf(base, sizeof(base), "kernel_hc_up_pre_gated_%s_w64", tname);
    if (uses_align) {
        snprintf(name, sizeof(name), "%s_al=%d", base, align ? 1 : 0);
    } else {
        snprintf(name, sizeof(name), "%s", base);
    }

    auto pipeline = ggml_metal_library_get_pipeline(ctx->lib, name);
    if (!pipeline.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        if (uses_align) {
            ggml_metal_cv_set_bool(cv, align, FC_DENSE_GU_W64 + 0);
        }
        pipeline = ggml_metal_library_compile_pipeline(ctx->lib, base, name, cv);
        ggml_metal_cv_free(cv);
    }
    if (!pipeline.pipeline) {
        return 0;
    }

    ctx->count_fusions(fusion);

    ggml_metal_kargs_hc_up_pre_gated hargs = {
        /*.lr        =*/ (int32_t) w_up->ne[0],
        /*.n_embd    =*/ (int32_t) xn->ne[0],
        /*.n_tokens  =*/ (int32_t) lo->ne[1],
        /*.pad0      =*/ 0,
        /*.nb_w1     =*/ w_up->nb[1],
        /*.nb_lo1    =*/ lo->nb[1],
        /*.nb_xn1    =*/ xn->nb[1],
        /*.nb_xn2    =*/ xn->nb[2],
        /*.nb_d1     =*/ pre->nb[1],
        /*.in_scale  =*/ ggml_get_op_params_f32(sc, 0),
        /*.pre_scale =*/ ggml_get_op_params_f32(pre, 0),
    };

    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes   (ctx->enc, &hargs, sizeof(hargs), 0);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(w_up), 1);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(lo),   2);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(xn),   3);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(pre),  4);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, hargs.n_embd, hargs.n_tokens, 1, 64, 1, 1);

    return n;
}

int ggml_metal_op_unary(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    // unary-anchored fusions: TOPK_MOE, HC_POST_NORM_MUL, SIG_SCALE_HC_POST, UNARY_MUL
    if (op->op == GGML_OP_UNARY && ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_TOPK_MOE) {
            return ggml_metal_op_topk_moe(ctx, idx);
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_HC_POST_NORM_MUL) {
            return ggml_metal_op_hc_post_norm_mul(ctx, idx, n, fusion);
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SIG_SCALE_HC_POST) {
            return ggml_metal_op_sig_scale_hc_post(ctx, idx, n, fusion);
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_UNARY_MUL) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_unary_mul(ctx, idx, n, false);
        }
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_unary args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
        /*.slope =*/ 0.0,
        /*.scale =*/ 0.0,
        /*.bias  =*/ 0.0,
        /*.val   =*/ 0.0,
        /*.min   =*/ 0.0,
        /*.max   =*/ 0.0,
        /*.pre   =*/ 1.0,
        /*.post  =*/ 1.0,
    };

    // SITU, SIG_SCALE_HC_POST, or SCALE + SILU/SIGMOID [+ SCALE] in one pass
    int n_fuse = 1;
    const ggml_tensor * act = op;
    if (op->op == GGML_OP_SCALE && ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_HC_POST_NORM_MUL) {
            return ggml_metal_op_hc_post_norm_mul(ctx, idx, n, fusion);
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SIG_SCALE_HC_POST) {
            return ggml_metal_op_sig_scale_hc_post(ctx, idx, n, fusion);
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_HC_UP_PRE_GATED) {
            const int consumed = ggml_metal_op_hc_up_pre_gated(ctx, idx, n, fusion);
            if (consumed > 0) {
                return consumed;
            }
            // Fall back to SCALE + SILU on non-wave64 devices so HC_UP_PRE_GATED never shadows SCALE_UNARY.
            const ggml_op su_ops[2] = { GGML_OP_SCALE, GGML_OP_UNARY };
            const ggml_tensor * u = ctx->node(idx + 1);
            if (ctx->can_fuse(idx, su_ops, 2) &&
                op->type == GGML_TYPE_F32 && u->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(op) && ggml_is_contiguous(u) && u->src[0] == op &&
                (!ggml_metal_ranges_overlap(u, op->src[0]) || (ggml_is_contiguous(op->src[0]) && u->data == op->src[0]->data))) {
                n_fuse    = 2;
                act       = u;
                args.pre  = ggml_get_op_params_f32(op, 0);
                args.post = 1.0f;
                bid_dst   = ggml_metal_get_buffer_id(u);
                if (!ggml_metal_op_concurrency_check(ctx, u)) {
                    ggml_metal_op_concurrency_reset(ctx);
                }
            }
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SITU) {
            ctx->count_fusions(fusion);

            const bool has_lb = n == 9;
            const ggml_tensor * s1   = op;
            const ggml_tensor * s2   = ctx->node(idx + 2);
            const ggml_tensor * m1   = ctx->node(idx + 4);
            const ggml_tensor * gate = s1->src[0];
            const ggml_tensor * up   = has_lb ? ctx->node(idx + 5)->src[0] : (ctx->node(idx + 5)->src[0] == m1 ? ctx->node(idx + 5)->src[1] : ctx->node(idx + 5)->src[0]);
            const ggml_tensor * dst  = ctx->node(idx + n - 1);

            const ggml_metal_buffer_id bid_g = ggml_metal_get_buffer_id(gate);
            const ggml_metal_buffer_id bid_u = ggml_metal_get_buffer_id(up);
            const ggml_metal_buffer_id bid_d = ggml_metal_get_buffer_id(dst);

            const bool c4 = (dst->ne[0] % 4 == 0) &&
                            (bid_g.offs % 16 == 0) && (gate->ne[1] == 1 || gate->nb[1] % 16 == 0) && (gate->ne[2] == 1 || gate->nb[2] % 16 == 0) &&
                            (bid_u.offs % 16 == 0) && (up->ne[1]   == 1 || up->nb[1]   % 16 == 0) && (up->ne[2]   == 1 || up->nb[2]   % 16 == 0) &&
                            (bid_d.offs % 16 == 0) && (dst->ne[1]  == 1 || dst->nb[1]  % 16 == 0) && (dst->ne[2]  == 1 || dst->nb[2]  % 16 == 0);

            const char * kname = c4 ? "kernel_situ_f32_4" : "kernel_situ_f32";
            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }

            const int32_t ne0_t = c4 ? (int32_t) (dst->ne[0] / 4) : (int32_t) dst->ne[0];
            ggml_metal_kargs_situ sargs = {
                /*.ne0      =*/ ne0_t,
                /*.ne1      =*/ (int32_t) dst->ne[1],
                /*.ne2      =*/ (int32_t) dst->ne[2],
                /*.has_lb   =*/ has_lb ? 1 : 0,
                /*.nb_g1    =*/ gate->nb[1],
                /*.nb_g2    =*/ gate->nb[2],
                /*.nb_u1    =*/ up->nb[1],
                /*.nb_u2    =*/ up->nb[2],
                /*.nb_d1    =*/ dst->nb[1],
                /*.nb_d2    =*/ dst->nb[2],
                /*.inv_beta =*/ ggml_get_op_params_f32(s1, 0),
                /*.beta     =*/ ggml_get_op_params_f32(s2, 0),
                /*.inv_lb   =*/ has_lb ? ggml_get_op_params_f32(ctx->node(idx + 5), 0) : 1.0f,
                /*.lb       =*/ has_lb ? ggml_get_op_params_f32(ctx->node(idx + 7), 0) : 1.0f,
            };

            const int nth = std::min(256, std::max(1, (int) ne0_t));
            const int nk0 = (ne0_t + nth - 1) / nth;

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &sargs, sizeof(sargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_g, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_u, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_d, 3);
            ggml_metal_encoder_dispatch_threadgroups(enc, nk0 * (int) dst->ne[1], (int) dst->ne[2], 1, nth, 1, 1);

            return n;
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_RELU_CLAMP_SQR) {
            ctx->count_fusions(fusion);
            const ggml_tensor * dst = ctx->node(idx + n - 1);
            for (int i = 1; i < n; ++i) {
                if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
                    ggml_metal_op_concurrency_reset(ctx);
                    break;
                }
            }
            args.pre  = ggml_get_op_params_f32(op, 0);
            args.post = ggml_get_op_params_f32(ctx->node(idx + 2), 0);
            bid_dst   = ggml_metal_get_buffer_id(dst);

            const bool is_c4 = (ne00 % 4 == 0) &&
                               (bid_src0.offs % 16 == 0) && (bid_dst.offs % 16 == 0) &&
                               (ne01 == 1 || nb01 % 16 == 0) && (ne02 == 1 || nb02 % 16 == 0) && (ne03 == 1 || nb03 % 16 == 0) &&
                               (ne1  == 1 || nb1  % 16 == 0) && (ne2  == 1 || nb2  % 16 == 0) && (ne3  == 1 || nb3  % 16 == 0);
            const bool is_cnt = ggml_is_contiguous(op->src[0]) && ggml_nelements(op) < 32768;

            const char * base = is_c4 ? "kernel_unary_f32_f32_4" : "kernel_unary_f32_f32";
            char kname[128];
            snprintf(kname, sizeof(kname), "%s_op=%d_cnt=%d", base, OP_UNARY_NUM_RELU_CLAMP_SQR, is_cnt ? 1 : 0);
            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                ggml_metal_cv_t cv = ggml_metal_cv_init();
                ggml_metal_cv_set_int16(cv, OP_UNARY_NUM_RELU_CLAMP_SQR, FC_UNARY + 0);
                ggml_metal_cv_set_bool (cv, is_cnt,                      FC_UNARY + 1);
                pipeline = ggml_metal_library_compile_pipeline(lib, base, kname, cv);
                ggml_metal_cv_free(cv);
            }

            if (is_c4) {
                args.ne00 = ne00 / 4;
                args.ne0  = ne0  / 4;
            }

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

            if (is_cnt) {
                const int nelem = is_c4 ? (int) (ggml_nelements(op) / 4) : (int) ggml_nelements(op);
                const int nth = MIN(256, nelem);
                ggml_metal_encoder_dispatch_threadgroups(enc, (nelem + nth - 1) / nth, 1, 1, nth, 1, 1);
            } else {
                const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
                const int nth = MIN(args.ne00, nth_max);
                const int nk0 = (args.ne00 + nth - 1) / nth;
                ggml_metal_encoder_dispatch_threadgroups(enc, nk0 * ne01, ne02, ne03, nth, 1, 1);
            }

            return n;
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SCALE_UNARY) {
            n_fuse = n;
            ctx->count_fusions(fusion);
            act       = ctx->node(idx + 1);
            args.pre  = ggml_get_op_params_f32(op, 0);
            args.post = n_fuse == 3 ? ggml_get_op_params_f32(ctx->node(idx + 2), 0) : 1.0f;
            bid_dst   = ggml_metal_get_buffer_id(ctx->node(idx + n_fuse - 1));
            for (int i = 1; i < n_fuse; ++i) {
                if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
                    ggml_metal_op_concurrency_reset(ctx);
                    break;
                }
            }
        }
    }

    if (op->op == GGML_OP_LEAKY_RELU) {
        args.slope = ggml_get_op_params_f32(op, 0);
    }

    if (op->op == GGML_OP_SCALE) {
        args.scale = ggml_get_op_params_f32(op, 0);
        args.bias  = ggml_get_op_params_f32(op, 1);
    }

    if (op->op == GGML_OP_FILL) {
        args.val = ggml_get_op_params_f32(op, 0);
    }

    if (op->op == GGML_OP_CLAMP) {
        args.min = ggml_get_op_params_f32(op, 0);
        args.max = ggml_get_op_params_f32(op, 1);
    }

    if (op->op == GGML_OP_UNARY && ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU) {
        args.slope = ggml_get_op_params_f32(op, 1); // alpha_n
        args.scale = ggml_get_op_params_f32(op, 2); // alpha_p
        args.bias  = ggml_get_op_params_f32(op, 3); // beta
        args.val   = ggml_get_op_params_f32(op, 4); // eps
    }

    ggml_tensor act_desc = *act;
    act_desc.src[0] = op->src[0];
    if (n_fuse > 1) {
        act_desc.data = ctx->node(idx + n_fuse - 1)->data;
    }
    auto pipeline = ggml_metal_library_get_pipeline_unary(lib, &act_desc);

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne0  = ne0/4;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    if (pipeline.cnt) {
        const int n = pipeline.c4 ? ggml_nelements(op)/4 : ggml_nelements(op);

        const int nth = MIN(256, n);

        ggml_metal_encoder_dispatch_threadgroups(enc, (n + nth - 1)/nth, 1, 1, nth, 1, 1);
    } else {
        const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
        const int nth = MIN(args.ne00, nth_max);
        const int nk0 = (args.ne00 + nth - 1)/nth;

        ggml_metal_encoder_dispatch_threadgroups(enc, nk0*ne01, ne02, ne03, nth, 1, 1);
    }

    return n_fuse;
}

int ggml_metal_op_glu(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    if (op->src[1]) {
        GGML_ASSERT(ggml_are_same_shape(op->src[0], op->src[1]));
    }

    auto pipeline = ggml_metal_library_get_pipeline_glu(lib, op);

    const int32_t swp = ggml_get_op_params_i32(op, 1);
    const float alpha = ggml_get_op_params_f32(op, 2);
    const float limit = ggml_get_op_params_f32(op, 3);

    const int32_t i00 = swp ? ne0 : 0;
    const int32_t i10 = swp ? 0 : ne0;

    ggml_metal_kargs_glu args = {
        /*.ne00 =*/ ne00,
        /*.nb01 =*/ nb01,
        /*.ne10 =*/ op->src[1] ? ne10 : ne00,
        /*.nb11 =*/ op->src[1] ? nb11 : nb01,
        /*.ne0  =*/ ne0,
        /*.nb1  =*/ nb1,
        /*.i00  =*/ op->src[1] ? 0 : i00,
        /*.i10  =*/ op->src[1] ? 0 : i10,
        /*.alpha=*/ alpha,
        /*.limit=*/ limit
    };

    const int64_t nrows = ggml_nrows(op->src[0]);

    // split each row over several threadgroups: with a single row (decode) one threadgroup would run on one GPU core
    const int32_t nth = std::max(1, std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), std::min(256, ne0)));
    const int32_t nk  = (ne0 + nth - 1)/nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    if (op->src[1]) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    } else {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 2);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, nk, nrows, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_sum(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op  = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const uint64_t n = (uint64_t) ggml_nelements(op->src[0]);

    ggml_metal_kargs_sum args = {
        /*.np =*/ n,
    };

    auto pipeline = ggml_metal_library_get_pipeline_sum(lib, op);

    const int nw = ggml_metal_device_get_props(ctx->dev)->simd_width;

    int nth = nw;

    while (nth < (int) n && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, (int) n);

    const int nsg = (nth + nw - 1) / nw;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, GGML_PAD(nsg * sizeof(float), 16), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_sum_rows(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_sum_rows args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_sum_rows(lib, op);

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne0  = ne0/4;
    }

    int nth = 32; // SIMD width

    while (nth < args.ne00 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, (int) args.ne00);

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    if (ne00 <= N_SHORT_ROW_NCOLS) {
        const int nth = 256;

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01*ne02 + nth - 1)/nth, 1, ne03, nth, 1, 1);

        return 1;
    }

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_cumsum(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline_blk = ggml_metal_library_get_pipeline_cumsum_blk(lib, op);

    int nth = 1;
    while (nth < ne00 && 2*nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_blk)) {
        nth *= 2;
    }

    GGML_ASSERT(ne00 <= nth*nth);

    const int64_t net0 = (ne00 + nth - 1) / nth;
    const int64_t net1 = ne01;
    const int64_t net2 = ne02;
    const int64_t net3 = ne03;

    const uint64_t nbt0 = sizeof(float);
    const uint64_t nbt1 = net0*nbt0;
    const uint64_t nbt2 = net1*nbt1;
    const uint64_t nbt3 = net2*nbt2;

    // one float per lane of the real simd width (64 on wave64)
    const size_t smem = GGML_PAD(ggml_metal_device_get_props(ctx->dev)->simd_width*sizeof(float), 16);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += ggml_nbytes(op);

    {
        ggml_metal_kargs_cumsum_blk args = {
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.net0 =*/ net0,
            /*.net1 =*/ net1,
            /*.net2 =*/ net2,
            /*.net3 =*/ net3,
            /*.nbt0 =*/ nbt0,
            /*.nbt1 =*/ nbt1,
            /*.nbt2 =*/ nbt2,
            /*.nbt3 =*/ nbt3,
            /*.outb =*/ ne00 > nth,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline_blk);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, net0*ne01, ne02, ne03, nth, 1, 1);
    }

    if (ne00 > nth) {
        ggml_metal_op_concurrency_reset(ctx);

        {
            ggml_metal_kargs_cumsum_blk args = {
                /*.ne00 =*/ net0,
                /*.ne01 =*/ net1,
                /*.ne02 =*/ net2,
                /*.ne03 =*/ net3,
                /*.nb00 =*/ nbt0,
                /*.nb01 =*/ nbt1,
                /*.nb02 =*/ nbt2,
                /*.nb03 =*/ nbt3,
                /*.net0 =*/ net0,
                /*.net1 =*/ net1,
                /*.net2 =*/ net2,
                /*.net3 =*/ net3,
                /*.nbt0 =*/ nbt0,
                /*.nbt1 =*/ nbt1,
                /*.nbt2 =*/ nbt2,
                /*.nbt3 =*/ nbt3,
                /*.outb =*/ false,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline_blk);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 3);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, net1, net2, net3, nth, 1, 1);
        }

        ggml_metal_op_concurrency_reset(ctx);

        {
            auto pipeline_add = ggml_metal_library_get_pipeline_cumsum_add(lib, op);

            ggml_metal_kargs_cumsum_add args = {
                /*.ne00 =*/ ne00,
                /*.ne01 =*/ ne01,
                /*.ne02 =*/ ne02,
                /*.ne03 =*/ ne03,
                /*.nb00 =*/ nb00,
                /*.nb01 =*/ nb01,
                /*.nb02 =*/ nb02,
                /*.nb03 =*/ nb03,
                /*.net0 =*/ net0,
                /*.net1 =*/ net1,
                /*.net2 =*/ net2,
                /*.net3 =*/ net3,
                /*.nbt0 =*/ nbt0,
                /*.nbt1 =*/ nbt1,
                /*.nbt2 =*/ nbt2,
                /*.nbt3 =*/ nbt3,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline_add);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);

            ggml_metal_encoder_dispatch_threadgroups(enc, net0*ne01, ne02, ne03, nth, 1, 1);
        }
    }

    return 1;
}

int ggml_metal_op_get_rows(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_CONVOLVE_SILU_DEC) {
            return ggml_metal_encode_convolve_silu_dec(ctx, idx, fusion, n);
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_CONVOLVE_SILU_REPLAY) {
            ctx->count_fusions(fusion);

            const ggml_tensor * cat  = ctx->node(idx + 1);
            const ggml_tensor * cpy  = ctx->node(idx + 2);
            const ggml_tensor * conv = ctx->node(idx + 4);
            const ggml_tensor * silu = ctx->node(idx + 5);

            const ggml_tensor * hist     = op->src[0];
            const ggml_tensor * win_cols = op->src[1];
            const ggml_tensor * x        = cat->src[1];
            const ggml_tensor * hist_dst = cpy->src[1];
            const ggml_tensor * w        = conv->src[1];

            const char * kname = "kernel_convolve_silu_replay_f32";
            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }

            ggml_metal_kargs_conv_silu_replay rargs = {
                /*.channels  =*/ (int32_t) hist->ne[0],
                /*.n_conv    =*/ (int32_t) win_cols->ne[0],
                /*.n_tok     =*/ (int32_t) x->ne[1],
                /*.n_dst     =*/ (int32_t) hist_dst->ne[1],
                /*.n_hist    =*/ (int32_t) hist->ne[1],
                /*._pad      =*/ 0,
                /*.hist_nb1  =*/ hist->nb[1],
                /*.hist_nb2  =*/ hist->nb[2],
                /*.cols_nb1  =*/ win_cols->ne[1] == 1 ? 0 : win_cols->nb[1],
                /*.x_nb1     =*/ x->nb[1],
                /*.x_nb2     =*/ x->nb[2],
                /*.w_nb1     =*/ w->nb[1],
                /*.dst_h_nb1 =*/ hist_dst->nb[1],
                /*.dst_h_nb2 =*/ hist_dst->nb[2],
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &rargs, sizeof(rargs), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(hist),     1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(win_cols), 2);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),        3);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),        4);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(hist_dst), 5);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(silu),     6);

            const int nth  = 64;
            const int ntgx = (int) ((hist->ne[0] + nth - 1) / nth);
            ggml_metal_encoder_dispatch_threadgroups(enc, ntgx, 1, (int) hist->ne[2], nth, 1, 1);

            return n;
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_KPOOL_UPDATE) {
            ctx->count_fusions(fusion);

            const int kpool = n - 6;
            const ggml_tensor * sc   = ctx->node(idx + kpool + 1);
            const ggml_tensor * rms  = ctx->node(idx + kpool + 2);
            const ggml_tensor * mul  = ctx->node(idx + kpool + 3);
            const ggml_tensor * rope = ctx->node(idx + kpool + 4);
            const ggml_tensor * sr   = ctx->node(idx + kpool + 5);

            const ggml_tensor * key_gate  = op->src[0];
            const ggml_tensor * flat_idxs = op->src[1];
            const ggml_tensor * w_norm    = mul->src[0] == rms ? mul->src[1] : mul->src[0];
            const ggml_tensor * pos       = rope->src[1];
            const ggml_tensor * ff        = rope->src[2];
            const ggml_tensor * rep       = sr->src[1];

            const int32_t rmode     = ggml_get_op_params_i32(rope, 2);
            const bool    is_neox   = (rmode & GGML_ROPE_TYPE_NEOX) != 0;
            const bool    is_mrope  = (rmode & GGML_ROPE_TYPE_MROPE) != 0;
            const bool    is_imrope = rmode == GGML_ROPE_TYPE_IMROPE;
            const int32_t rope_mode = is_neox ? 1 : (is_imrope ? 3 : (is_mrope ? 2 : 0));

            const int32_t n_new = (int32_t) (flat_idxs->ne[0] / kpool);

            ggml_metal_kargs_kpool_update kargs = {
                /*.idx_dim     =*/ (int32_t) key_gate->ne[0],
                /*.kpool       =*/ kpool,
                /*.n_new       =*/ n_new,
                /*.rope_mode   =*/ rope_mode,
                /*.src_nb1     =*/ key_gate->nb[1],
                /*.dst_nb1     =*/ sr->nb[1],
                /*.scale       =*/ ggml_get_op_params_f32(sc, 0),
                /*.eps         =*/ ggml_get_op_params_f32(rms, 0),
                /*.n_dims      =*/ ggml_get_op_params_i32(rope, 1),
                /*.n_offs      =*/ ggml_get_op_params_i32(rope, 15),
                /*.n_ctx_orig  =*/ ggml_get_op_params_i32(rope, 4),
                /*.has_ff      =*/ ff != nullptr ? 1 : 0,
                /*.freq_base   =*/ ggml_get_op_params_f32(rope, 5),
                /*.freq_scale  =*/ ggml_get_op_params_f32(rope, 6),
                /*.ext_factor  =*/ ggml_get_op_params_f32(rope, 7),
                /*.attn_factor =*/ ggml_get_op_params_f32(rope, 8),
                /*.beta_fast   =*/ ggml_get_op_params_f32(rope, 9),
                /*.beta_slow   =*/ ggml_get_op_params_f32(rope, 10),
                /*.sect_0      =*/ ggml_get_op_params_i32(rope, 11),
                /*.sect_1      =*/ ggml_get_op_params_i32(rope, 12),
                /*.sect_2      =*/ ggml_get_op_params_i32(rope, 13),
                /*.sect_3      =*/ ggml_get_op_params_i32(rope, 14),
            };

            const char * tname = key_gate->type == GGML_TYPE_BF16 ? "bf16e" : ggml_type_name(key_gate->type);
            const char * iname = rep->type == GGML_TYPE_I64 ? "i64" : "i32";
            char kname[64];
            snprintf(kname, sizeof(kname), "kernel_kpool_update_%s_%s", tname, iname);

            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &kargs, sizeof(kargs), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(key_gate),  1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(flat_idxs), 2);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w_norm),    3);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pos),       4);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ff ? ff : w_norm), 5);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rep),       6);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sr),        7);

            ggml_metal_encoder_dispatch_threadgroups(enc, n_new, 1, 1, 64, 1, 1);

            return n;
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MSA_BLOCK_SCORE) {
            const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);
            if (props_dev->simd_width == 64 && props_dev->wave64_decode) {
                const ggml_tensor * mm   = ctx->node(idx + 1);
                const ggml_tensor * add0 = ctx->node(idx + 2);
                const ggml_tensor * pool = ctx->node(idx + 3);
                const ggml_tensor * add1 = ctx->node(idx + 4);

                const ggml_tensor * ik_s   = op->src[0];
                const ggml_tensor * psl_s  = op->src[1];
                const ggml_tensor * iq_p   = mm->src[1];
                const ggml_tensor * pm_s   = add0->src[1];
                const ggml_tensor * bias_s = add1->src[1];

                const char * tname =
                    ik_s->type == GGML_TYPE_Q8_0 ? "q8_0" :
                    ik_s->type == GGML_TYPE_F16  ? "f16"  :
                    ik_s->type == GGML_TYPE_F32  ? "f32"  : nullptr;
                if (tname) {
                    const bool align      = props_dev->needs_aligned_loads;
                    const bool uses_align = (ik_s->type == GGML_TYPE_Q8_0);
                    char base[96], name[128];
                    snprintf(base, sizeof(base), "kernel_msa_block_score_%s_w64", tname);
                    if (uses_align) {
                        snprintf(name, sizeof(name), "%s_al=%d", base, align ? 1 : 0);
                    } else {
                        snprintf(name, sizeof(name), "%s", base);
                    }

                    auto pipeline = ggml_metal_library_get_pipeline(lib, name);
                    if (!pipeline.pipeline) {
                        ggml_metal_cv_t cv = ggml_metal_cv_init();
                        if (uses_align) {
                            ggml_metal_cv_set_bool(cv, align, FC_DENSE_GU_W64 + 0);
                        }
                        pipeline = ggml_metal_library_compile_pipeline(lib, base, name, cv);
                        ggml_metal_cv_free(cv);
                    }

                    if (pipeline.pipeline) {
                        ctx->count_fusions(fusion);

                        ggml_metal_kargs_msa_block_score margs = {
                            /*.D     =*/ (int32_t) ik_s->ne[0],
                            /*.n_kv  =*/ (int32_t) ik_s->ne[1],
                            /*.blk   =*/ ggml_get_op_params_i32(pool, 1),
                            /*.nblk  =*/ (int32_t) pool->ne[0],
                            /*.T     =*/ (int32_t) iq_p->ne[1],
                            /*.Hd    =*/ (int32_t) iq_p->ne[2],
                            /*.nbk1  =*/ ik_s->nb[1],
                            /*.nbq1  =*/ iq_p->nb[1],
                            /*.nbq2  =*/ iq_p->nb[2],
                            /*.nbpm1 =*/ pm_s->ne[1]   == 1 ? 0 : pm_s->nb[1],
                            /*.nbb1  =*/ bias_s->ne[1] == 1 ? 0 : bias_s->nb[1],
                            /*.nb1   =*/ add1->nb[1],
                            /*.nb2   =*/ add1->nb[2],
                        };

                        ggml_metal_encoder_set_pipeline(enc, pipeline);
                        ggml_metal_encoder_set_bytes   (enc, &margs, sizeof(margs), 0);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ik_s),   1);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(psl_s),  2);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(iq_p),   3);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pm_s),   4);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(bias_s), 5);
                        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(add1),   6);

                        ggml_metal_encoder_dispatch_threadgroups(enc, margs.nblk, margs.T, margs.Hd, 64, 1, 1);

                        return n;
                    }
                }
            }
        }
    }

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_get_rows(lib, op->src[0]->type);

    ggml_metal_kargs_get_rows args = {
        /*.ne00t =*/ ggml_is_quantized(op->src[0]->type) ? ne00/16 : ne00,
        /*.ne00  =*/ ne00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne10  =*/ ne10,
        /*.nb10  =*/ nb10,
        /*.nb11  =*/ nb11,
        /*.nb12  =*/ nb12,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
    };

    const int nth = std::min(args.ne00t, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    const int nw0 = (args.ne00t + nth - 1)/nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*ne10, ne11, ne12, nth, 1, 1);

    return 1;
}

int ggml_metal_op_set_rows(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int simd_width = ggml_metal_device_get_props(ctx->dev)->simd_width;
    const bool turbo_coop = op->type == GGML_TYPE_TURBO3_0 || op->type == GGML_TYPE_TURBO4_0;
    auto pipeline = ggml_metal_library_get_pipeline_set_rows(lib, op, turbo_coop && simd_width == 64);

    const int32_t nk0 = ne0/ggml_blck_size(op->type);

    int nth = 32; // SIMD width

    while (nth < nk0 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    int nrptg = 1;
    if (nth > nk0) {
        nrptg = (nth + nk0 - 1)/nk0;
        nth   = nk0;

        if (nrptg*nth > ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
            nrptg--;
        }
    }

    nth = std::min(nth, nk0);

    ggml_metal_kargs_set_rows args = {
        /*.nk0  =*/ nk0,
        /*.ne01 =*/ ne01,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    // The turbo3/4 store is cooperative: one 32-lane simdgroup per 128-element group,
    // dispatched over a flattened (group, row) grid so decode fills the GPU.
    if (turbo_coop) {
        GGML_ASSERT((simd_width == 32 || simd_width == 64) && "TurboQuant cooperative store requires wave32 or wave64");
        ggml_metal_encoder_dispatch_threadgroups(enc, nk0*ne01, ne02, ne03, simd_width, 1, 1);
    } else {
        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nrptg - 1)/nrptg, ne02, ne03, nth, nrptg, 1);
    }

    return 1;
}

int ggml_metal_op_diag(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS(int32_t,  ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS(int32_t,  ne, op, ne);
    GGML_TENSOR_LOCALS(uint64_t, nb, op, nb);

    ggml_metal_kargs_diag args = {
        /*.ne00 =*/ne00,
        /*.ne01 =*/ne01,
        /*.ne02 =*/ne02,
        /*.ne03 =*/ne03,
        /*.nb00 =*/nb00,
        /*.nb01 =*/nb01,
        /*.nb02 =*/nb02,
        /*.nb03 =*/nb03,
        /*.ne0  =*/ne0,
        /*.ne1  =*/ne1,
        /*.ne2  =*/ne2,
        /*.ne3  =*/ne3,
        /*.nb0  =*/nb0,
        /*.nb1  =*/nb1,
        /*.nb2  =*/nb2,
        /*.nb3  =*/nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_diag(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, 32, 1, 1);

    return 1;
}

int ggml_metal_op_lightning_indexer(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(op->op == GGML_OP_LIGHTNING_INDEXER);

    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * w = op->src[2];
    const ggml_tensor * m = op->src[3];

    GGML_ASSERT(q->type == GGML_TYPE_F32);
    GGML_ASSERT(k->type == GGML_TYPE_F32  ||
                k->type == GGML_TYPE_F16  ||
                k->type == GGML_TYPE_BF16 ||
                k->type == GGML_TYPE_Q4_0 ||
                k->type == GGML_TYPE_Q4_1 ||
                k->type == GGML_TYPE_Q5_0 ||
                k->type == GGML_TYPE_Q5_1 ||
                k->type == GGML_TYPE_Q8_0 ||
                k->type == GGML_TYPE_F8_E4M3);
    GGML_ASSERT(w->type == GGML_TYPE_F32);
    GGML_ASSERT(m->type == GGML_TYPE_F16);
    GGML_ASSERT(op->type == GGML_TYPE_F32);

    GGML_ASSERT(q->ne[0] == OP_LIGHTNING_INDEXER_DK);

    ggml_metal_kargs_lightning_indexer args = {
        /*.n_kv      =*/ (int32_t) k->ne[2],
        /*.n_batch   =*/ (int32_t) q->ne[2],
        /*.mask_ne3  =*/ (int32_t) m->ne[3],
        /*.nb1       =*/ op->nb[1],
        /*.nb3       =*/ op->nb[3],
        /*.nbq1      =*/ q->nb[1],
        /*.nbq2      =*/ q->nb[2],
        /*.nbq3      =*/ q->nb[3],
        /*.nbk2      =*/ k->nb[2],
        /*.nbk3      =*/ k->nb[3],
        /*.nbw1      =*/ w->nb[1],
        /*.nbw3      =*/ w->nb[3],
        /*.nbm1      =*/ m->nb[1],
        /*.nbm3      =*/ m->nb[3],
    };

    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(q),  1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(k),  2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(w),  3);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(m),  4);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 5);

    // without simdgroup matrices (AMD) use cooperative vec for small batches and 2D register-tiled mm for large batches
    if (!ggml_metal_device_get_props(ctx->dev)->has_simdgroup_mm) {
        if (q->ne[2] <= 8) {
            const int nk = OP_LIGHTNING_INDEXER_AMD_VEC_NK;
            const int nb = OP_LIGHTNING_INDEXER_AMD_VEC_NB;

            auto pipeline = ggml_metal_library_get_pipeline_lightning_indexer_amd(ctx->lib, op, 0);
            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
            ggml_metal_encoder_dispatch_threadgroups(enc,
                    (k->ne[2] + nk - 1)/nk,
                    (q->ne[2] + nb - 1)/nb,
                    q->ne[3], nk*8, 1, 1);
        } else {
            const int nk = OP_LIGHTNING_INDEXER_AMD_NK;
            const int64_t ntg_mm64 = ((k->ne[2] + nk - 1)/nk) * ((q->ne[2] + OP_LIGHTNING_INDEXER_AMD_NB64 - 1)/OP_LIGHTNING_INDEXER_AMD_NB64) * q->ne[3];
            const bool use_mm32 = q->ne[2] <= OP_LIGHTNING_INDEXER_AMD_NB32 || ntg_mm64 < 64;
            const int nb = use_mm32 ? OP_LIGHTNING_INDEXER_AMD_NB32 : OP_LIGHTNING_INDEXER_AMD_NB64;

            auto pipeline = ggml_metal_library_get_pipeline_lightning_indexer_amd(ctx->lib, op, use_mm32 ? 1 : 2);
            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
            ggml_metal_encoder_dispatch_threadgroups(enc,
                    (k->ne[2] + nk - 1)/nk,
                    (q->ne[2] + nb - 1)/nb,
                    q->ne[3], (nk/4)*(nb/4), 1, 1);
        }

        return 1;
    }

    const int nsg   = OP_LIGHTNING_INDEXER_NSG;
    const int nkptg = OP_LIGHTNING_INDEXER_NKPSG*nsg;
    const int nbptg = OP_LIGHTNING_INDEXER_NBPTG;

    auto pipeline = ggml_metal_library_get_pipeline_lightning_indexer(ctx->lib, op);
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_dispatch_threadgroups(enc,
            (k->ne[2] + nkptg - 1)/nkptg,
            (q->ne[2] + nbptg - 1)/nbptg,
            q->ne[3], 32, nsg, 1);

    return 1;
}

int ggml_metal_op_top_k_mask(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * mask   = op->src[0];
    const ggml_tensor * top_k  = op->src[1];
    const ggml_tensor * score  = op->src[2];
    const ggml_tensor * blocks = op->src[3];
    const ggml_tensor * extra  = op->src[4];

    GGML_ASSERT(op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
    GGML_ASSERT(mask->type == op->type);
    GGML_ASSERT(top_k->type == GGML_TYPE_I32);
    GGML_ASSERT(!score  || score->type  == GGML_TYPE_F32);
    GGML_ASSERT(!blocks || blocks->type == GGML_TYPE_I32);
    GGML_ASSERT(!extra  || extra->type  == GGML_TYPE_I32);

    const int32_t n_kv    = mask->ne[0];
    const int32_t n_top   = (int32_t) top_k->ne[0];
    const int32_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int32_t n_blk   = blocks ? blocks->ne[0] : 0;
    const int32_t n_extra = extra  ? extra->ne[0]  : 0;

    const ggml_metal_buffer_id bid = ggml_metal_get_buffer_id(op);

    // the vector fill stores 4 elements at a time
    const int32_t ts      = ggml_type_size(op->type);
    const int64_t n_elems = ggml_nelements(op);

    const bool has_score  = score  != NULL;
    const bool has_blocks = blocks != NULL;
    const bool has_extra  = extra  != NULL;

    const bool vec = n_elems % 4 == 0 && bid.offs % (4*ts) == 0;

    ggml_metal_kargs_top_k_mask args = {
        /*.n_kv    =*/ n_kv,
        /*.m1      =*/ (int32_t) mask->ne[1],
        /*.m2      =*/ (int32_t) mask->ne[2],
        /*.m3      =*/ (int32_t) mask->ne[3],
        /*.n_top   =*/ n_top,
        /*.n_pick  =*/ n_pick,
        /*.n_blk   =*/ n_blk,
        /*.n_extra =*/ n_extra,
        /*.n_elems =*/ n_elems,
        /*.nb1     =*/ op->nb[1],
        /*.nb2     =*/ op->nb[2],
        /*.nb3     =*/ op->nb[3],
        /*.nbm1    =*/ mask->nb[1],
        /*.nbm2    =*/ mask->nb[2],
        /*.nbm3    =*/ mask->nb[3],
        /*.nbk0    =*/ top_k->nb[0],
        /*.nbk1    =*/ top_k->nb[1],
        /*.nbk2    =*/ top_k->nb[2],
        /*.nbk3    =*/ top_k->nb[3],
        /*.nbs0    =*/ score  ? score->nb[0]  : 0,
        /*.nbs1    =*/ score  ? score->nb[1]  : 0,
        /*.nbs2    =*/ score  ? score->nb[2]  : 0,
        /*.nbs3    =*/ score  ? score->nb[3]  : 0,
        /*.nbb0    =*/ blocks ? blocks->nb[0] : 0,
        /*.nbb1    =*/ blocks ? blocks->nb[1] : 0,
        /*.nbe0    =*/ extra  ? extra->nb[0]  : 0,
        /*.nbe1    =*/ extra  ? extra->nb[1]  : 0,
        /*.nbe2    =*/ extra  ? extra->nb[2]  : 0,
        /*.nbe3    =*/ extra  ? extra->nb[3]  : 0,
    };

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    // the fill covers the whole dst, the scatter overwrites the kept cells with the mask values
    {
        auto pipeline_fill = ggml_metal_library_get_pipeline_top_k_mask(lib, op, true, false, false, false, vec);

        const int64_t n_fill  = n_elems/(vec ? 4 : 1);
        const int32_t nth_max = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_fill);

        int nth = props_dev->simd_width;

        while (nth < nth_max && nth < n_fill) {
            nth *= 2;
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline_fill);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, bid, 1);

        ggml_metal_encoder_dispatch_threadgroups(enc, (n_fill + nth - 1)/nth, 1, 1, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    {
        auto pipeline = ggml_metal_library_get_pipeline_top_k_mask(lib, op, false, has_score, has_blocks, has_extra, false);

        const int32_t n_max   = (has_blocks ? n_top * n_blk : n_top) + n_extra;
        const int32_t nth_max = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), 512);

        int nth = props_dev->simd_width;

        while (nth < nth_max && nth < n_max) {
            nth *= 2;
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mask),  1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(top_k), 2);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(score  ? score  : mask), 3);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(blocks ? blocks : mask), 4);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(extra  ? extra  : mask), 5);
        ggml_metal_encoder_set_buffer(enc, bid, 6);

        ggml_metal_encoder_dispatch_threadgroups(enc, op->ne[1], op->ne[2], op->ne[3], nth, 1, 1);
    }

    return 1;
}

int ggml_metal_op_dsv4_hc(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_encoder_t enc = ctx->enc;
    auto pipeline = ggml_metal_library_get_pipeline_dsv4_hc(ctx->lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);

    switch (op->op) {
        case GGML_OP_DSV4_HC_COMB:
            {
                const ggml_tensor * mixes = op->src[0];
                const ggml_tensor * scale = op->src[1];
                const ggml_tensor * base  = op->src[2];

                const int32_t mode = ggml_get_op_params_i32(op, 2);
                GGML_ASSERT(mixes->type == GGML_TYPE_F32);
                GGML_ASSERT(scale->type == GGML_TYPE_F32);
                GGML_ASSERT(base->type  == GGML_TYPE_F32);
                GGML_ASSERT(op->type    == GGML_TYPE_F32);
                if (mode == 2) {
                    GGML_ASSERT(mixes->ne[0] == 8);
                    GGML_ASSERT(op->ne[0] == 8 * mixes->ne[1] && ggml_is_contiguous(op));
                } else if (mode != 0) {
                    GGML_ASSERT(mode == 1);
                    GGML_ASSERT(mixes->ne[0] == 24);
                    GGML_ASSERT(op->ne[0] == 24 * mixes->ne[1] && ggml_is_contiguous(op));
                } else {
                    GGML_ASSERT(mixes->ne[0] == 24);
                    GGML_ASSERT(op->ne[0] == 4 && op->ne[1] == 4);
                }

                ggml_metal_kargs_dsv4_hc_comb args = {
                    /*.n_tokens =*/ (int32_t) mixes->ne[1],
                    /*.n_iter   =*/ ggml_get_op_params_i32(op, 1),
                    /*.nb_m0    =*/ mixes->nb[0],
                    /*.nb_m1    =*/ mixes->nb[1],
                    /*.nb_s0    =*/ scale->nb[0],
                    /*.nb_b0    =*/ base->nb[0],
                    /*.nb_d0    =*/ op->nb[0],
                    /*.nb_d1    =*/ op->nb[1],
                    /*.nb_d2    =*/ op->nb[2],
                    /*.eps      =*/ ggml_get_op_params_f32(op, 0),
                    /*.pre_eps  =*/ mode != 0 ? ggml_get_op_params_f32(op, 3) : 0.0f,
                    /*.post_eps =*/ mode == 2 ? ggml_get_op_params_f32(op, 4) : 0.0f,
                    /*.pad0     =*/ 0,
                };

                ggml_metal_encoder_set_bytes (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mixes), 1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(scale), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(base),  3);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),    4);

                if (mode == 2) {
                    const int total = 8 * args.n_tokens;
                    const int nth = 64;
                    ggml_metal_encoder_dispatch_threadgroups(enc, (total + nth - 1)/nth, 1, 1, nth, 1, 1);
                } else {
                    // One wave32 SIMDgroup owns one 4x4 Sinkhorn matrix; on wave64, four
                    // independent tokens share one 64-lane SIMDgroup (16 lanes each).
                    const bool w64 = ggml_metal_device_get_props(ctx->dev)->simd_width == 64;
                    if (w64) {
                        const int n_waves = (args.n_tokens + 3)/4;
                        const int nsg = std::min(4, n_waves);
                        ggml_metal_encoder_dispatch_threadgroups(
                                enc, (n_waves + nsg - 1)/nsg, 1, 1, 64, nsg, 1);
                    } else {
                        const int nsg = std::min(4, args.n_tokens);
                        ggml_metal_encoder_dispatch_threadgroups(
                                enc, (args.n_tokens + nsg - 1)/nsg, 1, 1, 32, nsg, 1);
                    }
                }
            } break;
        case GGML_OP_DSV4_HC_PRE:
            {
                const ggml_tensor * x       = op->src[0];
                const ggml_tensor * weights = op->src[1];

                GGML_ASSERT(x->type       == GGML_TYPE_F32);
                GGML_ASSERT(weights->type == GGML_TYPE_F32);
                GGML_ASSERT(op->type      == GGML_TYPE_F32);

                ggml_metal_kargs_dsv4_hc_pre args = {
                    /*.n_embd   =*/ (int32_t) x->ne[0],
                    /*.n_tokens =*/ (int32_t) x->ne[2],
                    /*.nb_x0    =*/ x->nb[0],
                    /*.nb_x1    =*/ x->nb[1],
                    /*.nb_x2    =*/ x->nb[2],
                    /*.nb_w0    =*/ weights->nb[0],
                    /*.nb_w1    =*/ weights->nb[1],
                    /*.nb_w2    =*/ weights->nb[2],
                    /*.nb_d0    =*/ op->nb[0],
                    /*.nb_d1    =*/ op->nb[1],
                    /*.scale    =*/ ggml_get_op_params_f32(op, 0),
                };

                ggml_metal_encoder_set_bytes (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x),       1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(weights), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),      3);

                const int n_tiles = (args.n_embd + 31)/32;
                const int nsg = std::min(4, n_tiles);
                ggml_metal_encoder_dispatch_threadgroups(
                        enc, (n_tiles + nsg - 1)/nsg, args.n_tokens, 1, 32, nsg, 1);
            } break;
        case GGML_OP_DSV4_HC_POST:
            {
                const ggml_tensor * x        = op->src[0];
                const ggml_tensor * residual = op->src[1];
                const ggml_tensor * post     = op->src[2];
                const ggml_tensor * comb     = op->src[3];

                GGML_ASSERT(x->type        == GGML_TYPE_F32);
                GGML_ASSERT(residual->type == GGML_TYPE_F32);
                GGML_ASSERT(post->type     == GGML_TYPE_F32);
                GGML_ASSERT(op->type       == GGML_TYPE_F32);
                GGML_ASSERT(residual->ne[1] == 4);

                ggml_metal_buffer_id bid_x = ggml_metal_get_buffer_id(x);
                ggml_metal_buffer_id bid_peers[3] = { bid_x, bid_x, bid_x };
                bool peer_f16 = false;
                const int n_peers = !comb ? ggml_metal_fb_residual_take_n_ex(ctx->dev, x, bid_peers, 3, &peer_f16) : 0;

                ggml_metal_kargs_dsv4_hc_post args = {
                    /*.n_embd   =*/ (int32_t) x->ne[0],
                    /*.n_tokens =*/ (int32_t) x->ne[1],
                    /*.nb_x0    =*/ x->nb[0],
                    /*.nb_x1    =*/ x->nb[1],
                    /*.nb_r0    =*/ residual->nb[0],
                    /*.nb_r1    =*/ residual->nb[1],
                    /*.nb_r2    =*/ residual->nb[2],
                    /*.nb_p0    =*/ post->nb[0],
                    /*.nb_p1    =*/ post->nb[1],
                    /*.nb_c0    =*/ comb ? comb->nb[0] : 0,
                    /*.nb_c1    =*/ comb ? comb->nb[1] : 0,
                    /*.nb_c2    =*/ comb ? comb->nb[2] : 0,
                    /*.nb_d0    =*/ op->nb[0],
                    /*.nb_d1    =*/ op->nb[1],
                    /*.nb_d2    =*/ op->nb[2],
                    /*.has_peer =*/ n_peers | (peer_f16 ? 4 : 0),
                    /*._pad     =*/ 0,
                };

                ggml_metal_encoder_set_bytes (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer(enc, bid_x, 1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(residual), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(post),     3);
                if (comb) {
                    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(comb), 4);
                    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),   5);
                } else {
                    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),   4);
                    ggml_metal_encoder_set_buffer(enc, bid_peers[0],                   5);
                    ggml_metal_encoder_set_buffer(enc, bid_peers[1],                   6);
                    ggml_metal_encoder_set_buffer(enc, bid_peers[2],                   7);
                }

                const int n_tiles = (args.n_embd + 31)/32;
                const int nsg = std::min(4, n_tiles);
                ggml_metal_encoder_dispatch_threadgroups(
                        enc, (n_tiles + nsg - 1)/nsg, args.n_tokens, 1, 32, nsg, 1);
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    return 1;
}

int ggml_metal_op_soft_max(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_TOPK_MOE) {
            return ggml_metal_op_topk_moe(ctx, idx);
        }
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float scale;
    float max_bias;

    memcpy(&scale,    ((const int32_t *) op->op_params) + 0, sizeof(scale));
    memcpy(&max_bias, ((const int32_t *) op->op_params) + 1, sizeof(max_bias));

    const uint32_t n_head      = op->src[0]->ne[2];
    const  int32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    // softmax

    ggml_metal_kargs_soft_max args = {
        /*.ne00        =*/ ne00,
        /*.ne01        =*/ ne01,
        /*.ne02        =*/ ne02,
        /*.nb01        =*/ nb01,
        /*.nb02        =*/ nb02,
        /*.nb03        =*/ nb03,
        /*.ne11        =*/ ne11,
        /*.ne12        =*/ ne12,
        /*.ne13        =*/ ne13,
        /*.nb11        =*/ nb11,
        /*.nb12        =*/ nb12,
        /*.nb13        =*/ nb13,
        /*.nb1         =*/ nb1,
        /*.nb2         =*/ nb2,
        /*.nb3         =*/ nb3,
        /*.scale       =*/ scale,
        /*.max_bias    =*/ max_bias,
        /*.m0          =*/ m0,
        /*.m1          =*/ m1,
        /*.n_head_log2 =*/ n_head_log2,
    };

    auto pipeline = ggml_metal_library_get_pipeline_soft_max(lib, op);

    int nth = 32; // SIMD width

    if (ne00%4 == 0) {
        while (nth < ne00/4 && nth*ne01*ne02*ne03 < 256) {
            nth *= 2;
        }
    } else {
        while (nth < ne00 && nth*ne01*ne02*ne03 < 256) {
            nth *= 2;
        }
    }

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    if (op->src[1]) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    } else {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 2);
    }
    if (op->src[2]) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    } else {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 3);
    }
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 4);

    if (ne00 <= N_SHORT_ROW_NCOLS) {
        const int nth = 256;

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01*ne02 + nth - 1)/nth, 1, ne03, nth, 1, 1);

        return 1;
    }

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_ssm_conv(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    int n_fuse = 1;
    bool use_silu = false;
    bool use_bias = false;
    const ggml_tensor * bias = op->src[1];

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SSM_CONV_BIAS_SILU) {
            n_fuse   = n;
            use_silu = true;
            use_bias = true;

            const ggml_tensor * add = ctx->node(idx + 1);
            auto is_conv_out = [op](const ggml_tensor * t) {
                return t == op || (t && t->op == GGML_OP_RESHAPE && t->view_src == op && t->view_offs == 0);
            };
            bias = is_conv_out(add->src[0]) ? add->src[1] : add->src[0];

            ctx->count_fusions(fusion);
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SSM_CONV_SILU) {
            n_fuse = n;
            use_silu = true;

            ctx->count_fusions(fusion);
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SSM_CONV_RES) {
            ctx->count_fusions(fusion);

            const ggml_tensor * add1 = ctx->node(idx + 1);
            const ggml_tensor * sc   = ctx->node(idx + 2);
            const ggml_tensor * add2 = n == 4 ? ctx->node(idx + 3) : nullptr;

            auto is_conv_out = [op](const ggml_tensor * t) {
                return t == op || (t->op == GGML_OP_RESHAPE && t->view_src == op);
            };
            const ggml_tensor * r1  = is_conv_out(add1->src[0]) ? add1->src[1] : add1->src[0];
            const ggml_tensor * r2  = add2 ? (add2->src[0] == sc ? add2->src[1] : add2->src[0]) : r1;
            const ggml_tensor * dst = add2 ? add2 : sc;

            const ggml_metal_buffer_id bid_s0 = ggml_metal_get_buffer_id(op->src[0]);
            const ggml_metal_buffer_id bid_s1 = ggml_metal_get_buffer_id(op->src[1]);

            const bool c4 = (ne1 == 1) && (ne10 % 4 == 0) && (nb00 == sizeof(float)) &&
                            (bid_s0.offs % 16 == 0) && (nb01 % 16 == 0) && (ne02 == 1 || nb02 % 16 == 0) &&
                            (bid_s1.offs % 16 == 0) && (nb11 % 16 == 0);
            const char * kname = c4 ? "kernel_ssm_conv_f32_f32_res_4" : "kernel_ssm_conv_f32_f32_res";
            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }

            ggml_metal_kargs_ssm_conv_res rargs = {
                /*.ne01     =*/ ne01,
                /*.nb00     =*/ nb00,
                /*.nb01     =*/ nb01,
                /*.nb02     =*/ nb02,
                /*.ne10     =*/ ne10,
                /*.nb11     =*/ nb11,
                /*.ne0      =*/ ne0,
                /*.ne1      =*/ ne1,
                /*.scale    =*/ ggml_get_op_params_f32(sc, 0),
                /*.has_res2 =*/ add2 != nullptr ? 1 : 0,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &rargs, sizeof(rargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_s0,                        1);
            ggml_metal_encoder_set_buffer  (enc, bid_s1,                        2);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(r1),  3);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(r2),  4);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst), 5);

            const int nth  = 64;
            const int ntgx = (ne01 + nth - 1) / nth;
            ggml_metal_encoder_dispatch_threadgroups(enc, ntgx, ne1, ne02, nth, 1, 1);

            return n;
        }
    }

    ggml_metal_kargs_ssm_conv args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
    };

    const ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(n_fuse > 1 ? ctx->node(idx + n_fuse - 1) : op);
    const ggml_metal_buffer_id bid_bias = ggml_metal_get_buffer_id(bias);

    // prefill by tiles of 64 channels x 32 tokens, both sides coalesced
    const ggml_metal_device_props * props_ssm = ggml_metal_device_get_props(ctx->dev);
    if ((props_ssm->simd_width == 32 || props_ssm->simd_width == 64) && !props_ssm->has_unified_memory && ne1 > 1 && ne10 <= 8 && nb00 == sizeof(float) && nb0 == sizeof(float) && TOSH_ENV("TOSH_SSM_CONV_TILED_DISABLE") == nullptr) {
        char name[128];
        snprintf(name, sizeof(name), "kernel_ssm_conv_f32_f32_tiled_nc=%d_silu=%d_bias=%d", (int) ne10, use_silu ? 1 : 0, use_bias ? 1 : 0);
        ggml_metal_pipeline_with_params pipeline = ggml_metal_library_get_pipeline(lib, name);
        if (!pipeline.pipeline) {
            ggml_metal_cv_t cv = ggml_metal_cv_init();
            ggml_metal_cv_set_int16(cv, 1,              FC_SSM_CONV + 0);
            ggml_metal_cv_set_bool (cv, use_silu,       FC_SSM_CONV + 1);
            ggml_metal_cv_set_int32(cv, (int32_t) ne10, FC_SSM_CONV + 2);
            ggml_metal_cv_set_bool (cv, use_bias,       FC_SSM_CONV + 3);
            pipeline = ggml_metal_library_compile_pipeline(lib, "kernel_ssm_conv_f32_f32_tiled", name, cv);
            ggml_metal_cv_free(cv);
        }
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, bid_dst, 3);
        ggml_metal_encoder_set_buffer(enc, bid_bias, 4);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, GGML_PAD(64*(32 + ne10 - 1)*sizeof(float), 16), 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + 63)/64, (ne1 + 31)/32, ne02, 256, 1, 1);
        return n_fuse;
    }

    // Use batched kernel for prefill (ne1 > 1) to reduce threadgroup dispatch overhead
    const bool use_batched = (ne1 > 1);

    if (use_batched) {
        // Determine the smallest power of 2 that's >= ne1, but <= 256
        int BATCH_SIZE;
        if      (ne1 > 128) BATCH_SIZE = 256;
        else if (ne1 > 64 ) BATCH_SIZE = 128;
        else if (ne1 > 32 ) BATCH_SIZE = 64;
        else if (ne1 > 16 ) BATCH_SIZE = 32;
        else if (ne1 > 8  ) BATCH_SIZE = 16;
        else if (ne1 > 4  ) BATCH_SIZE = 8;
        else                BATCH_SIZE = 2;

        auto pipeline = ggml_metal_library_get_pipeline_ssm_conv_batched(lib, op, BATCH_SIZE, (int32_t) ne10, use_silu, use_bias);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, bid_dst, 3);
        ggml_metal_encoder_set_buffer(enc, bid_bias, 4);

        // Dispatch: ne01 rows, ceil(ne1/BATCH_SIZE) token batches, ne02 sequences
        // Each threadgroup has BATCH_SIZE threads, each handling one token
        const int n_token_batches = (ne1 + BATCH_SIZE - 1) / BATCH_SIZE;
        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, n_token_batches, ne02, BATCH_SIZE, 1, 1);
    } else {
        // decode packs rows across a threadgroup; token/seq stay grid dims
        auto pipeline = ggml_metal_library_get_pipeline_ssm_conv_decode(lib, op, use_silu, use_bias);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, bid_dst, 3);
        if (use_silu) {
            ggml_metal_encoder_set_buffer(enc, bid_bias, 4);
        }

        const int nth  = 64;
        const int ntgx = (ne01 + nth - 1) / nth;
        ggml_metal_encoder_dispatch_threadgroups(enc, ntgx, ne1, ne02, nth, 1, 1);
    }

    if (n_fuse > 1 && ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: SSM_CONV + UNARY\n", __func__);
    }

    return n_fuse;
}

static bool ggml_metal_ssm_scan_fusion_on(ggml_metal_op_t ctx) {
    const bool dis_fuse = TOSH_ENV("TOSH_SSM_FUSION_DISABLE") != nullptr;
    const bool dis_w64  = TOSH_ENV("TOSH_SSM_SCAN_W64_DISABLE") != nullptr;
    const ggml_metal_device_props * props = ggml_metal_device_get_props(ctx->dev);
    return ctx->use_fusion() && !ctx->use_concurrency && props->simd_width == 64 && !dis_fuse && !dis_w64;
}

static const ggml_metal_ssm_scan_plan & ggml_metal_ssm_scan_plan_get(ggml_metal_op_t ctx, int gidx) {
    if (ctx->ssm_plan_idx != gidx) {
        ctx->ssm_plan     = ggml_metal_ssm_scan_analyze(ctx->graph(), gidx, true);
        ctx->ssm_plan_idx = gidx;
    }
    return ctx->ssm_plan;
}

static bool ggml_metal_ssm_scan_skip(ggml_metal_op_t ctx, int idx) {
    const ggml_cgraph * gf   = ctx->graph();
    const int           gidx = ctx->graph_index(idx);
    const ggml_tensor * node = gf->nodes[gidx];

    if (node->type != GGML_TYPE_F32) {
        return false;
    }

    if (node->op == GGML_OP_CPY || node->op == GGML_OP_MUL || node->op == GGML_OP_GLU ||
        node->op == GGML_OP_CONT || node->op == GGML_OP_ADD) {
        for (int i = gidx - 1; i >= std::max(0, gidx - (GGML_METAL_FUSION_MAX - 1)); --i) {
            if (gf->nodes[i]->op != GGML_OP_SSM_SCAN) {
                continue;
            }
            const ggml_metal_ssm_scan_plan & plan = ggml_metal_ssm_scan_plan_get(ctx, i);
            if ((plan.fold_cpy && node == plan.fold_cpy) ||
                (plan.use_post_fuse &&
                 (node == plan.post_mul || node == plan.post_add || node == plan.post_z_cont || node == plan.post_glu))) {
                return true;
            }
            break;
        }
    }

    if ((node->op == GGML_OP_CONT || node->op == GGML_OP_ADD) && !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        for (int i = gidx + 1; i <= std::min(gf->n_nodes - 1, gidx + 64); ++i) {
            if (gf->nodes[i]->op != GGML_OP_SSM_SCAN) {
                continue;
            }
            const ggml_metal_ssm_scan_plan & plan = ggml_metal_ssm_scan_plan_get(ctx, i);
            if (plan.use_dt_fuse && (node == plan.dt_cont || node == plan.dt_add)) {
                return true;
            }
        }
    }

    return false;
}

static bool ggml_metal_op_ssm_scan_use_ssd_w64(
        const ggml_tensor * op,
        int                 simd_width,
        size_t              max_tg_mem,
        int64_t           * out_ssd_tokens = nullptr,
        int64_t           * out_nt         = nullptr) {
    const bool dis_w64 = TOSH_ENV("TOSH_SSM_SCAN_W64_DISABLE") != nullptr;
    const bool dis_ssd = TOSH_ENV("TOSH_SSM_SCAN_SSD_W64_DISABLE") != nullptr;
    const char * min_t_e = TOSH_ENV("TOSH_SSM_SCAN_SSD_MIN_T");
    const int64_t min_t  = (min_t_e && *min_t_e) ? std::max<int64_t>(64, atoi(min_t_e)) : 64;
    if (simd_width != 64 || max_tg_mem < 15360 || dis_w64 || dis_ssd ||
        !op || op->op != GGML_OP_SSM_SCAN || op->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * s0  = op->src[0];
    const ggml_tensor * x   = op->src[1];
    const ggml_tensor * A   = op->src[3];
    const ggml_tensor * B   = op->src[4];
    const ggml_tensor * C   = op->src[5];
    if (!s0 || !x || !A || !B || !C ||
        s0->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || A->type != GGML_TYPE_F32 ||
        B->type  != GGML_TYPE_F32 || C->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t d_state = s0->ne[0];
    const int64_t d_inner = s0->ne[1];
    const int64_t n_group = B->ne[1];
    const int64_t n_t     = x->ne[2];
    const int64_t n_s     = x->ne[3];
    const int64_t K       = ggml_get_op_params_i32(op, 0);

    if (d_state != 128 || A->ne[0] != 1 || d_inner <= 0 || (d_inner % 16) != 0 ||
        n_group <= 0 || n_t <= 0 || n_s <= 0 || K < 1 ||
        s0->nb[0] != sizeof(float) || s0->nb[1] != (size_t) d_state * sizeof(float) ||
        s0->nb[2] != (size_t) d_state * (size_t) d_inner * sizeof(float) ||
        x->nb[0]  != sizeof(float) || B->nb[0]  != sizeof(float) || C->nb[0] != sizeof(float) ||
        ((s0->nb[2] | s0->nb[3] | B->nb[1] | B->nb[2] | B->nb[3] | C->nb[1] | C->nb[2] | C->nb[3]) & 15) != 0) {
        return false;
    }

    const int64_t ssd_tokens = (K == 1) ? n_t : (((n_t - K) / 64) * 64);
    if (ssd_tokens < min_t) {
        return false;
    }

    const int64_t nt = (ssd_tokens + 63) / 64;
    if ((uint64_t) n_s * (uint64_t) n_group > (1ULL << 18) / (uint64_t) nt) {
        return false;
    }

    if (out_ssd_tokens) { *out_ssd_tokens = ssd_tokens; }
    if (out_nt)         { *out_nt         = nt;         }
    return true;
}

size_t ggml_metal_op_ssm_scan_extra(const ggml_tensor * op, int simd_width, size_t max_tg_mem) {
    int64_t nt = 0;
    if (!ggml_metal_op_ssm_scan_use_ssd_w64(op, simd_width, max_tg_mem, nullptr, &nt)) {
        return 0;
    }
    const int64_t n_group = op->src[4]->ne[1];
    const int64_t n_seqs  = op->src[1]->ne[3];
    const size_t  nbytes  = ggml_nbytes(op);
    const size_t  cb_size = (size_t) n_seqs * (size_t) n_group * (size_t) nt * 4096 * sizeof(float);
    return (GGML_PAD(nbytes, 256) - nbytes) + cb_size;
}

int ggml_metal_op_ssm_scan(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;
    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);
    GGML_TENSOR_LOCALS( int32_t, ne4, op->src[4], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb4, op->src[4], nb);
    GGML_TENSOR_LOCALS( int32_t, ne5, op->src[5], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb5, op->src[5], nb);
    GGML_TENSOR_LOCALS( int32_t, ne6, op->src[6], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb6, op->src[6], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const ggml_tensor * src3 = op->src[3];
    const ggml_tensor * src4 = op->src[4];
    const ggml_tensor * src5 = op->src[5];
    const ggml_tensor * src6 = op->src[6];

    GGML_ASSERT(src3);
    GGML_ASSERT(src4);
    GGML_ASSERT(src5);
    GGML_ASSERT(src6);

    const int64_t d_state      = ne00;
    const int64_t d_inner      = ne01;
    const int64_t n_head       = ne02;
    const int64_t n_group      = ne41;
    const int64_t n_seq_tokens = ne12;
    const int64_t n_seqs       = ne13;
    const int64_t K            = ggml_get_op_params_i32(op, 0);

    GGML_ASSERT(K >= 1);
    GGML_ASSERT(ggml_nelements(op->src[1]) + K*d_state*d_inner*n_head*n_seqs == ggml_nelements(op));

    const ggml_metal_ssm_scan_plan empty_plan = {};
    const ggml_metal_ssm_scan_plan & plan = ggml_metal_ssm_scan_fusion_on(ctx)
        ? ggml_metal_ssm_scan_plan_get(ctx, ctx->graph_index(idx))
        : empty_plan;

    const ggml_metal_buffer_id bid_s0  = ggml_metal_get_buffer_id(op->src[0]);
    const ggml_metal_buffer_id bid_x   = ggml_metal_get_buffer_id(op->src[1]);
    const ggml_metal_buffer_id bid_A   = ggml_metal_get_buffer_id(op->src[3]);
    const ggml_metal_buffer_id bid_B   = ggml_metal_get_buffer_id(op->src[4]);
    const ggml_metal_buffer_id bid_C   = ggml_metal_get_buffer_id(op->src[5]);
    const ggml_metal_buffer_id bid_ids = ggml_metal_get_buffer_id(op->src[6]);
    const ggml_metal_buffer_id bid_op  = ggml_metal_get_buffer_id(op);

    const uint64_t s_off = (uint64_t) ggml_nelements(op->src[1]) * sizeof(float);
    const ggml_metal_buffer_id bid_dst_s = plan.fold_dst
        ? ggml_metal_get_buffer_id(plan.fold_dst)
        : ggml_metal_buffer_id { bid_op.metal, bid_op.offs + s_off };
    const uint64_t sd_nb_seq  = plan.fold_dst ? plan.fold_dst->nb[1] : nb03;
    const uint64_t sd_nb_slot = plan.fold_dst ? plan.fold_dst->nb[2] : (uint64_t) n_seqs * nb03;

    const bool dis_w64 = TOSH_ENV("TOSH_SSM_SCAN_W64_DISABLE") != nullptr;
    const bool use_w64 =
        props_dev->simd_width == 64 && !dis_w64 &&
        d_state == 128 && ne30 == 1 && d_inner > 0 && (d_inner % 8) == 0 &&
        nb00 == sizeof(float) && nb01 == (uint64_t) d_state * sizeof(float) &&
        nb02 == (uint64_t) d_state * (uint64_t) d_inner * sizeof(float) &&
        nb10 == sizeof(float) && nb40 == sizeof(float) && nb50 == sizeof(float) &&
        ((bid_s0.offs | bid_B.offs | bid_C.offs | bid_dst_s.offs |
          nb02 | nb03 | (n_seqs > 1 ? sd_nb_seq : 0) | ((K > 1 && n_seq_tokens > 1) ? sd_nb_slot : 0) |
          nb41 | nb42 | nb43 | nb51 | nb52 | nb53) & 15) == 0;

    GGML_ASSERT((!plan.use_dt_fuse && !plan.fold_dst && !plan.use_post_fuse) || use_w64);

    if (use_w64) {
        const ggml_tensor * dt_src = plan.use_dt_fuse ? plan.dt_raw : op->src[2];
        const ggml_metal_buffer_id bid_dt    = ggml_metal_get_buffer_id(dt_src);
        const ggml_metal_buffer_id bid_dst_y = ggml_metal_get_buffer_id(plan.use_post_fuse ? plan.post_glu : op);
        const ggml_metal_buffer_id bid_dt_b  = ggml_metal_get_buffer_id(plan.use_dt_fuse   ? plan.dt_b       : op->src[3]);
        const ggml_metal_buffer_id bid_ssm_d = ggml_metal_get_buffer_id(plan.use_post_fuse ? plan.post_d     : op->src[3]);
        const ggml_metal_buffer_id bid_z_raw = ggml_metal_get_buffer_id(plan.use_post_fuse ? plan.post_z_raw : op->src[1]);

        const uint64_t cb_offs = GGML_PAD(ggml_nbytes(op), 256);

        ggml_metal_kargs_ssm_scan_w64 wargs = {
            /*.d_state            =*/ d_state,
            /*.d_inner            =*/ d_inner,
            /*.n_head             =*/ n_head,
            /*.n_group            =*/ n_group,
            /*.n_seq_tokens       =*/ n_seq_tokens,
            /*.n_seq_tokens_total =*/ n_seq_tokens,
            /*.token_offset       =*/ 0,
            /*.n_seqs             =*/ n_seqs,
            /*.K                  =*/ K,
            /*.nb02               =*/ nb02,
            /*.nb03               =*/ nb03,
            /*.sd_nb_seq          =*/ sd_nb_seq,
            /*.sd_nb_slot         =*/ sd_nb_slot,
            /*.nb10               =*/ nb10,
            /*.nb11               =*/ nb11,
            /*.nb12               =*/ nb12,
            /*.nb13               =*/ nb13,
            /*.nb20               =*/ dt_src->nb[0],
            /*.nb21               =*/ dt_src->nb[1],
            /*.nb22               =*/ dt_src->nb[2],
            /*.nb31               =*/ nb31,
            /*.nb41               =*/ nb41,
            /*.nb42               =*/ nb42,
            /*.nb43               =*/ nb43,
            /*.nb51               =*/ nb51,
            /*.nb52               =*/ nb52,
            /*.nb53               =*/ nb53,
            /*.nb_z1              =*/ plan.use_post_fuse ? plan.post_z_raw->nb[1] : 0,
            /*.nb_z2              =*/ plan.use_post_fuse ? plan.post_z_raw->nb[2] : 0,
            /*.nb_z3              =*/ plan.use_post_fuse ? plan.post_z_raw->nb[3] : 0,
            /*.cb_offs            =*/ cb_offs,
            /*.use_dt_fuse        =*/ plan.use_dt_fuse   ? 1 : 0,
            /*.use_post_fuse      =*/ plan.use_post_fuse ? 1 : 0,
        };

        auto dispatch_w64 = [&]() {
            const char * kname = "kernel_ssm_scan_w64_f32";
            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }
            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &wargs, sizeof(wargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_s0,    1);
            ggml_metal_encoder_set_buffer  (enc, bid_x,     2);
            ggml_metal_encoder_set_buffer  (enc, bid_dt,    3);
            ggml_metal_encoder_set_buffer  (enc, bid_A,     4);
            ggml_metal_encoder_set_buffer  (enc, bid_B,     5);
            ggml_metal_encoder_set_buffer  (enc, bid_C,     6);
            ggml_metal_encoder_set_buffer  (enc, bid_ids,   7);
            ggml_metal_encoder_set_buffer  (enc, bid_dst_y, 8);
            ggml_metal_encoder_set_buffer  (enc, bid_dst_s, 9);
            ggml_metal_encoder_set_buffer  (enc, bid_dt_b,  10);
            ggml_metal_encoder_set_buffer  (enc, bid_ssm_d, 11);
            ggml_metal_encoder_set_buffer  (enc, bid_z_raw, 12);
            ggml_metal_encoder_dispatch_threadgroups(enc, d_inner / 8, n_head, n_seqs, 128, 1, 1);
        };

        int64_t ssd_tokens = 0;
        int64_t nt         = 0;
        const bool ssd_align_ok =
            ((bid_op.offs | bid_x.offs | bid_dst_y.offs | nb11 | nb12 | nb13 |
              (plan.use_post_fuse ? (bid_z_raw.offs | plan.post_z_raw->nb[1] | plan.post_z_raw->nb[2] | plan.post_z_raw->nb[3]) : 0)) & 15) == 0;
        if (ssd_align_ok &&
            ggml_metal_op_ssm_scan_use_ssd_w64(op, props_dev->simd_width, props_dev->max_theadgroup_memory_size, &ssd_tokens, &nt)) {
            // Stage 1: CB[64][64] = C @ B^T per (group, chunk, seq)
            const char * kname_cb = "kernel_ssm_scan_ssd_cb_w64_f32";
            auto pipe_cb = ggml_metal_library_get_pipeline(lib, kname_cb);
            if (!pipe_cb.pipeline) {
                pipe_cb = ggml_metal_library_compile_pipeline(lib, kname_cb, kname_cb, nullptr);
            }
            ggml_metal_kargs_ssm_scan_ssd_cb cb_args = {
                /*.d_state      =*/ (int32_t) d_state,
                /*.n_group      =*/ (int32_t) n_group,
                /*.n_seq_tokens =*/ (int32_t) ssd_tokens,
                /*.NT           =*/ (int32_t) nt,
                /*.nb41         =*/ nb41,
                /*.nb42         =*/ nb42,
                /*.nb43         =*/ nb43,
                /*.nb51         =*/ nb51,
                /*.nb52         =*/ nb52,
                /*.nb53         =*/ nb53,
                /*.cb_offs      =*/ cb_offs,
            };
            ggml_metal_encoder_set_pipeline(enc, pipe_cb);
            ggml_metal_encoder_set_bytes   (enc, &cb_args, sizeof(cb_args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_B,  1);
            ggml_metal_encoder_set_buffer  (enc, bid_C,  2);
            ggml_metal_encoder_set_buffer  (enc, bid_op, 3);
            ggml_metal_encoder_set_threadgroup_memory_size(enc, 2 * 64 * 17 * sizeof(float), 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, nt, n_group, n_seqs, 256, 1, 1);

            ggml_metal_op_concurrency_reset(ctx);

            // Stage 2: Chunk-64 SSD scan (2 wave64s = 128 threads, BV = 16, 4x2/4x4 tiled, 15.0 KiB LDS)
            const char * kname_ssd = "kernel_ssm_scan_ssd_w64_f32";
            auto pipe_ssd = ggml_metal_library_get_pipeline(lib, kname_ssd);
            if (!pipe_ssd.pipeline) {
                pipe_ssd = ggml_metal_library_compile_pipeline(lib, kname_ssd, kname_ssd, nullptr);
            }
            wargs.n_seq_tokens = ssd_tokens;
            ggml_metal_encoder_set_pipeline(enc, pipe_ssd);
            ggml_metal_encoder_set_bytes   (enc, &wargs, sizeof(wargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_s0,    1);
            ggml_metal_encoder_set_buffer  (enc, bid_x,     2);
            ggml_metal_encoder_set_buffer  (enc, bid_dt,    3);
            ggml_metal_encoder_set_buffer  (enc, bid_A,     4);
            ggml_metal_encoder_set_buffer  (enc, bid_B,     5);
            ggml_metal_encoder_set_buffer  (enc, bid_C,     6);
            ggml_metal_encoder_set_buffer  (enc, bid_ids,   7);
            ggml_metal_encoder_set_buffer  (enc, bid_dst_y, 8);
            ggml_metal_encoder_set_buffer  (enc, bid_dst_s, 9);
            ggml_metal_encoder_set_buffer  (enc, bid_dt_b,  10);
            ggml_metal_encoder_set_buffer  (enc, bid_ssm_d, 11);
            ggml_metal_encoder_set_buffer  (enc, bid_z_raw, 12);
            ggml_metal_encoder_set_buffer  (enc, bid_op,    13);
            ggml_metal_encoder_set_threadgroup_memory_size(enc, (192 + 64 * 16 + 2624) * sizeof(float), 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, d_inner / 16, n_head, n_seqs, 128, 1, 1);

            if (ssd_tokens < n_seq_tokens) {
                ggml_metal_op_concurrency_reset(ctx);
                wargs.n_seq_tokens = n_seq_tokens - ssd_tokens;
                wargs.token_offset = ssd_tokens;
                dispatch_w64();
            }
            return 1;
        }

        dispatch_w64();
        return 1;
    }

    ggml_metal_kargs_ssm_scan args = {
        /*.d_state      =*/ d_state,
        /*.d_inner      =*/ d_inner,
        /*.n_head       =*/ n_head,
        /*.n_group      =*/ n_group,
        /*.n_seq_tokens =*/ n_seq_tokens,
        /*.n_seq_tokens_total =*/ n_seq_tokens,
        /*.token_offset =*/ 0,
        /*.n_seqs       =*/ n_seqs,
        /*.K            =*/ K,
        /*.s_off        =*/ s_off,
        /*.nb00         =*/ nb00,
        /*.nb01         =*/ nb01,
        /*.nb02         =*/ nb02,
        /*.nb03         =*/ nb03,
        /*.nb10         =*/ nb10,
        /*.nb11         =*/ nb11,
        /*.nb12         =*/ nb12,
        /*.ns12         =*/ nb12/nb10,
        /*.nb13         =*/ nb13,
        /*.nb20         =*/ nb20,
        /*.nb21         =*/ nb21,
        /*.ns21         =*/ nb21/nb20,
        /*.nb22         =*/ nb22,
        /*.ne30         =*/ ne30,
        /*.nb31         =*/ nb31,
        /*.nb41         =*/ nb41,
        /*.nb42         =*/ nb42,
        /*.ns42         =*/ nb42/nb40,
        /*.nb43         =*/ nb43,
        /*.nb51         =*/ nb51,
        /*.nb52         =*/ nb52,
        /*.ns52         =*/ nb52/nb50,
        /*.nb53         =*/ nb53,
        /*.nb0          =*/ nb0,
    };

    constexpr int64_t CHUNK = OP_SSM_SCAN_SSD_CS;

    const int64_t snap_reserve = K > 1 ? K : 0; // tokens reserved for sequential kernel rollback snapshots
    const int64_t mma_tokens = ((n_seq_tokens - snap_reserve) / CHUNK) * CHUNK; // largest multiple of CHUNK that leaves snap_reserve for the tail
    const bool use_mma =
        mma_tokens > 0 &&
        ne30 == 1 && // checks that A tensor is set to scalar decay per head (A shape {1, n_head})
        props_dev->has_simdgroup_mm && // hardware check for M1 or newer
        d_state % 8 == 0 && // d_state must be multiple of 8 to align with simdgroup_float 8x8 tiles
        d_inner == OP_SSM_SCAN_SSD_HD; // mma kernel is specialized for the Mamba-2 head dim; this checks it

    const auto dispatch = [&](ggml_metal_pipeline_with_params pipeline, int64_t nth, int64_t n_tg_x) {
        GGML_ASSERT(nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
        GGML_ASSERT(pipeline.smem <= props_dev->max_theadgroup_memory_size);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), 4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), 5);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), 6);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[6]), 7);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         8);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, n_tg_x, n_head, n_seqs, nth, 1, 1);
    };

    if (!use_mma) {
        dispatch(ggml_metal_library_get_pipeline_ssm_scan(lib, op, false), d_state, d_inner);
        return 1;
    }

    args.n_seq_tokens = mma_tokens;
    dispatch(
        ggml_metal_library_get_pipeline_ssm_scan_ssd_mma(lib, op),
        OP_SSM_SCAN_SSD_NSG*32,
        1);

    if (mma_tokens < n_seq_tokens) {
        ggml_metal_op_concurrency_reset(ctx);

        args.n_seq_tokens = n_seq_tokens - mma_tokens;
        args.token_offset = mma_tokens;
        dispatch(ggml_metal_library_get_pipeline_ssm_scan(lib, op, true), d_state, d_inner);
    }

    return 1;
}

int ggml_metal_op_rwkv(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int64_t B = op->op == GGML_OP_RWKV_WKV6 ? op->src[5]->ne[1] : op->src[6]->ne[1];
    const int64_t T = op->src[0]->ne[2];
    const int64_t C = op->ne[0];
    const int64_t H = op->src[0]->ne[1];

    auto pipeline = ggml_metal_library_get_pipeline_rwkv(lib, op);

    int ida = 0;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), ida++);
    if (op->op == GGML_OP_RWKV_WKV7) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[6]), ida++);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &B, sizeof(B), ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &T, sizeof(T), ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &C, sizeof(C), ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &H, sizeof(H), ida++);

    ggml_metal_encoder_dispatch_threadgroups(enc, B * H, 1, 1, C/H, 1, 1);

    return 1;
}

static void ggml_metal_gdn_gb_strides(const ggml_tensor * t, int64_t H, int64_t T, int64_t B,
        uint64_t & nb1, uint64_t & nb2, uint64_t & nb3) {
    if (t->ne[0] == 1 && t->ne[1] == H && t->ne[2] == T && t->ne[3] == B) {
        nb1 = t->nb[1];
        nb2 = t->nb[2];
        nb3 = t->nb[3];
    } else {
        nb1 = t->nb[0];
        nb2 = t->nb[1];
        nb3 = t->nb[2];
    }
}

static void ggml_metal_gdn_kda_g_strides(const ggml_tensor * t, int64_t S_v, int64_t H, int64_t T, int64_t B,
        uint64_t & nb1, uint64_t & nb2, uint64_t & nb3) {
    if (t->ne[0] == S_v * H && t->ne[1] == T * B && t->ne[2] == 1 && t->ne[3] == 1) {
        nb1 = (uint64_t) S_v * sizeof(float);
        nb2 = t->nb[1];
        nb3 = (uint64_t) T * t->nb[1];
    } else if (t->ne[0] == S_v && t->ne[1] == H && t->ne[2] == T * B && t->ne[3] == 1) {
        nb1 = t->nb[1];
        nb2 = t->nb[2];
        nb3 = (uint64_t) T * t->nb[2];
    } else {
        nb1 = t->nb[1];
        nb2 = t->nb[2];
        nb3 = t->nb[3];
    }
}

static bool ggml_metal_gdn_state_fusion_on(ggml_metal_op_t ctx) {
    static const bool disabled = TOSH_ENV("TOSH_GDN_STATE_FUSION_DISABLE") != nullptr;
    return ctx->use_fusion() && !ctx->use_concurrency && !disabled;
}

static const ggml_metal_gdn_plan & ggml_metal_gdn_plan_get(ggml_metal_op_t ctx, int gidx) {
    if (ctx->gdn_plan_idx != gidx) {
        ctx->gdn_plan     = ggml_metal_gdn_analyze(ctx->graph(), gidx, true);
        ctx->gdn_plan_idx = gidx;
    }
    return ctx->gdn_plan;
}

// true when node idx is a pre- or post-op that a nearby gated_delta_net takes over
static bool ggml_metal_gdn_state_skip(ggml_metal_op_t ctx, int idx) {
    const ggml_cgraph * gf   = ctx->graph();
    const int           gidx = ctx->graph_index(idx);
    const ggml_tensor * node = gf->nodes[gidx];

    if (node->type != GGML_TYPE_F32) {
        return false;
    }

    if (node->op == GGML_OP_CPY) {
        if (!node->src[0] || node->src[0]->op != GGML_OP_VIEW) {
            return false;
        }
        for (int i = gidx - 1; i >= std::max(0, gidx - 32); --i) {
            if (gf->nodes[i]->op != GGML_OP_GATED_DELTA_NET) {
                continue;
            }
            const ggml_metal_gdn_plan & plan = ggml_metal_gdn_plan_get(ctx, i);
            if (plan.fold_dst == node ||
                (plan.has_store_pend &&
                 (node == plan.cpy_k || node == plan.cpy_v || node == plan.cpy_g || node == plan.cpy_b))) {
                return true;
            }
            return false;
        }
        return false;
    }

    if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }

    // fast O(1) pre-filters so non-GDN graph nodes never scan forward
    if (node->op == GGML_OP_GET_ROWS) {
        if (!node->src[0] || node->src[0]->type != GGML_TYPE_F32) {
            return false;
        }
    } else if (node->op == GGML_OP_RMS_NORM) {
        if (node->ne[2] < 1 || node->ne[2] > 8) {
            return false;
        }
    } else if (node->op == GGML_OP_SCALE) {
        if (!node->src[0]) {
            return false;
        }
        const bool is_l2  = node->ne[2] >= 1 && node->ne[2] <= 8 && node->src[0]->op == GGML_OP_RMS_NORM;
        const bool is_sc1 = node->src[0]->op == GGML_OP_MUL && ggml_get_op_params_f32(node, 0) == -1.0f;
        const bool is_sc2 = node->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(node->src[0]) == GGML_UNARY_OP_SIGMOID;
        if (!is_l2 && !is_sc1 && !is_sc2) {
            return false;
        }
    } else if (node->op == GGML_OP_UNARY) {
        const ggml_unary_op u = ggml_get_unary_op(node);
        if (u != GGML_UNARY_OP_SIGMOID && u != GGML_UNARY_OP_SOFTPLUS) {
            return false;
        }
    } else if (node->op == GGML_OP_ADD) {
        if (!node->src[0] || !node->src[1]) {
            return false;
        }
        const bool h0 = node->src[0]->ne[0] == node->ne[0] && node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1 &&
                        (node->src[0]->ne[1] == 1 || (node->ne[0] > 1 && node->src[0]->ne[1] == node->ne[1]));
        const bool h1 = node->src[1]->ne[0] == node->ne[0] && node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
                        (node->src[1]->ne[1] == 1 || (node->ne[0] > 1 && node->src[1]->ne[1] == node->ne[1]));
        if (!h0 && !h1) {
            return false;
        }
    } else if (node->op == GGML_OP_MUL) {
        if (!node->src[0] || !node->src[1]) {
            return false;
        }
        const bool sp0 = node->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(node->src[0]) == GGML_UNARY_OP_SOFTPLUS;
        const bool sp1 = node->src[1]->op == GGML_OP_UNARY && ggml_get_unary_op(node->src[1]) == GGML_UNARY_OP_SOFTPLUS;
        const bool ha0 = node->src[0]->ne[0] == 1 && node->src[0]->ne[1] == node->ne[1] && node->src[0]->ne[2] == 1 && node->src[0]->ne[3] == 1;
        const bool ha1 = node->src[1]->ne[0] == 1 && node->src[1]->ne[1] == node->ne[1] && node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1;
        if (!sp0 && !sp1 && !ha0 && !ha1) {
            return false;
        }
    } else {
        return false;
    }

    for (int i = gidx + 1; i <= std::min(gf->n_nodes - 1, gidx + 128); ++i) {
        if (gf->nodes[i]->op != GGML_OP_GATED_DELTA_NET) {
            continue;
        }
        const ggml_metal_gdn_plan & plan = ggml_metal_gdn_plan_get(ctx, i);
        if ((plan.rows_src && node == plan.rows_src) ||
            (plan.use_prows && (node == plan.pk_gr || node == plan.pv_gr || node == plan.pgb_gr)) ||
            (plan.use_l2q && (node == plan.l2q_norm || node == plan.l2q_scale)) ||
            (plan.use_l2k && (node == plan.l2k_norm || node == plan.l2k_scale)) ||
            (plan.use_raw_fuse && (node == plan.raw_sig || node == plan.raw_add || node == plan.raw_sp || node == plan.raw_mul ||
                                   node == plan.raw_sc1 || node == plan.raw_gsig || node == plan.raw_sc2))) {
            return true;
        }
    }
    return false;
}

// out_prod(a, b) = a b^T, which the backward of a matrix product takes with b the transposed gradient: the GEMM
// reads a transposed and the gradient as its usual K-contiguous columns, so neither is copied
int ggml_metal_op_out_prod(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];

    // one side of at most 32 rows (the gradient of a LoRA factor): outer products over k, nothing transposed
    if (a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && b->nb[0] == sizeof(float) &&
        (a->ne[0] <= 32 || b->ne[0] <= 32)) {
        const bool    small_a = a->ne[0] <= b->ne[0];
        const int64_t ns      = small_a ? a->ne[0] : b->ne[0];
        const int64_t nl      = small_a ? b->ne[0] : a->ne[0];
        const int     smax    = ns <= 16 ? 16 : 32;

        char name[64];
        snprintf(name, sizeof(name), "kernel_out_prod_small_f32_%d_%s", smax, small_a ? "a" : "b");
        ggml_metal_pipeline_with_params pipeline = ggml_metal_library_get_pipeline(lib, name);
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
        }

        ggml_metal_kargs_mul_mm sargs = {
            /*.ne00 =*/ (int32_t) a->ne[1],
            /*.ne02 =*/ 1,
            /*.nb01 =*/ a->nb[1],
            /*.nb02 =*/ a->nb[2],
            /*.nb03 =*/ a->nb[3],
            /*.ne12 =*/ 1,
            /*.nb10 =*/ b->nb[0],
            /*.nb11 =*/ b->nb[1],
            /*.nb12 =*/ b->nb[2],
            /*.nb13 =*/ b->nb[3],
            /*.ne0  =*/ (int32_t) op->ne[0],
            /*.ne1  =*/ (int32_t) op->ne[1],
            /*.r2   =*/ 1,
            /*.r3   =*/ 1,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &sargs, sizeof(sargs), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(a),  1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(b),  2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 3);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 4*64*smax*sizeof(float), 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (nl + 63)/64, 1, 1, 256, 1, 1);

        return 1;
    }

    ggml_metal_kargs_mul_mm args = {
        /*.ne00 =*/ (int32_t) a->ne[1],
        /*.ne02 =*/ (int32_t) a->ne[2],
        /*.nb01 =*/ a->nb[1],
        /*.nb02 =*/ a->nb[2],
        /*.nb03 =*/ a->nb[3],
        /*.ne12 =*/ (int32_t) op->ne[2],
        /*.nb10 =*/ b->nb[1],
        /*.nb11 =*/ b->nb[0],
        /*.nb12 =*/ b->nb[2],
        /*.nb13 =*/ b->nb[3],
        /*.ne0  =*/ (int32_t) op->ne[0],
        /*.ne1  =*/ (int32_t) op->ne[1],
        /*.r2   =*/ 1,
        /*.r3   =*/ 1,
    };

    // a quantized or f16 weight takes the half tile, with each gradient column scaled into it first
    const bool cs = (a->type == GGML_TYPE_Q8_0 || a->type == GGML_TYPE_F16) && TOSH_ENV("TOSH_OUT_PROD_CS_DISABLE") == nullptr;
    if (cs) {
        ggml_metal_kargs_mul_mm sargs = args;
        sargs.ne02 = (int32_t) (op->ne[2]*op->ne[3]);

        ggml_metal_pipeline_with_params ps = ggml_metal_library_get_pipeline(lib, "kernel_out_prod_colscale");
        if (!ps.pipeline) {
            ps = ggml_metal_library_compile_pipeline(lib, "kernel_out_prod_colscale", "kernel_out_prod_colscale", nullptr);
        }
        ggml_metal_encoder_set_pipeline(enc, ps);
        ggml_metal_encoder_set_bytes   (enc, &sargs, sizeof(sargs), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(b),  1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 2);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 32, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, op->ne[1], op->ne[2]*op->ne[3], 1, 256, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    auto pipeline = ggml_metal_library_get_pipeline_mul_mm_ta(lib, op, cs);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(a),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(b),  2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 3);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, (op->ne[1] + pipeline.nr1 - 1)/pipeline.nr1,
            (op->ne[0] + pipeline.nr0 - 1)/pipeline.nr0, op->ne[2]*op->ne[3], 32, pipeline.nsg, 1);

    return 1;
}

// the scratch of the chunked backward, after dst: gc and two halves of d gc per token, the inverse of each chunk,
// w, u and du per token, and the state and its gradient at each chunk
size_t ggml_metal_op_out_prod_extra(const ggml_tensor * op) {
    assert(op->op == GGML_OP_OUT_PROD);

    return op->ne[1]*op->ne[2]*op->ne[3]*sizeof(float);
}

static bool ggml_metal_op_gated_delta_net_use_chunk(const ggml_tensor * op, size_t max_tg_mem, uint64_t * out_elems = nullptr) {
    static const bool disabled = TOSH_ENV("TOSH_GDN_CHUNK_DISABLE") != nullptr;
    static const int64_t min_t_env = []() -> int64_t {
        const char * e = TOSH_ENV("TOSH_GDN_CHUNK_MIN_T");
        return (e && *e) ? std::max<int64_t>(64, atoi(e)) : 0;
    }();
    if (disabled || max_tg_mem < 30336 || !op || op->op != GGML_OP_GATED_DELTA_NET || op->type != GGML_TYPE_F32) {
        return false;
    }

    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * v = op->src[2];
    const ggml_tensor * g = op->src[3];
    const ggml_tensor * b = op->src[4];
    const ggml_tensor * s = op->src[5];
    if (!q || !k || !v || !g || !b || !s ||
        q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32 ||
        g->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32) {
        return false;
    }

    const int32_t K = ggml_get_op_params_i32(op, 0);
    if (K != 1 || v->ne[0] != 128 || q->ne[0] != 128 || k->ne[0] != 128 || g->ne[0] != 1 || b->ne[0] != 1) {
        return false;
    }

    if (q->ne[1] <= 0 || q->ne[1] != k->ne[1] || v->ne[1] <= 0 || v->ne[1] % q->ne[1] != 0 ||
        !ggml_is_contiguous(s) ||
        q->nb[0] != sizeof(float) || k->nb[0] != sizeof(float) || v->nb[0] != sizeof(float) ||
        g->nb[0] != sizeof(float) || b->nb[0] != sizeof(float) ||
        ((q->nb[1] | q->nb[2] | q->nb[3] | k->nb[1] | k->nb[2] | k->nb[3] | v->nb[1] | v->nb[2] | v->nb[3] |
          g->nb[1] | g->nb[2] | g->nb[3] | b->nb[1] | b->nb[2] | b->nb[3]) & 3) != 0) {
        return false;
    }

    if (op->src[6] != nullptr) {
        const ggml_tensor * pk  = op->src[6];
        const ggml_tensor * pv  = op->src[7];
        const ggml_tensor * pgb = op->src[8];
        const ggml_tensor * rep = op->src[9];
        if (!pv || !pgb || !rep ||
            pk->type != GGML_TYPE_F32 || pv->type != GGML_TYPE_F32 || pgb->type != GGML_TYPE_F32 ||
            rep->type != GGML_TYPE_I32 ||
            pk->nb[0] != sizeof(float) || pv->nb[0] != sizeof(float) || pgb->nb[0] != sizeof(float) ||
            rep->nb[0] != sizeof(int32_t) ||
            ((pk->nb[1] | pk->nb[2] | pk->nb[3] | pv->nb[1] | pv->nb[2] | pv->nb[3] |
              pgb->nb[1] | pgb->nb[2] | pgb->nb[3]) & 3) != 0) {
            return false;
        }
    }

    const int64_t T = v->ne[2];
    const int64_t B = v->ne[3];
    const int64_t min_t = min_t_env > 0 ? min_t_env : ((v->ne[1] >= 24) ? 256 : 512);
    if (T < min_t || B <= 0) {
        return false;
    }

    const uint64_t nt  = (uint64_t) ((T + 63) / 64);
    const uint64_t bh  = (uint64_t) v->ne[1] * (uint64_t) B;
    if (bh == 0 || nt > (1ULL << 26) / bh) {
        return false;
    }

    const uint64_t elems = bh * nt * (64ULL + 8256ULL + 8256ULL);
    if (elems > (1ULL << 29)) {
        return false;
    }

    if (out_elems) {
        *out_elems = elems;
    }
    return true;
}

size_t ggml_metal_op_gated_delta_net_extra(const ggml_tensor * op, size_t max_tg_mem) {
    uint64_t elems = 0;
    if (!ggml_metal_op_gated_delta_net_use_chunk(op, max_tg_mem, &elems)) {
        return 0;
    }

    const size_t nbytes = ggml_nbytes(op);
    return (GGML_PAD(nbytes, 256) - nbytes) + (size_t) (elems * sizeof(float));
}

size_t ggml_metal_op_gated_delta_net_back_extra(const ggml_tensor * op) {
    assert(op->op == GGML_OP_GATED_DELTA_NET_BACK);

    const int64_t S  = op->src[2]->ne[0];
    const int64_t BH = op->src[2]->ne[1]*op->src[2]->ne[3];
    const int64_t NT = (op->src[2]->ne[2] + 63)/64;
    const int64_t TP = NT*64;

    const int64_t n = BH*TP*3 + BH*NT*64*64 + 3*BH*TP*S + 2*BH*NT*S*S;

    return GGML_PAD(ggml_nbytes(op), 256) - ggml_nbytes(op) + n*sizeof(float);
}

int ggml_metal_op_gated_delta_net_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * v = op->src[2];
    const ggml_tensor * g = op->src[3];
    const ggml_tensor * b = op->src[4];
    const ggml_tensor * s = op->src[5];
    const ggml_tensor * d = op->src[6];

    const int64_t S = v->ne[0];
    const int32_t H = v->ne[1];
    const int32_t T = v->ne[2];
    const int32_t B = v->ne[3];
    const int32_t NT = (T + 63)/64;

    ggml_metal_kargs_gated_delta_net_back args = {
        /*.H       =*/ H,
        /*.Hq      =*/ (int32_t) q->ne[1],
        /*.T       =*/ T,
        /*.B       =*/ B,
        /*.NT      =*/ NT,
        /*.has_dht =*/ ggml_nelements(d) == S*H*T*B + S*S*H*B,
        /*.nb01    =*/ q->nb[1], q->nb[2], q->nb[3],
        /*.nb11    =*/ k->nb[1], k->nb[2], k->nb[3],
        /*.nb21    =*/ v->nb[1], v->nb[2], v->nb[3],
        /*.nb31    =*/ g->nb[1], g->nb[2], g->nb[3],
        /*.nb41    =*/ b->nb[1], b->nb[2], b->nb[3],
        /*.nb52    =*/ s->nb[2], s->nb[3],
        /*.offs    =*/ GGML_PAD(ggml_nbytes(op), 256),
        /*.scale   =*/ 1.0f/sqrtf((float) S),
    };

    struct stage {
        const char * name;
        int nx, ny, nz;
        size_t smem;
        const ggml_tensor * bufs[7];
    };

    const stage stages[] = {
        { "prep",  NT, H,  B,                    50704, { q, k, v, g, b, d, op } },
        { "fwd_h", 4,  H,  B,                    34048, { k, s, op } },
        { "dhu",   4,  H,  B,                    42496, { q, k, d, op } },
        { "dqkwg", 2,  NT, (int) q->ne[1]*B,     50208, { q, k, d, op } },
        { "wy",    NT, (int) q->ne[1]*B, 1,      51216, { k, v, b, op } },
    };

    for (const stage & st : stages) {
        auto pipeline = ggml_metal_library_get_pipeline_gated_delta_net_back(lib, st.name);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        for (int i = 0; i < 7 && st.bufs[i]; ++i) {
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(st.bufs[i]), i + 1);
        }
        ggml_metal_encoder_set_threadgroup_memory_size(enc, st.smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, st.nx, st.ny, st.nz, 256, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    return 1;
}

int ggml_metal_op_gated_delta_net(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool fusion = ggml_metal_gdn_state_fusion_on(ctx);
    const ggml_metal_gdn_plan plan = fusion
        ? ggml_metal_gdn_plan_get(ctx, ctx->graph_index(idx))
        : ggml_metal_gdn_plan{};

    const ggml_tensor * rows_src = plan.rows_src;
    const ggml_tensor * fold_dst = plan.fold_dst;
    auto invalidate_moe_cache = [&](const ggml_tensor * t) {
        if (t != nullptr && ctx->moe_cache.valid && ggml_metal_op_moe_cache_tensor_hits(ctx, t)) {
            if (ctx->moe_cache.read_in_flight) {
                ggml_metal_op_concurrency_reset(ctx);
            }
            ctx->moe_cache.valid = false;
        }
    };
    invalidate_moe_cache(fold_dst);
    if (plan.has_store_pend) {
        invalidate_moe_cache(plan.cpy_k);
        invalidate_moe_cache(plan.cpy_v);
        invalidate_moe_cache(plan.cpy_g);
        invalidate_moe_cache(plan.cpy_b);
    }

    const bool explicit_raw = ggml_get_op_params_i32(op, 3) != 0;
    const bool use_raw      = explicit_raw || plan.use_raw_fuse;
    const bool use_l2q      = plan.use_l2q;
    const bool use_l2k      = plan.use_l2k;
    const bool use_prows    = plan.use_prows;

    // replay of pending tokens, see ggml_gated_delta_net_ext; without it src 7-8 may hold the raw gates
    const ggml_tensor * pk  = op->src[6];
    const ggml_tensor * pv  = pk ? op->src[7] : nullptr;
    const ggml_tensor * pgb = pk ? op->src[8] : nullptr;
    const ggml_tensor * rep = pk ? op->src[9] : nullptr;

    const ggml_tensor * t_q  = use_l2q ? plan.l2q_x : op->src[0];
    const ggml_tensor * t_k  = use_l2k ? plan.l2k_x : op->src[1];
    const ggml_tensor * t_g  = plan.use_raw_fuse ? plan.raw_alpha : op->src[3];
    const ggml_tensor * t_b  = plan.use_raw_fuse ? plan.raw_beta  : op->src[4];
    const ggml_tensor * t_dt = explicit_raw ? op->src[7] : (plan.use_raw_fuse ? plan.raw_dt : op);
    const ggml_tensor * t_a  = explicit_raw ? op->src[8] : (plan.use_raw_fuse ? plan.raw_a  : op);

    const ggml_tensor * pk_buf  = use_prows ? plan.pk_gr->src[0]  : pk;
    const ggml_tensor * pv_buf  = use_prows ? plan.pv_gr->src[0]  : pv;
    const ggml_tensor * pgb_buf = use_prows ? plan.pgb_gr->src[0] : pgb;

    uint64_t nb31 = 0, nb32 = 0, nb33 = 0;
    uint64_t nb41 = 0, nb42 = 0, nb43 = 0;
    if (plan.use_raw_fuse) {
        if (op->src[3]->ne[0] > 1) {
            ggml_metal_gdn_kda_g_strides(t_g, op->src[2]->ne[0], op->src[2]->ne[1], op->src[2]->ne[2], op->src[2]->ne[3], nb31, nb32, nb33);
        } else {
            ggml_metal_gdn_gb_strides(t_g, op->src[2]->ne[1], op->src[2]->ne[2], op->src[2]->ne[3], nb31, nb32, nb33);
        }
        ggml_metal_gdn_gb_strides(t_b, op->src[2]->ne[1], op->src[2]->ne[2], op->src[2]->ne[3], nb41, nb42, nb43);
    } else {
        nb31 = t_g->nb[1]; nb32 = t_g->nb[2]; nb33 = t_g->nb[3];
        nb41 = t_b->nb[1]; nb42 = t_b->nb[2]; nb43 = t_b->nb[3];
    }

    GGML_TENSOR_LOCALS( int32_t, ne0, t_q,        ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, t_q,        nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, t_k,        ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, t_k,        nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const bool gdn_side_io = rows_src || fold_dst || use_prows || use_l2q || use_l2k || plan.use_raw_fuse || plan.has_store_pend;
    if (ctx->use_concurrency && gdn_side_io) {
        ggml_metal_op_concurrency_reset(ctx);
    }

    const int32_t n_pend = pk ? ggml_get_op_params_i32(op, 1) : 0;
    const int32_t keep   = pk ? ggml_get_op_params_i32(op, 2) : 0;

    const size_t max_tg_mem = ggml_metal_device_get_props(ctx->dev)->max_theadgroup_memory_size;
    if (!use_l2q && !use_l2k && ggml_metal_op_gated_delta_net_use_chunk(op, max_tg_mem)) {
        const int32_t H  = ne21;
        const int32_t Hq = ne01;
        const int32_t T  = ne22;
        const int32_t B  = ne23;
        const int32_t NT = (T + 63) / 64;

        ggml_metal_kargs_gated_delta_net_chunk cargs = {
            /*.H      =*/ H,
            /*.Hq     =*/ Hq,
            /*.T      =*/ T,
            /*.B      =*/ B,
            /*.NT     =*/ NT,
            /*.n_pend =*/ n_pend,
            /*.keep   =*/ keep,
            /*.scale  =*/ 1.0f / sqrtf(128.0f),
            /*.nb01   =*/ nb01, nb02, nb03,
            /*.nb11   =*/ nb11, nb12, nb13,
            /*.nb21   =*/ nb21, nb22, nb23,
            /*.nb31   =*/ nb31, nb32, nb33,
            /*.nb41   =*/ nb41, nb42, nb43,
            /*.s_nb1  =*/ rows_src ? rows_src->src[0]->nb[1] : 0,
            /*.sd_nb1 =*/ fold_dst ? fold_dst->nb[1] : 0,
            /*.nb61   =*/ pk  ? pk->nb[1]  : 0,
            /*.nb62   =*/ pk  ? pk->nb[2]  : 0,
            /*.nb63   =*/ pk  ? (use_prows ? pk_buf->nb[1]  : pk->nb[3])  : 0,
            /*.nb71   =*/ pv  ? pv->nb[1]  : 0,
            /*.nb72   =*/ pv  ? pv->nb[2]  : 0,
            /*.nb73   =*/ pv  ? (use_prows ? pv_buf->nb[1]  : pv->nb[3])  : 0,
            /*.nb81   =*/ pgb ? pgb->nb[1] : 0,
            /*.nb82   =*/ pgb ? pgb->nb[2] : 0,
            /*.nb83   =*/ pgb ? (use_prows ? pgb_buf->nb[1] : pgb->nb[3]) : 0,
            /*.offs   =*/ GGML_PAD(ggml_nbytes(op), 256),
            /*.raw_lb   =*/ plan.use_raw_fuse ? plan.raw_lb   : 0.0f,
            /*.raw_mode =*/ plan.use_raw_fuse ? plan.raw_mode : 0,
        };

        static const bool split_h_disabled = TOSH_ENV("TOSH_GDN_CHUNK_SPLIT_H_DISABLE") != nullptr;
        static const int32_t chunk_bv_env = []() -> int32_t {
            const char * e = TOSH_ENV("TOSH_GDN_CHUNK_BV");
            if (e && *e) {
                int v = atoi(e);
                if (v == 8 || v == 16 || v == 32) {
                    return v;
                }
            }
            return 0;
        }();
        // When Hq*NT*B underfills 64 CUs and G = H/Hq > 1 (e.g. TP4 pp512: Hq=4, H=8, NT=8),
        // split V-heads across threadgroups in prep and fwd_o for full CU utilization.
        const int32_t prep_grid_x = (!split_h_disabled && H > Hq && (int64_t) Hq * (int64_t) NT * (int64_t) B < 64) ? H : Hq;

        auto p_prep = ggml_metal_library_get_pipeline_gated_delta_net_chunk_prep(lib, use_raw);
        ggml_metal_encoder_set_pipeline(enc, p_prep);
        ggml_metal_encoder_set_bytes   (enc, &cargs, sizeof(cargs), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(t_k),                  1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]),           2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(t_g),                  3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(t_b),                  4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(use_raw ? t_dt : op),  5);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(use_raw ? t_a  : op),  6);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),                   7);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 30336, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, prep_grid_x, NT, B, 256, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);

        const int32_t bv = chunk_bv_env ? chunk_bv_env : (((int64_t) H * (int64_t) B >= 16) ? 32 : (((int64_t) H * (int64_t) B <= 8) ? 8 : 16));
        auto p_fwd_h = ggml_metal_library_get_pipeline_gated_delta_net_chunk_fwd_h(
                lib, bv, rows_src != nullptr, fold_dst != nullptr, pk != nullptr, use_prows);
        ggml_metal_encoder_set_pipeline(enc, p_fwd_h);
        ggml_metal_encoder_set_bytes   (enc, &cargs, sizeof(cargs), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(t_q),                                        1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(t_k),                                        2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rows_src ? rows_src->src[0] : op->src[5]),   3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),                                         4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rows_src ? rows_src->src[1] : op),           5);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(fold_dst ? fold_dst : op),                   6);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pk_buf  ? pk_buf  : op->src[0]),             7);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pv_buf  ? pv_buf  : op->src[0]),             8);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pgb_buf ? pgb_buf : op->src[0]),             9);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rep     ? rep     : op->src[0]),            10);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(use_prows ? plan.prows : op->src[0]),       11);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, bv == 32 ? 27136 : (bv == 16 ? 23040 : 20992), 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, H, 128 / bv, B, 256, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);

        auto p_fwd_o = ggml_metal_library_get_pipeline_gated_delta_net_chunk_fwd_o(lib);
        ggml_metal_encoder_set_pipeline(enc, p_fwd_o);
        ggml_metal_encoder_set_bytes   (enc, &cargs, sizeof(cargs), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(t_q), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(t_k), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),  3);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 30336, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, prep_grid_x, NT, B, 256, 1, 1);
    } else {
        auto is_aligned16 = [](const ggml_tensor * t) {
            if (!t) {
                return true;
            }
            const ggml_metal_buffer_id bid = ggml_metal_get_buffer_id(t);
            return ((bid.offs | t->nb[1] | t->nb[2] | t->nb[3]) & 15) == 0;
        };
        const bool pk_a16 = !pk || (((ggml_metal_get_buffer_id(pk_buf).offs | pk->nb[1] | pk->nb[2] | (use_prows ? pk_buf->nb[1] : pk->nb[3])) & 15) == 0);
        const bool g_a16  = op->src[3]->ne[0] == 1 ||
            ((((ggml_metal_get_buffer_id(t_g).offs | nb31 | nb32 | nb33) & 15) == 0) &&
             (!use_raw || ((ggml_metal_get_buffer_id(t_dt).offs & 15) == 0)) &&
             (!pgb || (((ggml_metal_get_buffer_id(pgb_buf).offs | pgb->nb[1] | pgb->nb[2] | (use_prows ? pgb_buf->nb[1] : pgb->nb[3])) & 15) == 0)));
        const bool aligned16 = is_aligned16(t_q) && is_aligned16(t_k) && pk_a16 && g_a16;

        auto pipeline = ggml_metal_library_get_pipeline_gated_delta_net(lib, op, rows_src != nullptr, fold_dst != nullptr,
                use_raw, use_l2q, use_l2k, use_prows, aligned16);

        int ida = 0;

        ggml_metal_kargs_gated_delta_net args = {
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne10 =*/ ne10,
            /*.ne11 =*/ ne11,
            /*.ne12 =*/ ne12,
            /*.ne13 =*/ ne13,
            /*.nb10 =*/ nb10,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.nb13 =*/ nb13,
            /*.ne20 =*/ ne20,
            /*.ne21 =*/ ne21,
            /*.ne22 =*/ ne22,
            /*.ne23 =*/ ne23,
            /*.nb20 =*/ nb20,
            /*.nb21 =*/ nb21,
            /*.nb22 =*/ nb22,
            /*.nb23 =*/ nb23,
            /*.ns02 =*/ (int32_t) (nb02/sizeof(float)),
            /*.ns12 =*/ (int32_t) (nb12/sizeof(float)),
            /*.ns22 =*/ (int32_t) (nb22/sizeof(float)),
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.ne2  =*/ ne2,
            /*.ne3  =*/ ne3,
            /*.nb0  =*/ nb0,
            /*.nb1  =*/ nb1,
            /*.nb2  =*/ nb2,
            /*.nb3  =*/ nb3,
            /*.s_nb1  =*/ rows_src ? rows_src->src[0]->nb[1] : 0,
            /*.sd_nb1 =*/ fold_dst ? fold_dst->nb[1] : 0,
            /*.eps_q  =*/ use_l2q ? plan.eps_q : 0.0f,
            /*.eps_k  =*/ use_l2k ? plan.eps_k : 0.0f,
            /*.n_pend =*/ n_pend,
            /*.keep   =*/ keep,
            /*.nb61   =*/ pk  ? pk->nb[1]  : 0,
            /*.nb62   =*/ pk  ? pk->nb[2]  : 0,
            /*.nb63   =*/ pk  ? (use_prows ? pk_buf->nb[1]  : pk->nb[3])  : 0,
            /*.nb71   =*/ pv  ? pv->nb[1]  : 0,
            /*.nb72   =*/ pv  ? pv->nb[2]  : 0,
            /*.nb73   =*/ pv  ? (use_prows ? pv_buf->nb[1]  : pv->nb[3])  : 0,
            /*.nb81   =*/ pgb ? pgb->nb[1] : 0,
            /*.nb82   =*/ pgb ? pgb->nb[2] : 0,
            /*.nb83   =*/ pgb ? (use_prows ? pgb_buf->nb[1] : pgb->nb[3]) : 0,
            /*.nb31   =*/ nb31,
            /*.nb32   =*/ nb32,
            /*.nb33   =*/ nb33,
            /*.nb41   =*/ nb41,
            /*.nb42   =*/ nb42,
            /*.nb43   =*/ nb43,
            /*.raw_lb   =*/ plan.use_raw_fuse ? plan.raw_lb   : 0.0f,
            /*.raw_mode =*/ plan.use_raw_fuse ? plan.raw_mode : 0,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args),                  ida++);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(t_q),        ida++); // q
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(t_k),        ida++); // k
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++); // v
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(t_g),        ida++); // gate
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(t_b),        ida++); // beta
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rows_src ? rows_src->src[0] : op->src[5]), ida++); // state
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         ida++); // dst
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rows_src ? rows_src->src[1] : op), ida++); // state rows
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(fold_dst ? fold_dst : op),          ida++); // new state
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(use_raw ? t_dt : op), ida++); // dt bias
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(use_raw ? t_a  : op), ida++); // a
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pk_buf  ? pk_buf  : op->src[0]), ida++); // pend_k
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pv_buf  ? pv_buf  : op->src[0]), ida++); // pend_v
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pgb_buf ? pgb_buf : op->src[0]), ida++); // pend_gb
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rep     ? rep     : op->src[0]), ida++); // n_rep
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(use_prows ? plan.prows : op->src[0]), ida++); // prows

        const int nsg = pipeline.nsg;

        if (nsg < 0) {
            // one flat group of 128 threads covers 128/lpr rows
            const int lpr = -nsg;
            ggml_metal_encoder_dispatch_threadgroups(enc, op->src[2]->ne[0]/(128/lpr), op->src[2]->ne[1], op->src[2]->ne[3], 128, 1, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, op->src[2]->ne[0]/nsg, op->src[2]->ne[1], op->src[2]->ne[3], 32, nsg, 1);
        }
    }

    // store pending inputs in one fused pass after GDN finishes reading spk/spv/spgb
    if (plan.has_store_pend) {
        ggml_metal_op_concurrency_reset(ctx);

        const char * kname = "kernel_gdn_store_pending";
        auto sp_pipe = ggml_metal_library_get_pipeline(lib, kname);
        if (!sp_pipe.pipeline) {
            sp_pipe = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
        }

        const ggml_tensor * dk = plan.cpy_k->src[1];
        const ggml_tensor * dv = plan.cpy_v->src[1];
        const ggml_tensor * dg = plan.cpy_g->src[1];
        const ggml_tensor * db = plan.cpy_b->src[1];
        const int32_t n_st = (int32_t) std::min<int64_t>(ne22, n_pend);

        ggml_metal_kargs_gdn_store_pend sargs = {
            /*.S_k      =*/ ne10,
            /*.H_k      =*/ ne11,
            /*.S_v      =*/ ne20,
            /*.H_v      =*/ ne21,
            /*.g0       =*/ (int32_t) op->src[3]->ne[0],
            /*.n_st     =*/ n_st,
            /*.n_seqs   =*/ ne23,
            /*.use_l2k  =*/ use_l2k ? 1 : 0,
            /*.use_raw  =*/ use_raw ? 1 : 0,
            /*.raw_mode =*/ plan.use_raw_fuse ? plan.raw_mode : 0,
            /*.eps_k    =*/ use_l2k ? plan.eps_k : 0.0f,
            /*.raw_lb   =*/ plan.use_raw_fuse ? plan.raw_lb : 0.0f,
            /*.nb_k1    =*/ nb11, nb12, nb13,
            /*.nb_v1   =*/ nb21, nb22, nb23,
            /*.nb_g1   =*/ nb31, nb32, nb33,
            /*.nb_b1   =*/ nb41, nb42, nb43,
            /*.nb_dk1  =*/ dk->nb[1], dk->nb[2], dk->nb[3],
            /*.nb_dv1  =*/ dv->nb[1], dv->nb[2], dv->nb[3],
            /*.nb_dg1  =*/ dg->nb[1], dg->nb[2], dg->nb[3],
            /*.nb_db1  =*/ db->nb[1], db->nb[2], db->nb[3],
        };

        ggml_metal_encoder_set_pipeline(enc, sp_pipe);
        ggml_metal_encoder_set_bytes   (enc, &sargs, sizeof(sargs), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(t_k),                  1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]),           2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(t_g),                  3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(t_b),                  4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(use_raw ? t_dt : op),  5);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(use_raw ? t_a  : op),  6);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dk),                   7);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dv),                   8);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dg),                   9);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(db),                  10);

        ggml_metal_encoder_dispatch_threadgroups(enc, std::max(ne11, ne21), n_st, ne23, 128, 1, 1);
    }

    if (ctx->use_concurrency && gdn_side_io) {
        ggml_metal_op_concurrency_reset(ctx);
    }

    return 1;
}

int ggml_metal_op_turbo_wht(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    int direction;
    memcpy(&direction, op->op_params, sizeof(int));

    const int64_t n_elements = ggml_nelements(op->src[0]);
    const int64_t n_groups = n_elements / 128;

    ggml_metal_kargs_turbo_wht args = {
        /*.n_elements =*/ n_elements,
        /*.direction  =*/ direction,
    };

    const ggml_metal_device_props * props = ggml_metal_device_get_props(ctx->dev);
    if (props->simd_width == 64) {
        if (n_groups <= 0) {
            return 1;
        }
        auto pipeline = ggml_metal_library_get_pipeline_turbo_wht_w64(lib);
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);
        ggml_metal_encoder_dispatch_threadgroups(enc, n_groups, 1, 1, 64, 1, 1);
        return 1;
    }

    auto pipeline = ggml_metal_library_get_pipeline_turbo_wht(lib);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    const int threads_per_tg = 256;
    const int n_threadgroups = (n_groups + threads_per_tg - 1) / threads_per_tg;
    ggml_metal_encoder_dispatch_threadgroups(enc, n_threadgroups, 1, 1, threads_per_tg, 1, 1);

    return 1;
}

int ggml_metal_op_solve_tri(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_solve_tri args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_solve_tri(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    const int nsg = pipeline.nsg;
    const int nw  = ggml_metal_device_get_props(ctx->dev)->simd_width;

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, (ne10 + nsg - 1)/nsg, ne02, ne03, nw, nsg, 1);

    return 1;
}

int ggml_metal_op_set(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    const size_t pnb1 = ((const int32_t *) op->op_params)[0];
    const size_t pnb2 = ((const int32_t *) op->op_params)[1];
    const size_t pnb3 = ((const int32_t *) op->op_params)[2];
    const size_t offs = ((const int32_t *) op->op_params)[3];

    const bool inplace = (bool) ((const int32_t *) op->op_params)[4];

    if (!inplace) {
        // run a separate kernel to cpy src->dst
        // not sure how to avoid this
        // TODO: make a simpler cpy_bytes kernel

        //const id<MTLComputePipelineState> pipeline = ctx->pipelines[GGML_METAL_PIPELINE_TYPE_CPY_F32_F32].obj;
        auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[0]->type, op->type, false);

        ggml_metal_kargs_cpy args = {
            /*.nk0  =*/ ne00,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.ne2  =*/ ne2,
            /*.ne3  =*/ ne3,
            /*.nb0  =*/ nb0,
            /*.nb1  =*/ nb1,
            /*.nb2  =*/ nb2,
            /*.nb3  =*/ nb3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

        // the cpy kernel copies one value per thread, so a long row takes several threadgroups
        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00);
        const int nw0 = (ne00 + nth - 1)/nth;

        ggml_metal_encoder_dispatch_threadgroups(enc, nw0*ne01, ne02, ne03, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[1]->type, op->type, false);

    GGML_ASSERT(ne10 % ggml_blck_size(op->src[1]->type) == 0);

    int64_t nk0 = ne10;
    if (ggml_is_quantized(op->src[1]->type)) {
        nk0 = ne10/16;
    } else if (ggml_is_quantized(op->type)) {
        nk0 = ne10/ggml_blck_size(op->type);
    }

    int nth = std::min<int>(nk0*ne11, 256);

    // when rows are small, we can batch them together in a single threadgroup
    int nrptg = 1;

    // TODO: relax this constraint in the future
    if (ggml_blck_size(op->src[1]->type) == 1 && ggml_blck_size(op->type) == 1) {
        if (nth > nk0) {
            nrptg = (nth + nk0 - 1)/nk0;
            nth   = nk0;

            if (nrptg*nth > 256) {
                nrptg--;
            }
        }
    }

    nth = std::min<int>(nth, nk0);

    ggml_metal_kargs_cpy args = {
        /*.nk0  =*/ nk0,
        /*.ne00 =*/ ne10,
        /*.ne01 =*/ ne11,
        /*.ne02 =*/ ne12,
        /*.ne03 =*/ ne13,
        /*.nb00 =*/ nb10,
        /*.nb01 =*/ nb11,
        /*.nb02 =*/ nb12,
        /*.nb03 =*/ nb13,
        /*.ne0  =*/ ne10,
        /*.ne1  =*/ ne11,
        /*.ne2  =*/ ne12,
        /*.ne3  =*/ ne13,
        /*.nb0  =*/ ggml_element_size(op),
        /*.nb1  =*/ pnb1,
        /*.nb2  =*/ pnb2,
        /*.nb3  =*/ pnb3,
    };

    const int nw0 = nrptg == 1 ? (nk0 + nth - 1)/nth : 1;

    bid_dst.offs += offs;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*(ne11 + nrptg - 1)/nrptg, ne12, ne13, nth, nrptg, 1);

    return 1;
}

int ggml_metal_op_cpy(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    if (op->op == GGML_OP_CONT && ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_CONT_MM_SHORT) {
            ctx->count_fusions(fusion);

            const ggml_tensor * s  = op->src[0]->src[0];
            const ggml_tensor * mm = ctx->node(idx + 1);
            const ggml_tensor * y  = mm->src[1];

            const char * kname = "kernel_mul_mv_f32_f32_short_t0";
            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }

            ggml_metal_kargs_mul_mv_short_t0 targs = {
                /*.ne00  =*/ (int32_t) s->ne[1],
                /*.ne01  =*/ (int32_t) s->ne[0],
                /*.ne11  =*/ (int32_t) y->ne[1],
                /*.s_nb1 =*/ s->nb[1],
                /*.s_nb2 =*/ s->nb[2],
                /*.y_nb1 =*/ y->nb[1],
                /*.y_nb2 =*/ y->nb[2],
                /*.d_nb1 =*/ mm->nb[1],
                /*.d_nb2 =*/ mm->nb[2],
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &targs, sizeof(targs), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(s),  1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(y),  2);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mm), 3);

            const int nth = 64;
            ggml_metal_encoder_dispatch_threadgroups(enc, (targs.ne01 + nth - 1)/nth, targs.ne11, (int) s->ne[2], nth, 1, 1);

            return n;
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_REL_POS_MASK) {
            ctx->count_fusions(fusion);

            const ggml_tensor * bias  = op->src[0]->src[0];
            const ggml_tensor * idxs  = ctx->node(idx + 1)->src[1];
            const ggml_tensor * cpy   = ctx->node(idx + 2);
            const ggml_tensor * add   = ctx->node(idx + 3);
            const ggml_tensor * mask  = add->src[0] == cpy ? add->src[1] : add->src[0];

            const char * kname = "kernel_rel_pos_mask_f32_f16";
            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }

            ggml_metal_kargs_rel_pos_mask margs = {
                /*.n_kv     =*/ (int32_t) add->ne[0],
                /*.n_tq     =*/ (int32_t) add->ne[1],
                /*.n_head   =*/ (int32_t) add->ne[2],
                /*.n_stream =*/ (int32_t) add->ne[3],
                /*.m_ne0    =*/ (int32_t) mask->ne[0],
                /*.m_ne1    =*/ (int32_t) mask->ne[1],
                /*.m_ne2    =*/ (int32_t) mask->ne[2],
                /*.m_ne3    =*/ (int32_t) mask->ne[3],
                /*.nb_b1    =*/ bias->nb[1],
                /*.nb_b2    =*/ bias->nb[2],
                /*.nb_i1    =*/ idxs->nb[1],
                /*.nb_m1    =*/ mask->nb[1],
                /*.nb_m2    =*/ mask->nb[2],
                /*.nb_m3    =*/ mask->nb[3],
                /*.nb_d1    =*/ add->nb[1],
                /*.nb_d2    =*/ add->nb[2],
                /*.nb_d3    =*/ add->nb[3],
            };

            const int nth = 64;
            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &margs, sizeof(margs), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(bias), 1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(idxs), 2);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mask), 3);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(add),  4);
            ggml_metal_encoder_dispatch_threadgroups(enc, (margs.n_kv + nth - 1)/nth, margs.n_head, margs.n_tq * margs.n_stream, nth, 1, 1);

            return n;
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_UNARY_MUL) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_unary_mul(ctx, idx, n, true);
        }
    }

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // only the types kernel_cpy_contig_t_t is instantiated for
    const auto has_contig = [](ggml_type t) {
        return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 || t == GGML_TYPE_I32;
    };
    const bool contig = has_contig(op->src[0]->type) && has_contig(op->type) &&
                        ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op) &&
                        TOSH_ENV("TOSH_CPY_CONTIG_DISABLE") == nullptr;

    if (contig) {
        const int64_t n = ggml_nelements(op);

        ggml_metal_kargs_cpy args = {
            /*.nk0  =*/ n,
            /*.ne00 =*/ ne00, /*.ne01 =*/ ne01, /*.ne02 =*/ ne02, /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00, /*.nb01 =*/ nb01, /*.nb02 =*/ nb02, /*.nb03 =*/ nb03,
            /*.ne0  =*/ ne0,  /*.ne1  =*/ ne1,  /*.ne2  =*/ ne2,  /*.ne3  =*/ ne3,
            /*.nb0  =*/ nb0,  /*.nb1  =*/ nb1,  /*.nb2  =*/ nb2,  /*.nb3  =*/ nb3,
        };

        auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[0]->type, op->type, true);

        const int nth = std::min<int>(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

        ggml_metal_encoder_dispatch_threadgroups(enc, (n + nth - 1)/nth, 1, 1, nth, 1, 1);

        return 1;
    }

    const ggml_metal_device_props * props_cpy = ggml_metal_device_get_props(ctx->dev);
    const ggml_type tsrc = op->src[0]->type;
    const ggml_type tdst = op->type;
    const bool allow_bf16_tr = props_cpy->has_bfloat;
    const bool is_tr_type =
        (tsrc == GGML_TYPE_F32 || tsrc == GGML_TYPE_F16 || (allow_bf16_tr && tsrc == GGML_TYPE_BF16)) &&
        (tdst == GGML_TYPE_F32 || tdst == GGML_TYPE_F16 || (allow_bf16_tr && tdst == GGML_TYPE_BF16));

    // source contiguous along dim 1 (e.g. ggml_cont(ggml_transpose(x))): copy in 32x32 tiles so reads and writes coalesce
    const bool use_transpose =
        is_tr_type &&
        ggml_are_same_shape(op->src[0], op) &&
        std::min<int64_t>(ne00, 32)*std::min<int64_t>(ne01, 32) >= 256 &&
        nb01 == ggml_type_size(tsrc) && nb00 >= ne01*nb01 && nb0 == ggml_type_size(tdst) &&
        TOSH_ENV("TOSH_CPY_TRANSPOSE_DISABLE") == nullptr;

    if (use_transpose) {
        ggml_metal_kargs_cpy args = {
            /*.nk0  =*/ ne00,
            /*.ne00 =*/ ne00, /*.ne01 =*/ ne01, /*.ne02 =*/ ne02, /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00, /*.nb01 =*/ nb01, /*.nb02 =*/ nb02, /*.nb03 =*/ nb03,
            /*.ne0  =*/ ne0,  /*.ne1  =*/ ne1,  /*.ne2  =*/ ne2,  /*.ne3  =*/ ne3,
            /*.nb0  =*/ nb0,  /*.nb1  =*/ nb1,  /*.nb2  =*/ nb2,  /*.nb3  =*/ nb3,
        };
        auto pipeline = ggml_metal_library_get_pipeline_cpy_transpose(lib, tsrc, tdst);
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*33*sizeof(float), 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (ne00 + 31)/32, (ne01 + 31)/32, ne02*ne03, 32, 8, 1);
        return 1;
    }

    // reshaping transposed f32 view into a contiguous dst with different shape
    if ((props_cpy->simd_width == 32 || props_cpy->simd_width == 64) && !props_cpy->has_unified_memory &&
        tsrc == GGML_TYPE_F32 && tdst == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
        !ggml_are_same_shape(op->src[0], op) &&
        nb01 == sizeof(float) && nb00 > nb01 && ne00 >= 32 && ne01 >= 32 &&
        TOSH_ENV("TOSH_CPY_TRANSPOSE_DISABLE") == nullptr) {
        ggml_metal_kargs_cpy args = {
            /*.nk0  =*/ ne00,
            /*.ne00 =*/ ne00, /*.ne01 =*/ ne01, /*.ne02 =*/ ne02, /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00, /*.nb01 =*/ nb01, /*.nb02 =*/ nb02, /*.nb03 =*/ nb03,
            /*.ne0  =*/ ne0,  /*.ne1  =*/ ne1,  /*.ne2  =*/ ne2,  /*.ne3  =*/ ne3,
            /*.nb0  =*/ nb0,  /*.nb1  =*/ nb1,  /*.nb2  =*/ nb2,  /*.nb3  =*/ nb3,
        };
        ggml_metal_pipeline_with_params pipeline = ggml_metal_library_get_pipeline(lib, "kernel_cpy_transpose_f32");
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(lib, "kernel_cpy_transpose_f32", "kernel_cpy_transpose_f32", nullptr);
        }
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*33*sizeof(float), 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (ne00 + 31)/32, (ne01 + 31)/32, ne02*ne03, 32, 8, 1);
        return 1;
    }

    const auto f32_f16 = [](ggml_type t) { return t == GGML_TYPE_F32 || t == GGML_TYPE_F16; };
    const bool flat = (props_cpy->simd_width == 32 || props_cpy->simd_width == 64) && !props_cpy->has_unified_memory &&
                      f32_f16(op->src[0]->type) && f32_f16(op->type) && ggml_is_contiguous(op) &&
                      (ne00 != ne0 || ne01 != ne1 || ne02 != ne2) && TOSH_ENV("TOSH_CPY_FLAT_DISABLE") == nullptr;

    auto pipeline = flat ? ggml_metal_library_get_pipeline_cpy_flat(lib, op->src[0]->type, op->type)
                         : ggml_metal_library_get_pipeline_cpy(lib, op->src[0]->type, op->type, false);

    GGML_ASSERT(ne00 % ggml_blck_size(op->src[0]->type) == 0);

    const auto is_turbo = [](ggml_type t) {
        return t == GGML_TYPE_TURBO2_0 || t == GGML_TYPE_TURBO3_0 || t == GGML_TYPE_TURBO4_0;
    };

    int64_t nk0 = ne00;
    if (is_turbo(op->src[0]->type)) {
        // turbo dequant does the inverse WHT over the whole 128-element group per thread
        nk0 = ne00/ggml_blck_size(op->src[0]->type);
    } else if (ggml_is_quantized(op->src[0]->type)) {
        nk0 = ne00/16;
    } else if (ggml_is_quantized(op->type)) {
        nk0 = ne00/ggml_blck_size(op->type);
    }

    int nth = std::min<int>(nk0*ne01, 256);

    // when rows are small, we can batch them together in a single threadgroup
    int nrptg = 1;

    // TODO: relax this constraint in the future
    if (ggml_blck_size(op->src[0]->type) == 1 && ggml_blck_size(op->type) == 1) {
        if (nth > nk0) {
            nrptg = (nth + nk0 - 1)/nk0;
            nth   = nk0;

            if (nrptg*nth > 256) {
                nrptg--;
            }
        }
    }

    nth = std::min<int>(nth, nk0);

    ggml_metal_kargs_cpy args = {
        /*.nk0  =*/ nk0,
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    const int nw0 = nrptg == 1 ? (nk0 + nth - 1)/nth : 1;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*(ne01 + nrptg - 1)/nrptg, ne02, ne03, nth, nrptg, 1);

    return 1;
}

int ggml_metal_op_pool_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t * opts = op->op_params;
    ggml_op_pool op_pool = (ggml_op_pool) opts[0];

    const int32_t k0 = opts[1];
    const int32_t s0 = opts[2];
    const int32_t p0 = opts[3];

    const int64_t IW = op->src[0]->ne[0];
    const int64_t OW = op->ne[0];

    const int64_t np = ggml_nelements(op);

    ggml_metal_kargs_pool_1d args_pool_1d = {
        /* .k0 = */  k0,
        /* .s0 = */  s0,
        /* .p0 = */  p0,
        /* .IW = */  IW,
        /* .OW = */  OW,
        /* .np = */  np
    };

    auto pipeline = ggml_metal_library_get_pipeline_pool_1d(lib, op, op_pool);

    const int simd_width = ggml_metal_device_get_props(ctx->dev)->simd_width;
    const int max_tptg   = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
    const int max_nth    = std::max(simd_width, (std::min(256, std::min(max_tptg, simd_width*simd_width))/simd_width)*simd_width);
    const int nth_raw    = std::min(max_nth, std::max(1, k0));
    const int nth        = std::min(max_nth, ((nth_raw + simd_width - 1)/simd_width)*simd_width);
    const int ntg = (int) np;

    const size_t smem = op_pool == GGML_OP_POOL_AVG ?
        2*(size_t) simd_width*sizeof(float) :
        (size_t) simd_width*sizeof(float);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args_pool_1d, sizeof(args_pool_1d),  0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_fwht(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    ggml_tensor * src1 = op->src[1];

    const int64_t n = src1->ne[0];
    const int64_t nrows = ggml_nrows(src1);

    ggml_metal_kargs_fwht args = {
        /*.nrows = */ (int32_t) nrows,
    };

    const int simd_size = ggml_metal_device_get_props(ctx->dev)->simd_width;

    auto pipeline = ggml_metal_library_get_pipeline_fwht(lib, n, src1->type, simd_size == 64);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(src1), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 2);

    const int th_max = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);

    if (n >= GGML_METAL_FWHT_TG_MIN_N) {
        GGML_ASSERT(th_max >= GGML_METAL_FWHT_TG_NT);
        ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, GGML_METAL_FWHT_TG_NT, 1, 1);

        return 1;
    }

    int sg_per_tg = 2;
    sg_per_tg = std::min(sg_per_tg, th_max/simd_size);
    sg_per_tg = std::max(sg_per_tg, 1);

    const int64_t n_tg = (nrows + sg_per_tg - 1) / sg_per_tg;
    ggml_metal_encoder_dispatch_threadgroups(enc, n_tg, 1, 1, simd_size*sg_per_tg, 1, 1);

    return 1;
}

static int32_t ggml_metal_use_count(const ggml_cgraph * gf, const ggml_tensor * t) {
    const size_t pos = ggml_hash_find(&gf->visited_hash_set, t);
    if (!ggml_bitset_get(gf->visited_hash_set.used, pos)) {
        return 0;
    }
    return gf->use_counts[pos];
}

// the tensor under a chain of single-use reshapes, or nullptr if any of them is read elsewhere
static const ggml_tensor * ggml_metal_unwrap_reshape(const ggml_cgraph * gf, const ggml_tensor * t) {
    while (t && t->op == GGML_OP_RESHAPE) {
        if (ggml_metal_use_count(gf, t) != 1) {
            return nullptr;
        }
        t = t->src[0];
    }
    return t;
}

// rms_norm -> mul by the norm weight -> the Hadamard transform of a folded weight's input, all
// adjacent: one kernel writes the transform, and the norm too when other nodes read it
static int ggml_metal_op_rms_norm_fwht(ggml_metal_op_t ctx, int idx) {
    static const bool disabled = TOSH_ENV("TOSH_NORM_FWHT_FUSION_DISABLE") != nullptr;
    if (disabled || idx + 3 >= ctx->n_nodes()) {
        return 0;
    }
    const ggml_cgraph * gf = ctx->graph();

    // an add before the norm (the residual) is taken in as well
    const ggml_tensor * add = ctx->node(idx)->op == GGML_OP_ADD ? ctx->node(idx) : nullptr;
    const int i0 = add ? idx + 1 : idx;
    if (i0 + 3 >= ctx->n_nodes()) {
        return 0;
    }

    const ggml_tensor * nrm = ctx->node(i0);
    const ggml_tensor * mw  = ctx->node(i0 + 1);
    const ggml_tensor * ms  = ctx->node(i0 + 2);
    const ggml_tensor * mm  = ctx->node(i0 + 3);

    if (nrm->op != GGML_OP_RMS_NORM || mw->op != GGML_OP_MUL || ms->op != GGML_OP_MUL || mm->op != GGML_OP_MUL_MAT ||
        ggml_get_op_params_i32(mm, 1) != GGML_HINT_SRC0_IS_HADAMARD || mm->src[1]->ne[0] != 1024) {
        return 0;
    }
    const ggml_tensor * x = nrm->src[0];
    const int64_t ne00 = x->ne[0];
    const ggml_tensor * w     = mw->src[0] == nrm ? mw->src[1] : mw->src[0];
    const ggml_tensor * signs = ms->src[1];

    const bool ok =
        x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && ne00 % 1024 == 0 && ne00/1024 <= 8 &&
        x->ne[2] == 1 && x->ne[3] == 1 && ggml_are_same_shape(nrm, x) &&
        (mw->src[0] == nrm || mw->src[1] == nrm) && ggml_are_same_shape(mw, nrm) && mw->type == GGML_TYPE_F32 &&
        w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && ggml_nelements(w) == ne00 &&
        ms->src[0] == mw && ggml_are_same_shape(ms, mw) && ms->type == GGML_TYPE_F32 &&
        signs->type == GGML_TYPE_F32 && ggml_is_contiguous(signs) && ggml_nelements(signs) == ne00 &&
        ggml_is_contiguous(mw) && ggml_is_contiguous(mm) && mm->type == GGML_TYPE_F32 &&
        ggml_metal_use_count(gf, nrm) == 1 && ggml_metal_use_count(gf, ms) == 1 &&
        !(nrm->flags & GGML_TENSOR_FLAG_OUTPUT) && !(ms->flags & GGML_TENSOR_FLAG_OUTPUT) &&
        ggml_metal_unwrap_reshape(gf, mm->src[1]) == ms &&
        !ggml_metal_ranges_overlap(mm, mw) && !ggml_metal_ranges_overlap(mm, w) && !ggml_metal_ranges_overlap(mm, signs);
    if (!ok) {
        return 0;
    }
    const ggml_tensor * a1 = nullptr;
    if (add) {
        const ggml_tensor * a0 = add->src[0];
        a1 = add->src[1];
        if (x != add || a0->type != GGML_TYPE_F32 || a1->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(a0, add) || !ggml_are_same_shape(a1, add) ||
            a0->nb[0] != sizeof(float) || a1->nb[0] != sizeof(float) || add->nb[0] != sizeof(float) ||
            ggml_metal_ranges_overlap(mm, a0) || ggml_metal_ranges_overlap(mm, a1) || ggml_metal_ranges_overlap(mm, add) ||
            ggml_metal_ranges_overlap(mw, a0) || ggml_metal_ranges_overlap(mw, a1)) {
            return 0;
        }
        x = a0;
    }

    const bool write_norm = ggml_metal_use_count(gf, mw) > 1 || (mw->flags & GGML_TENSOR_FLAG_OUTPUT);
    const int simd_size = ggml_metal_device_get_props(ctx->dev)->simd_width;

    const char * base = simd_size == 64 ? "kernel_rms_norm_fwht_f32_w64" : "kernel_rms_norm_fwht_f32";
    ggml_metal_pipeline_with_params pipeline = ggml_metal_library_get_pipeline(ctx->lib, base);
    if (!pipeline.pipeline) {
        pipeline = ggml_metal_library_compile_pipeline(ctx->lib, base, base, nullptr);
    }

    ggml_metal_kargs_rms_norm_fwht args = {
        /*.ne00       =*/ (int32_t) ne00,
        /*.eps        =*/ ggml_get_op_params_f32(nrm, 0),
        /*.nb01       =*/ x->nb[1],
        /*.nb1n       =*/ mw->nb[1],
        /*.nb1h       =*/ (uint64_t) ne00*sizeof(float),
        /*.write_norm =*/ write_norm,
        /*.add        =*/ add != nullptr,
        /*.nb11       =*/ a1 ? a1->nb[1] : 0,
        /*.nb1a       =*/ add ? add->nb[1] : 0,
    };

    ggml_metal_encoder_t enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),     1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),     2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(signs), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mw),    4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mm),    5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(a1 ? a1 : x),   6);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(add ? add : mw), 7);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, (64 + ne00)*sizeof(float), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, x->ne[1], 1, 1, 128*(ne00/1024), 1, 1);

    return add ? 5 : 4;
}

// [CONT of a permuted view] -> MUL by a sign vector -> MUL_MAT with the Hadamard hint, as the
// graph builds the activation transform of a Hadamard-folded weight: one kernel instead of three
int ggml_metal_op_fwht_fused(ggml_metal_op_t ctx, int idx) {
    const ggml_cgraph * gf = ctx->graph();

    const ggml_tensor * cont = nullptr;
    int i = idx;
    if (ctx->node(i)->op == GGML_OP_CONT) {
        cont = ctx->node(i);
        i++;
    }
    if (i + 1 >= ctx->n_nodes()) {
        return 0;
    }

    const ggml_tensor * mul = ctx->node(i);
    const ggml_tensor * mm  = ctx->node(i + 1);

    if (mul->op != GGML_OP_MUL || mm->op != GGML_OP_MUL_MAT ||
        ggml_get_op_params_i32(mm, 1) != GGML_HINT_SRC0_IS_HADAMARD) {
        return 0;
    }

    const ggml_tensor * x     = mul->src[0];
    const ggml_tensor * signs = mul->src[1];
    const int64_t n = mm->src[1]->ne[0];

    const bool shapes_ok =
        mul->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && signs->type == GGML_TYPE_F32 &&
        mm->type == GGML_TYPE_F32 && ggml_are_same_shape(mul, x) &&
        ggml_is_contiguous(signs) && ggml_nelements(signs) == x->ne[0] && signs->ne[0] == x->ne[0] &&
        x->ne[0] % n == 0 && (n == 512 || n == 1024) &&
        ggml_is_contiguous(mm) && ggml_are_same_shape(mm, mm->src[1]);
    if (!shapes_ok) {
        return 0;
    }

    // every intermediate must be read only by the next step, since none of them gets written
    if (ggml_metal_use_count(gf, mul) != 1 || (mul->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_metal_unwrap_reshape(gf, mm->src[1]) != mul) {
        return 0;
    }

    // with the copy, only the regrouping [hd, nk, rep] -> [hd, rep, nk] of a contiguous tensor
    const ggml_tensor * src = x;
    int hd = 0, rep = 0, nk = 0;
    if (cont) {
        const ggml_tensor * p = cont->src[0];
        if (ggml_metal_use_count(gf, cont) != 1 || (cont->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_metal_unwrap_reshape(gf, x) != cont || cont->type != GGML_TYPE_F32 ||
            p->op != GGML_OP_PERMUTE || p->type != GGML_TYPE_F32 || !ggml_is_contiguous(p->src[0])) {
            return 0;
        }
        hd  = (int) p->ne[0];
        rep = (int) p->ne[1];
        nk  = (int) p->ne[2];
        const size_t es = sizeof(float);
        const int64_t W = (int64_t) hd*rep*nk;
        if (p->nb[0] != es || p->nb[1] != es*hd*nk || p->nb[2] != es*hd || p->nb[3] != es*W ||
            x->ne[0] != W || W % n != 0 || hd > INT16_MAX || rep > INT16_MAX || nk > INT16_MAX) {
            return 0;
        }
        src = p;
    } else if (!ggml_is_contiguous(x)) {
        return 0;
    }

    const int64_t nrows = ggml_nelements(mm) / n;

    ggml_metal_kargs_fwht_fused args = {
        /*.nrows =*/ (int32_t) nrows,
        /*.nsign =*/ (int32_t) signs->ne[0],
    };

    const int simd_size = ggml_metal_device_get_props(ctx->dev)->simd_width;

    auto pipeline = ggml_metal_library_get_pipeline_fwht_fused(ctx->lib, (int) n, hd, rep, nk, simd_size == 64);

    ggml_metal_encoder_t enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(src),   1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(signs), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mm),    3);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, n*sizeof(float), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, 128, 1, 1);

    return i + 2 - idx;
}

int ggml_metal_op_pool_2d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t * opts = op->op_params;
    ggml_op_pool op_pool = (ggml_op_pool) opts[0];

    const int32_t k0 = opts[1];
    const int32_t k1 = opts[2];
    const int32_t s0 = opts[3];
    const int32_t s1 = opts[4];
    const int32_t p0 = opts[5];
    const int32_t p1 = opts[6];

    const int64_t IH = op->src[0]->ne[1];
    const int64_t IW = op->src[0]->ne[0];

    const int64_t N  = op->ne[3];
    const int64_t OC = op->ne[2];
    const int64_t OH = op->ne[1];
    const int64_t OW = op->ne[0];

    const int64_t np = N * OC * OH * OW;

    ggml_metal_kargs_pool_2d args_pool_2d = {
        /* .k0 = */ k0,
        /* .k1 = */ k1,
        /* .s0 = */ s0,
        /* .s1 = */ s1,
        /* .p0 = */ p0,
        /* .p1 = */ p1,
        /* .IH = */ IH,
        /* .IW = */ IW,
        /* .OH = */ OH,
        /* .OW = */ OW,
        /* .np = */ np
    };

    auto pipeline = ggml_metal_library_get_pipeline_pool_2d(lib, op, op_pool);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), (int) np);
    const int ntg = (np + nth - 1) / nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args_pool_2d, sizeof(args_pool_2d), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 1;
}

// the number of nodes from idx on that the fusion table fuses as pattern id into one dispatch, 1 if it fuses none
static int ggml_metal_op_try_fusion(ggml_metal_op_t ctx, int idx, ggml_metal_fusion_id id) {
    if (!ctx->use_fusion()) {
        return 1;
    }

    int n = 1;
    const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
    if (fusion == nullptr || ggml_metal_fusion_get_id(fusion) != id) {
        return 1;
    }

    ctx->count_fusions(fusion);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: %s to %s, %d nodes\n", __func__, ggml_op_name(ctx->node(idx)->op), ggml_op_name(ctx->node(idx + n - 1)->op), n);
    }

    return n;
}

static int ggml_metal_op_mul_mat_mma(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);

    // the MMA store adds the residual when the table fuses the ADD after this mat-mul
    const int  n_fuse   = ggml_metal_op_try_fusion(ctx, idx, GGML_METAL_FUSION_MUL_MAT_ADD);
    const bool fuse_add = n_fuse > 1;

    const ggml_tensor * dst = op;
    const ggml_tensor * res = dst;

    if (fuse_add) {
        dst = ctx->node(idx + n_fuse - 1);
        // the residual is the other operand of the ADD, by identity: it can itself be a MUL_MAT output
        res = dst->src[0] == op ? dst->src[1] : dst->src[0];
    }

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_mma_auto(lib, op, fuse_add);

    ggml_metal_kargs_mul_mv_ext args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne10  =*/ ne10,
        /*.ne11  =*/ ne11,
        /*.ne12  =*/ ne12,
        /*.nb10  =*/ nb10,
        /*.nb11  =*/ nb11,
        /*.nb12  =*/ nb12,
        /*.nb13  =*/ nb13,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.r2    =*/ (int16_t) (ne12/ne02),
        /*.r3    =*/ (int16_t) (ne13/ne03),
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst),        3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(res),        4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    const int rows0 = pipeline.nr0;
    const int rows1 = pipeline.nr1;

    ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + rows0 - 1)/rows0, (ne11 + rows1 - 1)/rows1, ne12*ne13, 32, pipeline.nsg, 1);

    return n_fuse;
}

// the generic mat-vec kernel, or its 2-row Q4_0 variant if nc
static int ggml_metal_op_mul_mat_mv(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);

    const int16_t r2 = ne12/ne02;
    const int16_t r3 = ne13/ne03;

    if (op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
        ne00 > 0 && ne00 < 32 && ne00 % 4 == 0 && nb00 == sizeof(float) && nb10 == sizeof(float) &&
        nb01 % 16 == 0 && (ne02 == 1 || nb02 % 16 == 0) && (ne03 == 1 || nb03 % 16 == 0) &&
        nb11 % 16 == 0 && (ne12 == 1 || nb12 % 16 == 0) && (ne13 == 1 || nb13 % 16 == 0) &&
        ne11 >= 4 && ne01 >= 64) {
        const ggml_metal_buffer_id bid0 = ggml_metal_get_buffer_id(op->src[0]);
        const ggml_metal_buffer_id bid1 = ggml_metal_get_buffer_id(op->src[1]);
        if (bid0.offs % 16 == 0 && bid1.offs % 16 == 0) {
            const char * kname = "kernel_mul_mv_f32_f32_short_b4";
            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }

            ggml_metal_kargs_mul_mv args = {
                /*.ne00 =*/ ne00, /*.ne01 =*/ ne01, /*.ne02 =*/ ne02,
                /*.nb00 =*/ nb00, /*.nb01 =*/ nb01, /*.nb02 =*/ nb02, /*.nb03 =*/ nb03,
                /*.ne10 =*/ ne10, /*.ne11 =*/ ne11, /*.ne12 =*/ ne12,
                /*.nb10 =*/ nb10, /*.nb11 =*/ nb11, /*.nb12 =*/ nb12, /*.nb13 =*/ nb13,
                /*.ne0  =*/ ne0,  /*.ne1  =*/ ne1,  /*.nr0  =*/ 64,   /*.r2   =*/ r2, /*.r3 =*/ r3,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid0,                        1);
            ggml_metal_encoder_set_buffer  (enc, bid1,                        2);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 3);

            const int nth = 64;
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nth - 1)/nth, (ne11 + 3)/4, ne12*ne13, nth, 1, 1);

            return 1;
        }
    }

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv(lib, op);

    const int nr0 = pipeline.nr0;
    const int nr1 = pipeline.nr1;
    const int nsg = pipeline.nsg;

    const size_t smem = pipeline.smem;

    ggml_metal_kargs_mul_mv args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.nr0  =*/ nr0,
        /*.r2   =*/ r2,
        /*.r3   =*/ r3,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    // wave64 decode dispatches a full 64-wide threadgroup so the kernel's lane
    // partitioning and reduction match the hardware simdgroup; 32 everywhere else.
    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);
    int nth = 32;
    if (props_dev->wave64_decode &&
        (op->src[0]->type == GGML_TYPE_F16 ||
         op->src[0]->type == GGML_TYPE_F32 ||
         op->src[0]->type == GGML_TYPE_BF16 ||
         op->src[0]->type == GGML_TYPE_Q8_0 ||
         op->src[0]->type == GGML_TYPE_Q4_K ||
         op->src[0]->type == GGML_TYPE_Q5_K ||
         op->src[0]->type == GGML_TYPE_Q6_K ||
         op->src[0]->type == GGML_TYPE_Q2_K ||
         op->src[0]->type == GGML_TYPE_Q3_K ||
         op->src[0]->type == GGML_TYPE_MXFP4 ||
         op->src[0]->type == GGML_TYPE_NVFP4 ||
         op->src[0]->type == GGML_TYPE_IQ2_XXS ||
         op->src[0]->type == GGML_TYPE_IQ2_XS ||
         op->src[0]->type == GGML_TYPE_IQ3_XXS ||
         op->src[0]->type == GGML_TYPE_IQ3_S ||
         op->src[0]->type == GGML_TYPE_IQ2_S ||
         op->src[0]->type == GGML_TYPE_IQ1_S ||
         op->src[0]->type == GGML_TYPE_IQ1_M ||
         op->src[0]->type == GGML_TYPE_IQ4_NL ||
         op->src[0]->type == GGML_TYPE_IQ4_XS ||
         op->src[0]->type == GGML_TYPE_Q4_0 ||
         op->src[0]->type == GGML_TYPE_Q4_1 ||
         op->src[0]->type == GGML_TYPE_Q5_0 ||
         op->src[0]->type == GGML_TYPE_Q5_1 ||
         op->src[0]->type == GGML_TYPE_Q1_0 ||
         op->src[0]->type == GGML_TYPE_Q2_0 ||
         op->src[0]->type == GGML_TYPE_PQ2_0 ||
         op->src[0]->type == GGML_TYPE_PTQ1_0)) {
        nth = props_dev->simd_width;
    }

    if (op->src[0]->type == GGML_TYPE_F32 ||
        op->src[0]->type == GGML_TYPE_F16 ||
        op->src[0]->type == GGML_TYPE_BF16 ||
        op->src[0]->type == GGML_TYPE_Q8_0 ||
        op->src[0]->type == GGML_TYPE_F8_E4M3) {
        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + nr0 - 1)/(nr0)), ((ne11 + nr1 - 1)/nr1), ne12*ne13, nth, nsg, 1);
    } else {
        int ntg0 = (ne01 + nr0*nsg - 1)/(nr0*nsg);
        if (pipeline.ntg > 0) {
            ntg0 = MIN(ntg0, pipeline.ntg);
        }
        ggml_metal_encoder_dispatch_threadgroups(enc, ntg0, ((ne11 + nr1 - 1)/nr1), ne12*ne13, nth, nsg, 1);
    }

    return 1;
}

// a weight or input scale is applied by a pass after its own matmul, so a fused kernel must not take that node in
static bool ggml_metal_mm_scaled(const ggml_tensor * op) {
    return ggml_get_src_scale(op, 0) != nullptr || ggml_get_src_scale(op, 1) != nullptr;
}

static int ggml_metal_op_mul_mat_qvk(ggml_metal_op_t ctx, int idx) {
    static const bool disabled = TOSH_ENV("TOSH_QKV_FUSION_DISABLE") != nullptr;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);
    const bool width_ok = props_dev->simd_width == 32 ||
                          (props_dev->simd_width == 64 && props_dev->wave64_decode);
    if (disabled || !ctx->use_fusion() || !width_ok || !props_dev->use_mm_manual || idx + 2 >= ctx->n_nodes()) {
        return 0;
    }

    // Identify the three consecutive MUL_MAT nodes by weight-name suffix, not
    // position: llama.cpp's build_qkv() emits Q,K,V today, but no permutation
    // is guaranteed, so the match must not depend on the emission order.
    // Ends-with (not substring) so names like "*.attn_q.weight.extra" fail closed.
    auto has_suffix = [](const char * name, const char * suffix) {
        const size_t n = strlen(name), s = strlen(suffix);
        return n >= s && strcmp(name + n - s, suffix) == 0;
    };
    ggml_tensor * q = nullptr;
    ggml_tensor * v = nullptr;
    ggml_tensor * k = nullptr;
    for (int i = 0; i < 3; i++) {
        ggml_tensor * n = ctx->node(idx + i);
        if (n->op != GGML_OP_MUL_MAT) {
            return 0;
        }
        const char * wname = ggml_get_name(n->src[0]);
        if (has_suffix(wname, ".attn_q.weight")) {
            q = n;
        } else if (has_suffix(wname, ".attn_v.weight")) {
            v = n;
        } else if (has_suffix(wname, ".attn_k.weight")) {
            k = n;
        }
    }
    if (!q || !v || !k || ggml_metal_mm_scaled(q) || ggml_metal_mm_scaled(k) || ggml_metal_mm_scaled(v)) {
        return 0;
    }

    // Avoid false-positive graph fusion: these must be the three independent
    // decode projections over exactly the same activation. The quant pattern is
    // selected separately below so every segment keeps its GGUF representation.
    // Single-token, single-plane decode only: the pipeline constants hardcode
    // ne12 = r2 = r3 = 1, so batched planes fall back to the unfused path (q, v,
    // k share src[1], checked below, so guarding one covers all three).
    if ((q->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (v->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (k->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        q->src[1] != v->src[1] || q->src[1] != k->src[1] ||
        q->src[1]->type != GGML_TYPE_F32 ||
        q->src[1]->ne[1] != 1 || v->src[1]->ne[1] != 1 || k->src[1]->ne[1] != 1 ||
        q->src[1]->ne[2] != 1 || q->src[1]->ne[3] != 1 ||
        q->src[0]->ne[0] != q->src[1]->ne[0] ||
        v->src[0]->ne[0] != v->src[1]->ne[0] ||
        k->src[0]->ne[0] != k->src[1]->ne[0] ||
        q->src[0]->ne[2] != 1 || q->src[0]->ne[3] != 1 ||
        v->src[0]->ne[2] != 1 || v->src[0]->ne[3] != 1 ||
        k->src[0]->ne[2] != 1 || k->src[0]->ne[3] != 1) {
        return 0;
    }

    struct qvk_pattern {
        const char * kernel;
        uint32_t nsg;
        uint32_t nr_q;
        uint32_t nr_v;
        uint32_t nr_k;
    } pattern = {};

    const ggml_type tq = q->src[0]->type;
    const ggml_type tv = v->src[0]->type;
    const ggml_type tk = k->src[0]->type;

    const bool qvk_w64 = props_dev->simd_width == 64 && TOSH_ENV("TOSH_QVK_W64_DISABLE") == nullptr;

    if (tq == GGML_TYPE_Q4_0 && tv == GGML_TYPE_Q4_0 && tk == GGML_TYPE_Q4_0) {
        // the 64-lane twin carries the same decomposition as the standalone matvec, so the
        // fusion keeps that win instead of trading it for the saved dispatches
        pattern = qvk_w64 ? decltype(pattern){ "kernel_mul_mv_qvk_q4_0_q4_0_q4_0_f32_w64", 1, 4, 4, 4 }
                          : decltype(pattern){ "kernel_mul_mv_qvk_q4_0_q4_0_q4_0_f32",     1, 4, 4, 4 };
    } else if (tq == GGML_TYPE_Q2_K && tv == GGML_TYPE_Q4_K && tk == GGML_TYPE_Q2_K) {
        pattern = { "kernel_mul_mv_qvk_q2_K_q4_K_q2_K_f32", 2, 4, 2, 4 };
    } else if (tq == GGML_TYPE_Q4_K && tv == GGML_TYPE_Q6_K && tk == GGML_TYPE_Q4_K) {
        pattern = { "kernel_mul_mv_qvk_q4_K_q6_K_q4_K_f32", 2, 2, 2, 4 };
    } else {
        return 0;
    }

    auto make_args = [](const ggml_tensor * op, int32_t nr0) {
        const ggml_tensor * w = op->src[0];
        const ggml_tensor * x = op->src[1];

        GGML_ASSERT(x->ne[2] % w->ne[2] == 0);
        GGML_ASSERT(x->ne[3] % w->ne[3] == 0);

        return ggml_metal_kargs_mul_mv {
            /*.ne00 =*/ (int32_t) w->ne[0],
            /*.ne01 =*/ (int32_t) w->ne[1],
            /*.ne02 =*/ (int32_t) w->ne[2],
            /*.nb00 =*/ w->nb[0],
            /*.nb01 =*/ w->nb[1],
            /*.nb02 =*/ w->nb[2],
            /*.nb03 =*/ w->nb[3],
            /*.ne10 =*/ (int32_t) x->ne[0],
            /*.ne11 =*/ (int32_t) x->ne[1],
            /*.ne12 =*/ (int32_t) x->ne[2],
            /*.nb10 =*/ x->nb[0],
            /*.nb11 =*/ x->nb[1],
            /*.nb12 =*/ x->nb[2],
            /*.nb13 =*/ x->nb[3],
            /*.ne0  =*/ (int32_t) op->ne[0],
            /*.ne1  =*/ (int32_t) op->ne[1],
            /*.nr0  =*/ nr0,
            /*.r2   =*/ (int16_t) (x->ne[2]/w->ne[2]),
            /*.r3   =*/ (int16_t) (x->ne[3]/w->ne[3]),
        };
    };

    ggml_metal_kargs_mul_mv_qvk args = {
        /*.q     =*/ make_args(q, pattern.nr_q),
        /*.v     =*/ make_args(v, pattern.nr_v),
        /*.k     =*/ make_args(k, pattern.nr_k),
        /*.nwg_q =*/ (uint32_t) ((q->src[0]->ne[1] + pattern.nr_q*pattern.nsg - 1)/(pattern.nr_q*pattern.nsg)),
        /*.nwg_v =*/ (uint32_t) ((v->src[0]->ne[1] + pattern.nr_v*pattern.nsg - 1)/(pattern.nr_v*pattern.nsg)),
    };
    const uint32_t nwg_k = (uint32_t) ((k->src[0]->ne[1] + pattern.nr_k*pattern.nsg - 1)/(pattern.nr_k*pattern.nsg));

    char name[256];
    const int16_t nw = (int16_t) props_dev->simd_width;
    snprintf(name, sizeof(name), "%s_nsg=%u_ne12=1_r2=1_r3=1_nw=%d", pattern.kernel, pattern.nsg, nw);
    ggml_metal_pipeline_with_params pipeline = ggml_metal_library_get_pipeline(ctx->lib, name);
    if (!pipeline.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_int16(cv, pattern.nsg, FC_MUL_MV + 0);
        ggml_metal_cv_set_int16(cv, 1,   FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, 1,   FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, 1,   FC_MUL_MV + 4);
        ggml_metal_cv_set_int16(cv, nw,  FC_MUL_MV + 5);
        pipeline = ggml_metal_library_compile_pipeline(ctx->lib, pattern.kernel, name, cv);
        ggml_metal_cv_free(cv);
    }

    if (!pipeline.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < nw*(int) pattern.nsg) {
        return 0;
    }

    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes   (ctx->enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(q->src[0]), 1);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(v->src[0]), 2);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(k->src[0]), 3);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(q->src[1]), 4);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(q),         5);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(v),         6);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(k),         7);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, args.nwg_q + args.nwg_v + nwg_k, 1, 1, nw, pattern.nsg, 1);

    return 3;
}

// K-quants asked for four columns while every other type batches from two, so at two or three
// sequences each column paid its own full pass over the weights
static int kquant_ext_floor() {
    static const int v = []() {
        const char * s = TOSH_ENV("TOSH_EXT_KQ_FLOOR");
        return s ? atoi(s) : 2;
    }();
    return v;
}

// on 64 lanes the batched kernel loses to one mat-vec pass per column for these types: at every
// width for the table lookups and q2_K, and at two columns for the rest
static bool ext_loses_w64(ggml_type t, int ne11) {
    static const bool disabled = TOSH_ENV("TOSH_EXT_W64_SKIP_DISABLE") != nullptr;
    if (disabled) {
        return false;
    }
    switch (t) {
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q2_K: return true;
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1: return ne11 == 2;
        default: return false;
    }
}

// on 64 lanes, skinny matrices under-occupy the batched ext kernels when fallback can use
// mul_mv (ne11 <= 8); keep ext for ne11 > 8 where fallback would hit tiled mul_mm
static bool ext_skinny_w64(ggml_type t, int64_t eff_rows, int64_t ne11) {
    if (ne11 > 8) {
        return false;
    }
    switch (t) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
            return eff_rows <= 128 || (eff_rows <= 256 && ne11 <= 4) || (eff_rows <= 384 && ne11 <= 2);
        case GGML_TYPE_BF16:
            return eff_rows <= 128 || (eff_rows <= 256 && ne11 <= 3);
        case GGML_TYPE_Q8_0:
            return eff_rows <= 256;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return eff_rows <= 384 || (eff_rows <= 512 && ne11 <= 3);
        default:
            return false;
    }
}

// nine and ten columns only beat the tile with five per group, which needs the two-row variant
// and a cheap dequant: q5_K measures flat there and q6_K loses
static bool ext_wide_group(ggml_type tsrc0) {
    return tsrc0 == GGML_TYPE_Q4_K || tsrc0 == GGML_TYPE_Q2_K || tsrc0 == GGML_TYPE_Q3_K;
}

// above eight columns the matmul tile takes over, but on 64 lanes the batched kernel stays
// faster up to ne01 * ne11 <= 80000 (clamped between the mm floor and 32)
static int ext_ceil(int simd_width, ggml_type tsrc0, int64_t ne01) {
    static const int v = []() {
        const char * s = TOSH_ENV("TOSH_EXT_MAX");
        return s ? atoi(s) : 0;
    }();

    if (v) {
        return v;
    }

    if (simd_width == 64) {
        const int mm_min = ne01 >= 32768 ? 6 : 8;
        const int shape_ceil = ne01 > 0 ? (int) std::min<int64_t>(32, 80000 / ne01) : 12;
        return std::max(mm_min, shape_ceil);
    }

    return ext_wide_group(tsrc0) ? 10 : 8;
}

static bool ggml_metal_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// gate and up mat-vecs of one token (PQ2_0, or the dense types on 32 lanes) followed by their swiglu: one
// kernel writes the swiglu output. The three nodes are adjacent, so writing that output early only
// needs it apart from the activation the kernel reads.
static int ggml_metal_op_mul_mat_swiglu(ggml_metal_op_t ctx, int idx) {
    static const bool disabled = TOSH_ENV("TOSH_SWIGLU_FUSION_DISABLE") != nullptr;
    if (disabled || !ctx->use_fusion() || idx + 2 >= ctx->n_nodes()) {
        return 0;
    }

    const ggml_tensor * a   = ctx->node(idx);
    const ggml_tensor * b   = ctx->node(idx + 1);
    const ggml_tensor * glu = ctx->node(idx + 2);

    if (a->op != GGML_OP_MUL_MAT || b->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU ||
        ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 || !glu->src[1]) {
        return 0;
    }

    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    if (!((gate == a && up == b) || (gate == b && up == a)) || ggml_metal_mm_scaled(a) || ggml_metal_mm_scaled(b)) {
        return 0;
    }

    const ggml_cgraph * gf = ctx->graph();
    const ggml_tensor * x  = gate->src[1];

    // the dense kernels copy the 32-lane standalone mat-vecs (q4_K only where those run two groups of
    // two rows); measured on discrete cards only, so unified memory keeps the separate ones
    static const bool dense_disabled = TOSH_ENV("TOSH_DENSE_SWIGLU_FUSION_DISABLE") != nullptr;
    const ggml_type wt = gate->src[0]->type;
    const ggml_metal_device_props * props = ggml_metal_device_get_props(ctx->dev);
    const bool dense = !dense_disabled && !props->has_unified_memory &&
        ((props->simd_width == 32 &&
          (wt == GGML_TYPE_Q4_0 || wt == GGML_TYPE_Q5_K || wt == GGML_TYPE_Q8_0 || wt == GGML_TYPE_MXFP4 ||
           (wt == GGML_TYPE_Q4_K && gate->src[0]->ne[0] > 2048 && gate->src[0]->ne[1] > 2048))) ||
         (props->simd_width == 64 && props->wave64_decode && wt == GGML_TYPE_Q8_0));

    const bool ok =
        (wt == GGML_TYPE_PQ2_0 || dense) && up->src[0]->type == wt &&
        ggml_are_same_shape(gate->src[0], up->src[0]) && up->src[1] == x &&
        ggml_get_op_params_i32(gate, 1) == 0 && ggml_get_op_params_i32(up, 1) == 0 &&
        gate->src[0]->ne[2] == 1 && gate->src[0]->ne[3] == 1 &&
        ggml_is_contiguous(gate->src[0]) && ggml_is_contiguous(up->src[0]) &&
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[1] == 1 && x->ne[2] == 1 && x->ne[3] == 1 &&
        (wt != GGML_TYPE_PQ2_0 || gate->src[0]->ne[0] % 128 == 0) &&
        glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu) && ggml_nelements(glu) == gate->ne[0] &&
        ggml_metal_use_count(gf, gate) == 1 && ggml_metal_use_count(gf, up) == 1 &&
        !(gate->flags & GGML_TENSOR_FLAG_OUTPUT) && !(up->flags & GGML_TENSOR_FLAG_OUTPUT) &&
        !ggml_metal_ranges_overlap(glu, x);
    if (!ok) {
        return 0;
    }

    auto pipeline = wt == GGML_TYPE_PQ2_0 ? ggml_metal_library_get_pipeline_mul_mv_pq2_swiglu(ctx->lib)
                                          : ggml_metal_library_get_pipeline_mul_mv_dense_swiglu(ctx->lib, gate->src[0]);

    const ggml_tensor * w = gate->src[0];

    ggml_metal_kargs_mul_mv args = {
        /*.ne00 =*/ (int32_t) w->ne[0],
        /*.ne01 =*/ (int32_t) w->ne[1],
        /*.ne02 =*/ 1,
        /*.nb00 =*/ w->nb[0],
        /*.nb01 =*/ w->nb[1],
        /*.nb02 =*/ w->nb[2],
        /*.nb03 =*/ w->nb[3],
        /*.ne10 =*/ (int32_t) x->ne[0],
        /*.ne11 =*/ 1,
        /*.ne12 =*/ 1,
        /*.nb10 =*/ x->nb[0],
        /*.nb11 =*/ x->nb[1],
        /*.nb12 =*/ x->nb[2],
        /*.nb13 =*/ x->nb[3],
        /*.ne0  =*/ (int32_t) gate->ne[0],
        /*.ne1  =*/ 1,
        /*.nr0  =*/ pipeline.nr0,
        /*.r2   =*/ 1,
        /*.r3   =*/ 1,
    };

    ggml_metal_encoder_t enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gate->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(up->src[0]),   2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),            3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(glu),          4);

    const int nr0 = pipeline.nr0;
    const int nsg = pipeline.nsg;
    if (wt == GGML_TYPE_Q8_0) {
        if (pipeline.smem) {
            ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);
        }
        ggml_metal_encoder_dispatch_threadgroups(enc, (w->ne[1] + nr0 - 1)/nr0, 1, 1, pipeline.nr1, nsg, 1);
    } else {
        if (pipeline.smem) {
            ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);
        }
        ggml_metal_encoder_dispatch_threadgroups(enc, (w->ne[1] + nr0*nsg - 1)/(nr0*nsg), 1, 1, pipeline.nr1, nsg, 1);
    }

    return 3;
}

// apply the weight scale of a MUL_MAT or MUL_MAT_ID built by ggml_mul_mat_ext / ggml_mul_mat_id_ext
// the matmul kernels write the unscaled result, so this pass runs after them with a barrier
static void ggml_metal_op_mul_mat_scale(ggml_metal_op_t ctx, const ggml_tensor * op) {
    const ggml_tensor * scale = ggml_get_src_scale(op, 0);
    if (scale == nullptr) {
        return;
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type    == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous_rows(op));

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * ids  = op->op == GGML_OP_MUL_MAT_ID ? op->src[2] : nullptr;

    const bool has_ids            = ids != nullptr;
    const bool per_channel_expert = has_ids && scale->ne[0] == op->ne[0] && scale->ne[1] == src0->ne[2];
    const bool per_expert         = has_ids && (ggml_nelements(scale) == src0->ne[2] || per_channel_expert);
    const bool per_channel        = per_expert ? per_channel_expert : scale->ne[0] == op->ne[0] && ggml_nelements(scale) > 1;

    ggml_metal_kargs_mul_mat_scale args = {
        /*.ne0     =*/ op->ne[0],
        /*.ne2     =*/ op->ne[2],
        /*.nb1     =*/ op->nb[1],
        /*.nb2     =*/ op->nb[2],
        /*.nb3     =*/ op->nb[3],
        /*.s_nb0   =*/ per_channel ? scale->nb[0] : 0,
        /*.s_nb1   =*/ per_expert ? (per_channel_expert ? scale->nb[1] : scale->nb[0]) : 0,
        /*.ids_nb0 =*/ has_ids ? ids->nb[0] : 0,
        /*.ids_nb1 =*/ has_ids ? ids->nb[1] : 0,
        /*.use_ids =*/ per_expert,
        /*.has_ids =*/ has_ids,
    };

    ggml_metal_op_concurrency_reset(ctx);

    auto pipeline = ggml_metal_library_get_pipeline_mul_mat_scale(lib);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(scale),                 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(has_ids ? ids : scale), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),                    3);

    const int nth = std::min<int64_t>(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), op->ne[0]);

    ggml_metal_encoder_dispatch_threadgroups(enc, op->ne[1], op->ne[2]*op->ne[3], 1, nth, 1, 1);
}

static int ggml_metal_op_mul_mat_impl(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    if (ggml_metal_op_mul_mat_use_fwht(op, props_dev->max_theadgroup_memory_size)) {
        return ggml_metal_op_fwht(ctx, idx);
    }

    if (props_dev->has_simdgroup_mm && ggml_metal_op_mul_mat_use_mma(op)) {
        return ggml_metal_op_mul_mat_mma(ctx, idx);
    }

    if (const int n_fuse = ggml_metal_op_mul_mat_qvk(ctx, idx)) {
        return n_fuse;
    }

    if (const int n_fuse = ggml_metal_op_mul_mat_swiglu(ctx, idx)) {
        return n_fuse;
    }

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_HC3_WRITE) {
            ctx->count_fusions(fusion);
            for (int i = 1; i < n; ++i) {
                if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
                    ggml_metal_op_concurrency_reset(ctx);
                    break;
                }
            }
            const ggml_tensor * m0    = ctx->node(idx + 0);
            const ggml_tensor * m1    = ctx->node(idx + 1);
            const ggml_tensor * add   = ctx->node(idx + 2);
            const ggml_tensor * m_mix = m0->src[0]->ne[0] == 3 ? m0 : m1;
            const ggml_tensor * m_u   = m_mix == m0 ? m1 : m0;

            const ggml_metal_buffer_id bid_mix     = ggml_metal_get_buffer_id(m_mix->src[0]);
            const ggml_metal_buffer_id bid_streams = ggml_metal_get_buffer_id(m_mix->src[1]);
            const ggml_metal_buffer_id bid_w       = ggml_metal_get_buffer_id(m_u->src[0]);
            const ggml_metal_buffer_id bid_u       = ggml_metal_get_buffer_id(m_u->src[1]);
            const ggml_metal_buffer_id bid_dst     = ggml_metal_get_buffer_id(add);

            const int32_t N = (int32_t) add->ne[1];
            const bool c4 = (N >= 16384) && (N % 4 == 0) &&
                            (bid_streams.offs % 16 == 0) && (bid_u.offs % 16 == 0) && (bid_dst.offs % 16 == 0);
            const char * kname = c4 ? "kernel_hc3_write_f32_4" : "kernel_hc3_write_f32";
            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }

            ggml_metal_kargs_hc3_write hargs = {
                /*.ne1 =*/ c4 ? N / 4 : N,
            };
            const int nth_max = std::min(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
            const int nth = std::min(nth_max, std::max(1, (int) hargs.ne1));
            const int ntg = (hargs.ne1 + nth - 1) / nth;

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &hargs, sizeof(hargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_mix,     1);
            ggml_metal_encoder_set_buffer  (enc, bid_streams, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_w,       3);
            ggml_metal_encoder_set_buffer  (enc, bid_u,       4);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,     5);
            ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

            return n;
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_HC3_READ_NORM &&
                   (props_dev->has_simdgroup_reduction || props_dev->wave64_decode)) {
            ctx->count_fusions(fusion);
            for (int i = 1; i < n; ++i) {
                if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
                    ggml_metal_op_concurrency_reset(ctx);
                    break;
                }
            }
            const ggml_tensor * mm      = ctx->node(idx + 0);
            const ggml_tensor * rms     = ctx->node(idx + 1);
            const ggml_tensor * mul     = ctx->node(idx + 2);
            const ggml_tensor * weights = mm->src[0];
            const ggml_tensor * streams = mm->src[1];
            const ggml_tensor * norm    = mul->src[0] == rms ? mul->src[1] : mul->src[0];

            const ggml_metal_buffer_id bid_w       = ggml_metal_get_buffer_id(weights);
            const ggml_metal_buffer_id bid_streams = ggml_metal_get_buffer_id(streams);
            const ggml_metal_buffer_id bid_norm    = ggml_metal_get_buffer_id(norm);
            const ggml_metal_buffer_id bid_dst     = ggml_metal_get_buffer_id(mul);

            const int32_t ne0 = (int32_t) rms->ne[0];
            const int32_t ne1 = (int32_t) rms->ne[1];
            const bool c4 = (ne0 % 4 == 0) &&
                            (bid_streams.offs % 16 == 0) && (bid_norm.offs % 16 == 0) &&
                            (norm->ne[1] == 1 || norm->nb[1] % 16 == 0) && (bid_dst.offs % 16 == 0);
            const char * kname = c4 ? "kernel_hc3_read_rms_norm_mul_f32_4" : "kernel_hc3_read_rms_norm_mul_f32";
            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }

            const int32_t ne0_t = c4 ? ne0 / 4 : ne0;
            ggml_metal_kargs_hc3_read_norm hargs = {
                /*.ne0      =*/ ne0,
                /*.ne0_t    =*/ ne0_t,
                /*.norm_ne1 =*/ (int32_t) norm->ne[1],
                /*.eps      =*/ ggml_get_op_params_f32(rms, 0),
                /*.norm_nb1 =*/ norm->nb[1],
            };

            const int sgw     = props_dev->simd_width;
            const int max_nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), sgw * sgw);
            int nth = sgw;
            while (nth < ne0_t && nth * 2 <= std::min(max_nth, 256)) {
                nth *= 2;
            }

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &hargs, sizeof(hargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_w,       1);
            ggml_metal_encoder_set_buffer  (enc, bid_streams, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_norm,    3);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,     4);
            ggml_metal_encoder_set_threadgroup_memory_size(enc, (size_t) sgw * sizeof(float), 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, ne1, 1, 1, nth, 1, 1);

            return n;
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_CONTROL) {
            const ggml_tensor * m_f = ctx->node(idx + 0);
            const ggml_tensor * t_f = ctx->node(idx + 1);
            const ggml_tensor * p_f = ctx->node(idx + 2);
            const ggml_tensor * m_g = ctx->node(idx + 4);
            const ggml_tensor * t_g = ctx->node(idx + 5);
            const ggml_tensor * p_g = ctx->node(idx + 6);
            const ggml_tensor * add = ctx->node(idx + 7);

            const ggml_tensor * w_f  = m_f->src[0];
            const ggml_tensor * w_g  = m_g->src[0];
            const ggml_tensor * gate = m_f->src[1];
            const ggml_tensor * cur  = p_f->src[0] == t_f ? p_f->src[1] : p_f->src[0];
            const ggml_tensor * msg  = p_g->src[0] == t_g ? p_g->src[1] : p_g->src[0];

            const bool ok_type =
                props_dev->simd_width >= 16 &&
                (props_dev->has_simdgroup_reduction || props_dev->wave64_decode) &&
                (w_f->type == GGML_TYPE_F32 ||
                 w_f->type == GGML_TYPE_F16 ||
                 w_f->type == GGML_TYPE_BF16);
            if (ok_type) {
                ctx->count_fusions(fusion);

                const char * kname =
                    w_f->type == GGML_TYPE_F32 ? "kernel_control_gated_f32" :
                    w_f->type == GGML_TYPE_F16 ? "kernel_control_gated_f16" :
                    ggml_metal_library_bf16_manual(lib) ? "kernel_control_gated_bf16e" :
                                                          "kernel_control_gated_bf16";
                auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
                if (!pipeline.pipeline) {
                    pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
                }

                ggml_metal_kargs_control cargs = {
                    /*.ne00    =*/ (int32_t) w_f->ne[0],
                    /*.ne01    =*/ (int32_t) w_f->ne[1],
                    /*.nb01    =*/ w_f->nb[1],
                    /*.nb11    =*/ gate->nb[1],
                    /*.cur_nb1 =*/ cur->nb[1],
                    /*.msg_nb1 =*/ msg->nb[1],
                    /*.dst_nb1 =*/ add->nb[1],
                };

                ggml_metal_encoder_set_pipeline(enc, pipeline);
                ggml_metal_encoder_set_bytes   (enc, &cargs, sizeof(cargs), 0);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w_f),  1);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w_g),  2);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gate), 3);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cur),  4);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(msg),  5);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(add),  6);

                const int nth  = props_dev->simd_width;
                const int rows = nth / 16;
                ggml_metal_encoder_dispatch_threadgroups(enc, (cargs.ne01 + rows - 1)/rows, (int) gate->ne[1], 1, nth, 1, 1);

                return n;
            }
        } else if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MUL_MAT_MULTI &&
                   props_dev->simd_width == 64 && props_dev->wave64_decode &&
                   TOSH_ENV("TOSH_MV_W64_DISABLE") == nullptr) {
            const ggml_tensor * m0 = ctx->node(idx);
            const ggml_tensor * x  = m0->src[1];
            const ggml_type     wt = m0->src[0]->type;
            const char * tname =
                wt == GGML_TYPE_Q8_0 ? "q8_0" :
                wt == GGML_TYPE_F32  ? "f32"  :
                wt == GGML_TYPE_F16  ? "f16"  :
                (ggml_metal_library_bf16_manual(lib) ? "bf16e" : "bf16");
            const bool align = props_dev->needs_aligned_loads;

            char base[96], name[128];
            snprintf(base, sizeof(base), "kernel_mul_mv_multi_%s_f32_w64", tname);
            snprintf(name, sizeof(name), "%s_nsg=1_ne12=1_r2=1_r3=1_nw=64_al=%d", base, align ? 1 : 0);
            auto pipeline = ggml_metal_library_get_pipeline(lib, name);
            if (!pipeline.pipeline) {
                ggml_metal_cv_t cv = ggml_metal_cv_init();
                ggml_metal_cv_set_int16(cv, 1,     FC_MUL_MV + 0);
                ggml_metal_cv_set_int16(cv, 1,     FC_MUL_MV + 2);
                ggml_metal_cv_set_int16(cv, 1,     FC_MUL_MV + 3);
                ggml_metal_cv_set_int16(cv, 1,     FC_MUL_MV + 4);
                ggml_metal_cv_set_int16(cv, 64,    FC_MUL_MV + 5);
                ggml_metal_cv_set_bool (cv, align, FC_MUL_MV + 8);
                pipeline = ggml_metal_library_compile_pipeline(lib, base, name, cv);
                ggml_metal_cv_free(cv);
            }
            if (pipeline.pipeline) {
                ctx->count_fusions(fusion);

                ggml_metal_kargs_mul_mv_multi margs = {};
                margs.n_ops = n;
                uint32_t acc_nwg = 0;
                const ggml_tensor * ops[4] = { m0, m0, m0, m0 };
                for (int j = 0; j < n; ++j) {
                    const ggml_tensor * mj = ctx->node(idx + j);
                    const ggml_tensor * w  = mj->src[0];
                    ops[j] = mj;
                    margs.m[j] = {
                        /*.ne00 =*/ (int32_t) w->ne[0],
                        /*.ne01 =*/ (int32_t) w->ne[1],
                        /*.ne02 =*/ 1,
                        /*.nb00 =*/ w->nb[0],
                        /*.nb01 =*/ w->nb[1],
                        /*.nb02 =*/ w->nb[2],
                        /*.nb03 =*/ w->nb[3],
                        /*.ne10 =*/ (int32_t) x->ne[0],
                        /*.ne11 =*/ 1,
                        /*.ne12 =*/ 1,
                        /*.nb10 =*/ x->nb[0],
                        /*.nb11 =*/ x->nb[1],
                        /*.nb12 =*/ x->nb[2],
                        /*.nb13 =*/ x->nb[3],
                        /*.ne0  =*/ (int32_t) mj->ne[0],
                        /*.ne1  =*/ 1,
                        /*.nr0  =*/ 2,
                        /*.r2   =*/ 1,
                        /*.r3   =*/ 1,
                    };
                    acc_nwg += (uint32_t) ((w->ne[1] + 1) / 2);
                    margs.nwg[j] = acc_nwg;
                }

                ggml_metal_encoder_set_pipeline(enc, pipeline);
                ggml_metal_encoder_set_bytes   (enc, &margs, sizeof(margs), 0);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ops[0]->src[0]), 1);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ops[1]->src[0]), 2);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ops[2]->src[0]), 3);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ops[3]->src[0]), 4);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),              5);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ops[0]),         6);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ops[1]),         7);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ops[2]),         8);
                ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ops[3]),         9);
                ggml_metal_encoder_dispatch_threadgroups(enc, acc_nwg, 1, 1, 64, 1, 1);

                return n;
            }
        }
    }

    // few rows over a long k: the GEMM tile would leave most rows empty and too few threadgroups busy.
    // on wave64, keep decode (ne11 <= 8) on mul_mv / mul_mv_ext to avoid 16xNC simd_sum overhead on small M.
    if ((props_dev->simd_width == 32 || (props_dev->simd_width == 64 && props_dev->wave64_decode && op->src[1]->ne[1] > 8)) && !props_dev->has_unified_memory &&
        op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
        op->src[0]->ne[1] <= 16 && op->src[0]->ne[0] >= 256 &&
        op->src[0]->nb[0] == sizeof(float) && op->src[1]->nb[0] == sizeof(float) &&
        TOSH_ENV("TOSH_MM_SKINNY_DISABLE") == nullptr) {
        static const int nc = []() { const char * e = TOSH_ENV("TOSH_MM_SKINNY_NC"); return e ? atoi(e) : 2; }();
        char sname[64];
        snprintf(sname, sizeof(sname), "kernel_mul_mm_skinny_f32_16_%d", nc);
        ggml_metal_pipeline_with_params pipeline = ggml_metal_library_get_pipeline(lib, sname);
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(lib, sname, sname, nullptr);
        }

        ggml_metal_kargs_mul_mm args = {
            /*.ne00 =*/ (int32_t) op->src[0]->ne[0],
            /*.ne02 =*/ (int32_t) op->src[0]->ne[2],
            /*.nb01 =*/ op->src[0]->nb[1],
            /*.nb02 =*/ op->src[0]->nb[2],
            /*.nb03 =*/ op->src[0]->nb[3],
            /*.ne12 =*/ (int32_t) op->src[1]->ne[2],
            /*.nb10 =*/ op->src[1]->nb[0],
            /*.nb11 =*/ op->src[1]->nb[1],
            /*.nb12 =*/ op->src[1]->nb[2],
            /*.nb13 =*/ op->src[1]->nb[3],
            /*.ne0  =*/ (int32_t) op->ne[0],
            /*.ne1  =*/ (int32_t) op->ne[1],
            /*.r2   =*/ (int16_t) (op->src[1]->ne[2]/op->src[0]->ne[2]),
            /*.r3   =*/ (int16_t) (op->src[1]->ne[3]/op->src[0]->ne[3]),
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 8*16*nc*sizeof(float), 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (op->ne[1] + nc - 1)/nc, 1, op->ne[2]*op->ne[3], 256, 1, 1);

        return 1;
    }

    // a short k with many columns: a low-rank factor, which neither the GEMM (k >= 64) nor the vector kernels serve
    if ((props_dev->simd_width == 32 || props_dev->simd_width == 64) && !props_dev->has_unified_memory &&
        op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
        op->src[0]->ne[0] <= 32 && op->src[1]->ne[1] > 8 && op->src[0]->ne[1] >= 64 &&
        op->src[0]->nb[0] == sizeof(float) && op->src[1]->nb[0] == sizeof(float) &&
        TOSH_ENV("TOSH_MM_LOWK_DISABLE") == nullptr) {
        const int16_t kmax = op->src[0]->ne[0] <= 16 ? 16 : 32;
        char name[64];
        snprintf(name, sizeof(name), "kernel_mul_mm_lowk_f32_%d", kmax);
        ggml_metal_pipeline_with_params pipeline = ggml_metal_library_get_pipeline(lib, name);
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
        }

        ggml_metal_kargs_mul_mm args = {
            /*.ne00 =*/ (int32_t) op->src[0]->ne[0],
            /*.ne02 =*/ (int32_t) op->src[0]->ne[2],
            /*.nb01 =*/ op->src[0]->nb[1],
            /*.nb02 =*/ op->src[0]->nb[2],
            /*.nb03 =*/ op->src[0]->nb[3],
            /*.ne12 =*/ (int32_t) op->src[1]->ne[2],
            /*.nb10 =*/ op->src[1]->nb[0],
            /*.nb11 =*/ op->src[1]->nb[1],
            /*.nb12 =*/ op->src[1]->nb[2],
            /*.nb13 =*/ op->src[1]->nb[3],
            /*.ne0  =*/ (int32_t) op->ne[0],
            /*.ne1  =*/ (int32_t) op->ne[1],
            /*.r2   =*/ (int16_t) (op->src[1]->ne[2]/op->src[0]->ne[2]),
            /*.r3   =*/ (int16_t) (op->src[1]->ne[3]/op->src[0]->ne[3]),
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 33*kmax*sizeof(float), 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (op->ne[0] + 63)/64, (op->ne[1] + 31)/32, op->ne[2]*op->ne[3], 256, 1, 1);

        return 1;
    }

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ne00 == ne10);

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    const int16_t r2 = ne12/ne02;
    const int16_t r3 = ne13/ne03;

    // wave64 1-pass multi-row x multi-column path for Q6_K/Q5_K/Q4_K/Q8_0/BF16 (M=2..8 in 1 pass)
    static const bool ext_disabled    = TOSH_ENV("TOSH_EXT_DISABLE") != nullptr;
    static const bool ext_w64_disable = TOSH_ENV("TOSH_EXT_W64_DISABLE") != nullptr;
    const int64_t ext_eff_rows = (int64_t) ne01 * ne12 * ne13;
    if (!ext_disabled && !ext_w64_disable &&
        props_dev->simd_width == 64 && props_dev->wave64_decode &&
        op->src[1]->type == GGML_TYPE_F32 && ne11 >= 2 &&
        !ext_skinny_w64(op->src[0]->type, ext_eff_rows, ne11)) {
        const ggml_type tsrc0 = op->src[0]->type;
        const bool src1_al16 =
            nb10 == sizeof(float) &&
            nb11 % 16 == 0 &&
            (ne12 == 1 || nb12 % 16 == 0) &&
            (ne13 == 1 || nb13 % 16 == 0) &&
            ((uintptr_t) op->src[1]->data % 16 == 0);
        bool stream_ok = false;
        if (src1_al16 && nb00 == ggml_type_size(tsrc0)) {
            if (tsrc0 == GGML_TYPE_Q6_K) {
                stream_ok = ne00 >= 256 && ne00 % 256 == 0 &&
                            nb01 % 2 == 0 && (ne02 == 1 || nb02 % 2 == 0) && (ne03 == 1 || nb03 % 2 == 0) &&
                            ((uintptr_t) op->src[0]->data % 2 == 0);
            } else if (tsrc0 == GGML_TYPE_Q4_K || tsrc0 == GGML_TYPE_Q5_K) {
                stream_ok = ne00 >= 256 && ne00 % 256 == 0 &&
                            nb01 % 16 == 0 && (ne02 == 1 || nb02 % 16 == 0) && (ne03 == 1 || nb03 % 16 == 0) &&
                            ((uintptr_t) op->src[0]->data % 16 == 0);
            } else if (tsrc0 == GGML_TYPE_Q8_0) {
                stream_ok = ne00 >= 32 && ne00 % 32 == 0 &&
                            !(ne11 == 2 && ne01 >= 8192) &&
                            nb01 % 2 == 0 && (ne02 == 1 || nb02 % 2 == 0) && (ne03 == 1 || nb03 % 2 == 0) &&
                            ((uintptr_t) op->src[0]->data % 2 == 0);
            } else if (tsrc0 == GGML_TYPE_BF16) {
                stream_ok = ne00 >= 4 && ne00 % 4 == 0 &&
                            nb01 % 8 == 0 && (ne02 == 1 || nb02 % 8 == 0) && (ne03 == 1 || nb03 % 8 == 0) &&
                            ((uintptr_t) op->src[0]->data % 8 == 0);
            }
        }
        const int base_ceil = ext_ceil(props_dev->simd_width, tsrc0, ne01);
        const int ceil_w64  = (tsrc0 == GGML_TYPE_BF16 && ne00 <= 256 && ne01 >= 32768)
            ? base_ceil
            : std::max(8, base_ceil);
        if (stream_ok && ne11 <= ceil_w64) {
            int r1ptg = ne11;
            if (ne11 > 8) {
                const int passes = (ne11 + 7) / 8;
                r1ptg = std::max(2, std::min(8, (ne11 + passes - 1) / passes));
            }

            // sub-wave16 avoids reduction overhead at short K; f64 reuses y across NR0 rows at long K
            bool use_sw16 = false;
            if (ne01 > 512) {
                if (tsrc0 == GGML_TYPE_BF16) {
                    use_sw16 = ne00 <= 128 || (ne00 <= 256 && r1ptg >= 3) || (ne00 <= 512 && r1ptg >= 6);
                } else if (tsrc0 == GGML_TYPE_Q8_0) {
                    use_sw16 = ne00 <= 256 || (ne00 <= 512 && r1ptg >= 4);
                } else if (tsrc0 == GGML_TYPE_Q6_K || tsrc0 == GGML_TYPE_Q5_K) {
                    use_sw16 = ne00 <= 512;
                } else if (tsrc0 == GGML_TYPE_Q4_K) {
                    use_sw16 = (ne00 <= 512 && r1ptg <= 6) || r1ptg <= 2;
                }
            }

            int nr0 = 4;
            if (use_sw16) {
                nr0 = 4;
            } else if (ne01 <= 512) {
                nr0 = 2;
            } else if (tsrc0 == GGML_TYPE_BF16 || tsrc0 == GGML_TYPE_Q8_0 || tsrc0 == GGML_TYPE_Q6_K) {
                if (ne01 >= 8192 || (ne01 >= 2048 && r1ptg <= 6)) {
                    nr0 = 8;
                }
            } else if (tsrc0 == GGML_TYPE_Q5_K && r1ptg >= 7 && ne01 >= 4096) {
                nr0 = 8;
            } else if (tsrc0 == GGML_TYPE_Q4_K && r1ptg >= 5 && r1ptg <= 6 && ne01 >= 2048) {
                nr0 = 8;
            }

            auto pipeline = ggml_metal_library_get_pipeline_mul_mv_ext_w64(lib, op, nr0, r1ptg, use_sw16);

            ggml_metal_kargs_mul_mv_ext args = {
                /*.ne00  =*/ ne00,
                /*.ne01  =*/ ne01,
                /*.ne02  =*/ ne02,
                /*.nb00  =*/ nb00,
                /*.nb01  =*/ nb01,
                /*.nb02  =*/ nb02,
                /*.nb03  =*/ nb03,
                /*.ne10  =*/ ne10,
                /*.ne11  =*/ ne11,
                /*.ne12  =*/ ne12,
                /*.nb10  =*/ nb10,
                /*.nb11  =*/ nb11,
                /*.nb12  =*/ nb12,
                /*.nb13  =*/ nb13,
                /*.ne0   =*/ ne0,
                /*.ne1   =*/ ne1,
                /*.r2    =*/ r2,
                /*.r3    =*/ r3,
            };

            const int r0ptg = pipeline.nr0;

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + r0ptg - 1) / r0ptg, (ne11 + r1ptg - 1) / r1ptg, ne12 * ne13, 64, 1, 1);

            return 1;
        }
    }

    // first try to use small-batch mat-mv kernels
    // these should be efficient for BS [2, ~8]
    // ext kernel derives its row split from the simdgroup width, so it runs on both
    // wave32 and wave64. wave64 rides on wave64_decode (matches the mat-vec gating).
    if (!ext_disabled &&
        (props_dev->simd_width == 32 || (props_dev->simd_width == 64 && props_dev->wave64_decode)) &&
        !(props_dev->simd_width == 64 && ext_loses_w64(op->src[0]->type, ne11)) &&
        !(props_dev->simd_width == 64 && ext_skinny_w64(op->src[0]->type, ext_eff_rows, ne11)) &&
        ggml_metal_mv_nc2_rows(op->src[0]->type, props_dev->simd_width, ne11, ne01, ne00) == 0 &&
        op->src[1]->type == GGML_TYPE_F32 && (ne00%128 == 0) &&
        (
         (
          (
           op->src[0]->type == GGML_TYPE_F32  || // TODO: helper function
           op->src[0]->type == GGML_TYPE_F16  ||
           op->src[0]->type == GGML_TYPE_BF16 ||
           op->src[0]->type == GGML_TYPE_Q1_0 ||
           op->src[0]->type == GGML_TYPE_Q2_0 ||
           op->src[0]->type == GGML_TYPE_Q4_0 ||
           op->src[0]->type == GGML_TYPE_Q4_1 ||
           op->src[0]->type == GGML_TYPE_Q5_0 ||
           op->src[0]->type == GGML_TYPE_Q5_1 ||
           op->src[0]->type == GGML_TYPE_Q8_0 ||
           op->src[0]->type == GGML_TYPE_MXFP4 ||
           op->src[0]->type == GGML_TYPE_NVFP4 ||
           op->src[0]->type == GGML_TYPE_IQ4_NL ||
           false) && (ne11 >= 2 && ne11 <= ext_ceil(props_dev->simd_width, op->src[0]->type, ne01))
         ) ||
         (
          (
           op->src[0]->type == GGML_TYPE_Q4_K ||
           op->src[0]->type == GGML_TYPE_Q5_K ||
           op->src[0]->type == GGML_TYPE_Q6_K ||
           op->src[0]->type == GGML_TYPE_Q2_K ||
           op->src[0]->type == GGML_TYPE_Q3_K ||
           false) && (ne11 >= kquant_ext_floor() && ne11 <= ext_ceil(props_dev->simd_width, op->src[0]->type, ne01))
         )
        )
       ) {
        // TODO: determine the optimal parameters based on grid utilization
        //       I still don't know why we should not always use the maximum available threads:
        //
        //       nsg = pipeline.maxTotalThreadsPerThreadgroup / 32
        //
        //       my current hypothesis is that the work grid is not evenly divisible for different nsg
        //       values and there can be some tail effects when nsg is high. need to confirm this
        //
        const int nsg    = 1;                 // num simdgroups per threadgroup

        // num threads along row per simdgroup
        // the thresholds below split a 32-lane simdgroup; TOSH_EXT_NXPSG overrides them so the
        // split can be swept on a 64-lane one, where the row/column balance is not the same
        static const int nxpsg_env = []() {
            const char * s = TOSH_ENV("TOSH_EXT_NXPSG");
            return s ? atoi(s) : 0;
        }();

        int16_t nxpsg = 0;
        if (nxpsg_env) {
            nxpsg = (int16_t) nxpsg_env;
        } else {
            if (ne00 % 256 == 0 && ne11 < 3) {
                nxpsg = 16;
            } else if (ne00 % 128 == 0) {
                nxpsg = 8;
            } else {
                nxpsg = 4;
            }
            // a 64-lane simdgroup wants twice the reduction width: +9.0% with four requests.
            // TOSH_EXT_NXPSG_X2 tries it on 32 lanes, so that width can be A/B'd before the gate goes
            // only where the contracted dimension is wide enough to keep four-wide loads per thread:
            // at ne00 128 the doubled split leaves too few elements and the result goes wrong
            if (ne00 % 256 == 0 &&
                (props_dev->simd_width == 64 || TOSH_ENV("TOSH_EXT_NXPSG_X2") != nullptr) &&
                TOSH_ENV("TOSH_EXT_NXPSG_X2_DISABLE") == nullptr) {
                nxpsg = std::min<int16_t>(16, nxpsg*2);
            }
        }

        const int16_t nypsg  = props_dev->simd_width/nxpsg;   // num threads along col per simdgroup (i.e. a simdgroup processes that many src0 rows at a time)
              int16_t r1ptg  = 4;                 // num src1 rows per threadgroup

        // note: not sure how optimal are those across all different hardware. there might be something cleverer
        switch (ne11) {
            case 2:
                r1ptg = 2; break;
            case 3:
            case 6:
                r1ptg = 3; break;
            case 4:
            case 7:
            case 8:
                r1ptg = 4; break;
            case 5:
                // F32/F16 r1ptg=5 spills registers on wave64; two passes of r1ptg=4 are >2x faster
                r1ptg = (props_dev->simd_width == 64 &&
                         (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16)) ? 4 : 5;
                break;
            default:
                r1ptg = 4; break;
        };

        // 2 rows per thread: the activation chunk is loaded once and reused across them
        const bool nr0_2 = op->src[0]->type == GGML_TYPE_Q4_K ||
                           op->src[0]->type == GGML_TYPE_Q5_K ||
                           op->src[0]->type == GGML_TYPE_Q6_K ||
                           op->src[0]->type == GGML_TYPE_Q2_K ||
                           op->src[0]->type == GGML_TYPE_Q3_K;

        static const int nr0_env = []() {
            const char * s = TOSH_ENV("TOSH_EXT_NR0");
            return s ? atoi(s) : 0;
        }();

        // only the K-quants have a two-row variant; forcing the override on the rest asks the
        // library for a kernel that was never instantiated
        // Four rows per thread doubles what a threadgroup covers, so a weight with few
        // rows stops filling the grid. The threshold is per row count, not per quant type.
        static const int64_t nr0_min_rows = []() {
            const char * s = TOSH_ENV("TOSH_EXT_NR0_MINROWS");
            // off by default: the win depends on the weight's shape and one measured model
            // still regresses at four columns, so it stays opt-in until that is understood
            return s ? (int64_t) atoll(s) : (int64_t) 0;
        }();
        const bool nr0_wide = nr0_min_rows > 0 && props_dev->simd_width == 32 &&
                              op->src[0]->type == GGML_TYPE_Q4_K && ne01 >= nr0_min_rows;

        // on 64 lanes a q4_K group of four or more columns runs out of the two-row variant's
        // registers and ends up as slow as one pass per column (measured 4.0x one column at four
        // columns, 2.4x with four rows); two and three columns stay faster with two rows
        const bool nr0_w64 = props_dev->simd_width == 64 && op->src[0]->type == GGML_TYPE_Q4_K && ne11 >= 4 &&
                             TOSH_ENV("TOSH_EXT_NR0_W64_DISABLE") == nullptr;

        const int16_t nr0   = nr0_2 ? (nr0_env ? nr0_env : ((nr0_wide || nr0_w64) ? 4 : 2)) : 1;

        // each group makes a full pass over the weights, so the cost is groups by group width:
        // nine and ten columns fit in two groups of five instead of three of four
        if (ext_wide_group(op->src[0]->type) && (ne11 == 9 || ne11 == 10)) {
            r1ptg = 5;
        }

        // the wave64 q6_K variant keeps four rows per simdgroup, so the row split does not apply
        // keep the gate in sync with the pipeline picker in ggml_metal_library_get_pipeline_mul_mv_ext
        const bool ext_w64_q6k = !ext_w64_disable &&
                                 props_dev->simd_width == 64 && op->src[0]->type == GGML_TYPE_Q6_K;

        // from six src1 rows the eight-column variant reads the weights once instead of twice
        if (ext_w64_q6k && ne11 >= 6) {
            r1ptg = 8;
        }

        const int16_t r0ptg = ext_w64_q6k ? (r1ptg == 8 ? 2 : 4)*nsg : nypsg*nsg*nr0; // num src0 rows per threadgroup

        auto pipeline = ggml_metal_library_get_pipeline_mul_mv_ext(lib, op, nsg, nxpsg, r1ptg, nr0);

        ggml_metal_kargs_mul_mv_ext args = {
            /*.ne00  =*/ ne00,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.nb00  =*/ nb00,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne10  =*/ ne10,
            /*.ne11  =*/ ne11,
            /*.ne12  =*/ ne12,
            /*.nb10  =*/ nb10,
            /*.nb11  =*/ nb11,
            /*.nb12  =*/ nb12,
            /*.nb13  =*/ nb13,
            /*.ne0   =*/ ne0,
            /*.ne1   =*/ ne1,
            /*.r2    =*/ r2,
            /*.r3    =*/ r3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + r0ptg - 1)/r0ptg), ((ne11 + r1ptg - 1)/r1ptg), ne12*ne13, props_dev->simd_width, nsg, 1);
    // the manual tiled kernels give AMD the same matrix path Apple gets from simdgroup_mm
    } else if (ggml_metal_op_mul_mat_use_mm(op, props_dev->has_simdgroup_mm || props_dev->use_mm_manual)) {
        //GGML_LOG_INFO("matrix: ne00 = %6d, ne01 = %6d, ne02 = %6d, ne11 = %6d, ne12 = %6d\n", ne00, ne01, ne02, ne11, ne12);

        // some Metal matrix data types require aligned pointers
        // ref: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf (Table 2.5)
        //switch (op->src[0]->type) {
        //    case GGML_TYPE_F32:  GGML_ASSERT(nb01 % 16 == 0); break;
        //    case GGML_TYPE_F16:  GGML_ASSERT(nb01 % 8  == 0); break;
        //    case GGML_TYPE_BF16: GGML_ASSERT(nb01 % 8  == 0); break;
        //    default: break;
        //}

        auto pipeline = ggml_metal_library_get_pipeline_mul_mm(lib, op);

        ggml_metal_kargs_mul_mm args = {
            /*.ne00 =*/ ne00,
            /*.ne02 =*/ ne02,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne12 =*/ ne12,
            /*.nb10 =*/ nb10,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.nb13 =*/ nb13,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.r2   =*/ r2,
            /*.r3   =*/ r3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

        const size_t smem = pipeline.smem;

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        const int nr0 = pipeline.nr0;
        const int nr1 = pipeline.nr1;
        const int nsg = pipeline.nsg;

        const int sgw = pipeline.sgw ? pipeline.sgw : 32;

        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne11 + nr1 - 1) / nr1), ((ne01 + nr0 - 1) / nr0), ne12 * ne13, sgw, nsg, 1);
    } else {
        return ggml_metal_op_mul_mat_mv(ctx, idx);
    }

    return 1;
}

int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);
    if (ctx->use_fusion() && props_dev->simd_width == 64 && props_dev->wave64_decode &&
        TOSH_ENV("TOSH_MV_W64_DISABLE") == nullptr) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_DENSE_GATE_UP_ACT) {
            const ggml_tensor * glu  = ctx->node(idx + 2);
            const ggml_tensor * gate = glu->src[0];
            const ggml_tensor * up   = glu->src[1];
            const ggml_tensor * w_g  = gate->src[0];
            const ggml_tensor * w_u  = up->src[0];
            const ggml_tensor * x    = gate->src[1];
            const ggml_tensor * sc   = ggml_get_src_scale(gate, 0);

            int32_t act = 0;
            float p0 = 0.0f, p1 = 0.0f;
            const enum ggml_glu_op gop = ggml_get_glu_op(glu);
            if (gop == GGML_GLU_OP_SWIGLU_OAI) {
                act = 1;
                p0  = ggml_get_op_params_f32(glu, 2);
                p1  = ggml_get_op_params_f32(glu, 3);
            } else if (gop == GGML_GLU_OP_SWIGLU_CLAMP) {
                act = 2;
                p1  = ggml_get_op_params_f32(glu, 3);
            }

            const int32_t n_ff = (int32_t) w_g->ne[1];
            const int32_t ne00 = (int32_t) w_g->ne[0];
            int variant = 0;
            if (w_g->type == GGML_TYPE_Q8_0 || w_g->type == GGML_TYPE_IQ4_NL || w_g->type == GGML_TYPE_NVFP4) {
                variant = ne00 <= 256 ? 0 : (n_ff <= 1024 ? 1 : 2);
            } else {
                variant = ne00 <= 512 ? 0 : (n_ff <= 1024 ? 1 : 2);
            }
            auto pipeline = ggml_metal_library_get_pipeline_dense_gu_w64(ctx->lib, w_g->type, variant);

            ggml_metal_kargs_dense_gu_w64 args = {
                /*.ne00      =*/ ne00,
                /*.ne01      =*/ n_ff,
                /*.act       =*/ act,
                /*.has_scale =*/ sc ? 1 : 0,
                /*.nb01      =*/ w_g->nb[1],
                /*.up_nb01   =*/ w_u->nb[1],
                /*.p0        =*/ p0,
                /*.p1        =*/ p1,
            };

            ctx->count_fusions(fusion);

            const ggml_metal_buffer_id bid_x = ggml_metal_get_buffer_id(x);
            ggml_metal_encoder_t enc = ctx->enc;
            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w_g),             1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w_u),             2);
            ggml_metal_encoder_set_buffer  (enc, bid_x,                                     3);
            ggml_metal_encoder_set_buffer  (enc, sc ? ggml_metal_get_buffer_id(sc) : bid_x, 4);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(glu),             5);
            ggml_metal_encoder_dispatch_threadgroups(enc, (n_ff + pipeline.nr0 - 1) / pipeline.nr0, 1, 1,
                                                     64, 1, 1);

            return n;
        }
    }

    const int n_fuse = ggml_metal_op_mul_mat_impl(ctx, idx);

    GGML_ASSERT(ggml_get_src_scale(op, 0) == nullptr || n_fuse == 1);

    ggml_metal_op_mul_mat_scale(ctx, op);

    return n_fuse;
}

// upper bound on blocks emitted by compact blockmap for a given tile_m (includes -1 tail bucket)
static int64_t ggml_metal_op_mul_mat_id_max_blocks(int64_t ne02, int64_t ne20, int64_t ne21, int64_t tile_m) {
    const int64_t T = ne20 * ne21;
    if (T <= 0) {
        return 0;
    }
    const int64_t K = std::min<int64_t>(ne02 + 1, T);
    const int64_t cap = (T - K) / tile_m + K;
    return std::min<int64_t>(T, cap);
}

size_t ggml_metal_op_mul_mat_id_extra_tpe(const ggml_tensor * op) {
    assert(op->op == GGML_OP_MUL_MAT_ID);

    const int64_t ne02 = op->src[0]->ne[2]; // n_expert

    return ggml_type_size(GGML_TYPE_I32)*ne02;
}

size_t ggml_metal_op_mul_mat_id_extra_ids(const ggml_tensor * op) {
    assert(op->op == GGML_OP_MUL_MAT_ID);

    const int64_t ne02 = op->src[0]->ne[2]; // n_expert
    const int64_t ne21 = op->src[2]->ne[1]; // n_token

    return ggml_type_size(GGML_TYPE_I32)*ne02*ne21;
}

size_t ggml_metal_op_mul_mat_id_extra_scratch(const ggml_tensor * op, int simd_width) {
    assert(op->op == GGML_OP_MUL_MAT_ID);
    GGML_UNUSED(simd_width);

    const int64_t ne02 = op->src[0]->ne[2];
    const int64_t ne20 = op->src[2]->ne[0];
    const int64_t ne21 = op->src[2]->ne[1];
    const int64_t T    = ne20 * ne21;

    if (ne02 > 1024) {
        return ggml_metal_op_mul_mat_id_extra_tpe(op) + ggml_metal_op_mul_mat_id_extra_ids(op);
    }

    const size_t sorted_bytes = GGML_PAD((size_t) T * sizeof(int32_t), 16);
    const size_t off_bytes    = GGML_PAD((size_t) (ne02 + 2) * sizeof(uint32_t), 16);
    const int64_t n_wg        = T > 4096 ? (T + 2047) / 2048 : 0;
    const size_t bcnt_bytes   = n_wg > 0 ? GGML_PAD((size_t) n_wg * (size_t) (ne02 + 1) * sizeof(uint32_t), 16) : 0;
    const size_t map0_u32     = GGML_PAD((size_t) (4 + 2 * T), 4);
    const size_t map1_u32     = GGML_PAD((size_t) (4 + 2 * ggml_metal_op_mul_mat_id_max_blocks(ne02, ne20, ne21, 16)), 4);
    const size_t map2_u32     = GGML_PAD((size_t) (4 + 2 * ggml_metal_op_mul_mat_id_max_blocks(ne02, ne20, ne21, 32)), 4);
    const size_t ind_u32      = 48;
    const size_t map_bytes    = (map0_u32 + map1_u32 + map2_u32 + ind_u32) * sizeof(uint32_t);
    const size_t compact      = sorted_bytes + off_bytes + std::max(bcnt_bytes, map_bytes);

    if (TOSH_ENV("TOSH_W64_MMID_LEGACY") != nullptr) {
        const size_t legacy = ggml_metal_op_mul_mat_id_extra_tpe(op) + ggml_metal_op_mul_mat_id_extra_ids(op);
        return std::max(compact, legacy);
    }

    return compact;
}

enum ggml_metal_moe_w64_tier {
    GGML_METAL_MOE_W64_T0_MV = 0,
    GGML_METAL_MOE_W64_T1_FM4,
    GGML_METAL_MOE_W64_T2_TM16,
    GGML_METAL_MOE_W64_T2_TM32,
    GGML_METAL_MOE_W64_T2_TM64,
};

static bool ggml_metal_op_mul_mat_id_has_tier1(const ggml_tensor * op) {
    if (op->src[1]->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return false;
    }
    const ggml_type tsrc0 = op->src[0]->type;
    if (op->src[0]->nb[0] != ggml_type_size(tsrc0) || op->src[1]->nb[0] != sizeof(float)) {
        return false;
    }
    // Tier 1 float4 activation loads require 16-byte aligned src1 rows
    if (op->src[1]->nb[1] % 16 != 0 ||
        (op->src[1]->ne[2] > 1 && op->src[1]->nb[2] % 16 != 0) ||
        ((uintptr_t) op->src[1]->data % 16 != 0)) {
        return false;
    }
    const int64_t ne00 = op->src[0]->ne[0];
    size_t align0 = 0;
    bool shape_ok = false;
    switch (tsrc0) {
        case GGML_TYPE_MXFP4:
            if (TOSH_ENV("TOSH_C9_DISABLE") != nullptr || TOSH_ENV("TOSH_MOE_T1_C9_DISABLE") != nullptr) {
                return false;
            }
            shape_ok = ne00 >= 32 && ne00 % 32 == 0;
            align0   = 1;
            break;
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
            shape_ok = ne00 >= 32 && ne00 % 32 == 0;
            align0   = 2;
            break;
        case GGML_TYPE_NVFP4:
            shape_ok = ne00 >= 64 && ne00 % 64 == 0;
            align0   = 4;
            break;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
            shape_ok = ne00 >= 256 && ne00 % 256 == 0;
            align0   = 16;
            break;
        case GGML_TYPE_Q2_K:
            if (TOSH_ENV("TOSH_C9_DISABLE") != nullptr || TOSH_ENV("TOSH_MOE_T1_C9_DISABLE") != nullptr) {
                return false;
            }
            shape_ok = ne00 >= 256 && ne00 % 256 == 0;
            align0   = 2;
            break;
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
            shape_ok = ne00 >= 256 && ne00 % 256 == 0;
            align0   = 2;
            break;
        case GGML_TYPE_IQ4_XS:
            shape_ok = ne00 >= 256 && ne00 % 256 == 0;
            align0   = 4;
            break;
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            shape_ok = ne00 >= 32 && ne00 % 4 == 0;
            align0   = 4 * ggml_type_size(tsrc0);
            break;
        default:
            return false;
    }
    return shape_ok &&
           op->src[0]->nb[1] % align0 == 0 &&
           (op->src[0]->ne[2] == 1 || op->src[0]->nb[2] % align0 == 0) &&
           ((uintptr_t) op->src[0]->data % align0 == 0);
}

static ggml_metal_moe_w64_tier ggml_metal_op_mul_mat_id_w64_tier(const ggml_tensor * op) {
    // narrow DMoE publish uses -1 skips that stay on Tier 0
    if (op->src[2]->op == GGML_OP_TOSH_DMOE_PUBLISH && ggml_get_op_params_i32(op->src[2], 1) == 0) {
        return GGML_METAL_MOE_W64_T0_MV;
    }
    if (TOSH_ENV("TOSH_W64_MMID_PREFILL_DISABLE") != nullptr) {
        return GGML_METAL_MOE_W64_T0_MV;
    }

    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne02 = op->src[0]->ne[2];
    const int64_t ne20 = op->src[2]->ne[0];
    const int64_t ne21 = op->src[2]->ne[1];
    const int64_t T    = ne20 * ne21;

    static const int t0_max = []() {
        const char * s = TOSH_ENV("TOSH_MOE_T0_MAX");
        return s ? atoi(s) : 16;
    }();
    static const int t1_max_tok = []() {
        const char * s = TOSH_ENV("TOSH_MOE_T1_MAX_TOK");
        return s ? atoi(s) : 0;
    }();
    static const int t1_max_avg = []() {
        const char * s = TOSH_ENV("TOSH_MOE_T1_MAX_AVG");
        return s ? atoi(s) : 2;
    }();
    static const int t1_max_avg_fp = []() {
        const char * s = TOSH_ENV("TOSH_MOE_T1_MAX_AVG_FP");
        return s ? atoi(s) : 2;
    }();
    static const int tm16_max_avg = []() {
        const char * s = TOSH_ENV("TOSH_MOE_TM16_MAX_AVG");
        return s ? atoi(s) : 5;
    }();
    static const int tm16_max_avg_fp = []() {
        const char * s = TOSH_ENV("TOSH_MOE_TM16_MAX_AVG_FP");
        return s ? atoi(s) : 6;
    }();
    static const int tm32_max_avg = []() {
        const char * s = TOSH_ENV("TOSH_MOE_TM32_MAX_AVG");
        return s ? atoi(s) : 48;
    }();
    static const bool t1_disable = TOSH_ENV("TOSH_MOE_T1_DISABLE") != nullptr;
    static const bool tm16_disable = TOSH_ENV("TOSH_MOE_TM16_DISABLE") != nullptr;
    static const bool c9_disable = TOSH_ENV("TOSH_C9_DISABLE") != nullptr;
    static const bool tm16_override = TOSH_ENV("TOSH_MOE_TM16_MAX_AVG") != nullptr;
    static const bool t1_avg_override = TOSH_ENV("TOSH_MOE_T1_MAX_AVG") != nullptr;

    const ggml_type tsrc0 = op->src[0]->type;
    const bool is_fp = (tsrc0 == GGML_TYPE_BF16 || tsrc0 == GGML_TYPE_F16 || tsrc0 == GGML_TYPE_F32);
    const bool is_c9 = (tsrc0 == GGML_TYPE_Q2_K || tsrc0 == GGML_TYPE_MXFP4);
    const bool can_t2 = ne00 >= 64;
    const int tm16_cap = is_fp ? tm16_max_avg_fp :
        ((!c9_disable && !tm16_override && is_c9) ? 12 : tm16_max_avg);

    // F16 src1 is supported only by Tier 2 mul_mm_id
    if (op->src[1]->type == GGML_TYPE_F16) {
        if (!tm16_disable && T <= ne02 * tm16_cap) {
            return GGML_METAL_MOE_W64_T2_TM16;
        }
        return GGML_METAL_MOE_W64_T2_TM32;
    }

    const bool has_t1 = !t1_disable && ggml_metal_op_mul_mat_id_has_tier1(op);
    if (ne21 <= 1 || T <= t0_max) {
        return GGML_METAL_MOE_W64_T0_MV;
    }

    const int avg_cap = is_fp ? t1_max_avg_fp : t1_max_avg;
    const bool is_c9_active = !c9_disable && is_c9;
    if (is_c9_active) {
        const int c9_tok_cap = t1_max_tok > 0 ? t1_max_tok : 64;
        const bool mxfp4_t1_win =
            !t1_avg_override && tsrc0 == GGML_TYPE_MXFP4 && ne00 >= 768 && has_t1 &&
            ne21 <= c9_tok_cap && T * 4 > ne02 && T <= ne02;
        const int c9_avg_cap = t1_avg_override ? t1_max_avg : (ne02 <= 64 ? 2 : (mxfp4_t1_win ? 1 : 0));
        const bool c9_v2_ok  =
            op->src[0]->nb[0] == ggml_type_size(tsrc0) &&
            op->src[1]->nb[0] == sizeof(float) &&
            op->src[1]->nb[1] % 16 == 0 &&
            (op->src[1]->ne[2] == 1 || op->src[1]->nb[2] % 16 == 0) &&
            ((uintptr_t) op->src[1]->data % 16 == 0) &&
            TOSH_ENV("TOSH_MVID_W64_DISABLE") == nullptr &&
            (tsrc0 == GGML_TYPE_MXFP4
                ? TOSH_ENV("TOSH_MVID_MXFP4_V2_W64_DISABLE") == nullptr
                : TOSH_ENV("TOSH_MVID_Q2_K_V2_W64_DISABLE") == nullptr);
        // Real skewed routing favors zero-LDS T0 v2 up to ne21 <= 32 && avg <= 1 (except wide-K MXFP4
        // where preloaded T1 FM=4 beats both T0 v2 and TM16 across 0.25 < avg <= 1.0), and upgraded
        // TM16 above ne21 > 32 or avg > 1 on large expert banks; smaller expert banks (ne02 <= 64),
        // short-K (!can_t2), and explicit positive TOSH_MOE_T1_MAX_AVG overrides use T1 FM=4.
        const bool force_t1 = t1_avg_override && c9_avg_cap > 0 && has_t1;
        if (!force_t1 && !mxfp4_t1_win && c9_v2_ok && ne21 <= 32 && T <= ne02) {
            return GGML_METAL_MOE_W64_T0_MV;
        }
        if (has_t1 && (!can_t2 || (ne21 <= c9_tok_cap && T <= ne02 * c9_avg_cap))) {
            return GGML_METAL_MOE_W64_T1_FM4;
        }
    }
    const bool is_iq_lut =
        tsrc0 == GGML_TYPE_IQ3_S   || tsrc0 == GGML_TYPE_IQ3_XXS ||
        tsrc0 == GGML_TYPE_IQ2_S   || tsrc0 == GGML_TYPE_IQ2_XXS ||
        tsrc0 == GGML_TYPE_IQ1_S   || tsrc0 == GGML_TYPE_IQ1_M;
    const bool t1_wide_tok =
        tsrc0 == GGML_TYPE_IQ4_NL  || tsrc0 == GGML_TYPE_IQ4_XS  ||
        is_iq_lut || tsrc0 == GGML_TYPE_Q5_0;
    const int tok_cap = t1_max_tok > 0 ? t1_max_tok : (t1_wide_tok ? 32 : 16);
    if (!is_c9_active && ne21 <= tok_cap && ((is_iq_lut && T < ne02) || (tsrc0 == GGML_TYPE_Q5_0 && T * 4 < ne02))) {
        return GGML_METAL_MOE_W64_T0_MV;
    }
    if (!is_c9_active && has_t1 && (!can_t2 || (ne21 <= tok_cap && T <= ne02 * avg_cap))) {
        return GGML_METAL_MOE_W64_T1_FM4;
    }

    if (!can_t2) {
        return GGML_METAL_MOE_W64_T0_MV;
    }

    // types without Tier 1 stay on Tier 0 below the legacy token floor so small batches do not pad to 16/32
    if (!has_t1) {
        const int64_t min_tokens = tsrc0 == GGML_TYPE_BF16 ? 8 : 32;
        if (ne21 < min_tokens) {
            return GGML_METAL_MOE_W64_T0_MV;
        }
    }

    if (!tm16_disable && T <= ne02 * tm16_cap) {
        return GGML_METAL_MOE_W64_T2_TM16;
    }
    if (T <= ne02 * tm32_max_avg) {
        return GGML_METAL_MOE_W64_T2_TM32;
    }
    return GGML_METAL_MOE_W64_T2_TM64;
}

// gpt-oss decode: the gate and up expert mat-vecs, their per-expert bias adds and the clamped
// swiglu that follow them go as one kernel that writes the swiglu output
static int ggml_metal_op_mul_mat_id_swiglu_oai(ggml_metal_op_t ctx, int idx) {
    static const bool disabled = TOSH_ENV("TOSH_MOE_SWIGLU_OAI_FUSION_DISABLE") != nullptr;
    if (disabled || !ctx->use_fusion() || idx + 4 >= ctx->n_nodes()) {
        return 0;
    }

    const ggml_metal_device_props * props = ggml_metal_device_get_props(ctx->dev);
    if (props->simd_width != 32 || props->has_unified_memory) {
        return 0;
    }

    const ggml_tensor * m0  = ctx->node(idx);
    const ggml_tensor * a0  = ctx->node(idx + 1);
    const ggml_tensor * m1  = ctx->node(idx + 2);
    const ggml_tensor * a1  = ctx->node(idx + 3);
    const ggml_tensor * glu = ctx->node(idx + 4);

    if (m0->op != GGML_OP_MUL_MAT_ID || a0->op != GGML_OP_ADD_ID || m1->op != GGML_OP_MUL_MAT_ID ||
        a1->op != GGML_OP_ADD_ID || glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU_OAI ||
        ggml_get_op_params_i32(glu, 1) != 0 || !glu->src[1] || a0->src[0] != m0 || a1->src[0] != m1) {
        return 0;
    }

    const ggml_tensor * gate_b = glu->src[0];
    const ggml_tensor * up_b   = glu->src[1];
    if (!((gate_b == a0 && up_b == a1) || (gate_b == a1 && up_b == a0)) || ggml_metal_mm_scaled(m0) || ggml_metal_mm_scaled(m1)) {
        return 0;
    }

    const ggml_tensor * gate = gate_b->src[0];
    const ggml_tensor * up   = up_b->src[0];
    const ggml_tensor * x    = gate->src[1];
    const ggml_tensor * ids  = gate->src[2];
    const ggml_tensor * bg   = gate_b->src[1];
    const ggml_tensor * bu   = up_b->src[1];

    const ggml_cgraph * gf = ctx->graph();

    const bool ok =
        gate->src[0]->type == GGML_TYPE_MXFP4 && up->src[0]->type == GGML_TYPE_MXFP4 &&
        ggml_are_same_shape(gate->src[0], up->src[0]) && ggml_is_contiguous(gate->src[0]) && ggml_is_contiguous(up->src[0]) &&
        up->src[1] == x && up->src[2] == ids && gate_b->src[2] == ids && up_b->src[2] == ids &&
#ifdef TOSH_ENABLE_DYNAMIC_MOE
        ids->op != GGML_OP_TOSH_DMOE_PUBLISH &&
#endif
        !ggml_metal_op_mul_mat_id_use_mm(gate, props->has_simdgroup_mm || props->use_mm_manual) &&
        x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) &&
        bg->type == GGML_TYPE_F32 && bu->type == GGML_TYPE_F32 && bg->nb[0] == sizeof(float) && bu->nb[0] == sizeof(float) &&
        bg->ne[0] == gate->ne[0] && bu->ne[0] == gate->ne[0] &&
        gate->type == GGML_TYPE_F32 && ggml_is_contiguous(gate) && ggml_are_same_shape(gate, up) &&
        glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu) && ggml_are_same_shape(glu, gate) &&
        gate->src[0]->ne[0] % ggml_blck_size(GGML_TYPE_MXFP4) == 0 &&
        ggml_metal_use_count(gf, m0) == 1 && ggml_metal_use_count(gf, m1) == 1 &&
        ggml_metal_use_count(gf, a0) == 1 && ggml_metal_use_count(gf, a1) == 1 &&
        !(m0->flags & GGML_TENSOR_FLAG_OUTPUT) && !(m1->flags & GGML_TENSOR_FLAG_OUTPUT) &&
        !(a0->flags & GGML_TENSOR_FLAG_OUTPUT) && !(a1->flags & GGML_TENSOR_FLAG_OUTPUT) &&
        !ggml_metal_ranges_overlap(glu, x);
    if (!ok) {
        return 0;
    }

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_id_mxfp4_swiglu_oai(ctx->lib);

    const ggml_tensor * w = gate->src[0];

    ggml_metal_kargs_mul_mv_id_swiglu_oai args = {
        /*.mv =*/ {
            /*.nei0 =*/ (int32_t) ids->ne[0],
            /*.nei1 =*/ (int32_t) ids->ne[1],
            /*.nbi1 =*/ ids->nb[1],
            /*.ne00 =*/ (int32_t) w->ne[0],
            /*.ne01 =*/ (int32_t) w->ne[1],
            /*.ne02 =*/ (int32_t) w->ne[2],
            /*.nb00 =*/ w->nb[0],
            /*.nb01 =*/ w->nb[1],
            /*.nb02 =*/ w->nb[2],
            /*.ne10 =*/ (int32_t) x->ne[0],
            /*.ne11 =*/ (int32_t) x->ne[1],
            /*.ne12 =*/ (int32_t) x->ne[2],
            /*.ne13 =*/ (int32_t) x->ne[3],
            /*.nb10 =*/ x->nb[0],
            /*.nb11 =*/ x->nb[1],
            /*.nb12 =*/ x->nb[2],
            /*.ne0  =*/ (int32_t) gate->ne[0],
            /*.ne1  =*/ (int32_t) gate->ne[1],
            /*.nb1  =*/ gate->nb[1],
            /*.nr0  =*/ pipeline.nr0,
        },
        /*.nbg1  =*/ bg->nb[1],
        /*.nbu1  =*/ bu->nb[1],
        /*.alpha =*/ ggml_get_op_params_f32(glu, 2),
        /*.limit =*/ ggml_get_op_params_f32(glu, 3),
    };

    ggml_metal_encoder_t enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gate->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(up->src[0]),   2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),            3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(glu),          4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ids),          5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(bg),           6);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(bu),           7);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, (w->ne[1] + pipeline.nr0 - 1)/pipeline.nr0, 1, ids->ne[0]*ids->ne[1],
                                             pipeline.nr1, pipeline.nsg, 1);

    return 5;
}

static int ggml_metal_op_mul_mat_id_impl(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (const int n_fuse = ggml_metal_op_mul_mat_id_swiglu_oai(ctx, idx)) {
        return n_fuse;
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // src2 = ids
    GGML_ASSERT(op->src[2]->type == GGML_TYPE_I32);

    GGML_ASSERT(!ggml_is_transposed(op->src[0]));
    GGML_ASSERT(!ggml_is_transposed(op->src[1]));

    GGML_ASSERT(ne03 == 1);
    GGML_ASSERT(ne13 == 1);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_src2 = ggml_metal_get_buffer_id(op->src[2]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    const uint32_t r2 = 1;
    const uint32_t r3 = 1;
    int32_t ne02_run = ne02;

    // escape hatch: revert wave64 MoE prefill to the mat-vec route
    const bool mm_id_manual_ok = props_dev->simd_width == 32 ||
        TOSH_ENV("TOSH_W64_MMID_PREFILL_DISABLE") == NULL;

    const bool use_w64_compact =
        props_dev->simd_width == 64 &&
        props_dev->use_mm_manual &&
        mm_id_manual_ok &&
        ne02_run <= 1024 &&
        TOSH_ENV("TOSH_W64_MMID_LEGACY") == nullptr;

    if (use_w64_compact) {
        struct moe_w64_plan {
            int32_t n_tiers = 0; // 0 = direct T0 (no scatter), 1 = single compact tier, 2..3 = hybrid
            ggml_metal_moe_w64_tier tier[3] = { GGML_METAL_MOE_W64_T0_MV, GGML_METAL_MOE_W64_T0_MV, GGML_METAL_MOE_W64_T0_MV };
            int32_t tile_m[3] = { 0, 0, 0 };
            int32_t cut[2]    = { 0, 0 };
            ggml_metal_pipeline_with_params ppl[3] = {};
            uint32_t grid_x[3] = { 0, 0, 0 };
            int32_t  tptg0[3]  = { 0, 0, 0 };
            int32_t  tptg1[3]  = { 1, 1, 1 };
            int64_t  map_cap[3] = { 0, 0, 0 };
        };

        auto resolve_bucket = [&](const ggml_tensor * node, ggml_metal_moe_w64_tier t,
                                  ggml_metal_pipeline_with_params & out_ppl,
                                  int32_t & out_tm, uint32_t & out_gx, int32_t & out_tptg0, int32_t & out_tptg1) -> bool {
            const int64_t k_ne00 = node->src[0]->ne[0];
            const int64_t k_ne01 = node->src[0]->ne[1];
            const int64_t k_ne20 = node->src[2]->ne[0];
            const int64_t k_ne21 = node->src[2]->ne[1];
            const ggml_type tsrc0 = node->src[0]->type;

            if (t == GGML_METAL_MOE_W64_T0_MV) {
                out_ppl = ggml_metal_library_get_pipeline_mul_mv_id_ex(lib, node, true);
                if (!out_ppl.pipeline) {
                    return false;
                }
                if (ggml_is_quantized(tsrc0) && k_ne00 < (int64_t) out_ppl.nsg * (int64_t) out_ppl.nr0) {
                    return false;
                }
                int ntg0;
                if (tsrc0 == GGML_TYPE_F32 || tsrc0 == GGML_TYPE_F16 || tsrc0 == GGML_TYPE_BF16 ||
                    tsrc0 == GGML_TYPE_Q8_0 || tsrc0 == GGML_TYPE_F8_E4M3) {
                    ntg0 = (int) ((k_ne01 + out_ppl.nr0 - 1) / out_ppl.nr0);
                } else {
                    ntg0 = (int) ((k_ne01 + (int64_t) out_ppl.nr0 * out_ppl.nsg - 1) / ((int64_t) out_ppl.nr0 * out_ppl.nsg));
                    if (out_ppl.ntg > 0) {
                        const int64_t ne123 = k_ne20 * k_ne21;
                        const int cap = std::max(1, (int) ((out_ppl.ntg + ne123 - 1) / ne123));
                        ntg0 = std::min(ntg0, cap);
                    }
                }
                out_tm    = 1;
                out_gx    = (uint32_t) std::max(1, ntg0);
                out_tptg0 = 64;
                out_tptg1 = out_ppl.nsg;
                return true;
            }
            if (t == GGML_METAL_MOE_W64_T1_FM4) {
                out_ppl   = ggml_metal_library_get_pipeline_moe_t1(lib, node);
                out_tm    = 4;
                out_gx    = (uint32_t) ((k_ne01 + out_ppl.nr0 - 1) / out_ppl.nr0);
                out_tptg0 = 64 * out_ppl.nsg;
                out_tptg1 = 1;
                return out_ppl.pipeline != nullptr;
            }
            const int req_tile = t == GGML_METAL_MOE_W64_T2_TM16 ? 16 :
                                 (t == GGML_METAL_MOE_W64_T2_TM64 ? 64 : 32);
            out_ppl   = ggml_metal_library_get_pipeline_mul_mm_id_ex(lib, node, req_tile, true);
            out_tm    = out_ppl.nr1;
            out_gx    = (uint32_t) ((k_ne01 + 63) / 64);
            out_tptg0 = 128;
            out_tptg1 = 1;
            return out_ppl.pipeline != nullptr;
        };

        auto make_plan = [&](const ggml_tensor * node) -> moe_w64_plan {
            moe_w64_plan p;
            const int64_t p_ne00 = node->src[0]->ne[0];
            const int64_t p_ne02 = node->src[0]->ne[2];
            const int64_t p_ne20 = node->src[2]->ne[0];
            const int64_t p_ne21 = node->src[2]->ne[1];
            const int64_t p_T    = p_ne20 * p_ne21;
            const ggml_type tsrc0 = node->src[0]->type;

            if ((node->src[2]->op == GGML_OP_TOSH_DMOE_PUBLISH && ggml_get_op_params_i32(node->src[2], 1) == 0) ||
                TOSH_ENV("TOSH_W64_MMID_PREFILL_DISABLE") != nullptr ||
                p_ne21 <= 1) {
                return p;
            }

            static const int t0_max = []() {
                const char * s = TOSH_ENV("TOSH_MOE_T0_MAX");
                return s ? atoi(s) : 16;
            }();
            if (p_T <= t0_max) {
                return p;
            }

            static const bool c12_disable    = TOSH_ENV("TOSH_C12_DISABLE")        != nullptr;
            static const bool hybrid_disable = c12_disable || TOSH_ENV("TOSH_MOE_HYBRID_DISABLE") != nullptr;
            static const bool hybrid_force   = !c12_disable && TOSH_ENV("TOSH_MOE_HYBRID_FORCE")  != nullptr;
            static const bool legacy_forced  =
                TOSH_ENV("TOSH_MOE_T1_DISABLE")     != nullptr ||
                TOSH_ENV("TOSH_MOE_TM16_DISABLE")   != nullptr ||
                TOSH_ENV("TOSH_MOE_T1_MAX_AVG")     != nullptr ||
                TOSH_ENV("TOSH_MOE_T1_MAX_TOK")     != nullptr ||
                TOSH_ENV("TOSH_MOE_TM16_MAX_AVG")   != nullptr ||
                TOSH_ENV("TOSH_MOE_TM32_MAX_AVG")   != nullptr ||
                TOSH_ENV("TOSH_C9_DISABLE")         != nullptr;
            static const char * cold_ov_str = TOSH_ENV("TOSH_MOE_HYBRID_COLD");
            static const int cut0_ov = []() {
                const char * s = TOSH_ENV("TOSH_MOE_HYBRID_CUT0");
                return s ? atoi(s) : -1;
            }();
            static const int cut1_ov = []() {
                const char * s = TOSH_ENV("TOSH_MOE_HYBRID_CUT1");
                return s ? atoi(s) : -1;
            }();

            const bool is_iq_lut =
                tsrc0 == GGML_TYPE_IQ1_S   || tsrc0 == GGML_TYPE_IQ1_M ||
                tsrc0 == GGML_TYPE_IQ2_XXS || tsrc0 == GGML_TYPE_IQ2_S ||
                tsrc0 == GGML_TYPE_IQ3_XXS || tsrc0 == GGML_TYPE_IQ3_S;
            // Wide-K MXFP4 (ne00 >= 768) and IQ LUTs stay on single-tier T1/T0 through ne21 <= 32.
            const int64_t min_hybrid_tok = (is_iq_lut || (tsrc0 == GGML_TYPE_MXFP4 && p_ne00 >= 768)) ? 33 : 32;

            const bool use_hybrid =
                !hybrid_disable &&
                (hybrid_force || !legacy_forced) &&
                node->src[1]->type == GGML_TYPE_F32 &&
                node->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(node) &&
                p_ne00 >= 64 &&
                p_ne02 >= 16 &&
                (hybrid_force ? (p_ne21 >= 8) : (p_ne21 >= min_hybrid_tok));

            if (use_hybrid) {
                const bool has_t1 = ggml_metal_op_mul_mat_id_has_tier1(node);
                const bool c7_on  = TOSH_ENV("TOSH_C7_DISABLE") == nullptr &&
                                    TOSH_ENV("TOSH_MMID_W64_DISABLE") == nullptr &&
                                    TOSH_ENV("TOSH_C9_DISABLE") == nullptr &&
                                    (p_ne00 >= 64) && (p_ne00 % 64 == 0);
                ggml_metal_moe_w64_tier cold_t = GGML_METAL_MOE_W64_T0_MV;
                int32_t cut0 = 4;
                int32_t cut1 = 16;
                int32_t tm32_min_avg = 8;

                switch (tsrc0) {
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                        cold_t       = GGML_METAL_MOE_W64_T0_MV;
                        cut0         = c7_on ? 3 : 6;
                        cut1         = 16;
                        tm32_min_avg = 4;
                        break;
                    case GGML_TYPE_IQ4_NL:
                        cold_t       = has_t1 ? GGML_METAL_MOE_W64_T1_FM4 : GGML_METAL_MOE_W64_T0_MV;
                        cut0         = c7_on ? 4 : 6;
                        cut1         = 16;
                        tm32_min_avg = 4;
                        break;
                    case GGML_TYPE_MXFP4:
                        if (p_ne00 >= 768 && has_t1) {
                            cold_t = GGML_METAL_MOE_W64_T1_FM4;
                            cut0   = 4;
                        } else {
                            cold_t = GGML_METAL_MOE_W64_T0_MV;
                            cut0   = 3;
                        }
                        cut1         = 16;
                        tm32_min_avg = 8;
                        break;
                    case GGML_TYPE_Q2_K:
                        cold_t       = GGML_METAL_MOE_W64_T0_MV;
                        cut0         = 3;
                        cut1         = 16;
                        tm32_min_avg = 8;
                        break;
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q8_0:
                        cold_t       = GGML_METAL_MOE_W64_T0_MV;
                        cut0         = c7_on ? 3 : 4;
                        cut1         = 16;
                        tm32_min_avg = 6;
                        break;
                    default:
                        cold_t       = has_t1 ? GGML_METAL_MOE_W64_T1_FM4 : GGML_METAL_MOE_W64_T0_MV;
                        cut0         = 4;
                        cut1         = 16;
                        tm32_min_avg = 8;
                        break;
                }

                if (cold_ov_str != nullptr) {
                    if (strcmp(cold_ov_str, "t0") == 0) {
                        cold_t = GGML_METAL_MOE_W64_T0_MV;
                    } else if (strcmp(cold_ov_str, "fm4") == 0 && has_t1) {
                        cold_t = GGML_METAL_MOE_W64_T1_FM4;
                    }
                }
                if (cut0_ov >= 0) {
                    cut0 = cut0_ov;
                }
                if (cut1_ov >= 0) {
                    cut1 = cut1_ov;
                } else if (p_T < p_ne02 * tm32_min_avg) {
                    cut1 = 0;
                }

                if (p_T > cut0) {
                    ggml_metal_pipeline_with_params ppl0, ppl1, ppl2;
                    int32_t tm0 = 0, tm1 = 0, tm2 = 0;
                    uint32_t gx0 = 0, gx1 = 0, gx2 = 0;
                    int32_t t0_0 = 0, t0_1 = 1, t1_0 = 0, t1_1 = 1, t2_0 = 0, t2_1 = 1;

                    bool ok0 = resolve_bucket(node, cold_t, ppl0, tm0, gx0, t0_0, t0_1);
                    if (!ok0 && cold_t == GGML_METAL_MOE_W64_T0_MV && has_t1) {
                        cold_t = GGML_METAL_MOE_W64_T1_FM4;
                        ok0 = resolve_bucket(node, cold_t, ppl0, tm0, gx0, t0_0, t0_1);
                    }
                    bool ok1 = ok0 && resolve_bucket(node, GGML_METAL_MOE_W64_T2_TM16, ppl1, tm1, gx1, t1_0, t1_1) && (tm1 == 16);

                    if (ok0 && ok1) {
                        const bool want_t2 = (cut1 > cut0 && p_T > cut1);
                        bool ok2 = false;
                        if (want_t2) {
                            ok2 = resolve_bucket(node, GGML_METAL_MOE_W64_T2_TM32, ppl2, tm2, gx2, t2_0, t2_1) && (tm2 == 32);
                        }

                        p.n_tiers   = ok2 ? 3 : 2;
                        p.tier[0]   = cold_t;
                        p.tier[1]   = GGML_METAL_MOE_W64_T2_TM16;
                        p.tier[2]   = ok2 ? GGML_METAL_MOE_W64_T2_TM32 : GGML_METAL_MOE_W64_T0_MV;
                        p.tile_m[0] = tm0;
                        p.tile_m[1] = tm1;
                        p.tile_m[2] = ok2 ? tm2 : 0;
                        p.cut[0]    = cut0;
                        p.cut[1]    = ok2 ? cut1 : 0;
                        p.ppl[0]    = ppl0;
                        p.ppl[1]    = ppl1;
                        p.ppl[2]    = ppl2;
                        p.grid_x[0] = gx0;
                        p.grid_x[1] = gx1;
                        p.grid_x[2] = ok2 ? gx2 : 0;
                        p.tptg0[0]  = t0_0; p.tptg1[0] = t0_1;
                        p.tptg0[1]  = t1_0; p.tptg1[1] = t1_1;
                        p.tptg0[2]  = t2_0; p.tptg1[2] = t2_1;
                        p.map_cap[0] = tm0 == 1 ? p_T : ggml_metal_op_mul_mat_id_max_blocks(p_ne02, p_ne20, p_ne21, tm0);
                        p.map_cap[1] = ggml_metal_op_mul_mat_id_max_blocks(p_ne02, p_ne20, p_ne21, tm1);
                        p.map_cap[2] = ok2 ? ggml_metal_op_mul_mat_id_max_blocks(p_ne02, p_ne20, p_ne21, tm2) : 0;
                        return p;
                    }
                }
            }

            // Sparse large-bank small batches (avg < 1) favor direct T0 over FM4 scatter on K-quants / IQ4_XS.
            const bool sparse_k_t0 =
                !hybrid_disable && !legacy_forced &&
                p_ne02 >= 128 && p_ne21 <= 24 && p_T < p_ne02 &&
                (tsrc0 == GGML_TYPE_Q4_K || tsrc0 == GGML_TYPE_Q5_K ||
                 tsrc0 == GGML_TYPE_Q6_K || tsrc0 == GGML_TYPE_IQ4_XS);
            if (sparse_k_t0) {
                return p;
            }

            // single-tier fallback (with exact GPU indirect dispatch)
            const ggml_metal_moe_w64_tier tier = ggml_metal_op_mul_mat_id_w64_tier(node);
            if (tier == GGML_METAL_MOE_W64_T0_MV) {
                return p;
            }
            if (resolve_bucket(node, tier, p.ppl[0], p.tile_m[0], p.grid_x[0], p.tptg0[0], p.tptg1[0])) {
                p.n_tiers    = 1;
                p.tier[0]    = tier;
                p.map_cap[0] = ggml_metal_op_mul_mat_id_max_blocks(p_ne02, p_ne20, p_ne21, p.tile_m[0]);
            }
            return p;
        };

        const moe_w64_plan plan = make_plan(op);

        if (plan.n_tiers > 0) {
            const int64_t T = (int64_t) ne20 * (int64_t) ne21;
            const int32_t emit_tail = (op->src[2]->op != GGML_OP_TOSH_DMOE_PUBLISH) ? 1 : 0;

            const size_t sorted_bytes = GGML_PAD((size_t) T * sizeof(int32_t), 16);
            const size_t off_bytes    = GGML_PAD((size_t) (ne02_run + 2) * sizeof(uint32_t), 16);
            const int32_t n_wg        = T > 4096 ? (int32_t) ((T + 2047) / 2048) : 0;
            const size_t bcnt_bytes   = n_wg > 0 ? GGML_PAD((size_t) n_wg * (size_t) (ne02_run + 1) * sizeof(uint32_t), 16) : 0;

            const size_t map0_u32  = GGML_PAD((size_t) (4 + 2 * plan.map_cap[0]), 4);
            const size_t map1_u32  = plan.tile_m[1] > 0 ? GGML_PAD((size_t) (4 + 2 * plan.map_cap[1]), 4) : 0;
            const size_t map2_u32  = plan.tile_m[2] > 0 ? GGML_PAD((size_t) (4 + 2 * plan.map_cap[2]), 4) : 0;
            const size_t ind_u32   = 48;
            const size_t map_bytes = (map0_u32 + map1_u32 + map2_u32 + ind_u32) * sizeof(uint32_t);
            const size_t scr_size  = sorted_bytes + off_bytes + std::max(bcnt_bytes, map_bytes);

            GGML_ASSERT(scr_size <= ggml_metal_op_mul_mat_id_extra_scratch(op, props_dev->simd_width));

            ggml_metal_buffer_id my_sorted = bid_dst;
            my_sorted.offs += ggml_nbytes(op);

            ggml_metal_buffer_id my_off = my_sorted;
            my_off.offs += sorted_bytes;

            ggml_metal_buffer_id my_bcnt_map = my_off;
            my_bcnt_map.offs += off_bytes;

            static const bool cache_disable    = TOSH_ENV("TOSH_MOE_CACHE_DISABLE")    != nullptr;
            static const bool indirect_disable = TOSH_ENV("TOSH_C12_DISABLE")          != nullptr ||
                                                 TOSH_ENV("TOSH_MOE_INDIRECT_DISABLE") != nullptr;

            const size_t ids_span = std::max<size_t>(
                ggml_nbytes(op->src[2]),
                ne21 > 0 ? (size_t) (ne21 - 1) * nb21 + (size_t) ne20 * sizeof(int32_t) : 0);

            const size_t dst_bytes = ggml_nbytes(op);
            const bool dst_hits_cache =
                ctx->moe_cache.valid &&
                ggml_metal_op_moe_cache_range_hits(ctx, bid_dst.metal, bid_dst.offs, bid_dst.offs + dst_bytes);

            const bool cache_key_match =
                !cache_disable &&
                !dst_hits_cache &&
                ctx->moe_cache.valid &&
                ctx->moe_cache.ids_metal == bid_src2.metal &&
                ctx->moe_cache.ids_offs  == bid_src2.offs &&
                ctx->moe_cache.ne02      == ne02_run &&
                ctx->moe_cache.ne20      == ne20 &&
                ctx->moe_cache.ne21      == ne21 &&
                ctx->moe_cache.nb21      == nb21 &&
                ctx->moe_cache.emit_tail == emit_tail;

            ggml_metal_buffer_id bid_sorted = my_sorted;
            ggml_metal_buffer_id bid_map[3] = {
                my_bcnt_map,
                { my_bcnt_map.metal, my_bcnt_map.offs + map0_u32 * sizeof(uint32_t) },
                { my_bcnt_map.metal, my_bcnt_map.offs + (map0_u32 + map1_u32) * sizeof(uint32_t) },
            };
            ggml_metal_buffer_id bid_ind_base = {
                my_bcnt_map.metal,
                my_bcnt_map.offs + (map0_u32 + map1_u32 + map2_u32) * sizeof(uint32_t)
            };
            uint32_t active_grid_x[12] = {};

            auto collect_lookahead_grid_x = [&](uint32_t (&gx_out)[12]) {
                memset(gx_out, 0, sizeof(gx_out));
                auto add_gx = [&](int b, uint32_t gx) {
                    if (gx == 0) {
                        return;
                    }
                    for (int s = 0; s < 4; ++s) {
                        if (gx_out[4 * b + s] == gx) {
                            return;
                        }
                        if (gx_out[4 * b + s] == 0) {
                            gx_out[4 * b + s] = gx;
                            return;
                        }
                    }
                };
                for (int b = 0; b < plan.n_tiers; ++b) {
                    add_gx(b, plan.grid_x[b]);
                }
                const int look_hi = std::min(ctx->n_nodes(), idx + 16);
                for (int j = idx + 1; j < look_hi; ++j) {
                    const ggml_tensor * nj = ctx->node(j);
                    if (ggml_is_empty(nj) || (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                        continue;
                    }
                    // stop lookahead if an intervening compute op mutates src2 (ids)
                    if (nj->op != GGML_OP_NONE && nj->op != GGML_OP_RESHAPE && nj->op != GGML_OP_VIEW &&
                        nj->op != GGML_OP_TRANSPOSE && nj->op != GGML_OP_PERMUTE && nj->buffer != nullptr &&
                        !ggml_backend_buffer_is_host(nj->buffer)) {
                        const ggml_metal_buffer_id bid_nj = ggml_metal_get_buffer_id(nj);
                        if (ggml_metal_range_overlaps(bid_nj.metal, bid_nj.offs, bid_nj.offs + ggml_nbytes(nj),
                                                      bid_src2.metal, bid_src2.offs, bid_src2.offs + ids_span)) {
                            break;
                        }
                    }
                    if (nj->op != GGML_OP_MUL_MAT_ID || !nj->src[0] || !nj->src[1] || !nj->src[2] ||
                        ggml_is_empty(nj->src[0]) || ggml_is_empty(nj->src[1]) ||
                        nj->src[0]->ne[2] != ne02_run) {
                        continue;
                    }
                    bool same_ids = (nj->src[2] == op->src[2]);
                    if (!same_ids && nj->src[2]->ne[0] == ne20 && nj->src[2]->ne[1] == ne21 &&
                        nj->src[2]->nb[1] == nb21 &&
                        ((nj->src[2]->op != GGML_OP_TOSH_DMOE_PUBLISH) ? 1 : 0) == emit_tail &&
                        nj->src[2]->buffer != nullptr && !ggml_backend_buffer_is_host(nj->src[2]->buffer)) {
                        const ggml_metal_buffer_id bid_nj2 = ggml_metal_get_buffer_id(nj->src[2]);
                        same_ids = (bid_nj2.metal == bid_src2.metal && bid_nj2.offs == bid_src2.offs);
                    }
                    if (!same_ids) {
                        continue;
                    }
                    const moe_w64_plan pj = make_plan(nj);
                    if (pj.n_tiers == plan.n_tiers &&
                        pj.tile_m[0] == plan.tile_m[0] && pj.tile_m[1] == plan.tile_m[1] && pj.tile_m[2] == plan.tile_m[2] &&
                        pj.cut[0] == plan.cut[0] && pj.cut[1] == plan.cut[1]) {
                        for (int b = 0; b < plan.n_tiers; ++b) {
                            add_gx(b, pj.grid_x[b]);
                        }
                    }
                }
            };

            auto & mc = ctx->moe_cache;
            const bool policy_match =
                mc.tile_m[0] == plan.tile_m[0] &&
                mc.tile_m[1] == plan.tile_m[1] &&
                mc.tile_m[2] == plan.tile_m[2] &&
                mc.cut[0]    == plan.cut[0] &&
                mc.cut[1]    == plan.cut[1];

            const bool map_disjoint_core =
                !ggml_metal_range_overlaps(my_bcnt_map.metal, my_bcnt_map.offs, my_bcnt_map.offs + map_bytes,
                                           mc.ids_metal, mc.ids_offs, mc.ids_offs + mc.ids_size) &&
                !ggml_metal_range_overlaps(my_bcnt_map.metal, my_bcnt_map.offs, my_bcnt_map.offs + map_bytes,
                                           mc.scr_metal, mc.sorted_offs, mc.sorted_offs + mc.sorted_size) &&
                !ggml_metal_range_overlaps(my_bcnt_map.metal, my_bcnt_map.offs, my_bcnt_map.offs + map_bytes,
                                           mc.scr_metal, mc.off_offs, mc.off_offs + mc.off_size);

            if (cache_key_match && mc.map_valid && policy_match) {
                // full cross-op hit: reuse sorted, all bucket blockmaps, and indirect dispatch table
                if (ctx->debug_graph > 1) {
                    GGML_LOG_DEBUG("%s: moe_cache full hit (tm=%d,%d,%d cut=%d,%d)\n",
                        __func__, plan.tile_m[0], plan.tile_m[1], plan.tile_m[2], plan.cut[0], plan.cut[1]);
                }
                bid_sorted = { mc.scr_metal, mc.sorted_offs };
                for (int b = 0; b < 3; ++b) {
                    bid_map[b] = { mc.scr_metal, mc.map_bucket_offs[b] };
                }
                bid_ind_base = { mc.scr_metal, mc.ind_offs };
                memcpy(active_grid_x, mc.ind_grid_x, sizeof(active_grid_x));
                mc.read_in_flight = ctx->use_concurrency;
            } else if (cache_key_match && map_disjoint_core) {
                // partial hit: reuse sorted + off, emit only single-WG blockmap for new policy
                if (ctx->debug_graph > 1) {
                    GGML_LOG_DEBUG("%s: moe_cache partial hit (tm=%d,%d,%d -> %d,%d,%d)\n",
                        __func__, mc.tile_m[0], mc.tile_m[1], mc.tile_m[2],
                        plan.tile_m[0], plan.tile_m[1], plan.tile_m[2]);
                }
                bid_sorted = { mc.scr_metal, mc.sorted_offs };
                ggml_metal_buffer_id cached_off = { mc.scr_metal, mc.off_offs };

                const bool map_overlaps_cached =
                    mc.map_valid &&
                    ggml_metal_range_overlaps(my_bcnt_map.metal, my_bcnt_map.offs, my_bcnt_map.offs + map_bytes,
                                              mc.scr_metal, mc.map_offs, mc.map_offs + mc.map_size);
                if (map_overlaps_cached) {
                    if (mc.read_in_flight) {
                        ggml_metal_op_concurrency_reset(ctx);
                    }
                    mc.map_valid = false;
                }

                collect_lookahead_grid_x(active_grid_x);
                ggml_metal_kargs_moe_scatter sargs = {
                    /*.ne           =*/ ne02_run,
                    /*.ne20         =*/ ne20,
                    /*.ne21         =*/ ne21,
                    /*.nb21         =*/ nb21,
                    /*.tile_m       =*/ plan.tile_m[0],
                    /*.n_wg         =*/ 1,
                    /*.emit_tail    =*/ emit_tail,
                    /*.tile_m1      =*/ plan.tile_m[1],
                    /*.tile_m2      =*/ plan.tile_m[2],
                    /*.cut0         =*/ plan.cut[0],
                    /*.cut1         =*/ plan.cut[1],
                    /*.map1_u32_off =*/ (uint32_t) map0_u32,
                    /*.map2_u32_off =*/ (uint32_t) (map0_u32 + map1_u32),
                    /*.ind_u32_off  =*/ (uint32_t) (map0_u32 + map1_u32 + map2_u32),
                    /*.grid_x       =*/ {},
                };
                memcpy(sargs.grid_x, active_grid_x, sizeof(active_grid_x));

                auto p_bmap = ggml_metal_library_get_pipeline_moe_scatter(lib, "blockmap");
                ggml_metal_encoder_set_pipeline(enc, p_bmap);
                ggml_metal_encoder_set_bytes   (enc, &sargs, sizeof(sargs), 0);
                ggml_metal_encoder_set_buffer  (enc, cached_off,  1);
                ggml_metal_encoder_set_buffer  (enc, my_bcnt_map, 2);
                ggml_metal_encoder_set_threadgroup_memory_size(enc, p_bmap.smem, 0);
                ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, 256, 1, 1);

                ggml_metal_op_concurrency_reset(ctx);
                if (!mc.map_valid &&
                    my_bcnt_map.metal == mc.scr_metal &&
                    my_bcnt_map.offs >= mc.scr_offs &&
                    my_bcnt_map.offs + map_bytes <= mc.scr_offs + mc.scr_size) {
                    mc.map_offs = my_bcnt_map.offs;
                    mc.map_size = map_bytes;
                    for (int b = 0; b < 3; ++b) {
                        mc.tile_m[b] = plan.tile_m[b];
                        mc.map_bucket_offs[b] = bid_map[b].offs;
                    }
                    mc.cut[0] = plan.cut[0];
                    mc.cut[1] = plan.cut[1];
                    mc.ind_offs = bid_ind_base.offs;
                    memcpy(mc.ind_grid_x, active_grid_x, sizeof(active_grid_x));
                    mc.map_valid = true;
                }
                mc.read_in_flight = ctx->use_concurrency;
            } else {
                // cache miss: ensure any previous in-flight cache reader finishes if dst or scratch aliases
                if (ctx->debug_graph > 1) {
                    GGML_LOG_DEBUG("%s: moe_cache miss (valid=%d dst_hits=%d key_match=%d tm=%d,%d,%d)\n",
                        __func__, (int) mc.valid, (int) dst_hits_cache, (int) cache_key_match,
                        plan.tile_m[0], plan.tile_m[1], plan.tile_m[2]);
                }
                if (mc.valid &&
                    ggml_metal_op_moe_cache_range_hits(ctx, bid_dst.metal, bid_dst.offs, bid_dst.offs + dst_bytes + scr_size)) {
                    if (mc.read_in_flight) {
                        ggml_metal_op_concurrency_reset(ctx);
                    }
                    mc.valid = false;
                }

                collect_lookahead_grid_x(active_grid_x);
                ggml_metal_kargs_moe_scatter sargs = {
                    /*.ne           =*/ ne02_run,
                    /*.ne20         =*/ ne20,
                    /*.ne21         =*/ ne21,
                    /*.nb21         =*/ nb21,
                    /*.tile_m       =*/ plan.tile_m[0],
                    /*.n_wg         =*/ n_wg > 0 ? n_wg : 1,
                    /*.emit_tail    =*/ emit_tail,
                    /*.tile_m1      =*/ plan.tile_m[1],
                    /*.tile_m2      =*/ plan.tile_m[2],
                    /*.cut0         =*/ plan.cut[0],
                    /*.cut1         =*/ plan.cut[1],
                    /*.map1_u32_off =*/ (uint32_t) map0_u32,
                    /*.map2_u32_off =*/ (uint32_t) (map0_u32 + map1_u32),
                    /*.ind_u32_off  =*/ (uint32_t) (map0_u32 + map1_u32 + map2_u32),
                    /*.grid_x       =*/ {},
                };
                memcpy(sargs.grid_x, active_grid_x, sizeof(active_grid_x));

                if (n_wg == 0) {
                    auto p_1wg = ggml_metal_library_get_pipeline_moe_scatter(lib, "scatter_blockmap_1wg");
                    ggml_metal_encoder_set_pipeline(enc, p_1wg);
                    ggml_metal_encoder_set_bytes   (enc, &sargs, sizeof(sargs), 0);
                    ggml_metal_encoder_set_buffer  (enc, bid_src2,    1);
                    ggml_metal_encoder_set_buffer  (enc, my_sorted,   2);
                    ggml_metal_encoder_set_buffer  (enc, my_off,      3);
                    ggml_metal_encoder_set_buffer  (enc, my_bcnt_map, 4);
                    ggml_metal_encoder_set_threadgroup_memory_size(enc, p_1wg.smem, 0);
                    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, 256, 1, 1);

                    ggml_metal_op_concurrency_reset(ctx);
                } else {
                    auto p_hist  = ggml_metal_library_get_pipeline_moe_scatter(lib, "scatter_hist");
                    auto p_scan  = ggml_metal_library_get_pipeline_moe_scatter(lib, "scatter_scan");
                    auto p_place = ggml_metal_library_get_pipeline_moe_scatter(lib, "scatter_place");
                    auto p_bmap  = ggml_metal_library_get_pipeline_moe_scatter(lib, "blockmap");

                    ggml_metal_encoder_set_pipeline(enc, p_hist);
                    ggml_metal_encoder_set_bytes   (enc, &sargs, sizeof(sargs), 0);
                    ggml_metal_encoder_set_buffer  (enc, bid_src2,    1);
                    ggml_metal_encoder_set_buffer  (enc, my_bcnt_map, 2);
                    ggml_metal_encoder_set_threadgroup_memory_size(enc, p_hist.smem, 0);
                    ggml_metal_encoder_dispatch_threadgroups(enc, n_wg, 1, 1, 256, 1, 1);

                    ggml_metal_op_concurrency_reset(ctx);

                    ggml_metal_encoder_set_pipeline(enc, p_scan);
                    ggml_metal_encoder_set_bytes   (enc, &sargs, sizeof(sargs), 0);
                    ggml_metal_encoder_set_buffer  (enc, my_bcnt_map, 1);
                    ggml_metal_encoder_set_buffer  (enc, my_off,      2);
                    ggml_metal_encoder_set_threadgroup_memory_size(enc, p_scan.smem, 0);
                    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, 256, 1, 1);

                    ggml_metal_op_concurrency_reset(ctx);

                    ggml_metal_encoder_set_pipeline(enc, p_place);
                    ggml_metal_encoder_set_bytes   (enc, &sargs, sizeof(sargs), 0);
                    ggml_metal_encoder_set_buffer  (enc, bid_src2,    1);
                    ggml_metal_encoder_set_buffer  (enc, my_bcnt_map, 2);
                    ggml_metal_encoder_set_buffer  (enc, my_sorted,   3);
                    ggml_metal_encoder_set_threadgroup_memory_size(enc, p_place.smem, 0);
                    ggml_metal_encoder_dispatch_threadgroups(enc, n_wg, 1, 1, 256, 1, 1);

                    ggml_metal_op_concurrency_reset(ctx);

                    // bcnt is dead after place; blockmap aliases the same scratch region
                    ggml_metal_encoder_set_pipeline(enc, p_bmap);
                    ggml_metal_encoder_set_bytes   (enc, &sargs, sizeof(sargs), 0);
                    ggml_metal_encoder_set_buffer  (enc, my_off,      1);
                    ggml_metal_encoder_set_buffer  (enc, my_bcnt_map, 2);
                    ggml_metal_encoder_set_threadgroup_memory_size(enc, p_bmap.smem, 0);
                    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, 256, 1, 1);

                    ggml_metal_op_concurrency_reset(ctx);
                }

                if (!cache_disable) {
                    mc.valid          = true;
                    mc.map_valid      = true;
                    mc.read_in_flight = ctx->use_concurrency;
                    mc.ids_metal      = bid_src2.metal;
                    mc.ids_offs       = bid_src2.offs;
                    mc.ids_size       = ids_span;
                    mc.ne02           = ne02_run;
                    mc.ne20           = ne20;
                    mc.ne21           = ne21;
                    mc.nb21           = nb21;
                    mc.emit_tail      = emit_tail;
                    for (int b = 0; b < 3; ++b) {
                        mc.tile_m[b] = plan.tile_m[b];
                        mc.map_bucket_offs[b] = bid_map[b].offs;
                    }
                    mc.cut[0]         = plan.cut[0];
                    mc.cut[1]         = plan.cut[1];
                    mc.scr_metal      = my_sorted.metal;
                    mc.scr_offs       = my_sorted.offs;
                    mc.scr_size       = scr_size;
                    mc.sorted_offs    = my_sorted.offs;
                    mc.sorted_size    = sorted_bytes;
                    mc.off_offs       = my_off.offs;
                    mc.off_size       = off_bytes;
                    mc.map_offs       = my_bcnt_map.offs;
                    mc.map_size       = map_bytes;
                    mc.ind_offs       = bid_ind_base.offs;
                    memcpy(mc.ind_grid_x, active_grid_x, sizeof(active_grid_x));
                }
            }

            // dispatch all disjoint buckets back-to-back without inter-bucket barriers
            for (int b = 0; b < plan.n_tiers; ++b) {
                const ggml_metal_moe_w64_tier bt = plan.tier[b];
                const auto & ppl = plan.ppl[b];

                if (bt == GGML_METAL_MOE_W64_T0_MV) {
                    ggml_metal_kargs_mul_mv_id mv_args = {
                        /*.nei0 =*/ ne20,
                        /*.nei1 =*/ ne21,
                        /*.nbi1 =*/ nb21,
                        /*.ne00 =*/ ne00,
                        /*.ne01 =*/ ne01,
                        /*.ne02 =*/ ne02_run,
                        /*.nb00 =*/ nb00,
                        /*.nb01 =*/ nb01,
                        /*.nb02 =*/ nb02,
                        /*.ne10 =*/ ne10,
                        /*.ne11 =*/ ne11,
                        /*.ne12 =*/ ne12,
                        /*.ne13 =*/ ne13,
                        /*.nb10 =*/ nb10,
                        /*.nb11 =*/ nb11,
                        /*.nb12 =*/ nb12,
                        /*.ne0  =*/ ne0,
                        /*.ne1  =*/ ne1,
                        /*.nb1  =*/ nb1,
                        /*.nr0  =*/ ppl.nr0,
                    };

                    ggml_metal_encoder_set_pipeline(enc, ppl);
                    ggml_metal_encoder_set_bytes   (enc, &mv_args, sizeof(mv_args), 0);
                    ggml_metal_encoder_set_buffer  (enc, bid_src0,   1);
                    ggml_metal_encoder_set_buffer  (enc, bid_src1,   2);
                    ggml_metal_encoder_set_buffer  (enc, bid_dst,    3);
                    ggml_metal_encoder_set_buffer  (enc, bid_sorted, 4);
                    ggml_metal_encoder_set_buffer  (enc, bid_map[b], 5);
                    ggml_metal_encoder_set_threadgroup_memory_size(enc, ppl.smem, 0);
                } else if (bt == GGML_METAL_MOE_W64_T1_FM4) {
                    ggml_metal_kargs_moe_t1 t1_args = {
                        /*.ne00 =*/ ne00,
                        /*.ne01 =*/ ne01,
                        /*.ne02 =*/ ne02_run,
                        /*.nb00 =*/ nb00,
                        /*.nb01 =*/ nb01,
                        /*.nb02 =*/ nb02,
                        /*.ne11 =*/ ne11,
                        /*.nb11 =*/ nb11,
                        /*.nb12 =*/ nb12,
                        /*.ne20 =*/ ne20,
                        /*.ne0  =*/ ne0,
                        /*.ne1  =*/ ne1,
                    };

                    ggml_metal_encoder_set_pipeline(enc, ppl);
                    ggml_metal_encoder_set_bytes   (enc, &t1_args, sizeof(t1_args), 0);
                    ggml_metal_encoder_set_buffer  (enc, bid_src0,   1);
                    ggml_metal_encoder_set_buffer  (enc, bid_src1,   2);
                    ggml_metal_encoder_set_buffer  (enc, bid_map[b], 3);
                    ggml_metal_encoder_set_buffer  (enc, bid_sorted, 4);
                    ggml_metal_encoder_set_buffer  (enc, bid_dst,    5);
                    if (ppl.smem > 0) {
                        ggml_metal_encoder_set_threadgroup_memory_size(enc, ppl.smem, 0);
                    }
                } else {
                    ggml_metal_kargs_mul_mm_id mm_args = {
                        /*.ne00  =*/ ne00,
                        /*.ne02  =*/ ne02_run,
                        /*.nb01  =*/ nb01,
                        /*.nb02  =*/ nb02,
                        /*.nb03  =*/ nb03,
                        /*.ne11  =*/ ne11,
                        /*.nb10  =*/ nb10,
                        /*.nb11  =*/ nb11,
                        /*.nb12  =*/ nb12,
                        /*.nb13  =*/ nb13,
                        /*.ne20  =*/ ne20,
                        /*.ne21  =*/ ne21,
                        /*.ne0   =*/ ne0,
                        /*.ne1   =*/ ne1,
                        /*.r2    =*/ r2,
                        /*.r3    =*/ r3,
                    };

                    ggml_metal_encoder_set_pipeline(enc, ppl);
                    ggml_metal_encoder_set_bytes   (enc, &mm_args, sizeof(mm_args), 0);
                    ggml_metal_encoder_set_buffer  (enc, bid_src0,   1);
                    ggml_metal_encoder_set_buffer  (enc, bid_src1,   2);
                    ggml_metal_encoder_set_buffer  (enc, bid_map[b], 3);
                    ggml_metal_encoder_set_buffer  (enc, bid_sorted, 4);
                    ggml_metal_encoder_set_buffer  (enc, bid_dst,    5);
                    ggml_metal_encoder_set_buffer  (enc, bid_sorted, 6);
                    ggml_metal_encoder_set_threadgroup_memory_size(enc, ppl.smem, 0);
                }

                int ind_slot = -1;
                if (!indirect_disable) {
                    for (int s = 0; s < 4; ++s) {
                        if (active_grid_x[4 * b + s] == plan.grid_x[b]) {
                            ind_slot = s;
                            break;
                        }
                    }
                }

                if (ind_slot >= 0) {
                    ggml_metal_buffer_id bid_ind = {
                        bid_ind_base.metal,
                        bid_ind_base.offs + (size_t) (4 * (4 * b + ind_slot)) * sizeof(uint32_t)
                    };
                    ggml_metal_encoder_dispatch_threadgroups_indirect(enc, bid_ind, plan.tptg0[b], plan.tptg1[b], 1);
                } else {
                    ggml_metal_encoder_dispatch_threadgroups(enc, (int) plan.grid_x[b], (int) plan.map_cap[b], 1, plan.tptg0[b], plan.tptg1[b], 1);
                }
            }

            return 1;
        }
    }

    if (ctx->moe_cache.valid && ggml_metal_op_moe_cache_tensor_hits(ctx, op)) {
        if (ctx->moe_cache.read_in_flight) {
            ggml_metal_op_concurrency_reset(ctx);
        }
        ctx->moe_cache.valid = false;
    }

    const bool use_mm_id = !use_w64_compact &&
        ggml_metal_op_mul_mat_id_use_mm(op, props_dev->has_simdgroup_mm || (props_dev->use_mm_manual && mm_id_manual_ok));

    // the tile path maps ids without the -1 a mixed expert layer publishes
    // (map0 matches ids as 16-bit expert numbers, so the -1 of a wide publish selects nothing)
    GGML_ASSERT(!(use_mm_id && op->src[2]->op == GGML_OP_TOSH_DMOE_PUBLISH && ggml_get_op_params_i32(op->src[2], 1) == 0));

    if (use_mm_id) {
        // some Metal matrix data types require aligned pointers
        // ref: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf (Table 2.5)
        //switch (op->src[0]->type) {
        //    case GGML_TYPE_F32:  GGML_ASSERT(nb01 % 16 == 0); break;
        //    case GGML_TYPE_F16:  GGML_ASSERT(nb01 % 8  == 0); break;
        //    case GGML_TYPE_BF16: GGML_ASSERT(nb01 % 8  == 0); break;
        //    default: break;
        //}

        // extra buffers for intermediate id mapping
        ggml_metal_buffer_id bid_tpe = bid_dst;
        bid_tpe.offs += ggml_nbytes(op);

        ggml_metal_buffer_id bid_ids = bid_tpe;
        bid_ids.offs += ggml_metal_op_mul_mat_id_extra_tpe(op);


        {
            ggml_metal_kargs_mul_mm_id_map0 args = {
                ne02_run,
                ne10,
                ne11, // n_expert_used (bcast)
                nb11,
                nb12,
                ne21, // n_tokens
                ne20, // n_expert_used
                nb21,
            };

            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_map0(lib, ne02_run, ne20);

            const size_t smem = pipeline.smem;

            GGML_ASSERT(ne02_run <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

            GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_tpe,  2);
            ggml_metal_encoder_set_buffer  (enc, bid_ids,  3);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, ne02_run, 1, 1);
        }

        // rows with a -1 id belong to no expert and must read as zero; a DMoE publish skips them on purpose
        if (op->src[2]->op != GGML_OP_TOSH_DMOE_PUBLISH) {
            ggml_metal_kargs_mul_mm_id_zero args = {
                /*.ne0  =*/ ne0,
                /*.nb1  =*/ nb1,
                /*.nb2  =*/ nb2,
                /*.nb21 =*/ nb21,
            };

            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_zero(lib);

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

            ggml_metal_encoder_dispatch_threadgroups(enc, ne20, ne21, 1, 32, 1, 1);
        }

        ggml_metal_op_concurrency_reset(ctx);


        {
            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id(lib, op);

            ggml_metal_kargs_mul_mm_id args = {
                /*.ne00  =*/ ne00,
                /*.ne02  =*/ ne02_run,
                /*.nb01  =*/ nb01,
                /*.nb02  =*/ nb02,
                /*.nb03  =*/ nb03,
                /*.ne11  =*/ ne11, // n_expert_used (bcast)
                /*.nb10  =*/ nb10,
                /*.nb11  =*/ nb11,
                /*.nb12  =*/ nb12,
                /*.nb13  =*/ nb13,
                /*.ne20  =*/ ne20, // n_expert_used
                /*.ne21  =*/ ne21, // n_tokens
                /*.ne0   =*/ ne0,
                /*.ne1   =*/ ne1,
                /*.r2    =*/ r2,
                /*.r3    =*/ r3,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_tpe,  3);
            ggml_metal_encoder_set_buffer  (enc, bid_ids,  4);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  5);
            ggml_metal_encoder_set_buffer  (enc, bid_ids,  6);

            const size_t smem = pipeline.smem;

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            const int nr1 = pipeline.nr1;

            int ntg0 = (ne21 + nr1 - 1)/nr1;

            // a 64-lane card hands consecutive threadgroups to its four shader engines in turn,
            // and only the first token tile of an expert has work while the experts stay narrower
            // than the tile, so the working threadgroups sit one every ntg0. An even ntg0 parks
            // them on half the engines and a multiple of four on a single one (measured 1.8x and
            // 3.4x). One inert tile restores the spread; it returns before reading anything.
            if (props_dev->simd_width == 64 && ntg0 % 2 == 0 &&
                TOSH_ENV("TOSH_MMID_ODD_GRID_DISABLE") == nullptr) {
                ntg0 += 1;
            }

            // on 32 lanes these tile counts leave part of the card idle, and one or two more inert
            // tiles avoid them; like the tile above they return before reading anything
            if (props_dev->simd_width == 32 && TOSH_ENV("TOSH_MMID_RDNA2_GRID_DISABLE") == nullptr) {
                if (ntg0 == 3 || ntg0 == 5) {
                    ntg0 += 1;
                } else if (ntg0 == 9 || ntg0 == 10) {
                    ntg0 = 11;
                }
            }

            ggml_metal_encoder_dispatch_threadgroups(enc, ntg0, (ne01 + 63)/64, ne02_run, 128, 1, 1);
        }
    } else {
        auto pipeline = ggml_metal_library_get_pipeline_mul_mv_id(lib, op);

        const int nr0 = pipeline.nr0;
        const int nr1 = pipeline.nr1;
        const int nsg = pipeline.nsg;

        const size_t smem = pipeline.smem;

        ggml_metal_kargs_mul_mv_id args = {
            /*.nei0 =*/ ne20,
            /*.nei1 =*/ ne21,
            /*.nbi1 =*/ nb21,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02_run,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.ne10 =*/ ne10,
            /*.ne11 =*/ ne11,
            /*.ne12 =*/ ne12,
            /*.ne13 =*/ ne13,
            /*.nb10 =*/ nb10,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.nb1  =*/ nb1,
            /*.nr0  =*/ nr0,
        };

        if (ggml_is_quantized(op->src[0]->type)) {
            GGML_ASSERT(ne00 >= nsg*nr0);
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer(enc, bid_src1, 2);
        ggml_metal_encoder_set_buffer(enc, bid_dst,  3);
        ggml_metal_encoder_set_buffer(enc, bid_src2, 4);
        ggml_metal_encoder_set_buffer(enc, bid_src2, 5);

        const int64_t _ne1 = 1;
        const int64_t ne123 = ne20*ne21;

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        // wave64 decode: run the MoE mat-vec on a full 64-wide simdgroup (matches the
        // kernel's FC_mul_mv_nw); 32 for wave32 and the CPU-bound types.
        int id_nth = 32;
        if (props_dev->wave64_decode &&
            (op->src[0]->type == GGML_TYPE_F16 ||
             op->src[0]->type == GGML_TYPE_F32 ||
             op->src[0]->type == GGML_TYPE_BF16 ||
             op->src[0]->type == GGML_TYPE_Q8_0 ||
             op->src[0]->type == GGML_TYPE_Q4_K ||
             op->src[0]->type == GGML_TYPE_Q5_K ||
             op->src[0]->type == GGML_TYPE_Q6_K ||
             op->src[0]->type == GGML_TYPE_Q2_K ||
             op->src[0]->type == GGML_TYPE_Q3_K ||
             op->src[0]->type == GGML_TYPE_MXFP4 ||
             op->src[0]->type == GGML_TYPE_NVFP4 ||
             op->src[0]->type == GGML_TYPE_IQ2_XXS ||
             op->src[0]->type == GGML_TYPE_IQ2_XS ||
             op->src[0]->type == GGML_TYPE_IQ3_XXS ||
             op->src[0]->type == GGML_TYPE_IQ3_S ||
             op->src[0]->type == GGML_TYPE_IQ2_S ||
             op->src[0]->type == GGML_TYPE_IQ1_S ||
             op->src[0]->type == GGML_TYPE_IQ1_M ||
             op->src[0]->type == GGML_TYPE_IQ4_NL ||
             op->src[0]->type == GGML_TYPE_IQ4_XS ||
             op->src[0]->type == GGML_TYPE_Q4_0 ||
             op->src[0]->type == GGML_TYPE_Q4_1 ||
             op->src[0]->type == GGML_TYPE_Q5_0 ||
             op->src[0]->type == GGML_TYPE_Q5_1 ||
             op->src[0]->type == GGML_TYPE_Q1_0 ||
             op->src[0]->type == GGML_TYPE_Q2_0 ||
             op->src[0]->type == GGML_TYPE_PQ2_0 ||
             op->src[0]->type == GGML_TYPE_PTQ1_0)) {
            id_nth = props_dev->simd_width;
        }

        if (op->src[0]->type == GGML_TYPE_F32 ||
            op->src[0]->type == GGML_TYPE_F16 ||
            op->src[0]->type == GGML_TYPE_BF16 ||
            op->src[0]->type == GGML_TYPE_Q8_0 ||
            op->src[0]->type == GGML_TYPE_F8_E4M3) {
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nr0 - 1)/(nr0), (_ne1 + nr1 - 1)/nr1, ne123, id_nth, nsg, 1);
        } else {
            int ntg0 = (ne01 + nr0*nsg - 1)/(nr0*nsg);
            if (pipeline.ntg > 0) {
                const int cap = std::max(1, (int) ((pipeline.ntg + ne123 - 1) / ne123));
                ntg0 = std::min(ntg0, cap);
            }
            ggml_metal_encoder_dispatch_threadgroups(enc, ntg0, (_ne1 + nr1 - 1)/nr1, ne123, id_nth, nsg, 1);
        }
    }

    return 1;
}

#ifdef TOSH_ENABLE_DYNAMIC_MOE
// TOSH_DMOE_MASK forces router positions to the host for the correctness matrix:
// all | alt | half | random
static int32_t tosh_dmoe_test_mask() {
    static const int32_t mask = []() {
        const char * s = getenv("TOSH_DMOE_MASK");
        if (s == nullptr) return 0;
        if (strcmp(s, "all")    == 0) return 1;
        if (strcmp(s, "alt")    == 0) return 2;
        if (strcmp(s, "half")   == 0) return 3;
        if (strcmp(s, "random") == 0) return 4;
        return 0;
    }();
    return mask;
}

struct tosh_dmoe_wide_args {
    int32_t  n_embd;
    int32_t  n_used;
    int32_t  n_tokens;
    int32_t  n_expert;
    int32_t  rows;
    int32_t  max_host;
    int32_t  tail;
    int32_t  pad;
    uint32_t off_ids;
    uint32_t off_rmp;
    uint32_t off_map;
    uint32_t off_out;
    uint64_t nb_cur1;
    uint64_t nb_ids1;
};

static tosh_dmoe_wide_args tosh_dmoe_wide_args_of(const ggml_tensor * ids, int n_embd, int n_expert, int rows, uint64_t nb_cur1) {
    const int n_used = ids->ne[0], n_tok = ids->ne[1];
    return {
        n_embd, n_used, n_tok, n_expert, rows, TOSH_DMOE_WIDE_MAX_ROWS, 0, 0,
        (uint32_t) tosh_dmoe_wide_off_ids(n_tok, n_embd, n_used),
        (uint32_t) tosh_dmoe_wide_off_rmp(n_tok, n_embd, n_used),
        (uint32_t) tosh_dmoe_wide_off_map(n_tok, n_embd, n_used),
        (uint32_t) tosh_dmoe_wide_off_out(n_tok, n_embd, n_used),
        nb_cur1, ids->nb[1],
    };
}

static int ggml_metal_op_tosh_dmoe_publish_wide(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    const ggml_tensor * cur = op->src[0];
    const ggml_tensor * ids = op->src[1];
    const ggml_tensor * res = op->src[2];

    const int il       = ggml_get_op_params_i32(op, 0);
    const int n_embd   = cur->ne[0];
    const int n_used   = ids->ne[0];
    const int n_tokens = ids->ne[1];
    const int n_expert = res->ne[0];

    GGML_ASSERT(il >= 0 && il < TOSH_DMOE_MAX_LAYERS);
    GGML_ASSERT(n_tokens <= TOSH_DMOE_WIDE_MAX_TOKENS && n_embd % 4 == 0 && n_expert <= 1024);
    GGML_ASSERT(ggml_is_contiguous(op));

    void * ev = ggml_metal_device_dmoe_event(ctx->dev);
    ggml_metal_buffer_id bid_stage = ggml_metal_device_dmoe_wide_stage(ctx->dev, tosh_dmoe_wide_bytes(n_embd, n_used));

    uint64_t value;
    memcpy(&value, &op->op_params[2], sizeof(value));

    tosh_dmoe_wide_args args = tosh_dmoe_wide_args_of(ids, n_embd, n_expert, ggml_get_op_params_i32(op, 1), cur->nb[1]);
    args.tail = ggml_get_op_params_i32(op, 5);
    if (const int live = tosh_dmoe_rare_rows_live(); live > 0) {
        args.rows = live;
    }

    ggml_metal_buffer_id bid_res = ggml_metal_device_dmoe_tables(ctx->dev);
    if (bid_res.metal != nullptr) {
        bid_res.offs = ((size_t) ggml_get_op_params_i32(op, 4)*TOSH_DMOE_MAX_LAYERS + il)*res->ne[0]*sizeof(int32_t);
    } else {
        bid_res = ggml_metal_get_buffer_id(res);
    }

    ggml_metal_encoder_t enc = ctx->enc;

    auto p_act = ggml_metal_library_compile_pipeline(ctx->lib, "tosh_dmoe_publish_wide_act", "tosh_dmoe_publish_wide_act", nullptr);
    ggml_metal_encoder_set_pipeline(enc, p_act);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cur), 1);
    ggml_metal_encoder_set_buffer  (enc, bid_stage, 2);
    ggml_metal_encoder_dispatch_threadgroups(enc, n_tokens, 1, 1, 256, 1, 1);

    auto p_ids = ggml_metal_library_compile_pipeline(ctx->lib, "tosh_dmoe_publish_wide_ids", "tosh_dmoe_publish_wide_ids", nullptr);
    ggml_metal_encoder_set_pipeline(enc, p_ids);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ids), 1);
    ggml_metal_encoder_set_buffer  (enc, bid_res, 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 3);
    ggml_metal_encoder_set_buffer  (enc, bid_stage, 4);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, (size_t) (n_expert + 1)*sizeof(uint32_t), 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, 1024, 1, 1);

    ggml_metal_encoder_event(enc, ctx->cmd_buf, ev, value, true);
    ggml_metal_op_concurrency_reset(ctx);

    return 1;
}

static int ggml_metal_op_tosh_dmoe_join_wide(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    const ggml_tensor * gpu = op->src[0];
    const ggml_tensor * ids = op->src[1];

    const int n_embd   = gpu->ne[0];
    const int n_used   = gpu->ne[1];
    const int n_tokens = gpu->ne[2];

    void * ev = ggml_metal_device_dmoe_event(ctx->dev);
    ggml_metal_buffer_id bid_stage = ggml_metal_device_dmoe_wide_stage(ctx->dev, tosh_dmoe_wide_bytes(n_embd, n_used));

    uint64_t value;
    memcpy(&value, &ids->op_params[2], sizeof(value));

    ggml_metal_encoder_event(ctx->enc, ctx->cmd_buf, ggml_metal_device_dmoe_reach_event(ctx->dev), value, true);
    ggml_metal_encoder_event(ctx->enc, ctx->cmd_buf, ev, value + 1, false);
    ggml_metal_op_concurrency_reset(ctx);

    tosh_dmoe_wide_args args = tosh_dmoe_wide_args_of(ids, n_embd, ids->src[2]->ne[0], 0, 0);

    auto pipeline = ggml_metal_library_compile_pipeline(ctx->lib, "tosh_dmoe_join_wide", "tosh_dmoe_join_wide", nullptr);

    ggml_metal_encoder_t enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_stage, 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 2);
    ggml_metal_encoder_dispatch_threadgroups(enc, n_used*n_tokens, 1, 1, 128, 1, 1);
    ggml_metal_op_concurrency_reset(ctx);

    return 1;
}

int ggml_metal_op_tosh_dmoe_publish(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (ggml_get_op_params_i32(op, 1) > 0) {
        return ggml_metal_op_tosh_dmoe_publish_wide(ctx, idx);
    }

    const ggml_tensor * cur = op->src[0];
    const ggml_tensor * ids = op->src[1];
    const ggml_tensor * res = op->src[2];

    const int il       = ggml_get_op_params_i32(op, 0);
    const int n_embd   = cur->ne[0];
    const int n_used   = ids->ne[0];
    const int n_tokens = ids->ne[1];

    GGML_ASSERT(il >= 0 && il < TOSH_DMOE_MAX_LAYERS);
    GGML_ASSERT(n_tokens <= TOSH_DMOE_MAX_TOKENS && n_embd % 4 == 0 && n_used <= 256);
    GGML_ASSERT(ggml_is_contiguous(op));

    const size_t stride = tosh_dmoe_layer_stride(n_embd, n_used);

    void * ev = ggml_metal_device_dmoe_event(ctx->dev);
    ggml_metal_buffer_id bid_stage = ggml_metal_device_dmoe_stage(ctx->dev, stride);
    bid_stage.offs = (size_t) il*stride;

    uint64_t value;
    memcpy(&value, &op->op_params[2], sizeof(value));

    struct {
        int32_t  n_embd;
        int32_t  n_used;
        uint32_t off_ids;
        uint32_t off_slots;
        uint64_t nb_cur1;
        uint64_t nb_ids1;
        int32_t  il;
        int32_t  mask;
    } args = {
        n_embd,
        n_used,
        (uint32_t) tosh_dmoe_off_ids(n_embd, n_used),
        (uint32_t) tosh_dmoe_off_slots(n_embd, n_used),
        cur->nb[1],
        ids->nb[1],
        il,
        tosh_dmoe_test_mask(),
    };

    auto pipeline = ggml_metal_library_compile_pipeline(ctx->lib, "tosh_dmoe_publish", "tosh_dmoe_publish", nullptr);

    ggml_metal_encoder_t enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cur), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ids), 2);
    // a dynamic cache reads the table version this graph was submitted with
    ggml_metal_buffer_id bid_res = ggml_metal_device_dmoe_tables(ctx->dev);
    if (bid_res.metal != nullptr) {
        bid_res.offs = ((size_t) ggml_get_op_params_i32(op, 4)*TOSH_DMOE_MAX_LAYERS + il)*res->ne[0]*sizeof(int32_t);
    } else {
        bid_res = ggml_metal_get_buffer_id(res);
    }
    ggml_metal_encoder_set_buffer  (enc, bid_res, 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),  4);
    ggml_metal_encoder_set_buffer  (enc, bid_stage, 5);
    ggml_metal_encoder_dispatch_threadgroups(enc, n_tokens, 1, 1, 256, 1, 1);

    ggml_metal_encoder_event(enc, ctx->cmd_buf, ev, value, true);
    ggml_metal_op_concurrency_reset(ctx);

    return 1;
}

int ggml_metal_op_tosh_dmoe_join(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (ggml_get_op_params_i32(op, 1) == 1) {
        return ggml_metal_op_tosh_dmoe_join_wide(ctx, idx);
    }

    const ggml_tensor * gpu   = op->src[0];
    const ggml_tensor * slots = op->src[1];

    const int il       = ggml_get_op_params_i32(op, 0);
    const int n_embd   = gpu->ne[0];
    const int n_used   = gpu->ne[1];
    const int n_tokens = gpu->ne[2];

    const size_t stride = tosh_dmoe_layer_stride(n_embd, n_used);

    void * ev = ggml_metal_device_dmoe_event(ctx->dev);
    ggml_metal_buffer_id bid_stage = ggml_metal_device_dmoe_stage(ctx->dev, stride);
    bid_stage.offs = (size_t) il*stride;

    uint64_t value;
    memcpy(&value, &slots->op_params[2], sizeof(value));

    ggml_metal_encoder_event(ctx->enc, ctx->cmd_buf, ev, value + 1, false);
    ggml_metal_op_concurrency_reset(ctx);

    struct {
        int32_t  n_embd;
        int32_t  n_used;
        uint32_t off_out;
    } args = {
        n_embd,
        n_used,
        (uint32_t) tosh_dmoe_off_out(n_embd, n_used),
    };

    auto pipeline = ggml_metal_library_compile_pipeline(ctx->lib, "tosh_dmoe_join", "tosh_dmoe_join", nullptr);

    ggml_metal_encoder_t enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gpu),   1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(slots), 2);
    ggml_metal_encoder_set_buffer  (enc, bid_stage, 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),    4);
    ggml_metal_encoder_dispatch_threadgroups(enc, n_used*n_tokens, 1, 1, 128, 1, 1);

    return 1;
}

int ggml_metal_op_tosh_dmoe_observe(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    const ggml_tensor * ids = op->src[0];

    ggml_metal_buffer_id bid_ring = ggml_metal_device_dmoe_obs_ring(ctx->dev);
    tosh_dmoe_obs_record * rec = tosh_dmoe_obs_reserve(ggml_get_op_params_i32(op, 0), (int) ids->ne[0], (int) ids->ne[1]);
    if (bid_ring.metal == nullptr || rec == nullptr) {
        return 1;
    }
    bid_ring.offs = rec->offset;

    struct {
        int32_t  n_used;
        int32_t  n_tokens;
        uint64_t nb1;
    } args = { (int32_t) ids->ne[0], (int32_t) ids->ne[1], ids->nb[1] };

    auto pipeline = ggml_metal_library_compile_pipeline(ctx->lib, "tosh_dmoe_observe", "tosh_dmoe_observe", nullptr);

    ggml_metal_encoder_t enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ids), 1);
    ggml_metal_encoder_set_buffer  (enc, bid_ring, 2);
    ggml_metal_encoder_dispatch_threadgroups(enc, args.n_tokens, 1, 1, 32, 1, 1);

    return 1;
}
#endif
int ggml_metal_op_mul_mat_id(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    // wave64 nvfp4 decode: fold per-expert or per-tensor scale directly into the mat-vec kernel
    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);
    const ggml_tensor * scale = ggml_get_src_scale(op, 0);
    const bool nvfp4_tier0 = props_dev->simd_width == 64 && props_dev->use_mm_manual &&
        op->src[0]->ne[2] <= 1024 && TOSH_ENV("TOSH_W64_MMID_LEGACY") == nullptr
        ? (ggml_metal_op_mul_mat_id_w64_tier(op) == GGML_METAL_MOE_W64_T0_MV)
        : !ggml_metal_op_mul_mat_id_use_mm(op, props_dev->has_simdgroup_mm || props_dev->use_mm_manual);
    if (op->src[0]->type == GGML_TYPE_NVFP4 && op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        op->src[2] != nullptr && op->src[2]->type == GGML_TYPE_I32 && op->src[2]->nb[0] == sizeof(int32_t) &&
        op->src[0]->nb[0] == ggml_type_size(GGML_TYPE_NVFP4) && op->src[0]->nb[1] % op->src[0]->nb[0] == 0 &&
        op->src[1]->nb[0] == sizeof(float) && ggml_is_contiguous(op) &&
        ggml_get_src_scale(op, 1) == nullptr &&
        props_dev->simd_width == 64 && props_dev->wave64_decode &&
        TOSH_ENV("TOSH_MVID_W64_DISABLE") == nullptr &&
        nvfp4_tier0 &&
        scale != nullptr && scale->type == GGML_TYPE_F32 && scale->nb[0] == sizeof(float) &&
        scale->ne[1] == 1 && scale->ne[2] == 1 && scale->ne[3] == 1 &&
        (scale->ne[0] == 1 || scale->ne[0] == op->src[0]->ne[2])) {
        if (ctx->moe_cache.valid && ggml_metal_op_moe_cache_tensor_hits(ctx, op)) {
            if (ctx->moe_cache.read_in_flight) {
                ggml_metal_op_concurrency_reset(ctx);
            }
            ctx->moe_cache.valid = false;
        }
        const bool id_skip = op->src[2] != nullptr && op->src[2]->op == GGML_OP_TOSH_DMOE_PUBLISH;
        char kname[96];
        snprintf(kname, sizeof(kname), "kernel_mul_mv_id_nvfp4_f32_w64_s_sk=%d", id_skip ? 1 : 0);
        auto pipeline = ggml_metal_library_get_pipeline(ctx->lib, kname);
        if (!pipeline.pipeline) {
            ggml_metal_cv_t cv = ggml_metal_cv_init();
            ggml_metal_cv_set_int16(cv, 1,       FC_MUL_MV + 0);
            ggml_metal_cv_set_int16(cv, 64,      FC_MUL_MV + 5);
            ggml_metal_cv_set_bool (cv, id_skip, FC_MUL_MV + 9);
            pipeline = ggml_metal_library_compile_pipeline(ctx->lib, "kernel_mul_mv_id_nvfp4_f32_w64_s", kname, cv);
            ggml_metal_cv_free(cv);
        }

        const int nr0 = 4;
        const int32_t per_expert = (scale->ne[0] == op->src[0]->ne[2] && scale->ne[0] > 1) ? 1 : 0;

        ggml_metal_kargs_mul_mv_id args = {
            /*.nei0 =*/ (int32_t) op->src[2]->ne[0],
            /*.nei1 =*/ (int32_t) op->src[2]->ne[1],
            /*.nbi1 =*/ op->src[2]->nb[1],
            /*.ne00 =*/ (int32_t) op->src[0]->ne[0],
            /*.ne01 =*/ (int32_t) op->src[0]->ne[1],
            /*.ne02 =*/ (int32_t) op->src[0]->ne[2],
            /*.nb00 =*/ op->src[0]->nb[0],
            /*.nb01 =*/ op->src[0]->nb[1],
            /*.nb02 =*/ op->src[0]->nb[2],
            /*.ne10 =*/ (int32_t) op->src[1]->ne[0],
            /*.ne11 =*/ (int32_t) op->src[1]->ne[1],
            /*.ne12 =*/ (int32_t) op->src[1]->ne[2],
            /*.ne13 =*/ (int32_t) op->src[1]->ne[3],
            /*.nb10 =*/ op->src[1]->nb[0],
            /*.nb11 =*/ op->src[1]->nb[1],
            /*.nb12 =*/ op->src[1]->nb[2],
            /*.ne0  =*/ (int32_t) op->ne[0],
            /*.ne1  =*/ (int32_t) op->ne[1],
            /*.nb1  =*/ op->nb[1],
            /*.nr0  =*/ nr0,
        };

        ggml_metal_encoder_t enc = ctx->enc;
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(scale),      5);
        ggml_metal_encoder_set_bytes   (enc, (void *) &per_expert, sizeof(per_expert), 6);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 0, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (op->src[0]->ne[1] + nr0 - 1)/nr0, 1,
                op->src[2]->ne[0]*op->src[2]->ne[1], 64, 1, 1);

        return 1;
    }

    const int n_fuse = ggml_metal_op_mul_mat_id_impl(ctx, idx);

    GGML_ASSERT(ggml_get_src_scale(op, 0) == nullptr || n_fuse == 1);

    ggml_metal_op_mul_mat_scale(ctx, op);

    return n_fuse;
}

int ggml_metal_op_add_id(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[2]->type == GGML_TYPE_I32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_kargs_add_id args = {
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb11 =*/ nb11,
        /*.nb21 =*/ nb21,
    };

    auto pipeline = ggml_metal_library_get_pipeline_base(lib, GGML_OP_ADD_ID);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         4);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, 1, nth, 1, 1);

    return 1;
}

// Measured depth where the 32-way split starts to win for a single-row dk128 query on 64 lanes, per
// local query and KV heads; shapes that were not measured keep the full-die depth.
static int64_t ggml_metal_fa_wg_dk128_min_kv_w64(int64_t n_head, int64_t n_head_kv) {
    static const struct { int64_t n_head, n_head_kv, min_kv; } measured[] = {
        {  8, 4, 1536 },
        { 16, 8, 3584 },
        { 16, 4, 3072 },
        { 16, 2, 3584 },
        { 16, 1, 4096 },
        { 20, 4, 4608 },
        { 24, 8, 4096 },
    };
    for (const auto & m : measured) {
        if (m.n_head == n_head && m.n_head_kv == n_head_kv) {
            return m.min_kv;
        }
    }
    return n_head <= 32 ? std::max<int64_t>(2048, n_head * 256) : 16384;
}

// The same for dk64, where the split only pays with few local query heads; 0 keeps it closed.
static int64_t ggml_metal_fa_wg_dk64_min_kv_w64(int64_t n_head, int64_t n_head_kv) {
    static const struct { int64_t n_head, n_head_kv, min_kv; } measured[] = {
        { 16, 4, 6144 },
    };
    for (const auto & m : measured) {
        if (m.n_head == n_head && m.n_head_kv == n_head_kv) {
            return m.min_kv;
        }
    }
    return 0;
}

// Minimum effective KV length before 32-way split pays for wide heads on 64-CU wave64 GPUs; 0 disables it.
static int64_t ggml_metal_fa_wg_wide_min_kv_w64(int64_t n_heads, int64_t dk, int64_t dv) {
    if (n_heads <= 8) {
        return 1024;
    }
    if (n_heads <= 16) {
        return 2048;
    }
    if (n_heads <= 32) {
        if (dk != dv) {
            return 2048;
        }
        return dk == 256 ? 8192 : 4096;
    }
    if (dk == dv && (n_heads % 64 == 0)) {
        return 0;
    }
    return 16384;
}

// A kernel the driver refuses to build (local memory over the device limit) is refused
// every time, and asking again costs a compile per layer and token.
static ggml_metal_pipeline_with_params ggml_metal_fa_amd_pipeline(ggml_metal_library_t lib, const char * base, bool has_bias_idx) {
    static std::mutex refused_mtx;
    static std::unordered_set<std::string> refused;

    char name[128];
    snprintf(name, sizeof(name), "%s_bidx=%d", base, has_bias_idx ? 1 : 0);

    auto pipeline = ggml_metal_library_get_pipeline(lib, name);
    if (pipeline.pipeline) {
        return pipeline;
    }
    {
        std::lock_guard<std::mutex> lock(refused_mtx);
        if (refused.count(name)) {
            return pipeline;
        }
    }
    ggml_metal_cv_t cv = ggml_metal_cv_init();
    ggml_metal_cv_set_bool(cv, has_bias_idx, FC_FLASH_ATTN_EXT_AMD + 0);
    pipeline = ggml_metal_library_compile_pipeline(lib, base, name, cv);
    ggml_metal_cv_free(cv);
    if (!pipeline.pipeline) {
        std::lock_guard<std::mutex> lock(refused_mtx);
        refused.insert(name);
    }
    return pipeline;
}

// Suffix for the AMD vec FA pipeline name, or nullptr for types we don't instantiate.
static const char * ggml_metal_fa_amd_type_suffix(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:  return "f32";
        case GGML_TYPE_F16:  return "f16";
        case GGML_TYPE_Q8_0: return "q8_0";
        case GGML_TYPE_Q4_0: return "q4_0";
        case GGML_TYPE_TURBO2_0: return "turbo2";
        case GGML_TYPE_TURBO3_0: return "turbo3";
        case GGML_TYPE_TURBO4_0: return "turbo4";
        default:             return nullptr;
    }
}

bool ggml_metal_op_flash_attn_ext_use_vec(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    const int64_t ne00 = op->src[0]->ne[0]; // head size
    const int64_t ne01 = op->src[0]->ne[1]; // batch size

    // use vec kernel if the batch size is small and if the head size is supported
    return (ne01 < 20) && (ne00 % 32 == 0);
}

static ggml_type ggml_metal_op_flash_attn_ext_kv_type(const ggml_tensor * op);

static bool ggml_metal_op_flash_attn_ext_use_tensor(const ggml_tensor * op, bool has_tensor) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    if (!has_tensor || ggml_metal_op_flash_attn_ext_use_vec(op)) {
        return false;
    }

    const int64_t ne01 = op->src[0]->ne[1];
    const int64_t ne02 = op->src[0]->ne[2];
    const int64_t ne03 = op->src[0]->ne[3];

    const int64_t dk = op->src[1]->ne[0];
    const int64_t dv = op->src[2]->ne[0];

    const bool dk_dv_ok = (dk == 64  && dv == 64)  ||
                          (dk == 128 && dv == 128) ||
                          (dk == 192 && dv == 128) ||
                          (dk == 256 && dv == 256) ||
                          (dk == 512 && dv == 512) ||
                          (dk == 576 && dv == 512);

    if (!dk_dv_ok) {
        return false;
    }

    // large heads use fewer queries per threadgroup, so that the queries fit in threadgroup memory
    const int64_t nqptg = dk >= 512 ? OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE : OP_FLASH_ATTN_EXT_TENSOR_NQPSG;

    // few heads and small batches do not fill the GPU - the 8x8 simdgroup kernel is faster there
    // TODO: tune per device
    if (((ne01 + nqptg - 1)/nqptg)*ne02*ne03*dk < 8192) {
        return false;
    }

    const ggml_type kv_type = ggml_metal_op_flash_attn_ext_kv_type(op);
    if (kv_type != GGML_TYPE_F16 && kv_type != GGML_TYPE_BF16) {
        return false;
    }

    // with kv_rows, the attention runs over the compacted row lists (padded to 256), not over the cache
    const int64_t ne11_attn = op->src[5] ? op->src[5]->ne[0] : op->src[1]->ne[1];

    return ne11_attn % OP_FLASH_ATTN_EXT_TENSOR_NCPSG == 0;
}

// returns the n_kv_max hint if the sparse path is available for this op, or 0 otherwise
// the mask (src[3]) remains the single source of truth: finite entries are the valid KV positions,
// n_kv_max is only an upper bound on their number per mask row, used to size the index lists
static int ggml_metal_op_flash_attn_ext_n_kv_max_sparse(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    // K/V row lists are handled by the dense kernels, not by the sparse path
    if (op->src[5] != nullptr) {
        return 0;
    }

    int32_t n_kv_max = 0;
    memcpy(&n_kv_max, ((const int32_t *) op->op_params) + 4, sizeof(n_kv_max));

    if (n_kv_max <= 0) {
        return 0;
    }

    // the sparse indices are gathered from the mask
    if (!op->src[3]) {
        return 0;
    }

    // bound the size of the index lists
    if (n_kv_max > 4096) {
        return 0;
    }

    // vec kernel instantiations exist for these (type, dk, dv) combinations only
    const int64_t dk = op->src[1]->ne[0];
    const int64_t dv = op->src[2]->ne[0];

    const bool dk_dv_ok = (dk == 32  && dv == 32)  ||
                          (dk == 64  && dv == 64)  ||
                          (dk == 96  && dv == 96)  ||
                          (dk == 96  && dv == 64)  ||
                          (dk == 128 && dv == 128) ||
                          (dk == 128 && dv == 96)  ||
                          (dk == 192 && dv == 128) ||
                          (dk == 192 && dv == 192) ||
                          (dk == 256 && dv == 256) ||
                          (dk == 320 && dv == 256) ||
                          (dk == 512 && dv == 512) ||
                          (dk == 576 && dv == 512);

    if (!dk_dv_ok) {
        return 0;
    }

    switch (op->src[1]->type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F32:
        case GGML_TYPE_F8_E4M3:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            break;
        default:
            return 0;
    }

    return n_kv_max;
}

// in some models (e.g. MLA-based), V is a view of K (the first ne20 elements of each K row);
// the dequantized V is then a view of the dequantized K and does not need its own dequant or scratch
// - ref: https://github.com/ggml-org/llama.cpp/pull/13435
static bool ggml_metal_op_flash_attn_ext_v_is_view_of_k(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * K = op->src[1];
    const ggml_tensor * V = op->src[2];

    return V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
}

// the type of the K/V buffer that the flash attention kernels read
static ggml_type ggml_metal_op_flash_attn_ext_kv_type(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_type type = op->src[1]->type;

    if (!ggml_is_quantized(type)) {
        return type;
    }

    const bool has_rows = op->src[5] != nullptr;
    const bool rows_gather = has_rows && !ggml_metal_op_flash_attn_ext_use_vec(op);

    if (rows_gather) {
        return GGML_TYPE_F16;
    }

    // the sparse path dequantizes the KV inline in the vec kernel
    if (ggml_metal_op_flash_attn_ext_n_kv_max_sparse(op) != 0) {
        return type;
    }

    // depending on compute/bandwidth ratio, dequant to f16 kv is not always beneficial
    // ref: https://github.com/ggml-org/llama.cpp/pull/27390#issuecomment-5355152767
    // TODO: tune per device
    // large heads need the upfront dequant to fit the non-vec threadgroup memory
    if (op->src[0]->ne[1] < 32 &&
        (op->src[0]->ne[0] < 512 || ggml_metal_op_flash_attn_ext_use_vec(op))) {
        return type;
    }

    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            return GGML_TYPE_F16;
        default:
            return type;
    }
}

static bool ggml_metal_op_flash_attn_ext_dequant_kv(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    return ggml_is_quantized(op->src[1]->type) &&
        ggml_metal_op_flash_attn_ext_kv_type(op) == GGML_TYPE_F16;
}

// size of the F16 dequantized K tensor; the dequantized V tensor follows it in the same scratch buffer
static size_t ggml_metal_op_flash_attn_ext_kv_f16_k_size(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);

    return GGML_PAD(sizeof(ggml_fp16_t)*(size_t) ne10*ne11*ne12*ne13, 16);
}

size_t ggml_metal_op_flash_attn_ext_extra_pad(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);

    size_t res = 0;

    const bool has_mask = op->src[3] != nullptr;

    // the KV strides below must match the ones used by ggml_metal_op_flash_attn_ext
    const bool has_rows = op->src[5] != nullptr;
    const bool rows_gather = has_rows && !ggml_metal_op_flash_attn_ext_use_vec(op);
    const bool dequant_kv = ggml_metal_op_flash_attn_ext_dequant_kv(op);
    const ggml_type kv_type = dequant_kv ? GGML_TYPE_F16 : op->src[1]->type;

    // note: when V is a view of K, the compact V is read from the compact K with K's row stride
    const bool v_is_view_of_k = (rows_gather || dequant_kv) && ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);
    uint64_t nb11_pad = nb11;
    uint64_t nb21_pad = nb21;

    if (rows_gather || dequant_kv) {
        nb11_pad = ggml_row_size(kv_type, ne10);
        nb21_pad = ggml_row_size(kv_type, v_is_view_of_k ? ne10 : ne20);
    }

    const int64_t n_kv_pad = has_rows ? ne03 : ne13;

    // note: the non-vec kernel requires more extra memory, so always reserve for it
    GGML_ASSERT(OP_FLASH_ATTN_EXT_NCPSG >= OP_FLASH_ATTN_EXT_VEC_NCPSG);

    //if (ggml_metal_op_flash_attn_ext_use_vec(op)) {
    if (false) {
        // note: always reserve the padding space to avoid graph reallocations
        //const bool has_kvpad = ne11 % OP_FLASH_ATTN_EXT_VEC_NCPSG != 0;
        const bool has_kvpad = true;

        if (has_kvpad) {
            res += OP_FLASH_ATTN_EXT_VEC_NCPSG*(
                nb11_pad*ne12*n_kv_pad +
                nb21_pad*ne22*n_kv_pad +
                (has_mask ? ggml_type_size(GGML_TYPE_F16)*ne31*ne32*ne33 : 0));
        }
    } else {
        //const bool has_kvpad = ne11 % OP_FLASH_ATTN_EXT_NCPSG != 0;
        const bool has_kvpad = true;

        if (has_kvpad) {
            res += OP_FLASH_ATTN_EXT_NCPSG*(
                nb11_pad*ne12*n_kv_pad +
                nb21_pad*ne22*n_kv_pad +
                (has_mask ? ggml_type_size(GGML_TYPE_F16)*ne31*ne32*ne33 : 0));
        }
    }

    return res;
}

size_t ggml_metal_op_flash_attn_ext_extra_blk(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);

    size_t res = 0;

    const bool has_mask = op->src[3] != nullptr;

    if (!has_mask) {
        return res;
    }

    const bool is_vec = ggml_metal_op_flash_attn_ext_use_vec(op);

    // this optimization is not useful for the vector kernels
    // note: always reserve the blk buffer to avoid graph reallocations
    //if (is_vec) {
    //    return res;
    //}

    const int nqptg = is_vec ? OP_FLASH_ATTN_EXT_VEC_NQPSG : OP_FLASH_ATTN_EXT_NQPSG;
    const int ncpsg = is_vec ? OP_FLASH_ATTN_EXT_VEC_NCPSG : OP_FLASH_ATTN_EXT_NCPSG;

    const int64_t ne1 = (ne01 + nqptg - 1)/nqptg;
    const int64_t ne0 = (ne30 + ncpsg - 1)/ncpsg;

    res += GGML_PAD(ggml_type_size(GGML_TYPE_I8)*ne0*ne1*ne32*ne33, 32);

    return res;
}

size_t ggml_metal_op_flash_attn_ext_extra_tmp(const ggml_tensor * op, int simd_width) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);

    size_t res = 0;

    // note: always reserve the temp buffer to avoid graph reallocations
    if (true) {
        const int64_t rows = (int64_t) ne01 * ne02 * ne03;
        const int64_t nwg = (simd_width == 64)
            ? ((rows <= 16) ? 128 : (rows <= 64 ? 64 : 32))
            : 32;
        const int64_t ne01_max = std::min(ne01, 32);

        // temp buffer for writing the results from each workgroup
        // - ne20: the size of the Value head
        // -  + 2: the S and M values for each intermediate result
        res += ggml_type_size(GGML_TYPE_F32)*(ne01_max*ne02*ne03*nwg*(ne20 + 2));
    }

    return res;
}

size_t ggml_metal_op_flash_attn_ext_extra_kv_f16(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    // only these types are ever dequantized to the f16 scratch (see kv_type); turbo caches never are
    switch (op->src[1]->type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            break;
        default:
            return 0;
    }

    // the sparse path dequantizes the KV inline for all batch sizes
    if (ggml_metal_op_flash_attn_ext_n_kv_max_sparse(op) != 0) {
        return 0;
    }

    // note: always reserve the temp buffer for quantized KV on the dense path to avoid graph reallocations

    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);

    const size_t k_size = ggml_metal_op_flash_attn_ext_kv_f16_k_size(op);

    // when V is a view of K, the dequantized V is a view of the dequantized K
    const bool v_is_view_of_k = ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);
    if (v_is_view_of_k) {
        return k_size;
    }

    const size_t v_size = GGML_PAD(sizeof(ggml_fp16_t)*(size_t) ne20*ne21*ne22*ne23, 16);

    return k_size + v_size;
}

// size of the sparse index lists: one list of KV indices per mask row,
// padded with -1 up to a multiple of OP_FLASH_ATTN_EXT_VEC_NCPSG
size_t ggml_metal_op_flash_attn_ext_extra_idx(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);

    const int n_kv_max = ggml_metal_op_flash_attn_ext_n_kv_max_sparse(op);

    if (n_kv_max <= 0) {
        return 0;
    }

    const int n_kv_max_padded = GGML_PAD(n_kv_max, OP_FLASH_ATTN_EXT_VEC_NCPSG);

    return GGML_PAD(sizeof(int32_t)*(size_t) n_kv_max_padded*ne31*ne32*ne33, 16);
}

// size of the contiguous buffers holding the K/V rows referenced by the kv_rows lists
size_t ggml_metal_op_flash_attn_ext_extra_rows(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * kv_rows = op->src[5];

    if (!kv_rows || ggml_metal_op_flash_attn_ext_use_vec(op)) {
        return 0;
    }

    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);

    const int64_t n_rows   = kv_rows->ne[0];
    const int64_t n_slices = kv_rows->ne[1];

    // note: when V is a view of K, the gathered V is read from the gathered K, so only K is gathered
    const bool v_is_view_of_k = ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);

    const ggml_type kv_type = ggml_metal_op_flash_attn_ext_kv_type(op);

    const size_t k_size = GGML_PAD(ggml_row_size(kv_type, ne10)*(size_t) n_rows*ne12*n_slices, 16);
    const size_t v_size = v_is_view_of_k ? 0 : GGML_PAD(ggml_row_size(kv_type, ne20)*(size_t) n_rows*ne22*n_slices, 16);

    return k_size + v_size;
}

int ggml_metal_op_flash_attn_ext(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS( int32_t, nb,  op,         nb);

    GGML_ASSERT(ne00 % 4 == 0);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);

    //GGML_ASSERT(ggml_are_same_shape (src1, src2));
    GGML_ASSERT(ne11 == ne21);
    GGML_ASSERT(ne12 == ne22);

    GGML_ASSERT(!op->src[3] || op->src[3]->type == GGML_TYPE_F16);
    GGML_ASSERT(!op->src[3] || op->src[3]->ne[1] >= op->src[0]->ne[1] &&
            "the Flash-Attention Metal kernel requires the mask to be at least n_queries big");

    // K/V row lists (ggml_flash_attn_ext_rows): src[5] holds one list of cache rows per q slice
    // the attention loops then run over the mask columns and read K/V rows through the lists
    const ggml_tensor * kv_rows = op->src[5];
    const bool has_rows = kv_rows != nullptr;

    GGML_ASSERT(!has_rows || (kv_rows->type == GGML_TYPE_I32 && ggml_is_contiguous(kv_rows)));
    GGML_ASSERT(!has_rows || (kv_rows->ne[1] == ne03 && kv_rows->ne[2] == 1 && kv_rows->ne[3] == 1));
    GGML_ASSERT(!has_rows || op->src[3]);

    // the loop bound over the mask columns / K/V row lists
    const int64_t ne11_attn = has_rows ? kv_rows->ne[0] : ne11;

    // with kv_rows the pad buffer holds one gathered copy per q slice, not one per cache stream
    const int64_t ne_12_3_attn = has_rows ? ne03 : ne13;

    // the vec path gathers the rows of the partial last chunk with the pad kernel
    const bool pad_gather_rows = has_rows && ggml_metal_op_flash_attn_ext_use_vec(op);

    float scale;
    float max_bias;
    float logit_softcap;

    memcpy(&scale,         ((const int32_t *) op->op_params) + 0, sizeof(scale));
    memcpy(&max_bias,      ((const int32_t *) op->op_params) + 1, sizeof(max_bias));
    memcpy(&logit_softcap, ((const int32_t *) op->op_params) + 2, sizeof(logit_softcap));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const bool has_mask     = op->src[3] != NULL;
    const bool has_sinks    = op->src[4] != NULL;
    const bool has_bias_idx = ggml_flash_attn_ext_bias_is_indexed(op);

    GGML_ASSERT(!has_rows || has_mask);
    GGML_ASSERT(!has_bias_idx || (has_mask && !has_rows));
    const bool has_bias  = max_bias != 0.0f;
    const bool has_scap  = logit_softcap != 0.0f;

    const uint32_t n_head      = op->src[0]->ne[2];
    const  int32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    GGML_ASSERT(ne01 < 65536);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_src2 = ggml_metal_get_buffer_id(op->src[2]);
    ggml_metal_buffer_id bid_src3 = has_mask     ? ggml_metal_get_buffer_id(op->src[3]) : bid_src0;
    ggml_metal_buffer_id bid_src4 = has_sinks    ? ggml_metal_get_buffer_id(op->src[4]) : bid_src0;
    ggml_metal_buffer_id bid_src6 = has_bias_idx ? ggml_metal_get_buffer_id(op->src[6]) : bid_src0;
    ggml_metal_buffer_id bid_src7 = has_bias_idx ? ggml_metal_get_buffer_id(op->src[7]) : bid_src0;

    ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_pad = bid_dst;
    bid_pad.offs += ggml_nbytes(op);

    ggml_metal_buffer_id bid_blk = bid_pad;
    bid_blk.offs += ggml_metal_op_flash_attn_ext_extra_pad(op);

    ggml_metal_buffer_id bid_tmp = bid_blk;
    bid_tmp.offs += ggml_metal_op_flash_attn_ext_extra_blk(op);

    // AMD discrete GPUs miscompile the templated vec kernel, so route attention (decode
    // and prefill) to the dedicated AMD kernel for the standard K/V pairs it covers.
    // Keeps quantized KV on the GPU instead of the CPU fallback. Gated by TOSH_FA_AMD.
    char fa_amd_pipeline[80] = {0};
    // dk 72 is instantiated for f16 K/V only (vision towers); see the .metal side.
    const bool fa_amd_f16_kv =
        op->src[1]->type == GGML_TYPE_F16 && op->src[2]->type == GGML_TYPE_F16;
    const bool fa_amd_dk72 = ne00 == 72 && fa_amd_f16_kv;
    // UNet diffusion heads, f16 only like dk72: SD 1.5 runs 40 at full resolution,
    // where the score matrix costs 2.7 GB at 768 and does not fit at all at 1024
    const bool fa_amd_unet = (ne00 == 40 || ne00 == 80 || ne00 == 160) && fa_amd_f16_kv;
    // dk 384/640 are instantiated for Turbo KV only; see the .metal side
    const auto fa_amd_is_turbo = [](enum ggml_type t) {
        return t == GGML_TYPE_TURBO2_0 || t == GGML_TYPE_TURBO3_0 || t == GGML_TYPE_TURBO4_0;
    };
    const auto fa_amd_is_std_kv = [](enum ggml_type t) {
        return t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_Q4_0;
    };
    const bool fa_amd_192_128 =
        ne00 == 192 && ne20 == 128 &&
        fa_amd_is_std_kv(op->src[1]->type) && fa_amd_is_std_kv(op->src[2]->type);
    const bool fa_amd_turbo_kv = fa_amd_is_turbo(op->src[1]->type) || fa_amd_is_turbo(op->src[2]->type);
    if (ne00 == ne20 &&
        (ne00 == 64 || ne00 == 128 || ne00 == 256 || ne00 == 512 ||
         ((ne00 == 384 || ne00 == 640) && fa_amd_turbo_kv) ||
         fa_amd_dk72 || fa_amd_unet)) {
        const char * ks = ggml_metal_fa_amd_type_suffix(op->src[1]->type);
        const char * vs = ggml_metal_fa_amd_type_suffix(op->src[2]->type);
        if (ks && vs) {
            snprintf(fa_amd_pipeline, sizeof(fa_amd_pipeline), "kernel_flash_attn_ext_vec_amd_dk%d_k%s_v%s%s", (int) ne00, ks, vs,
                     props_dev->simd_width == 64 ? "_w64" : "");
        }
    } else if ((((ne00 == 576 && ne20 == 512) || (ne00 == 320 && ne20 == 256)) &&
                op->src[1]->type == op->src[2]->type) ||
               fa_amd_192_128) {
        const char * ks = ggml_metal_fa_amd_type_suffix(op->src[1]->type);
        const char * vs = ggml_metal_fa_amd_type_suffix(op->src[2]->type);
        if (ks && vs) {
            snprintf(fa_amd_pipeline, sizeof(fa_amd_pipeline), "kernel_flash_attn_ext_vec_amd_dk%d_dv%d_k%s_v%s%s",
                     (int) ne00, (int) ne20, ks, vs, props_dev->simd_width == 64 ? "_w64" : "");
        }
    }
    // wave32 rides on simdgroup_reduction; wave64 uses the _w64 instantiations and
    // is gated by wave64_decode (simdgroup_reduction is forced off there).
    const bool fa_amd_width_ok = props_dev->simd_width == 32
        ? props_dev->has_simdgroup_reduction
        : props_dev->wave64_decode;
    // sparse attention (QSA / DeepSeek-V4): the mask already carries the selection, the
    // index kernel compacts it and the vec kernel walks the list instead of the whole cache
    static const int amd_sparse_max_nq = []() {
        const char * s = TOSH_ENV("TOSH_FA_AMD_SPARSE_MAX_NQ");
        return s ? atoi(s) : 15;
    }();
    const int amd_n_kv_max = ggml_metal_op_flash_attn_ext_n_kv_max_sparse(op);
    const bool amd_sparse  = amd_n_kv_max > 0 && ne01 <= amd_sparse_max_nq;
    const int amd_n_kv_pad = amd_sparse ? GGML_PAD(amd_n_kv_max, OP_FLASH_ATTN_EXT_VEC_NCPSG) : 0;

    if (props_dev->use_fa_amd && fa_amd_pipeline[0] != '\0' &&
        !props_dev->has_simdgroup_mm && fa_amd_width_ok &&
        !has_bias) {

        ggml_metal_kargs_flash_attn_ext_amd args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ ne11,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ ne13,
            /*.ns10          =*/ int32_t(nb11/nb10),
            /*.nb11          =*/ nb11,
            /*.nb12          =*/ nb12,
            /*.nb13          =*/ nb13,
            /*.ns20          =*/ int32_t(nb21/nb20),
            /*.nb21          =*/ nb21,
            /*.nb22          =*/ nb22,
            /*.nb23          =*/ nb23,
            /*.ne31          =*/ ne31,
            /*.ne32          =*/ ne32,
            /*.ne33          =*/ ne33,
            /*.nb31          =*/ nb31,
            /*.nb32          =*/ nb32,
            /*.nb33          =*/ nb33,
            /*.ne1           =*/ ne1,
            /*.ne2           =*/ ne2,
            /*.ne3           =*/ ne3,
            /*.scale         =*/ scale,
            /*.max_bias      =*/ max_bias,
            /*.m0            =*/ m0,
            /*.m1            =*/ m1,
            /*.n_head_log2   =*/ n_head_log2,
            /*.logit_softcap =*/ logit_softcap,
            /*.has_sinks     =*/ has_sinks ? 1 : 0,
            /*.has_mask      =*/ has_mask ? 1 : 0,
            /*.n_kv_max_padded =*/ amd_n_kv_pad,
            /*.nb_b1         =*/ has_bias_idx ? (uint64_t) op->src[6]->nb[1] : 0,
            /*.nb_b2         =*/ has_bias_idx ? (uint64_t) op->src[6]->nb[2] : 0,
            /*.nb_bi1        =*/ has_bias_idx ? (uint64_t) op->src[7]->nb[1] : 0,
            /*.n_bias_bins   =*/ has_bias_idx ? (int32_t)  op->src[6]->ne[0] : 0,
        };

        // queries per threadgroup, matching the instantiation for this head size
        static const bool pf512 = TOSH_ENV("TOSH_FA_PF_DK512") != nullptr;
        // MLA keeps K wider than V; the tile kernel it used to fall back to measures ~26% slower
        static const bool pfmla = TOSH_ENV("TOSH_FA_PF_MLA_DISABLE") == nullptr;
        // wave32 cards take the dk512 kernel by default; wave64 has not been measured with it
        const bool fa_pf_512 = ne00 == 512 && ne00 == ne20 && TOSH_ENV("TOSH_FA_PF_DK512_DISABLE") == nullptr &&
                               (pf512 || (props_dev->simd_width == 32 && !props_dev->has_unified_memory));
        const bool fa_pf_mla = pfmla && ne00 == 576 && ne20 == 512 &&
                               op->src[2]->type == GGML_TYPE_F16;
        const bool fa_pf_mla320 = ne00 == 320 && ne20 == 256 && op->src[1]->type == op->src[2]->type;
        const bool fa_pf_192    = fa_amd_192_128;
        // BQ must match the instantiation: dispatching in wider blocks than the kernel
        // covers leaves most queries uncomputed
        int fa_pf_bq = (ne00 == 256 || ne00 == 160) ? 32
            : ((fa_pf_512 || fa_pf_mla || fa_pf_mla320) ? 16 : 64);
        const bool fa_pf_head_ok =
            ne00 == 64 || ne00 == 128 || ne00 == 256 || fa_amd_dk72 || fa_amd_unet || fa_pf_512 ||
            fa_pf_mla || fa_pf_mla320 || fa_pf_192;
        // PF always dispatches 256 threads and subdivides them into logical
        // 16-lane query groups, so the same specialization works on wave32
        // (8 physical simdgroups) and wave64 (4 physical simdgroups).
        if (TOSH_ENV("TOSH_FA_PF_DEBUG") != nullptr) {
            fprintf(stderr, "FA_PF gate dk=%d dv=%d ne01=%d head_ok=%d ktype=%s vtype=%s\n",
                    (int) ne00, (int) ne20, (int) ne01, (int) fa_pf_head_ok,
                    ggml_type_name(op->src[1]->type), ggml_type_name(op->src[2]->type));
        }
        if ((props_dev->simd_width == 32 || props_dev->simd_width == 64) &&
            ne01 >= 32 && fa_pf_head_ok && TOSH_ENV("TOSH_FA_PF_DISABLE") == NULL) {
            char fa_pf_pipeline[80];
            bool fa_pf_asym = false;
            if (fa_pf_mla) {
                snprintf(fa_pf_pipeline, sizeof(fa_pf_pipeline), "kernel_flash_attn_ext_pf_amd_dk576_dv512_k%s_vf16",
                         ggml_metal_fa_amd_type_suffix(op->src[1]->type));
                fa_pf_asym = true;
            } else if (ne20 != ne00) {
                snprintf(fa_pf_pipeline, sizeof(fa_pf_pipeline), "kernel_flash_attn_ext_pf_amd_dk%d_dv%d_k%s_v%s",
                         (int) ne00, (int) ne20,
                         ggml_metal_fa_amd_type_suffix(op->src[1]->type), ggml_metal_fa_amd_type_suffix(op->src[2]->type));
                fa_pf_asym = true;
            } else {
            snprintf(fa_pf_pipeline, sizeof(fa_pf_pipeline), "kernel_flash_attn_ext_pf_amd_dk%d_k%s_v%s", (int) ne00,
                     ggml_metal_fa_amd_type_suffix(op->src[1]->type), ggml_metal_fa_amd_type_suffix(op->src[2]->type));

                // the 64-lane twin lives in fa_w64.metal, with the lane group as a parameter.
                // Only the symmetric heads have one; MLA and the asymmetric pairs stay above.
                // TOSH_FA_PF_LG picks the group so the three can be compared; 16 reproduces
                // the 32-lane kernel exactly and is the control.
                static const int pf_lg = []() {
                    // the cross sweep left the group at sixteen: wider only wins at depth 0,
                    // where this kernel weighs least, and loses 3 to 37% deeper in
                    const char * s = TOSH_ENV("TOSH_FA_PF_LG");
                    return s ? atoi(s) : 16;
                }();
                // TOSH_FA_PF_BQ picks the query-block twin of that group, which is what keeps
                // the rows per thread fixed while the group widens
                static const int pf_bq = []() {
                    const char * s = TOSH_ENV("TOSH_FA_PF_BQ");
                    return s ? atoi(s) : 0;
                }();
                // TOSH_FA_PF_BK picks the key-block twin: the counterpart of BQ on the other
                // side of the K/V reuse, so a bigger block pays the same traffic fewer times
                static const int pf_bk = []() {
                    const char * s = TOSH_ENV("TOSH_FA_PF_BK");
                    return s ? atoi(s) : 0;
                }();
                if (props_dev->simd_width == 64 && (pf_lg == 16 || pf_lg == 32 || pf_lg == 64) &&
                    (ne00 == 64 || ne00 == 128 || ne00 == 256 || ne00 == 512) &&
                    TOSH_ENV("TOSH_FA_PF_W64_DISABLE") == nullptr) {
                    char w64_name[96];
                    if (pf_bq > 0) {
                        snprintf(w64_name, sizeof(w64_name), "%s_w64_lg%dq%dk%d", fa_pf_pipeline, pf_lg, pf_bq,
                                 pf_bk > 0 ? pf_bk : 64);
                    } else {
                        snprintf(w64_name, sizeof(w64_name), "%s_w64_lg%d", fa_pf_pipeline, pf_lg);
                    }
                    auto w64_pipe = ggml_metal_fa_amd_pipeline(lib, w64_name, has_bias_idx);
                    if (w64_pipe.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(w64_pipe) >= 256) {
                        snprintf(fa_pf_pipeline, sizeof(fa_pf_pipeline), "%s", w64_name);
                        // the grid steps in query blocks, so it has to follow the twin
                        if (pf_bq > 0) {
                            fa_pf_bq = pf_bq;
                        }
                    }
                }
            }

            // the asymmetric heads compose their name in the branches above, so their twin is
            // picked here instead. Same group of sixteen; the fallback is the 32-lane kernel.
            if (fa_pf_asym && props_dev->simd_width == 64 &&
                TOSH_ENV("TOSH_FA_PF_W64_DISABLE") == nullptr) {
                char w64_name[96];
                // sixteen reproduces the 32-lane kernel exactly, so it is the control; the
                // sweep that closed the symmetric heads there never covered an asymmetric one
                const char * slg = TOSH_ENV("TOSH_FA_PF_LG");
                snprintf(w64_name, sizeof(w64_name), "%s_w64_lg%d", fa_pf_pipeline, slg ? atoi(slg) : 16);
                auto w64_pipe = ggml_metal_fa_amd_pipeline(lib, w64_name, has_bias_idx);
                if (w64_pipe.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(w64_pipe) >= 256) {
                    snprintf(fa_pf_pipeline, sizeof(fa_pf_pipeline), "%s", w64_name);
                }
            }

            auto pipeline = ggml_metal_fa_amd_pipeline(lib, fa_pf_pipeline, has_bias_idx);

            // Which twin a head actually lands on cannot be read from the timings: a switch that
            // never reaches the kernel gives the same number on both sides.
            if (TOSH_ENV("TOSH_FA_PF_DEBUG") != nullptr) {
                fprintf(stderr, "FA_PF dk=%d dv=%d bq=%d -> %s%s\n",
                        (int) ne00, (int) ne20, fa_pf_bq, fa_pf_pipeline,
                        pipeline.pipeline ? "" : "  (NO EXISTE, cae al tile)");
            }

            // it fits in registers with nothing to spare; a compiler bump could
            // push it under the 256 threads it dispatches. A driver that refused to build
            // the kernel leaves the pipeline null, which the tile path below covers: older
            // GCN cards reject these over their local storage limit.
            if (pipeline.pipeline &&
                ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) >= 256) {
                ggml_metal_encoder_set_pipeline(enc, pipeline);
                ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
                ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
                ggml_metal_encoder_set_buffer  (enc, bid_src2, 3);
                ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
                ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
                ggml_metal_encoder_set_buffer  (enc, bid_pad,  6);
                ggml_metal_encoder_set_buffer  (enc, bid_dst,  7);
                ggml_metal_encoder_set_buffer  (enc, bid_src6, 8);
                ggml_metal_encoder_set_buffer  (enc, bid_src7, 9);

                ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + fa_pf_bq - 1)/fa_pf_bq, ne02, ne03,
                                                         props_dev->simd_width, 256/props_dev->simd_width, 1);

                return 1;
            }
        }

        // prefill goes to the tile kernel (K/V shared across 16 queries on wave32, 8 on wave64);
        // sparse queries stay on the compacted vec path since tile_amd walks the full cache
        if (!amd_sparse && ne01 >= 16 && TOSH_ENV("TOSH_FA_TILE_DISABLE") == NULL) {
            char fa_tile_pipeline[80];
            if (ne20 != ne00) {
                // MLA heads carry the value width in the name: 576/512 and 320/256
                snprintf(fa_tile_pipeline, sizeof(fa_tile_pipeline), "kernel_flash_attn_ext_tile_amd_dk%d_dv%d_k%s_v%s%s",
                         (int) ne00, (int) ne20,
                         ggml_metal_fa_amd_type_suffix(op->src[1]->type), ggml_metal_fa_amd_type_suffix(op->src[2]->type),
                         props_dev->simd_width == 64 ? "_w64" : "");
            } else {
                snprintf(fa_tile_pipeline, sizeof(fa_tile_pipeline), "kernel_flash_attn_ext_tile_amd_dk%d_k%s_v%s%s", (int) ne00,
                         ggml_metal_fa_amd_type_suffix(op->src[1]->type), ggml_metal_fa_amd_type_suffix(op->src[2]->type),
                         props_dev->simd_width == 64 ? "_w64" : "");
            }

            auto pipeline = ggml_metal_fa_amd_pipeline(lib, fa_tile_pipeline, has_bias_idx);

            // queries per threadgroup must match the instantiation: 16 on wave32, 8 on wave64
            const int fa_nq = props_dev->simd_width == 64 ? 8 : 16;

            // a missed instantiation or thread-limit drop falls through to the vec route
            if (pipeline.pipeline &&
                ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) >= props_dev->simd_width*fa_nq) {
                ggml_metal_encoder_set_pipeline(enc, pipeline);
                ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
                ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
                ggml_metal_encoder_set_buffer  (enc, bid_src2, 3);
                ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
                ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
                ggml_metal_encoder_set_buffer  (enc, bid_pad,  6);
                ggml_metal_encoder_set_buffer  (enc, bid_dst,  7);
                ggml_metal_encoder_set_buffer  (enc, bid_src6, 8);
                ggml_metal_encoder_set_buffer  (enc, bid_src7, 9);

                ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + fa_nq - 1)/fa_nq, ne02, ne03, props_dev->simd_width, fa_nq, 1);

                return 1;
            }
        }

        // must match the .metal instantiations: q4_0 dequant caps the pipeline, so those
        // pairs drop to 24 (dk128 q4_0 keys, dk64 subw=8 with q4_0 in either K or V).
        int fa_amd_nsg = ne00 == 128 ? 16 : ne00 <= 128 ? 32 : 16;
        if (props_dev->simd_width == 32) {
            const bool k_q4 = op->src[1]->type == GGML_TYPE_Q4_0;
            const bool v_q4 = op->src[2]->type == GGML_TYPE_Q4_0;
            // the Turbo macro instantiates every head at 16, and pairing q4_0 with it
            // leaves the pipeline at 512 threads, so 24 would overrun what it admits
            if (!fa_amd_turbo_kv && ((ne00 == 128 && k_q4) || (ne00 == 64 && (k_q4 || v_q4)))) {
                fa_amd_nsg = 24;
            }
        }
        if (props_dev->simd_width == 64) {
            fa_amd_nsg /= 2;
        }
        // the simdgroup count per head was never swept on either width; the pipeline caps it,
        // so an override that overruns is dropped below rather than dispatched
        // one value for every head size overruns the pipelines that cap lower, so the
        // override is per head size: TOSH_FA_AMD_NSG_64, _128, _WIDE
        static const int nsg_env_64 = []() {
            const char * s = TOSH_ENV("TOSH_FA_AMD_NSG_64");
            return s ? atoi(s) : 0;
        }();
        static const int nsg_env_128 = []() {
            const char * s = TOSH_ENV("TOSH_FA_AMD_NSG_128");
            return s ? atoi(s) : 0;
        }();
        static const int nsg_env_wide = []() {
            const char * s = TOSH_ENV("TOSH_FA_AMD_NSG_WIDE");
            return s ? atoi(s) : 0;
        }();
        const int fa_amd_nsg_default = fa_amd_nsg;
        const int nsg_env = ne00 == 64 ? nsg_env_64 : ne00 == 128 ? nsg_env_128 : nsg_env_wide;
        if (nsg_env > 0) {
            fa_amd_nsg = nsg_env;
        }

        // one threadgroup per query head leaves most of the GPU idle on models with
        // few heads; split the cache across 32 and let upstream's reduce merge them
        // Head 128 needs a deeper cache than the wide heads before the 32-way reduce pays
        // for itself, so it carries its own threshold. The depth it turns at is not the same
        // on both widths, so each keeps its own.
        static const int64_t wg_dk128_env = []() {
            const char * s = TOSH_ENV("TOSH_FA_WG_DK128_MIN_KV");
            return s ? (int64_t) atoll(s) : (int64_t) -1;
        }();
        const bool wg_wide_head =
            ne00 == 256 || ne00 == 512 || (ne00 == 576 && ne20 == 512) ||
            (ne00 == 320 && ne20 == 256) || (ne00 == 192 && ne20 == 128);
        const int64_t wg_dk128_min_kv = wg_dk128_env >= 0 ? wg_dk128_env
                                      : (props_dev->simd_width == 64 ? ggml_metal_fa_wg_dk128_min_kv_w64(ne02, ne12) : 24576);
        const bool wg_dk128_width_ok = props_dev->simd_width == 32 || props_dev->simd_width == 64;
        // TOSH_FA_WG_DK64=<kv> sets the head-64 depth for every shape, 0 closes it
        static const int64_t wg_dk64_env = []() {
            const char * s = TOSH_ENV("TOSH_FA_WG_DK64");
            return s ? (int64_t) atoll(s) : (int64_t) -1;
        }();
        const int64_t wg_dk64_min_kv = wg_dk64_env >= 0 ? wg_dk64_env
                                     : (props_dev->simd_width == 64 ? ggml_metal_fa_wg_dk64_min_kv_w64(ne02, ne12) : 0);
        const int64_t wg_kv_eff = amd_sparse ? amd_n_kv_pad : ne11;
        const bool wg_dk64 = ne00 == 64 && ne20 == 64 && wg_dk128_width_ok &&
                             wg_dk64_min_kv > 0 && wg_kv_eff >= wg_dk64_min_kv;
        const bool wg_dk128 = (ne00 == 128 && ne20 == 128 && wg_dk128_width_ok &&
                               wg_dk128_min_kv > 0 && wg_kv_eff >= wg_dk128_min_kv) || wg_dk64;
        const int64_t wg_wide_min_kv = props_dev->simd_width == 64
                                     ? ggml_metal_fa_wg_wide_min_kv_w64(ne02 * ne03, ne00, ne20)
                                     : 1024;
        int fa_amd_nwg =
            (wg_wide_head || wg_dk128) && ne01 == 1 &&
            (props_dev->simd_width == 32 || props_dev->simd_width == 64) &&
            (wg_dk128 || (wg_wide_min_kv > 0 && wg_kv_eff >= wg_wide_min_kv)) &&
            TOSH_ENV("TOSH_FA_WG_DISABLE") == NULL ? 32 : 1;

        char fa_amd_wg_pipeline[96];
        if (fa_amd_nwg > 1) {
            snprintf(fa_amd_wg_pipeline, sizeof(fa_amd_wg_pipeline), "%s_wg32", fa_amd_pipeline);
        }

        // sparse: build the compacted index list first, on the same encoder
        ggml_metal_buffer_id bid_amd_idx = bid_tmp;
        if (amd_sparse) {
            bid_amd_idx.offs += ggml_metal_op_flash_attn_ext_extra_tmp(op, props_dev->simd_width);

            ggml_metal_kargs_flash_attn_ext_vec_idx argsi = {
                /*.ne30            =*/ ne30,
                /*.ne31            =*/ ne31,
                /*.ne32            =*/ ne32,
                /*.ne33            =*/ ne33,
                /*.nb31            =*/ nb31,
                /*.nb32            =*/ nb32,
                /*.nb33            =*/ nb33,
                /*.n_kv_max        =*/ amd_n_kv_max,
                /*.n_kv_max_padded =*/ amd_n_kv_pad,
            };

            auto pipei = ggml_metal_library_get_pipeline_flash_attn_ext_vec_idx(lib, op);

            ggml_metal_encoder_set_pipeline(enc, pipei);
            ggml_metal_encoder_set_bytes   (enc, &argsi, sizeof(argsi), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src3,    1);
            ggml_metal_encoder_set_buffer  (enc, bid_amd_idx, 2);

            int nthi = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipei), 256);
            // whole simdgroups only: a partial one loses its slice of the count
            const int nwi = props_dev->simd_width;
            nthi = std::max(nwi, (nthi/nwi)*nwi);

            ggml_metal_encoder_dispatch_threadgroups(enc, ne31, ne32, ne33, nthi, 1, 1);
            ggml_metal_op_concurrency_reset(ctx);
        }

        // Wave64 GQA-shared + multi-token packed decode/verify path with adaptive split-KV.
        // Sparse mode packs only within GQA heads of the same query token (requires ne32 == 1).
        static const bool w64_dec_disable = TOSH_ENV("TOSH_FA_W64_DEC_DISABLE") != nullptr;
        static const int  w64_nwg_env     = []() {
            const char * s = TOSH_ENV("TOSH_FA_W64_NWG");
            return s ? atoi(s) : 0;
        }();
        const bool w64_dec_sparse_ok = !amd_sparse || ne32 == 1;
        const int  w64_gqa           = ne02 / ne12;
        const int  w64_packed_qg     = amd_sparse ? w64_gqa : (ne01 * w64_gqa);
        const bool w64_dec_shape_ok  =
            !has_rows &&
            !(ne01 == 1 && !amd_sparse && wg_kv_eff < 512) &&
            !(ne00 == 64 && ne01 == 1 && wg_kv_eff < 8192) &&
            !(ne00 == 256 && ne01 == 1 && !amd_sparse && w64_gqa <= 4 && ne12 >= 8 && wg_kv_eff >= 8192);
        if (!w64_dec_disable && props_dev->simd_width == 64 && w64_dec_sparse_ok && w64_dec_shape_ok && ne01 <= 32 && w64_packed_qg >= 2) {
            const char * ks = ggml_metal_fa_amd_type_suffix(op->src[1]->type);
            const char * vs = ggml_metal_fa_amd_type_suffix(op->src[2]->type);
            if (ks && vs) {
                const int subw   = (ne00 == 64) ? 16 : ((ne00 <= 320) ? 32 : 64);
                const int bk     = (ne00 <= 320) ? 16 : 8;
                const int bq_max = (ne00 >= 384) ? 8 : 16;

                int bq = 8;
                if (w64_packed_qg == 2 && ne00 != 64 && !fa_amd_turbo_kv) {
                    bq = 2;
                } else if (w64_packed_qg <= 4 && ne00 != 256) {
                    bq = 4;
                } else if (w64_packed_qg <= 8 || bq_max == 8) {
                    bq = 8;
                } else if (ne00 == 128 && !(ne01 == 1 && ne12 <= 2 && w64_packed_qg >= 12)) {
                    // On dk=128, bq=8 (nt=256) keeps 2 TGs/CU to hide barrier latency across tiles.
                    bq = 8;
                } else if (w64_packed_qg >= 12 && ((w64_packed_qg % 16) == 0 || (w64_packed_qg % 16) >= 12)) {
                    bq = 16;
                }
                if (bq > bq_max) {
                    bq = bq_max;
                }

                auto try_gqa_pipe = [&](int bq_try, ggml_metal_pipeline_with_params & out_pipe, char * buf, size_t sz) -> bool {
                    const int nt_try = bq_try * subw;
                    if (nt_try < 64 || (nt_try % 64) != 0) {
                        return false;
                    }
                    if (ne00 != ne20) {
                        snprintf(buf, sz, "kernel_flash_attn_ext_gqa_w64_dk%d_dv%d_q%d_k%s_v%s",
                                 (int) ne00, (int) ne20, bq_try, ks, vs);
                    } else {
                        snprintf(buf, sz, "kernel_flash_attn_ext_gqa_w64_dk%d_q%d_k%s_v%s",
                                 (int) ne00, bq_try, ks, vs);
                    }
                    out_pipe = ggml_metal_fa_amd_pipeline(lib, buf, has_bias_idx);
                    return out_pipe.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(out_pipe) >= nt_try;
                };

                char w64_kname[96];
                ggml_metal_pipeline_with_params w64_pipe = {};
                bool found_pipe = try_gqa_pipe(bq, w64_pipe, w64_kname, sizeof(w64_kname));
                if (!found_pipe && bq == 2) {
                    bq = 4;
                    found_pipe = try_gqa_pipe(bq, w64_pipe, w64_kname, sizeof(w64_kname));
                }
                while (!found_pipe && bq > 2) {
                    bq /= 2;
                    found_pipe = try_gqa_pipe(bq, w64_pipe, w64_kname, sizeof(w64_kname));
                }

                if (found_pipe) {
                    const int nt          = bq * subw;
                    const int pipe_max_th = ggml_metal_pipeline_max_theads_per_threadgroup(w64_pipe);
                    const int n_q_tiles   = amd_sparse
                        ? ((w64_gqa + bq - 1) / bq)
                        : ((ne01 * w64_gqa + bq - 1) / bq);
                    const int grid_x = amd_sparse ? (ne01 * n_q_tiles) : n_q_tiles;
                    const int64_t base_tgs  = (int64_t) grid_x * ne12 * ne03;
                    const int64_t nrows     = (int64_t) ne1 * ne2 * ne3;
                    const size_t  tmp_bytes = ggml_metal_op_flash_attn_ext_extra_tmp(op, props_dev->simd_width);
                    const size_t  per_split = sizeof(float) * (size_t) nrows * (size_t) (ne20 + 2);
                    const int     max_nwg_buf = per_split > 0
                        ? (int) std::min<size_t>(128, tmp_bytes / per_split)
                        : 1;

                    int w64_nwg = 1;
                    if (w64_nwg_env > 0) {
                        w64_nwg = std::max(1, std::min(w64_nwg_env, max_nwg_buf));
                    } else if (TOSH_ENV("TOSH_FA_WG_DISABLE") == nullptr && max_nwg_buf >= 2) {
                        const int64_t min_kv_split  = (bk == 16) ? 64 : 32;
                        const int64_t min_kv_enable = (base_tgs <= 8) ? 512 : (base_tgs <= 32 ? 1024 : 2048);
                        if (wg_kv_eff >= min_kv_enable) {
                            const int lds_bytes  = bk * ((int) ne00 + (int) ne20) * 2 + 12;
                            const int tgs_by_th  = std::max(1, pipe_max_th / nt);
                            const int tgs_by_lds = std::max(1, 65536 / lds_bytes);
                            const int tgs_per_cu = std::min({ tgs_by_th, tgs_by_lds, 6 });
                            const int64_t full_gpu_tgs = 64 * (int64_t) tgs_per_cu;
                            // Target 1 full resident GPU wave (0 tail wave); never split into 2 waves when
                            // base_tgs > full_gpu_tgs/2, which adds reduce overhead without cutting wave count.
                            const int64_t want = full_gpu_tgs / base_tgs;
                            if (want >= 2) {
                                const int64_t by_kv = wg_kv_eff / min_kv_split;
                                const int64_t sp    = std::min<int64_t>({ want, by_kv, (int64_t) max_nwg_buf });
                                if (sp >= 2) {
                                    w64_nwg = (int) sp;
                                }
                            }
                        }
                    }

                    ggml_metal_pipeline_with_params pipe_red = {};
                    if (w64_nwg > 1) {
                        const char * rname = "kernel_flash_attn_ext_reduce_w64";
                        pipe_red = ggml_metal_library_get_pipeline(lib, rname);
                        if (!pipe_red.pipeline) {
                            pipe_red = ggml_metal_library_compile_pipeline(lib, rname, rname, nullptr);
                        }
                        if (!pipe_red.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(pipe_red) < 64) {
                            w64_nwg = 1;
                        }
                    }

                    ggml_metal_kargs_flash_attn_ext_w64_dec dargs = {
                        /*.ne01            =*/ ne01,
                        /*.ne02            =*/ ne02,
                        /*.ne03            =*/ ne03,
                        /*.ne11            =*/ ne11,
                        /*.nb01            =*/ nb01,
                        /*.nb02            =*/ nb02,
                        /*.nb03            =*/ nb03,
                        /*.nb11            =*/ nb11,
                        /*.nb12            =*/ nb12,
                        /*.nb13            =*/ nb13,
                        /*.nb21            =*/ nb21,
                        /*.nb22            =*/ nb22,
                        /*.nb23            =*/ nb23,
                        /*.nb31            =*/ nb31,
                        /*.nb32            =*/ nb32,
                        /*.nb33            =*/ nb33,
                        /*.nb_b1           =*/ has_bias_idx ? (uint64_t) op->src[6]->nb[1] : 0,
                        /*.nb_b2           =*/ has_bias_idx ? (uint64_t) op->src[6]->nb[2] : 0,
                        /*.nb_bi1          =*/ has_bias_idx ? (uint64_t) op->src[7]->nb[1] : 0,
                        /*.ne_12_2         =*/ ne12,
                        /*.ne_12_3         =*/ ne13,
                        /*.ne31            =*/ ne31,
                        /*.ne32            =*/ ne32,
                        /*.ne33            =*/ ne33,
                        /*.ne1             =*/ ne1,
                        /*.ne2             =*/ ne2,
                        /*.ne3             =*/ ne3,
                        /*.gqa             =*/ w64_gqa,
                        /*.n_kv_batch_div  =*/ ne03 / ne13,
                        /*.n_q_tiles       =*/ n_q_tiles,
                        /*.nwg             =*/ w64_nwg,
                        /*.scale           =*/ scale,
                        /*.logit_softcap   =*/ logit_softcap,
                        /*.has_sinks       =*/ has_sinks ? 1 : 0,
                        /*.has_mask        =*/ has_mask ? 1 : 0,
                        /*.n_kv_max_padded =*/ amd_n_kv_pad,
                        /*.n_bias_bins     =*/ has_bias_idx ? (int32_t) op->src[6]->ne[0] : 0,
                    };

                    ggml_metal_encoder_set_pipeline(enc, w64_pipe);
                    ggml_metal_encoder_set_bytes   (enc, &dargs, sizeof(dargs), 0);
                    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
                    ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
                    ggml_metal_encoder_set_buffer  (enc, bid_src2, 3);
                    ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
                    ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
                    ggml_metal_encoder_set_buffer  (enc, w64_nwg > 1 ? bid_tmp : bid_dst, 6);
                    ggml_metal_encoder_set_buffer  (enc, bid_amd_idx, 7);
                    ggml_metal_encoder_set_buffer  (enc, bid_src6, 8);
                    ggml_metal_encoder_set_buffer  (enc, bid_src7, 9);

                    ggml_metal_encoder_dispatch_threadgroups(enc, grid_x, ne12, ne03 * w64_nwg, nt, 1, 1);

                    if (w64_nwg > 1) {
                        ggml_metal_op_concurrency_reset(ctx);

                        ggml_metal_kargs_flash_attn_ext_reduce_w64 rargs = {
                            /*.nrows =*/ (int32_t) nrows,
                            /*.dv    =*/ (int32_t) ne20,
                            /*.nwg   =*/ w64_nwg,
                        };

                        ggml_metal_encoder_set_pipeline(enc, pipe_red);
                        ggml_metal_encoder_set_bytes   (enc, &rargs, sizeof(rargs), 0);
                        ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
                        ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);

                        ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, 64, 1, 1);
                    }

                    return 1;
                }
            }
        }

        auto pipeline = ggml_metal_fa_amd_pipeline(lib, fa_amd_nwg > 1 ? fa_amd_wg_pipeline : fa_amd_pipeline, has_bias_idx);
        if (fa_amd_nwg > 1 &&
            (!pipeline.pipeline ||
             ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < fa_amd_nsg_default*props_dev->simd_width)) {
            GGML_LOG_WARN("%s: %s unavailable or under thread limit; falling back to %s\n",
                          __func__, fa_amd_wg_pipeline, fa_amd_pipeline);
            fa_amd_nwg = 1;
            pipeline = ggml_metal_fa_amd_pipeline(lib, fa_amd_pipeline, has_bias_idx);
        }
        if (pipeline.pipeline && nsg_env > 0 &&
            ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < fa_amd_nsg*props_dev->simd_width &&
            ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) >= fa_amd_nsg_default*props_dev->simd_width) {
            GGML_LOG_WARN("%s: %s nsg override wants %d threads, pipeline allows %d; reverting to default nsg %d\n",
                          __func__, fa_amd_nwg > 1 ? fa_amd_wg_pipeline : fa_amd_pipeline,
                          fa_amd_nsg*props_dev->simd_width,
                          ggml_metal_pipeline_max_theads_per_threadgroup(pipeline),
                          fa_amd_nsg_default);
            fa_amd_nsg = fa_amd_nsg_default;
        }

        // dispatching more threads than the pipeline admits hangs the GPU, and how many
        // it admits depends on the K type's dequant; fall through rather than risk it
        if (!pipeline.pipeline) {
            // a missed instantiation leaves a null pipeline; fall through rather than crash
            GGML_LOG_WARN("%s: %s is not instantiated; using the generic kernels\n",
                          __func__, fa_amd_nwg > 1 ? fa_amd_wg_pipeline : fa_amd_pipeline);
        } else if (ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < fa_amd_nsg*props_dev->simd_width) {
            GGML_LOG_WARN("%s: %s wants %d threads, pipeline allows %d; using the generic kernels\n",
                          __func__, fa_amd_nwg > 1 ? fa_amd_wg_pipeline : fa_amd_pipeline,
                          fa_amd_nsg*props_dev->simd_width,
                          ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
        } else {

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
        ggml_metal_encoder_set_buffer  (enc, bid_src2, 3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
        ggml_metal_encoder_set_buffer  (enc, bid_pad,  6);
        ggml_metal_encoder_set_buffer  (enc, fa_amd_nwg > 1 ? bid_tmp : bid_dst, 7);
        ggml_metal_encoder_set_buffer  (enc, bid_amd_idx, 8);
        ggml_metal_encoder_set_buffer  (enc, bid_src6,    9);
        ggml_metal_encoder_set_buffer  (enc, bid_src7,   10);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03*fa_amd_nwg, props_dev->simd_width, fa_amd_nsg, 1);

        if (fa_amd_nwg > 1) {
            ggml_metal_op_concurrency_reset(ctx);

            ggml_metal_kargs_flash_attn_ext_vec_reduce args0 = { (int32_t) (ne1*ne2*ne3) };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_vec_reduce(lib, op, ne20, fa_amd_nwg);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);

            ggml_metal_encoder_dispatch_threadgroups(enc, ne1*ne2*ne3, 1, 1, 32*fa_amd_nwg, 1, 1);
        }

        return 1;
        }
    }

    // The generic Metal kernels below require extra_kv_f16 scratch (skipped on AMD FA),
    // need K and V to share a type, and do not take indexed bias.
    GGML_ASSERT(props_dev->has_simdgroup_mm || !props_dev->use_fa_amd);
    GGML_ASSERT(!has_bias_idx);
    GGML_ASSERT(op->src[1]->type == op->src[2]->type);

    ggml_metal_buffer_id bid_kv_f16 = bid_tmp;
    bid_kv_f16.offs += ggml_metal_op_flash_attn_ext_extra_tmp(op, props_dev->simd_width);

    // sparse path: gather the finite mask entries into index lists and run the vec kernels over them
    const int n_kv_max_sparse = ggml_metal_op_flash_attn_ext_n_kv_max_sparse(op);
    const bool use_sparse = n_kv_max_sparse > 0;
    const int n_kv_max_padded = use_sparse ? GGML_PAD(n_kv_max_sparse, OP_FLASH_ATTN_EXT_VEC_NCPSG) : 0;

    const bool use_vec = ggml_metal_op_flash_attn_ext_use_vec(op);

    // with kv_rows, the non-vec path gathers the referenced rows into a contiguous buffer of the
    // attention type - quantized KV is first dequantized with the F16 pass
    const bool rows_gather = has_rows && !use_vec;

    // the vec kernels dequantize the KV inline; no need for the F16 dequant pass in the sparse path
    const bool dequant_kv = ggml_metal_op_flash_attn_ext_dequant_kv(op);
    const ggml_type kv_type = dequant_kv ? GGML_TYPE_F16 : op->src[1]->type;

    ggml_metal_buffer_id bid_idx = bid_kv_f16;
    bid_idx.offs += ggml_metal_op_flash_attn_ext_extra_kv_f16(op);

    // contiguous K/V buffers holding the rows referenced by the kv_rows lists
    ggml_metal_buffer_id bid_rows = bid_idx;
    bid_rows.offs += ggml_metal_op_flash_attn_ext_extra_idx(op);

    ggml_metal_buffer_id bid_k = bid_src1;
    ggml_metal_buffer_id bid_v = bid_src2;

    uint64_t nb10_attn = nb10;
    uint64_t nb11_attn = nb11;
    uint64_t nb12_attn = nb12;
    uint64_t nb13_attn = nb13;
    uint64_t nb20_attn = nb20;
    uint64_t nb21_attn = nb21;
    uint64_t nb22_attn = nb22;
    uint64_t nb23_attn = nb23;

    if (dequant_kv) {
        assert(ggml_metal_op_flash_attn_ext_extra_kv_f16(op) != 0);

        const bool v_is_view_of_k = ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);

        const int64_t nblocks1_64 = (ne10/ggml_blck_size(op->src[1]->type))*(int64_t) ne11*ne12*ne13;
        GGML_ASSERT(nblocks1_64 <= INT32_MAX);
        const int32_t nblocks1 = nblocks1_64;

        ggml_metal_buffer_id bid_v_f16 = bid_kv_f16;
        bid_v_f16.offs += ggml_metal_op_flash_attn_ext_kv_f16_k_size(op);

        auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_kv_f16(lib, op);
        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline0), 256);

        // K
        ggml_metal_kargs_flash_attn_ext_kv_f16 args_k = {
            /*.ne0    =*/ ne10,
            /*.ne1    =*/ ne11,
            /*.ne2    =*/ ne12,
            /*.ne3    =*/ ne13,
            /*.nb0    =*/ nb10,
            /*.nb1    =*/ nb11,
            /*.nb2    =*/ nb12,
            /*.nb3    =*/ nb13,
            /*.nblocks =*/ nblocks1,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline0);
        ggml_metal_encoder_set_bytes   (enc, &args_k, sizeof(args_k), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src1,        1);
        ggml_metal_encoder_set_buffer  (enc, bid_kv_f16, 2);

        ggml_metal_encoder_dispatch_threadgroups(enc, (nblocks1 + nth - 1)/nth, 1, 1, nth, 1, 1);

        // V (skip when V is a view of K: the dequantized V is a view of the dequantized K)
        if (!v_is_view_of_k) {
            const int64_t nblocks2_64 = (ne20/ggml_blck_size(op->src[2]->type))*(int64_t) ne21*ne22*ne23;
            GGML_ASSERT(nblocks2_64 <= INT32_MAX);
            const int32_t nblocks2 = nblocks2_64;

            ggml_metal_kargs_flash_attn_ext_kv_f16 args_v = {
                /*.ne0    =*/ ne20,
                /*.ne1    =*/ ne21,
                /*.ne2    =*/ ne22,
                /*.ne3    =*/ ne23,
                /*.nb0    =*/ nb20,
                /*.nb1    =*/ nb21,
                /*.nb2    =*/ nb22,
                /*.nb3    =*/ nb23,
                /*.nblocks =*/ nblocks2,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args_v, sizeof(args_v), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2,        1);
            ggml_metal_encoder_set_buffer  (enc, bid_v_f16,       2);

            ggml_metal_encoder_dispatch_threadgroups(enc, (nblocks2 + nth - 1)/nth, 1, 1, nth, 1, 1);
        }

        // the pad and attention kernels read the dequantized KV
        ggml_metal_op_concurrency_reset(ctx);

        bid_k = bid_kv_f16;
        bid_v = v_is_view_of_k ? bid_k : bid_v_f16;

        // contiguous F16 layout of the dequantized K
        nb10_attn = sizeof(ggml_fp16_t);
        nb11_attn = nb10_attn*ne10;
        nb12_attn = nb11_attn*ne11;
        nb13_attn = nb12_attn*ne12;

        // if V is a view of K, the dequantized V is read from the dequantized K with K's strides
        if (v_is_view_of_k) {
            nb20_attn = nb10_attn;
            nb21_attn = nb11_attn;
            nb22_attn = nb12_attn;
            nb23_attn = nb13_attn;
        } else {
            // contiguous F16 layout of the dequantized V
            nb20_attn = sizeof(ggml_fp16_t);
            nb21_attn = nb20_attn*ne20;
            nb22_attn = nb21_attn*ne21;
            nb23_attn = nb22_attn*ne22;
        }
    }

    if (rows_gather) {
        assert(ggml_metal_op_flash_attn_ext_extra_rows(op) != 0);

        const bool v_is_view_of_k = ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);

        GGML_ASSERT(ne20 % 4 == 0);

        const size_t k_size = GGML_PAD(ggml_row_size(kv_type, ne10)*(size_t) ne11_attn*ne12*ne03, 16);

        ggml_metal_kargs_flash_attn_ext_rows args0 = {
            /*.ne11    =*/ (int32_t) ne11_attn,
            /*.ne_12_2 =*/ ne12,
            /*.ne10    =*/ ne10,
            /*.ne20    =*/ v_is_view_of_k ? 0 : ne20, // the gathered V is a view of the gathered K
            /*.v_off   =*/ k_size,
            /*.nb11    =*/ nb11_attn,
            /*.nb12    =*/ nb12_attn,
            /*.nb21    =*/ nb21_attn,
            /*.nb22    =*/ nb22_attn,
        };

        auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_rows(lib, op, kv_type);
        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline0), 64);

        ggml_metal_encoder_set_pipeline(enc, pipeline0);
        ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_k, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_v, 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(kv_rows), 3);
        ggml_metal_encoder_set_buffer  (enc, bid_rows, 4);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne11_attn, ne03, 1, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);

        // compact layout of the gathered rows: [DK, n_rows, n_head_kv, n_streams]
        bid_k = bid_rows;

        nb10_attn = ggml_type_size(kv_type);
        nb11_attn = nb10_attn*ne10;
        nb12_attn = nb11_attn*ne11_attn;
        nb13_attn = nb12_attn*ne12;

        // if V is a view of K, the gathered V is read from the gathered K with K's strides
        if (v_is_view_of_k) {
            bid_v = bid_k;

            nb20_attn = nb10_attn;
            nb21_attn = nb11_attn;
            nb22_attn = nb12_attn;
            nb23_attn = nb13_attn;
        } else {
            bid_v = bid_rows;
            bid_v.offs += k_size;

            nb20_attn = ggml_type_size(kv_type);
            nb21_attn = nb20_attn*ne20;
            nb22_attn = nb21_attn*ne11_attn;
            nb23_attn = nb22_attn*ne22;
        }
    } else if (has_rows) {
        // the row lists select the rows from the K/V cache shared by all slices
        nb13_attn = 0;
        nb23_attn = 0;
    }

    if (!use_sparse && ggml_metal_op_flash_attn_ext_use_tensor(op, props_dev->has_tensor)) {
        // tensor API kernel
        const int nqptg = ne00 >= 512 ? OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE : OP_FLASH_ATTN_EXT_TENSOR_NQPSG; // queries per threadgroup
        const int ncpsg = OP_FLASH_ATTN_EXT_TENSOR_NCPSG; // cache values per threadgroup
        const int nsg   = OP_FLASH_ATTN_EXT_TENSOR_NSG;

        if (has_mask) {
            assert(ggml_metal_op_flash_attn_ext_extra_blk(op) != 0);

            ggml_metal_kargs_flash_attn_ext_blk args0 = {
                /*.ne01 =*/ ne01,
                /*.ne30 =*/ ne30,
                /*.ne31 =*/ ne31,
                /*.ne32 =*/ ne32,
                /*.ne33 =*/ ne33,
                /*.nb31 =*/ nb31,
                /*.nb32 =*/ nb32,
                /*.nb33 =*/ nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_blk(lib, op, nqptg, ncpsg);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_blk,  2);

            const int32_t nblk1 = ((ne01 + nqptg - 1)/nqptg);
            const int32_t nblk0 = ((ne30 + ncpsg - 1)/ncpsg);

            ggml_metal_encoder_dispatch_threadgroups(enc, nblk0, nblk1, ne32*ne33, 32, 1, 1);

            ggml_metal_op_concurrency_reset(ctx);
        }

        const int32_t ns10 = nb11_attn/nb10_attn;
        const int32_t ns20 = nb21_attn/nb20_attn;

        ggml_metal_kargs_flash_attn_ext args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ (int32_t) ne11_attn,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ has_rows ? ne03 : ne13, // the gathered K/V holds one copy per stream
            /*.ns10          =*/ ns10,
            /*.nb11          =*/ nb11_attn,
            /*.nb12          =*/ nb12_attn,
            /*.nb13          =*/ nb13_attn,
            /*.ns20          =*/ ns20,
            /*.nb21          =*/ nb21_attn,
            /*.nb22          =*/ nb22_attn,
            /*.nb23          =*/ nb23_attn,
            /*.ne31          =*/ ne31,
            /*.ne32          =*/ ne32,
            /*.ne33          =*/ ne33,
            /*.nb31          =*/ nb31,
            /*.nb32          =*/ nb32,
            /*.nb33          =*/ nb33,
            /*.ne1           =*/ ne1,
            /*.ne2           =*/ ne2,
            /*.ne3           =*/ ne3,
            /*.scale         =*/ scale,
            /*.max_bias      =*/ max_bias,
            /*.m0            =*/ m0,
            /*.m1            =*/ m1,
            /*.n_head_log2   =*/ n_head_log2,
            /*.logit_softcap =*/ logit_softcap,
        };

        // shared memory layout: queries (16-bit), scores (float), probabilities (16-bit), row scale (float), rescale flag (int)
        const size_t smem = GGML_PAD(nqptg*ne00*sizeof(ggml_fp16_t) + nqptg*ncpsg*(sizeof(float) + sizeof(ggml_fp16_t)) + nqptg*sizeof(float) + sizeof(int32_t), 16);

        auto pipeline = ggml_metal_library_get_pipeline_flash_attn_ext_tensor(lib, op, has_mask, has_sinks, has_bias, has_scap, kv_type);

        GGML_ASSERT(nsg*32 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
        GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
        ggml_metal_encoder_set_buffer  (enc, bid_blk,  6);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  7);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, ne02, ne03, 32, nsg, 1);
    } else if (!use_sparse && !ggml_metal_op_flash_attn_ext_use_vec(op)) {
        // 8x8 simdgroup kernel
        const int nqptg = OP_FLASH_ATTN_EXT_NQPSG; // queries per threadgroup
        const int ncpsg = OP_FLASH_ATTN_EXT_NCPSG; // cache values per simdgroup

        GGML_ASSERT(nqptg <= 32);
        GGML_ASSERT(nqptg  % 8  == 0);
        GGML_ASSERT(ncpsg  % 32 == 0);

        bool need_sync = false;

        const bool has_kvpad = ne11_attn % ncpsg != 0;

        if (has_kvpad) {
            assert(ggml_metal_op_flash_attn_ext_extra_pad(op) != 0);

            ggml_metal_kargs_flash_attn_ext_pad args0 = {
                /*.ne11    =*/(int32_t) ne11_attn,
                /*.ne_12_2 =*/ne12,
                /*.ne_12_3 =*/(int32_t) ne_12_3_attn,
                /*.nb11    =*/nb11_attn,
                /*.nb12    =*/nb12_attn,
                /*.nb13    =*/nb13_attn,
                /*.nb21    =*/nb21_attn,
                /*.nb22    =*/nb22_attn,
                /*.nb23    =*/nb23_attn,
                /*.ne31    =*/ne31,
                /*.ne32    =*/ne32,
                /*.ne33    =*/ne33,
                /*.nb31    =*/nb31,
                /*.nb32    =*/nb32,
                /*.nb33    =*/nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_pad(lib, op, has_mask, pad_gather_rows, ncpsg);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_k,    1);
            ggml_metal_encoder_set_buffer  (enc, bid_v,    2);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 3);
            ggml_metal_encoder_set_buffer  (enc, bid_pad,  4);
            ggml_metal_encoder_set_buffer  (enc, pad_gather_rows ? ggml_metal_get_buffer_id(kv_rows) : bid_src0, 5);

            assert(ne12 == ne22);
            assert(ne13 == ne23);

            ggml_metal_encoder_dispatch_threadgroups(enc, ncpsg, std::max(ne12, ne32), std::max<int64_t>(ne_12_3_attn, ne33), 32, 1, 1);

            need_sync = true;
        }

        if (has_mask) {
            assert(ggml_metal_op_flash_attn_ext_extra_blk(op) != 0);

            ggml_metal_kargs_flash_attn_ext_blk args0 = {
                /*.ne01 =*/ ne01,
                /*.ne30 =*/ ne30,
                /*.ne31 =*/ ne31,
                /*.ne32 =*/ ne32,
                /*.ne33 =*/ ne33,
                /*.nb31 =*/ nb31,
                /*.nb32 =*/ nb32,
                /*.nb33 =*/ nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_blk(lib, op, nqptg, ncpsg);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_blk,  2);

            const int32_t nblk1 = ((ne01 + nqptg - 1)/nqptg);
            const int32_t nblk0 = ((ne30 + ncpsg - 1)/ncpsg);

            ggml_metal_encoder_dispatch_threadgroups(enc, nblk0, nblk1, ne32*ne33, 32, 1, 1);

            need_sync = true;
        }

        if (need_sync) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        const int need_scratch = (ggml_is_quantized(kv_type) || kv_type == GGML_TYPE_F8_E4M3) ? 1 : 0;

        // shared memory layout (halfs unless noted):
        //   queries/attn/result: Q*(DK + 2*PAD2(DV,64) + 4*C)
        //   quantized KV scratch: 16*32*NSG (only when need_scratch)
        const int64_t dv_pad = GGML_PAD(ne20, 64);

        auto fa_smem = [&](int32_t nsg) -> size_t {
            const size_t smem_half = nqptg*(ne00 + 2*dv_pad + 4*ncpsg) + need_scratch*(16*32*nsg);
            return GGML_PAD(smem_half*sizeof(ggml_fp16_t), 16);
        };

        // simdgroups per threadgroup (a.k.a. warps)
        int32_t nsg = ne00 >= 512 ? 8 : 4;

        // the quantized KV scratch can exceed the threadgroup limit for large heads
        if (fa_smem(nsg) > props_dev->max_theadgroup_memory_size) {
            nsg = 4;
        }

        const size_t smem = fa_smem(nsg);

        const int32_t ns10 = nb11_attn/nb10_attn;
        const int32_t ns20 = nb21_attn/nb20_attn;

        ggml_metal_kargs_flash_attn_ext args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ (int32_t) ne11_attn,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ has_rows ? ne03 : ne13, // the gathered K/V holds one copy per stream
            /*.ns10          =*/ ns10,
            /*.nb11          =*/ nb11_attn,
            /*.nb12          =*/ nb12_attn,
            /*.nb13          =*/ nb13_attn,
            /*.ns20          =*/ ns20,
            /*.nb21          =*/ nb21_attn,
            /*.nb22          =*/ nb22_attn,
            /*.nb23          =*/ nb23_attn,
            /*.ne31          =*/ ne31,
            /*.ne32          =*/ ne32,
            /*.ne33          =*/ ne33,
            /*.nb31          =*/ nb31,
            /*.nb32          =*/ nb32,
            /*.nb33          =*/ nb33,
            /*.ne1           =*/ ne1,
            /*.ne2           =*/ ne2,
            /*.ne3           =*/ ne3,
            /*.scale         =*/ scale,
            /*.max_bias      =*/ max_bias,
            /*.m0            =*/ m0,
            /*.m1            =*/ m1,
            /*.n_head_log2   =*/ n_head_log2,
            /*.logit_softcap =*/ logit_softcap,
        };

        auto pipeline = ggml_metal_library_get_pipeline_flash_attn_ext(lib, op, has_mask, has_sinks, has_bias, has_scap, has_kvpad, nsg, kv_type, ns10, ns20);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
        ggml_metal_encoder_set_buffer  (enc, bid_pad,  6);
        ggml_metal_encoder_set_buffer  (enc, bid_blk,  7);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  8);

        GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, ne02, ne03, 32, nsg, 1);
    } else {
        // vec kernel
        // sparse: the index lists are per query row, so a threadgroup can share KV with Q == 1 only
        auto cfg = use_sparse
                ? ggml_metal_tuning::fa_vec_baseline_cfg((int) ne00, (int) ne20)
                : ggml_metal_tuning::fa_vec_pick(
                          props_dev->gpu_family,
                          (int) op->src[1]->type,
                          (int) ne00, (int) ne20,   // dk, dv (ne00 == dk for FA)
                          ne11, ne01);

        int nqptg = cfg.Q; // queries per threadgroup

        const int ncpsg = OP_FLASH_ATTN_EXT_VEC_NCPSG; // cache values per simdgroup !! sync with kernel template arguments !!
        const int nhptg = 1;                           // heads per threadgroup

        GGML_ASSERT(nqptg <= 32);
        GGML_ASSERT(nqptg == 1 || nqptg == 2 || nqptg == 4);  // only instantiated Q values
        GGML_ASSERT(ncpsg  % 32 == 0);

        bool need_sync = false;

        const bool has_kvpad = !use_sparse && ne11_attn % ncpsg != 0;

        if (use_sparse) {
            assert(ggml_metal_op_flash_attn_ext_extra_idx(op) != 0);

            GGML_ASSERT(ne30 == ne11);

            ggml_metal_kargs_flash_attn_ext_vec_idx args0 = {
                /*.ne30              =*/ ne30,
                /*.ne31              =*/ ne31,
                /*.ne32              =*/ ne32,
                /*.ne33              =*/ ne33,
                /*.nb31              =*/ nb31,
                /*.nb32              =*/ nb32,
                /*.nb33              =*/ nb33,
                /*.n_kv_max          =*/ n_kv_max_sparse,
                /*.n_kv_max_padded   =*/ n_kv_max_padded,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_vec_idx(lib, op);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_idx,  2);

            int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline0), 256);
            // whole simdgroups only: a partial one loses its slice of the count
            const int nw0 = props_dev->simd_width;
            nth = std::max(nw0, (nth/nw0)*nw0);

            ggml_metal_encoder_dispatch_threadgroups(enc, ne31, ne32, ne33, nth, 1, 1);

            need_sync = true;
        }

        if (has_kvpad) {
            assert(ggml_metal_op_flash_attn_ext_extra_pad(op) != 0);

            ggml_metal_kargs_flash_attn_ext_pad args0 = {
                /*.ne11    =*/(int32_t) ne11_attn,
                /*.ne_12_2 =*/ne12,
                /*.ne_12_3 =*/(int32_t) ne_12_3_attn,
                /*.nb11    =*/nb11_attn,
                /*.nb12    =*/nb12_attn,
                /*.nb13    =*/nb13_attn,
                /*.nb21    =*/nb21_attn,
                /*.nb22    =*/nb22_attn,
                /*.nb23    =*/nb23_attn,
                /*.ne31    =*/ne31,
                /*.ne32    =*/ne32,
                /*.ne33    =*/ne33,
                /*.nb31    =*/nb31,
                /*.nb32    =*/nb32,
                /*.nb33    =*/nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_pad(lib, op, has_mask, pad_gather_rows, ncpsg);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_k,    1);
            ggml_metal_encoder_set_buffer  (enc, bid_v,    2);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 3);
            ggml_metal_encoder_set_buffer  (enc, bid_pad,  4);
            ggml_metal_encoder_set_buffer  (enc, pad_gather_rows ? ggml_metal_get_buffer_id(kv_rows) : bid_src0, 5);

            assert(ne12 == ne22);
            assert(ne13 == ne23);

            ggml_metal_encoder_dispatch_threadgroups(enc, ncpsg, std::max(ne12, ne32), std::max<int64_t>(ne_12_3_attn, ne33), 32, 1, 1);

            need_sync = true;
        }

        if (need_sync) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        // note: for simplicity assume the K is larger or equal than V
        GGML_ASSERT(ne10 >= ne20);

        // shared memory layout (halfs unless noted):
        //   queries:      Q*NSG*PAD2(ne00, 128)
        //   attn + mask:  NSG*4*Q*C
        //   results:      2*NSG*Q*PAD2(ne20, 128)
        //   sparse idx:   NSG*C ints (when use_sparse, or when gathering K/V rows)
        //   f8_e4m3 lut:  256 halfs (when kv_type == GGML_TYPE_F8_E4M3)
        const int64_t dk_pad = GGML_PAD(ne00, 128);
        const int64_t dv_pad = GGML_PAD(ne20, 128);

        auto fa_vec_smem = [&](int64_t nsg, int32_t nqptg) -> size_t {
            const size_t smem_half = (size_t) (dk_pad + 4*ncpsg + 2*dv_pad)*nqptg*nsg;
            return GGML_PAD(
                smem_half*sizeof(ggml_fp16_t) +
                ((use_sparse || has_rows) ? (size_t) nsg*ncpsg*sizeof(int) : 0) +
                (kv_type == GGML_TYPE_F8_E4M3 ? 256*sizeof(ggml_fp16_t) : 0),
                16);
        };

        int64_t nsg = 1;

        // workgroups
        // each workgroup handles nsg*nkpsg cache values
        int32_t nwg = 1;
        if (use_sparse) {
            if (ne01 > 32) {
                // large sparse batch
                nwg = 1;
                nsg = 1;
                if (n_kv_max_padded == 640) {
                    nsg = 4; // 640 % (4*32) == 0
                } else {
                    while (2*nwg*nsg*ncpsg < n_kv_max_padded && nsg < 4) {
                        nsg *= 2;
                    }
                }
            } else {
                // small sparse batch
                nwg = 32;
                nsg = 1;
                while (2*nwg*nsg*ncpsg < n_kv_max_padded && nsg < 4) {
                    nsg *= 2;
                }
            }
        } else {
            nwg = 32;
            nsg = 1;
            while (2*nwg*nsg*ncpsg < ne11_attn && nsg < 4) {
                nsg *= 2;
            }
        }

        // fall back to baseline (Q=1) if the tuned config exceeds threadgroup memory
        if (fa_vec_smem(nsg, nqptg) > props_dev->max_theadgroup_memory_size) {
            cfg   = ggml_metal_tuning::fa_vec_baseline_cfg((int) ne00, (int) ne20);
            nqptg = cfg.Q;  // = 1
        }

        const int32_t ns10 = nb11_attn/nb10_attn;
        const int32_t ns20 = nb21_attn/nb20_attn;

        ggml_metal_kargs_flash_attn_ext_vec args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ use_sparse ? n_kv_max_padded : (int32_t) ne11_attn,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ has_rows ? ne03 : ne13,
            /*.ns10          =*/ ns10,
            /*.nb11          =*/ nb11_attn,
            /*.nb12          =*/ nb12_attn,
            /*.nb13          =*/ nb13_attn,
            /*.ns20          =*/ ns20,
            /*.nb21          =*/ nb21_attn,
            /*.nb22          =*/ nb22_attn,
            /*.nb23          =*/ nb23_attn,
            /*.ne31          =*/ ne31,
            /*.ne32          =*/ ne32,
            /*.ne33          =*/ ne33,
            /*.nb31          =*/ nb31,
            /*.nb32          =*/ nb32,
            /*.nb33          =*/ nb33,
            /*.ne1           =*/ ne1,
            /*.ne2           =*/ ne2,
            /*.ne3           =*/ ne3,
            /*.scale         =*/ scale,
            /*.max_bias      =*/ max_bias,
            /*.m0            =*/ m0,
            /*.m1            =*/ m1,
            /*.n_head_log2   =*/ n_head_log2,
            /*.logit_softcap =*/ logit_softcap,
            /*.n_kv_max_padded =*/ n_kv_max_padded,
        };

        auto pipeline = ggml_metal_library_get_pipeline_flash_attn_ext_vec(lib, op, has_mask, has_sinks, has_bias, has_scap, has_kvpad, use_sparse, has_rows, nqptg, cfg.NE, nsg, nwg, kv_type, ns10, ns20);

        GGML_ASSERT(nsg*32 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
        ggml_metal_encoder_set_buffer  (enc, use_sparse ? bid_idx : (has_rows ? ggml_metal_get_buffer_id(kv_rows) : bid_src0), 8);

        const size_t smem = fa_vec_smem(nsg, nqptg);

        GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

        if (nwg == 1) {
            // using 1 workgroup -> write the result directly into dst
            ggml_metal_encoder_set_buffer(enc, bid_pad, 6);
            ggml_metal_encoder_set_buffer(enc, bid_dst, 7);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, (ne02 + nhptg - 1)/nhptg, ne03*nwg, 32, nsg, 1);
        } else {
            // sanity checks
            assert(ggml_metal_op_flash_attn_ext_extra_tmp(op, props_dev->simd_width) != 0);

            GGML_ASSERT(ne01*ne02*ne03 == ne1*ne2*ne3);
            GGML_ASSERT((uint64_t)ne1*ne2*ne3 <= (1u << 31));

            // write the results from each workgroup into a temp buffer
            ggml_metal_encoder_set_buffer(enc, bid_pad, 6);
            ggml_metal_encoder_set_buffer(enc, bid_tmp, 7);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, (ne02 + nhptg - 1)/nhptg, ne03*nwg, 32, nsg, 1);

            // sync the 2 kernels
            ggml_metal_op_concurrency_reset(ctx);

            // reduce the results from the workgroups
            {
                const int32_t nrows = ne1*ne2*ne3;

                ggml_metal_kargs_flash_attn_ext_vec_reduce args0 = {
                    nrows,
                };

                auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_vec_reduce(lib, op, ne20, nwg);

                ggml_metal_encoder_set_pipeline(enc, pipeline0);
                ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
                ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
                ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);

                ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, 32*nwg, 1, 1);
            }
        }
    }

    return 1;
}

int ggml_metal_op_bin(ggml_metal_op_t ctx, int idx) {
    {
        ggml_tensor * op = ctx->node(idx);
        ggml_metal_buffer_id bid_peers[3];
        bool peer_f16 = false;
        int n_peers = 0;
        ggml_tensor * self_src = nullptr;
        ggml_tensor * res_src  = nullptr;
        if (op->op == GGML_OP_ADD) {
            n_peers = ggml_metal_fb_residual_take_n_ex(ctx->dev, op->src[0], bid_peers, 3, &peer_f16);
            if (n_peers > 0) {
                self_src = op->src[0];
                res_src  = op->src[1];
            } else {
                n_peers = ggml_metal_fb_residual_take_n_ex(ctx->dev, op->src[1], bid_peers, 3, &peer_f16);
                if (n_peers > 0) {
                    self_src = op->src[1];
                    res_src  = op->src[0];
                }
            }
        }
        if (n_peers >= 1 && n_peers <= 3) {
            // fold the following RMS_NORM + weight MUL into the residual sum when rms is single-use
            static int fuse_rms = -1;
            if (fuse_rms < 0) { const char * e = getenv("TOSH_MGPU_FB_RMS"); fuse_rms = (e && e[0] == '0') ? 0 : 1; }
            ggml_tensor * rms = idx + 2 < ctx->n_nodes() ? ctx->node(idx + 1) : nullptr;
            ggml_tensor * mul = idx + 2 < ctx->n_nodes() ? ctx->node(idx + 2) : nullptr;
            ggml_tensor * w   = (mul != nullptr && mul->op == GGML_OP_MUL)
                ? (mul->src[0] == rms ? mul->src[1] : (mul->src[1] == rms ? mul->src[0] : nullptr))
                : nullptr;
            bool fuse = fuse_rms && rms != nullptr && mul != nullptr && w != nullptr && w != rms &&
                        rms->op == GGML_OP_RMS_NORM && rms->src[0] == op && ggml_is_contiguous(rms) &&
                        (rms->flags & GGML_TENSOR_FLAG_COMPUTE) && (mul->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                        !(rms->flags & GGML_TENSOR_FLAG_OUTPUT) && ctx->has_n_uses(idx + 1, 1) &&
                        ggml_is_contiguous(mul) && mul->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(w) && w->ne[0] == op->ne[0] && ggml_nrows(w) == 1 &&
                        ggml_are_same_shape(mul, op) && op->ne[0] % 4 == 0 &&
                        ggml_metal_get_buffer_id(w).offs % 16 == 0 &&
                        ggml_metal_get_buffer_id(mul).offs % 16 == 0 &&
                        (!ggml_metal_ranges_overlap(op,  self_src) || op->data  == self_src->data) &&
                        (!ggml_metal_ranges_overlap(op,  res_src)  || op->data  == res_src->data)  &&
                        (!ggml_metal_ranges_overlap(mul, self_src) || mul->data == self_src->data) &&
                        (!ggml_metal_ranges_overlap(mul, res_src)  || mul->data == res_src->data)  &&
                        !ggml_metal_ranges_overlap(mul, op) &&
                        !ggml_metal_ranges_overlap(w, op) && !ggml_metal_ranges_overlap(w, mul);
            auto prms = fuse ? ggml_metal_device_pipeline_add_rms_mul(ctx->dev, n_peers, peer_f16)
                             : ggml_metal_pipeline_with_params{};
            if (prms.pipeline != nullptr) {
                for (int i = 1; i < 3; ++i) {
                    if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
                        ggml_metal_op_concurrency_reset(ctx);
                        break;
                    }
                }
                const uint32_t n4   = (uint32_t) (op->ne[0] / 4);
                const uint32_t ne00 = (uint32_t) op->ne[0];
                float eps;
                memcpy(&eps, rms->op_params, sizeof(float));
                const int nw   = ggml_metal_device_get_props(ctx->dev)->simd_width;
                const int nmax = ggml_metal_pipeline_max_theads_per_threadgroup(prms);
                int nth = nw;
                while (nth < (int) n4 && nth < nmax) {
                    nth *= 2;
                }
                nth = std::min(nth, nmax);
                nth = std::min(nth, ((int) n4 + nw - 1) / nw * nw);
                ggml_metal_encoder_set_pipeline(ctx->enc, prms);
                ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(self_src), 0);
                for (int p = 0; p < n_peers; ++p) {
                    ggml_metal_encoder_set_buffer(ctx->enc, bid_peers[p], p + 1);
                }
                ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(res_src), n_peers + 1);
                ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(op),      n_peers + 2);
                ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(w),       n_peers + 3);
                ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(mul),     n_peers + 4);
                ggml_metal_encoder_set_bytes   (ctx->enc, (void *) &n4,   sizeof(n4),        n_peers + 5);
                ggml_metal_encoder_set_bytes   (ctx->enc, (void *) &eps,  sizeof(eps),       n_peers + 6);
                ggml_metal_encoder_set_bytes   (ctx->enc, (void *) &ne00, sizeof(ne00),      n_peers + 7);
                ggml_metal_encoder_set_threadgroup_memory_size(ctx->enc, 64 * sizeof(float), 0);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) ggml_nrows(op), 1, 1, nth, 1, 1);
                return 3;
            }
            uint32_t n4 = (uint32_t) (ggml_nelements(op) / 4);
            auto pl = ggml_metal_device_pipeline_add_dst(ctx->dev, n_peers, peer_f16);
            GGML_ASSERT(pl.pipeline != nullptr);
            ggml_metal_encoder_set_pipeline(ctx->enc, pl);
            ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(self_src), 0);
            for (int p = 0; p < n_peers; ++p) {
                ggml_metal_encoder_set_buffer(ctx->enc, bid_peers[p], p + 1);
            }
            ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(res_src), n_peers + 1);
            ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(op),      n_peers + 2);
            ggml_metal_encoder_set_bytes   (ctx->enc, &n4, sizeof(n4),                   n_peers + 3);
            ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (n4 + 255) / 256, 1, 1, 256, 1, 1);
            return 1;
        }
    }

    int n_fuse = 1;
    const ggml_metal_fusion * fusion = nullptr;

    const bool use_fusion = ctx->use_fusion();

    if (use_fusion) {
        int n = 1;
        fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        n_fuse = n;

        // snake activation autofuse: mul -> sin -> sqr -> mul -> add
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SNAKE) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_snake_fused(ctx, idx);
        }

        // MoE output reduction: experts * weights -> weighted sum
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MOE_REDUCE) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_moe_reduce(ctx, idx);
        }

        // MUL + L2_NORM + SCALE
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_L2_NORM_SCALE) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_l2_norm(ctx, idx);
        }

        // Plain residual ADD + RMS_NORM + MUL (n_peers == 0)
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_ADD_RMS_NORM_MUL) {
            auto prms = ggml_metal_device_pipeline_add_rms_mul(ctx->dev, 0, false);
            ggml_tensor * add_op = ctx->node(idx);
            const uint32_t n4    = (uint32_t) (add_op->ne[0] / 4);
            const int64_t  nrows = ggml_nrows(add_op);
            const int      nw    = ggml_metal_device_get_props(ctx->dev)->simd_width;
            const int      nmax  = prms.pipeline != nullptr
                ? std::min(ggml_metal_pipeline_max_theads_per_threadgroup(prms), nw * nw)
                : 0;
            // Enforce the 2-pass row cap against the pipeline's actual max threadgroup size.
            if (prms.pipeline != nullptr && nw > 0 && nmax >= nw &&
                ((int64_t) n4 <= 2 * (int64_t) nmax || nrows <= 64)) {
                ctx->count_fusions(fusion);
                if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
                    GGML_LOG_DEBUG("%s: fuse: ADD + RMS_NORM + MUL\n", __func__);
                }
                for (int i = 1; i < 3; ++i) {
                    if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
                        ggml_metal_op_concurrency_reset(ctx);
                        break;
                    }
                }
                ggml_tensor * rms   = ctx->node(idx + 1);
                ggml_tensor * mul   = ctx->node(idx + 2);
                ggml_tensor * w     = mul->src[0] == rms ? mul->src[1] : mul->src[0];
                const uint32_t ne00 = (uint32_t) add_op->ne[0];
                float eps;
                memcpy(&eps, rms->op_params, sizeof(float));
                int nth = nw;
                while ((int64_t) nth < (int64_t) n4 && nth < nmax) {
                    nth *= 2;
                }
                nth = std::min(nth, nmax);
                nth = (int) std::min<int64_t>(nth, (((int64_t) n4 + nw - 1) / nw) * nw);
                nth = std::max(nw, (nth / nw) * nw);
                ggml_metal_encoder_set_pipeline(ctx->enc, prms);
                ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(add_op->src[0]), 0);
                ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(add_op->src[1]), 1);
                ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(add_op),         2);
                ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(w),              3);
                ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(mul),            4);
                ggml_metal_encoder_set_bytes   (ctx->enc, (void *) &n4,   sizeof(n4),               5);
                ggml_metal_encoder_set_bytes   (ctx->enc, (void *) &eps,  sizeof(eps),              6);
                ggml_metal_encoder_set_bytes   (ctx->enc, (void *) &ne00, sizeof(ne00),             7);
                ggml_metal_encoder_set_threadgroup_memory_size(ctx->enc, (size_t) std::max(64, nw) * sizeof(float), 0);
                ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) nrows, 1, 1, nth, 1, 1);
                return 3;
            }
            fusion = nullptr;
            n_fuse = 1;
        }
    }

    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int debug_fusion = ggml_metal_fusion_info_debug(ctx->finfo);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous_rows(op->src[1]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_bin args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.offs =*/ 0,
        /*.o1   =*/ { bid_src1.offs },
    };

    // c[0] = add(a,    b[0])
    // c[1] = add(c[0], b[1])
    // c[2] = add(c[1], b[2])
    // ...
    if (use_fusion && fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_ADD_CHAIN) {
        // the offsets of the fused addends are relative to the start of the src1 buffer
        for (int i = 1; i < n_fuse; i++) {
            args.o1[i] = ggml_metal_get_buffer_id(ctx->node(idx + i)->src[1]).offs;
        }

        ctx->count_fusions(fusion);

        if (debug_fusion > 1) {
            GGML_LOG_DEBUG("%s: fuse: ADD x %d\n", __func__, n_fuse);
        }
    }

    // the offsets of src1 and all fused buffers are relative to the start of the src1 buffer
    bid_src1.offs = 0;

    struct ggml_metal_pipeline_with_params pipeline;

    pipeline = ggml_metal_library_get_pipeline_bin(lib, op, n_fuse);

    if (n_fuse > 1) {
        bid_dst = ggml_metal_get_buffer_id(ctx->node(idx + n_fuse - 1));

        for (int i = 1; i < n_fuse; ++i) {
            if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
                ggml_metal_op_concurrency_reset(ctx);

                break;
            }
        }
    }

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne10 = ne10/4;
        args.ne0  = ne0/4;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  3);

    if (pipeline.cnt) {
        const int nth = MIN(256, args.ne0);

        ggml_metal_encoder_dispatch_threadgroups(enc, (args.ne0 + nth - 1)/nth, ggml_nrows(op), 1, nth, 1, 1);
    } else {
        const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        int nth = 1;

        while (2*nth < args.ne0 && nth < nth_max) {
            nth *= 2;
        }

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);
    }

    return n_fuse;
}

int ggml_metal_op_silu_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    auto pipeline = ggml_metal_library_get_pipeline_silu_back(lib, op);

    const int64_t ne = ggml_nelements(op);

    ggml_metal_kargs_silu_back args = {
        /*.ne =*/ ne,
    };

    int arg_idx{0};

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), arg_idx++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), arg_idx++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), arg_idx++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), arg_idx++);

    const int nth = std::min<int64_t>(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne);
    const int64_t n = (ne + nth - 1) / nth;

    ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_l2_norm(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    // handles KV_NORM_STORE (L2_NORM + SCALE + SET_ROWS) and [MUL +] L2_NORM + SCALE [+ MUL(tau)]
    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_KV_NORM_STORE) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_kv_norm_store(ctx, idx, n, true);
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_L2_NORM_SCALE) {
            const bool has_mul = op->op == GGML_OP_MUL;
            if (!has_mul) {
                ctx->count_fusions(fusion);
            }

            const ggml_tensor * l2   = has_mul ? ctx->node(idx + 1) : op;
            const ggml_tensor * sc   = has_mul ? ctx->node(idx + 2) : ctx->node(idx + 1);
            const bool has_tau       = (n == (has_mul ? 4 : 3));
            const ggml_tensor * tm   = has_tau ? ctx->node(idx + n - 1) : nullptr;
            const ggml_tensor * dst  = has_tau ? tm : sc;
            const ggml_tensor * src0 = has_mul ? op->src[0] : l2->src[0];
            const ggml_tensor * src1 = has_mul ? op->src[1] : src0;
            const ggml_tensor * src2 = has_tau ? (tm->src[0] == sc ? tm->src[1] : tm->src[0]) : src0;

            const ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(src0);
            const ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(src1);
            const ggml_metal_buffer_id bid_src2 = ggml_metal_get_buffer_id(src2);
            const ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(dst);

            const bool c4 = (src0->ne[0] % 4 == 0) &&
                            (bid_src0.offs % 16 == 0) && (src0->nb[1] % 16 == 0) && (src0->ne[2] == 1 || src0->nb[2] % 16 == 0) && (src0->ne[3] == 1 || src0->nb[3] % 16 == 0) &&
                            (bid_dst.offs  % 16 == 0) && (dst->nb[1]  % 16 == 0) && (dst->ne[2]  == 1 || dst->nb[2]  % 16 == 0) && (dst->ne[3]  == 1 || dst->nb[3]  % 16 == 0) &&
                            (!has_mul || ((bid_src1.offs % 16 == 0) && (src1->nb[1] % 16 == 0) && (src1->ne[2] == 1 || src1->nb[2] % 16 == 0) && (src1->ne[3] == 1 || src1->nb[3] % 16 == 0)));

            const int32_t ne00 = c4 ? (int32_t) (src0->ne[0] / 4) : (int32_t) src0->ne[0];
            const ggml_metal_device_props * props = ggml_metal_device_get_props(ctx->dev);
            const bool use_1sg = ne00 <= props->simd_width;

            const char * kname = use_1sg
                ? (c4 ? "kernel_l2_norm_scale_f32_4_1sg" : "kernel_l2_norm_scale_f32_1sg")
                : (c4 ? "kernel_l2_norm_scale_f32_4"     : "kernel_l2_norm_scale_f32");
            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }

            ggml_metal_kargs_l2_norm_scale sargs = {
                /*.ne00      =*/ ne00,
                /*.ne01      =*/ (int32_t) src0->ne[1],
                /*.ne02      =*/ (int32_t) src0->ne[2],
                /*.ne03      =*/ (int32_t) src0->ne[3],
                /*.nb01      =*/ src0->nb[1],
                /*.nb02      =*/ src0->nb[2],
                /*.nb03      =*/ src0->nb[3],
                /*.ne11      =*/ (int32_t) src1->ne[1],
                /*.ne12      =*/ (int32_t) src1->ne[2],
                /*.ne13      =*/ (int32_t) src1->ne[3],
                /*.nb11      =*/ src1->nb[1],
                /*.nb12      =*/ src1->nb[2],
                /*.nb13      =*/ src1->nb[3],
                /*.nb1       =*/ dst->nb[1],
                /*.nb2       =*/ dst->nb[2],
                /*.nb3       =*/ dst->nb[3],
                /*.eps       =*/ ggml_get_op_params_f32(l2, 0),
                /*.out_scale =*/ ggml_get_op_params_f32(sc, 0),
                /*.has_mul   =*/ has_mul ? 1 : 0,
                /*.has_tau   =*/ has_tau ? 1 : 0,
                /*.ne21      =*/ (int32_t) src2->ne[1],
                /*.ne22      =*/ (int32_t) src2->ne[2],
                /*.ne23      =*/ (int32_t) src2->ne[3],
                /*.pad0      =*/ 0,
                /*.nb21      =*/ src2->nb[1],
                /*.nb22      =*/ src2->nb[2],
                /*.nb23      =*/ src2->nb[3],
            };

            int nth = props->simd_width;
            if (!use_1sg) {
                const int nmax = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline),
                                          props->simd_width * props->simd_width);
                while (nth < ne00 && nth < nmax) {
                    nth *= 2;
                }
                nth = std::max(props->simd_width, (std::min(nth, nmax) / props->simd_width) * props->simd_width);
            }

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &sargs, sizeof(sargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 3);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  4);
            if (!use_1sg) {
                ggml_metal_encoder_set_threadgroup_memory_size(enc, (size_t) props->simd_width * sizeof(float), 0);
            }
            ggml_metal_encoder_dispatch_threadgroups(enc, sargs.ne01, sargs.ne02, sargs.ne03, nth, 1, 1);

            return n;
        }
    }

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    float eps;
    memcpy(&eps, op->op_params, sizeof(float));

    ggml_metal_kargs_l2_norm args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
        /*.eps   =*/ eps,
    };

    auto pipeline = ggml_metal_library_get_pipeline_l2_norm(lib, op);

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne0  = ne0/4;
    }

    const int sgw = ggml_metal_device_get_props(ctx->dev)->simd_width;
    const int nmax = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), sgw * sgw);
    int nth = sgw;

    while (nth < args.ne00 && nth < nmax) {
        nth *= 2;
    }

    nth = std::max(sgw, (std::min(nth, nmax) / sgw) * sgw);

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_group_norm(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t ngrp = ((const int32_t *) op->op_params)[0];

    float eps;
    memcpy(&eps, op->op_params + 1, sizeof(float));

    ggml_metal_kargs_group_norm args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.ngrp =*/ ngrp,
        /*.eps  =*/ eps,
    };

    auto pipeline = ggml_metal_library_get_pipeline_group_norm(lib, op);

    const int nth = ggml_metal_device_get_props(ctx->dev)->simd_width;
    //while (nth < ne00/4 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
    //    nth *= 2;
    //}

    //nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    //nth = std::min(nth, ne00/4);

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ngrp, 1, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_norm(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool use_fusion = ctx->use_fusion();

    const int debug_fusion = ggml_metal_fusion_info_debug(ctx->finfo);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float eps;
    memcpy(&eps, op->op_params, sizeof(float));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_norm args = {
        /*.ne00   =*/ ne00,
        /*.ne00_t =*/ ne00 % 4 == 0 ? ne00/4 : ne00,
        /*.nb1    =*/ nb1,
        /*.nb2    =*/ nb2,
        /*.nb3    =*/ nb3,
        /*.eps    =*/ eps,
        /*.nef1   =*/ { ne01 },
        /*.nef2   =*/ { ne02 },
        /*.nef3   =*/ { ne03 },
        /*.nbf1   =*/ { nb01 },
        /*.nbf2   =*/ { nb02 },
        /*.nbf3   =*/ { nb03 },
        /*.scale =*/ 1.0f,
    };

    int n_fuse = 1;
    bool fused_norm_scale = false;

    ggml_metal_buffer_id bid_fuse[2] = { bid_src0, bid_src0 };

    // d[0] = norm(a)
    // d[1] = mul(d[0], b) or scale(d[0])
    // d[2] = add(d[1], c)
    if (use_fusion) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_ATTN_RES_MIX_NORM) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_attn_res_mix_norm(ctx, idx, n, true);
        }

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_ATTN_RES_MIX) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_attn_res_mix(ctx, idx, n, true);
        }

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_KV_NORM_STORE) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_kv_norm_store(ctx, idx, n, false);
        }

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_RMS_NORM_MUL_ROPE) {
            ctx->count_fusions(fusion);

            const ggml_tensor * mw = ctx->node(idx + 1);
            const ggml_tensor * rp = ctx->node(idx + 2);
            const ggml_tensor * x  = op->src[0];
            const ggml_tensor * w  = mw->src[0] == op ? mw->src[1] : mw->src[0];

            const int32_t * rparams = (const int32_t *) rp->op_params;
            float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
            memcpy(&freq_base,   rparams +  5, sizeof(float));
            memcpy(&freq_scale,  rparams +  6, sizeof(float));
            memcpy(&ext_factor,  rparams +  7, sizeof(float));
            memcpy(&attn_factor, rparams +  8, sizeof(float));
            memcpy(&beta_fast,   rparams +  9, sizeof(float));
            memcpy(&beta_slow,   rparams + 10, sizeof(float));

            ggml_metal_kargs_rms_norm_mul_rope rargs = {
                /*.ne00        =*/ (int32_t) x->ne[0],
                /*.ne01        =*/ (int32_t) x->ne[1],
                /*.ne02        =*/ (int32_t) x->ne[2],
                /*.ne03        =*/ (int32_t) x->ne[3],
                /*.nb01        =*/ x->nb[1],
                /*.nb02        =*/ x->nb[2],
                /*.nb03        =*/ x->nb[3],
                /*.w_ne1       =*/ (int32_t) w->ne[1],
                /*.w_ne2       =*/ (int32_t) w->ne[2],
                /*.w_ne3       =*/ (int32_t) w->ne[3],
                /*.pad0        =*/ 0,
                /*.nb_w1       =*/ w->nb[1],
                /*.nb_w2       =*/ w->nb[2],
                /*.nb_w3       =*/ w->nb[3],
                /*.nb1         =*/ rp->nb[1],
                /*.nb2         =*/ rp->nb[2],
                /*.nb3         =*/ rp->nb[3],
                /*.eps         =*/ eps,
                /*.n_dims      =*/ rparams[1],
                /*.n_offs      =*/ rparams[15],
                /*.n_ctx_orig  =*/ rparams[4],
                /*.freq_base   =*/ freq_base,
                /*.freq_scale  =*/ freq_scale,
                /*.ext_factor  =*/ ext_factor,
                /*.attn_factor =*/ attn_factor,
                /*.beta_fast   =*/ beta_fast,
                /*.beta_slow   =*/ beta_slow,
                /*.sect_0      =*/ rparams[11],
                /*.sect_1      =*/ rparams[12],
                /*.sect_2      =*/ rparams[13],
                /*.sect_3      =*/ rparams[14],
                /*.has_src2    =*/ rp->src[2] != nullptr ? 1 : 0,
                /*.pad1        =*/ 0,
            };

            auto pipeline = ggml_metal_library_get_pipeline_rms_norm_mul_rope(lib, rp);
            const int nth = ggml_metal_device_get_props(ctx->dev)->simd_width;

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &rargs, sizeof(rargs), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),         1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),         2);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rp->src[1]), 3);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rp->src[2] ? rp->src[2] : x), 4);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rp),        5);
            ggml_metal_encoder_dispatch_threadgroups(enc, (int) x->ne[1], (int) x->ne[2], (int) x->ne[3], nth, 1, 1);

            return n;
        }

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_NORM_MUL_GATED) {
            ctx->count_fusions(fusion);

            const bool is_glu = n == 3;
            const ggml_tensor * mw = ctx->node(idx + 1);
            const ggml_tensor * mg = ctx->node(idx + n - 1);
            const ggml_tensor * x  = op->src[0];
            const ggml_tensor * w  = mw->src[0] == op ? mw->src[1] : mw->src[0];
            const ggml_tensor * z  = is_glu
                ? (mg->src[0] == mw ? mg->src[1] : mg->src[0])
                : ctx->node(idx + 2)->src[0];
            const int is_silu = is_glu
                ? 1
                : (ggml_get_unary_op(ctx->node(idx + 2)) == GGML_UNARY_OP_SILU ? 1 : 0);

            const ggml_metal_buffer_id bid_x = ggml_metal_get_buffer_id(x);
            const ggml_metal_buffer_id bid_w = ggml_metal_get_buffer_id(w);
            const ggml_metal_buffer_id bid_z = ggml_metal_get_buffer_id(z);
            const ggml_metal_buffer_id bid_d = ggml_metal_get_buffer_id(mg);

            const bool c4 = (x->ne[0] % 4 == 0) &&
                            (bid_x.offs % 16 == 0) && (x->ne[1]  == 1 || x->nb[1]  % 16 == 0) && (x->ne[2]  == 1 || x->nb[2]  % 16 == 0) && (x->ne[3]  == 1 || x->nb[3]  % 16 == 0) &&
                            (bid_w.offs % 16 == 0) && (w->ne[1]  == 1 || w->nb[1]  % 16 == 0) && (w->ne[2]  == 1 || w->nb[2]  % 16 == 0) && (w->ne[3]  == 1 || w->nb[3]  % 16 == 0) &&
                            (bid_z.offs % 16 == 0) && (z->ne[1]  == 1 || z->nb[1]  % 16 == 0) && (z->ne[2]  == 1 || z->nb[2]  % 16 == 0) && (z->ne[3]  == 1 || z->nb[3]  % 16 == 0) &&
                            (bid_d.offs % 16 == 0) && (mg->ne[1] == 1 || mg->nb[1] % 16 == 0) && (mg->ne[2] == 1 || mg->nb[2] % 16 == 0) && (mg->ne[3] == 1 || mg->nb[3] % 16 == 0);

            const int32_t ne00_t = c4 ? (int32_t) (x->ne[0] / 4) : (int32_t) x->ne[0];
            const ggml_metal_device_props * props = ggml_metal_device_get_props(ctx->dev);
            const bool use_1sg = ne00_t <= props->simd_width;

            const char * kname = use_1sg
                ? (c4 ? "kernel_rms_norm_mul_gated_f32_4_1sg" : "kernel_rms_norm_mul_gated_f32_1sg")
                : (c4 ? "kernel_rms_norm_mul_gated_f32_4"     : "kernel_rms_norm_mul_gated_f32");
            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }

            ggml_metal_kargs_norm_mul_gated gargs = {
                /*.ne00    =*/ ne00_t,
                /*.d_orig  =*/ (int32_t) x->ne[0],
                /*.is_silu =*/ is_silu,
                /*.w_ne1   =*/ (int32_t) w->ne[1],
                /*.w_ne2   =*/ (int32_t) w->ne[2],
                /*.w_ne3   =*/ (int32_t) w->ne[3],
                /*.nb_x1   =*/ x->nb[1],
                /*.nb_x2   =*/ x->nb[2],
                /*.nb_x3   =*/ x->nb[3],
                /*.nb_w1   =*/ w->nb[1],
                /*.nb_w2   =*/ w->nb[2],
                /*.nb_w3   =*/ w->nb[3],
                /*.nb_z1   =*/ z->nb[1],
                /*.nb_z2   =*/ z->nb[2],
                /*.nb_z3   =*/ z->nb[3],
                /*.nb_d1   =*/ mg->nb[1],
                /*.nb_d2   =*/ mg->nb[2],
                /*.nb_d3   =*/ mg->nb[3],
                /*.eps     =*/ eps,
            };

            int nth = props->simd_width;
            if (!use_1sg) {
                const int nmax = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline),
                                          props->simd_width * props->simd_width);
                while (nth < ne00_t && nth < nmax) {
                    nth *= 2;
                }
                nth = std::max(props->simd_width, (std::min(nth, nmax) / props->simd_width) * props->simd_width);
            }

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &gargs, sizeof(gargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_x, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_w, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_z, 3);
            ggml_metal_encoder_set_buffer  (enc, bid_d, 4);
            if (!use_1sg) {
                ggml_metal_encoder_set_threadgroup_memory_size(enc, (size_t) props->simd_width * sizeof(float), 0);
            }
            ggml_metal_encoder_dispatch_threadgroups(enc, (int) x->ne[1], (int) x->ne[2], (int) x->ne[3], nth, 1, 1);

            return n;
        }

        if (fusion && (ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_NORM_MUL || ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_NORM_MUL_ADD)) {
            n_fuse = n;

            ctx->count_fusions(fusion);

            for (int i = 1; i < n_fuse; i++) {
                const ggml_tensor * fn = ctx->node(idx + i);
                const ggml_tensor * fs = fn->src[0] == ctx->node(idx + i - 1) ? fn->src[1] : fn->src[0];

                bid_fuse[i - 1] = ggml_metal_get_buffer_id(fs);

                args.nef1[i] = fs->ne[1];
                args.nef2[i] = fs->ne[2];
                args.nef3[i] = fs->ne[3];

                args.nbf1[i] = fs->nb[1];
                args.nbf2[i] = fs->nb[2];
                args.nbf3[i] = fs->nb[3];
            }

            if (debug_fusion > 1) {
                if (n_fuse == 2) {
                    GGML_LOG_DEBUG("%s: fuse: %s + MUL\n", __func__, ggml_op_name(op->op));
                }
                if (n_fuse == 3) {
                    GGML_LOG_DEBUG("%s: fuse: %s + MUL + ADD\n", __func__, ggml_op_name(op->op));
                }
            }
        }

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_NORM_SCALE) {
            n_fuse = n;
            fused_norm_scale = true;

            ctx->count_fusions(fusion);

            const ggml_tensor * scale_node = ctx->node(idx + 1);
            args.scale = ggml_get_op_params_f32(scale_node, 0);

            if (debug_fusion > 1) {
                GGML_LOG_DEBUG("%s: fuse: %s + SCALE\n", __func__, ggml_op_name(op->op));
            }
        }
    }

    if (n_fuse > 1) {
        bid_dst = ggml_metal_get_buffer_id(ctx->node(idx + n_fuse - 1));

        for (int i = 1; i < n_fuse; ++i) {
            if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
                ggml_metal_op_concurrency_reset(ctx);

                break;
            }
        }
    }

    const ggml_metal_device_props * props = ggml_metal_device_get_props(ctx->dev);
    const int  sgw     = props->simd_width;
    const bool use_1sg = (op->op == GGML_OP_RMS_NORM) && (args.ne00_t <= sgw);

    auto pipeline = fused_norm_scale ?
        ggml_metal_library_get_pipeline_norm_scale(lib, op, use_1sg) :
        ggml_metal_library_get_pipeline_norm(lib, op, n_fuse, use_1sg);

    int nth = sgw;
    if (!use_1sg) {
        const int nmax = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), sgw * sgw);
        while (nth < args.ne00_t && nth < nmax) {
            nth *= 2;
        }
        nth = std::min(nth, nmax);
        nth = std::min(nth, ((args.ne00_t + sgw - 1) / sgw) * sgw);
        nth = std::max(sgw, (nth / sgw) * sgw);
    }

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0,    1);
    ggml_metal_encoder_set_buffer  (enc, bid_fuse[0], 2);
    ggml_metal_encoder_set_buffer  (enc, bid_fuse[1], 3);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,     4);

    if (smem > 0) {
        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
    }

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return n_fuse;
}

int ggml_metal_op_rope(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // make sure we have one or more position id(ne10) per token(ne02)
    GGML_ASSERT(ne10 % ne02 == 0);
    GGML_ASSERT(ne10 >= ne02);

    const int n_past     = ((const int32_t *) op->op_params)[0];
    const int n_dims     = ((const int32_t *) op->op_params)[1];
  //const int mode       = ((const int32_t *) op->op_params)[2];
    // skip 3, n_ctx, used in GLM RoPE, unimplemented in metal
    const int n_ctx_orig = ((const int32_t *) op->op_params)[4];

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;

    memcpy(&freq_base,   (const int32_t *) op->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) op->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) op->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) op->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) op->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) op->op_params + 10, sizeof(float));

    // mrope
    const int sect_0 = ((const int32_t *) op->op_params)[11];
    const int sect_1 = ((const int32_t *) op->op_params)[12];
    const int sect_2 = ((const int32_t *) op->op_params)[13];
    const int sect_3 = ((const int32_t *) op->op_params)[14];

    const int n_offs = ((const int32_t *) op->op_params)[15];

    // when dst aliases src0, the channels outside the rotated window already hold the correct data
    const bool inplace = op->data == op->src[0]->data;

    ggml_metal_kargs_rope args = {
        /*.ne00        =*/ ne00,
        /*.ne01        =*/ ne01,
        /*.ne02        =*/ ne02,
        /*.ne03        =*/ ne03,
        /*.nb00        =*/ nb00,
        /*.nb01        =*/ nb01,
        /*.nb02        =*/ nb02,
        /*.nb03        =*/ nb03,
        /*.ne0         =*/ ne0,
        /*.ne1         =*/ ne1,
        /*.ne2         =*/ ne2,
        /*.ne3         =*/ ne3,
        /*.nb0         =*/ nb0,
        /*.nb1         =*/ nb1,
        /*.nb2         =*/ nb2,
        /*.nb3         =*/ nb3,
        /*.n_past      =*/ n_past,
        /*.n_dims      =*/ n_dims,
        /*.n_offs      =*/ n_offs,
        /*.n_ctx_orig  =*/ n_ctx_orig,
        /*.freq_base   =*/ freq_base,
        /*.freq_scale  =*/ freq_scale,
        /*.ext_factor  =*/ ext_factor,
        /*.attn_factor =*/ attn_factor,
        /*.beta_fast   =*/ beta_fast,
        /*.beta_slow   =*/ beta_slow,
        /* sect_0      =*/ sect_0,
        /* sect_1      =*/ sect_1,
        /* sect_2      =*/ sect_2,
        /* sect_3      =*/ sect_3,
        /* src2        =*/ op->src[2] != nullptr,
        /* inplace     =*/ inplace,
    };

    auto pipeline = ggml_metal_library_get_pipeline_rope(lib, op);

    const int sgw     = ggml_metal_device_get_props(ctx->dev)->simd_width;
    const int n_pairs = (ne00 + 1) / 2;
    const int nth     = std::min<int>(
        ggml_metal_pipeline_max_theads_per_threadgroup(pipeline),
        std::max(sgw, ((n_pairs + sgw - 1) / sgw) * sgw));

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    if (op->src[2]) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    } else {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 3);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         4);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_im2col(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];
    const int32_t s1 = ((const int32_t *)(op->op_params))[1];
    const int32_t p0 = ((const int32_t *)(op->op_params))[2];
    const int32_t p1 = ((const int32_t *)(op->op_params))[3];
    const int32_t d0 = ((const int32_t *)(op->op_params))[4];
    const int32_t d1 = ((const int32_t *)(op->op_params))[5];

    const bool is_2D = ((const int32_t *)(op->op_params))[6] == 1;

    const int32_t N  = op->src[1]->ne[is_2D ? 3 : 2];
    const int32_t IC = op->src[1]->ne[is_2D ? 2 : 1];
    const int32_t IH = is_2D ? op->src[1]->ne[1] : 1;
    const int32_t IW =         op->src[1]->ne[0];

    const int32_t KH = is_2D ? op->src[0]->ne[1] : 1;
    const int32_t KW =         op->src[0]->ne[0];

    const int32_t OH = is_2D ? op->ne[2] : 1;
    const int32_t OW =         op->ne[1];

    const int32_t CHW = IC * KH * KW;

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_CONV1D_DW_SILU) {
            ctx->count_fusions(fusion);

            const ggml_tensor * mm   = ctx->node(idx + 1);
            const ggml_tensor * silu = ctx->node(idx + 3);
            const ggml_tensor * w    = mm->src[0];
            const int32_t C          = (int32_t) w->ne[2];
            const int32_t B          = (int32_t) mm->ne[3];

            ggml_metal_kargs_conv1d_dw_silu dargs = {
                /*.IW    =*/ IW,
                /*.OW    =*/ OW,
                /*.C     =*/ C,
                /*.B     =*/ B,
                /*.KW    =*/ KW,
                /*.d0    =*/ d0,
                /*.nb_w2 =*/ w->nb[2],
            };

            const char * wtype = w->type == GGML_TYPE_F16 ? "f16" : "f32";
            char kname[64];
            if (OW == 1) {
                snprintf(kname, sizeof(kname), "kernel_conv1d_dw_silu_decode_%s", wtype);
            } else {
                snprintf(kname, sizeof(kname), "kernel_conv1d_dw_silu_tiled_%s", wtype);
            }

            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &dargs, sizeof(dargs), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),          2);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(silu),       3);

            if (OW == 1) {
                const int nth = 64;
                ggml_metal_encoder_dispatch_threadgroups(enc, (C + nth - 1) / nth, B, 1, nth, 1, 1);
            } else {
                const int W     = 32 + (KW - 1) * d0;
                const int W_pad = W | 1;
                ggml_metal_encoder_set_threadgroup_memory_size(enc, GGML_PAD((size_t) 64 * W_pad * sizeof(float), 16), 0);
                ggml_metal_encoder_dispatch_threadgroups(enc, (C + 63) / 64, (OW + 31) / 32, B, 256, 1, 1);
            }

            return n;
        }
    }

    const uint64_t ofs0 = op->src[1]->nb[is_2D ? 3 : 2] / 4;
    const uint64_t ofs1 = op->src[1]->nb[is_2D ? 2 : 1] / 4;

    ggml_metal_kargs_im2col args = {
        /*.ofs0 =*/ ofs0,
        /*.ofs1 =*/ ofs1,
        /*.IW   =*/ IW,
        /*.IH   =*/ IH,
        /*.CHW  =*/ CHW,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.p0   =*/ p0,
        /*.p1   =*/ p1,
        /*.d0   =*/ d0,
        /*.d1   =*/ d1,
        /*.N    =*/ N,
        /*.KH   =*/ KH,
        /*.KW   =*/ KW,
        /*.KHW  =*/ KH * KW,
        /*.OW   =*/ OW,
    };

    if (!is_2D && IC == 1 && KH == 1 && OH == 1 && ggml_is_contiguous(op) &&
        (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16)) {
        const int64_t ow_kw = (int64_t) OW * KW;
        const int64_t total = (int64_t) N * ow_kw;
        const char * dtname = ggml_type_name(op->type);
        if (N <= 65535 && ow_kw >= 64 && (ow_kw + 255) / 256 <= 65535) {
            char kname[64];
            snprintf(kname, sizeof(kname), "kernel_im2col_1d_%s", dtname);
            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }
            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);
            ggml_metal_encoder_dispatch_threadgroups(enc, (ow_kw + 255) / 256, N, 1, 256, 1, 1);
            return 1;
        } else if (total > 0 && (total + 255) / 256 <= 65535) {
            char kname[64];
            snprintf(kname, sizeof(kname), "kernel_im2col_1d_flat_%s", dtname);
            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }
            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);
            ggml_metal_encoder_dispatch_threadgroups(enc, (total + 255) / 256, 1, 1, 256, 1, 1);
            return 1;
        }
    }

    auto pipeline = ggml_metal_library_get_pipeline_im2col(lib, op);

    if (KH*KW <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        const uint64_t ntptg0 = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)/(KH*KW), N);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

        ggml_metal_encoder_dispatch_threadgroups(enc, IC, OH, OW, ntptg0, KH, KW);
    } else {
        const uint64_t n_threads = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), N);
        const int64_t  quotient  = N / n_threads + (N % n_threads > 0 ? 1 : 0);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

        ggml_metal_encoder_dispatch_threadgroups(enc, quotient * CHW, OH, OW, n_threads, 1, 1);
    }

    return 1;
}

// number of reduction splits of the conv_2d matmul kernels
// A small output with a long reduction leaves the GPU idle, so the reduction is split until there are about 1M partial sums.
static int ggml_metal_op_conv_2d_nsplit(const ggml_tensor * op, int32_t * nk) {
    const int64_t K      = op->src[0]->ne[0]*op->src[0]->ne[1]*op->src[0]->ne[2];
    const int64_t nsteps = (K + 31)/32;
    const int64_t ne     = ggml_nelements(op);

    // at least 3 reduction steps of 32 per split, at most 32 splits
    const int64_t nsplit = std::max<int64_t>(1, std::min<int64_t>({ (1024*1024 + ne - 1)/ne, nsteps/3, 32 }));
    const int64_t steps  = (nsteps + nsplit - 1)/nsplit;

    if (nk) {
        *nk = (int32_t) (steps*32);
    }

    return (int) ((nsteps + steps - 1)/steps);
}

size_t ggml_metal_op_conv_2d_extra_tmp(const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_2D);

    const int nsplit = ggml_metal_op_conv_2d_nsplit(op, nullptr);

    // partial sums of the reduction splits
    return nsplit > 1 ? nsplit*ggml_nelements(op)*sizeof(float) : 0;
}

int ggml_metal_op_conv_2d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);

    const int32_t s0 = ((const int32_t *) op->op_params)[0];
    const int32_t s1 = ((const int32_t *) op->op_params)[1];
    const int32_t p0 = ((const int32_t *) op->op_params)[2];
    const int32_t p1 = ((const int32_t *) op->op_params)[3];
    const int32_t d0 = ((const int32_t *) op->op_params)[4];
    const int32_t d1 = ((const int32_t *) op->op_params)[5];

    ggml_metal_kargs_conv_2d args = {
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.IW   =*/ ne10,
        /*.IH   =*/ ne11,
        /*.KW   =*/ ne00,
        /*.KH   =*/ ne01,
        /*.IC   =*/ ne02,
        /*.OC   =*/ ne03,
        /*.OW   =*/ ne0,
        /*.OH   =*/ ne1,
        /*.N    =*/ ne3,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.p0   =*/ p0,
        /*.p1   =*/ p1,
        /*.d0   =*/ d0,
        /*.d1   =*/ d1,
        /*.nk   =*/ 0,
    };

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    // the matmul kernels walk the patches with 32-bit byte offsets inside an image
    // larger images, possibly a strided view, take the generic kernel
    const uint64_t max_off = (ne12 - 1)*nb12 + (ne11 - 1)*nb11 + (ne10 - 1)*nb10 + sizeof(float);
    const bool     fits_32 = max_off <= UINT32_MAX;

    if (props_dev->has_simdgroup_mm && fits_32) {
        auto pipeline = ggml_metal_library_get_pipeline_conv_2d_mm(lib, op);

        const int nr0 = pipeline.nr0;
        const int nr1 = pipeline.nr1;
        const int nsg = pipeline.nsg;

        const int64_t NP = ne3*ne1*ne0;
        const int64_t OC = ne03;

        const int nsplit = ggml_metal_op_conv_2d_nsplit(op, &args.nk);

        ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);
        ggml_metal_buffer_id bid_tmp = bid_dst;
        bid_tmp.offs += ggml_nbytes(op);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, nsplit > 1 ? bid_tmp : bid_dst,       3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

        if (props_dev->has_tensor) {
            // per image: nr0 positions times nr1 channels per threadgroup
            const int64_t OHW = ne1*ne0;
            ggml_metal_encoder_dispatch_threadgroups(enc, (OC + nr1 - 1)/nr1, (OHW + nr0 - 1)/nr0, ne3*nsplit, 32, nsg, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, (NP + nr1 - 1)/nr1, (OC + nr0 - 1)/nr0, nsplit, 32, nsg, 1);
        }

        if (nsplit > 1) {
            GGML_ASSERT(ggml_is_contiguous(op));

            // sync the 2 kernels
            ggml_metal_op_concurrency_reset(ctx);

            ggml_metal_kargs_conv_2d_reduce args0 = {
                /*.ne     =*/ (int32_t) ggml_nelements(op),
                /*.nsplit =*/ nsplit,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_conv_2d_mm_reduce(lib, op);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);

            ggml_metal_encoder_dispatch_threadgroups(enc, (args0.ne + 255)/256, 1, 1, 256, 1, 1);
        }

        return 1;
    }

    auto pipeline = ggml_metal_library_get_pipeline_conv_2d(lib, op);

    int nth = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
    nth = std::min(nth, 256);
    nth = std::max(nth, 1);

    const uint64_t n_out = ggml_nelements(op);

    uint64_t tg = (n_out + nth - 1)/nth;
    tg = std::max<uint64_t>(tg, 1);
    tg = std::min<uint64_t>(tg, (uint64_t) std::numeric_limits<int>::max());

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, tg, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_conv_2d_dw(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);

    const int32_t s0 = ((const int32_t *) op->op_params)[0];
    const int32_t s1 = ((const int32_t *) op->op_params)[1];
    const int32_t p0 = ((const int32_t *) op->op_params)[2];
    const int32_t p1 = ((const int32_t *) op->op_params)[3];
    const int32_t d0 = ((const int32_t *) op->op_params)[4];
    const int32_t d1 = ((const int32_t *) op->op_params)[5];

    ggml_metal_kargs_conv_2d_dw args = {
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb03,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.IW   =*/ ne10,
        /*.IH   =*/ ne11,
        /*.KW   =*/ ne00,
        /*.KH   =*/ ne01,
        /*.C    =*/ ne12,
        /*.OW   =*/ ne0,
        /*.OH   =*/ ne1,
        /*.N    =*/ ne13,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.p0   =*/ p0,
        /*.p1   =*/ p1,
        /*.d0   =*/ d0,
        /*.d1   =*/ d1,
    };

    const bool use_tiled = (nb12 < nb10);

    auto pipeline = ggml_metal_library_get_pipeline_conv_2d_dw(lib, op, use_tiled);

    int nth = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
    nth = std::min(nth, 256);
    nth = std::max(nth, 1);

    const int32_t OW = ne0;
    const int32_t OH = ne1;
    const int32_t C  = ne12;
    const int32_t N  = ne13;

    const int tg_x = use_tiled ? (C + nth - 1) / nth : (OW + nth - 1) / nth;
    const int tg_y = OH;
    const int tg_z = use_tiled ? OW * N : C * N;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, tg_x, tg_y, tg_z, nth, 1, 1);

    return 1;
}

int ggml_metal_op_conv_3d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    // 1. Extract standard dimensions and byte strides
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // 2. Extract hyperparams from op_params
    const int32_t s0 = ((const int32_t *)(op->op_params))[0];
    const int32_t s1 = ((const int32_t *)(op->op_params))[1];
    const int32_t s2 = ((const int32_t *)(op->op_params))[2];
    const int32_t p0 = ((const int32_t *)(op->op_params))[3];
    const int32_t p1 = ((const int32_t *)(op->op_params))[4];
    const int32_t p2 = ((const int32_t *)(op->op_params))[5];
    const int32_t d0 = ((const int32_t *)(op->op_params))[6];
    const int32_t d1 = ((const int32_t *)(op->op_params))[7];
    const int32_t d2 = ((const int32_t *)(op->op_params))[8];
    const int32_t IC = ((const int32_t *)(op->op_params))[9];
    const int32_t N  = ((const int32_t *)(op->op_params))[10];
    const int32_t OC = ((const int32_t *)(op->op_params))[11];

    // 3. Build the parameter struct using the macro-generated variables
    ggml_metal_kargs_conv_3d args = {
        /*.IW =*/ (int32_t)op->src[1]->ne[0],
        /*.IH =*/ (int32_t)op->src[1]->ne[1],
        /*.ID =*/ (int32_t)op->src[1]->ne[2],
        /*.OW =*/ (int32_t)op->ne[0],
        /*.OH =*/ (int32_t)op->ne[1],
        /*.OD =*/ (int32_t)op->ne[2],
        /*.KW =*/ (int32_t)op->src[0]->ne[0],
        /*.KH =*/ (int32_t)op->src[0]->ne[1],
        /*.KD =*/ (int32_t)op->src[0]->ne[2],
        s0, s1, s2,
        p0, p1, p2,
        d0, d1, d2,
        IC, N, OC,
        nb00, nb01, nb02, nb03, // Weight strides
        nb10, nb11, nb12, nb13, // Input strides
        nb0,  nb1,  nb2,  nb3   // Output strides
    };

    // 4. Fetch the JIT pipeline
    auto pipeline = ggml_metal_library_get_pipeline_conv_3d(lib, op);

    // 5. Grid mapping
    int nth0 = 32; // Standard SIMD width for Apple Silicon
    int nth1 = 1;
    int nth2 = 1;

    int64_t spatial_volume = args.OW * args.OH * args.OD;

    int ntg0 = (spatial_volume + nth0 - 1) / nth0;
    int ntg1 = args.OC;
    int ntg2 = args.N;

    // 6. Bind and Dispatch via the ggml C wrapper
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg0, ntg1, ntg2, nth0, nth1, nth2);

    return 1;
}

int ggml_metal_op_conv_transpose_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];

    const int32_t IC = op->src[1]->ne[1];
    const int32_t IL = op->src[1]->ne[0];

    const int32_t K  = op->src[0]->ne[0];

    const int32_t OL = op->ne[0];
    const int32_t OC = op->ne[1];

    ggml_metal_kargs_conv_transpose_1d args = {
        /*.IC  =*/ IC,
        /*.IL  =*/ IL,
        /*.K   =*/ K,
        /*.s0  =*/ s0,
        /*.nb0 =*/ nb0,
        /*.nb1 =*/ nb1,
    };

    auto pipeline = ggml_metal_library_get_pipeline_conv_transpose_1d(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, OL, OC, 1, 1, 1, 1);

    return 1;
}

int ggml_metal_op_col2im_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];
    const int32_t OC = ((const int32_t *)(op->op_params))[1];
    const int32_t p0 = ((const int32_t *)(op->op_params))[2];

    const int32_t K_OC  = (int32_t) op->src[0]->ne[0];
    const int32_t T_in  = (int32_t) op->src[0]->ne[1];
    const int32_t K     = K_OC / OC;
    const int32_t T_out = (int32_t) op->ne[0];

    ggml_metal_kargs_col2im_1d args = {
        /*.T_in  =*/ T_in,
        /*.T_out =*/ T_out,
        /*.OC    =*/ OC,
        /*.K     =*/ K,
        /*.K_OC  =*/ K_OC,
        /*.s0    =*/ s0,
        /*.p0    =*/ p0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_col2im_1d(lib, op);

    const int total = T_out * OC;
    const int nth   = 256;
    const int ntg   = (total + nth - 1) / nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 1;
}

// Dispatch the fused snake kernel from the matched mul -> sin -> sqr -> mul -> add chain.
// idx points at the leading mul. The caller has validated the chain.
int ggml_metal_op_snake_fused(ggml_metal_op_t ctx, int idx) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * mul0 = ctx->node(idx + 0);
    const ggml_tensor * sqr  = ctx->node(idx + 2);
    const ggml_tensor * mul1 = ctx->node(idx + 3);
    ggml_tensor *       add  = ctx->node(idx + 4);

    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];
    const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    const int T     = (int) x->ne[0];
    const int C     = (int) x->ne[1];
    const int total = T * C;

    // the encode loop pre-checked the leading mul only, check the rest of the chain
    for (int i = 1; i < 5; ++i) {
        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
            ggml_metal_op_concurrency_reset(ctx);

            break;
        }
    }

    auto pipeline = ggml_metal_library_get_pipeline_snake(lib, x->type);

    ggml_metal_kargs_snake args = {
        /*.T =*/ T,
        /*.C =*/ C,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),     1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(a),     2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(inv_b), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(add),   4);

    const int nth = 256;
    const int ntg = (total + nth - 1) / nth;
    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 5;
}

int ggml_metal_op_conv_transpose_2d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];

    const int32_t IC = op->src[1]->ne[2];
    const int32_t IH = op->src[1]->ne[1];
    const int32_t IW = op->src[1]->ne[0];

    const int32_t KH = op->src[0]->ne[1];
    const int32_t KW = op->src[0]->ne[0];

    const int32_t OW = op->ne[0];
    const int32_t OH = op->ne[1];
    const int32_t OC = op->ne[2];
    const int32_t N  = op->src[1]->ne[3];

    ggml_metal_kargs_conv_transpose_2d args = {
        /*.IC  =*/ IC,
        /*.IH  =*/ IH,
        /*.IW  =*/ IW,
        /*.KH  =*/ KH,
        /*.KW  =*/ KW,
        /*.OC  =*/ OC,
        /*.s0  =*/ s0,
        /*.nb0 =*/ nb0,
        /*.nb1 =*/ nb1,
        /*.nb2 =*/ nb2,
        /*.nb3 =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_conv_transpose_2d(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    // Metal requires buffer size to be multiple of 16 bytes
    const size_t smem = GGML_PAD(KW * KH * sizeof(float), 16);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, OW, OH, OC * N, KW, KH, 1);

    return 1;
}

int ggml_metal_op_upscale(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float sf0 = (float)ne0/op->src[0]->ne[0];
    float sf1 = (float)ne1/op->src[0]->ne[1];
    float sf2 = (float)ne2/op->src[0]->ne[2];
    float sf3 = (float)ne3/op->src[0]->ne[3];

    const int32_t mode_flags = ggml_get_op_params_i32(op, 0);

    float poffs = 0.5f;

    if (mode_flags & GGML_SCALE_FLAG_ALIGN_CORNERS) {
        poffs = 0.0f;
        sf0 = ne0 > 1 && ne00 > 1 ? (float)(ne0 - 1) / (ne00 - 1) : sf0;
        sf1 = ne1 > 1 && ne01 > 1 ? (float)(ne1 - 1) / (ne01 - 1) : sf1;
    }

    ggml_metal_kargs_upscale args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
        /*.sf0   =*/ sf0,
        /*.sf1   =*/ sf1,
        /*.sf2   =*/ sf2,
        /*.sf3   =*/ sf3,
        /*.poffs =*/ poffs,
    };

    auto pipeline = ggml_metal_library_get_pipeline_upscale(lib, op);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_roll(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ggml_get_op_params_i32(op, 0);
    const int32_t s1 = ggml_get_op_params_i32(op, 1);
    const int32_t s2 = ggml_get_op_params_i32(op, 2);
    const int32_t s3 = ggml_get_op_params_i32(op, 3);

    ggml_metal_kargs_roll args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.s2   =*/ s2,
        /*.s3   =*/ s3
    };

    auto pipeline = ggml_metal_library_get_pipeline_roll(lib, op);

    const int nth = std::min(1024, ne0);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_pad(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_PAD_MM_SUB) {
            ctx->count_fusions(fusion);

            const ggml_tensor * w     = op->src[0];
            const ggml_tensor * mm    = ctx->node(idx + 1);
            const ggml_tensor * sub   = ctx->node(idx + 2);
            const ggml_tensor * rcur  = mm->src[1];
            const ggml_tensor * sinks = sub->src[1];

            const char * kname = "kernel_mul_mv_f32_f32_short_b4_pad_sub";
            auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
            if (!pipeline.pipeline) {
                pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
            }

            ggml_metal_kargs_pad_mm_sub pargs = {
                /*.ne00  =*/ (int32_t) w->ne[0],
                /*.ne01  =*/ (int32_t) op->ne[1],
                /*.ne11  =*/ (int32_t) rcur->ne[1],
                /*.nb01  =*/ w->nb[1],
                /*.nb11  =*/ rcur->nb[1],
                /*.nb12  =*/ rcur->nb[2],
                /*.d_nb1 =*/ sub->nb[1],
                /*.d_nb2 =*/ sub->nb[2],
                /*.s_nb1 =*/ sinks->nb[1],
                /*.s_nb2 =*/ sinks->nb[2],
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &pargs, sizeof(pargs), 0);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),     1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rcur),  2);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sinks), 3);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sub),   4);

            const int nth = 64;
            ggml_metal_encoder_dispatch_threadgroups(enc, (pargs.ne01 + nth - 1)/nth, (pargs.ne11 + 3)/4, (int) sub->ne[2], nth, 1, 1);

            return n;
        }
    }

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_pad args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.lp0  =*/ ggml_get_op_params_i32(op, 0),
        /*.lp1  =*/ ggml_get_op_params_i32(op, 2),
        /*.lp2  =*/ ggml_get_op_params_i32(op, 4),
        /*.lp3  =*/ ggml_get_op_params_i32(op, 6),
    };

    auto pipeline = ggml_metal_library_get_pipeline_pad(lib, op);

    const int nth_max = MIN(64, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    const int nth = MIN(args.ne0, nth_max);
    const int nk0 = (args.ne0 + 1024 - 1)/1024; // note: 1024 is hardcoded in the kernel!

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, nk0*ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_pad_reflect_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_pad_reflect_1d args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.p0 =*/ ((const int32_t *)(op->op_params))[0],
        /*.p1 =*/ ((const int32_t *)(op->op_params))[1]
    };

    auto pipeline = ggml_metal_library_get_pipeline_pad_reflect_1d(lib, op);

    const int nth = std::min(1024, ne0);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_arange(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float start;
    float step;

    memcpy(&start, ((const int32_t *) op->op_params) + 0, sizeof(float));
    memcpy(&step,  ((const int32_t *) op->op_params) + 2, sizeof(float));

    ggml_metal_kargs_arange args = {
        /*.ne0   =*/ ne0,
        /*.start =*/ start,
        /*.step  =*/ step
    };

    const int nth = std::min(1024, ne0);

    auto pipeline = ggml_metal_library_get_pipeline_arange(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 1);

    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_timestep_embedding(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int dim        = op->op_params[0];
    const int max_period = op->op_params[1];

    ggml_metal_kargs_timestep_embedding args = {
        /*.nb1 =*/ nb1,
        /*.dim =*/ dim,
        /*.max_period =*/ max_period,
    };

    auto pipeline = ggml_metal_library_get_pipeline_timestep_embedding(lib, op);

    const int nth = std::max(1, std::min(1024, dim/2));

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne00, 1, 1, nth, 1, 1);

    return 1;
}

size_t ggml_metal_op_argmax_extra(const ggml_tensor * op) {
    assert(op->op == GGML_OP_ARGMAX);

    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne01 = op->src[0]->ne[1];

    int npart = 1;
    if (ne00 > N_ARGMAX_CHUNK) {
        npart = (int) std::min<int64_t>(N_ARGMAX_NPART_MAX, (ne00 + N_ARGMAX_CHUNK - 1)/N_ARGMAX_CHUNK);
    }

    if (npart == 1) {
        return 0;
    }

    // partial max + partial argmax for every row
    return (sizeof(float) + sizeof(int32_t)) * npart * ne01;
}

int ggml_metal_op_argmax(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int64_t nrows = ggml_nrows(op->src[0]);

    const int nw = ggml_metal_device_get_props(ctx->dev)->simd_width;

    // the split kernels reduce with 32-lane shared memory, so 64-lane cards take the one-pass kernel
    int npart = 1;
    if (ne00 > N_ARGMAX_CHUNK && nw == 32) {
        npart = (int) std::min<int64_t>(N_ARGMAX_NPART_MAX, (ne00 + N_ARGMAX_CHUNK - 1)/N_ARGMAX_CHUNK);
    }

    ggml_metal_kargs_argmax args = {
        /*.ne00  = */ ne00,
        /*.nb01  = */ nb01,
        /*.npart = */ npart,
        /*.ne01  = */ ne01,
    };

    const size_t smem = nw*(sizeof(float) + sizeof(int32_t));

    if (npart > 1) {
        auto pipeline_part = ggml_metal_library_get_pipeline_argmax_part(lib);
        auto pipeline_final = ggml_metal_library_get_pipeline_argmax_final(lib);

        ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);
        ggml_metal_buffer_id bid_tmp = bid_dst;
        bid_tmp.offs += ggml_nbytes(op);

        ggml_metal_encoder_set_pipeline(enc, pipeline_part);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp, 2);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, npart, nrows, 1, 256, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);

        int nth = 32; // SIMD width
        while (nth < npart && nth < 256) {
            nth *= 2;
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline_final);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, nth, 1, 1);

        return 1;
    }

    auto pipeline = ggml_metal_library_get_pipeline_argmax(lib, op);

    const int max_nth = std::min(std::min(1024, nw*nw), ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    int nth = nw;
    while (nth < ne00 && nth*2 <= max_nth) {
        nth *= 2;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, nth, 1, 1);

    return 1;
}


// the MoE router emits softmax -> argsort -> get_rows [-> sum_rows -> clamp -> div].
// ggml_can_fuse_ext cannot express it: the argsort output is also read by the later
// mul_mat_id, so it has two uses. Match it by hand like the CUDA backend does.
struct ggml_metal_tosh_topk_moe_plan {
    int n_fuse = 0;
    bool with_norm = false;
    bool delayed = false;
    float clamp = 0.0f;
    ggml_tensor * logits = nullptr;
    ggml_tensor * ids = nullptr;
    ggml_tensor * weights = nullptr;
};

static ggml_tensor * ggml_metal_view_base(ggml_tensor * t) {
    while (t && t->view_src) {
        t = t->view_src;
    }
    return t;
}

static bool ggml_metal_tosh_topk_moe_same(ggml_tensor * a, ggml_tensor * b) {
    return a && b && ggml_metal_view_base(a) == ggml_metal_view_base(b);
}

static bool ggml_metal_tosh_topk_moe_fusion(ggml_metal_op_t ctx, int idx, ggml_metal_tosh_topk_moe_plan & plan) {
    // decode on these cards is bound by the host, and the router chain is five small dispatches
    // per MoE layer; where the experts run on the CPU instead it measures neutral
    static const bool enabled = TOSH_ENV("GGML_METAL_TOPK_MOE_DISABLE") == nullptr;
    if (!enabled || !ctx->use_fusion()) {
        return false;
    }

    if (idx + 2 >= ctx->n_nodes()) {
        return false;
    }

    ggml_tensor * softmax = ctx->node(idx + 0);
    ggml_tensor * argsort = ctx->node(idx + 1);
    ggml_tensor * getrows = ctx->node(idx + 2);

    if (softmax->op != GGML_OP_SOFT_MAX || argsort->op != GGML_OP_ARGSORT || getrows->op != GGML_OP_GET_ROWS) {
        return false;
    }

    // a mask or ALiBi slope is not part of the router chain
    if (softmax->src[1] || softmax->src[2]) {
        return false;
    }

    if (softmax->type != GGML_TYPE_F32 || softmax->src[0]->type != GGML_TYPE_F32 ||
        argsort->type != GGML_TYPE_I32 || getrows->type != GGML_TYPE_F32) {
        return false;
    }

    float scale = 1.0f;
    float bias  = 0.0f;
    memcpy(&scale, ((const int32_t *) softmax->op_params) + 0, sizeof(float));
    memcpy(&bias,  ((const int32_t *) softmax->op_params) + 1, sizeof(float));
    if (scale != 1.0f || bias != 0.0f) {
        return false;
    }

    if (!ggml_metal_tosh_topk_moe_same(argsort->src[0], softmax) ||
        !ggml_metal_tosh_topk_moe_same(getrows->src[0], softmax) ||
        !ggml_metal_tosh_topk_moe_same(getrows->src[1], argsort)) {
        return false;
    }

    // grouped routing first sorts inside each group, which is not the final pick over whole rows
    if (argsort->src[0]->ne[0] != softmax->ne[0] || getrows->src[0]->ne[1] != softmax->ne[0]) {
        return false;
    }

    if (!ggml_is_contiguous(softmax->src[0]) || !ggml_is_contiguous(softmax) ||
        !ggml_is_contiguous(argsort) || !ggml_is_contiguous(getrows)) {
        return false;
    }

    // the normalising router reads get_rows twice, from sum_rows and from div, either directly or
    // through one reshape; without that chain get_rows already is the weights
    bool norm = false;
    if (idx + 5 < ctx->n_nodes()) {
        ggml_tensor * sumrows = ctx->node(idx + 3);
        ggml_tensor * clamp   = ctx->node(idx + 4);
        ggml_tensor * div     = ctx->node(idx + 5);

        bool uses_ok = ctx->has_n_uses(idx + 2, 2);
        if (!uses_ok && ctx->has_n_uses(idx + 2, 1)) {
            const ggml_cgraph * gf = ctx->graph();
            for (int j = ctx->graph_index(idx + 2) + 1; j < ctx->graph_index(idx + 3); ++j) {
                if (ggml_metal_view_base(gf->nodes[j]) == getrows) {
                    uses_ok = ggml_node_get_use_count(gf, j) == 2 &&
                        !(gf->nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT);
                    break;
                }
            }
        }

        float cmin = 0.0f;
        float cmax = 0.0f;
        if (clamp->op == GGML_OP_CLAMP) {
            memcpy(&cmin, ((const int32_t *) clamp->op_params) + 0, sizeof(float));
            memcpy(&cmax, ((const int32_t *) clamp->op_params) + 1, sizeof(float));
        }

        norm = uses_ok &&
            sumrows->op == GGML_OP_SUM_ROWS && clamp->op == GGML_OP_CLAMP && div->op == GGML_OP_DIV &&
            ggml_metal_tosh_topk_moe_same(sumrows->src[0], getrows) &&
            ggml_metal_tosh_topk_moe_same(clamp->src[0], sumrows) &&
            ggml_metal_tosh_topk_moe_same(div->src[0], getrows) &&
            ggml_metal_tosh_topk_moe_same(div->src[1], clamp) &&
            ggml_is_contiguous(div) && div->ne[0] <= 32 &&
            ctx->has_n_uses(idx + 3, 1) &&
            ctx->has_n_uses(idx + 4, 1) &&
            std::isinf(cmax) && cmax > 0.0f;

        if (norm) {
            plan.n_fuse    = 6;
            plan.with_norm = true;
            plan.clamp     = cmin;
            plan.weights   = div;
        }
    }
    if (!norm) {
        if (!ctx->has_n_uses(idx + 2, 1)) {
            return false;
        }
        plan.n_fuse  = 3;
        plan.weights = getrows;
    }

    const int64_t n_expert = softmax->ne[0];
    if (n_expert > 512 || n_expert < 1) {
        return false;
    }

    plan.logits = softmax->src[0];
    plan.ids    = argsort;
    return true;
}

// the router that picks on the raw logits and takes the softmax over the picked ones only
// (gpt-oss): argsort, get_rows, softmax
static bool ggml_metal_tosh_topk_moe_delayed_fusion(ggml_metal_op_t ctx, int idx, ggml_metal_tosh_topk_moe_plan & plan) {
    static const bool enabled = TOSH_ENV("GGML_METAL_TOPK_MOE_DISABLE") == nullptr;
    if (!enabled || !ctx->use_fusion() || idx + 2 >= ctx->n_nodes()) {
        return false;
    }

    ggml_tensor * argsort = ctx->node(idx + 0);
    ggml_tensor * getrows = ctx->node(idx + 1);
    ggml_tensor * softmax = ctx->node(idx + 2);

    if (argsort->op != GGML_OP_ARGSORT || getrows->op != GGML_OP_GET_ROWS || softmax->op != GGML_OP_SOFT_MAX) {
        return false;
    }
    if (ggml_get_op_params_i32(argsort, 0) != GGML_SORT_ORDER_DESC || softmax->src[1] || softmax->src[2]) {
        return false;
    }
    if (argsort->src[0]->type != GGML_TYPE_F32 || argsort->type != GGML_TYPE_I32 ||
        getrows->type != GGML_TYPE_F32 || softmax->type != GGML_TYPE_F32) {
        return false;
    }

    float scale = 1.0f;
    float bias  = 0.0f;
    memcpy(&scale, ((const int32_t *) softmax->op_params) + 0, sizeof(float));
    memcpy(&bias,  ((const int32_t *) softmax->op_params) + 1, sizeof(float));
    if (scale != 1.0f || bias != 0.0f) {
        return false;
    }

    ggml_tensor * logits = argsort->src[0];
    if (!ggml_metal_tosh_topk_moe_same(getrows->src[0], logits) ||
        !ggml_metal_tosh_topk_moe_same(getrows->src[1], argsort) ||
        !ggml_metal_tosh_topk_moe_same(softmax->src[0], getrows)) {
        return false;
    }
    if (!ggml_is_contiguous(logits) || !ggml_is_contiguous(argsort) ||
        !ggml_is_contiguous(getrows) || !ggml_is_contiguous(softmax) ||
        !ctx->has_n_uses(idx + 1, 1)) {
        return false;
    }

    const int64_t n_expert = logits->ne[0];
    if (n_expert > 512 || n_expert < 1 || softmax->ne[0] != getrows->src[1]->ne[0] ||
        getrows->src[0]->ne[1] != n_expert) {
        return false;
    }

    plan.n_fuse    = 3;
    plan.delayed   = true;
    plan.with_norm = false;
    plan.logits    = logits;
    plan.ids       = argsort;
    plan.weights   = softmax;
    return true;
}

int ggml_metal_op_tosh_topk_moe(ggml_metal_op_t ctx, int idx) {
    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);
    // unified memory keeps upstream's own router fusion
    if (props_dev->has_unified_memory) {
        return 0;
    }

    // on wave64, prefer the zero-barrier kernel_topk_moe_f32_w64 when TOPK_MOE matches
    if (props_dev->simd_width == 64 && ctx->node(idx)->op == GGML_OP_SOFT_MAX &&
        ctx->use_fusion() && TOSH_ENV("TOSH_TOPK_MOE_W64_DISABLE") == nullptr) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_TOPK_MOE) {
            return 0;
        }
    }

    ggml_metal_tosh_topk_moe_plan plan;
    const bool matched = ctx->node(idx)->op == GGML_OP_ARGSORT ?
        ggml_metal_tosh_topk_moe_delayed_fusion(ctx, idx, plan) :
        ggml_metal_tosh_topk_moe_fusion(ctx, idx, plan);
    if (!matched) {
        return 0;
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    auto pipeline = ggml_metal_library_get_pipeline_tosh_topk_moe(lib);
    if (!pipeline.pipeline) {
        return 0;
    }

    const int32_t n_expert      = plan.logits->ne[0];
    const int32_t nrows         = ggml_nrows(plan.logits);
    // get_rows leaves [1, n_used, rows], div and the delayed softmax [n_used, rows]
    const int32_t n_expert_used = ggml_nelements(plan.weights)/nrows;

    int nth = 32;
    while (2*nth <= n_expert && 2*nth <= (int) ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    const size_t smem_f = GGML_PAD((2*n_expert + nth)*sizeof(float), 16);
    const size_t smem_i = GGML_PAD(nth*sizeof(int32_t), 16);

    ggml_metal_kargs_tosh_topk_moe args = {
        /*.n_expert        =*/ n_expert,
        /*.n_expert_used   =*/ n_expert_used,
        /*.nrows           =*/ nrows,
        /*.mode            =*/ plan.delayed ? 3 : 0,
        /*.with_norm       =*/ plan.with_norm ? 1 : 0,
        /*.delayed_softmax =*/ plan.delayed ? 1 : 0,
        /*.has_bias        =*/ 0,
        /*.clamp           =*/ plan.clamp,
        /*.scale           =*/ 1.0f,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(plan.logits),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(plan.logits),  2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(plan.weights), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(plan.ids),     4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem_f, 0);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem_i, 1);

    ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, nth, 1, 1);

    // two outputs leave the fused range, and only the first node's dst is tracked
    ggml_metal_op_concurrency_reset(ctx);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 0) {
        GGML_LOG_DEBUG("%s: fused %d nodes into topk_moe (norm = %d)\n", __func__, plan.n_fuse, (int) plan.with_norm);
    }

    return plan.n_fuse;
}

int ggml_metal_op_argsort(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_argsort(lib, op);

    // bitonic sort requires the number of elements to be power of 2
    int nth = 1;
    while (nth < ne00 && 2*nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    const int npr = (ne00 + nth - 1)/nth;

    // Metal kernels require the buffer size to be multiple of 16 bytes
    // https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/1443142-setthreadgroupmemorylength
    const size_t smem = GGML_PAD(nth*sizeof(int32_t), 16);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += ggml_nbytes(op);

    if ((int) ceil(std::log(npr) / std::log(2)) % 2 == 1) {
        std::swap(bid_dst, bid_tmp);
    }

    ggml_metal_kargs_argsort args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.top_k =*/ nth,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, npr*ne01, ne02, ne03, nth, 1, 1);

    auto pipeline_merge = ggml_metal_library_get_pipeline_argsort_merge(lib, op);

    int len = nth;

    while (len < ne00) {
        ggml_metal_op_concurrency_reset(ctx);

        ggml_metal_kargs_argsort_merge args_merge = {
            /*.ne00  =*/ ne00,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.ne03  =*/ ne03,
            /*.nb00  =*/ nb00,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne0   =*/ ne0,
            /*.ne1   =*/ ne1,
            /*.ne2   =*/ ne2,
            /*.ne3   =*/ ne3,
            /*.top_k =*/ ne00,
            /*.len   =*/ len,
        };

        // merges per row
        const int nm = (ne00 + 2*len - 1) / (2*len);

        const int nth = std::min(512, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_merge));

        ggml_metal_encoder_set_pipeline(enc, pipeline_merge);
        ggml_metal_encoder_set_bytes   (enc, &args_merge, sizeof(args_merge), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp,  3);

        ggml_metal_encoder_dispatch_threadgroups(enc, nm*ne01, ne02, ne03, nth, 1, 1);

        std::swap(bid_dst, bid_tmp);

        len <<= 1;
    }

    return 1;
}

// bitonic-sort + merge fallback: efficient when k is small and there are few rows,
// where the single-workgroup-per-row radix-select cannot reach enough parallelism
static void ggml_metal_op_top_k_bitonic(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_top_k(lib, op);

    // bitonic sort requires the number of elements to be power of 2
    int nth = 1;
    while (nth < ne00 && 2*nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    // blocks per row
    const int npr = (ne00 + nth - 1)/nth;

    const size_t smem = GGML_PAD(nth*sizeof(int32_t), 16);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += sizeof(int32_t)*ggml_nelements(op->src[0]);

    if ((int) ceil(std::log(npr) / std::log(2)) % 2 == 1) {
        std::swap(bid_dst, bid_tmp);
    }

    const int top_k = ne0;

    ggml_metal_kargs_argsort args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.top_k =*/ std::min(nth, top_k), // for each block, keep just the top_k indices
    };

    if (npr > 1) {
        args.ne0 = (npr - 1)*args.top_k + std::min(ne00 - (npr - 1)*nth, args.top_k);
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, npr*ne01, ne02, ne03, nth, 1, 1);

    auto pipeline_merge = ggml_metal_library_get_pipeline_top_k_merge(lib, op);

    int len = args.top_k;

    while (len < args.ne0) {
        ggml_metal_op_concurrency_reset(ctx);

        // merges per row
        const int nm = (args.ne0 + 2*len - 1) / (2*len);

        const int nth = std::min(512, std::min(len, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_merge)));

        ggml_metal_kargs_argsort_merge args_merge = {
            /*.ne00  =*/ ne00,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.ne03  =*/ ne03,
            /*.nb00  =*/ nb00,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne0   =*/ args.ne0,
            /*.ne1   =*/ ne1,
            /*.ne2   =*/ ne2,
            /*.ne3   =*/ ne3,
            /*.top_k =*/ nm == 1 ? top_k : args.ne0, // the final merge outputs top_k elements
            /*.len   =*/ len,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline_merge);
        ggml_metal_encoder_set_bytes   (enc, &args_merge, sizeof(args_merge), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp,  3);

        ggml_metal_encoder_dispatch_threadgroups(enc, nm*ne01, ne02, ne03, nth, 1, 1);

        std::swap(bid_dst, bid_tmp);

        len <<= 1;
    }
}

// radix-select: one workgroup per row. Maps each float to an order-preserving unsigned
// key, finds the k-th largest via 4 radix-8 histogram passes, then compacts the top-k
// indices. Fast for large k and/or many rows.
static void ggml_metal_op_top_k_radix(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);

    auto pipeline = ggml_metal_library_get_pipeline_top_k_radix(lib, op);

    // one workgroup per row; radix-select the k-th largest value
    const int sw = ggml_metal_device_get_props(ctx->dev)->simd_width;
    int nth = std::min(1024, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::max(sw, (nth / sw) * sw);

    ggml_metal_kargs_top_k args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.top_k =*/ (int32_t) op->ne[0],
    };

    // shared memory: 256-entry histogram + bucket/above scalars
    const size_t smem_histo  = GGML_PAD(256*sizeof(uint32_t), 16);
    const size_t smem_bucket = GGML_PAD(    sizeof(uint32_t), 16);
    const size_t smem_above  = GGML_PAD(    sizeof(uint32_t), 16);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem_histo,  0);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem_bucket, 1);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem_above,  2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);
}

int ggml_metal_op_topk_moe(ggml_metal_op_t ctx, int idx) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    int n_fuse = 1;
    const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n_fuse);
    if (!fusion || ggml_metal_fusion_get_id(fusion) != GGML_METAL_FUSION_TOPK_MOE) {
        return 1;
    }

    ggml_tensor * first  = ctx->node(idx);
    ggml_tensor * logits = first->src[0];

    // the unary chains score with sigmoid or sqrt(softplus) and rank biased scores
    const bool with_unary = first->op == GGML_OP_UNARY;
    const int  gating     = !with_unary ? 0 : ggml_get_unary_op(first) == GGML_UNARY_OP_SOFTPLUS ? 1 : 2;

    ggml_tensor * get_rows  = nullptr;
    ggml_tensor * sum_rows  = nullptr;
    ggml_tensor * prob_bias = nullptr;
    int sum_rows_pos = -1;
    for (int j = 0; j < n_fuse; ++j) {
        ggml_tensor * node = ctx->node(idx + j);
        if (node->op == GGML_OP_GET_ROWS) { get_rows = node; }
        if (node->op == GGML_OP_ADD)      { prob_bias = node->src[1]; }
        if (node->op == GGML_OP_SUM_ROWS) { sum_rows = node; sum_rows_pos = j; }
    }

    ggml_tensor * ids     = get_rows->src[1];
    ggml_tensor * weights = ctx->node(idx + n_fuse - 1);

    const bool with_norm  = sum_rows != nullptr;
    const bool with_scale = weights->op == GGML_OP_SCALE;

    const int64_t n_expert      = logits->ne[0];
    const int64_t n_tokens      = logits->ne[1];
    const int64_t n_expert_used = ids->ne[0];

    float clamp = -INFINITY;
    float bias  = 0.0f;
    if (with_norm) {
        ggml_tensor * denom_node = ctx->node(idx + sum_rows_pos + 1);
        if (denom_node->op == GGML_OP_SCALE) {
            bias = ggml_get_op_params_f32(denom_node, 1);
        } else {
            clamp = ggml_get_op_params_f32(denom_node, 0);
        }
    }

    float scale = 1.0f;
    if (with_scale) {
        scale = ggml_get_op_params_f32(weights, 0);
    }

    ggml_metal_kargs_topk_moe args = {
        /*.ne01      =*/ (int32_t) n_tokens,
        /*.nb01      =*/ logits->nb[1],
        /*.nb1_ids   =*/ ids->nb[1],
        /*.clamp =*/ clamp,
        /*.bias  =*/ bias,
        /*.scale =*/ scale,
    };

    const bool w64 = ggml_metal_device_get_props(ctx->dev)->simd_width == 64 &&
                     TOSH_ENV("TOSH_TOPK_MOE_W64_DISABLE") == nullptr;

    auto pipeline = ggml_metal_library_get_pipeline_topk_moe(lib, (int32_t) n_expert, (int32_t) n_expert_used,
            with_norm, gating, prob_bias != nullptr, w64);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(logits),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(weights), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ids),     3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(prob_bias ? prob_bias : logits), 4);

    ggml_metal_encoder_dispatch_threadgroups(enc, (uint32_t) n_tokens, 1, 1, w64 ? 64 : 32, 1, 1);

    ctx->count_fusions(fusion);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: %s + ARGSORT + GET_ROWS\n", __func__,
                gating == 1 ? "SOFTPLUS + SQRT" : gating == 2 ? "SIGMOID" : "SOFT_MAX");
    }

    return n_fuse;
}

int ggml_metal_op_moe_reduce(ggml_metal_op_t ctx, int idx) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    int n_fuse = 1;
    const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n_fuse);
    if (!fusion || ggml_metal_fusion_get_id(fusion) != GGML_METAL_FUSION_MOE_REDUCE) {
        return 1;
    }

    ggml_tensor * mul     = ctx->node(idx);
    ggml_tensor * experts = mul->src[0];
    ggml_tensor * weights = mul->src[1];
    ggml_tensor * dst     = ctx->node(idx + n_fuse - 1);

    ggml_metal_kargs_moe_reduce args = {
        /*.ne00 =*/ (int32_t) experts->ne[0],
        /*.ne02 =*/ (int32_t) experts->ne[2],
    };

    const ggml_metal_buffer_id bid_experts = ggml_metal_get_buffer_id(experts);
    const ggml_metal_buffer_id bid_weights = ggml_metal_get_buffer_id(weights);
    const ggml_metal_buffer_id bid_dst     = ggml_metal_get_buffer_id(dst);

    const bool use_vec4 = (args.ne00 % 4 == 0) &&
                          ((uintptr_t) experts->data % 16 == 0) &&
                          ((uintptr_t) dst->data     % 16 == 0) &&
                          (bid_experts.offs % 16 == 0) &&
                          (bid_dst.offs     % 16 == 0);

    auto pipeline = ggml_metal_library_get_pipeline_moe_reduce(lib, (int32_t) experts->ne[1], use_vec4);

    const int n_cols      = use_vec4 ? args.ne00 / 4 : args.ne00;
    const int nth_cap     = use_vec4 ? 64 : 256;
    const int nth         = std::min(nth_cap, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    const int n_col_tiles = (n_cols + nth - 1) / nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_experts, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_weights, 2);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,     3);

    ggml_metal_encoder_dispatch_threadgroups(enc, (uint32_t) args.ne02, (uint32_t) n_col_tiles, 1, nth, 1, 1);

    ctx->count_fusions(fusion);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: MOE_REDUCE\n", __func__);
    }

    return n_fuse;
}

static int ggml_metal_op_top_k_bitonic_ncols_thold(void) {
    return 128;
}

static bool ggml_metal_op_top_k_use_argmax(const ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_TOP_K);

    // sharded meta TOP_K stores per-rank k in op_params[0]; use it so meta and sub-devices choose the same path
    const int32_t k_param = ggml_get_op_params_i32(op, 0);
    const int64_t top_k   = k_param > 0 ? k_param : op->ne[0];

    return top_k == 1 &&
        op->ne[0] > 0 &&
        op->src[0]->type == GGML_TYPE_F32 &&
        op->src[0]->ne[0] > 0 &&
        op->src[0]->ne[2] == 1 &&
        op->src[0]->ne[3] == 1 &&
        op->src[0]->nb[0] == sizeof(float) &&
        ggml_is_contiguous_1(op->src[0]) &&
        ggml_is_contiguous(op);
}

static void ggml_metal_op_top_k_argmax(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    GGML_ASSERT(op->ne[0] == 1);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);

    const int nw = ggml_metal_device_get_props(ctx->dev)->simd_width;

    ggml_metal_kargs_argmax args = {
        /*.ne00  =*/ ne00,
        /*.nb01  =*/ nb01,
        /*.npart =*/ 1,
        /*.ne01  =*/ ne01,
    };

    auto pipeline = ggml_metal_library_get_pipeline_argmax(lib, op);

    const int max_nth = std::min(std::min(1024, nw*nw), ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    int nth = nw;
    while (nth < ne00 && nth*2 <= max_nth) {
        nth *= 2;
    }

    const size_t smem = nw*(sizeof(uint32_t) + sizeof(int32_t));

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, 1, 1, nth, 1, 1);
}

bool ggml_metal_op_top_k_use_radix(const ggml_tensor * op, int simd_width) {
    GGML_ASSERT(op->op == GGML_OP_TOP_K);

    const int64_t ncols   = op->src[0]->ne[0];
    const int64_t nrows   = ggml_nrows(op->src[0]);
    const int32_t k_param = ggml_get_op_params_i32(op, 0);
    const int64_t top_k   = k_param > 0 ? k_param : op->ne[0];

    if (ncols <= ggml_metal_op_top_k_bitonic_ncols_thold()) {
        return false;
    }

    if (simd_width == 32) {
        return true;
    }

    if (simd_width == 64) {
        if (TOSH_ENV("TOSH_TOP_K_RADIX_W64_DISABLE") != nullptr) {
            return false;
        }
        if (TOSH_ENV("TOSH_TOP_K_RADIX_W64_FORCE") != nullptr) {
            return true;
        }
        // single-TG radix uses 1/64 CUs on Vega, so bitonic wins for 1-2 long rows with small k
        if (nrows <= 2 && top_k <= 128 && ncols >= 32768) {
            return false;
        }
        return true;
    }

    return false;
}

size_t ggml_metal_op_top_k_extra(const ggml_tensor * op, int simd_width) {
    GGML_ASSERT(op->op == GGML_OP_TOP_K);

    if (ggml_metal_op_top_k_use_argmax(op)) {
        return 0;
    }

    const int64_t nrows = ggml_nrows(op->src[0]);
    const size_t tensor_bytes = ggml_nbytes(op);

    size_t total;
    if (ggml_metal_op_top_k_use_radix(op, simd_width)) {
        const size_t bitonic = 2*sizeof(int32_t)*ggml_metal_op_top_k_bitonic_ncols_thold()*nrows;
        total = tensor_bytes > bitonic ? tensor_bytes : bitonic;
        // keep alloc size monotonic across the nrows <= 2 bitonic fallback so gallocr never ping-pongs
        if (simd_width == 64) {
            const int64_t ncols   = op->src[0]->ne[0];
            const int32_t k_param = ggml_get_op_params_i32(op, 0);
            const int64_t top_k   = k_param > 0 ? k_param : op->ne[0];
            if (top_k <= 128 && ncols >= 32768 && TOSH_ENV("TOSH_TOP_K_RADIX_W64_FORCE") == nullptr) {
                const size_t bitonic_2 = 2*sizeof(int32_t)*(size_t) ncols*2;
                if (bitonic_2 > total) {
                    total = bitonic_2;
                }
            }
        }
    } else {
        total = 2*sizeof(int32_t)*ggml_nelements(op->src[0]);
    }

    return total - tensor_bytes;
}

int ggml_metal_op_top_k(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (ggml_metal_op_top_k_use_argmax(op)) {
        ggml_metal_op_top_k_argmax(ctx, idx);
    } else if (ggml_metal_op_top_k_use_radix(op, ggml_metal_device_get_props(ctx->dev)->simd_width)) {
        ggml_metal_op_top_k_radix(ctx, idx);
    } else {
        ggml_metal_op_top_k_bitonic(ctx, idx);
    }

    return 1;
}

int ggml_metal_op_tri(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_tri args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_tri(lib, op);

    int nth = 32; // SIMD width

    while (nth < ne00 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, ne00);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_opt_step_adamw(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_opt_step_adamw(lib, op);

    const int64_t np = ggml_nelements(op->src[0]);
    ggml_metal_kargs_opt_step_adamw args = {
        /*.np =*/ np,
    };

    int ida = 0;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), ida++);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);
    const int64_t n = (np + nth - 1) / nth;

    ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_opt_step_sgd(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_opt_step_sgd(lib, op);

    const int64_t np = ggml_nelements(op->src[0]);
    ggml_metal_kargs_opt_step_sgd args = {
        /*.np =*/ np,
    };

    int ida = 0;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);
    const int64_t n = (np + nth - 1) / nth;

    ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_count_equal(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS(int32_t,  ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);

    {
        ggml_metal_kargs_memset args = { /*.val =*/ 0 };

        auto pipeline = ggml_metal_library_get_pipeline_memset(lib, op);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 1);

        ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, 1, 1, 1);
    }

    ggml_metal_op_concurrency_reset(ctx);

    {
        ggml_metal_kargs_count_equal args = {
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.nb10 =*/ nb10,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.nb13 =*/ nb13,
        };

        auto pipeline = ggml_metal_library_get_pipeline_count_equal(lib, op);

        const size_t smem = pipeline.smem;

        const int nth = ggml_metal_device_get_props(ctx->dev)->simd_width*pipeline.nsg;

        GGML_ASSERT(nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);
    }

    return 1;
}

int ggml_metal_op_soft_max_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale,    ((const int32_t *) op->op_params) + 0, sizeof(scale));
    memcpy(&max_bias, ((const int32_t *) op->op_params) + 1, sizeof(max_bias));

    GGML_ASSERT(max_bias == 0.0f);

    const bool use_vec4 = (ne00 % 4) == 0;

    ggml_metal_kargs_soft_max_back args = {
        /*.ne00   =*/ ne00,
        /*.ne00_4 =*/ ne00/4,
        /*.nb01   =*/ nb01,
        /*.nb02   =*/ nb02,
        /*.nb03   =*/ nb03,
        /*.nb11   =*/ nb11,
        /*.nb12   =*/ nb12,
        /*.nb13   =*/ nb13,
        /*.nb1    =*/ nb1,
        /*.nb2    =*/ nb2,
        /*.nb3    =*/ nb3,
        /*.scale  =*/ scale,
    };

    auto pipeline = ggml_metal_library_get_pipeline_soft_max_back(lib, op);

    int nth = 32; // SIMD width

    if (use_vec4) {
        const int ne00_4 = ne00/4;
        while (nth < ne00_4 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
            nth *= 2;
        }
    } else {
        while (nth < ne00 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
            nth *= 2;
        }
    }

    nth = std::max(1, nth);
    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_rms_norm_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ne00 % 4 == 0);

    float eps;
    memcpy(&eps, op->op_params, sizeof(float));

    ggml_metal_kargs_rms_norm_back args = {
        /*.ne00   =*/ ne00,
        /*.ne00_4 =*/ ne00/4,
        /*.nb01   =*/ nb01,
        /*.nb02   =*/ nb02,
        /*.nb03   =*/ nb03,
        /*.nb11   =*/ nb11,
        /*.nb12   =*/ nb12,
        /*.nb13   =*/ nb13,
        /*.nb1    =*/ nb1,
        /*.nb2    =*/ nb2,
        /*.nb3    =*/ nb3,
        /*.eps    =*/ eps,
    };

    auto pipeline = ggml_metal_library_get_pipeline_rms_norm_back(lib, op);

    int nth = 32; // SIMD width

    while (nth < ne00/4 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_repeat_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_repeat_back(lib);

    ggml_metal_kargs_repeat args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_cross_entropy_rows(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool back = op->op == GGML_OP_CROSS_ENTROPY_ROWS_BACK;
    const ggml_tensor * logits = back ? op->src[1] : op->src[0];

    ggml_metal_kargs_cross_entropy_rows args = {
        /*.ne00 =*/ (int32_t) logits->ne[0],
        /*.nb01 =*/ logits->nb[1],
        /*.nb1  =*/ op->nb[1],
    };

    auto pipeline = ggml_metal_library_get_pipeline_by_name(lib, back ? "kernel_cross_entropy_rows_back_f32" : "kernel_cross_entropy_rows_f32");

    const int nth = std::min(1024, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    int ib = 1;
    for (int j = 0; j < (back ? 3 : 2); ++j) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[j]), ib++);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), ib);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*sizeof(float), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ggml_nrows(logits), 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_count_equal_masked(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    ggml_metal_kargs_count_equal_masked args = {
        /*.n =*/ (int32_t) op->src[0]->ne[0],
    };

    auto pipeline = ggml_metal_library_get_pipeline_by_name(lib, "kernel_count_equal_masked");

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*sizeof(int32_t), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, 256, 1, 1);

    return 1;
}

int ggml_metal_op_flash_attn_ext_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * q      = op->src[0];
    const ggml_tensor * k      = op->src[1];
    const ggml_tensor * v      = op->src[2];
    const ggml_tensor * mask   = op->src[3];
    const ggml_tensor * o      = op->src[4];
    const ggml_tensor * grad_o = op->src[5];
    const ggml_tensor * stats  = op->src[6];

    const int32_t target = ggml_get_op_params_i32(op, 5);

    float scale;
    memcpy(&scale, op->op_params, sizeof(float));

    ggml_metal_kargs_flash_attn_ext_back args = {
        /*.ne01 =*/ (int32_t) q->ne[1],
        /*.ne02 =*/ (int32_t) q->ne[2],
        /*.ne11 =*/ (int32_t) k->ne[1],
        /*.ne12 =*/ (int32_t) k->ne[2],
        /*.ne13 =*/ (int32_t) k->ne[3],
        q->nb[1], q->nb[2], q->nb[3],
        k->nb[1], k->nb[2], k->nb[3],
        v->nb[1], v->nb[2], v->nb[3],
        mask ? mask->nb[1] : 0, mask ? mask->nb[2] : 0, mask ? mask->nb[3] : 0,
        mask ? (int32_t) mask->ne[2] : 1, mask ? (int32_t) mask->ne[3] : 1,
        mask ? 1 : 0,
        o->nb[1], o->nb[2], o->nb[3],
        grad_o->nb[1], grad_o->nb[2], grad_o->nb[3],
        stats ? stats->nb[1] : 0, stats ? stats->nb[2] : 0, stats ? stats->nb[3] : 0,
        op->nb[1], op->nb[2], op->nb[3],
        /*.scale =*/ scale,
    };

    const char * pass = target == GGML_FLASH_ATTN_EXT_BACK_STATS ? "stats" : (target == GGML_FLASH_ATTN_EXT_BACK_DQ ? "dq" : "dkv");
    char name[96];
    snprintf(name, sizeof(name), "kernel_flash_attn_ext_back_%s_d%d_%s", pass, (int) k->ne[0], ggml_type_name(k->type));
    auto pipeline = ggml_metal_library_get_pipeline_by_name(lib, name);

    // an absent mask binds q in its slot; the kernels read it only when has_mask is set
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(q),                 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(k),                 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(v),                 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mask ? mask : q),   4);
    if (target == GGML_FLASH_ATTN_EXT_BACK_STATS) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(o),      5);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(grad_o), 6);
    } else {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(grad_o), 5);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(stats),  6);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),                7);

    const int nsg = 8;
    if (target == GGML_FLASH_ATTN_EXT_BACK_DKV) {
        ggml_metal_encoder_dispatch_threadgroups(enc, (k->ne[1] + nsg - 1)/nsg, k->ne[2], k->ne[3], 32, nsg, 1);
    } else {
        ggml_metal_encoder_dispatch_threadgroups(enc, (q->ne[1] + nsg - 1)/nsg, q->ne[2], q->ne[3], 32, nsg, 1);
    }

    return 1;
}
