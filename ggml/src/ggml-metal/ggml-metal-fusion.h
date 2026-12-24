// single source of truth for the fusions supported by the Metal backend
//
// every fusable subgraph is declared exactly once as a ggml_metal_fusion entry in
// the table in ggml-metal-fusion.cpp. both the graph optimizer (ggml_metal_fusion_max)
// and the op encoders (ggml_metal_fusion_next) consult this same table with the same device
// properties. a check that passes in FULL mode also passes in STRUCTURAL mode, so the encoders
// fuse only groups that the optimizer may pack.

#pragma once

#include "ggml-impl.h"

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_metal_device_props;

// the maximum number of nodes that can be fused in a single kernel
// (also the maximum length of a packed fusion group during graph optimization)
#define GGML_METAL_FUSION_MAX 64

typedef enum ggml_metal_fusion_mode {
    // structural checks for the graph optimizer, which runs before the graph tensors are allocated (weights
    // already are); a check may skip conditions that differ between batch sizes, and so accept more than FULL
    GGML_METAL_FUSION_STRUCTURAL = 0,
    // full checks, including buffer placement; used by the op encoders
    GGML_METAL_FUSION_FULL,
} ggml_metal_fusion_mode;

// identifier of each fusion pattern so the op encoders know which kernel to use
typedef enum ggml_metal_fusion_id {
    GGML_METAL_FUSION_NONE = 0,
    GGML_METAL_FUSION_NORM_MUL,     // NORM/RMS_NORM + MUL
    GGML_METAL_FUSION_NORM_MUL_ADD, // NORM/RMS_NORM + MUL + ADD
    GGML_METAL_FUSION_NORM_SCALE,   // NORM/RMS_NORM + SCALE
    GGML_METAL_FUSION_ADD_CHAIN,    // ADD x N (N in [2, 7])
    GGML_METAL_FUSION_SNAKE,        // MUL + SIN + SQR + MUL + ADD
    GGML_METAL_FUSION_GDN_CACHE,    // GATED_DELTA_NET + CPY (write snapshots into the recurrent cache)
    GGML_METAL_FUSION_TOPK_MOE,     // SOFT_MAX + ARGSORT + GET_ROWS + norm/scale (MoE routing)
    GGML_METAL_FUSION_MOE_REDUCE,   // MUL + expert VIEWs + ADD chain (MoE output reduction)
    GGML_METAL_FUSION_SSM_CONV_SILU,      // SSM_CONV + UNARY (silu)
    GGML_METAL_FUSION_SSM_CONV_BIAS_SILU, // SSM_CONV + ADD(bias) + UNARY (silu)
    GGML_METAL_FUSION_SSM_CONV_RES,       // SSM_CONV + ADD + SCALE [+ ADD]
    GGML_METAL_FUSION_CONVOLVE_DEC,  // CONCAT + CPY(state) + SSM_CONV + ADD + SCALE [+ ADD]
    GGML_METAL_FUSION_CONVOLVE_DYN_DEC,  // CONCAT + CPY(state) + SSM_CONV + dynamic taps + ADD + SCALE
    GGML_METAL_FUSION_CONVOLVE_SILU_DEC, // CONCAT + CPY(state) + SSM_CONV + SILU
    GGML_METAL_FUSION_CONVOLVE_SILU_REPLAY, // GET_ROWS + CONCAT + CPY(state) + CONT(TRANSPOSE) + SSM_CONV + SILU
    GGML_METAL_FUSION_ATTN_RES_MIX,      // [RMS_NORM +] CONCAT + [REPEAT +] MUL_MAT + SOFT_MAX + CONT + MUL_MAT
    GGML_METAL_FUSION_SITU,              // beta*tanh(g/beta)*sigmoid(g) * [lb*tanh(u/lb) | u]
    GGML_METAL_FUSION_UNARY_MUL,         // [CONT +] UNARY(sigmoid/silu) + MUL
    GGML_METAL_FUSION_SIG_SCALE_HC_POST, // [SCALE +] UNARY(sigmoid) + SCALE + DSV4_HC_POST(nocomb)
    GGML_METAL_FUSION_NORM_MUL_GATED,    // RMS_NORM + MUL(w) + UNARY(sigmoid/silu)(z) + MUL
    GGML_METAL_FUSION_L2_NORM_SCALE, // [MUL +] L2_NORM + SCALE
    GGML_METAL_FUSION_CONTROL,       // gated mix: (1 - tanh(w_f*g))*cur + tanh(w_g*g)*msg
    GGML_METAL_FUSION_CONT_MM_SHORT, // CONT(TRANSPOSE(s)) + MUL_MAT(cont, y) for short K
    GGML_METAL_FUSION_REL_POS_MASK,  // CONT(PERMUTE(bias)) + GET_ROWS(idxs) + CPY(F16) + ADD(mask)
    GGML_METAL_FUSION_PAD_MM_SUB,    // PAD(0,1) + MUL_MAT(short) + SUB(sinks)
    GGML_METAL_FUSION_CONCAT_RMS_MM, // CONCAT(dim=1) + RMS_NORM + [RESHAPE] + MUL_MAT
    GGML_METAL_FUSION_CONCAT_RMS,    // CONCAT(dim=1) + RMS_NORM
    GGML_METAL_FUSION_MUL_MAT_ADD,  // MUL_MAT + ADD (residual added in the few-row MMA store)
    GGML_METAL_FUSION_MUL_MAT_MULTI,// 2..4 adjacent decode MUL_MAT sharing src1
    GGML_METAL_FUSION_SCALE_UNARY,   // SCALE + UNARY (silu/sigmoid) [+ SCALE]
    GGML_METAL_FUSION_CONV1D_DW_SILU,// IM2COL + MUL_MAT + CONT(PERMUTE) + UNARY(silu)
    GGML_METAL_FUSION_KPOOL_UPDATE,  // GET_ROWS + CONT + ADD*(kpool-1) + SCALE + RMS_NORM + MUL + ROPE + SET_ROWS
    GGML_METAL_FUSION_DENSE_GATE_UP_ACT, // 2x MUL_MAT (gate+up, M=1) + SWIGLU/SWIGLU_OAI/SWIGLU_CLAMP
    GGML_METAL_FUSION_RMS_NORM_MUL_ROPE, // RMS_NORM + MUL(w) + ROPE (single SIMD-group, D <= 256)
    GGML_METAL_FUSION_HC_POST_NORM_MUL,  // [SCALE +] SIGMOID + SCALE + DSV4_HC_POST(nocomb) + RMS_NORM + MUL
    GGML_METAL_FUSION_HC_UP_PRE_GATED,   // SCALE + SILU + MUL_MAT(w_up, lo) + DSV4_HC_PRE_GATED
    GGML_METAL_FUSION_ATTN_RES_MIX_NORM, // ATTN_RES_MIX + 1Q/3Q trailing RMS_NORM + MUL(w_q)
    GGML_METAL_FUSION_KV_NORM_STORE,     // (L2_NORM + SCALE | RMS_NORM) + SET_ROWS (F16/F32/Q8_0)
    GGML_METAL_FUSION_MSA_BLOCK_SCORE,   // GET_ROWS + MUL_MAT + ADD(pm) + POOL_2D(MAX) + ADD(bias)
    GGML_METAL_FUSION_RELU_CLAMP_SQR,    // SCALE + TANH + SCALE + RELU + SQR
    GGML_METAL_FUSION_HC3_WRITE,         // MUL_MAT(w[1,3], u) + MUL_MAT(mix[3,3], streams) + ADD
    GGML_METAL_FUSION_HC3_READ_NORM,     // MUL_MAT(w[3,1], streams) + [RESHAPE] + RMS_NORM + MUL(norm)
    GGML_METAL_FUSION_ADD_RMS_NORM_MUL,  // ADD + RMS_NORM + MUL (plain residual, n_peers == 0)
} ggml_metal_fusion_id;

struct ggml_metal_fusion; // defined in ggml-metal-fusion.cpp

typedef struct ggml_metal_fusion ggml_metal_fusion;

// access the fusion identifier without exposing the full pattern definition
ggml_metal_fusion_id ggml_metal_fusion_get_id(const struct ggml_metal_fusion * fusion);

// apply any alloc-dependencies required by the fused kernels during graph optimize
void ggml_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, struct ggml_tensor *, struct ggml_tensor *),
        struct ggml_cgraph * gf);

// unified analysis for gated_delta_net state/l2/raw/replay fusions; shared by alloc-deps, skip, and dispatch
typedef struct ggml_metal_gdn_plan {
    const struct ggml_tensor * rows_src;
    const struct ggml_tensor * fold_dst;

    const struct ggml_tensor * pk_gr;
    const struct ggml_tensor * pv_gr;
    const struct ggml_tensor * pgb_gr;
    const struct ggml_tensor * prows;
    bool                       use_prows;

    const struct ggml_tensor * cpy_k;
    const struct ggml_tensor * cpy_v;
    const struct ggml_tensor * cpy_g;
    const struct ggml_tensor * cpy_b;
    bool                       has_store_pend;

    const struct ggml_tensor * l2q_norm;
    const struct ggml_tensor * l2q_scale;
    const struct ggml_tensor * l2q_x;
    float                      eps_q;
    bool                       use_l2q;

    const struct ggml_tensor * l2k_norm;
    const struct ggml_tensor * l2k_scale;
    const struct ggml_tensor * l2k_x;
    float                      eps_k;
    bool                       use_l2k;

    const struct ggml_tensor * raw_sig;
    const struct ggml_tensor * raw_add;
    const struct ggml_tensor * raw_sp;
    const struct ggml_tensor * raw_mul;
    const struct ggml_tensor * raw_sc1;
    const struct ggml_tensor * raw_gsig;
    const struct ggml_tensor * raw_sc2;
    const struct ggml_tensor * raw_alpha;
    const struct ggml_tensor * raw_beta;
    const struct ggml_tensor * raw_dt;
    const struct ggml_tensor * raw_a;
    float                      raw_lb;
    int                        raw_mode; // 0: a * softplus(x + dt), 1: raw_lb / (1 + exp((x + dt) * a))
    bool                       use_raw_fuse;

    int                        last_idx;
} ggml_metal_gdn_plan;

struct ggml_metal_gdn_plan ggml_metal_gdn_analyze(const struct ggml_cgraph * gf, int gidx, bool check_mem);

// unified analysis for ssm_scan dt/state-fold/post-swiglu fusions; shared by alloc-deps, skip, and dispatch
typedef struct ggml_metal_ssm_scan_plan {
    const struct ggml_tensor * dt_cont;
    const struct ggml_tensor * dt_add;
    const struct ggml_tensor * dt_raw;
    const struct ggml_tensor * dt_b;
    bool                       use_dt_fuse;

    const struct ggml_tensor * fold_cpy;
    const struct ggml_tensor * fold_dst;

    const struct ggml_tensor * post_mul;
    const struct ggml_tensor * post_add;
    const struct ggml_tensor * post_z_cont;
    const struct ggml_tensor * post_glu;
    const struct ggml_tensor * post_d;
    const struct ggml_tensor * post_z_raw;
    bool                       use_post_fuse;

    int                        last_idx;
} ggml_metal_ssm_scan_plan;

struct ggml_metal_ssm_scan_plan ggml_metal_ssm_scan_analyze(const struct ggml_cgraph * gf, int gidx, bool check_mem);

// ---- shared fusion info ---------------------------------------------------

// shared fusion debugging context, owned by the device; newly created backend contexts for that
// device register with it so the fusion counters are race-free and accumulate across contexts.
struct ggml_metal_fusion_info; // defined in ggml-metal-fusion.cpp

struct ggml_metal_fusion_info * ggml_metal_fusion_info_init(bool enabled, int debug);
void ggml_metal_fusion_info_free(struct ggml_metal_fusion_info * finfo);

bool ggml_metal_fusion_info_enabled(const struct ggml_metal_fusion_info * finfo);
bool ggml_metal_fusion_info_stats  (const struct ggml_metal_fusion_info * finfo);
int  ggml_metal_fusion_info_debug  (const struct ggml_metal_fusion_info * finfo);

int          ggml_metal_fusion_info_n_fusions(const struct ggml_metal_fusion_info * finfo);
const char * ggml_metal_fusion_info_label    (const struct ggml_metal_fusion_info * finfo, int idx);
uint64_t     ggml_metal_fusion_info_count    (const struct ggml_metal_fusion_info * finfo, int idx);

void ggml_metal_fusion_info_count_fusion(struct ggml_metal_fusion_info * finfo, const struct ggml_metal_fusion * fusion);
void ggml_metal_fusion_info_set_enabled (struct ggml_metal_fusion_info * finfo, bool enabled);

void ggml_metal_fusion_info_stats_init (      struct ggml_metal_fusion_info * finfo);
void ggml_metal_fusion_info_stats_reset(      struct ggml_metal_fusion_info * finfo);
int  ggml_metal_fusion_info_stats_get  (const struct ggml_metal_fusion_info * finfo, const char ** labels, uint64_t * counts, int n);
void ggml_metal_fusion_info_labels_init(      struct ggml_metal_fusion_info * finfo);

// compute phase: longest fusion starting at idx (a position in node_idxs) that matches in `mode` on a device with
// props. returns the matching pattern (nullptr if no fusion) and sets *n_out to the number of nodes consumed.
const ggml_metal_fusion * ggml_metal_fusion_next(
        const struct ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        ggml_metal_fusion_mode mode,
        int * n_out);

// optimize phase: maximum number of nodes starting at idx (a raw sequential graph index) that
// could be fused on a device with props, chaining patterns back-to-back. returns at least 1.
int ggml_metal_fusion_max(const struct ggml_cgraph * gf, int idx);

#ifdef __cplusplus
}
#endif
