// Regression tests for C3 sparse-attention below-budget elision and fused MSA mask:
//   - MiniMax-M3.1 MSA (batch skip, decode canonical visibility & parity, above-budget TOP_K_MASK)
//   - GLM-5.3-Flash DSA (trunk + MTP below-bound skip, fused/unfused/F32 mask parity, rollback & restore)

#include "common.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct env_override {
    std::string name;
    bool had = false;
    std::string prev;

    env_override(const char * n, const char * val) : name(n) {
        const char * old = std::getenv(n);
        if (old != nullptr) {
            had  = true;
            prev = old;
        }
        if (val != nullptr) {
            setenv(n, val, 1);
        } else {
            unsetenv(n);
        }
    }

    ~env_override() {
        if (had) {
            setenv(name.c_str(), prev.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
    }
};

static double calc_nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size() && !a.empty());
    double mse_ab = 0.0;
    double mse_a0 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        mse_ab += d * d;
        mse_a0 += (double) a[i] * (double) a[i];
    }
    return mse_a0 > 0.0 ? mse_ab / mse_a0 : mse_ab;
}

static float calc_max_abs(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, fabsf(a[i] - b[i]));
    }
    return m;
}

static int32_t greedy_id(const float * logits, uint32_t n_vocab) {
    int32_t best = 0;
    for (uint32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > logits[best]) {
            best = (int32_t) i;
        }
    }
    return best;
}

static std::vector<float> g_pool;

static void init_pool(size_t seed, float stdev) {
    g_pool.resize(4 * 1024 * 1024);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, stdev);
    for (float & v : g_pool) {
        v = dist(gen);
    }
}

static void fill_tensor_data(struct ggml_tensor * tensor, void * /*userdata*/) {
    const size_t n = ggml_nelements(tensor);
    std::vector<float> tmp(n);
    const size_t start = std::hash<std::string>{}(tensor->name) % g_pool.size();
    size_t i = 0;
    size_t pos = start;
    while (i < n) {
        const size_t chunk = std::min(g_pool.size() - pos, n - i);
        std::memcpy(tmp.data() + i, g_pool.data() + pos, chunk * sizeof(float));
        i += chunk;
        pos = 0;
    }

    if (strstr(tensor->name, "ssm_a") != nullptr) {
        for (float & v : tmp) {
            v = -fabsf(v);
        }
    } else if (strstr(tensor->name, "exp_probs_b") != nullptr) {
        for (size_t k = 0; k < n; ++k) {
            tmp[k] = 2.0f * (float) k;
        }
    }

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp16(n);
        for (size_t k = 0; k < n; ++k) {
            tmp16[k] = ggml_fp32_to_fp16(tmp[k]);
        }
        ggml_backend_tensor_set(tensor, tmp16.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unsupported tensor type in fixture");
    }
}

struct kv_writer {
    gguf_context * ctx;
    llm_arch arch;
    void u32(llm_kv k, uint32_t v)  { gguf_set_val_u32 (ctx, llama_arch_kv_name(arch, k).c_str(), v); }
    void i32(llm_kv k, int32_t v)   { gguf_set_val_i32 (ctx, llama_arch_kv_name(arch, k).c_str(), v); }
    void f32(llm_kv k, float v)     { gguf_set_val_f32 (ctx, llama_arch_kv_name(arch, k).c_str(), v); }
    void b  (llm_kv k, bool v)      { gguf_set_val_bool(ctx, llama_arch_kv_name(arch, k).c_str(), v); }
    void str(llm_kv k, const char * v) { gguf_set_val_str(ctx, llama_arch_kv_name(arch, k).c_str(), v); }
    void u32v(llm_kv k, const std::vector<uint32_t> & v) {
        gguf_set_arr_data(ctx, llama_arch_kv_name(arch, k).c_str(), GGUF_TYPE_UINT32, v.data(), v.size());
    }
    void f32v(llm_kv k, const std::vector<float> & v) {
        gguf_set_arr_data(ctx, llama_arch_kv_name(arch, k).c_str(), GGUF_TYPE_FLOAT32, v.data(), v.size());
    }
};

static void add_dummy_vocab(gguf_context * gctx, llm_arch arch, uint32_t n_vocab) {
    kv_writer w{ gctx, arch };
    w.str(LLM_KV_TOKENIZER_MODEL, "test");
    std::vector<std::string> toks(n_vocab);
    std::vector<const char *> ptrs(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        toks[i] = "t" + std::to_string(i);
        ptrs[i] = toks[i].c_str();
    }
    gguf_set_arr_str(gctx, llama_arch_kv_name(arch, LLM_KV_TOKENIZER_LIST).c_str(), ptrs.data(), n_vocab);
    w.f32v(LLM_KV_TOKENIZER_SCORES, scores);
}

static gguf_context_ptr make_minimax_gguf(
        uint32_t n_ctx, uint32_t n_layer, uint32_t n_head, uint32_t n_head_kv,
        uint32_t blk, uint32_t topk_blocks, uint32_t local_blocks) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer w{ ret.get(), LLM_ARCH_MINIMAX_M3 };
    const uint32_t n_vocab = 64;
    const uint32_t head_dim = 64;
    const uint32_t n_embd = n_head * head_dim;
    const uint32_t n_ff = 256;

    w.str(LLM_KV_GENERAL_ARCHITECTURE, llama_arch_name(LLM_ARCH_MINIMAX_M3));
    w.u32(LLM_KV_VOCAB_SIZE, n_vocab);
    w.u32(LLM_KV_CONTEXT_LENGTH, n_ctx);
    w.u32(LLM_KV_EMBEDDING_LENGTH, n_embd);
    w.u32(LLM_KV_FEED_FORWARD_LENGTH, n_ff);
    w.u32(LLM_KV_BLOCK_COUNT, n_layer);
    w.u32(LLM_KV_LEADING_DENSE_BLOCK_COUNT, 1);
    w.u32(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
    w.u32(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_kv);
    w.u32(LLM_KV_ATTENTION_KEY_LENGTH, head_dim);
    w.u32(LLM_KV_ATTENTION_VALUE_LENGTH, head_dim);
    w.u32(LLM_KV_ROPE_DIMENSION_COUNT, 32);
    w.f32(LLM_KV_ROPE_FREQ_BASE, 10000.0f);
    w.f32(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    w.u32(LLM_KV_EXPERT_COUNT, 2);
    w.u32(LLM_KV_EXPERT_USED_COUNT, 2);
    w.u32(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
    w.u32(LLM_KV_EXPERT_SHARED_COUNT, 1);
    w.f32(LLM_KV_EXPERT_WEIGHTS_SCALE, 1.0f);
    w.b  (LLM_KV_EXPERT_WEIGHTS_NORM, true);
    w.u32(LLM_KV_EXPERT_GATING_FUNC, 2);
    w.u32(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, n_head_kv);
    w.u32(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, 64);
    w.u32(LLM_KV_ATTENTION_INDEXER_TOP_K, topk_blocks);
    w.u32(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE, blk);
    w.u32(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, local_blocks);
    // all layers sparse (matches MiniMax-M3.1-Flash GGUF)
    w.u32v(LLM_KV_ATTENTION_INDEXER_TYPES, std::vector<uint32_t>(n_layer, 1));
    add_dummy_vocab(ret.get(), LLM_ARCH_MINIMAX_M3, n_vocab);
    return ret;
}

static gguf_context_ptr make_glm5_gguf(
        uint32_t n_ctx, uint32_t n_layer_trunk, uint32_t n_layer_nextn,
        uint32_t top_k, uint32_t kpool, bool select_tail) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer w{ ret.get(), LLM_ARCH_GLM5_NEXT };
    const uint32_t n_vocab = 64;
    const uint32_t n_embd  = 128;
    const uint32_t n_head  = 8;
    const uint32_t n_ff    = 256;
    const uint32_t n_layer_all = n_layer_trunk + n_layer_nextn;

    w.str(LLM_KV_GENERAL_ARCHITECTURE, llama_arch_name(LLM_ARCH_GLM5_NEXT));
    w.u32(LLM_KV_VOCAB_SIZE, n_vocab);
    w.u32(LLM_KV_CONTEXT_LENGTH, n_ctx);
    w.u32(LLM_KV_EMBEDDING_LENGTH, n_embd);
    w.u32(LLM_KV_FEED_FORWARD_LENGTH, n_ff);
    w.u32(LLM_KV_BLOCK_COUNT, n_layer_all);
    w.u32(LLM_KV_NEXTN_PREDICT_LAYERS, n_layer_nextn);
    w.u32(LLM_KV_LEADING_DENSE_BLOCK_COUNT, 1);
    w.u32(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
    // alternating KDA (0) and DSA MLA (1) in trunk, DSA MLA (1) in MTP
    std::vector<uint32_t> n_head_kv(n_layer_all, 0);
    for (uint32_t il = 0; il < n_layer_trunk; ++il) {
        n_head_kv[il] = (il % 2 == 1) ? 1 : 0;
    }
    for (uint32_t il = n_layer_trunk; il < n_layer_all; ++il) {
        n_head_kv[il] = 1;
    }
    w.u32v(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_kv);
    w.u32(LLM_KV_ATTENTION_Q_LORA_RANK, 64);
    w.u32(LLM_KV_ATTENTION_KV_LORA_RANK, 128);
    w.u32(LLM_KV_ATTENTION_KEY_LENGTH, 128);
    w.u32(LLM_KV_ATTENTION_VALUE_LENGTH, 128);
    w.u32(LLM_KV_ATTENTION_KEY_LENGTH_MLA, 64);
    w.u32(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, 64);
    w.u32(LLM_KV_ROPE_DIMENSION_COUNT, 0);
    w.f32(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    w.f32(LLM_KV_ATTENTION_LAYERNORM_EPS, 1e-5f);
    w.u32(LLM_KV_SSM_CONV_KERNEL, 4);
    w.u32(LLM_KV_KDA_HEAD_DIM, 128);
    w.f32(LLM_KV_KDA_GATE_LOWER_BOUND, -5.0f);
    w.u32(LLM_KV_EXPERT_COUNT, 2);
    w.u32(LLM_KV_EXPERT_USED_COUNT, 2);
    w.u32(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
    w.u32(LLM_KV_EXPERT_SHARED_COUNT, 1);
    w.f32(LLM_KV_EXPERT_WEIGHTS_SCALE, 1.0f);
    w.b  (LLM_KV_EXPERT_WEIGHTS_NORM, true);
    w.u32(LLM_KV_EXPERT_GATING_FUNC, 2);
    w.u32(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, 4);
    w.u32(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, 64);
    w.u32(LLM_KV_ATTENTION_INDEXER_TOP_K, top_k);
    w.u32(LLM_KV_ATTENTION_INDEXER_KPOOL, kpool);
    w.b  (LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, select_tail);
    w.u32(LLM_KV_HYPER_CONNECTION_COUNT, 4);
    w.u32(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, 2);
    w.f32(LLM_KV_HYPER_CONNECTION_EPSILON, 1e-6f);
    add_dummy_vocab(ret.get(), LLM_ARCH_GLM5_NEXT, n_vocab);
    return ret;
}

static llama_model_ptr load_fixture(
        gguf_context * gctx,
        const std::vector<ggml_backend_dev_t> & devs,
        llama_split_mode sm = LLAMA_SPLIT_MODE_LAYER) {
    llama_model_params mp = llama_model_default_params();
    std::vector<ggml_backend_dev_t> d = devs;
    d.push_back(nullptr);
    mp.devices = d.data();
    mp.split_mode = sm;
    mp.load_mtp = true;
    mp.progress_callback = [](float, void *) { return true; };
    llama_model_ptr m(llama_model_init_from_user(gctx, fill_tensor_data, nullptr, mp));
    GGML_ASSERT(m != nullptr);
    return m;
}

// Tensor capture callback for byte-for-byte mask & node-execution verification
struct captured_tensor {
    std::string name;
    ggml_type   type = GGML_TYPE_F32;
    int64_t     ne[4] = { 0, 0, 0, 0 };
    std::vector<uint8_t> bytes;
};

struct eval_capture {
    bool record_bytes = true;
    int  cnt_msa_bs         = 0;
    int  cnt_attn_ops       = 0;
    int  cnt_msa_dec_cells  = 0;
    int  cnt_msa_dec_mask   = 0;
    int  cnt_idx_score      = 0;
    int  cnt_top_k_mask_op  = 0;
    std::vector<captured_tensor> attn_masks;
    std::vector<captured_tensor> dec_cells;
    std::vector<captured_tensor> dec_masks;

    void reset() {
        cnt_msa_bs = cnt_attn_ops = 0;
        cnt_msa_dec_cells = cnt_msa_dec_mask = 0;
        cnt_idx_score = cnt_top_k_mask_op = 0;
        attn_masks.clear();
        dec_cells.clear();
        dec_masks.clear();
    }

    static bool has_prefix(const char * s, const char * p) {
        return std::strncmp(s, p, std::strlen(p)) == 0;
    }

    static captured_tensor copy_tensor(struct ggml_tensor * t) {
        captured_tensor ct;
        ct.name = t->name;
        ct.type = t->type;
        for (int d = 0; d < 4; ++d) {
            ct.ne[d] = t->ne[d];
        }
        const size_t nb = ggml_nbytes(t);
        ct.bytes.resize(nb);
        GGML_ASSERT(ggml_is_contiguous(t));
        ggml_backend_tensor_get(t, ct.bytes.data(), 0, nb);
        return ct;
    }

    static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
        auto * self = static_cast<eval_capture *>(ud);
        const char * nm = t->name;
        const bool is_view      = t->view_src != nullptr;
        const bool is_msa_bs    = !is_view && has_prefix(nm, "msa_bs-");
        const bool is_msa_dcell = !is_view && has_prefix(nm, "msa_dec_cells-");
        const bool is_msa_dmask = !is_view && has_prefix(nm, "msa_dec_mask-");
        const bool is_idx_score = t->op == GGML_OP_LIGHTNING_INDEXER;
        const bool is_fa        = t->op == GGML_OP_FLASH_ATTN_EXT;
        const bool is_sm_attn   = t->op == GGML_OP_SOFT_MAX && has_prefix(nm, "kq_soft_max-");

        if (ask) {
            if (t->op == GGML_OP_TOP_K_MASK) {
                self->cnt_top_k_mask_op++;
            }
            if (is_msa_bs)    { self->cnt_msa_bs++; return false; }
            if (is_idx_score) { self->cnt_idx_score++; return false; }
            if (is_fa || is_sm_attn) {
                self->cnt_attn_ops++;
                return self->record_bytes;
            }
            if (is_msa_dcell) { self->cnt_msa_dec_cells++; return self->record_bytes; }
            if (is_msa_dmask) { self->cnt_msa_dec_mask++;  return self->record_bytes; }
            return false;
        }

        if (self->record_bytes) {
            if (is_fa && t->src[3] != nullptr) {
                self->attn_masks.push_back(copy_tensor(t->src[3]));
            } else if (is_sm_attn && t->src[1] != nullptr) {
                self->attn_masks.push_back(copy_tensor(t->src[1]));
            } else if (is_msa_dcell) {
                self->dec_cells.push_back(copy_tensor(t));
            } else if (is_msa_dmask) {
                self->dec_masks.push_back(copy_tensor(t));
            }
        }
        return true;
    }
};

static bool fp16_is_zero(ggml_fp16_t h) {
    return ggml_fp16_to_fp32(h) == 0.0f;
}

static bool fp16_is_ninf(ggml_fp16_t h) {
    const float v = ggml_fp16_to_fp32(h);
    return std::isinf(v) && v < 0.0f;
}

// Compare MiniMax batch mask: below [n_kv, n_tps, 1, ns] vs ref per-stream msa_mask4 [n_kv, n_tps, 1, Hd]
static void verify_minimax_batch_masks_exact(
        const eval_capture & cap_below,
        const eval_capture & cap_ref,
        int n_layer,
        int64_t ns,
        int64_t Hd) {
    GGML_ASSERT((int) cap_below.attn_masks.size() == n_layer);
    GGML_ASSERT((int) cap_ref.attn_masks.size() == n_layer * (int) ns);

    for (int il = 0; il < n_layer; ++il) {
        const auto & tb = cap_below.attn_masks[il];
        GGML_ASSERT(tb.type == GGML_TYPE_F16);
        const int64_t n_kv  = tb.ne[0];
        const int64_t n_tps = tb.ne[1];
        GGML_ASSERT(tb.ne[2] == 1 && tb.ne[3] == ns);
        const auto * pb = reinterpret_cast<const ggml_fp16_t *>(tb.bytes.data());

        for (int64_t st = 0; st < ns; ++st) {
            const auto & tr = cap_ref.attn_masks[(size_t) il * ns + st];
            GGML_ASSERT(tr.type == GGML_TYPE_F16);
            GGML_ASSERT(tr.ne[0] == n_kv && tr.ne[1] == n_tps && tr.ne[2] == 1 && tr.ne[3] == Hd);
            const auto * pr = reinterpret_cast<const ggml_fp16_t *>(tr.bytes.data());

            for (int64_t h = 0; h < Hd; ++h) {
                for (int64_t t = 0; t < n_tps; ++t) {
                    const size_t off_b = (size_t) (st * n_tps + t) * n_kv;
                    const size_t off_r = (size_t) (h  * n_tps + t) * n_kv;
                    if (std::memcmp(pb + off_b, pr + off_r, (size_t) n_kv * sizeof(ggml_fp16_t)) != 0) {
                        for (int64_t c = 0; c < n_kv; ++c) {
                            if (pb[off_b + c] != pr[off_r + c]) {
                                fprintf(stderr, "FAIL MiniMax batch mask mismatch layer=%d st=%lld h=%lld t=%lld c=%lld: below=0x%04x (%g) ref=0x%04x (%g)\n",
                                        il, (long long) st, (long long) h, (long long) t, (long long) c,
                                        (unsigned) pb[off_b + c], ggml_fp16_to_fp32(pb[off_b + c]),
                                        (unsigned) pr[off_r + c], ggml_fp16_to_fp32(pr[off_r + c]));
                                GGML_ABORT("MiniMax batch mask byte mismatch");
                            }
                        }
                    }
                }
            }
        }
    }
}

// Compare MiniMax decode canonical visibility: map reference (msa_dec_cells, msa_dec_mask) back to [0, n_kv)
// and assert exact cell-set equality, multiplicity == 1, no causal/padding/cross-slot leaks; also report order changes.
static int verify_minimax_decode_canonical_visibility(
        const eval_capture & cap_below,
        const eval_capture & cap_ref,
        int n_layer,
        int64_t ns,
        int64_t Hd) {
    GGML_ASSERT((int) cap_below.attn_masks.size() == n_layer);
    GGML_ASSERT((int) cap_ref.dec_cells.size() == n_layer);
    GGML_ASSERT((int) cap_ref.dec_masks.size() == n_layer);
    int order_changes = 0;

    for (int il = 0; il < n_layer; ++il) {
        const auto & tb = cap_below.attn_masks[il];
        const auto & tc = cap_ref.dec_cells[il];
        const auto & tm = cap_ref.dec_masks[il];
        GGML_ASSERT(tb.type == GGML_TYPE_F16 && tc.type == GGML_TYPE_I32 && tm.type == GGML_TYPE_F16);
        const int64_t n_kv = tb.ne[0];
        GGML_ASSERT(tb.ne[1] == 1 && tb.ne[2] == 1 && tb.ne[3] == ns);
        const int64_t n_keys = tc.ne[0];
        GGML_ASSERT(tc.ne[1] == Hd && tc.ne[2] == ns);
        GGML_ASSERT(tm.ne[0] == n_keys && tm.ne[1] == 1 && tm.ne[2] == 1 && tm.ne[3] == Hd * ns);

        const auto * pb = reinterpret_cast<const ggml_fp16_t *>(tb.bytes.data());
        const auto * pc = reinterpret_cast<const int32_t *>(tc.bytes.data());
        const auto * pm = reinterpret_cast<const ggml_fp16_t *>(tm.bytes.data());

        for (int64_t st = 0; st < ns; ++st) {
            std::vector<int32_t> expected_cells;
            for (int64_t c = 0; c < n_kv; ++c) {
                const ggml_fp16_t v = pb[st * n_kv + c];
                if (fp16_is_zero(v)) {
                    expected_cells.push_back((int32_t) c);
                } else {
                    GGML_ASSERT(fp16_is_ninf(v));
                }
            }

            for (int64_t h = 0; h < Hd; ++h) {
                const int64_t ch = st * Hd + h;
                std::vector<int32_t> ref_live_order;
                std::map<int32_t, int> mult;
                for (int64_t k = 0; k < n_keys; ++k) {
                    const ggml_fp16_t mv = pm[ch * n_keys + k];
                    const int32_t cell = pc[ch * n_keys + k];
                    if (fp16_is_zero(mv)) {
                        GGML_ASSERT(cell >= 0 && cell < n_kv);
                        ref_live_order.push_back(cell);
                        mult[cell]++;
                        GGML_ASSERT(mult[cell] == 1 && "duplicate live cell in decode gather");
                    } else {
                        GGML_ASSERT(fp16_is_ninf(mv));
                    }
                }
                if (ref_live_order != expected_cells) {
                    order_changes++;
                }
                std::vector<int32_t> ref_sorted = ref_live_order;
                std::sort(ref_sorted.begin(), ref_sorted.end());
                GGML_ASSERT(ref_sorted == expected_cells && "decode canonical visible cell set mismatch");
            }
        }
    }
    return order_changes;
}

static void verify_masks_byte_equal(const eval_capture & a, const eval_capture & b, const char * label) {
    GGML_ASSERT(a.attn_masks.size() == b.attn_masks.size() && !a.attn_masks.empty());
    for (size_t i = 0; i < a.attn_masks.size(); ++i) {
        const auto & ta = a.attn_masks[i];
        const auto & tb = b.attn_masks[i];
        GGML_ASSERT(ta.type == tb.type);
        for (int d = 0; d < 4; ++d) {
            GGML_ASSERT(ta.ne[d] == tb.ne[d]);
        }
        GGML_ASSERT(ta.bytes.size() == tb.bytes.size());
        if (std::memcmp(ta.bytes.data(), tb.bytes.data(), ta.bytes.size()) != 0) {
            fprintf(stderr, "FAIL %s byte mismatch on mask %zu (%s vs %s)\n", label, i, ta.name.c_str(), tb.name.c_str());
            GGML_ABORT("mask byte mismatch");
        }
    }
}

static llama_context_ptr make_ctx(
        llama_model * model, uint32_t n_ctx, uint32_t n_batch, uint32_t n_ubatch,
        uint32_t n_seq_max, bool kv_unified, uint32_t n_rs_seq,
        llama_flash_attn_type fa_type, eval_capture * cap,
        llama_context_type ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT,
        bool embeddings_nextn = false,
        ggml_type type_kv = GGML_TYPE_F16) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = n_ctx;
    cp.n_batch         = n_batch;
    cp.n_ubatch        = n_ubatch;
    cp.n_seq_max       = n_seq_max;
    cp.kv_unified      = kv_unified;
    cp.n_rs_seq        = n_rs_seq;
    cp.flash_attn_type = fa_type;
    cp.ctx_type        = ctx_type;
    cp.type_k          = type_kv;
    cp.type_v          = type_kv;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    if (cap != nullptr) {
        cp.cb_eval           = eval_capture::cb;
        cp.cb_eval_user_data = cap;
    }
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    GGML_ASSERT(ctx != nullptr);
    if (embeddings_nextn) {
        llama_set_embeddings_nextn(ctx.get(), true, false);
    }
    return ctx;
}

static void run_minimax_suite(
        const std::vector<ggml_backend_dev_t> & devs,
        llama_split_mode sm,
        const char * dev_label,
        bool check_masks) {
    printf("=== MiniMax-M3.1 C3 suite [%s] ===\n", dev_label);

    // 1. Small boundary fixture (blk=4, topk=4 -> bound=16 positions: 15, 16 below; 17 above)
    {
        const uint32_t n_layer = 2;
        const uint32_t n_head  = 4;
        const uint32_t n_hkv   = 4;
        gguf_context_ptr gctx = make_minimax_gguf(64, n_layer, n_head, n_hkv, 4, 4, 1);
        llama_model_ptr model = load_fixture(gctx.get(), devs, sm);
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

        // (a) Batch exact boundary 15, 16, 17 + straddling ubatch (12..19)
        for (int len : { 15, 16, 17, 20 }) {
            eval_capture cap_c3, cap_ref;
            cap_c3.record_bytes  = check_masks;
            cap_ref.record_bytes = check_masks;

            std::vector<float> logits_c3, logits_ref;
            {
                env_override e1("TOSH_MSA_EAGER", "0");
                env_override e2("TOSH_MSA_SKIP_BATCH", "1");
                env_override e3("TOSH_MSA_SKIP_DECODE", "0");
                env_override e4("TOSH_MSA_FUSED_MASK", "0");
                auto ctx = make_ctx(model.get(), 64, 32, 32, 1, false, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, &cap_c3);
                cap_c3.reset();
                common_batch batch(ctx.get());
                for (int p = 0; p < len; ++p) {
                    batch.add((p * 7 + 3) % n_vocab, p, 0, true);
                }
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
                for (int p = 0; p < len; ++p) {
                    const float * lg = llama_get_logits_ith(ctx.get(), p);
                    logits_c3.insert(logits_c3.end(), lg, lg + n_vocab);
                }
            }
            {
                env_override e1("TOSH_MSA_EAGER", "1");
                auto ctx = make_ctx(model.get(), 64, 32, 32, 1, false, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, &cap_ref);
                cap_ref.reset();
                common_batch batch(ctx.get());
                for (int p = 0; p < len; ++p) {
                    batch.add((p * 7 + 3) % n_vocab, p, 0, true);
                }
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
                for (int p = 0; p < len; ++p) {
                    const float * lg = llama_get_logits_ith(ctx.get(), p);
                    logits_ref.insert(logits_ref.end(), lg, lg + n_vocab);
                }
            }

            if (len <= 16) {
                GGML_ASSERT(cap_c3.cnt_attn_ops == (int) n_layer && cap_c3.cnt_msa_bs == 0);
                GGML_ASSERT(cap_ref.cnt_msa_bs == (int) n_layer);
                if (check_masks) {
                    verify_minimax_batch_masks_exact(cap_c3, cap_ref, n_layer, 1, n_hkv);
                }
            } else {
                GGML_ASSERT(cap_c3.cnt_msa_bs == (int) n_layer);
                if (check_masks) {
                    verify_masks_byte_equal(cap_c3, cap_ref, "minimax-above-batch");
                }
            }
            const double err = calc_nmse(logits_ref, logits_c3);
            GGML_ASSERT(err <= 1e-10);
            printf("  [PASS] M2a batch len=%2d: nmse=%.2e attn=%d c3_bs=%d ref_bs=%d\n",
                    len, err, cap_c3.cnt_attn_ops, cap_c3.cnt_msa_bs, cap_ref.cnt_msa_bs);
        }

        // (b) Decode boundary 15 -> 16 -> 17 (canonical visibility + order change report + parity)
        {
            eval_capture cap_c3, cap_ref;
            cap_c3.record_bytes  = check_masks;
            cap_ref.record_bytes = check_masks;

            int total_order_changes = 0;
            double max_dec_nmse = 0.0;
            int greedy_mismatches = 0;

            env_override e_fused("TOSH_MSA_FUSED_MASK", "0");
            std::unique_ptr<llama_context, llama_context_deleter> ctx_c3, ctx_ref;
            {
                env_override e1("TOSH_MSA_EAGER", "0");
                env_override e2("TOSH_MSA_SKIP_BATCH", "1");
                env_override e3("TOSH_MSA_SKIP_DECODE", "1");
                ctx_c3 = make_ctx(model.get(), 64, 32, 32, 1, false, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, &cap_c3);
            }
            {
                env_override e1("TOSH_MSA_EAGER", "1");
                ctx_ref = make_ctx(model.get(), 64, 32, 32, 1, false, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, &cap_ref);
            }

            for (int pos = 0; pos < 20; ++pos) {
                const llama_token tok = (pos * 11 + 5) % n_vocab;
                std::vector<float> lg_c3(n_vocab), lg_ref(n_vocab);
                {
                    env_override e1("TOSH_MSA_EAGER", "0");
                    env_override e2("TOSH_MSA_SKIP_BATCH", "1");
                    env_override e3("TOSH_MSA_SKIP_DECODE", "1");
                    cap_c3.reset();
                    common_batch b(ctx_c3.get());
                    b.add(tok, pos, 0, true);
                    GGML_ASSERT(llama_process(ctx_c3.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    std::memcpy(lg_c3.data(), llama_get_logits_ith(ctx_c3.get(), 0), n_vocab * sizeof(float));
                }
                {
                    env_override e1("TOSH_MSA_EAGER", "1");
                    cap_ref.reset();
                    common_batch b(ctx_ref.get());
                    b.add(tok, pos, 0, true);
                    GGML_ASSERT(llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    std::memcpy(lg_ref.data(), llama_get_logits_ith(ctx_ref.get(), 0), n_vocab * sizeof(float));
                }

                if (pos <= 15) {
                    GGML_ASSERT(cap_c3.cnt_attn_ops == (int) n_layer && cap_c3.cnt_msa_bs == 0);
                    GGML_ASSERT(cap_ref.cnt_msa_bs == (int) n_layer);
                    if (check_masks) {
                        total_order_changes += verify_minimax_decode_canonical_visibility(cap_c3, cap_ref, n_layer, 1, n_hkv);
                    }
                } else {
                    GGML_ASSERT(cap_c3.cnt_msa_bs == (int) n_layer);
                }
                const double err = calc_nmse(lg_ref, lg_c3);
                max_dec_nmse = std::max(max_dec_nmse, err);
                if (greedy_id(lg_c3.data(), n_vocab) != greedy_id(lg_ref.data(), n_vocab)) {
                    greedy_mismatches++;
                }
                GGML_ASSERT(err <= 1e-6);
            }
            printf("  [PASS] M2b decode pos=0..19: max_nmse=%.2e greedy_mismatch=%d raw_order_changes=%d\n",
                    max_dec_nmse, greedy_mismatches, total_order_changes);
        }

        // (b2) Quantized KV cache (Q8_0) parity: batch (0.00e+00) and decode (natural Q8_0 FA vs top-k F16 gather)
        {
            auto run_q8 = [&](bool eager, bool skip_dec) {
                env_override e1("TOSH_MSA_EAGER", eager ? "1" : "0");
                env_override e2("TOSH_MSA_SKIP_BATCH", "1");
                env_override e3("TOSH_MSA_SKIP_DECODE", skip_dec ? "1" : "0");
                env_override e4("TOSH_MSA_FUSED_MASK", "0");
                auto ctx = make_ctx(model.get(), 128, 64, 64, 1, false, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, nullptr,
                        LLAMA_CONTEXT_TYPE_DEFAULT, false, GGML_TYPE_Q8_0);
                std::vector<float> out;
                {
                    common_batch b(ctx.get());
                    for (int p = 0; p < 12; ++p) b.add((p * 7 + 3) % n_vocab, p, 0, p == 11);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    const float * lg = llama_get_logits_ith(ctx.get(), 11);
                    out.insert(out.end(), lg, lg + n_vocab);
                }
                for (int pos = 12; pos < 19; ++pos) {
                    common_batch b(ctx.get());
                    b.add((pos * 7 + 3) % n_vocab, pos, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    const float * lg = llama_get_logits_ith(ctx.get(), 0);
                    out.insert(out.end(), lg, lg + n_vocab);
                }
                return out;
            };
            auto r_ref   = run_q8(true,  false);
            auto r_batch = run_q8(false, false);
            auto r_both  = run_q8(false, true);
            const double e_batch = calc_nmse(r_ref, r_batch);
            const double e_both  = calc_nmse(r_ref, r_both);
            GGML_ASSERT(e_batch <= 1e-10);
            GGML_ASSERT(e_both  <= 1e-4);
            printf("  [PASS] M2b-Q8_0 batch_nmse=%.2e decode_nmse=%.2e\n", e_batch, e_both);
        }

        // (c) Multi-stream -np 2 (kv_unified=false): unequal lengths, same-padded-shape regime switch,
        //     slot reuse, and -np 2 --kv-unified dense negative control
        {
            auto run_np2 = [&](bool eager, bool kv_unified, std::vector<int> & attn_counts, std::vector<int> & bs_counts) {
                env_override e1("TOSH_MSA_EAGER", eager ? "1" : "0");
                env_override e2("TOSH_MSA_SKIP_BATCH", "1");
                env_override e3("TOSH_MSA_SKIP_DECODE", "1");
                env_override e4("TOSH_MSA_FUSED_MASK", "0");
                eval_capture cap;
                cap.record_bytes = false;
                auto ctx = make_ctx(model.get(), 128, 64, 64, 2, kv_unified, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, &cap);
                std::vector<float> all_logits;
                auto append_all = [&](int n) {
                    for (int i = 0; i < n; ++i) {
                        const float * lg = llama_get_logits_ith(ctx.get(), i);
                        all_logits.insert(all_logits.end(), lg, lg + n_vocab);
                    }
                };

                // prefill seq 0 (12 toks, below) and seq 1 (20 toks, above)
                {
                    cap.reset();
                    common_batch b(ctx.get());
                    for (int p = 0; p < 12; ++p) b.add((p * 3 + 1) % n_vocab, p, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    attn_counts.push_back(cap.cnt_attn_ops);
                    bs_counts.push_back(cap.cnt_msa_bs);
                    append_all(12);
                }
                {
                    cap.reset();
                    common_batch b(ctx.get());
                    for (int p = 0; p < 20; ++p) b.add((p * 5 + 2) % n_vocab, p, 1, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    attn_counts.push_back(cap.cnt_attn_ops);
                    bs_counts.push_back(cap.cnt_msa_bs);
                    append_all(20);
                }
                // joint batch (2 toks each -> seq 1 over budget -> fallback to sparse)
                {
                    cap.reset();
                    common_batch b(ctx.get());
                    for (int k = 0; k < 2; ++k) b.add((k + 30) % n_vocab, 12 + k, 0, true);
                    for (int k = 0; k < 2; ++k) b.add((k + 40) % n_vocab, 20 + k, 1, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    attn_counts.push_back(cap.cnt_attn_ops);
                    bs_counts.push_back(cap.cnt_msa_bs);
                    append_all(4);
                }
                // solo seq 0: pos 14, 15 (still below bound = 16 even while seq 1 holds n_ps constant!)
                {
                    cap.reset();
                    common_batch b(ctx.get());
                    b.add(50 % n_vocab, 14, 0, true);
                    b.add(51 % n_vocab, 15, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    attn_counts.push_back(cap.cnt_attn_ops);
                    bs_counts.push_back(cap.cnt_msa_bs);
                    append_all(2);
                }
                // same-padded-shape regime change: seq 0 crosses 16 -> 17 while seq 1 stays at 22!
                {
                    cap.reset();
                    common_batch b(ctx.get());
                    b.add(52 % n_vocab, 16, 0, true);
                    b.add(53 % n_vocab, 17, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    attn_counts.push_back(cap.cnt_attn_ops);
                    bs_counts.push_back(cap.cnt_msa_bs);
                    append_all(2);
                }
                // slot reuse: clear seq 0 and refill with 6 tokens -> back below bound!
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1));
                {
                    cap.reset();
                    common_batch b(ctx.get());
                    for (int p = 0; p < 6; ++p) b.add((p * 9 + 4) % n_vocab, p, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    attn_counts.push_back(cap.cnt_attn_ops);
                    bs_counts.push_back(cap.cnt_msa_bs);
                    append_all(6);
                }
                return all_logits;
            };

            std::vector<int> ac_c3, bs_c3, ac_ref, bs_ref;
            auto lg_c3  = run_np2(false, false, ac_c3,  bs_c3);
            auto lg_ref = run_np2(true,  false, ac_ref, bs_ref);
            // step 0: seq0(12) below; step 1: seq1(20) above; step 2: joint above;
            // step 3: seq0(14..15) below (same n_ps); step 4: seq0(16..17) above (same n_ps); step 5: reuse seq0(6) below
            GGML_ASSERT(ac_c3[0] == (int) n_layer && bs_c3[0] == 0);
            GGML_ASSERT(bs_c3[1] == (int) n_layer);
            GGML_ASSERT(bs_c3[2] == (int) n_layer * 2);
            GGML_ASSERT(ac_c3[3] == (int) n_layer && bs_c3[3] == 0);
            GGML_ASSERT(bs_c3[4] == (int) n_layer);
            GGML_ASSERT(ac_c3[5] == (int) n_layer && bs_c3[5] == 0);
            const double err = calc_nmse(lg_ref, lg_c3);
            GGML_ASSERT(err <= 1e-10);

            // Negative control: --kv-unified with -np 2 uses dense fallback (no msa_bs in either arm)
            std::vector<int> ac_u1, bs_u1, ac_u2, bs_u2;
            auto lg_u1 = run_np2(false, true, ac_u1, bs_u1);
            auto lg_u2 = run_np2(true,  true, ac_u2, bs_u2);
            for (size_t k = 0; k < bs_u1.size(); ++k) {
                GGML_ASSERT(bs_u1[k] == 0 && bs_u2[k] == 0);
            }
            GGML_ASSERT(calc_nmse(lg_u2, lg_u1) == 0.0);
            printf("  [PASS] M2c -np 2 MSA unequal/regime-switch/slot-reuse nmse=%.2e; --kv-unified neg-control=0.0\n", err);
        }

        // (d) Continuous below -> above -> checkpoint save -> rollback below -> above -> restore -> above
        //     + forced partial speculative batch verify + rollback, vs forced reference AND clean replay
        {
            auto run_lifecycle = [&](bool eager, bool skip_dec) {
                env_override e1("TOSH_MSA_EAGER", eager ? "1" : "0");
                env_override e2("TOSH_MSA_SKIP_BATCH", "1");
                env_override e3("TOSH_MSA_SKIP_DECODE", skip_dec ? "1" : "0");
                env_override e4("TOSH_MSA_FUSED_MASK", "0");
                auto ctx = make_ctx(model.get(), 64, 32, 32, 1, false, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, nullptr);
                std::vector<float> out;
                auto push = [&](int idx) {
                    const float * lg = llama_get_logits_ith(ctx.get(), idx);
                    out.insert(out.end(), lg, lg + n_vocab);
                };

                // 1. Below bound (14 tokens)
                {
                    common_batch b(ctx.get());
                    for (int p = 0; p < 14; ++p) b.add((p * 7 + 1) % n_vocab, p, 0, false);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                }
                // 2. Speculative verify crossing bound (pos 14..18 = 5 tokens, accepted prefix = 14..15, reject 16..18)
                {
                    common_batch b(ctx.get());
                    for (int p = 14; p < 19; ++p) b.add((p * 7 + 1) % n_vocab, p, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    push(2); // first selective step (pos 16)
                    push(4);
                }
                // Save checkpoint at len=19 (above bound)
                const size_t sz = llama_state_seq_get_size(ctx.get(), 0);
                std::vector<uint8_t> ckpt(sz);
                GGML_ASSERT(llama_state_seq_get_data(ctx.get(), ckpt.data(), ckpt.size(), 0) == sz);

                // Rollback rejected draft tokens [16..18] -> back BELOW bound (len=16)!
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 16, -1));

                // Decode pos 16 (first selective step after rollback!) and pos 17..19
                for (int p = 16; p < 20; ++p) {
                    common_batch b(ctx.get());
                    b.add((p * 7 + 1) % n_vocab, p, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    push(0);
                }

                // Truncate way back below bound (len=10), refill to 15 (below), then restore checkpoint (len=19)
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 10, -1));
                {
                    common_batch b(ctx.get());
                    for (int p = 10; p < 15; ++p) b.add((p * 13 + 2) % n_vocab, p, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    push(4);
                }
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1));
                GGML_ASSERT(llama_state_seq_set_data(ctx.get(), ckpt.data(), ckpt.size(), 0) == sz);

                // Continue above bound from restored checkpoint (pos 19..22)
                {
                    common_batch b(ctx.get());
                    for (int p = 19; p < 23; ++p) b.add((p * 7 + 1) % n_vocab, p, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    push(0);
                    push(3);
                }
                return out;
            };

            auto lg_ref     = run_lifecycle(true,  false);
            auto lg_batch   = run_lifecycle(false, false);
            auto lg_both    = run_lifecycle(false, true);
            const double e_batch = calc_nmse(lg_ref, lg_batch);
            const double e_both  = calc_nmse(lg_ref, lg_both);
            GGML_ASSERT(e_batch <= 1e-10);
            GGML_ASSERT(e_both  <= 1e-6);

            // Also verify first selective step after rollback matches a clean fresh replay (pos 0..19)
            std::vector<float> lg_clean;
            {
                env_override e1("TOSH_MSA_EAGER", "1");
                auto ctx = make_ctx(model.get(), 64, 32, 32, 1, false, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, nullptr);
                common_batch b(ctx.get());
                for (int p = 0; p < 16; ++p) b.add((p * 7 + 1) % n_vocab, p, 0, false);
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                for (int p = 16; p < 20; ++p) {
                    common_batch bd(ctx.get());
                    bd.add((p * 7 + 1) % n_vocab, p, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, bd.get()) == 0);
                    const float * lg = llama_get_logits_ith(ctx.get(), 0);
                    lg_clean.insert(lg_clean.end(), lg, lg + n_vocab);
                }
            }
            // indices 2..5 in run_lifecycle are pos 16..19 after rollback
            std::vector<float> post_rb(lg_batch.begin() + 2 * n_vocab, lg_batch.begin() + 6 * n_vocab);
            const double e_clean = calc_nmse(lg_clean, post_rb);
            GGML_ASSERT(e_clean <= 1e-6);
            printf("  [PASS] M2d lifecycle+rollback+checkpoint: batch_nmse=%.2e both_nmse=%.2e vs_clean_replay=%.2e\n",
                    e_batch, e_both, e_clean);
        }

        // (e) Edge fallbacks: causal_attn=false and duplicate positions
        {
            auto run_edge = [&](bool eager) {
                env_override e1("TOSH_MSA_EAGER", eager ? "1" : "0");
                env_override e2("TOSH_MSA_SKIP_BATCH", "1");
                env_override e3("TOSH_MSA_SKIP_DECODE", "1");
                env_override e4("TOSH_MSA_FUSED_MASK", "1");
                auto ctx = make_ctx(model.get(), 64, 32, 32, 1, false, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, nullptr);
                std::vector<float> out;
                // non-causal batch
                llama_set_causal_attn(ctx.get(), false);
                {
                    common_batch b(ctx.get());
                    for (int p = 0; p < 8; ++p) b.add((p + 1) % n_vocab, p, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    for (int p = 0; p < 8; ++p) {
                        const float * lg = llama_get_logits_ith(ctx.get(), p);
                        out.insert(out.end(), lg, lg + n_vocab);
                    }
                }
                // duplicate positions (back to causal, clear cache)
                llama_memory_clear(llama_get_memory(ctx.get()), true);
                llama_set_causal_attn(ctx.get(), true);
                {
                    common_batch b(ctx.get());
                    for (int i = 0; i < 6; ++i) b.add((i + 5) % n_vocab, i / 2, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    for (int i = 0; i < 6; ++i) {
                        const float * lg = llama_get_logits_ith(ctx.get(), i);
                        out.insert(out.end(), lg, lg + n_vocab);
                    }
                }
                // decode with duplicate positions in cache (must safely fall back!)
                {
                    common_batch b(ctx.get());
                    b.add(17 % n_vocab, 3, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    const float * lg = llama_get_logits_ith(ctx.get(), 0);
                    out.insert(out.end(), lg, lg + n_vocab);
                }
                return out;
            };
            const double err = calc_nmse(run_edge(true), run_edge(false));
            GGML_ASSERT(err <= 1e-10);
            printf("  [PASS] M2e non-causal & dup-pos fallbacks: nmse=%.2e\n", err);
        }

        // (f) Above-budget fused TOP_K_MASK (TOSH_MSA_FUSED_MASK=1 vs 0), single-seq & -np 2
        {
            for (int ns_test : { 1, 2 }) {
                eval_capture cap_f, cap_r;
                cap_f.record_bytes = check_masks;
                cap_r.record_bytes = check_masks;

                auto run_above = [&](bool fused, eval_capture & cap) {
                    env_override e1("TOSH_MSA_EAGER", "0");
                    env_override e2("TOSH_MSA_SKIP_BATCH", "0");
                    env_override e3("TOSH_MSA_SKIP_DECODE", "0");
                    env_override e4("TOSH_MSA_FUSED_MASK", fused ? "1" : "0");
                    auto ctx = make_ctx(model.get(), 128, 64, 64, ns_test, false, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, &cap);
                    // prefill 20 tokens per stream first (above bound 16)
                    for (int s = 0; s < ns_test; ++s) {
                        common_batch b(ctx.get());
                        for (int p = 0; p < 20; ++p) b.add((p * 7 + s * 3 + 1) % n_vocab, p, s, false);
                        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    }
                    cap.reset();
                    common_batch b(ctx.get());
                    for (int s = 0; s < ns_test; ++s) {
                        for (int p = 20; p < 26; ++p) b.add((p * 11 + s * 5 + 2) % n_vocab, p, s, true);
                    }
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    std::vector<float> lg;
                    for (int i = 0; i < 6 * ns_test; ++i) {
                        const float * p = llama_get_logits_ith(ctx.get(), i);
                        lg.insert(lg.end(), p, p + n_vocab);
                    }
                    return lg;
                };

                auto lg_f = run_above(true,  cap_f);
                auto lg_r = run_above(false, cap_r);
                GGML_ASSERT(cap_f.cnt_top_k_mask_op == (int) n_layer * ns_test);
                GGML_ASSERT(cap_r.cnt_top_k_mask_op == 0);
                if (check_masks) {
                    verify_masks_byte_equal(cap_f, cap_r, "minimax-fused-top-k-mask");
                }
                const double err = calc_nmse(lg_r, lg_f);
                GGML_ASSERT(err <= 1e-10);
                printf("  [PASS] M2f above-budget TOP_K_MASK ns=%d: nmse=%.2e top_k_mask_ops=%d\n",
                        ns_test, err, cap_f.cnt_top_k_mask_op);
            }

            // Mixed -np 2: stream 0 below bound (len=10) + stream 1 above bound (len=24) with FUSED_MASK=1
            {
                eval_capture cap_f, cap_r;
                cap_f.record_bytes = check_masks;
                cap_r.record_bytes = check_masks;
                auto run_mixed = [&](bool fused, eval_capture & cap) {
                    env_override e1("TOSH_MSA_EAGER", "0");
                    env_override e2("TOSH_MSA_SKIP_BATCH", "1");
                    env_override e3("TOSH_MSA_SKIP_DECODE", "0");
                    env_override e4("TOSH_MSA_FUSED_MASK", fused ? "1" : "0");
                    auto ctx = make_ctx(model.get(), 128, 64, 64, 2, false, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, &cap);
                    {
                        common_batch b(ctx.get());
                        for (int p = 0; p < 8; ++p) b.add((p * 7 + 1) % n_vocab, p, 0, false);
                        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    }
                    {
                        common_batch b(ctx.get());
                        for (int p = 0; p < 20; ++p) b.add((p * 5 + 2) % n_vocab, p, 1, false);
                        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    }
                    cap.reset();
                    common_batch b(ctx.get());
                    for (int k = 0; k < 4; ++k) b.add((k + 30) % n_vocab, 8  + k, 0, true); // len=12 <= 16
                    for (int k = 0; k < 4; ++k) b.add((k + 40) % n_vocab, 20 + k, 1, true); // len=24 > 16
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    std::vector<float> lg;
                    for (int i = 0; i < 8; ++i) {
                        const float * p = llama_get_logits_ith(ctx.get(), i);
                        lg.insert(lg.end(), p, p + n_vocab);
                    }
                    return lg;
                };
                auto lg_f = run_mixed(true,  cap_f);
                auto lg_r = run_mixed(false, cap_r);
                GGML_ASSERT(cap_f.cnt_top_k_mask_op == (int) n_layer * 2);
                GGML_ASSERT(cap_r.cnt_top_k_mask_op == 0);
                if (check_masks) {
                    verify_masks_byte_equal(cap_f, cap_r, "minimax-fused-mixed-np2");
                }
                const double err = calc_nmse(lg_r, lg_f);
                GGML_ASSERT(err <= 1e-10);
                printf("  [PASS] M2f mixed -np 2 (below+above) TOP_K_MASK: nmse=%.2e\n", err);
            }
        }
    }

    // 2. Exact MiniMax campaign geometry boundary (blk=128, topk=16 -> 2047, 2048, 2049)
    {
        const uint32_t n_layer = 1;
        const uint32_t n_head  = 4;
        const uint32_t n_hkv   = 4;
        gguf_context_ptr gctx = make_minimax_gguf(2560, n_layer, n_head, n_hkv, 128, 16, 1);
        llama_model_ptr model = load_fixture(gctx.get(), devs, sm);
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

        eval_capture cap_c3, cap_ref;
        cap_c3.record_bytes  = check_masks;
        cap_ref.record_bytes = check_masks;

        llama_context_ptr ctx_c3, ctx_ref;
        {
            env_override e1("TOSH_MSA_EAGER", "0");
            env_override e2("TOSH_MSA_SKIP_BATCH", "1");
            env_override e3("TOSH_MSA_SKIP_DECODE", "1");
            ctx_c3 = make_ctx(model.get(), 2560, 512, 512, 1, false, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, &cap_c3);
        }
        {
            env_override e1("TOSH_MSA_EAGER", "1");
            ctx_ref = make_ctx(model.get(), 2560, 512, 512, 1, false, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, &cap_ref);
        }

        // Prefill 2044 tokens (pos 0..2043) in chunks of 512
        for (int p0 = 0; p0 < 2044; p0 += 512) {
            const int n = std::min(512, 2044 - p0);
            {
                env_override e1("TOSH_MSA_EAGER", "0");
                env_override e2("TOSH_MSA_SKIP_BATCH", "1");
                env_override e3("TOSH_MSA_SKIP_DECODE", "1");
                cap_c3.reset();
                common_batch b(ctx_c3.get());
                for (int k = 0; k < n; ++k) b.add(((p0 + k) * 7 + 1) % n_vocab, p0 + k, 0, false);
                GGML_ASSERT(llama_process(ctx_c3.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                GGML_ASSERT(cap_c3.cnt_attn_ops == (int) n_layer && cap_c3.cnt_msa_bs == 0);
            }
            {
                env_override e1("TOSH_MSA_EAGER", "1");
                cap_ref.reset();
                common_batch b(ctx_ref.get());
                for (int k = 0; k < n; ++k) b.add(((p0 + k) * 7 + 1) % n_vocab, p0 + k, 0, false);
                GGML_ASSERT(llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                GGML_ASSERT(cap_ref.cnt_msa_bs == (int) n_layer);
            }
        }

        // Test lengths 2047 (pos 2044..2046), 2048 (pos 2047), 2049 (pos 2048)
        // Batch of 3 tokens reaching len=2047 (pos 2044, 2045, 2046)
        {
            std::vector<float> lg_c3(n_vocab), lg_ref(n_vocab);
            {
                env_override e1("TOSH_MSA_EAGER", "0");
                env_override e2("TOSH_MSA_SKIP_BATCH", "1");
                env_override e3("TOSH_MSA_SKIP_DECODE", "1");
                cap_c3.reset();
                common_batch b(ctx_c3.get());
                for (int p = 2044; p <= 2046; ++p) b.add((p * 7 + 1) % n_vocab, p, 0, p == 2046);
                GGML_ASSERT(llama_process(ctx_c3.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                std::memcpy(lg_c3.data(), llama_get_logits_ith(ctx_c3.get(), -1), n_vocab * sizeof(float));
            }
            {
                env_override e1("TOSH_MSA_EAGER", "1");
                cap_ref.reset();
                common_batch b(ctx_ref.get());
                for (int p = 2044; p <= 2046; ++p) b.add((p * 7 + 1) % n_vocab, p, 0, p == 2046);
                GGML_ASSERT(llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                std::memcpy(lg_ref.data(), llama_get_logits_ith(ctx_ref.get(), -1), n_vocab * sizeof(float));
            }
            GGML_ASSERT(cap_c3.cnt_attn_ops == (int) n_layer && cap_c3.cnt_msa_bs == 0);
            if (check_masks) {
                verify_minimax_batch_masks_exact(cap_c3, cap_ref, n_layer, 1, n_hkv);
            }
            const double err = calc_nmse(lg_ref, lg_c3);
            GGML_ASSERT(err <= 1e-10);
            printf("  [PASS] M1 campaign len=2047 (pos=2046, batch): nmse=%.2e attn=%d bs=%d\n", err, cap_c3.cnt_attn_ops, cap_c3.cnt_msa_bs);
        }

        // Single-token decode at len=2048 (pos=2047 -> STILL BELOW BOUND) and len=2049 (pos=2048 -> ABOVE BOUND!)
        for (int len : { 2048, 2049 }) {
            const int pos = len - 1;
            std::vector<float> lg_c3(n_vocab), lg_ref(n_vocab);
            {
                env_override e1("TOSH_MSA_EAGER", "0");
                env_override e2("TOSH_MSA_SKIP_BATCH", "1");
                env_override e3("TOSH_MSA_SKIP_DECODE", "1");
                cap_c3.reset();
                common_batch b(ctx_c3.get());
                b.add((pos * 7 + 1) % n_vocab, pos, 0, true);
                GGML_ASSERT(llama_process(ctx_c3.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                std::memcpy(lg_c3.data(), llama_get_logits_ith(ctx_c3.get(), 0), n_vocab * sizeof(float));
            }
            {
                env_override e1("TOSH_MSA_EAGER", "1");
                cap_ref.reset();
                common_batch b(ctx_ref.get());
                b.add((pos * 7 + 1) % n_vocab, pos, 0, true);
                GGML_ASSERT(llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                std::memcpy(lg_ref.data(), llama_get_logits_ith(ctx_ref.get(), 0), n_vocab * sizeof(float));
            }
            if (len == 2048) {
                GGML_ASSERT(cap_c3.cnt_attn_ops == (int) n_layer && cap_c3.cnt_msa_bs == 0);
                if (check_masks) {
                    verify_minimax_decode_canonical_visibility(cap_c3, cap_ref, n_layer, 1, n_hkv);
                }
            } else {
                GGML_ASSERT(cap_c3.cnt_msa_bs == (int) n_layer);
            }
            const double err = calc_nmse(lg_ref, lg_c3);
            GGML_ASSERT(err <= 1e-6);
            printf("  [PASS] M1 campaign len=%d (pos=%d, decode): nmse=%.2e attn=%d bs=%d\n",
                    len, pos, err, cap_c3.cnt_attn_ops, cap_c3.cnt_msa_bs);
        }
    }

    // 3. Adversarial MiniMax edits: non-zero pmin below bound, interior gap above bound with FUSED_MASK=1,
    //    above-bound duplicate positions forcing fused->scatter fallback on same padded shape, and seq_add shifts
    {
        const uint32_t n_layer = 2;
        const uint32_t n_head  = 4;
        const uint32_t n_hkv   = 4;
        gguf_context_ptr gctx = make_minimax_gguf(128, n_layer, n_head, n_hkv, 4, 4, 2); // blk=4, topk=4, local=2
        llama_model_ptr model = load_fixture(gctx.get(), devs, sm);
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

        // (a) Non-zero pmin [4..19] (span_blks=4 <= 4 while nblk=64) -> below bound batch vs EAGER=1
        {
            eval_capture cap_c3, cap_ref;
            cap_c3.record_bytes  = check_masks;
            cap_ref.record_bytes = check_masks;
            auto run_pmin = [&](bool eager, eval_capture & cap) {
                env_override e1("TOSH_MSA_EAGER", eager ? "1" : "0");
                env_override e2("TOSH_MSA_SKIP_BATCH", "1");
                env_override e3("TOSH_MSA_SKIP_DECODE", "0");
                env_override e4("TOSH_MSA_FUSED_MASK", "1");
                auto ctx = make_ctx(model.get(), 128, 64, 64, 1, false, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, &cap);
                {
                    common_batch b(ctx.get());
                    for (int p = 0; p < 16; ++p) b.add((p * 7 + 1) % n_vocab, p, 0, false);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                }
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 0, 4)); // drop [0..3], pmin=4
                cap.reset();
                common_batch b(ctx.get());
                for (int p = 16; p < 20; ++p) b.add((p * 7 + 1) % n_vocab, p, 0, true); // [4..19] => span_blks=4 <= 4!
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                std::vector<float> out;
                for (int i = 0; i < 4; ++i) {
                    const float * lg = llama_get_logits_ith(ctx.get(), i);
                    out.insert(out.end(), lg, lg + n_vocab);
                }
                return out;
            };
            auto lg_c3  = run_pmin(false, cap_c3);
            auto lg_ref = run_pmin(true,  cap_ref);
            GGML_ASSERT(cap_c3.cnt_msa_bs == 0 && cap_c3.cnt_attn_ops == (int) n_layer);
            if (check_masks) {
                verify_minimax_batch_masks_exact(cap_c3, cap_ref, n_layer, 1, n_hkv);
            }
            const double err = calc_nmse(lg_ref, lg_c3);
            GGML_ASSERT(err <= 1e-10);
            printf("  [PASS] M3a non-zero pmin [4..19] (span_blks=4, nblk=64): nmse=%.2e\n", err);
        }

        // (b) Interior gap above bound [0..3, 8..23] with FUSED_MASK=1, then dup-pos above bound (fused->scatter switch),
        //     then seq_add negative shift (pmin < 0 -> safe fallback)
        {
            auto run_m3b = [&](bool eager, std::vector<int> & tkm_counts) {
                eval_capture cap;
                cap.record_bytes = false;
                env_override e1("TOSH_MSA_EAGER", eager ? "1" : "0");
                env_override e2("TOSH_MSA_SKIP_BATCH", "1");
                env_override e3("TOSH_MSA_SKIP_DECODE", "0");
                env_override e4("TOSH_MSA_FUSED_MASK", "1");
                auto ctx = make_ctx(model.get(), 128, 64, 64, 1, false, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, &cap);
                std::vector<float> out;
                auto push = [&](int n) {
                    tkm_counts.push_back(cap.cnt_top_k_mask_op);
                    for (int i = 0; i < n; ++i) {
                        const float * lg = llama_get_logits_ith(ctx.get(), i);
                        out.insert(out.end(), lg, lg + n_vocab);
                    }
                };

                // Prefill 20 tokens [0..19], remove [4..7] (interior gap), add [20..23] (above bound, unique -> fused!)
                {
                    common_batch b(ctx.get());
                    for (int p = 0; p < 20; ++p) b.add((p * 5 + 1) % n_vocab, p, 0, false);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                }
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 4, 8));
                {
                    cap.reset();
                    common_batch b(ctx.get());
                    for (int p = 20; p < 24; ++p) b.add((p * 5 + 1) % n_vocab, p, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    push(4);
                }
                // Introduce duplicate position above bound (same n_ps, same n_tokens=4!) -> MUST fall back from fused to scatter!
                {
                    cap.reset();
                    common_batch b(ctx.get());
                    b.add(11 % n_vocab, 24, 0, true);
                    b.add(12 % n_vocab, 24, 0, true); // dup of pos 24!
                    b.add(13 % n_vocab, 25, 0, true);
                    b.add(14 % n_vocab, 26, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    push(4);
                }
                // Remove [24..-1] -> unique again, same batch size 4 -> MUST switch back to fused!
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 24, -1));
                {
                    cap.reset();
                    common_batch b(ctx.get());
                    for (int p = 24; p < 28; ++p) b.add((p * 5 + 1) % n_vocab, p, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    push(4);
                }
                // Negative shift (context-shift style): drops pos < 2, shifts [2..27] -> [0..25], stays unique -> fused!
                llama_memory_seq_add(llama_get_memory(ctx.get()), 0, 0, -1, -2);
                {
                    cap.reset();
                    common_batch b(ctx.get());
                    for (int p = 26; p < 30; ++p) b.add((p * 5 + 1) % n_vocab, p, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    push(4);
                }
                return out;
            };
            std::vector<int> tkm_c3, tkm_ref;
            auto lg_c3  = run_m3b(false, tkm_c3);
            auto lg_ref = run_m3b(true,  tkm_ref);
            GGML_ASSERT(tkm_c3[0] == (int) n_layer); // interior gap unique -> fused
            GGML_ASSERT(tkm_c3[1] == 0);             // dup pos above bound -> scatter fallback!
            GGML_ASSERT(tkm_c3[2] == (int) n_layer); // restored unique -> fused again!
            GGML_ASSERT(tkm_c3[3] == (int) n_layer); // negative context-shift -> still unique -> fused!
            const double err = calc_nmse(lg_ref, lg_c3);
            GGML_ASSERT(err <= 1e-10);
            printf("  [PASS] M3b interior-gap/dup-pos-above/fused-switch/ctx-shift: nmse=%.2e\n", err);
        }

        // (c) Above-budget fused decode + sparse fa_dec_w64 (Gp=4, n_ctx=512 > 256, blk=32, topk=4 -> cap=128)
        //     Exercises TOP_K_MASK on decode, n_kv_max=128 compaction, and MSA_BLOCK_SCORE on F16 and Q8_0 KV.
        {
            const uint32_t n_layer_fd = 2;
            const uint32_t n_head_fd  = 16;
            const uint32_t n_hkv_fd   = 4;
            gguf_context_ptr gctx_fd  = make_minimax_gguf(512, n_layer_fd, n_head_fd, n_hkv_fd, 32, 4, 1);
            llama_model_ptr  model_fd = load_fixture(gctx_fd.get(), devs, sm);
            const uint32_t   nv_fd    = llama_vocab_n_tokens(llama_model_get_vocab(model_fd.get()));

            for (ggml_type kv_t : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
                auto run_fd = [&](bool eager, bool block_score_off, int ns_test, int & dec_tkm_ops) {
                    env_override e1("TOSH_MSA_EAGER", eager ? "1" : "0");
                    env_override e2("TOSH_MSA_SKIP_BATCH", "1");
                    env_override e3("TOSH_MSA_SKIP_DECODE", "1");
                    env_override e4("TOSH_MSA_FUSED_MASK", "1");
                    env_override e5("TOSH_MSA_FUSED_DECODE", "1");
                    env_override e6("TOSH_MSA_BLOCK_SCORE_DISABLE", block_score_off ? "1" : nullptr);
                    eval_capture cap;
                    cap.record_bytes = false;
                    auto ctx = make_ctx(model_fd.get(), 512, 256, 256, ns_test, false, 0,
                            LLAMA_FLASH_ATTN_TYPE_ENABLED, &cap, LLAMA_CONTEXT_TYPE_DEFAULT, false, kv_t);
                    std::vector<float> out;
                    // Prefill 160 tokens per stream (above bound 128)
                    for (int s = 0; s < ns_test; ++s) {
                        common_batch b(ctx.get());
                        for (int p = 0; p < 160; ++p) b.add((p * 7 + s * 3 + 1) % nv_fd, p, s, false);
                        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    }
                    // 3 single-token decode steps (pos 160, 161, 162)
                    dec_tkm_ops = 0;
                    for (int step = 0; step < 3; ++step) {
                        cap.reset();
                        common_batch b(ctx.get());
                        for (int s = 0; s < ns_test; ++s) {
                            b.add((160 + step * 5 + s * 11) % nv_fd, 160 + step, s, true);
                        }
                        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                        dec_tkm_ops += cap.cnt_top_k_mask_op;
                        for (int s = 0; s < ns_test; ++s) {
                            const float * lg = llama_get_logits_ith(ctx.get(), s);
                            out.insert(out.end(), lg, lg + nv_fd);
                        }
                    }
                    // 4-token speculative verify batch (pos 163..166)
                    {
                        common_batch b(ctx.get());
                        for (int s = 0; s < ns_test; ++s) {
                            for (int k = 0; k < 4; ++k) {
                                b.add((180 + k * 7 + s * 13) % nv_fd, 163 + k, s, true);
                            }
                        }
                        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                        for (int i = 0; i < 4 * ns_test; ++i) {
                            const float * lg = llama_get_logits_ith(ctx.get(), i);
                            out.insert(out.end(), lg, lg + nv_fd);
                        }
                    }
                    return out;
                };

                for (int ns_test : { 1, 2 }) {
                    int tkm_on = 0, tkm_nobs = 0, tkm_ref = 0;
                    auto lg_on   = run_fd(false, false, ns_test, tkm_on);
                    auto lg_nobs = run_fd(false, true,  ns_test, tkm_nobs);
                    auto lg_ref  = run_fd(true,  true,  ns_test, tkm_ref);
                    GGML_ASSERT(tkm_on == (int) n_layer_fd * ns_test * 3);
                    GGML_ASSERT(tkm_ref == 0);
                    const double err_ref  = calc_nmse(lg_ref, lg_on);
                    const double err_nobs = calc_nmse(lg_nobs, lg_on);
                    const double tol_ref  = (kv_t == GGML_TYPE_Q8_0) ? 1e-4 : 1e-5;
                    GGML_ASSERT(err_ref  <= tol_ref);
                    GGML_ASSERT(err_nobs <= 1e-10);
                    printf("  [PASS] M3c fused-decode+sparse-fa (%s, ns=%d): vs_eager=%.2e vs_unfused_bs=%.2e tkm=%d\n",
                            ggml_type_name(kv_t), ns_test, err_ref, err_nobs, tkm_on);
                }
            }
        }
    }
}

static void run_glm5_suite(
        const std::vector<ggml_backend_dev_t> & devs,
        llama_split_mode sm,
        const char * dev_label,
        bool check_masks) {
    printf("=== GLM-5.3-Flash C3 suite [%s] ===\n", dev_label);

    // 1. Small boundary fixture: 4 trunk layers (2 KDA + 2 DSA) + 1 MTP DSA layer
    //    kpool=4, top_k=16 -> top_pools=4 (len 1..19 below, len 20 = 5 pools above; kpool_pad(4)==kpool_pad(5)==64!)
    {
        const uint32_t n_dsa_trunk = 2;
        gguf_context_ptr gctx = make_glm5_gguf(96, 4, 1, 16, 4, true);
        llama_model_ptr model = load_fixture(gctx.get(), devs, sm);
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

        // (a) Byte-for-byte mask equality & logits across len 15..21 (same padded shape 64 across 19->20!)
        //     Tested for: (fused=1, FA=1, dense_fa=0), (fused=1, FA=1, dense_fa=1), (fused=0, FA=1), (fused=1, FA=0 F32)
        struct mode_cfg { const char * name; bool fused; bool dense_fa; llama_flash_attn_type fa; };
        const std::vector<mode_cfg> modes = {
            { "fused_fa_sparse_hint", true,  false, LLAMA_FLASH_ATTN_TYPE_ENABLED  },
            { "fused_fa_dense_fa",    true,  true,  LLAMA_FLASH_ATTN_TYPE_ENABLED  },
            { "unfused_fa",           false, false, LLAMA_FLASH_ATTN_TYPE_ENABLED  },
            { "non_fa_f32",           true,  false, LLAMA_FLASH_ATTN_TYPE_DISABLED },
        };

        for (const auto & mc : modes) {
            if (sm == LLAMA_SPLIT_MODE_TENSOR && mc.fa == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
                continue;
            }
            struct step_rec {
                std::vector<float> logits;
                int cnt_idx_score = 0;
                int cnt_attn_ops  = 0;
                std::vector<captured_tensor> masks;
            };
            auto run_g1a = [&](bool eager) {
                eval_capture cap;
                cap.record_bytes = check_masks;
                env_override ef("TOSH_FUSED_TOP_K_MASK", mc.fused ? "1" : "0");
                env_override ed("TOSH_GLM5_DSA_DENSE_FA", mc.dense_fa ? "1" : "0");
                env_override e1("TOSH_GLM5_DSA_EAGER", eager ? "1" : "0");
                auto ctx = make_ctx(model.get(), 96, 64, 8, 1, true, 0, mc.fa, &cap);
                std::vector<step_rec> recs(23);
                for (int pos = 0; pos < 23; ++pos) {
                    const llama_token tok = (pos * 7 + 3) % n_vocab;
                    cap.reset();
                    common_batch b(ctx.get());
                    b.add(tok, pos, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    recs[pos].logits.assign(llama_get_logits_ith(ctx.get(), 0), llama_get_logits_ith(ctx.get(), 0) + n_vocab);
                    recs[pos].cnt_idx_score = cap.cnt_idx_score;
                    recs[pos].cnt_attn_ops  = cap.cnt_attn_ops;
                    recs[pos].masks         = std::move(cap.attn_masks);
                }
                return recs;
            };

            auto recs_c3  = run_g1a(false);
            auto recs_ref = run_g1a(true);

            double max_err = 0.0;
            for (int pos = 0; pos < 23; ++pos) {
                // len = pos + 1: len <= 19 -> <= 4 complete pools (+ up to 3 tail cells) -> BELOW BOUND!
                // len == 20 (pos == 19) -> 5 complete pools -> ABOVE BOUND!
                if (pos + 1 <= 19) {
                    GGML_ASSERT(recs_c3[pos].cnt_idx_score == 0 && recs_c3[pos].cnt_attn_ops == (int) n_dsa_trunk);
                    GGML_ASSERT(recs_ref[pos].cnt_idx_score == (int) n_dsa_trunk);
                } else {
                    GGML_ASSERT(recs_c3[pos].cnt_idx_score == (int) n_dsa_trunk);
                }
                if (check_masks) {
                    eval_capture c1, c2;
                    c1.attn_masks = std::move(recs_c3[pos].masks);
                    c2.attn_masks = std::move(recs_ref[pos].masks);
                    verify_masks_byte_equal(c1, c2, mc.name);
                }
                const double err = calc_nmse(recs_ref[pos].logits, recs_c3[pos].logits);
                max_err = std::max(max_err, err);
                const double tol = mc.dense_fa ? 1e-6 : 1e-10;
                GGML_ASSERT(err <= tol);
                GGML_ASSERT(greedy_id(recs_c3[pos].logits.data(), n_vocab) == greedy_id(recs_ref[pos].logits.data(), n_vocab));
            }
            printf("  [PASS] G1a [%s] pos=0..22 (bound 19->20 same padded shape): max_nmse=%.2e\n", mc.name, max_err);
        }

        // (b) Straddling multi-ubatch prefill (24 tokens in ub=8 and ub=24)
        {
            for (uint32_t ub : { 8u, 24u }) {
                auto run_pp = [&](bool eager) {
                    env_override e1("TOSH_GLM5_DSA_EAGER", eager ? "1" : "0");
                    env_override e2("TOSH_GLM5_DSA_DENSE_FA", "1");
                    auto ctx = make_ctx(model.get(), 96, 64, ub, 1, true, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, nullptr);
                    common_batch b(ctx.get());
                    for (int p = 0; p < 24; ++p) b.add((p * 11 + 5) % n_vocab, p, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    std::vector<float> out;
                    for (int p = 0; p < 24; ++p) {
                        const float * lg = llama_get_logits_ith(ctx.get(), p);
                        out.insert(out.end(), lg, lg + n_vocab);
                    }
                    return out;
                };
                const double err = calc_nmse(run_pp(true), run_pp(false));
                GGML_ASSERT(err <= 1e-6);
                printf("  [PASS] G1b straddling prefill ub=%u: nmse=%.2e\n", ub, err);
            }
        }

        // (c) Continuous below -> above -> checkpoint save/restore + forced partial speculative rollback
        //     (n_rs_seq=3) + mid-sequence edit gap fallback + causal_attn=false fallback
        //     Note: n_rs_seq > 0 (rs_replay) is skipped under Meta TP4 (known meta limitation in test-llama-archs)
        if (sm != LLAMA_SPLIT_MODE_TENSOR) {
            auto run_lifecycle = [&](bool eager) {
                env_override e1("TOSH_GLM5_DSA_EAGER", eager ? "1" : "0");
                env_override e2("TOSH_GLM5_DSA_DENSE_FA", "1");
                auto ctx = make_ctx(model.get(), 96, 64, 16, 1, true, 3, LLAMA_FLASH_ATTN_TYPE_ENABLED, nullptr);
                std::vector<float> out;
                auto push = [&](int idx) {
                    const float * lg = llama_get_logits_ith(ctx.get(), idx);
                    out.insert(out.end(), lg, lg + n_vocab);
                };

                // 1. Prefill 18 tokens (4 pools + 2 tail -> below bound)
                {
                    common_batch b(ctx.get());
                    for (int p = 0; p < 18; ++p) b.add((p * 13 + 1) % n_vocab, p, 0, false);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                }
                // 2. Speculative verify of 4 tokens (pos 18, 19, 20, 21 -> crosses 4->5 pools!)
                //    Accept 18, reject 19..21 (partial rejection back BELOW bound: len=19!)
                {
                    common_batch b(ctx.get());
                    for (int p = 18; p < 22; ++p) b.add((p * 13 + 1) % n_vocab, p, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    push(1); // first selective step (pos 19)
                    push(3);
                }
                // Save checkpoint at len=22 (above bound)
                const size_t sz = llama_state_seq_get_size(ctx.get(), 0);
                std::vector<uint8_t> ckpt(sz);
                GGML_ASSERT(llama_state_seq_get_data(ctx.get(), ckpt.data(), ckpt.size(), 0) == sz);

                // Partial rejection: keep 0..18 (len=19 -> BELOW bound!), drop 19..21
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 19, -1));

                // Next speculative verify (pos 19..22): first selective step after rollback!
                {
                    common_batch b(ctx.get());
                    for (int p = 19; p < 23; ++p) b.add((p * 13 + 1) % n_vocab, p, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    push(0); // pos 19
                    push(3); // pos 22
                }

                // Restore checkpoint at len=22 (also triggers mem_idx_stale_set(0, 0) -> re-pools!)
                GGML_ASSERT(llama_state_seq_set_data(ctx.get(), ckpt.data(), ckpt.size(), 0) == sz);
                // Decode pos 22, 23 (above bound)
                for (int p = 22; p < 24; ++p) {
                    common_batch b(ctx.get());
                    b.add((p * 13 + 1) % n_vocab, p, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    push(0);
                }

                // Also test checkpoint restore BELOW bound (len=12), then crossing above (pos 12..21)
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1));
                {
                    common_batch b(ctx.get());
                    for (int p = 0; p < 12; ++p) b.add((p * 5 + 3) % n_vocab, p, 0, false);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                }
                const size_t sz12 = llama_state_seq_get_size(ctx.get(), 0);
                std::vector<uint8_t> ckpt12(sz12);
                GGML_ASSERT(llama_state_seq_get_data(ctx.get(), ckpt12.data(), ckpt12.size(), 0) == sz12);
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, -1, -1));
                GGML_ASSERT(llama_state_seq_set_data(ctx.get(), ckpt12.data(), ckpt12.size(), 0) == sz12);
                // Decode token by token from 12..21 (below-bound restore MUST re-pool the 3 restored pools!)
                for (int p = 12; p < 22; ++p) {
                    common_batch b(ctx.get());
                    b.add((p * 5 + 3) % n_vocab, p, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    if (p == 12 || p == 18 || p == 19 || p == 21) {
                        push(0);
                    }
                }
                return out;
            };

            auto lg_ref = run_lifecycle(true);
            auto lg_c3  = run_lifecycle(false);
            const double err = calc_nmse(lg_ref, lg_c3);
            GGML_ASSERT(err <= 1e-6);

            // Compare restored-below -> crossed-above (pos 19, 21) against fresh clean replay (pos 0..21)
            std::vector<float> lg_clean;
            {
                env_override e1("TOSH_GLM5_DSA_EAGER", "1");
                auto ctx = make_ctx(model.get(), 96, 64, 16, 1, true, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, nullptr);
                common_batch b(ctx.get());
                for (int p = 0; p < 22; ++p) b.add((p * 5 + 3) % n_vocab, p, 0, true);
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                for (int p : { 12, 18, 19, 21 }) {
                    const float * lg = llama_get_logits_ith(ctx.get(), p);
                    lg_clean.insert(lg_clean.end(), lg, lg + n_vocab);
                }
            }
            std::vector<float> tail_c3(lg_c3.end() - 4 * n_vocab, lg_c3.end());
            const double e_clean = calc_nmse(lg_clean, tail_c3);
            GGML_ASSERT(e_clean <= 1e-4);
            printf("  [PASS] G1c lifecycle+spec-rollback+ckpt-restore: nmse=%.2e vs_clean_replay=%.2e\n", err, e_clean);
        }

        // (d) Unequal -np 2 (both kv_unified=true and kv_unified=false), plus slot reuse
        for (bool unified : { true, false }) {
            auto run_np2 = [&](bool eager, std::vector<int> & score_counts) {
                env_override e1("TOSH_GLM5_DSA_EAGER", eager ? "1" : "0");
                env_override e2("TOSH_GLM5_DSA_DENSE_FA", "1");
                eval_capture cap;
                cap.record_bytes = false;
                auto ctx = make_ctx(model.get(), 128, 64, 16, 2, unified, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, &cap);
                std::vector<float> out;
                auto push = [&](int n) {
                    for (int i = 0; i < n; ++i) {
                        const float * lg = llama_get_logits_ith(ctx.get(), i);
                        out.insert(out.end(), lg, lg + n_vocab);
                    }
                };
                // seq 0: 12 toks (3 pools), seq 1: 12 toks (3 pools) -> joint sum=6 > 4, max=3 <= 4 -> BELOW BOUND!
                {
                    common_batch b(ctx.get());
                    for (int p = 0; p < 12; ++p) {
                        b.add((p * 5 + 1) % n_vocab, p, 0, false);
                        b.add((p * 9 + 2) % n_vocab, p, 1, false);
                    }
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                }
                {
                    cap.reset();
                    common_batch b(ctx.get());
                    b.add(41 % n_vocab, 12, 0, true);
                    b.add(42 % n_vocab, 12, 1, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    score_counts.push_back(cap.cnt_idx_score);
                    push(2);
                }
                // push seq 1 to 21 toks (5 pools > 4), seq 0 stays at 16 toks (4 pools <= 4)
                {
                    common_batch b(ctx.get());
                    for (int p = 13; p < 16; ++p) b.add((p * 5 + 1) % n_vocab, p, 0, false);
                    for (int p = 13; p < 21; ++p) b.add((p * 9 + 2) % n_vocab, p, 1, false);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                }
                // solo seq 0 (4 pools <= 4 -> BELOW!)
                {
                    cap.reset();
                    common_batch b(ctx.get());
                    b.add(43 % n_vocab, 16, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    score_counts.push_back(cap.cnt_idx_score);
                    push(1);
                }
                // solo seq 1 (5 pools > 4 -> ABOVE!)
                {
                    cap.reset();
                    common_batch b(ctx.get());
                    b.add(44 % n_vocab, 21, 1, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    score_counts.push_back(cap.cnt_idx_score);
                    push(1);
                }
                // joint seq 0 + seq 1 (max=5 > 4 -> ABOVE!)
                {
                    cap.reset();
                    common_batch b(ctx.get());
                    b.add(45 % n_vocab, 17, 0, true);
                    b.add(46 % n_vocab, 22, 1, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    score_counts.push_back(cap.cnt_idx_score);
                    push(2);
                }
                return out;
            };
            std::vector<int> sc_c3, sc_ref;
            auto lg_c3  = run_np2(false, sc_c3);
            auto lg_ref = run_np2(true,  sc_ref);
            GGML_ASSERT(sc_c3[0] == 0);
            GGML_ASSERT(sc_c3[1] == 0);
            GGML_ASSERT(sc_c3[2] == (int) n_dsa_trunk);
            GGML_ASSERT(sc_c3[3] == (int) n_dsa_trunk);
            const double err = calc_nmse(lg_ref, lg_c3);
            GGML_ASSERT(err <= 1e-6);
            printf("  [PASS] G1d -np 2 (kv_unified=%d): nmse=%.2e\n", (int) unified, err);
        }

        // (e) Fallbacks: duplicate pos, non-causal, and select_tail=false
        {
            auto run_edge = [&](bool eager, std::vector<int> & sc) {
                env_override e1("TOSH_GLM5_DSA_EAGER", eager ? "1" : "0");
                eval_capture cap;
                cap.record_bytes = false;
                auto ctx = make_ctx(model.get(), 96, 64, 16, 1, true, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, &cap);
                std::vector<float> out;
                // duplicate positions -> ub_contiguous=false -> fallback!
                {
                    cap.reset();
                    common_batch b(ctx.get());
                    for (int i = 0; i < 8; ++i) b.add((i + 3) % n_vocab, i / 2, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    sc.push_back(cap.cnt_idx_score);
                    for (int i = 0; i < 8; ++i) {
                        const float * lg = llama_get_logits_ith(ctx.get(), i);
                        out.insert(out.end(), lg, lg + n_vocab);
                    }
                }
                // non-causal -> fallback!
                llama_memory_clear(llama_get_memory(ctx.get()), true);
                llama_set_causal_attn(ctx.get(), false);
                {
                    cap.reset();
                    common_batch b(ctx.get());
                    for (int p = 0; p < 8; ++p) b.add((p + 7) % n_vocab, p, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    sc.push_back(cap.cnt_idx_score);
                    for (int p = 0; p < 8; ++p) {
                        const float * lg = llama_get_logits_ith(ctx.get(), p);
                        out.insert(out.end(), lg, lg + n_vocab);
                    }
                }
                return out;
            };
            std::vector<int> sc_c3, sc_ref;
            const double err = calc_nmse(run_edge(true, sc_ref), run_edge(false, sc_c3));
            GGML_ASSERT(sc_c3[0] == (int) n_dsa_trunk && sc_c3[1] == (int) n_dsa_trunk);
            GGML_ASSERT(err <= 1e-10);

            // select_tail = false -> fallback!
            gguf_context_ptr gctx_nt = make_glm5_gguf(96, 4, 0, 16, 4, false);
            llama_model_ptr model_nt = load_fixture(gctx_nt.get(), devs, sm);
            auto run_nt = [&](bool eager, int & sc) {
                env_override e1("TOSH_GLM5_DSA_EAGER", eager ? "1" : "0");
                eval_capture cap;
                cap.record_bytes = false;
                auto ctx = make_ctx(model_nt.get(), 96, 64, 16, 1, true, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, &cap);
                cap.reset();
                common_batch b(ctx.get());
                for (int p = 0; p < 10; ++p) b.add((p + 1) % n_vocab, p, 0, true);
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                sc = cap.cnt_idx_score;
                std::vector<float> out;
                for (int p = 0; p < 10; ++p) {
                    const float * lg = llama_get_logits_ith(ctx.get(), p);
                    out.insert(out.end(), lg, lg + n_vocab);
                }
                return out;
            };
            int sc_nt_c3 = 0, sc_nt_ref = 0;
            const double err_nt = calc_nmse(run_nt(true, sc_nt_ref), run_nt(false, sc_nt_c3));
            GGML_ASSERT(sc_nt_c3 == (int) n_dsa_trunk && err_nt <= 1e-10);
            printf("  [PASS] G1e fallbacks (dup-pos, non-causal, select_tail=false): nmse=%.2e / %.2e\n", err, err_nt);
        }

        // (f) Native MTP context (LLAMA_CONTEXT_TYPE_MTP): below -> above -> rollback below -> above
        {
            const uint32_t n_embd = llama_model_n_embd(model.get());
            std::vector<float> fake_h(24 * n_embd);
            for (size_t i = 0; i < fake_h.size(); ++i) {
                fake_h[i] = 0.05f * sinf((float) i * 0.13f);
            }

            struct mtp_rec {
                std::vector<float> logits;
                int cnt_idx_score = 0;
                int cnt_attn_ops  = 0;
                std::vector<captured_tensor> masks;
            };
            auto run_mtp = [&](bool eager) {
                eval_capture cap;
                cap.record_bytes = check_masks;
                env_override e1("TOSH_GLM5_DSA_EAGER", eager ? "1" : "0");
                env_override e2("TOSH_GLM5_DSA_DENSE_FA", "1");
                auto ctx = make_ctx(model.get(), 96, 64, 16, 1, true, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, &cap, LLAMA_CONTEXT_TYPE_MTP, true);
                std::vector<mtp_rec> out;
                auto do_step = [&](int pos) {
                    cap.reset();
                    common_batch b(ctx.get());
                    b.add((pos * 7 + 2) % n_vocab, pos, 0, true);
                    b.set_embd_state(0, { fake_h.data() + (size_t) pos * n_embd, 1, n_embd });
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    mtp_rec r;
                    r.logits.assign(llama_get_logits_ith(ctx.get(), 0), llama_get_logits_ith(ctx.get(), 0) + n_vocab);
                    r.cnt_idx_score = cap.cnt_idx_score;
                    r.cnt_attn_ops  = cap.cnt_attn_ops;
                    r.masks         = std::move(cap.attn_masks);
                    out.push_back(std::move(r));
                };
                for (int pos = 0; pos < 22; ++pos) do_step(pos);
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 17, -1));
                for (int pos = 17; pos < 22; ++pos) do_step(pos);
                return out;
            };

            auto r_c3  = run_mtp(false);
            auto r_ref = run_mtp(true);
            double max_err = 0.0;
            for (size_t k = 0; k < r_c3.size(); ++k) {
                const int pos = (k < 22) ? (int) k : (17 + (int) (k - 22));
                if (pos + 1 <= 19) {
                    GGML_ASSERT(r_c3[k].cnt_idx_score == 0 && r_c3[k].cnt_attn_ops == 1);
                    GGML_ASSERT(r_ref[k].cnt_idx_score == 1);
                } else {
                    GGML_ASSERT(r_c3[k].cnt_idx_score == 1);
                }
                if (check_masks) {
                    eval_capture c1, c2;
                    c1.attn_masks = std::move(r_c3[k].masks);
                    c2.attn_masks = std::move(r_ref[k].masks);
                    verify_masks_byte_equal(c1, c2, "glm5-mtp");
                }
                max_err = std::max(max_err, calc_nmse(r_ref[k].logits, r_c3[k].logits));
                GGML_ASSERT(greedy_id(r_c3[k].logits.data(), n_vocab) == greedy_id(r_ref[k].logits.data(), n_vocab));
            }
            GGML_ASSERT(max_err <= 1e-6);
            printf("  [PASS] G1f MTP below->above->rollback->above: max_nmse=%.2e\n", max_err);
        }
    }

    // 2. Exact GLM-5.3 campaign boundary (kpool=4, top_k=2048 -> top_pools=512: len 2047, 2048, 2051 below; 2052 above!)
    {
        gguf_context_ptr gctx = make_glm5_gguf(2560, 2, 0, 2048, 4, true); // 1 KDA + 1 DSA
        llama_model_ptr model = load_fixture(gctx.get(), devs, sm);
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

        struct bnd_rec {
            std::vector<float> logits;
            int cnt_idx_score = 0;
            int cnt_attn_ops  = 0;
            std::vector<captured_tensor> masks;
        };
        auto run_g2 = [&](bool eager) {
            eval_capture cap;
            cap.record_bytes = check_masks;
            env_override e1("TOSH_GLM5_DSA_EAGER", eager ? "1" : "0");
            env_override e2("TOSH_GLM5_DSA_DENSE_FA", "1");
            auto ctx = make_ctx(model.get(), 2560, 512, 512, 1, true, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, &cap);
            for (int p0 = 0; p0 < 2046; p0 += 512) {
                const int n = std::min(512, 2046 - p0);
                cap.reset();
                common_batch b(ctx.get());
                for (int k = 0; k < n; ++k) b.add(((p0 + k) * 7 + 1) % n_vocab, p0 + k, 0, false);
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                GGML_ASSERT(cap.cnt_idx_score == (eager ? 1 : 0));
            }
            std::vector<bnd_rec> out;
            for (int len = 2047; len <= 2052; ++len) {
                const int pos = len - 1;
                cap.reset();
                common_batch b(ctx.get());
                b.add((pos * 7 + 1) % n_vocab, pos, 0, true);
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                bnd_rec r;
                r.logits.assign(llama_get_logits_ith(ctx.get(), 0), llama_get_logits_ith(ctx.get(), 0) + n_vocab);
                r.cnt_idx_score = cap.cnt_idx_score;
                r.cnt_attn_ops  = cap.cnt_attn_ops;
                r.masks         = std::move(cap.attn_masks);
                out.push_back(std::move(r));
            }
            return out;
        };

        auto r_c3  = run_g2(false);
        auto r_ref = run_g2(true);
        for (int len = 2047; len <= 2052; ++len) {
            const int idx = len - 2047;
            if (len <= 2051) {
                GGML_ASSERT(r_c3[idx].cnt_idx_score == 0 && r_c3[idx].cnt_attn_ops == 1);
                GGML_ASSERT(r_ref[idx].cnt_idx_score == 1);
            } else {
                GGML_ASSERT(r_c3[idx].cnt_idx_score == 1);
            }
            if (check_masks) {
                eval_capture c1, c2;
                c1.attn_masks = std::move(r_c3[idx].masks);
                c2.attn_masks = std::move(r_ref[idx].masks);
                verify_masks_byte_equal(c1, c2, "glm5-campaign-bound");
            }
            const double err = calc_nmse(r_ref[idx].logits, r_c3[idx].logits);
            GGML_ASSERT(err <= 1e-6);
            GGML_ASSERT(greedy_id(r_c3[idx].logits.data(), n_vocab) == greedy_id(r_ref[idx].logits.data(), n_vocab));
            if (len == 2047 || len == 2048 || len == 2051 || len == 2052) {
                printf("  [PASS] G2 campaign len=%d (pools=%d, tail=%d): nmse=%.2e idx_score=%d\n",
                        len, len / 4, len % 4, err, r_c3[idx].cnt_idx_score);
            }
        }
    }

    // 3. Adversarial test: GLM-5.3 -np 2 with n_kv > dense_lim (2304) so dense_fa=false while seq 0 grows past
    //    initial n_sel=259 under constant n_kv (tests graph reuse + n_kv_max hint validity!)
    {
        gguf_context_ptr gctx = make_glm5_gguf(3072, 2, 0, 2048, 4, true); // 1 KDA + 1 DSA, top_pools=512
        llama_model_ptr model = load_fixture(gctx.get(), devs, sm);
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

        auto run_g3 = [&](bool eager) {
            eval_capture cap;
            cap.record_bytes = false;
            env_override e1("TOSH_GLM5_DSA_EAGER", eager ? "1" : "0");
            env_override e2("TOSH_GLM5_DSA_DENSE_FA", "1");
            auto ctx = make_ctx(model.get(), 3072, 512, 512, 2, true, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, &cap);
            // Fill seq 1 with 2400 tokens -> n_kv >= 2560 (> dense_lim=2304), forcing dense_fa=false
            for (int p0 = 0; p0 < 2400; p0 += 512) {
                const int n = std::min(512, 2400 - p0);
                common_batch b(ctx.get());
                for (int k = 0; k < n; ++k) b.add(((p0 + k) * 5 + 1) % n_vocab, p0 + k, 1, false);
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
            }
            // Prefill seq 0 with 250 tokens -> total cells 2650 -> n_kv=2816; seq 0 has 62 pools -> kpool_pad=64 -> n_sel=259!
            {
                common_batch b(ctx.get());
                for (int p = 0; p < 250; ++p) b.add((p * 7 + 3) % n_vocab, p, 0, false);
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
            }
            // Decode seq 0 token by token from pos=250 to pos=320: n_kv stays 2816, crosses 259 live cells!
            std::vector<float> out;
            for (int pos = 250; pos < 320; ++pos) {
                cap.reset();
                common_batch b(ctx.get());
                b.add((pos * 7 + 3) % n_vocab, pos, 0, true);
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                if (!eager) {
                    GGML_ASSERT(cap.cnt_idx_score == 0);
                }
                if (pos == 255 || pos == 260 || pos == 280 || pos == 319) {
                    const float * lg = llama_get_logits_ith(ctx.get(), 0);
                    out.insert(out.end(), lg, lg + n_vocab);
                }
            }
            return out;
        };

        auto lg_ref = run_g3(true);
        auto lg_c3  = run_g3(false);
        const double err = calc_nmse(lg_ref, lg_c3);
        const float max_abs = calc_max_abs(lg_ref, lg_c3);
        printf("  [PASS] G3 -np 2 dense_fa=0 reuse across n_sel=259 (pos 250..319, const n_kv=2816): nmse=%.2e max_abs=%.2e\n",
                err, max_abs);
        GGML_ASSERT(err <= 1e-6);

        // Also verify TOSH_GLM5_DSA_DENSE_FA=0 under -np 2 (const n_kv=2816) and short depth (n_kv=512)
        {
            auto run_g3b = [&](bool eager) {
                env_override e1("TOSH_GLM5_DSA_EAGER", eager ? "1" : "0");
                env_override e2("TOSH_GLM5_DSA_DENSE_FA", "0");
                auto ctx = make_ctx(model.get(), 1024, 512, 512, 2, true, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, nullptr);
                // seq 1 fills 300 cells -> n_kv=512; seq 0 prefills 200 -> n_kv=512, n_pool=64 (old n_sel=259)
                {
                    common_batch b(ctx.get());
                    for (int p = 0; p < 300; ++p) b.add((p * 3 + 1) % n_vocab, p, 1, false);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                }
                {
                    common_batch b(ctx.get());
                    for (int p = 0; p < 200; ++p) b.add((p * 7 + 2) % n_vocab, p, 0, false);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                }
                // Decode seq 0 from 200..280 (n_kv steps 512->768, crosses 259!)
                std::vector<float> out;
                for (int pos = 200; pos < 280; ++pos) {
                    common_batch b(ctx.get());
                    b.add((pos * 7 + 2) % n_vocab, pos, 0, true);
                    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                    if (pos == 255 || pos == 265 || pos == 279) {
                        const float * lg = llama_get_logits_ith(ctx.get(), 0);
                        out.insert(out.end(), lg, lg + n_vocab);
                    }
                }
                return out;
            };
            const double e3b = calc_nmse(run_g3b(true), run_g3b(false));
            GGML_ASSERT(e3b <= 1e-6);
            printf("  [PASS] G3b TOSH_GLM5_DSA_DENSE_FA=0 reuse across 259: nmse=%.2e\n", e3b);
        }
    }

    // 4. Adversarial test: GLM-5.3 sequence edits (non-zero pos_min, interior gap + heal, seq_add, seq_div, seq_cp)
    {
        const uint32_t n_dsa_trunk = 2;
        gguf_context_ptr gctx = make_glm5_gguf(128, 4, 0, 16, 4, true); // top_pools=4 -> len<=19 below
        llama_model_ptr model = load_fixture(gctx.get(), devs, sm);
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

        auto run_g4 = [&](bool eager, std::vector<int> & sc, std::vector<captured_tensor> & masks) {
            eval_capture cap;
            cap.record_bytes = check_masks;
            env_override e1("TOSH_GLM5_DSA_EAGER", eager ? "1" : "0");
            env_override e2("TOSH_GLM5_DSA_DENSE_FA", "1");
            auto ctx = make_ctx(model.get(), 128, 64, 16, 2, true, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, &cap);
            std::vector<float> out;
            auto record = [&](int n_out) {
                sc.push_back(cap.cnt_idx_score);
                for (auto & m : cap.attn_masks) masks.push_back(std::move(m));
                for (int i = 0; i < n_out; ++i) {
                    const float * lg = llama_get_logits_ith(ctx.get(), i);
                    out.insert(out.end(), lg, lg + n_vocab);
                }
            };

            // Prefill 16 tokens [0..15]
            {
                common_batch b(ctx.get());
                for (int p = 0; p < 16; ++p) b.add((p * 7 + 1) % n_vocab, p, 0, false);
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
            }
            // (a) Remove front [0..3] -> non-zero pos_min=4, contiguous [4..15] (12 tokens), add [16..18] -> 15 tokens (below)
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 0, 4));
            {
                cap.reset();
                common_batch b(ctx.get());
                for (int p = 16; p < 19; ++p) b.add((p * 7 + 1) % n_vocab, p, 0, true);
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                record(3);
            }
            // (b) Interior gap: remove [8..12] -> [4..7, 12..18] (non-contiguous -> MUST fall back!)
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, 8, 12));
            {
                cap.reset();
                common_batch b(ctx.get());
                b.add(41 % n_vocab, 19, 0, true);
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                record(1);
            }
            // (c) Heal interior gap [8..11] via seq_add(-4) on [12..-1] -> [4..15] (contiguous again -> MUST skip below!)
            llama_memory_seq_add(llama_get_memory(ctx.get()), 0, 12, -1, -4);
            {
                cap.reset();
                common_batch b(ctx.get());
                b.add(42 % n_vocab, 16, 0, true);
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                record(1);
            }
            // (d) seq_add creating interior gap: shift [8..-1] by +5 -> [4..7, 13..21] (non-contiguous -> MUST fall back!)
            llama_memory_seq_add(llama_get_memory(ctx.get()), 0, 8, -1, 5);
            {
                cap.reset();
                common_batch b(ctx.get());
                b.add(43 % n_vocab, 22, 0, true);
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                record(1);
            }
            // (e) seq_add healing gap: shift [13..-1] by -5 -> [4..17] (contiguous again -> MUST skip below!)
            llama_memory_seq_add(llama_get_memory(ctx.get()), 0, 13, -1, -5);
            {
                cap.reset();
                common_batch b(ctx.get());
                b.add(44 % n_vocab, 18, 0, true);
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                record(1);
            }
            // (f) seq_div creating duplicates [4..18]/2 -> non-contiguous -> MUST fall back!
            llama_memory_seq_div(llama_get_memory(ctx.get()), 0, 0, -1, 2);
            {
                cap.reset();
                common_batch b(ctx.get());
                b.add(45 % n_vocab, 10, 0, true);
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                record(1);
            }
            return out;
        };

        std::vector<int> sc_c3, sc_ref;
        std::vector<captured_tensor> m_c3, m_ref;
        auto lg_c3  = run_g4(false, sc_c3,  m_c3);
        auto lg_ref = run_g4(true,  sc_ref, m_ref);
        GGML_ASSERT(sc_c3.size() == 6);
        GGML_ASSERT(sc_c3[0] == 0);                 // non-zero pos_min contiguous -> skip
        GGML_ASSERT(sc_c3[1] == (int) n_dsa_trunk); // interior gap -> fallback
        GGML_ASSERT(sc_c3[2] == 0);                 // healed -> skip
        GGML_ASSERT(sc_c3[3] == (int) n_dsa_trunk); // seq_add gap -> fallback
        GGML_ASSERT(sc_c3[4] == 0);                 // seq_add heal -> skip
        GGML_ASSERT(sc_c3[5] == (int) n_dsa_trunk); // seq_div dup -> fallback
        if (check_masks) {
            eval_capture c1, c2;
            c1.attn_masks = std::move(m_c3);
            c2.attn_masks = std::move(m_ref);
            verify_masks_byte_equal(c1, c2, "glm5-seq-edits");
        }
        const double err = calc_nmse(lg_ref, lg_c3);
        GGML_ASSERT(err <= 1e-6);
        printf("  [PASS] G4 seq edits (non-zero pos_min, gap/heal, seq_add, seq_div): nmse=%.2e\n", err);
    }
}

int main() {
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);

    llama_backend_init();
    init_pool(12345, 0.1f);

    // 1. CPU backend (always available, byte-exact mask checks)
    ggml_backend_dev_t dev_cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(dev_cpu != nullptr);
    run_minimax_suite({ dev_cpu }, LLAMA_SPLIT_MODE_LAYER, "CPU", true);
    run_glm5_suite   ({ dev_cpu }, LLAMA_SPLIT_MODE_LAYER, "CPU", true);

    // 2. GPU backend(s)
    std::vector<ggml_backend_dev_t> gpus;
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            gpus.push_back(d);
        }
    }

    if (!gpus.empty()) {
        // Use the last GPU (headless GPU 3 on 4x Vega II Duo) for single-die checks
        ggml_backend_dev_t single_gpu = gpus.back();
        run_minimax_suite({ single_gpu }, LLAMA_SPLIT_MODE_LAYER, ggml_backend_dev_name(single_gpu), true);
        run_glm5_suite   ({ single_gpu }, LLAMA_SPLIT_MODE_LAYER, ggml_backend_dev_name(single_gpu), true);
    }

    if (gpus.size() >= 2) {
        // Test multi-die Meta TP (2, 3, or 4 dies depending on GGML_METAL_DEVICES)
        std::string label = "Meta-" + std::to_string(gpus.size()) + "GPU";
        run_minimax_suite(gpus, LLAMA_SPLIT_MODE_TENSOR, label.c_str(), false);
        run_glm5_suite   (gpus, LLAMA_SPLIT_MODE_TENSOR, label.c_str(), false);

        // Test multi-GPU layer split (-sm layer) on GLM-5.3 (checks per-device kpool_pzero)
        {
            printf("=== GLM-5.3-Flash -sm layer [%zu GPUs] ===\n", gpus.size());
            gguf_context_ptr gctx = make_glm5_gguf(128, 8, 0, 16, 4, true); // 4 KDA + 4 DSA across GPUs
            llama_model_ptr model = load_fixture(gctx.get(), gpus, LLAMA_SPLIT_MODE_LAYER);
            const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
            auto run_layer = [&](bool eager) {
                env_override e1("TOSH_GLM5_DSA_EAGER", eager ? "1" : "0");
                env_override e2("TOSH_GLM5_DSA_DENSE_FA", "1");
                llama_log_set([](ggml_log_level level, const char * text, void *) {
                    if (level == GGML_LOG_LEVEL_ERROR || strstr(text, "splits =") != nullptr) {
                        fputs(text, stderr);
                    }
                }, nullptr);
                auto ctx = make_ctx(model.get(), 128, 64, 16, 1, true, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, nullptr);
                llama_log_set([](ggml_log_level level, const char * text, void *) {
                    if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
                }, nullptr);
                common_batch b(ctx.get());
                for (int p = 0; p < 16; ++p) b.add((p * 7 + 1) % n_vocab, p, 0, true);
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                std::vector<float> out;
                for (int p = 0; p < 16; ++p) {
                    const float * lg = llama_get_logits_ith(ctx.get(), p);
                    out.insert(out.end(), lg, lg + n_vocab);
                }
                return out;
            };
            const double err = calc_nmse(run_layer(true), run_layer(false));
            GGML_ASSERT(err <= 1e-6);
            printf("  [PASS] G5 -sm layer (%zu GPUs): nmse=%.2e\n", gpus.size(), err);
        }

        // Test deep 60-layer MiniMax Meta-4GPU with 2 CPU MoE layers + multi-ubatch (n_outputs==0)
        // Regresses ggml_backend_meta_get_split_state stack overflow on split_state_cache invalidation.
        {
            printf("=== MiniMax-M3.1 60L Meta + 2 CPU MoE layers -b 256 -ub 64 ===\n");
            gguf_context_ptr gctx = make_minimax_gguf(512, 60, 4, 4, 16, 4, 1);
            llama_model_params mp = llama_model_default_params();
            std::vector<ggml_backend_dev_t> d = gpus;
            d.push_back(nullptr);
            mp.devices = d.data();
            mp.split_mode = LLAMA_SPLIT_MODE_TENSOR;
            mp.progress_callback = [](float, void *) { return true; };
            llama_model_tensor_buft_override ov[2] = {
                { "blk\\.(58|59)\\.ffn_.*_exps\\.weight", ggml_backend_cpu_buffer_type() },
                { nullptr, nullptr },
            };
            mp.tensor_buft_overrides = ov;
            llama_model_ptr model(llama_model_init_from_user(gctx.get(), fill_tensor_data, nullptr, mp));
            GGML_ASSERT(model != nullptr);
            const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
            std::vector<float> lg_ref, lg_c3;
            for (bool eager : { true, false }) {
                env_override e1("TOSH_MSA_EAGER", eager ? "1" : "0");
                env_override e2("TOSH_MSA_SKIP_BATCH", "1");
                env_override e3("TOSH_MSA_FUSED_MASK", "1");
                auto ctx = make_ctx(model.get(), 512, 256, 64, 1, false, 0, LLAMA_FLASH_ATTN_TYPE_ENABLED, nullptr,
                        LLAMA_CONTEXT_TYPE_DEFAULT, false, GGML_TYPE_Q8_0);
                std::vector<llama_token> toks(256);
                for (int k = 0; k < 256; ++k) toks[k] = (k * 7 + 1) % n_vocab;
                common_batch b = common_batch_get_one(ctx.get(), toks.data(), 256);
                GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                const float * lg = llama_get_logits_ith(ctx.get(), -1);
                (eager ? lg_ref : lg_c3).assign(lg, lg + n_vocab);
            }
            const double err = calc_nmse(lg_ref, lg_c3);
            GGML_ASSERT(err <= 1e-10);
            printf("  [PASS] M4 60L Meta + 2 CPU MoE multi-ubatch (n_outputs=0, above bound): nmse=%.2e\n", err);
        }
    }

    printf("ALL C3 SPARSE-SKIP REGRESSION TESTS PASSED!\n");
    llama_backend_free();
    return 0;
}
