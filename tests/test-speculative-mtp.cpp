// Regression tests for MTP draft speculative decoding (common_speculative_impl_draft_mtp):
//   1. Reused slot starting a new request at pos 0 must zero pending_h (dev_rows=true and host path)
//   2. Reused slot after cold-backoff with stashed cold_rows/cold_h must drop stale stash & reset backoff
//   3. Multi-slot batch where seq 1 restarts at pos 0 must not disturb seq 0 continuing at pos > 0
//   4. Multi-ubatch prefill on reused slot (pos 0..3 then 4..7) must preserve pending_h across ubatches
//   5. Checkpoint restore (set_state) after cold backoff must reset backoff/verify state for 1-tok suffix
//   6. Partial-prefix reuse (pos > 0, no checkpoint) after cold backoff must drop stale cold_rows & reset backoff
//   7. Multi-head chain_heads (step35, n_layer_nextn=2) reused slot parity

#include "common.h"
#include "speculative.h"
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
#include <memory>
#include <random>
#include <string>
#include <vector>

static std::vector<float> g_pool;

static void init_pool(size_t seed, float stdev) {
    g_pool.resize(2 * 1024 * 1024);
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
    void u32(llm_kv k, uint32_t v)     { gguf_set_val_u32 (ctx, llama_arch_kv_name(arch, k).c_str(), v); }
    void f32(llm_kv k, float v)        { gguf_set_val_f32 (ctx, llama_arch_kv_name(arch, k).c_str(), v); }
    void b  (llm_kv k, bool v)         { gguf_set_val_bool(ctx, llama_arch_kv_name(arch, k).c_str(), v); }
    void str(llm_kv k, const char * v) { gguf_set_val_str (ctx, llama_arch_kv_name(arch, k).c_str(), v); }
    void u32v(llm_kv k, const std::vector<uint32_t> & v) {
        gguf_set_arr_data(ctx, llama_arch_kv_name(arch, k).c_str(), GGUF_TYPE_UINT32, v.data(), v.size());
    }
    void f32v(llm_kv k, const std::vector<float> & v) {
        gguf_set_arr_data(ctx, llama_arch_kv_name(arch, k).c_str(), GGUF_TYPE_FLOAT32, v.data(), v.size());
    }
};

static gguf_context_ptr make_glm5_mtp_gguf(uint32_t n_ctx, uint32_t n_layer_trunk, uint32_t n_layer_nextn) {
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
    w.u32(LLM_KV_ATTENTION_INDEXER_TOP_K, 32);
    w.u32(LLM_KV_ATTENTION_INDEXER_KPOOL, 4);
    w.b  (LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, true);
    w.u32(LLM_KV_HYPER_CONNECTION_COUNT, 4);
    w.u32(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, 2);
    w.f32(LLM_KV_HYPER_CONNECTION_EPSILON, 1e-6f);

    w.str(LLM_KV_TOKENIZER_MODEL, "test");
    std::vector<std::string> toks(n_vocab);
    std::vector<const char *> ptrs(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        toks[i] = "t" + std::to_string(i);
        ptrs[i] = toks[i].c_str();
    }
    gguf_set_arr_str(ret.get(), llama_arch_kv_name(LLM_ARCH_GLM5_NEXT, LLM_KV_TOKENIZER_LIST).c_str(), ptrs.data(), n_vocab);
    w.f32v(LLM_KV_TOKENIZER_SCORES, scores);

    return ret;
}

static gguf_context_ptr make_step35_mtp_gguf(uint32_t n_ctx, uint32_t n_layer_trunk, uint32_t n_layer_nextn) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer w{ ret.get(), LLM_ARCH_STEP35 };
    const uint32_t n_vocab     = 64;
    const uint32_t n_embd      = 128;
    const uint32_t n_head      = 4;
    const uint32_t n_head_kv   = 2;
    const uint32_t n_ff        = 256;
    const uint32_t n_layer_all = n_layer_trunk + n_layer_nextn;

    w.str(LLM_KV_GENERAL_ARCHITECTURE, llama_arch_name(LLM_ARCH_STEP35));
    w.u32(LLM_KV_VOCAB_SIZE, n_vocab);
    w.u32(LLM_KV_CONTEXT_LENGTH, n_ctx);
    w.u32(LLM_KV_EMBEDDING_LENGTH, n_embd);
    w.u32(LLM_KV_FEED_FORWARD_LENGTH, n_ff);
    w.u32(LLM_KV_BLOCK_COUNT, n_layer_all);
    w.u32(LLM_KV_NEXTN_PREDICT_LAYERS, n_layer_nextn);
    w.u32(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
    w.u32(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_kv);
    w.u32(LLM_KV_ATTENTION_KEY_LENGTH, n_embd / n_head);
    w.u32(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd / n_head);
    w.f32(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    w.u32(LLM_KV_ATTENTION_SLIDING_WINDOW, 32);
    std::vector<uint32_t> swa_pat(n_layer_all, 0);
    for (uint32_t il = 0; il < n_layer_trunk; ++il) {
        swa_pat[il] = il % 2;
    }
    w.u32v(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, swa_pat);
    w.u32(LLM_KV_EXPERT_COUNT, 2);
    w.u32(LLM_KV_EXPERT_USED_COUNT, 2);
    w.u32(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
    w.u32(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff);
    w.u32(LLM_KV_EXPERT_GATING_FUNC, 2);

    w.str(LLM_KV_TOKENIZER_MODEL, "test");
    std::vector<std::string> toks(n_vocab);
    std::vector<const char *> ptrs(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        toks[i] = "t" + std::to_string(i);
        ptrs[i] = toks[i].c_str();
    }
    gguf_set_arr_str(ret.get(), llama_arch_kv_name(LLM_ARCH_STEP35, LLM_KV_TOKENIZER_LIST).c_str(), ptrs.data(), n_vocab);
    w.f32v(LLM_KV_TOKENIZER_SCORES, scores);

    return ret;
}

static llama_model_ptr load_fixture(gguf_context * gctx, ggml_backend_dev_t dev) {
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { dev, nullptr };
    mp.devices           = devs;
    mp.load_mtp          = true;
    mp.n_gpu_layers      = 99;
    mp.progress_callback = [](float, void *) { return true; };
    llama_model_ptr m(llama_model_init_from_user(gctx, fill_tensor_data, nullptr, mp));
    GGML_ASSERT(m != nullptr);
    return m;
}

static llama_context_ptr make_ctx(llama_model * model, uint32_t n_seq_max, llama_context_type ctype) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 128;
    cp.n_batch         = 64;
    cp.n_ubatch        = 64;
    cp.n_seq_max       = n_seq_max;
    cp.kv_unified      = true;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.ctx_type        = ctype;
    cp.n_threads       = 2;
    cp.n_threads_batch = 2;
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    GGML_ASSERT(ctx != nullptr);
    return ctx;
}

static common_speculative_ptr make_mtp_spec(llama_context * ctx_tgt, llama_context * ctx_dft, uint32_t n_seq, int32_t n_max) {
    common_params_speculative sp;
    sp.types                 = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    sp.draft.ctx_tgt         = ctx_tgt;
    sp.draft.ctx_dft         = ctx_dft;
    sp.draft.n_max           = n_max;
    sp.draft.n_min           = 1;
    sp.draft.p_min           = 0.0f;
    sp.draft.backend_sampling = false;
    common_speculative_ptr spec(common_speculative_init(sp, n_seq));
    GGML_ASSERT(spec != nullptr);
    return spec;
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    float d = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        d = std::max(d, fabsf(a[i] - b[i]));
    }
    return d;
}

static float l2_norm_bytes(const std::vector<uint8_t> & bytes) {
    GGML_ASSERT(bytes.size() % sizeof(float) == 0);
    const size_t n = bytes.size() / sizeof(float);
    const float * p = (const float *) bytes.data();
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        s += (double) p[i] * (double) p[i];
    }
    return (float) std::sqrt(s);
}

struct mtp_draft_obs {
    llama_tokens       drafted;
    std::vector<float> dft_logits;
    std::vector<uint8_t> state_bytes;
};

static mtp_draft_obs eval_prompt_and_draft(
        llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec,
        llama_seq_id seq_id, const llama_tokens & prompt, llama_token id_next, uint32_t n_vocab) {
    common_batch b(ctx_tgt);
    for (size_t i = 0; i < prompt.size(); ++i) {
        b.add(prompt[i], (llama_pos) i, seq_id, i + 1 == prompt.size());
    }
    GGML_ASSERT(llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
    // Exact llama-server order: process() during prefill before begin()
    GGML_ASSERT(common_speculative_process(spec, b));
    common_speculative_begin(spec, seq_id, prompt);

    mtp_draft_obs obs;
    auto & dp = common_speculative_get_draft_params(spec, seq_id);
    dp.drafting = true;
    dp.pos0     = (llama_pos) prompt.size();
    dp.id_last  = id_next;
    dp.prompt   = &prompt;
    dp.result   = &obs.drafted;
    dp.result_q = nullptr;
    common_speculative_draft(spec);

    const float * logits = llama_get_logits_ith(ctx_dft, -1);
    GGML_ASSERT(logits != nullptr);
    obs.dft_logits.assign(logits, logits + n_vocab);
    GGML_ASSERT(common_speculative_get_state(spec, seq_id, obs.state_bytes));
    return obs;
}

static void run_suite(ggml_backend_dev_t dev, const char * label, uint32_t n_layer_nextn) {
    printf("=== MTP pending_h regression [%s, n_layer_nextn=%u] ===\n", label, n_layer_nextn);

    gguf_context_ptr gctx = make_glm5_mtp_gguf(128, 2, n_layer_nextn);
    llama_model_ptr model = load_fixture(gctx.get(), dev);
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

    const llama_tokens prompt_a  = { 1, 2, 3, 4, 5, 6, 7 };
    const llama_tokens prompt_b  = { 10, 11, 12, 13, 14 };
    const llama_tokens prompt_b1 = { 25 };
    const llama_token  next_tok  = 31;

    // 1. Cold slot vs reused slot (multi-token prompt B, cache_prompt=false)
    {
        auto ctx_tgt_cold = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_DEFAULT);
        auto ctx_dft_cold = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_MTP);
        auto spec_cold    = make_mtp_spec(ctx_tgt_cold.get(), ctx_dft_cold.get(), 1, 2);

        const mtp_draft_obs cold = eval_prompt_and_draft(
                ctx_tgt_cold.get(), ctx_dft_cold.get(), spec_cold.get(), 0, prompt_b, next_tok, n_vocab);
        GGML_ASSERT(!cold.drafted.empty());

        auto ctx_tgt = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_DEFAULT);
        auto ctx_dft = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_MTP);
        auto spec    = make_mtp_spec(ctx_tgt.get(), ctx_dft.get(), 1, 2);

        // Request 1 populates pending_h[0] with non-zero hidden state
        const mtp_draft_obs req1 = eval_prompt_and_draft(
                ctx_tgt.get(), ctx_dft.get(), spec.get(), 0, prompt_a, 9, n_vocab);
        GGML_ASSERT(l2_norm_bytes(req1.state_bytes) > 1e-3f);

        // Clear target & draft KV (reused slot, cache_prompt=false) and run Request 2 at pos 0
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), 0, -1, -1));
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, -1, -1));

        const mtp_draft_obs reused = eval_prompt_and_draft(
                ctx_tgt.get(), ctx_dft.get(), spec.get(), 0, prompt_b, next_tok, n_vocab);

        const float logit_diff = max_abs_diff(cold.dft_logits, reused.dft_logits);
        GGML_ASSERT(reused.drafted == cold.drafted);
        GGML_ASSERT(logit_diff <= 1e-5f);
        GGML_ASSERT(reused.state_bytes == cold.state_bytes);
        printf("  [PASS] 1. Cold vs reused slot (5-tok prompt): max_logit_diff=%.2e\n", logit_diff);
    }

    // 2. Cold slot vs reused slot with 1-token prompt (direct token-0 pending_h sensitivity)
    //    AND after cold-backoff with stashed cold_rows/cold_h (single-head only)
    {
        auto ctx_tgt_cold = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_DEFAULT);
        auto ctx_dft_cold = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_MTP);
        auto spec_cold    = make_mtp_spec(ctx_tgt_cold.get(), ctx_dft_cold.get(), 1, 2);

        const mtp_draft_obs cold1 = eval_prompt_and_draft(
                ctx_tgt_cold.get(), ctx_dft_cold.get(), spec_cold.get(), 0, prompt_b1, next_tok, n_vocab);
        GGML_ASSERT(!cold1.drafted.empty());

        auto ctx_tgt = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_DEFAULT);
        auto ctx_dft = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_MTP);
        auto spec    = make_mtp_spec(ctx_tgt.get(), ctx_dft.get(), 1, 2);

        eval_prompt_and_draft(ctx_tgt.get(), ctx_dft.get(), spec.get(), 0, prompt_a, 9, n_vocab);

        if (n_layer_nextn == 1) {
            // Drive seq 0 into cold backoff (acc_ewma < 0.60) and stash stale cold_rows/cold_h
            llama_pos cur_pos = (llama_pos) prompt_a.size();
            bool backed_off = false;
            for (int step = 0; step < 30; ++step) {
                common_speculative_accept(spec.get(), 0, 0);
                // Match server rollback: drop rejected draft positions from ctx_dft before decoding cur_pos
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, cur_pos, -1));
                common_batch bt(ctx_tgt.get());
                bt.add((llama_token) ((step + 5) % n_vocab), cur_pos++, 0, true);
                GGML_ASSERT(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, bt.get()) == 0);
                GGML_ASSERT(common_speculative_process(spec.get(), bt));

                llama_tokens dr;
                auto & dp = common_speculative_get_draft_params(spec.get(), 0);
                dp.drafting = true;
                dp.pos0     = cur_pos;
                dp.id_last  = (llama_token) ((step + 7) % n_vocab);
                dp.prompt   = &prompt_a;
                dp.result   = &dr;
                dp.result_q = nullptr;
                common_speculative_draft(spec.get());
                dp.drafting = false;
                if (dr.empty()) {
                    backed_off = true;
                    // Run two more single-token process() steps so cold_rows[0] is populated
                    const llama_pos dft_pos_before = llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), 0);
                    for (int c = 0; c < 2; ++c) {
                        common_batch bc(ctx_tgt.get());
                        bc.add((llama_token) ((step + 20 + c) % n_vocab), cur_pos++, 0, true);
                        GGML_ASSERT(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, bc.get()) == 0);
                        GGML_ASSERT(common_speculative_process(spec.get(), bc));
                    }
                    const llama_pos dft_pos_after = llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), 0);
                    GGML_ASSERT(dft_pos_after == dft_pos_before); // confirms cold_rows stashed
                    break;
                }
            }
            GGML_ASSERT(backed_off);
        }

        // Clear target & draft KV and start 1-token Request 2 at pos 0
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), 0, -1, -1));
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, -1, -1));

        const mtp_draft_obs reused1 = eval_prompt_and_draft(
                ctx_tgt.get(), ctx_dft.get(), spec.get(), 0, prompt_b1, next_tok, n_vocab);

        // Must have decoded pos 0 into ctx_dft (not deferred & wiped) and drafted normally
        const llama_pos cold_pos_max   = llama_memory_seq_pos_max(llama_get_memory(ctx_dft_cold.get()), 0);
        const llama_pos reused_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), 0);
        GGML_ASSERT(reused_pos_max == cold_pos_max && reused_pos_max >= 1);
        const float logit_diff = max_abs_diff(cold1.dft_logits, reused1.dft_logits);
        GGML_ASSERT(reused1.drafted == cold1.drafted);
        GGML_ASSERT(logit_diff <= 1e-5f);
        GGML_ASSERT(reused1.state_bytes == cold1.state_bytes);
        printf("  [PASS] 2. Cold vs reused 1-tok prompt (after cold backoff): max_logit_diff=%.2e\n", logit_diff);
    }

    // 3. Multi-slot concurrent batch: seq 0 continues at pos 5 while seq 1 restarts at pos 0
    if (n_layer_nextn == 1) {
        const llama_tokens p0_init = { 2, 4, 6, 8, 10 };
        const llama_token  p0_step = 12;
        const llama_token  p0_next = 14;
        const llama_tokens p1_req1 = { 3, 5, 7, 9, 11 };
        const llama_tokens p1_req2 = { 15, 16, 17 };
        const llama_token  p1_next = 18;

        // Reference uninterrupted seq 0
        auto ctx_tgt_r0 = make_ctx(model.get(), 2, LLAMA_CONTEXT_TYPE_DEFAULT);
        auto ctx_dft_r0 = make_ctx(model.get(), 2, LLAMA_CONTEXT_TYPE_MTP);
        auto spec_r0    = make_mtp_spec(ctx_tgt_r0.get(), ctx_dft_r0.get(), 2, 2);
        {
            common_batch b(ctx_tgt_r0.get());
            for (size_t i = 0; i < p0_init.size(); ++i) {
                b.add(p0_init[i], (llama_pos) i, 0, i + 1 == p0_init.size());
            }
            GGML_ASSERT(llama_process(ctx_tgt_r0.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
            GGML_ASSERT(common_speculative_process(spec_r0.get(), b));
            common_speculative_begin(spec_r0.get(), 0, p0_init);
        }
        llama_tokens ref0_drafted;
        std::vector<float> ref0_logits;
        {
            common_batch b(ctx_tgt_r0.get());
            b.add(p0_step, (llama_pos) p0_init.size(), 0, true);
            GGML_ASSERT(llama_process(ctx_tgt_r0.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
            GGML_ASSERT(common_speculative_process(spec_r0.get(), b));

            auto & dp = common_speculative_get_draft_params(spec_r0.get(), 0);
            dp.drafting = true;
            dp.pos0     = (llama_pos) p0_init.size() + 1;
            dp.id_last  = p0_next;
            dp.prompt   = &p0_init;
            dp.result   = &ref0_drafted;
            common_speculative_draft(spec_r0.get());
            const float * l = llama_get_logits_ith(ctx_dft_r0.get(), 0);
            ref0_logits.assign(l, l + n_vocab);
        }

        // Reference cold seq 1
        auto ctx_tgt_r1 = make_ctx(model.get(), 2, LLAMA_CONTEXT_TYPE_DEFAULT);
        auto ctx_dft_r1 = make_ctx(model.get(), 2, LLAMA_CONTEXT_TYPE_MTP);
        auto spec_r1    = make_mtp_spec(ctx_tgt_r1.get(), ctx_dft_r1.get(), 2, 2);
        const mtp_draft_obs ref1 = eval_prompt_and_draft(
                ctx_tgt_r1.get(), ctx_dft_r1.get(), spec_r1.get(), 1, p1_req2, p1_next, n_vocab);

        // Concurrent test: both seq 0 and seq 1 run initially, then seq 1 resets at pos 0 in the same batch as seq 0 at pos 5
        auto ctx_tgt = make_ctx(model.get(), 2, LLAMA_CONTEXT_TYPE_DEFAULT);
        auto ctx_dft = make_ctx(model.get(), 2, LLAMA_CONTEXT_TYPE_MTP);
        auto spec    = make_mtp_spec(ctx_tgt.get(), ctx_dft.get(), 2, 2);
        {
            common_batch b(ctx_tgt.get());
            for (size_t i = 0; i < p0_init.size(); ++i) {
                b.add(p0_init[i], (llama_pos) i, 0, i + 1 == p0_init.size());
            }
            for (size_t i = 0; i < p1_req1.size(); ++i) {
                b.add(p1_req1[i], (llama_pos) i, 1, i + 1 == p1_req1.size());
            }
            GGML_ASSERT(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
            GGML_ASSERT(common_speculative_process(spec.get(), b));
            common_speculative_begin(spec.get(), 0, p0_init);
            common_speculative_begin(spec.get(), 1, p1_req1);
        }

        // Clear ONLY seq 1 KV, keep seq 0 intact
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), 1, -1, -1));
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 1, -1, -1));

        // Combined batch: seq 0 continues at pos 5, seq 1 starts fresh at pos 0..2
        {
            common_batch b(ctx_tgt.get());
            b.add(p0_step, (llama_pos) p0_init.size(), 0, true);
            for (size_t i = 0; i < p1_req2.size(); ++i) {
                b.add(p1_req2[i], (llama_pos) i, 1, i + 1 == p1_req2.size());
            }
            GGML_ASSERT(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
            GGML_ASSERT(common_speculative_process(spec.get(), b));
            common_speculative_begin(spec.get(), 1, p1_req2);
        }

        // Draft seq 0 alone, then seq 1 alone to inspect each seq's draft logits cleanly
        llama_tokens got0_drafted;
        std::vector<float> got0_logits;
        {
            auto & dp = common_speculative_get_draft_params(spec.get(), 0);
            dp.drafting = true;
            dp.pos0     = (llama_pos) p0_init.size() + 1;
            dp.id_last  = p0_next;
            dp.prompt   = &p0_init;
            dp.result   = &got0_drafted;
            common_speculative_draft(spec.get());
            const float * l = llama_get_logits_ith(ctx_dft.get(), 0);
            got0_logits.assign(l, l + n_vocab);
        }

        llama_tokens got1_drafted;
        std::vector<float> got1_logits;
        {
            auto & dp = common_speculative_get_draft_params(spec.get(), 1);
            dp.drafting = true;
            dp.pos0     = (llama_pos) p1_req2.size();
            dp.id_last  = p1_next;
            dp.prompt   = &p1_req2;
            dp.result   = &got1_drafted;
            common_speculative_draft(spec.get());
            const float * l = llama_get_logits_ith(ctx_dft.get(), 0);
            got1_logits.assign(l, l + n_vocab);
        }

        const float diff0 = max_abs_diff(ref0_logits, got0_logits);
        const float diff1 = max_abs_diff(ref1.dft_logits, got1_logits);
        GGML_ASSERT(got0_drafted == ref0_drafted && diff0 <= 1e-5f);
        GGML_ASSERT(got1_drafted == ref1.drafted && diff1 <= 1e-5f);
        printf("  [PASS] 3. Multi-slot mixed batch (seq0 cont diff=%.2e, seq1 reset diff=%.2e)\n", diff0, diff1);
    }

    // 4. Multi-ubatch prefill on reused slot: ubatch 1 resets at pos 0, ubatch 2 at pos 4 preserves pending_h
    {
        const llama_tokens prompt_split = { 10, 11, 12, 13, 14, 15, 16, 17 };
        auto run_split = [&](llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec) {
            for (size_t off = 0; off < prompt_split.size(); off += 4) {
                common_batch b(ctx_tgt);
                const size_t end = std::min(off + 4, prompt_split.size());
                for (size_t i = off; i < end; ++i) {
                    b.add(prompt_split[i], (llama_pos) i, 0, i + 1 == prompt_split.size());
                }
                GGML_ASSERT(llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                GGML_ASSERT(common_speculative_process(spec, b));
            }
            common_speculative_begin(spec, 0, prompt_split);

            mtp_draft_obs obs;
            auto & dp = common_speculative_get_draft_params(spec, 0);
            dp.drafting = true;
            dp.pos0     = (llama_pos) prompt_split.size();
            dp.id_last  = next_tok;
            dp.prompt   = &prompt_split;
            dp.result   = &obs.drafted;
            dp.result_q = nullptr;
            common_speculative_draft(spec);
            dp.drafting = false;

            const float * logits = llama_get_logits_ith(ctx_dft, -1);
            GGML_ASSERT(logits != nullptr);
            obs.dft_logits.assign(logits, logits + n_vocab);
            GGML_ASSERT(common_speculative_get_state(spec, 0, obs.state_bytes));
            return obs;
        };

        // Reference: single-batch cold slot
        auto ctx_tgt_ref = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_DEFAULT);
        auto ctx_dft_ref = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_MTP);
        auto spec_ref    = make_mtp_spec(ctx_tgt_ref.get(), ctx_dft_ref.get(), 1, 2);
        const mtp_draft_obs ref = eval_prompt_and_draft(
                ctx_tgt_ref.get(), ctx_dft_ref.get(), spec_ref.get(), 0, prompt_split, next_tok, n_vocab);

        // Reused slot after Request 1, split into two ubatches [0..3] and [4..7]
        auto ctx_tgt = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_DEFAULT);
        auto ctx_dft = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_MTP);
        auto spec    = make_mtp_spec(ctx_tgt.get(), ctx_dft.get(), 1, 2);
        eval_prompt_and_draft(ctx_tgt.get(), ctx_dft.get(), spec.get(), 0, prompt_a, 9, n_vocab);

        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), 0, -1, -1));
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, -1, -1));
        const mtp_draft_obs got = run_split(ctx_tgt.get(), ctx_dft.get(), spec.get());

        const float logit_diff = max_abs_diff(ref.dft_logits, got.dft_logits);
        GGML_ASSERT(got.drafted == ref.drafted);
        GGML_ASSERT(logit_diff <= 1e-4f);
        printf("  [PASS] 4. Multi-ubatch prefill on reused slot (pos 0..3 + 4..7): max_logit_diff=%.2e\n", logit_diff);
    }

    // 5. Checkpoint restore (set_state) after cold backoff followed by a 1-tok prompt suffix at pos > 0
    if (n_layer_nextn == 1) {
        const llama_token suffix_tok = 29;
        llama_tokens full_prompt = prompt_a;
        full_prompt.push_back(suffix_tok);

        // Cold reference: evaluate full_prompt [0..7] from scratch
        auto ctx_tgt_ref = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_DEFAULT);
        auto ctx_dft_ref = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_MTP);
        auto spec_ref    = make_mtp_spec(ctx_tgt_ref.get(), ctx_dft_ref.get(), 1, 2);
        const mtp_draft_obs ref = eval_prompt_and_draft(
                ctx_tgt_ref.get(), ctx_dft_ref.get(), spec_ref.get(), 0, full_prompt, next_tok, n_vocab);
        GGML_ASSERT(!ref.drafted.empty());

        // Reused slot: evaluate prompt_a [0..6], snapshot checkpoint (tgt + dft + spec), drive into
        // cold backoff with stashed cold_rows, then restore checkpoint via set_state and feed 1-tok suffix at pos 7
        auto ctx_tgt = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_DEFAULT);
        auto ctx_dft = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_MTP);
        auto spec    = make_mtp_spec(ctx_tgt.get(), ctx_dft.get(), 1, 2);
        {
            common_batch b(ctx_tgt.get());
            for (size_t i = 0; i < prompt_a.size(); ++i) {
                b.add(prompt_a[i], (llama_pos) i, 0, i + 1 == prompt_a.size());
            }
            GGML_ASSERT(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
            GGML_ASSERT(common_speculative_process(spec.get(), b));
            common_speculative_begin(spec.get(), 0, prompt_a);
        }

        // Snapshot target, draft, and speculative state at end of prompt_a (pos 6)
        std::vector<uint8_t> ckpt_tgt(llama_state_seq_get_size_ext(ctx_tgt.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE));
        GGML_ASSERT(llama_state_seq_get_data_ext(ctx_tgt.get(), ckpt_tgt.data(), ckpt_tgt.size(), 0, LLAMA_STATE_SEQ_FLAGS_NONE) == ckpt_tgt.size());
        std::vector<uint8_t> ckpt_dft(llama_state_seq_get_size_ext(ctx_dft.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE));
        GGML_ASSERT(llama_state_seq_get_data_ext(ctx_dft.get(), ckpt_dft.data(), ckpt_dft.size(), 0, LLAMA_STATE_SEQ_FLAGS_NONE) == ckpt_dft.size());
        std::vector<uint8_t> ckpt_spec;
        GGML_ASSERT(common_speculative_get_state(spec.get(), 0, ckpt_spec));

        // Drive seq 0 into cold backoff and stash stale cold_rows
        {
            llama_tokens dr0;
            auto & dp0 = common_speculative_get_draft_params(spec.get(), 0);
            dp0.drafting = true;
            dp0.pos0     = (llama_pos) prompt_a.size();
            dp0.id_last  = 9;
            dp0.prompt   = &prompt_a;
            dp0.result   = &dr0;
            common_speculative_draft(spec.get());
            dp0.drafting = false;
        }
        llama_pos cur_pos = (llama_pos) prompt_a.size();
        bool backed_off = false;
        for (int step = 0; step < 30; ++step) {
            common_speculative_accept(spec.get(), 0, 0);
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, cur_pos, -1));
            common_batch bt(ctx_tgt.get());
            bt.add((llama_token) ((step + 5) % n_vocab), cur_pos++, 0, true);
            GGML_ASSERT(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, bt.get()) == 0);
            GGML_ASSERT(common_speculative_process(spec.get(), bt));

            llama_tokens dr;
            auto & dp = common_speculative_get_draft_params(spec.get(), 0);
            dp.drafting = true;
            dp.pos0     = cur_pos;
            dp.id_last  = (llama_token) ((step + 7) % n_vocab);
            dp.prompt   = &prompt_a;
            dp.result   = &dr;
            common_speculative_draft(spec.get());
            dp.drafting = false;
            if (dr.empty()) {
                backed_off = true;
                for (int c = 0; c < 2; ++c) {
                    common_batch bc(ctx_tgt.get());
                    bc.add((llama_token) ((step + 20 + c) % n_vocab), cur_pos++, 0, true);
                    GGML_ASSERT(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, bc.get()) == 0);
                    GGML_ASSERT(common_speculative_process(spec.get(), bc));
                }
                break;
            }
        }
        GGML_ASSERT(backed_off);

        // Restore checkpoint (simulates llama-server cache_prompt=true checkpoint hit)
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), 0, -1, -1));
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, -1, -1));
        GGML_ASSERT(llama_state_seq_set_data_ext(ctx_tgt.get(), ckpt_tgt.data(), ckpt_tgt.size(), 0, LLAMA_STATE_SEQ_FLAGS_NONE) == ckpt_tgt.size());
        GGML_ASSERT(llama_state_seq_set_data_ext(ctx_dft.get(), ckpt_dft.data(), ckpt_dft.size(), 0, LLAMA_STATE_SEQ_FLAGS_NONE) == ckpt_dft.size());
        common_speculative_set_state(spec.get(), 0, ckpt_spec);

        // Request 2 feeds 1 uncached suffix token at pos 7 (pos[0] != 0)
        common_batch b2(ctx_tgt.get());
        b2.add(suffix_tok, (llama_pos) prompt_a.size(), 0, true);
        GGML_ASSERT(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, b2.get()) == 0);
        GGML_ASSERT(common_speculative_process(spec.get(), b2));
        common_speculative_begin(spec.get(), 0, full_prompt);

        const llama_pos dft_pos_after_pp = llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), 0);
        GGML_ASSERT(dft_pos_after_pp == (llama_pos) full_prompt.size() - 1);

        llama_tokens got_drafted;
        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting = true;
        dp.pos0     = (llama_pos) full_prompt.size();
        dp.id_last  = next_tok;
        dp.prompt   = &full_prompt;
        dp.result   = &got_drafted;
        dp.result_q = nullptr;
        common_speculative_draft(spec.get());

        const float * l = llama_get_logits_ith(ctx_dft.get(), 0);
        GGML_ASSERT(l != nullptr);
        std::vector<float> got_logits(l, l + n_vocab);
        const float logit_diff = max_abs_diff(ref.dft_logits, got_logits);
        GGML_ASSERT(!got_drafted.empty());
        GGML_ASSERT(got_drafted == ref.drafted);
        GGML_ASSERT(logit_diff <= 1e-4f);
        printf("  [PASS] 5. Checkpoint restore (set_state) after cold backoff + 1-tok suffix: max_logit_diff=%.2e\n", logit_diff);
    }
}

static void run_step35_suite(ggml_backend_dev_t dev, const char * label) {
    printf("=== MTP pure-KV & chain_heads regression [%s] ===\n", label);

    const llama_tokens prompt_a  = { 1, 2, 3, 4, 5, 6, 7 };
    const llama_tokens prompt_b  = { 10, 11, 12, 13, 14 };
    const llama_tokens prompt_b1 = { 25 };
    const llama_token  next_tok  = 31;

    // 6. Pure-KV partial-prefix reuse (pos > 0, no checkpoint) after cold backoff + stale cold_rows
    {
        gguf_context_ptr gctx = make_step35_mtp_gguf(128, 2, 1);
        llama_model_ptr model = load_fixture(gctx.get(), dev);
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

        auto ctx_tgt = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_DEFAULT);
        auto ctx_dft = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_MTP);
        auto spec    = make_mtp_spec(ctx_tgt.get(), ctx_dft.get(), 1, 2);

        eval_prompt_and_draft(ctx_tgt.get(), ctx_dft.get(), spec.get(), 0, prompt_a, 9, n_vocab);

        // Drive into cold backoff and stash stale cold_rows at high positions
        llama_pos cur_pos = (llama_pos) prompt_a.size();
        bool backed_off = false;
        for (int step = 0; step < 30; ++step) {
            common_speculative_accept(spec.get(), 0, 0);
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, cur_pos, -1));
            common_batch bt(ctx_tgt.get());
            bt.add((llama_token) ((step + 5) % n_vocab), cur_pos++, 0, true);
            GGML_ASSERT(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, bt.get()) == 0);
            GGML_ASSERT(common_speculative_process(spec.get(), bt));

            llama_tokens dr;
            auto & dp = common_speculative_get_draft_params(spec.get(), 0);
            dp.drafting = true;
            dp.pos0     = cur_pos;
            dp.id_last  = (llama_token) ((step + 7) % n_vocab);
            dp.prompt   = &prompt_a;
            dp.result   = &dr;
            common_speculative_draft(spec.get());
            dp.drafting = false;
            if (dr.empty()) {
                backed_off = true;
                for (int c = 0; c < 2; ++c) {
                    common_batch bc(ctx_tgt.get());
                    bc.add((llama_token) ((step + 20 + c) % n_vocab), cur_pos++, 0, true);
                    GGML_ASSERT(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, bc.get()) == 0);
                    GGML_ASSERT(common_speculative_process(spec.get(), bc));
                }
                break;
            }
        }
        GGML_ASSERT(backed_off);

        // Simulate cache_prompt=true exact prompt repeat: server sets n_past = N - 1, calls seq_rm(0, N-1, -1)
        const llama_pos p0 = (llama_pos) prompt_a.size() - 1;
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), 0, p0, -1));
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, p0, -1));

        common_batch b2(ctx_tgt.get());
        b2.add(prompt_a.back(), p0, 0, true);
        GGML_ASSERT(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, b2.get()) == 0);
        GGML_ASSERT(common_speculative_process(spec.get(), b2));
        common_speculative_begin(spec.get(), 0, prompt_a);

        // ctx_dft must have decoded p0 (not lost it via corrupted/wiped cold_rows) and draft() must not be backed off
        const llama_pos dft_pos_after_pp = llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), 0);
        GGML_ASSERT(dft_pos_after_pp == p0);

        llama_tokens got_drafted;
        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting = true;
        dp.pos0     = (llama_pos) prompt_a.size();
        dp.id_last  = next_tok;
        dp.prompt   = &prompt_a;
        dp.result   = &got_drafted;
        dp.result_q = nullptr;
        common_speculative_draft(spec.get());
        GGML_ASSERT(!got_drafted.empty());
        printf("  [PASS] 6. Pure-KV partial-prefix reuse after cold backoff (n_past=%d, drafted=%zu)\n",
               (int) p0, got_drafted.size());
    }

    // 7. Multi-head chain_heads (step35, n_layer_nextn=2) cold vs reused slot (5-tok and 1-tok prompts)
    {
        gguf_context_ptr gctx = make_step35_mtp_gguf(128, 2, 2);
        llama_model_ptr model = load_fixture(gctx.get(), dev);
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

        for (int kind = 0; kind < 2; ++kind) {
            const llama_tokens & p2 = (kind == 0) ? prompt_b : prompt_b1;
            auto ctx_tgt_cold = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_DEFAULT);
            auto ctx_dft_cold = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_MTP);
            auto spec_cold    = make_mtp_spec(ctx_tgt_cold.get(), ctx_dft_cold.get(), 1, 2);
            const mtp_draft_obs cold = eval_prompt_and_draft(
                    ctx_tgt_cold.get(), ctx_dft_cold.get(), spec_cold.get(), 0, p2, next_tok, n_vocab);
            GGML_ASSERT(cold.drafted.size() == 2);

            auto ctx_tgt = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_DEFAULT);
            auto ctx_dft = make_ctx(model.get(), 1, LLAMA_CONTEXT_TYPE_MTP);
            auto spec    = make_mtp_spec(ctx_tgt.get(), ctx_dft.get(), 1, 2);
            const mtp_draft_obs req1 = eval_prompt_and_draft(
                    ctx_tgt.get(), ctx_dft.get(), spec.get(), 0, prompt_a, 9, n_vocab);
            GGML_ASSERT(l2_norm_bytes(req1.state_bytes) > 1e-3f);

            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), 0, -1, -1));
            GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, -1, -1));

            const mtp_draft_obs reused = eval_prompt_and_draft(
                    ctx_tgt.get(), ctx_dft.get(), spec.get(), 0, p2, next_tok, n_vocab);

            const float logit_diff = max_abs_diff(cold.dft_logits, reused.dft_logits);
            GGML_ASSERT(reused.drafted == cold.drafted);
            GGML_ASSERT(logit_diff <= 1e-5f);
            GGML_ASSERT(reused.state_bytes == cold.state_bytes);
            printf("  [PASS] 7.%d. chain_heads (n_layer_nextn=2) reused slot (%zu-tok prompt): max_logit_diff=%.2e\n",
                   kind + 1, p2.size(), logit_diff);
        }
    }
}

int main() {
    llama_backend_init();
    init_pool(42, 0.08f);

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cpu_dev != nullptr);
    run_suite(cpu_dev, "CPU", 1);
    run_step35_suite(cpu_dev, "CPU");

    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (gpu_dev != nullptr) {
        run_suite(gpu_dev, ggml_backend_dev_name(gpu_dev), 1);
        run_step35_suite(gpu_dev, ggml_backend_dev_name(gpu_dev));
    }

    llama_backend_free();
    printf("ALL MTP REGRESSION TESTS PASSED\n");
    return 0;
}
