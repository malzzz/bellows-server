#include "llama-kv-cache.h"
#include "llama-io.h"
#include "llama-model.h"

#include "ggml-alloc.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

int main() {
    for (int bit = 0; bit < 64; ++bit) {
        GGML_ASSERT(ctz64(uint64_t{1} << bit) == bit);
        GGML_ASSERT(ctz64(UINT64_MAX << bit) == bit);
    }

    llama_backend_init();

    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                        continue;
                    }
                    auto params = llama_context_default_params();
                    params.type_k = type_k;
                    params.type_v = type_v;
                    errors.clear();
                    llama_context * ctx = llama_init_from_model(model.get(), params);
                    GGML_ASSERT(ctx == nullptr);
                    if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                        GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                    } else {
                        GGML_ASSERT(errors.find("model does not support different K") != std::string::npos);
                    }
                }
            }
        }

        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0) == source.get_k_storage(2));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

    // seq_rm removes [p0, p1) of one sequence, a negative bound is open
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        // returns the first cell that takes the tokens
        auto add = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);

            return sinfo.head();
        };

        GGML_ASSERT(add(0, 0, 8) == 0);
        GGML_ASSERT(add(1, 0, 4) == 8);

        // the tail of sequence 0, the other sequence keeps its cells
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 4);
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3);

        // the next tokens go to the lowest freed cell
        GGML_ASSERT(add(0, 5, 2) == 5);

        // p1 is not part of the range
        GGML_ASSERT(kv.seq_rm(0, -1, 2));
        GGML_ASSERT(kv.seq_pos_min(0) == 2 && kv.seq_pos_max(0) == 6);
        GGML_ASSERT(kv.seq_rm(0, 6, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 6);

        // freed cells are taken in cell order, so a higher position can sit in a lower cell
        GGML_ASSERT(add(0, 7, 3) == 0);
        GGML_ASSERT(kv.seq_rm(0, 6, -1));
        GGML_ASSERT(add(0, 6, 1) == 0);

        // a cell shared with another sequence stays for that sequence
        kv.seq_cp(0, 1, 5, -1);
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_max(0) == 4 && kv.seq_pos_max(1) == 6);

        // every cell of a repeated position is removed
        add(0, 5, 1);
        add(0, 5, 1);
        GGML_ASSERT(kv.seq_rm(0, 5, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 4);
    }

    // SWA cells shared by several sequences (e.g. after seq_cp in a unified cache) must be reused once they
    // are masked for all of their sequences, otherwise they stay occupied forever
    // ref: https://github.com/ggml-org/llama.cpp/issues/32258
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        const uint32_t kv_size = 8;
        const uint32_t n_swa   = 4;

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, 2, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(kv.get_size() == kv_size);

        auto add = [&](llama_seq_id seq_id, llama_pos pos) {
            llama_token  token    = 0;
            int32_t      n_seq_id = 1;
            llama_seq_id seq_ids[1] = { seq_id };
            llama_seq_id * seq_id_ptr = seq_ids;
            int32_t      seq_idx[LLAMA_MAX_SEQ];
            int8_t       output   = 1;
            std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
            seq_idx[seq_id] = 0;

            llama_ubatch ubatch = {};
            ubatch.b_equal_seqs = 1;
            ubatch.n_tokens     = 1;
            ubatch.n_seq_tokens = 1;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = &token;
            ubatch.pos          = &pos;
            ubatch.n_seq_id     = &n_seq_id;
            ubatch.seq_id       = &seq_id_ptr;
            ubatch.seq_id_unq   = seq_ids;
            ubatch.seq_idx      = seq_idx;
            ubatch.output       = &output;

            const auto sinfo = kv.find_slot(ubatch, false);
            if (sinfo.empty()) {
                return false;
            }
            kv.apply_ubatch(sinfo, ubatch);
            return true;
        };

        // shared prefix [0, 1] of seq 0 and seq 1
        GGML_ASSERT(add(0, 0));
        GGML_ASSERT(add(0, 1));
        kv.seq_cp(0, 1, -1, -1);

        // fill the rest of the cache with tokens of each sequence that are still inside the window
        for (llama_pos pos = 2; pos < 5; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
        }

        // the cache is full and only the shared cells are masked for both sequences
        for (llama_pos pos = 5; pos < 16; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
            GGML_ASSERT(kv.seq_pos_max(0) == pos && kv.seq_pos_max(1) == pos);
            GGML_ASSERT(kv.seq_pos_min(0) == kv.seq_pos_min(1));
            GGML_ASSERT(kv.seq_pos_max(0) - kv.seq_pos_min(0) + 1 >= (llama_pos) n_swa);
        }
    }

    // incremental k-pool cache (hy_v4_flash): full-cache pool 0 refresh, state_clear/clear invalidation,
    // and multi-sequence uncached-cell padding preference
    {
        struct kpool_io_tensors {
            ggml_context_ptr        ctx;
            ggml_backend_buffer_ptr buf;
            ggml_tensor * pool_cells    = nullptr;
            ggml_tensor * pool_idxs     = nullptr;
            ggml_tensor * pool_mask     = nullptr;
            ggml_tensor * tail_idxs     = nullptr;
            ggml_tensor * new_pool_idxs = nullptr;
            ggml_tensor * new_pool_pos  = nullptr;
            ggml_tensor * new_pool_rep  = nullptr;
        };

        struct mem_io_write : public llama_io_write_i {
            std::vector<uint8_t> data;
            void write(const void * src, size_t size) override {
                const auto * p = static_cast<const uint8_t *>(src);
                data.insert(data.end(), p, p + size);
            }
            void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
                const size_t cur = data.size();
                data.resize(cur + size);
                ggml_backend_tensor_get(tensor, data.data() + cur, offset, size);
            }
            size_t n_bytes() override { return data.size(); }
        };

        struct mem_io_read : public llama_io_read_i {
            const std::vector<uint8_t> & data;
            size_t pos   = 0;
            size_t limit = 0;
            mem_io_read(const std::vector<uint8_t> & data, size_t limit) : data(data), limit(limit) {}
            void read(void * dst, size_t size) override {
                if (pos + size > limit) {
                    throw std::runtime_error("truncated stream");
                }
                std::memcpy(dst, data.data() + pos, size);
                pos += size;
            }
            void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
                if (pos + size > limit) {
                    throw std::runtime_error("truncated tensor stream");
                }
                ggml_backend_tensor_set(tensor, data.data() + pos, offset, size);
                pos += size;
            }
            size_t n_bytes() override { return pos; }
        };

        auto add_tokens = [](llama_kv_cache & kv, llama_seq_id seq_id, llama_pos p0, uint32_t n) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);
            return sinfo;
        };

        auto run_kpool = [](llama_kv_cache & kv,
                const std::vector<llama_seq_id> & tok_seqs,
                const std::vector<uint32_t>     & tok_cells,
                uint32_t n_kv, uint32_t n_pool, uint32_t kpool,
                llama_kv_cache::kpool_plan & plan, bool apply_inputs, uint32_t n_planes = 1) {
            GGML_ASSERT(tok_seqs.size() == tok_cells.size() && !tok_seqs.empty());

            std::vector<llama_seq_id> seq_storage = tok_seqs;
            std::vector<llama_seq_id *> seq_ptrs(tok_seqs.size());
            std::vector<llama_seq_id> seq_unq;
            int32_t seq_idx[LLAMA_MAX_SEQ];
            std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
            for (size_t i = 0; i < tok_seqs.size(); ++i) {
                seq_ptrs[i] = &seq_storage[i];
                if (seq_idx[tok_seqs[i]] < 0) {
                    seq_idx[tok_seqs[i]] = (int32_t) seq_unq.size();
                    seq_unq.push_back(tok_seqs[i]);
                }
            }

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = (uint32_t) tok_seqs.size();
            ubatch.n_seqs_unq   = (uint32_t) seq_unq.size();
            ubatch.seq_id       = seq_ptrs.data();
            ubatch.seq_id_unq   = seq_unq.data();
            ubatch.seq_idx      = seq_idx;

            llama_kv_cache::slot_info sinfo;
            sinfo.s0 = 0;
            sinfo.s1 = 0;
            sinfo.resize(1);
            sinfo.strm[0] = 0;
            sinfo.idxs[0] = tok_cells;

            kv.prepare_kpool(plan, ubatch, sinfo, n_kv);

            kpool_io_tensors io;
            if (apply_inputs) {
                io.ctx.reset(ggml_init({ ggml_tensor_overhead() * 16, nullptr, true }));
                io.pool_cells    = ggml_new_tensor_1d(io.ctx.get(), GGML_TYPE_I32, n_pool);
                io.pool_idxs     = ggml_new_tensor_2d(io.ctx.get(), GGML_TYPE_I32, kpool, n_pool);
                io.pool_mask     = ggml_new_tensor_2d(io.ctx.get(), GGML_TYPE_F16, n_pool, ubatch.n_tokens);
                io.tail_idxs     = ggml_new_tensor_2d(io.ctx.get(), GGML_TYPE_I32, kpool, ubatch.n_tokens);
                io.new_pool_idxs = ggml_new_tensor_2d(io.ctx.get(), GGML_TYPE_I32, kpool, plan.n_new_g);
                io.new_pool_pos  = ggml_new_tensor_1d(io.ctx.get(), GGML_TYPE_I32, plan.n_new_g * n_planes);
                io.new_pool_rep  = ggml_new_tensor_1d(io.ctx.get(), GGML_TYPE_I64, plan.n_new_g);
                io.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(io.ctx.get(), ggml_backend_cpu_buffer_type()));
                GGML_ASSERT(io.buf != nullptr);

                kv.set_input_kpool_inc(io.pool_cells, io.pool_idxs, io.pool_mask, io.tail_idxs,
                        io.new_pool_idxs, io.new_pool_pos, io.new_pool_rep, &ubatch, sinfo, plan, kpool);
            }
            return io;
        };

        // 1) Full-cache (n_active == kv_size && n_new == 0) refreshes pool 0 in place without pad-cell OOB,
        //    and pad_any fallback invalidates an evicted idle pool when no uncached cells remain
        {
            std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
            init_model(*model, 1);
            model->hparams.indexer_kpool = 2;

            const uint32_t kv_size = 4;
            const uint32_t n_pool  = kv_size / 2 + 3;
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, kv_size, 3, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            kv.enable_kpool_cache();

            // seq 0: [0,1,2,3] -> pools [0,1] (rep 1), [2,3] (rep 3)
            // seq 1: [0,2,3]   -> pool  [0,2] (rep 2)
            // seq 2: [1,2,3]   -> pool  [1,2] (collides on rep 2 -> alt_cell 0)
            add_tokens(kv, 0, 0, 4);
            kv.seq_cp(0, 1, 0, 1);
            kv.seq_cp(0, 1, 2, 4);
            kv.seq_cp(0, 2, 1, 4);

            llama_kv_cache::kpool_plan plan;
            auto io1 = run_kpool(kv, { 0, 1, 2 }, { 3, 3, 3 }, kv_size, n_pool, 2, plan, true);
            GGML_ASSERT(plan.first.size() == kv_size);
            GGML_ASSERT(plan.new_pools.size() == kv_size);
            GGML_ASSERT(plan.n_new_g == kv_size);
            GGML_ASSERT(plan.pool_reps[0] == 1 && plan.pool_reps[1] == 3 &&
                        plan.pool_reps[2] == 2 && plan.pool_reps[3] == 0);

            // Second call: all 4 pools hit, n_active == kv_size -> refreshes pool 0 in place with n_new_g == 1
            auto io2 = run_kpool(kv, { 0, 1, 2 }, { 3, 3, 3 }, kv_size, n_pool, 2, plan, true);
            GGML_ASSERT(plan.first.size() == kv_size);
            GGML_ASSERT(plan.new_pools.size() == 1 && plan.new_pools[0] == 0);
            GGML_ASSERT(plan.n_new_g == 1);
            const auto * rep2 = static_cast<const int64_t *>(io2.new_pool_rep->data);
            const auto * idx2 = static_cast<const int32_t *>(io2.new_pool_idxs->data);
            GGML_ASSERT(rep2[0] == plan.pool_reps[0]);
            GGML_ASSERT(idx2[0] == 0 && idx2[1] == 1);

            // All 4 cells are cached; running seq 0 alone needs 1 pad cell -> pad_any evicts cell 0
            auto io3 = run_kpool(kv, { 0 }, { 3 }, kv_size, n_pool, 2, plan, true);
            GGML_ASSERT(plan.new_pools.empty() && plan.n_new_g == 1);
            const auto * rep3 = static_cast<const int64_t *>(io3.new_pool_rep->data);
            GGML_ASSERT(rep3[0] == 0);

            // Pool 3 (rep 0) was invalidated by pad_any eviction, while pools 0..2 still hit
            run_kpool(kv, { 0, 1, 2 }, { 3, 3, 3 }, kv_size, n_pool, 2, plan, false);
            GGML_ASSERT(plan.new_pools.size() == 1 && plan.new_pools[0] == 3);
        }

        // 2) state_clear(seq_id), failed state_read(seq_id), and clear() invalidate kpool_cached
        {
            std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
            init_model(*model, 1);
            model->hparams.indexer_kpool = 2;

            const uint32_t kv_size = 16;
            const uint32_t n_pool  = kv_size / 2 + 2;
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, kv_size, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            kv.enable_kpool_cache();

            add_tokens(kv, 0, 0, 4); // cells 0..3
            add_tokens(kv, 1, 0, 4); // cells 4..7

            llama_kv_cache::kpool_plan plan;
            run_kpool(kv, { 0 }, { 3 }, kv_size, n_pool, 2, plan, true);
            GGML_ASSERT(plan.new_pools.size() == 2);
            run_kpool(kv, { 1 }, { 7 }, kv_size, n_pool, 2, plan, true);
            GGML_ASSERT(plan.new_pools.size() == 2);

            // Confirm cache hit for seq 1 before state_clear
            run_kpool(kv, { 1 }, { 7 }, kv_size, n_pool, 2, plan, false);
            GGML_ASSERT(plan.new_pools.empty());

            // Explicit state_clear(0) zeroes seq 0 cells and must invalidate kpool_cached
            kv.state_clear(0);
            run_kpool(kv, { 1 }, { 7 }, kv_size, n_pool, 2, plan, true);
            GGML_ASSERT(plan.new_pools.size() == 2);
            run_kpool(kv, { 1 }, { 7 }, kv_size, n_pool, 2, plan, false);
            GGML_ASSERT(plan.new_pools.empty());

            // state_clear(0) with empty sinfo (seq 0 already empty) also invalidates kpool_cached
            kv.state_clear(0);
            run_kpool(kv, { 1 }, { 7 }, kv_size, n_pool, 2, plan, true);
            GGML_ASSERT(plan.new_pools.size() == 2);
            run_kpool(kv, { 1 }, { 7 }, kv_size, n_pool, 2, plan, false);
            GGML_ASSERT(plan.new_pools.empty());

            // Failed state_read(seq_id = 0) unwinds via state_clear() before line 2861 and must invalidate
            mem_io_write writer;
            kv.state_write(writer, 1);
            GGML_ASSERT(writer.data.size() > 8);

            bool threw = false;
            try {
                mem_io_read corrupt_reader(writer.data, writer.data.size() - 4);
                kv.state_read(corrupt_reader, 0);
            } catch (const std::runtime_error &) {
                threw = true;
            }
            GGML_ASSERT(threw);

            run_kpool(kv, { 1 }, { 7 }, kv_size, n_pool, 2, plan, true);
            GGML_ASSERT(plan.new_pools.size() == 2);
            run_kpool(kv, { 1 }, { 7 }, kv_size, n_pool, 2, plan, false);
            GGML_ASSERT(plan.new_pools.empty());

            // Truncated metadata in state_read_meta(seq_id = 0) must still unwind via state_clear() and invalidate
            bool meta_threw = false;
            try {
                // Header is n_stream (4B) + cell_count (4B) + 4 cells of (pos, n_seq_id, seq_id) (12B each);
                // truncating at 16B fails mid-state_read_meta after seq_rm(0, -1, -1)
                mem_io_read trunc_meta_reader(writer.data, 16);
                kv.state_read(trunc_meta_reader, 0);
            } catch (const std::runtime_error &) {
                meta_threw = true;
            }
            GGML_ASSERT(meta_threw);
            run_kpool(kv, { 1 }, { 7 }, kv_size, n_pool, 2, plan, true);
            GGML_ASSERT(plan.new_pools.size() == 2);
            run_kpool(kv, { 1 }, { 7 }, kv_size, n_pool, 2, plan, false);
            GGML_ASSERT(plan.new_pools.empty());

            // clear() followed by whole-cache state_read(-1) (which bypasses apply_ubatch) invalidates cache
            mem_io_write full_writer;
            kv.state_write(full_writer, -1);

            // Truncated metadata in state_read_meta(-1) after cell 0 must clear half-restored cells
            bool full_meta_threw = false;
            try {
                // 4B n_stream + 4B cell_count + 12B cell 0 + 4B partial cell 1 = 24B
                mem_io_read trunc_full_meta(full_writer.data, 24);
                kv.state_read(trunc_full_meta, -1);
            } catch (const std::runtime_error &) {
                full_meta_threw = true;
            }
            GGML_ASSERT(full_meta_threw);
            GGML_ASSERT(kv.seq_pos_max(1) == -1);

            kv.clear(false);
            mem_io_read full_reader(full_writer.data, full_writer.data.size());
            kv.state_read(full_reader, -1);
            run_kpool(kv, { 1 }, { 3 }, kv_size, n_pool, 2, plan, true);
            GGML_ASSERT(plan.new_pools.size() == 2);
            run_kpool(kv, { 1 }, { 3 }, kv_size, n_pool, 2, plan, false);
            GGML_ASSERT(plan.new_pools.empty());
        }

        // 3) Multi-sequence (-np > 1) uncached-cell padding preference preserves idle sequences' cached pools
        {
            std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
            init_model(*model, 1);
            model->hparams.indexer_kpool = 2;

            const uint32_t kv_size = 10;
            const uint32_t n_pool  = kv_size / 2 + 3;
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, kv_size, 3, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            kv.enable_kpool_cache();

            add_tokens(kv, 0, 0, 2); // cells 0, 1 -> pool [0,1] rep 1
            add_tokens(kv, 1, 0, 2); // cells 2, 3 -> pool [2,3] rep 3
            add_tokens(kv, 2, 0, 2); // cells 4, 5 -> pool [4,5] rep 5

            llama_kv_cache::kpool_plan plan;
            run_kpool(kv, { 0 }, { 1 }, kv_size, n_pool, 2, plan, true);
            GGML_ASSERT(plan.new_pools.size() == 1 && plan.pool_reps[0] == 1);
            run_kpool(kv, { 1 }, { 3 }, kv_size, n_pool, 2, plan, true);
            GGML_ASSERT(plan.new_pools.size() == 1 && plan.pool_reps[0] == 3);
            run_kpool(kv, { 2 }, { 5 }, kv_size, n_pool, 2, plan, true);
            GGML_ASSERT(plan.new_pools.size() == 1 && plan.pool_reps[0] == 5);

            // Seq 1 and seq 2 each decode 1 token (cells 6 and 7) while seq 0 stays idle:
            // n_new == 0, n_new_g == 2/2 + 2 == 3 -> needs 3 pad cells; must skip idle seq 0's cached rep 1
            add_tokens(kv, 1, 2, 1); // cell 6
            add_tokens(kv, 2, 2, 1); // cell 7
            auto io_pad = run_kpool(kv, { 1, 2 }, { 6, 7 }, kv_size, n_pool, 2, plan, true);
            GGML_ASSERT(plan.new_pools.empty() && plan.n_new_g == 3);
            const auto * pad_reps = static_cast<const int64_t *>(io_pad.new_pool_rep->data);
            GGML_ASSERT(pad_reps[0] == 0 && pad_reps[1] == 2 && pad_reps[2] == 4);

            // Idle seq 0 resumes with 1 decode token (cell 8): its cached pool [0,1] at rep 1 must still hit
            add_tokens(kv, 0, 2, 1); // cell 8
            run_kpool(kv, { 0 }, { 8 }, kv_size, n_pool, 2, plan, false);
            GGML_ASSERT(plan.first.size() == 1 && plan.pool_reps[0] == 1);
            GGML_ASSERT(plan.new_pools.empty());
        }

        // 4) M-RoPE (n_planes == 4): populate [t, y, x, t] planes, hit on matching 2D pos, miss on 2D overwrite,
        //    and round-trip 2D ext + invalidate across state_read
        {
            std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
            init_model(*model, 1);
            model->hparams.indexer_kpool = 2;
            model->hparams.rope_type     = LLAMA_ROPE_TYPE_MROPE;
            GGML_ASSERT(model->hparams.n_pos_per_embd() == 4);

            const uint32_t kv_size = 16;
            const uint32_t n_pool  = kv_size / 2 + 2;
            llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                    false, false, true, kv_size, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
            kv.enable_kpool_cache();

            auto add_tokens_2d = [&](llama_seq_id seq_id, const std::vector<llama_pos> & t,
                    const std::vector<llama_pos> & y, const std::vector<llama_pos> & x) {
                const uint32_t n = (uint32_t) t.size();
                std::vector<llama_token>    token(n, 1);
                std::vector<llama_pos>      pos(n * 4);
                std::vector<int32_t>        n_seq_id(n, 1);
                std::vector<llama_seq_id *> seq_ids(n, &seq_id);
                for (uint32_t i = 0; i < n; ++i) {
                    pos[0 * n + i] = t[i];
                    pos[1 * n + i] = y[i];
                    pos[2 * n + i] = x[i];
                    pos[3 * n + i] = t[i];
                }

                llama_ubatch ubatch = {};
                ubatch.n_tokens     = n;
                ubatch.n_seq_tokens = n;
                ubatch.n_seqs       = 1;
                ubatch.n_seqs_unq   = 1;
                ubatch.n_pos        = 4;
                ubatch.token        = token.data();
                ubatch.pos          = pos.data();
                ubatch.n_seq_id     = n_seq_id.data();
                ubatch.seq_id       = seq_ids.data();
                ubatch.seq_id_unq   = &seq_id;

                const auto sinfo = kv.find_slot(ubatch, false);
                GGML_ASSERT(!sinfo.empty());
                kv.apply_ubatch(sinfo, ubatch);
                return sinfo;
            };

            // Image tokens sharing pos_t = 5 with distinct (y, x), followed by text tokens at pos_t = 6, 7
            add_tokens_2d(0, { 5, 5, 6, 7 }, { 10, 11, 6, 7 }, { 20, 21, 6, 7 });

            llama_kv_cache::kpool_plan plan;
            auto io1 = run_kpool(kv, { 0 }, { 3 }, kv_size, n_pool, 2, plan, true, 4);
            GGML_ASSERT(plan.new_pools.size() == 2 && plan.n_new_g == 2);
            const auto * pos1 = static_cast<const int32_t *>(io1.new_pool_pos->data);
            // Pool 0 first member is cell 0: (t=5, y=10, x=20); pool 1 first member is cell 2: (t=6, y=6, x=6)
            GGML_ASSERT(pos1[0 * 2 + 0] == 5 && pos1[1 * 2 + 0] == 10 && pos1[2 * 2 + 0] == 20 && pos1[3 * 2 + 0] == 5);
            GGML_ASSERT(pos1[0 * 2 + 1] == 6 && pos1[1 * 2 + 1] == 6  && pos1[2 * 2 + 1] == 6  && pos1[3 * 2 + 1] == 6);

            // Second call hits both pools
            run_kpool(kv, { 0 }, { 3 }, kv_size, n_pool, 2, plan, false, 4);
            GGML_ASSERT(plan.new_pools.empty());

            // Overwrite cell 0 with same pos_t = 5 but new (y=30, x=40): pool 0 must miss while pool 1 hits
            GGML_ASSERT(kv.seq_rm(0, 5, 6));
            add_tokens_2d(0, { 5, 5 }, { 30, 31 }, { 40, 41 });
            auto io2 = run_kpool(kv, { 0 }, { 3 }, kv_size, n_pool, 2, plan, true, 4);
            GGML_ASSERT(plan.new_pools.size() == 1 && plan.new_pools[0] == 0);
            const auto * pos2 = static_cast<const int32_t *>(io2.new_pool_pos->data);
            const size_t stride2 = plan.n_new_g;
            GGML_ASSERT(pos2[0 * stride2 + 0] == 5 && pos2[1 * stride2 + 0] == 30 &&
                        pos2[2 * stride2 + 0] == 40 && pos2[3 * stride2 + 0] == 5);

            // Round-trip via state_write / state_read(-1): cache invalidated and restored 2D coords preserved
            mem_io_write mrope_writer;
            kv.state_write(mrope_writer, -1);
            mem_io_read mrope_reader(mrope_writer.data, mrope_writer.data.size());
            kv.state_read(mrope_reader, -1);
            auto io3 = run_kpool(kv, { 0 }, { 3 }, kv_size, n_pool, 2, plan, true, 4);
            GGML_ASSERT(plan.new_pools.size() == 2);
            const auto * pos3 = static_cast<const int32_t *>(io3.new_pool_pos->data);
            const size_t stride3 = plan.n_new_g;
            GGML_ASSERT(pos3[0 * stride3 + 0] == 5 && pos3[1 * stride3 + 0] == 30 &&
                        pos3[2 * stride3 + 0] == 40 && pos3[3 * stride3 + 0] == 5);
        }
    }

    llama_backend_free();
    return 0;
}
