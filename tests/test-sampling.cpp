#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"
#include "../src/llama-sampler.h"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

extern struct llama_sampler * llama_sampler_init_dry_testing(float dry_multiplier, float dry_base, int32_t dry_allowed_length, int32_t dry_penalty_last_n, const std::vector<std::vector<llama_token>>& seq_breakers);

static void dump(const llama_token_data_array * cur_p) {
    for (size_t i = 0; i < cur_p->size; i++) {
        printf("%d: %f (%f)\n", cur_p->data[i].id, cur_p->data[i].p, cur_p->data[i].logit);
    }
}

#define DUMP(__cur_p) do { printf("%s:%d (%s)\n", __FILE__, __LINE__, __func__); dump((__cur_p)); printf("-\n"); } while(0)

struct sampler_tester {
    sampler_tester(size_t n_vocab) {
        cur.reserve(n_vocab);
        for (llama_token token_id = 0; token_id < (llama_token)n_vocab; token_id++) {
            const float logit = logf(token_id);
            cur.emplace_back(llama_token_data{token_id, logit, 0.0f});
        }

        cur_p = llama_token_data_array { cur.data(), cur.size(), -1, false };
    }

    sampler_tester(const std::vector<float> & probs, const std::vector<float> & probs_expected) : probs_expected(probs_expected) {
        cur.reserve(probs.size());
        for (llama_token token_id = 0; token_id < (llama_token)probs.size(); token_id++) {
            const float logit = logf(probs[token_id]);
            cur.emplace_back(llama_token_data{token_id, logit, probs[token_id]});
        }

        cur_p = llama_token_data_array { cur.data(), cur.size(), -1, false };
    }

    void apply(llama_sampler * sampler) {
        llama_sampler_apply(sampler, &cur_p);
        llama_sampler_free(sampler);
    }

    void check() {
        GGML_ASSERT(cur_p.size == probs_expected.size());
        for (size_t i = 0; i < cur_p.size; i++) {
            GGML_ASSERT(fabs(cur_p.data[i].p - probs_expected[i]) < 1e-5);
        }
    }

    llama_token_data_array cur_p;

private:
    const std::vector<float> probs_expected;

    std::vector<llama_token_data> cur;
};

static llama_token sample_dist(llama_sampler * sampler, const std::vector<float> & logits) {
    std::vector<llama_token_data> cur;
    for (llama_token token_id = 0; token_id < (llama_token) logits.size(); ++token_id) {
        cur.push_back({ token_id, logits[token_id], 0.0f });
    }

    llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
    llama_sampler_apply(sampler, &cur_p);
    GGML_ASSERT(cur_p.selected >= 0);
    GGML_ASSERT((size_t) cur_p.selected < cur_p.size);
    return cur_p.data[cur_p.selected].id;
}

static void test_dist_singleton_rng() {
    llama_sampler * singleton = llama_sampler_init_dist(4242);
    llama_sampler * control   = llama_sampler_init_dist(4242);

    sample_dist(singleton, { 0.0f });
    sample_dist(control,   { 0.0f, 0.0f });

    const std::vector<float> logits(256, 0.0f);
    for (int i = 0; i < 4; ++i) {
        GGML_ASSERT(sample_dist(singleton, logits) == sample_dist(control, logits));
    }

    llama_sampler_free(singleton);
    llama_sampler_free(control);
}

static void test_temp(const std::vector<float> & probs, const std::vector<float> & probs_expected, float temp) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_temp(temp));
    tester.apply(llama_sampler_init_dist(0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_temp_ext(const std::vector<float> & probs, const std::vector<float> & probs_expected, float temp, float delta, float exponent) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_temp_ext(temp, delta, exponent));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_top_k(const std::vector<float> & probs, const std::vector<float> & probs_expected, int k) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_top_k(k));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_top_p(const std::vector<float> & probs, const std::vector<float> & probs_expected, float p) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_top_p(p, 0));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_min_p(const std::vector<float> & probs, const std::vector<float> & probs_expected, float p) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_min_p(p, 0));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_xtc(const std::vector<float> & probs, const std::vector<float> & probs_expected, float p, float t) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_xtc(p, t, 0, 0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_typical(const std::vector<float> & probs, const std::vector<float> & probs_expected, float p) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_typical(p, 0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_penalties(
    const std::vector<float> & probs, const std::vector<llama_token> & last_tokens,
    const std::vector<float> & probs_expected, float repeat_penalty, float alpha_frequency, float alpha_presence
) {
    GGML_ASSERT(probs.size() == probs_expected.size());

    sampler_tester tester(probs, probs_expected);

    auto * sampler = llama_sampler_init_penalties((int32_t) probs.size(), (int32_t) last_tokens.size(), repeat_penalty, alpha_frequency, alpha_presence);

    for (size_t i = 0; i < last_tokens.size(); i++) {
        llama_sampler_accept(sampler, last_tokens[i]);
    }

    DUMP(&tester.cur_p);
    tester.apply(sampler);
    tester.apply(llama_sampler_init_dist(0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_dry(
    const std::vector<float> & probs, const std::vector<llama_token> & last_tokens,
    const std::vector<float> & expected_probs, float dry_multiplier, float dry_base,
    int dry_allowed_length, int dry_penalty_last_n,
    const std::vector<std::vector<llama_token>> & seq_breakers
) {
    GGML_ASSERT(probs.size() == expected_probs.size());

    sampler_tester tester(probs, expected_probs);

    auto * sampler = llama_sampler_init_dry_testing(dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n, seq_breakers);

    for (size_t i = 0; i < last_tokens.size(); i++) {
        llama_sampler_accept(sampler, last_tokens[i]);
    }

    DUMP(&tester.cur_p);
    tester.apply(sampler);
    tester.apply(llama_sampler_init_dist(0));
    DUMP(&tester.cur_p);
    tester.check();
}

static void test_top_n_sigma(const std::vector<float> & probs, const std::vector<float> & probs_expected, int n) {
    sampler_tester tester(probs, probs_expected);

    DUMP(&tester.cur_p);
    tester.apply(llama_sampler_init_top_n_sigma(n));
    tester.apply(llama_sampler_init_dist (0));
    DUMP(&tester.cur_p);

    tester.check();
}

static void test_sampler_queue(const size_t n_vocab, const std::string & samplers_sequence, const int top_k, const float top_p, const float min_p
) {
    sampler_tester tester(n_vocab);

          llama_token min_token_id = 0;
    const llama_token max_token_id = n_vocab - 1;

    for (auto s : samplers_sequence) {
        switch (s) {
            case 'k': tester.apply(llama_sampler_init_top_k(top_k)); break;
            case 'y': GGML_ABORT("typical test not implemented");
            case 'p': tester.apply(llama_sampler_init_top_p(top_p, 1)); break;
            case 'm': tester.apply(llama_sampler_init_min_p(min_p, 1)); break;
            case 't': GGML_ABORT("temperature test not implemented");
            default : GGML_ABORT("Unknown sampler");
        }

        tester.apply(llama_sampler_init_dist(0));

        auto & cur_p = tester.cur_p;

        const int size = cur_p.size;

        if (s == 'k') {
            const int expected_size = std::min(size, top_k);
            min_token_id = std::max(min_token_id, (llama_token)(n_vocab - top_k));

            GGML_ASSERT(size == expected_size);
            GGML_ASSERT(cur_p.data[0].id == max_token_id);
            GGML_ASSERT(cur_p.data[expected_size-1].id == min_token_id);
        } else if (s == 'p') {
            const int softmax_divisor = n_vocab * (n_vocab-1) / 2 - min_token_id * (min_token_id-1) / 2;
            const int softmax_numerator_target = ceilf(top_p * softmax_divisor);

                min_token_id  = n_vocab;
            int expected_size = 0;
            int cumsum        = 0;
            do { // do-while because always at least one token is sampled
                min_token_id--;
                expected_size++;

                cumsum += min_token_id;
            } while (cumsum < softmax_numerator_target);

            // token 0 has p == 0, need special consideration for cumsum because top_p immediately returns
            if (min_token_id == 1) {
                min_token_id--;
                expected_size += 1;
            }

            GGML_ASSERT(size == expected_size);
            GGML_ASSERT(!cur_p.sorted || cur_p.data[0].id == max_token_id);
            GGML_ASSERT(!cur_p.sorted || cur_p.data[expected_size-1].id == min_token_id);
        } else if (s == 'm') {
            int expected_size = ceilf((1.0f - min_p) * n_vocab);
            expected_size = std::max(expected_size, 1);
            expected_size = std::min(expected_size, size);

            min_token_id = floorf(min_p * n_vocab);
            min_token_id = std::max(min_token_id, 1);
            min_token_id = std::max(min_token_id, (llama_token)(n_vocab - size));
            min_token_id = std::min(min_token_id, (llama_token)(n_vocab - 1));

            GGML_ASSERT(size == expected_size);
            GGML_ASSERT(!cur_p.sorted || cur_p.data[0].id == max_token_id);
            GGML_ASSERT(!cur_p.sorted || cur_p.data[expected_size-1].id == min_token_id);
        } else {
            GGML_ABORT("fatal error");
        }
    }

    printf("Sampler queue %3s OK with n_vocab=%05zu top_k=%5d top_p=%f min_p=%f\n",
           samplers_sequence.c_str(), n_vocab, top_k, top_p, min_p);
}

static void bench(llama_sampler * cnstr, const char * cnstr_name, const std::vector<llama_token_data> & data, int n_iter) {
    std::vector<llama_token_data> cur(data.size());
    std::copy(data.begin(), data.end(), cur.begin());
    llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
    llama_sampler_apply(cnstr, &cur_p);
    llama_sampler_reset(cnstr);
    const int64_t t_start = ggml_time_us();
    for (int i = 0; i < n_iter; i++) {
        std::copy(data.begin(), data.end(), cur.begin());
        llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(cnstr, &cur_p);
        llama_sampler_reset(cnstr);
    }
    const int64_t t_end = ggml_time_us();
    llama_sampler_free(cnstr);
    printf("%-43s: %8.3f us/iter\n", cnstr_name, (t_end - t_start) / (float)n_iter);
}

#define BENCH(__cnstr, __data, __n_iter) bench((__cnstr), #__cnstr, (__data), (__n_iter))

static void test_perf() {
    const int n_vocab = 1 << 17;

    std::vector<llama_token_data> data;

    data.reserve(n_vocab);
    for (int i = 0; i < n_vocab; i++) {
        const float logit = 2.0f*((double)(rand())/RAND_MAX - 0.5);
        data.emplace_back(llama_token_data{i, logit, 0.0f});
    }

    BENCH(llama_sampler_init_top_k  (40),                     data, 32);
    BENCH(llama_sampler_init_top_p  (0.8f, 1),                data, 32);
    BENCH(llama_sampler_init_min_p  (0.2f, 1),                data, 32);
    BENCH(llama_sampler_init_typical(0.5f, 1),                data, 32);
    BENCH(llama_sampler_init_xtc    (1.0f, 0.1f, 1, 1),       data, 32);
}

static uint32_t test_f32_key(float x) {
    uint32_t y = 0;
    std::memcpy(&y, &x, sizeof(y));
    const uint32_t ax = y & 0x7FFFFFFFu;
    if (ax > 0x7F800000u) {
        return 0u;
    }
    if (ax == 0u) {
        return 0x80000000u;
    }
    return (y & 0x80000000u) ? ~y : (y | 0x80000000u);
}

static void test_sharded_sampler_analyze() {
    const int32_t n_vocab = 248320;
    auto cparams = llama_sampler_chain_default_params();

    // empty / null -> unsupported
    {
        auto info = llama_sampler_sharded_analyze(nullptr, n_vocab);
        GGML_ASSERT(!info.supported);

        llama_sampler * empty_chain = llama_sampler_chain_init(cparams);
        info = llama_sampler_sharded_analyze(empty_chain, n_vocab);
        GGML_ASSERT(!info.supported);
        llama_sampler_free(empty_chain);
    }

    // greedy alone -> greedy_only
    {
        llama_sampler * chain = llama_sampler_chain_init(cparams);
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        auto info = llama_sampler_sharded_analyze(chain, n_vocab);
        GGML_ASSERT(info.supported && info.greedy_only && info.top_k == 1 && info.prefix_end == 1);
        llama_sampler_free(chain);
    }

    // standard greedy chain with argmax-preserving prefix (top_k, top_p, min_p, temp_ext(0), greedy)
    {
        llama_sampler * chain = llama_sampler_chain_init(cparams);
        llama_sampler_chain_add(chain, llama_sampler_init_penalties(n_vocab, 64, 1.0f, 0.0f, 0.0f));
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(1));
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.95f, 1));
        llama_sampler_chain_add(chain, llama_sampler_init_min_p(0.05f, 1));
        llama_sampler_chain_add(chain, llama_sampler_init_temp_ext(0.0f, 0.0f, 1.0f));
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        auto info = llama_sampler_sharded_analyze(chain, n_vocab);
        GGML_ASSERT(info.supported && info.greedy_only && info.top_k == 1 && info.prefix_end == 6);
        llama_sampler_free(chain);
    }

    // exact top-k stochastic chain: prefix ends right after top-k, CPU runs tail with identical result
    {
        auto make_chain = [&]() {
            llama_sampler * chain = llama_sampler_chain_init(cparams);
            llama_sampler_chain_add(chain, llama_sampler_init_penalties(64, 64, 1.0f, 0.0f, 0.0f));
            llama_sampler_chain_add(chain, llama_sampler_init_top_k(8));
            llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.8f, 1));
            llama_sampler_chain_add(chain, llama_sampler_init_min_p(0.05f, 1));
            llama_sampler_chain_add(chain, llama_sampler_init_temp(0.7f));
            llama_sampler_chain_add(chain, llama_sampler_init_dist(42));
            return chain;
        };

        llama_sampler * full_chain    = make_chain();
        llama_sampler * sharded_chain = make_chain();

        auto info = llama_sampler_sharded_analyze(sharded_chain, 64);
        GGML_ASSERT(info.supported && !info.greedy_only && info.top_k == 8 && info.prefix_end == 2);
        llama_sampler_chain_init_sharded(sharded_chain, info.prefix_end);

        std::vector<float> logits(64);
        for (int i = 0; i < 64; ++i) {
            logits[i] = sinf(0.37f * i + 1.1f) * 3.0f;
        }

        // full CPU reference
        std::vector<llama_token_data> cur_orig(64);
        for (int i = 0; i < 64; ++i) {
            cur_orig[i] = { i, logits[i], 0.0f };
        }
        std::vector<llama_token_data> cur_full = cur_orig;
        llama_token_data_array arr_full = { cur_full.data(), cur_full.size(), -1, false };
        llama_sampler_apply(full_chain, &arr_full);

        // pre-merged top-8 fed to sharded tail
        std::vector<llama_token_data> cur_top = cur_orig;
        std::partial_sort(cur_top.begin(), cur_top.begin() + 8, cur_top.end(),
            [](const llama_token_data & a, const llama_token_data & b) {
                const uint32_t ka = test_f32_key(a.logit);
                const uint32_t kb = test_f32_key(b.logit);
                return ka != kb ? ka > kb : a.id < b.id;
            });
        cur_top.resize(8);
        llama_token_data_array arr_sharded = { cur_top.data(), cur_top.size(), -1, false };
        llama_sampler_apply(sharded_chain, &arr_sharded);

        GGML_ASSERT(arr_full.selected >= 0 && arr_sharded.selected >= 0);
        GGML_ASSERT(arr_full.data[arr_full.selected].id == arr_sharded.data[arr_sharded.selected].id);

        llama_sampler_free(full_chain);
        llama_sampler_free(sharded_chain);
    }

    // draft-only top-k chain
    {
        llama_sampler * chain = llama_sampler_chain_init(cparams);
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));
        auto info = llama_sampler_sharded_analyze(chain, n_vocab);
        GGML_ASSERT(info.supported && !info.greedy_only && info.top_k == 10 && info.prefix_end == 1);
        llama_sampler_free(chain);
    }

    // top_k > n_vocab clamps to n_vocab
    {
        llama_sampler * chain = llama_sampler_chain_init(cparams);
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(50));
        llama_sampler_chain_add(chain, llama_sampler_init_dist(1));
        auto info = llama_sampler_sharded_analyze(chain, 32);
        GGML_ASSERT(info.supported && !info.greedy_only && info.top_k == 32 && info.prefix_end == 1);
        llama_sampler_free(chain);
    }

    // fallback cases: top_k == 0, active penalties, active logit_bias, top_p before top_k, k > 2048
    {
        llama_sampler * c_topk0 = llama_sampler_chain_init(cparams);
        llama_sampler_chain_add(c_topk0, llama_sampler_init_top_k(0));
        llama_sampler_chain_add(c_topk0, llama_sampler_init_top_p(0.9f, 1));
        llama_sampler_chain_add(c_topk0, llama_sampler_init_dist(42));
        GGML_ASSERT(!llama_sampler_sharded_analyze(c_topk0, n_vocab).supported);
        llama_sampler_free(c_topk0);

        llama_sampler * c_pen = llama_sampler_chain_init(cparams);
        llama_sampler_chain_add(c_pen, llama_sampler_init_penalties(n_vocab, 64, 1.1f, 0.0f, 0.0f));
        llama_sampler_chain_add(c_pen, llama_sampler_init_top_k(20));
        llama_sampler_chain_add(c_pen, llama_sampler_init_dist(42));
        GGML_ASSERT(!llama_sampler_sharded_analyze(c_pen, n_vocab).supported);
        llama_sampler_free(c_pen);

        const llama_logit_bias lb = { 5, 1.0f };
        llama_sampler * c_bias = llama_sampler_chain_init(cparams);
        llama_sampler_chain_add(c_bias, llama_sampler_init_logit_bias(n_vocab, 1, &lb));
        llama_sampler_chain_add(c_bias, llama_sampler_init_greedy());
        GGML_ASSERT(!llama_sampler_sharded_analyze(c_bias, n_vocab).supported);
        llama_sampler_free(c_bias);

        llama_sampler * c_topp_first = llama_sampler_chain_init(cparams);
        llama_sampler_chain_add(c_topp_first, llama_sampler_init_top_p(0.9f, 1));
        llama_sampler_chain_add(c_topp_first, llama_sampler_init_top_k(20));
        llama_sampler_chain_add(c_topp_first, llama_sampler_init_dist(42));
        GGML_ASSERT(!llama_sampler_sharded_analyze(c_topp_first, n_vocab).supported);
        llama_sampler_free(c_topp_first);

        llama_sampler * c_bigk = llama_sampler_chain_init(cparams);
        llama_sampler_chain_add(c_bigk, llama_sampler_init_top_k(4096));
        llama_sampler_chain_add(c_bigk, llama_sampler_init_dist(42));
        GGML_ASSERT(!llama_sampler_sharded_analyze(c_bigk, n_vocab).supported);
        llama_sampler_free(c_bigk);

        llama_sampler * c_tinf = llama_sampler_chain_init(cparams);
        llama_sampler_chain_add(c_tinf, llama_sampler_init_temp(std::numeric_limits<float>::infinity()));
        llama_sampler_chain_add(c_tinf, llama_sampler_init_greedy());
        GGML_ASSERT(!llama_sampler_sharded_analyze(c_tinf, n_vocab).supported);
        llama_sampler_free(c_tinf);

        llama_sampler * c_tnan = llama_sampler_chain_init(cparams);
        llama_sampler_chain_add(c_tnan, llama_sampler_init_temp(std::numeric_limits<float>::quiet_NaN()));
        llama_sampler_chain_add(c_tnan, llama_sampler_init_greedy());
        GGML_ASSERT(!llama_sampler_sharded_analyze(c_tnan, n_vocab).supported);
        llama_sampler_free(c_tnan);

        llama_sampler * c_dyn = llama_sampler_chain_init(cparams);
        llama_sampler_chain_add(c_dyn, llama_sampler_init_temp_ext(0.0f, 0.5f, 1.0f));
        llama_sampler_chain_add(c_dyn, llama_sampler_init_greedy());
        GGML_ASSERT(!llama_sampler_sharded_analyze(c_dyn, n_vocab).supported);
        llama_sampler_free(c_dyn);
    }

    // reset_sharded restores full CPU execution after sharded init
    {
        llama_sampler * chain = llama_sampler_chain_init(cparams);
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(1));
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        auto info = llama_sampler_sharded_analyze(chain, 16);
        GGML_ASSERT(info.supported && info.greedy_only);
        llama_sampler_chain_init_sharded(chain, info.prefix_end);
        llama_sampler_chain_reset_sharded(chain);

        std::vector<llama_token_data> cur(16);
        for (int i = 0; i < 16; ++i) {
            cur[i] = { i, i == 11 ? 5.0f : (float) i * 0.1f, 0.0f };
        }
        llama_token_data_array arr = { cur.data(), cur.size(), -1, false };
        llama_sampler_apply(chain, &arr);
        GGML_ASSERT(arr.selected >= 0 && arr.data[arr.selected].id == 11);
        llama_sampler_free(chain);
    }
}

static void test_meta_sharded_top_k_case(
        const int64_t shard_ne[4],
        int64_t       n_vocab_unpad,
        int64_t       n_rows,
        int32_t       k_req,
        const std::vector<float> & host_logits) {
    struct split_ud {
        int64_t ne[4];
    } ud = {{ shard_ne[0], shard_ne[1], shard_ne[2], shard_ne[3] }};

    const int64_t v_pad = shard_ne[0] + shard_ne[1] + shard_ne[2] + shard_ne[3];
    GGML_ASSERT(n_vocab_unpad > 0 && n_vocab_unpad <= v_pad);
    GGML_ASSERT((int64_t) host_logits.size() == v_pad * n_rows);

    ggml_backend_dev_t cpu_dev = ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0);
    GGML_ASSERT(cpu_dev != nullptr);
    ggml_backend_dev_t devs[4] = { cpu_dev, cpu_dev, cpu_dev, cpu_dev };

    auto get_ss = [](const ggml_tensor * t, void * user) -> ggml_backend_meta_split_state {
        const auto * u = (const split_ud *) user;
        if (std::strcmp(t->name, "logits_in") == 0) {
            ggml_backend_meta_split_state ss = { GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1 };
            for (int j = 0; j < 4; ++j) {
                ss.ne[j] = u->ne[j];
            }
            return ss;
        }
        return { GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1 };
    };

    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devs, 4, get_ss, &ud);
    ggml_backend_t meta_backend = ggml_backend_dev_init(meta_dev, nullptr);
    ggml_backend_buffer_type_t meta_buft = ggml_backend_dev_buffer_type(meta_dev);

    struct ggml_init_params inp_params = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_inp = ggml_init(inp_params);
    ggml_tensor * logits_in = ggml_new_tensor_2d(ctx_inp, GGML_TYPE_F32, v_pad, n_rows);
    ggml_set_name(logits_in, "logits_in");
    ggml_backend_buffer_t inp_buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_inp, meta_buft);
    ggml_backend_tensor_set(logits_in, host_logits.data(), 0, host_logits.size() * sizeof(float));

    struct ggml_init_params g_params = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_g = ggml_init(g_params);
    ggml_cgraph * gf = ggml_new_graph(ctx_g);

    ggml_tensor * logits = logits_in;
    if (n_vocab_unpad < v_pad) {
        ggml_tensor * view = ggml_view_2d(ctx_g, logits, n_vocab_unpad, n_rows, logits->nb[1], 0);
        ggml_backend_meta_view_set_prefix_split(view);
        logits = ggml_cont(ctx_g, view);
    }

    int64_t rem = n_vocab_unpad;
    int64_t k_total = 0;
    for (int j = 0; j < 4; ++j) {
        const int64_t v_j = std::min(shard_ne[j], rem);
        rem -= v_j;
        k_total += std::min<int64_t>(k_req, v_j);
    }
    GGML_ASSERT(rem == 0 && k_total > 0);

    ggml_tensor * t_idx = ggml_top_k(ctx_g, logits, (int) k_total);
    t_idx->op_params[0] = k_req;
    ggml_tensor * logits_3d = ggml_reshape_3d(ctx_g, logits, 1, n_vocab_unpad, n_rows);
    ggml_tensor * t_val = ggml_get_rows(ctx_g, logits_3d, t_idx);

    ggml_build_forward_expand(gf, t_idx);
    ggml_build_forward_expand(gf, t_val);

    ggml_gallocr_t allocr = ggml_gallocr_new(meta_buft);
    GGML_ASSERT(ggml_gallocr_alloc_graph(allocr, gf));
    GGML_ASSERT(ggml_backend_graph_compute(meta_backend, gf) == GGML_STATUS_SUCCESS);

    ggml_backend_meta_split_state ss_logits = {};
    ggml_backend_meta_split_state ss_idx = {};
    size_t n_devs = 0;
    GGML_ASSERT(ggml_backend_meta_tensor_split_info(logits, &ss_logits, &n_devs) && n_devs == 4);
    GGML_ASSERT(ggml_backend_meta_tensor_split_info(t_idx,  &ss_idx,    &n_devs) && n_devs == 4);

    size_t  elem_off[4] = {};
    size_t  byte_off_idx[4] = {};
    size_t  byte_off_val[4] = {};
    int64_t v_off[4] = {};
    size_t  total_elems = 0;
    int64_t v_cur = 0;
    for (int j = 0; j < 4; ++j) {
        v_off[j] = v_cur;
        v_cur += ss_logits.ne[j];
        elem_off[j] = total_elems;
        byte_off_idx[j] = total_elems * sizeof(int32_t);
        byte_off_val[j] = total_elems * sizeof(float);
        total_elems += (size_t) ss_idx.ne[j] * (size_t) n_rows;
    }
    GGML_ASSERT(v_cur == n_vocab_unpad);

    std::vector<int32_t> idx_buf(total_elems, -1);
    std::vector<float>   val_buf(total_elems, 0.0f);
    ggml_backend_meta_get_tensor_pair_shards(
        meta_backend, t_idx, idx_buf.data(), byte_off_idx, t_val, val_buf.data(), byte_off_val);

    struct cand {
        int32_t  id;
        float    val;
        uint32_t key;
    };

    const size_t k_exp = (size_t) std::min<int64_t>(k_req, n_vocab_unpad);
    for (int64_t r = 0; r < n_rows; ++r) {
        std::vector<cand> merged;
        for (int j = 0; j < 4; ++j) {
            const int64_t k_j = ss_idx.ne[j];
            for (int64_t c = 0; c < k_j; ++c) {
                const int32_t lid = idx_buf[elem_off[j] + (size_t) r * (size_t) k_j + (size_t) c];
                GGML_ASSERT(lid >= 0 && lid < ss_logits.ne[j]);
                const float v = val_buf[elem_off[j] + (size_t) r * (size_t) k_j + (size_t) c];
                merged.push_back({ (int32_t) (v_off[j] + lid), v, test_f32_key(v) });
            }
        }
        std::partial_sort(merged.begin(), merged.begin() + k_exp, merged.end(),
            [](const cand & a, const cand & b) {
                return a.key != b.key ? a.key > b.key : a.id < b.id;
            });

        std::vector<cand> oracle;
        oracle.reserve((size_t) n_vocab_unpad);
        for (int64_t v = 0; v < n_vocab_unpad; ++v) {
            const float x = host_logits[(size_t) r * (size_t) v_pad + (size_t) v];
            oracle.push_back({ (int32_t) v, x, test_f32_key(x) });
        }
        std::partial_sort(oracle.begin(), oracle.begin() + k_exp, oracle.end(),
            [](const cand & a, const cand & b) {
                return a.key != b.key ? a.key > b.key : a.id < b.id;
            });

        for (size_t c = 0; c < k_exp; ++c) {
            GGML_ASSERT(merged[c].id == oracle[c].id);
            GGML_ASSERT(merged[c].key == oracle[c].key);
        }
    }

    ggml_gallocr_free(allocr);
    ggml_free(ctx_g);
    ggml_backend_buffer_free(inp_buf);
    ggml_free(ctx_inp);
    ggml_backend_free(meta_backend);
}

static void test_meta_sharded_top_k_and_unpad() {
    // 1. Uneven shards with V_j < K, multi-row M=4, cross-shard ties, -0/+0, -INF, NaN
    {
        const int64_t shards[4] = { 7, 3, 19, 5 }; // total 34
        const int64_t V = 34;
        const int64_t M = 4;
        std::vector<float> logits(V * M, 0.0f);

        // row 0: distinct values
        for (int64_t v = 0; v < V; ++v) {
            logits[0 * V + v] = sinf(0.91f * v + 0.3f) * 5.0f;
        }
        // row 1: cross-shard ties at max (global ids 2, 8, 12, 31 all equal 7.5f)
        for (int64_t v = 0; v < V; ++v) {
            logits[1 * V + v] = -1.0f;
        }
        logits[1 * V + 2]  = 7.5f;
        logits[1 * V + 8]  = 7.5f;
        logits[1 * V + 12] = 7.5f;
        logits[1 * V + 31] = 7.5f;
        // row 2: IEEE-754 edge values (-0.0f vs +0.0f, -INF, +INF, NaN)
        for (int64_t v = 0; v < V; ++v) {
            logits[2 * V + v] = std::numeric_limits<float>::quiet_NaN();
        }
        logits[2 * V + 3]  = -0.0f;
        logits[2 * V + 9]  = +0.0f;
        logits[2 * V + 15] = -std::numeric_limits<float>::infinity();
        logits[2 * V + 29] = +0.0f;
        // row 3: all NaN -> deterministic lowest global IDs
        for (int64_t v = 0; v < V; ++v) {
            logits[3 * V + v] = std::numeric_limits<float>::quiet_NaN();
        }

        test_meta_sharded_top_k_case(shards, V, M, 1,  logits);
        test_meta_sharded_top_k_case(shards, V, M, 10, logits);
    }

    // 2. Prefix unpadding: Inkling-like non-divisible (400 -> 317), single-element last shard (400 -> 301),
    //    divisible-by-4 (400 -> 300), and extreme trim leaving trailing shards empty (400 -> 150) with +1e9 poison
    {
        const int64_t shards[4] = { 100, 100, 100, 100 };
        const int64_t v_pad = 400;
        const int64_t unpad_sizes[4] = { 317, 301, 300, 150 };
        const int64_t row_counts[2]  = { 1, 3 };

        for (int64_t M : row_counts) {
            for (int64_t v_unpad : unpad_sizes) {
                std::vector<float> logits(v_pad * M, 0.0f);
                for (int64_t r = 0; r < M; ++r) {
                    for (int64_t v = 0; v < v_unpad; ++v) {
                        logits[r * v_pad + v] = cosf(0.13f * (v + 7 * r)) * 4.0f;
                    }
                    for (int64_t v = v_unpad; v < v_pad; ++v) {
                        logits[r * v_pad + v] = 1.0e9f; // poison that must never appear
                    }
                }
                test_meta_sharded_top_k_case(shards, v_unpad, M, 1,  logits);
                test_meta_sharded_top_k_case(shards, v_unpad, M, 12, logits);
            }
        }
    }

    // 3. Larger uneven shards (> 128) with V_j < K on multiple ranks
    {
        const int64_t shards[4] = { 200, 150, 140, 130 };
        const int64_t V = 620;
        const int64_t M = 2;
        std::vector<float> logits(V * M, 0.0f);
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t v = 0; v < V; ++v) {
                logits[r * V + v] = sinf(0.23f * (v + 13 * r)) * 6.0f;
            }
        }
        test_meta_sharded_top_k_case(shards, V, M, 1,   logits);
        test_meta_sharded_top_k_case(shards, V, M, 180, logits);
    }
}

int main(void) {
    ggml_time_init();

    test_dist_singleton_rng();

    test_temp({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 1.0f);
    test_temp({0.1f, 0.2f, 0.3f, 0.4f}, {0.0f, 0.0f, 0.0f, 1.0f}, 0.0f);

    test_temp_ext({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 1.0f, 0.0f, 1.0f);
    test_temp_ext({0.1f, 0.2f, 0.3f, 0.4f}, {0.0f, 0.0f, 0.0f, 1.0f}, 0.0f, 0.0f, 1.0f);

    test_top_k({0.1f, 0.2f, 0.3f, 0.4f}, {1.0f}, 1);
    test_top_k({0.1f, 0.2f, 0.3f, 0.4f}, {0.44444f, 0.33333f, 0.22222f}, 3);
    test_top_k({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f, 0.3f, 0.2f, 0.1f}, 4);
    test_top_k({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 0);

    test_top_p({0.1f, 0.2f, 0.3f, 0.4f}, {1.0f}, 0);
    test_top_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.571429f, 0.428571f}, 0.7f);
    test_top_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.44444f, 0.33333f, 0.22222f}, 0.8f);
    test_top_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 1.0f);

    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f/1.0f, 0.2f/1.0f, 0.3f/1.0f, 0.4f/1.0f}, 0.00f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f/1.0f, 0.2f/1.0f, 0.3f/1.0f, 0.4f/1.0f}, 0.24f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.2f/0.9f, 0.3f/0.9f, 0.4f/0.9f},            0.26f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.2f/0.9f, 0.3f/0.9f, 0.4f/0.9f},            0.49f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.3f/0.7f, 0.4f/0.7f},                       0.51f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.3f/0.7f, 0.4f/0.7f},                       0.74f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f/0.4f},                                  0.76f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f/0.4f},                                  1.00f);
    test_min_p({0.1f, 0.2f, 0.3f, 0.4f}, {0.4f/0.4f},                                  1.05f);

    printf("XTC should:\n");
    test_xtc({0.4f, 0.3f, 0.2f, 0.1f},   {0.1f},                                0.99f, 0.09f);
    test_xtc({0.4f, 0.3f, 0.2f, 0.1f},   {0.2f, 0.1f},                          0.99f, 0.19f);
    test_xtc({0.4f, 0.3f, 0.2f, 0.1f},   {0.3f, 0.2f, 0.1f},                    0.99f, 0.29f);

    printf("XTC should not:\n");
    test_xtc({0.4f, 0.3f, 0.2f, 0.1f},   {0.4f, 0.3f, 0.2f, 0.1f},              0.99f, 0.39f);

    test_typical({0.97f, 0.01f, 0.01f, 0.01f}, {0.97f},            0.5f);
    test_typical({0.4f, 0.2f, 0.2f, 0.2f},     {0.2f, 0.2f, 0.2f}, 0.5f);

    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0}, {0, 0.25f, 0.25f, 0.25f, 0.25f},   50.0f, 0.0f, 0.0f);
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2}, {0, 0, 0, 0.5f, 0.5f},       50.0f, 0.0f, 0.0f);
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 0, 0}, {0, 0, 0, 0.5f, 0.5f}, 50.0f, 0.0f, 0.0f);

    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0},             {0.000011f, 0.249997f, 0.249997f, 0.249997f, 0.249997f}, 1.0f, 5.0f, 5.0f);
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2},       {0.000023f, 0.000023f, 0.000023f, 0.499966f, 0.499966f}, 1.0f, 5.0f, 5.0f);
    test_penalties({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 0, 0}, {0.000000f, 0.000023f, 0.000023f, 0.499977f, 0.499977f}, 1.0f, 5.0f, 5.0f);


    test_dry({0.25f, 0.25f, 0.25f, 0.25f}, {0, 1}, {0.25f, 0.25f, 0.25f, 0.25f}, 1.0f, 1.1f, 2, 4, {});
    test_dry({0.25f, 0.25f, 0.25f, 0.25f}, {0, 1, 2, 0, 1}, {0.296923f, 0.296923f, 0.109232f, 0.296923f}, 1.0f, 1.1f, 2, 5, {});
    test_dry({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 3, 4, 0, 1}, {0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, 1.0f, 1.1f, 2, 6, {{3}});
    test_dry({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 0, 1}, {0.241818f, 0.241818f, 0.032727f, 0.241818f, 0.241818f}, 2.0f, 1.1f, 2, 5, {});
    test_dry({0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {0, 1, 2, 3, 4, 0, 1}, {0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, 1.0f, 1.1f, 4, 7, {});

    test_top_n_sigma({0.1f, 0.2f, 0.3f, 0.4f}, {0.0f, 0.0f, 0.428571f, 0.571429f}, 1.00f);
    test_top_n_sigma({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 0.00f); // top_n_sigma == 0 now represents a no-op rather than greedy decoding as of PR#13345
    test_top_n_sigma({0.1f, 0.2f, 0.3f, 0.4f}, {0.1f, 0.2f, 0.3f, 0.4f}, 3.00f);

    test_sampler_queue(10000, "k", 10000, 1.0f, 1.0f);
    test_sampler_queue(10000, "k",     1, 1.0f, 1.0f);
    test_sampler_queue(10000, "p", 10000, 1.0f, 1.0f);
    test_sampler_queue(10000, "p", 10000, 0.0f, 1.0f);
    test_sampler_queue(10000, "m", 10000, 1.0f, 1.0f);
    test_sampler_queue(10000, "m", 10000, 1.0f, 1e-12);

    test_sampler_queue(10000, "k",   100, 1.0000f, 1.0f);
    test_sampler_queue(10000, "p", 10000, 0.0003f, 1.0f);
    test_sampler_queue(10000, "p", 10000, 0.8000f, 1.0f);
    test_sampler_queue(10000, "m", 10000, 1.0000f, 9997.9f/9999.0f);
    test_sampler_queue(10000, "m", 10000, 1.0000f, 0.1f);

    test_sampler_queue(10000, "kp", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "km", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "pk", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "pm", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "mk", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "mp", 100, 0.8f, 9997.9f/9999.0f);
    test_sampler_queue(10000, "mp", 100, 0.8f, 0.1f);

    test_sampler_queue(10000, "kpm", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "kmp", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "pkm", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "pmk", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "mkp", 100, 0.8f, 0.1f);
    test_sampler_queue(10000, "mpk", 100, 0.8f, 0.1f);

    test_sharded_sampler_analyze();
    test_meta_sharded_top_k_and_unpad();

    printf("OK\n");

    test_perf();

    return 0;
}
