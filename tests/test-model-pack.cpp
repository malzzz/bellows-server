#include "common.h"
#include "speculative.h"
#include "../src/llama-model.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static constexpr int64_t MiB = 1024 * 1024;

#define REQUIRE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

static void check_contiguous(const std::vector<size_t> & assign, size_t n_dev) {
    for (size_t i = 0; i < assign.size(); ++i) {
        REQUIRE(assign[i] < n_dev);
        if (i > 0) {
            REQUIRE(assign[i] >= assign[i - 1]);
        }
    }
}

static void test_whole_layer_uneven_free() {
    // 3 heavy layers + tiny output slot across 4 dies where die 3 only fits output
    const std::vector<int64_t> items = { 2465 * MiB, 2465 * MiB, 2465 * MiB, 206 * MiB };
    {
        const std::vector<int64_t> free = { 2750 * MiB, 2750 * MiB, 2750 * MiB, 600 * MiB };
        std::vector<size_t> dev;
        const int64_t mg = llama_pack_contiguous_by_free_vram(items, free, dev);
        check_contiguous(dev, free.size());
        REQUIRE(dev == (std::vector<size_t>{ 0, 1, 2, 3 }));
        REQUIRE(mg == 285 * MiB);
    }
    {
        // When die 2 has more headroom than die 3, packing output on die 2 yields a higher min margin
        const std::vector<int64_t> free = { 3200 * MiB, 3200 * MiB, 3200 * MiB, 600 * MiB };
        std::vector<size_t> dev;
        const int64_t mg = llama_pack_contiguous_by_free_vram(items, free, dev);
        check_contiguous(dev, free.size());
        REQUIRE(dev == (std::vector<size_t>{ 0, 1, 2, 2 }));
        REQUIRE(mg == 529 * MiB);
    }
    std::printf("test_whole_layer_uneven_free: OK\n");
}

static void test_skip_full_device() {
    // Device 0 cannot fit any layer; packer skips device 0 and puts whole layers on 1..3
    const std::vector<int64_t> items = { 2465 * MiB, 2465 * MiB, 2465 * MiB, 206 * MiB };
    const std::vector<int64_t> free  = {  500 * MiB, 3500 * MiB, 3500 * MiB, 3500 * MiB };
    std::vector<size_t> dev;
    const int64_t mg = llama_pack_contiguous_by_free_vram(items, free, dev);
    check_contiguous(dev, free.size());
    REQUIRE(dev == (std::vector<size_t>{ 1, 2, 3, 3 }));
    REQUIRE(mg == 500 * MiB);
    std::printf("test_skip_full_device: OK (min_margin=%.1f MiB)\n", (double) mg / MiB);
}

static void test_dspark_4die_grouped_stages() {
    // Actual remaining VRAM on 4x Vega II Duo after DeepSeek-V4.1 loads
    const std::vector<int64_t> free = { 2477 * MiB, 4591 * MiB, 1898 * MiB, 2277 * MiB };
    // Grouped stages: [attn, gate+up, down+shexp] x 3 + output
    const std::vector<int64_t> items = {
        135 * MiB, 1530 * MiB, 801 * MiB,
        135 * MiB, 1530 * MiB, 801 * MiB,
        135 * MiB, 1530 * MiB, 801 * MiB,
        206 * MiB,
    };
    std::vector<size_t> dev;
    const int64_t mg = llama_pack_contiguous_by_free_vram(items, free, dev);
    check_contiguous(dev, free.size());
    REQUIRE(mg == 368 * MiB);
    // blk.0 attn+gu on 0, blk.0 down + blk.1 whole + blk.2 attn on 1, blk.2 gu on 2, blk.2 down + output on 3
    REQUIRE(dev == (std::vector<size_t>{ 0, 0, 1, 1, 1, 1, 1, 2, 3, 3 }));
    std::printf("test_dspark_4die_grouped_stages: OK (min_margin=%.1f MiB)\n", (double) mg / MiB);
}

static void test_dspark_4die_split_stages() {
    // Tighter die 2 (1700 MiB free) where grouped gate+up (1530 MiB) falls below 256 MiB headroom
    const std::vector<int64_t> free = { 2477 * MiB, 4591 * MiB, 1700 * MiB, 2277 * MiB };
    // Split stages: [attn, gate, up, down+shexp] x 3 + output
    const std::vector<int64_t> items = {
        135 * MiB, 765 * MiB, 765 * MiB, 801 * MiB,
        135 * MiB, 765 * MiB, 765 * MiB, 801 * MiB,
        135 * MiB, 765 * MiB, 765 * MiB, 801 * MiB,
        206 * MiB,
    };
    std::vector<size_t> dev;
    const int64_t mg = llama_pack_contiguous_by_free_vram(items, free, dev);
    check_contiguous(dev, free.size());
    REQUIRE(mg == 505 * MiB);
    REQUIRE(dev.back() == 3);
    std::printf("test_dspark_4die_split_stages: OK (min_margin=%.1f MiB)\n", (double) mg / MiB);
}

static void test_edge_cases() {
    std::vector<size_t> dev;
    // Empty items
    REQUIRE(llama_pack_contiguous_by_free_vram({}, { 100 * MiB, 200 * MiB }, dev) == 100 * MiB);
    REQUIRE(dev.empty());
    // Single device
    REQUIRE(llama_pack_contiguous_by_free_vram({ 50 * MiB, 70 * MiB }, { 200 * MiB }, dev) == 80 * MiB);
    REQUIRE(dev == (std::vector<size_t>{ 0, 0 }));
    // Insufficient total VRAM (gracefully returns negative min margin without crashing)
    const int64_t neg = llama_pack_contiguous_by_free_vram({ 1000 * MiB, 1000 * MiB }, { 500 * MiB, 500 * MiB }, dev);
    REQUIRE(neg == -500 * MiB);
    REQUIRE(dev == (std::vector<size_t>{ 0, 1 }));
    std::printf("test_edge_cases: OK\n");
}

static void test_draft_tensor_split_cleared() {
    common_params base;
    base.tensor_split[0] = 11.0f;
    base.tensor_split[1] = 10.0f;
    base.tensor_split[2] = 10.0f;
    base.tensor_split[3] = 10.0f;
    base.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
    base.speculative.draft.mparams.path = "draft.gguf";

    common_params dft = common_base_params_to_speculative(base);
    for (int i = 0; i < 4; ++i) {
        REQUIRE(dft.tensor_split[i] == 0.0f);
    }

    // Without a separate draft model (e.g. MTP sharing target weights), tensor_split stays intact
    common_params mtp_base;
    mtp_base.tensor_split[0] = 11.0f;
    mtp_base.tensor_split[1] = 10.0f;
    mtp_base.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    common_params mtp = common_base_params_to_speculative(mtp_base);
    REQUIRE(mtp.tensor_split[0] == 11.0f);
    REQUIRE(mtp.tensor_split[1] == 10.0f);

    std::printf("test_draft_tensor_split_cleared: OK\n");
}

static void test_minimize_used_devices_on_tie() {
    // When skipping a tight die caps min_margin, tie-break by using fewer GPUs instead of adding extra splits
    {
        const std::vector<int64_t> items = { 500 * MiB, 500 * MiB, 500 * MiB, 100 * MiB };
        const std::vector<int64_t> free  = { 200 * MiB, 10000 * MiB, 10000 * MiB, 10000 * MiB };
        std::vector<size_t> dev;
        const int64_t mg = llama_pack_contiguous_by_free_vram(items, free, dev);
        check_contiguous(dev, free.size());
        REQUIRE(mg == 200 * MiB);
        REQUIRE(dev[0] >= 1);
        for (size_t d : dev) {
            REQUIRE(d == dev[0]);
        }
    }
    // When both min_margin and device count tie, prefer the roomier GPU
    {
        const std::vector<int64_t> items = { 700 * MiB, 100 * MiB };
        const std::vector<int64_t> free  = { 200 * MiB, 1000 * MiB, 10000 * MiB, 10000 * MiB };
        std::vector<size_t> dev;
        const int64_t mg = llama_pack_contiguous_by_free_vram(items, free, dev);
        check_contiguous(dev, free.size());
        REQUIRE(mg == 200 * MiB);
        REQUIRE(dev[0] >= 2);
        REQUIRE(dev[1] == dev[0]);
    }
    std::printf("test_minimize_used_devices_on_tie: OK\n");
}

static void test_block_draft_ubatch_cap() {
    // DSpark with np=1, n_max=5: target ubatch 256 caps down to 16 by default
    {
        common_params base;
        base.n_ubatch   = 256;
        base.n_parallel = 1;
        base.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
        base.speculative.draft.mparams.path = "dspark.gguf";
        base.speculative.draft.n_max = 5;

        const common_params dft = common_base_params_to_speculative(base);
        REQUIRE(dft.n_ubatch == 16);
    }
    // DSpark with np=4, n_max=5: caps to 4 * (5 + 1) = 24
    {
        common_params base;
        base.n_ubatch   = 256;
        base.n_parallel = 4;
        base.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
        base.speculative.draft.mparams.path = "dspark.gguf";
        base.speculative.draft.n_max = 5;

        const common_params dft = common_base_params_to_speculative(base);
        REQUIRE(dft.n_ubatch == 24);
    }
    // LiliCorr submits full block_size (16) even when n_max < 15: np=2 caps to 32
    {
        common_params base;
        base.n_ubatch   = 256;
        base.n_parallel = 2;
        base.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR };
        base.speculative.draft.mparams.path = "lilicorr.gguf";
        base.speculative.draft.n_max = 4;

        const common_params dft = common_base_params_to_speculative(base);
        REQUIRE(dft.n_ubatch == 32);
    }
    // Explicit --spec-draft-n-ubatch is always honored
    {
        common_params base;
        base.n_ubatch   = 256;
        base.n_parallel = 1;
        base.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
        base.speculative.draft.mparams.path = "dspark.gguf";
        base.speculative.draft.n_max    = 5;
        base.speculative.draft.n_ubatch = 64;

        const common_params dft = common_base_params_to_speculative(base);
        REQUIRE(dft.n_ubatch == 64);
    }
    // Non-block AR draft inherits target ubatch unchanged
    {
        common_params base;
        base.n_ubatch   = 256;
        base.n_parallel = 1;
        base.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE };
        base.speculative.draft.mparams.path = "ar-draft.gguf";

        const common_params dft = common_base_params_to_speculative(base);
        REQUIRE(dft.n_ubatch == 256);
    }
    std::printf("test_block_draft_ubatch_cap: OK\n");
}

int main() {
    test_whole_layer_uneven_free();
    test_skip_full_device();
    test_dspark_4die_grouped_stages();
    test_dspark_4die_split_stages();
    test_edge_cases();
    test_draft_tensor_split_cleared();
    test_minimize_used_devices_on_tie();
    test_block_draft_ubatch_cap();
    std::printf("ALL test-model-pack tests PASSED\n");
    return 0;
}
