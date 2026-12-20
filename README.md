# bellows-server

Standalone CLI and HTTP inference server fork of [llama.cpp](https://github.com/ggml-org/llama.cpp), integrating [ToshLLM](https://github.com/engeldlgado/toshllm) patches and custom AMD Radeon Pro Vega II Duo (`gfx906`, Metal wave64) single-die and 4-die tensor-parallel optimizations for Intel Mac Pro (`MacPro7,1`).

## Highlights

- **AMD `gfx906` Wave64 Metal Kernels:** Dedicated wave64 decode/verify (`mul_mv` / `mul_mv_ext`) and tiled prefill kernels for `Q4_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `NVFP4` (branchless `e2m1_pk2`), and `BF16`; deterministic `O(T)` MoE scatter/blockmap with Tier-1 `FM=4` streaming, `TM=16` narrow tiles, and cross-projection map caching; fast wave64 Flash Attention with GQA-shared and multi-token packed decode/verify (`fa_dec_w64`), adaptive wave-quantized split-KV (up to 128 splits), wave-uniform mask skipping, and native indexed relative-position bias (`bias_idxs`); Gated Delta Net (fused `rs_replay` and chunk-64 WY prefill); and QSA lightning indexer with exact below-bound selection reuse.
- **4-Die Vega II Duo Tensor Parallelism (`TP4`):** Topology-aware hierarchical collectives across bridged Infinity Fabric pairs + PCIe 3.0 x16, F16 peer partials, auto-F16 one-shot reductions, fused peer publish, deferred wait overlap, and sharded TP4 top-k/argmax sampling.
- **Speculative Decoding:** Optimized Qwen4 MTP (`mtp_kv_only`, layer-39 `last_kv_only` / `crop_last_attn`, `fused_dsv4_hc_pre`) and Inkling2 DSpark (anchor cropping, greedy/sampled dead-work elimination, post-topK softcap, deferred `f_rnn` readback).
- **Dynamic MoE:** Includes `tosh-moe` dynamic expert placement and hostcache support (`-DTOSH_ENABLE_DYNAMIC_MOE=ON`).

## Benchmarks

Measured on Intel Mac Pro (`MacPro7,1`), 16-core Xeon W, 176 GiB RAM, dual AMD Radeon Pro Vega II Duo (4x `gfx906` dies, 32 GiB HBM2 each = 128 GiB total), macOS Metal wave64 (`-ngl 99 -fa 1`).

### Single-Die and 4-Die TP4 vs. `tosh-v0.89.0` Baseline

| Model & Configuration | Metric | `tosh-v0.89.0` | `bellows-server` | Speedup |
|---|---|---:|---:|---:|
| `Inkling-2-Mini-UD-Q8_K_XL` (1-die, `d0`) | `pp512` | `56.3 t/s` | **`747.7 t/s`** | **13.3x** |
| `Inkling-2-Mini-UD-Q8_K_XL` (1-die, `d0`) | `tg` (AR) | `8.68 t/s` | **`46.6 t/s`** | **5.4x** |
| `Inkling-2-Mini-UD-Q8_K_XL` (1-die, `d0`) | `tg` (DSpark) | `0%` acc | **`51 - 55 t/s`** | **~6x vs. baseline AR** |
| `Inkling-2-Mini-IQ4_NL` (1-die, `d0`) | `pp512` | `472.2 t/s` | **`621.7 t/s`** | **1.32x (+31.7%)** |
| `Inkling-2-Mini-IQ4_NL` (1-die, `d0`) | `tg` (AR) | `29.25 t/s` | **`52.8 t/s`** | **1.81x (+80.6%)** |
| `Inkling-2-Mini-IQ4_NL` (2-die `-sm layer`) | `tg` (AR) | `6.17 t/s` | **`42.9 t/s`** | **6.9x** |
| `Qwen4-35B-A3B` `Q4_K_M` (1-die, `d0`) | `pp512` | `~633 t/s` | **`913 t/s`** | **1.44x (+44%)** |
| `Qwen4-35B-A3B` `Q4_K_M` (1-die, `d0`) | `tg` (AR) | `45.6 t/s` | **`79.3 t/s`** | **1.74x (+73.8%)** |
| `Qwen4-35B-A3B` `Q4_K_M` (4-die `-sm tensor`) | `pp512` / `pp2048` | `648.0 t/s` | **`1,115.7` / `1,343 t/s`** | **1.72x (+72.2%)** |
| `Qwen4-35B-A3B` `Q4_K_M` (4-die `-sm tensor`) | `tg` (AR / MTP) | `46.2 t/s` | **`49.7` / `54.8 t/s`** | **+7.6% / +18.6%** |

### DeepSeek-V4.1-Flash (`748B` `UD-IQ1_S`, 4-Die Vega II Duo)

Measured on 4x Vega II Duo (`GGML_METAL_DEVICES=4 -ngl 99 -fa 1 -b 512 -ub 256`) with wave64 `v2` `IQ1_S`/`IQ2_XXS` `MUL_MAT_ID`, wave64 `Q5_K` `mul_mv`/`mul_mv_ext`, `FA` `wg32` head-count gate, fused `DSV4_HC_MIX`, automatic multi-die DSpark stage packing, and block-draft ubatch capping (zero manual `-otd` or `--spec-draft-n-ubatch` flags, zero VRAM spill):

| Configuration | Initial (`9950c94a8`) | Post-HC (`79a5835d1`) | After P0+P1+P2 | Total Gain |
|---|---:|---:|---:|---:|
| `-sm layer` `llama-bench` `pp512` (`d=0`, 3 reps) | `88.74 t/s` | `107.27 t/s` | **`123.97 +/- 1.25 t/s`** | **+39.7%** |
| `-sm layer` `llama-bench` `tg128` (`d=0`, 3 reps) | `9.69 t/s` | `18.47 t/s` | **`26.41 +/- 0.11 t/s`** | **2.73x (+172.5%)** |
| `-sm layer` live `tg64` (`d=4096`, `llama-bench -p 0`) | -- | `14.26 t/s` | **`24.97 t/s`** | **+75.1%** vs `79a5835d1` |
| `-sm layer` 200-tok LRU cache AR (`--temp 0`) | `9.75 t/s` | `18.42 t/s` | **`26.53 t/s`** | **2.72x (+172.1%)** |
| `-sm tensor -ub 64 -c 8192` 64-tok LRU cache AR (`--temp 0`) | broken (`8.29 t/s`) | `23.04 t/s` | **`30.81 t/s`** | **+33.7%** vs `79a5835d1` |
| `-sm layer` + all-GPU DSpark (`n_max=4`, auto-packed, no `-otd`/`-ubd`) | `11.94 t/s`* | `18.64 t/s`* | **`32.99 t/s`** (`88.55%` acc) | **2.76x (+176.3%)** |
| `-sm layer` + all-GPU DSpark (`n_max=5`, auto-packed, no `-otd`/`-ubd`) | `11.94 t/s`* | `18.64 t/s`* | **`34.73 t/s`** (`88.41%` acc) | **2.91x (+190.9%)** |

*\*Initial and `79a5835d1` DSpark runs required `-cmoed` CPU-offload; all-GPU without manual `-otd`/`--spec-draft-n-ubatch` previously spilled VRAM (`0.74-1.14 t/s`).*

### Wave64 GQA-Shared + Packed Verify Flash Attention with Adaptive Split-KV (`fa_dec_w64`)

Measured A/B against `TOSH_FA_W64_DEC_DISABLE=1` (`vec_amd` wave64 baseline) on Vega II Duo (single-die pinned to headless GPU 3 via `GGML_METAL_DEVICE_INDEX=3`; 4-die via `GGML_METAL_DEVICES=4`). Combines cooperative LDS KV sharing across packed `(query_token, gqa_head)` rows (`BQ` in `{2, 4, 8, 16}`), branchless dense KV burst loads, packed `half2` `Q.K` scoring with 4-key butterfly reduce-scatter on `DK=128/256/320`, batched 8/16-key online softmax, wave-uniform mask skipping, cyclic split-KV for SWA load balance, and full-wave occupancy-matched split-KV up to 128 splits with a zero-LDS wave64 reduction pass:

| Model / Benchmark | Context / Mode | Baseline (`vec_amd`) | `fa_dec_w64` | Speedup |
|---|---|---:|---:|---:|
| `Ornith-1.5-35B-A3B` (`Q5_K_S`, `Q8_0` KV, 1-die) | `AR tg32 @ d=0 / 4K` | `94.49` / `84.52 t/s` | **`94.81` / `90.51 t/s`** | `1.00x` / **`+7.1%`** |
| `Ornith-1.5-35B-A3B` (`Q5_K_S`, `Q8_0` KV, 1-die) | `AR tg32 @ d=16K / 32K` | `72.20` / `60.37 t/s` | **`80.87` / `71.64 t/s`** | **`+12.0%` / `+18.7%`** |
| `Ornith-1.5-35B-A3B` (`Q5_K_S`, `Q8_0` KV, 1-die) | `AR tg32 @ d=64K` | `45.41 t/s` | **`58.06 t/s`** | **`+27.9%`** |
| `Ornith-1.5-35B-A3B` (`Q5_K_S`, `Q8_0` KV, 1-die) | `MTP (n=2)` `~16K` prompt (`--temp 0`) | `62.70 t/s` | **`76.53 t/s`** | **`+22.1%`** |
| `MiniCPM5-2B` (`Q8_0`, `F16` KV, 1-die) | `AR tg32 @ d=0 / 4K` | `152.81` / `103.33 t/s` | **`152.17` / `122.29 t/s`** | `1.00x` / **`+18.3%`** |
| `MiniCPM5-2B` (`Q8_0`, `F16` KV, 1-die) | `AR tg32 @ d=16K / 32K / 64K` | `76.17` / `56.23` / `36.46 t/s` | **`94.87` / `72.61` / `50.37 t/s`** | **`+24.6%` / `+29.1%` / `+38.2%`** |
| `Gemma-4-26B-A4B` (`Q4_K_M`, `Q8_0` KV, 1-die) | `AR tg32 @ d=0 / 4K` | `72.80` / `59.23 t/s` | **`72.82` / `62.23 t/s`** | `1.00x` / **`+5.1%`** |
| `Gemma-4-26B-A4B` (`Q4_K_M`, `Q8_0` KV, 1-die) | `AR tg32 @ d=16K / 32K` | `52.81` / `46.16 t/s` | **`57.88` / `53.36 t/s`** | **`+9.6%` / `+15.6%`** |
| `Inkling-2-Mini-IQ4_NL` (`Q8_0` KV, `bias_idxs`, 1-die) | `AR tg32 @ d=0 / 4K / 16K / 32K` | `48.68` / `41.70` / `38.58` / `35.41 t/s` | **`48.65` / `44.34` / `40.96` / `37.22 t/s`** | `1.00x` / **`+6.3%` / `+6.2%` / `+5.1%`** |
| `Inkling-2-Mini-IQ4_NL` + `DSpark` (`n=4`, 1-die) | `~17.5K` prompt (`--temp 0`) | `55.76 t/s` | **`65.19 t/s`** | **`+16.9%`** |
| `Qwen4-35B-A3B` `Q4_K_M` (4-die `-sm tensor`) | `MTP (n=2)` `~16K` prompt (`--temp 0`) | `58.92 t/s` | **`63.38 t/s`** | **`+7.6%`** |
| `test-backend-ops` `DK=256 nh=2 GQA=12 Q8_0` | `kv=4096 / 32768, nb=1` | `259.28` / `937.00 us` | **`74.75` / `447.24 us`** | **`3.47x` / `2.10x`** |
| `test-backend-ops` `DK=256 nh=2 GQA=12 Q4_0` QSA | `kv=4096, n_kv_max=2048` | `166.66 us` | **`65.93 us`** | **`2.53x`** |
| `test-backend-ops` `DK=576/512 nh=1 GQA=16 F16` MLA | `kv=4096, n_kv_max=512` | `103.03 us` | **`46.20 us`** | **`2.23x`** |
| `test-backend-ops` `DK=512 nh=8 GQA=8 F16` | `kv=32768 / 65536, nb=1` | `3,641.69` / `7,228.35 us` | **`2,085.57` / `4,145.16 us`** | **`1.75x` / `1.74x`** |
| `test-backend-ops` `DK=128 nh=4 GQA=16 F16` verify | `kv=32768, nb=5` (padded) | `27,107.89 us` | **`3,015.76 us`** | **`8.99x`** |
| `test-backend-ops` `DK=256 nh=4 GQA=16 F16` verify | `kv=32768, nb=5` (padded) | `60,205.25 us` | **`4,407.38 us`** | **`13.66x`** |

### Native Metal `bias_idxs` Impact on `Inkling-2-Mini` at 256K Context (1-Die, `-c 262144 -ctk q8_0 -ctv q8_0`)

Replacing the `dense_bias_mask()` fallback with native indexed relative-position bias in wave64 Flash Attention cuts 256K compute VRAM by **84.8%** (`21,748 MiB -> 3,295 MiB` at `-ub 512`), eliminating PCIe VRAM spill and doubling long-context prefill speed:

| `Inkling-2-Mini-IQ4_NL` (`pp512`, GPU 3) | Pre-Patch (`-ub 64` workaround)* | Native `bias_idxs` (`-ub 512`) | Gain |
|---|---:|---:|---:|
| `d = 64K` (`65,536`) | `128.9 t/s` | **`288.1 t/s`** | **2.23x** |
| `d = 128K` (`131,072`) | `85.8 t/s` | **`189.1 t/s`** | **2.20x** |
| `d = 256K` (`256,000`) | `57.7 t/s` | **`113.9 t/s`** | **1.97x** |

*\*Before native `bias_idxs`, default `-ub 512` at 256K spilled 10+ GiB over PCIe (`1.0 - 1.4 t/s`).*

### 4-Die Data-Parallel Aggregate Throughput at 256K Context (`4x` Replicas, 1M Total Live KV Tokens)

Four concurrent `llama-server` replicas (1 full model per die, `-c 262144 -ctk q8_0 -ctv q8_0 -t 4`, synchronized barrier requests on mixed code + docs prompts):

| Model (4x Replicas) | Mode | `d = 512` (PP / TG) | `d = 64K` (PP / TG) | `d = 128K` (PP / TG) | `d = 256K` (PP / TG) |
|---|---|---:|---:|---:|---:|
| `Qwen4-35B-A3B-TBrill-Q4_K_M` (`-ub 512`) | AR | `1,174* / 276.3 t/s` | `1,622 / 213.5 t/s` | `1,126 / 187.2 t/s` | **`850 / 151.9 t/s`** |
| `Qwen4-35B-A3B-TBrill-Q4_K_M` (`-ub 512`) | MTP (`n=2`) | `1,980 / 243.2 t/s` | **`1,575 / 300.7 t/s`** | **`1,079 / 247.5 t/s`** | **`812 / 188.2 t/s`** (`~211` on accepting dies) |
| `Inkling-2-Mini-IQ4_NL` (pre-`bias_idxs`, `-ub 64`) | AR | `614 / 180.9 t/s` | `512 / 116.2 t/s` | `339 / 92.6 t/s` | `244 / 65.2 t/s` |
| `Inkling-2-Mini-UD-Q8_K_XL` (pre-`bias_idxs`, `-ub 64`) | AR | `891 / 156.6 t/s` | `625 / 109.4 t/s` | `387 / 86.7 t/s` | `276 / 62.4 t/s` |

*\*First cold PLE pass on `Qwen4` AR (`1,980 t/s` once host PLE pages are warm in `MTP`).*

## Building

Requires Xcode Command Line Tools and CMake on macOS:

```sh
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON \
  -DGGML_NATIVE=ON \
  -DGGML_BLAS=ON \
  -DGGML_BLAS_VENDOR=Apple \
  -DGGML_ACCELERATE=ON \
  -DTOSH_ENABLE_DYNAMIC_MOE=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_TESTS=ON \
  -DLLAMA_BUILD_UI=OFF \
  -DCMAKE_CXX_FLAGS="-DTOSH_VERSION=0.89.0"

cmake --build build -j
```

Binaries are placed in `build/bin/` (`llama-server`, `llama-cli`, `llama-completion`, `llama-bench`, `llama-quantize`, `test-backend-ops`, etc.).

## Usage Examples

Single-die benchmark on headless GPU 3:

```sh
GGML_METAL_DEVICE_INDEX=3 ./build/bin/llama-bench \
  -m /path/to/model.gguf -ngl 99 -fa 1 -p 512 -n 64
```

4-die tensor-parallel server (`--split-mode tensor`):

```sh
GGML_METAL_DEVICES=4 ./build/bin/llama-server \
  -m /path/to/Qwen4-35B-A3B.gguf \
  -sm tensor -ngl 99 -fa 1 -c 32768 --host 127.0.0.1 --port 8080
```

4-die tensor-parallel CLI with Qwen4 MTP drafting:

```sh
GGML_METAL_DEVICES=4 ./build/bin/llama-cli \
  -m /path/to/Qwen4-35B-A3B.gguf \
  -sm tensor -ngl 99 -fa 1 --spec-type draft-mtp --spec-draft-n-max 2
```

## Documentation

- [Build guide](docs/build.md)
- [Multi-GPU guide](docs/multi-gpu.md)
- [Speculative decoding](docs/speculative.md)
- [Server usage](tools/server/README.md)
- [Agent and contributor guidelines](AGENTS.md)

## License

MIT License (see [LICENSE](LICENSE)). Based on `ggml-org/llama.cpp` and `engeldlgado/toshllm`.
