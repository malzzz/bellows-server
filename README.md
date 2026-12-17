# bellows-server

Standalone CLI and HTTP inference server fork of [llama.cpp](https://github.com/ggml-org/llama.cpp), integrating [ToshLLM](https://github.com/engeldlgado/toshllm) patches and custom AMD Radeon Pro Vega II Duo (`gfx906`, Metal wave64) single-die and 4-die tensor-parallel optimizations for Intel Mac Pro (`MacPro7,1`).

## Highlights

- **AMD `gfx906` Wave64 Metal Kernels:** Dedicated wave64 decode/verify (`mul_mv` / `mul_mv_ext`) and tiled prefill kernels for `Q4_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `NVFP4` (branchless `e2m1_pk2`), and `BF16`; deterministic `O(T)` MoE scatter/blockmap with Tier-1 `FM=4` streaming, `TM=16` narrow tiles, and cross-projection map caching; fast wave64 Flash Attention, Gated Delta Net (fused `rs_replay` and chunk-64 WY prefill), and QSA lightning indexer with exact below-bound selection reuse.
- **4-Die Vega II Duo Tensor Parallelism (`TP4`):** Topology-aware hierarchical collectives across bridged Infinity Fabric pairs + PCIe 3.0 x16, F16 peer partials, auto-F16 one-shot reductions, fused peer publish, deferred wait overlap, and sharded TP4 top-k/argmax sampling.
- **Speculative Decoding:** Optimized Qwen4 MTP (`mtp_kv_only`, layer-39 `last_kv_only` / `crop_last_attn`, `fused_dsv4_hc_pre`) and Inkling2 DSpark (anchor cropping, greedy/sampled dead-work elimination, post-topK softcap, deferred `f_rnn` readback).
- **Dynamic MoE:** Includes `tosh-moe` dynamic expert placement and hostcache support (`-DTOSH_ENABLE_DYNAMIC_MOE=ON`).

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
