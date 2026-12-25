# Bellows Future Optimization Roadmap (`MacPro7,1` / 4x Vega II Duo `gfx906`)

Living forward-looking roadmap for `bellows-server` (`/opt/llama`), baseline `HEAD` `ae834a841` (2026-12-23). Captures prioritized engineering work, live hardware findings, upstream backport tracks, serving/placement design inputs for the Bellows Rust control plane, and explicitly rejected dead ends so future sessions do not re-investigate settled questions.

Completed and measured work lives in [docs/optimization-matrix.md](optimization-matrix.md) and [README.md](../README.md).

---

## 1. Priority Queue (Immediate Engineering Backlog)

### P0: Immediate Correctness & High-ROI Quick Wins (Exabit Audit + Live MacPro7,1 Verification)

#### P0-1. [COMPLETED] Element/Byte-Based TP4 Collective Gate + Precision Decouple + Dead `PEER_FUSED` Cleanup (`C11a`)
- **Status:** Completed and verified across `Qwen3.8-27B`, `MiMo-V2.6-Flash-MOPD`, `NemoChonk-Nano-95B`, and `Qwen4-35B-A3B` (see [docs/optimization-matrix.md](optimization-matrix.md) and [README.md](../README.md)).
- **Implemented design:**
  1. Replaced the TP4 (`n_backends > 2`) row-count collective gate (`512`) with `ggml_metal_peer_min_elems_for` / `ggml_metal_collective_prefer_events` defaulting to **`327,680` elements** (`1.25 MiB` F32 = `640 KiB` F16 wire; override via `TOSH_MGPU_PEER_MIN_ELEMS`, with backward-compatible `TOSH_MGPU_PEER_MIN_BATCH` override). Calibrated to `327,680` rather than `262,144` because real-model One-Shot `os_fb_res` + `hold_cb` fusion shifted the live crossover above `262,144` (`Qwen4 pp128` at `262,144` was `-10.5%` at `262K` and `0.0%` at `327,680`, while preserving `+15.9%..+56.9%` wins on `Qwen3.8-27B`, `+18.9%..+35.5%` on `MiMo-V2.6`, and `+11.3%..+32.0%` on `NemoChonk-95B`, plus `-75.0%` host PCIe bytes and `0% -> 66.7%` Infinity Fabric peer share on `Qwen3.8-27B pp256`).
  2. Strictly decoupled `TOSH_MGPU_ONESHOT_F32` precision policy from collective size routing (`ggml_metal_peer_min_batch_for` ignores `oneshot_f16`; lossless F32 users running `TOSH_MGPU_ONESHOT_F32=1 TOSH_MGPU_STAGE_F16=0` can optionally set `TOSH_MGPU_PEER_MIN_ELEMS=131072`).
  3. Removed ~514 lines of unreachable `TOSH_MGPU_PEER_FUSED` / `ggml_metal_exchange_reduce_peer*` dead code and unused `ggml_metal_xdev_link` peer-shadow fields.

#### P0-2. [COMPLETED] Fix Stale MTP `pending_h` Cross-Request State Leak (`C11b`)
- **Status:** Completed and verified via new `ctest` regression binary `tests/test-speculative-mtp.cpp` (`16/16` assertions across CPU + GPU 3: reused 5-tok slot, reused 1-tok slot after cold backoff with stashed `cold_rows`/`cold_h`, concurrent multi-slot mixed batch, multi-ubatch `pos 0..3 + 4..7` prefill, `set_state` checkpoint restore after cold backoff + 1-tok suffix, pure-KV partial-prefix reuse at `pos > 0` after cold backoff + stale `cold_rows`, and multi-head `chain_heads` `step35` `n_layer_nextn=2` 5-tok & 1-tok reused slots; mutation-verified) plus live `llama-server` TP4 MTP parity on `Qwen4-35B-A3B` (`-np 1 --no-cache-prompt` and `-np 2 --kv-unified` with both `cache_prompt: false` concurrent reuse and `cache_prompt: true` checkpoint restore + 1-tok suffix, matching text and `draft_n`/`draft_n_accepted` verbatim).
- **Implemented fix:** In `common/speculative.cpp` (`common_speculative_impl_draft_mtp`), added `reset_backoff(seq_id)`: (1) in `process()` before `cold_flush` and `if (dev_rows)`, reset `pending_h`, `verify_h_rows`, `verify_row0`, `cold_rows`/`cold_h`, and backoff state whenever `pos[0] == 0`, and drop stale non-contiguous `cold_rows` whenever `pos[0] != cold_rows.back().pos + 1`; (2) in `set_state()`, reset `verify_h_rows`, `verify_row0`, `cold_rows`/`cold_h`, and backoff state; (3) in `begin()`, reset backoff state and flush valid deferred `cold_rows` via `cold_flush()` instead of dropping them.

#### P0-3. [COMPLETED] Per-Model FP32 AllReduce Precision Policy for `LLM_ARCH_NEMOCHONK`
- **Status:** Completed and verified across `test-metal-graph-optimize` (expanded Section 6 env policy truth table + new Section 6c 2-GPU, 3-GPU, & 4-GPU hardware cancelling-partial tests covering default F16, hinted F32 `max_err=0.0`, concurrent backend isolation, mid-flight async toggle with `ring->cap` growth `64 -> 128 KiB`, `TOSH_MGPU_ONESHOT_F32=0` / `TOSH_MGPU_ONESHOT_F16=1` / `TOSH_MGPU_ONESHOT_F32=1` overrides, null/CPU/single-GPU/1-GPU-Meta no-ops, and once-per-`(n,mode)` logging), `test-llama-archs` (`42/42` 4-GPU across `qwen35`/`qwen35moe`/`qwen4exp`/`nemochonk`/`mimo2`/`glm5-next` confirming `nemochonk` logs `f32, model policy` while all other arches stay on `auto-f16 batch>=4`, plus `6/6` 3-GPU, `5/5` 2-GPU, `4/4` 1-GPU on `nemochonk`), `test-backend-allreduce` (`891/891` PASS), `test-speculative-mtp` (`16/16` PASS), `test-c` PASS, and real 95B `NemoChonk-Nano-95B` + `mtp-Q8_0` parity (incl. `-np 4 --kv-unified` AR & MTP `K=3`, uneven `-ts` TP4 & TP2 MTP `K=3`, `TP3`, `MERGE_AR=0`, live `ONESHOT_F16=1` override, `-ub 64`/`-ub 256`/`-ub 512` `PPL`) & benchmarks (see [docs/optimization-matrix.md](optimization-matrix.md) and [README.md](../README.md)).
- **Implemented design:**
  1. Added optional backend communicator proc `ggml_backend_comm_set_f32` (`ggml/include/ggml-backend.h`, `ggml/src/ggml-backend-meta.cpp`, `ggml/src/ggml-metal/ggml-metal.cpp`, flushing held publish encoders on toggle), public Meta API `ggml_backend_meta_set_allreduce_f32(meta_backend, force_f32)`, and `ggml_metal_oneshot_f16_mode_for(bool f32_hint)` / `ggml_metal_os_ring_set_f32_hint()` / `ggml_metal_allreduce_oneshot_ex()` (`ggml-metal-context.h`/`.m`, latching per-ring `policy_f32` with zero hot-path `getenv()` and once-per-`(n,mode)` atomic bitmask logging).
  2. Added `llm_arch_prefers_f32_allreduce(arch)` (`src/llama-arch.h`/`.cpp`, returning `true` only for `LLM_ARCH_NEMOCHONK`) and wired it into `llama_context` Meta backend initialization (`src/llama-context.cpp`) for both target and draft/shared `ctx_other` Meta devices.
  3. Env precedence preserves strict opt-out and global isolation: `TOSH_MGPU_ONESHOT_F32=1` forces F32, `TOSH_MGPU_ONESHOT_F16=0/1` overrides to F32/F16, `TOSH_MGPU_ONESHOT_F32=0` cleanly opts out of the per-model FP32 hint back to `auto-f16 batch>=4`, and `TOSH_MGPU_STAGE_F16` remains auto ON for Hierarchical 2x2 / bridged TP2 prefill (`0.0%` regression on headline `-ub 512` `pp512` `1,194.0 t/s` TP4 and `850.6..865.7 t/s` TP2, while fixing uneven `-ts 1,2,3,4` TP4+MTP `K=3`, `-np 4` AR/MTP `K=3`, `TP3`, `MERGE_AR=0`, and `-ub 64`/`-ub 256` `PPL` with zero env vars).

---

### P1: Near-Term Kernel, Fusion & Telemetry Wins

#### P1-1. [COMPLETED] Fuse Plain Residual `ADD + RMS_NORM + MUL` for `n_peers == 0` (`C11c`)
- **Status:** Completed and verified across `Qwen3.8-27B` (`1-die`, `2-die -sm layer`, `4-die -sm layer`, `4-die TP4`, and `1-die + DFlash2 BF16`), `Qwen3-VL-32B`, `Ornith-1.5-35B-A3B`, `Qwen3-VL-2B`, `MiniCPM5-2B`, `Gemma-4-E4B`, and `GLM-4-9B` (negative controls), plus 4-GPU `test-metal-graph-optimize` (`55/55` new `P1-1` cases, `0` failures; also PASS on GPU 3 with `MTL_DEBUG_LAYER=1`), 4-GPU `test-llama-archs` (`77/77` across 10 target architectures; `1,092/1,101` full-repo sweep with `0` P1-1 regressions), 4-GPU `test-backend-allreduce` (`891/891`), GPU 3 `test-backend-ops` (`ADD f32` `47/47`, `RMS_NORM f32` `61/61`), and `test-c` (see [docs/optimization-matrix.md](optimization-matrix.md) and [README.md](../README.md)).
- **Implemented design:**
  1. Extended `ggml_metal_device_pipeline_add_rms_mul(dev, n_peers, peer_f16)` (`ggml/src/ggml-metal/ggml-metal-device.m`) to compile a dedicated `n_peers == 0` kernel (`kernel_add2_rms_mul_f32_4`, `th_max = 1024`, separate `dispatch_once` so single-die runs skip compiling the 6 peer kernels) with three paths: 1-`float4` register-buffered (`n4 <= ntg`, `D <= 4096`), 2-`float4` register-buffered (`n4 <= 2*ntg`, `D <= 8192` - eliminating the second read of the residual sum completely even at large `pp512` prefill), and a 2-pass fallback (`n4 > 2*ntg`, gated to `nrows <= 64`), plus a zero-barrier 1-SIMD-group path when `nsg == 1`.
  2. Registered `GGML_METAL_FUSION_ADD_RMS_NORM_MUL` (`{ADD, RMS_NORM, MUL}`, `outs = {0}`) in `ggml-metal-fusion.h`/`.cpp` and dispatched it in `ggml_metal_op_bin` (`ggml-metal-ops.cpp`), preserving `n_peers >= 1` `fb_residual` untouched, enforcing the 2-pass `nrows <= 64` cap against the compiled pipeline's actual `nmax` at dispatch time, keeping `ADD` inputs/sum alive in `ggml_metal_fusion_add_alloc_deps` (including behind non-MMA `MUL_MAT_ADD` so `Qwen3.8-27B` hits `128/128` = `100%` of residual sites and cuts compute VRAM `-10 MiB`), rejecting `rms->view_src != nullptr`, unaligned/non-contiguous/broadcast/shifted-overlap/output-alias hazards, and exposing `TOSH_ADD_RMS_MUL_DISABLE` and `TOSH_ADD_RMS_MUL_MAX_ROWS` env toggles.
- **Measured speedups (paired alternating `OFF -> ON`):** `Qwen3-VL-2B` 1-die `tg64` `176.4 -> 185.0 t/s` (**`+4.84%`**), `pp512` `+0.83%`, `ub=1` PPL pass `2.98 -> 2.84 s` (`+4.9%`); `Qwen3.8-27B` 2-die `-sm layer` `tg64` `25.79 -> 26.14` (**`+1.36%`**), 4-die `-sm layer` `tg64` `25.33 -> 25.66` (**`+1.32%`**) & `pp512` `170.05 -> 172.40` (`+1.38%`), 1-die `tg64` `+0.8%..+1.4%` (`3/3` pairs), 4-die TP4 `-ub 512` `pp64/pp256/pp512` `+0.62% / +0.48% / +0.33%` (beating both `OFF` and `MAX_ROWS=64`); `Qwen3-VL-32B` 1-die `tg64` `23.21 -> 23.47` (**`+1.12%`** warm, `3/3` pairs); `Ornith-1.5-35B-A3B` 1-die `tg64` `99.47 -> 100.37 t/s` (**`+0.91%`**, `3/3` pairs) & `pp512` `1073.1 -> 1074.8` (`+0.16%`).

#### P1-2. [COMPLETED] Vectorize `ggml_metal_add_inplace_into` via Existing `pl_v4` (`kernel_add_inp1_f32_4`) (`C11d`)
- **Status:** Completed and verified in `ggml/src/ggml-metal/ggml-metal-context.m` (`ggml_metal_add_inplace_into`). Returns early on empty `n <= 0` tensors (flushing `cmd_buf_hold` when `cmd_buf_in == nil`, avoiding illegal 0-threadgroup dispatches) and uses `pl_v4` (`kernel_add_inp1_f32_4`) when `n % 4 == 0 && (uint64_t)(n / 4) <= UINT32_MAX - 255 && bid_acc.offs % 16 == 0 && bid_add.offs % 16 == 0`, with scalar `bin_one` fallback for unaligned or non-multiple-of-4 inputs (`13/13` unit cases in `test-metal-graph-optimize` Section 6b incl. odd-`ne0` 2D, empty `4x0`, and non-contiguous rejection + `891/891` `test-backend-allreduce` default & `TOSH_MGPU_PEER_MIN_ELEMS=0` PASS).
- **Measured speedup (`test-backend-allreduce` 1D 64 MiB F32):** 2-die bridged `MTL2,MTL3` (`STAGE_F16=0 PMB=0`) `32,822 -> 3,430 us` (**`9.57x`**, `2.04 -> 19.56 GB/s`); 4-die TP4 Hier (`STAGE_F16=1`) `39,153 -> 9,786 us` (**`4.00x`**, `2.57 -> 10.29 GB/s` bus); 4-die TP4 Hier (`STAGE_F16=0`) `74,308 -> 15,402 us` (**`4.82x`**, `1.35 -> 6.54 GB/s` bus).

#### P1-3. MacPro7,1 1228 W SMC Clock-Clamp Watchdog + Benchmark Discipline
- **Provenance:** Mined from `exabit-io/llama.cpp-gfx906-tuning` (MacPro7,1 1228 W DC PSU/SMC clamp investigation + `tools/release/v110/sub-stats.py`) and verified live on macOS.
- **Hardware risk:** On MacPro7,1 + 2x Vega II Duo, sustaining `> 1228 W` DC (`4x 200 W` GPUs + `> 150 W` Xeon W) latches a **chassis SMC hive-wide 1000 MHz clock clamp** ~20 s later that **persists across warm reboots until a cold power cycle**.
- **macOS telemetry finding:** `ioreg -c AMDRadeonX5000_AMDVega20GraphicsAccelerator` `PerformanceStatistics` leaves `Core Clock(MHz)`, `Memory Clock(MHz)`, `Total Power(W)`, `Temperature(C)`, and `Fan Speed(%)` hardcoded at `0` even at `99%` GPU 3 load. Direct read-only IOKit `AppleSMC` works **without `sudo`** and returns live `PSTR`/`PDTR` (exact 1228 W chassis rail), `PG0R`/`PG2R` MPX watts, `TG0D/1D/3D` die temps, and `F0Ac/1Ac/2Ac` fan RPMs.
- **Action items:**
  1. Build a small passwordless `AppleSMC` telemetry helper (plus test whether `IOReport` exposes per-die `sclk` MHz without `sudo`) and log power/temps around long multi-die benchmarks.
  2. Adopt Exabit's 3-cell acceptance gate (`multi-slot @ depth`, `1x long-ctx`, `MTP/DSpark verify @ depth`) + paired randomized block A/B statistics (`log-ratio` CIs) so verify-only compiler spills cannot slip past `pp`/`tg1` checks.
  3. Prefer `F16` KV cache whenever VRAM permits (Exabit 7x7 sweep: `F16` KV beats `Q8_0` KV by `+18.8%..+39.2%` at depth; matches Bellows `MiMo-V2.6` `-12.5%` `Q8_0` KV delta).

#### P1-4. Bellows Rust Control Plane: `2x TP2` vs `1x TP4` Serving & MILP Placement Blueprint
- **Provenance:** Mined from `exabit-io/llama.cpp-gfx906-tuning` (`optimize/optimize.py`, `README.md` section 3) and verified live on macOS (`Qwen3.8-27B Q4_K_P`).
- **Why macOS amplifies `2x TP2`:** Each bridged Duo pair (`MTL0,MTL1` and `MTL2,MTL3`) runs **100% over 32 GB/s Infinity Fabric with zero PCIe crossing**. Live `Qwen3.8-27B Q4_K_P` comparison:

| Placement on MacPro7,1 | Per-Replica `pp512` (`-ub 256` / `512`) | Aggregate `pp512` (`-ub 512`) | Per-Stream `tg64` | Aggregate `tg64` | Cross-Duo PCIe |
|---|---:|---:|---:|---:|---|
| `4x DP1` (`MTL3` ref) | `178.0` | `712.0 t/s` | `25.63 t/s` | `102.5 t/s` (4 streams) | None |
| `2x TP2` (`MTL2,3` + `MTL0,1`) | `207.3` / `276.7` | `553.5 t/s` (`+19.2%` vs TP4) | `33.49 t/s` (`-8.4%`) | `67.0 t/s` (`+83%` vs TP4) | None (100% IFL) |
| `1x TP4` (default `pmb=512`) | `232.7` / `464.3` | `464.3 t/s` | `36.65 t/s` | `36.6 t/s` (1 stream) | Every AR |
| `1x TP4` (`pmb=256` fix) | `359.5` / `464.3` | `464.3 t/s` | `36.51 t/s` | `36.5 t/s` (1 stream) | Phase 2 / decode |

- **Design blueprint for Bellows Rust:**
  1. Adopt Exabit's fast log-linear MILP over one-hot factor choices with linear per-die VRAM budget, explicit provenance tags (`measured`/`model`/`interpolated` with 3-6% modeled discounts), and KL quality floor (`--max-kl`).
  2. Fix Exabit LP's blind spots: model head-of-line blocking explicitly (Exabit showed isolating a 128K prompt onto one TP2 pair lifts concurrent short-request decode **9x** from `0.9 -> 8.1 t/s`), and cap interactive slot concurrency around `-np 16` rather than over-recommending `-np 32`.
  3. Run a matched macOS mixed-request `llama-server` benchmark (`1x TP4` vs `2x TP2` on `(0,1)`+`(2,3)` for `Qwen3.8-27B` and `NemoChonk-95B`, where 2x 128K TP2+MTP replicas already fit at `62.4 t/s` each) to fit real controller coefficients.

#### P1-5. [COMPLETED] `C12`: Routing-Aware MoE Execution (GPU Indirect Dispatch + Multi-Tier Hybrid Blockmaps + Occupancy-Preserving Adaptive `TM16`/`TM32`)
- **Status:** Completed and verified across all 5 MoE campaign models (`Inkling-2-Small-IQ1_S` 4-die TP4, `MiMo-V2.6-Flash-MOPD-Q2_K` 4-die TP4, `Inkling-2-Mini-IQ4_NL` 1-die GPU 3 incl. `d=4096`, real `tosh-moe` dynamic MoE `-cmoe --moe-cache-mib 4096`, and `-np 2 --kv-unified` server soak, `NemoChonk-Nano-95B` 2-die TP2 & 4-die TP4 + MTP, `Qwen4-35B-A3B` 4-die TP4 + MTP `K=3/5`), plus `test-moe-routing` (`32/32` `--mode test` + `70/70` `--mode stress` across all 28 wave64 types, `DMOE_PUBLISH`, scaled `NVFP4`, `F16` `src1`, `ntg=640`, `bc_inp` incl. `bf16e4x4` fix, and `MTL_DEBUG_LAYER=1` zero warnings), 4-GPU `test-metal-graph-optimize` (`0` failures), GPU 3 `test-backend-ops`, 4-GPU `test-llama-archs` (`69/69` across 10 MoE arches), and `test-c` (see [docs/optimization-matrix.md](optimization-matrix.md) and [README.md](../README.md)).
- **Implemented architecture & verified hardware findings:**
  1. **Real routing trace capture & replay:** Opt-in `TOSH_MOE_TRACE_DUMP` (`MOETRC01` binary format, zero-cost when unset) + `tests/test-moe-routing.cpp` (`--mode test|stress|sweep|replay`). Real-trace analysis proved all 5 MoE models are strongly Zipfian (top-10% experts receive `51-83%` of assignments; even at `pp512`, `24-44%` of active experts still have only `1-4` rows).
  2. **Exact-sized GPU indirect dispatch (`dispatchThreadgroupsWithIndirectBuffer`):** Single-pass `moe_emit_blockmap` writes exact `{grid_x, run_b, 1, 0}` (`{0, 0, 0, 0}` for empty tiers) for up to 3 buckets x 4 lookahead `grid_x` slots directly into scratch (`<= 40 KiB`), eliminating residual `map_cap` empty workgroups with zero CPU readback and preserving cross-projection `moe_cache` hits. Essential for multi-tier hybrid (`+10%..2.22x` over `map_cap` multi-tier).
  3. **Blockmap-driven wave64 `T0` (`FC_mul_mv_id_bmap`) + 2/3-tier hybrid dispatch:** Per-occupancy sweeps on GPU 3 showed `T0 v2` (`tile_m=1`) beats `FM4` at `occ=1` across all 11 shapes and beats `FM4` by `4.5x-6.0x` on `IQ1_S`/`IQ2_XXS` (`128` vs `32` rows per LUT load + `RPS=4..8` burst prefetch). Single-pass blockmap partitioning routes cold experts (`1..cut0`) to `T0_bmap` (or `FM4` on `IQ4_NL` and wide-K `MXFP4 >= 768`), medium (`cut0+1..16`) to `TM16`, and hot (`17+`, gated by `tm32_min_avg` to avoid empty 3rd-tier dispatch overhead) to `TM32`, back-to-back without inter-bucket barriers. Also routes sparse small-batch K-quants/`IQ4_XS` (`ne02 >= 128 && ne21 <= 24 && T < ne02`) directly to `T0` (`+5.9%..+10.2%` on `Qwen4` `pp4..pp16`, lifting `Qwen4` TP4 MTP `K=3` `+6.72%` and `K=5` `+5.86%`).
  4. **Occupancy-preserving Adaptive `TM16`/`TM32` (`FC_mul_mm_adaptive`):** Skipping dead `cc=1` in `TM16` (`nr1 <= 8`) and `cc=2,3` in `TM32` (`nr1 <= 16`) preserves `th_max` on `37/38` wave64 kernels (sole spill: `IQ4_NL` `TM16` `1024 -> 768`, excluded by default). Standalone `AdaptOnly` yields only `+1%..+12%` (80-93% of `occ=1` `TM16` cost is LDS weight dequant), whereas stacking `Hybrid + Indirect + Adaptive` delivers `+15.5%..+50.4%` (`Inkling-2-Small`), `+7.1%..+22.6%` (`MiMo-V2.6`, new `684.4 t/s` `pp512` record), `+4.8%..+20.1%` (`Inkling-2-Mini`), `+7.2%..+10.9%` (`NemoChonk` TP2 `916.5 t/s` `pp512`) / `+2.5%` (TP4 `1,214.3 t/s` `pp512`), and `16/16` wins on `Qwen4` (`+6.7%` MTP3, `+5.9%` MTP5) with zero decode regressions (`TOSH_C12_DISABLE=1` master toggle + per-component toggles).
  5. **Real-trace MTP & batching telemetry (informs future scheduler work):** Across `B=2..8` verify windows on all 5 real traces, `52-80%` of activated experts remain 1-row singletons (`R(6) = 1.57x..1.93x`, consecutive-window Jaccard `30-42%`), confirming zero-scatter `T0` is optimal for verify widths and quantifying the upper bound for future routing-aware MTP draft-length adaptation and multi-agent expert-affinity batching.

---

### P2: Major Kernel, Model-Specific & Prefill Tracks

#### P2-1. [COMPLETED] `C7`: Prefill Tiled GEMM `BK=64` + Conflict-Free Padded/XOR LDS & Full Wave64 Dense/MoE Coverage
- **Status:** Completed and verified across all 29 wave64 `F32` + 16 `F16` `src1` types and 18 dense & MoE models (`Muse-Glimmer-30B` `Q8_0`/`UD-Q4_K_XL`/`IQ4_NL`, `Qwen3.8-27B`, `Qwen3-Embedding-8B-f16`, `K2-Horizon-36B-BF16`, `GLM-5.3-Flash`, `MiniMax-M3.1-Flash`, `Inkling-2-Mini` `IQ4_NL`/`NVFP4+BF16`, `Step-3.7-Flash`, `DeepSeek-V4.1-Flash`, `Inkling-2-Small`, `Qwen4-35B-A3B`, `Nemotron-3.5-Super-VL`, `MiMo-V2.6-Flash-MOPD`, `NemoChonk-Nano-95B`, and `Hy4-Flash`), plus `test-backend-ops` (`MUL_MAT` `303/303` + `30/30` `128x64` + `17/17` `MTL_DEBUG_LAYER=1`, `MUL_MAT_ID` `1382/1382`), `test-moe-routing`, 4-GPU `test-metal-graph-optimize` (`37/37` new C7 cases, `0` failures), 4-GPU `test-llama-archs` (`77/77`), and `test-c` (see [docs/optimization-matrix.md](optimization-matrix.md) and [README.md](../README.md)).
- **Implemented architecture & verified gains:**
  1. `BK=64` wave64 dense (`128x64` / `64x64` / `64x32`) and MoE (`TM16` `XOR` `th_max=768` = 12 waves/CU except `Q2_K`/`Q4_K` `PAD`; `TM32` `PAD` `th_max=512`) kernels with `uint4` (`ds_read_b128`) LDS, 21 pair-amortized 32-element dequantizers (`dequantize_c7_pair` + `IQ4_NL`/`IQ4_XS` `half2` LDS LUT + direct `F16`/`BF16`/`F32` paths), X-strip `swz=4` L2 swizzle, CU wave-fill-gated `128x64` (`tg_128 >= 128` and `>= 75%` fill across 64 Vega CUs or `>= 384` WGs), `c7_bpre=0` spill guard on 8 heavy-register `128x64` types, `NVFP4` `f=32` prescaling, and recalibrated C12 `cut0`.
  2. **Single-die GPU 3 dense `MUL_MAT`:** `11.2-13.5 TFLOP/s` (`+7%..+64%`, all `th_max=512`). **Paired real-model `pp512` (zero decode regressions, `0.00 MiB` VRAM delta):** dense **`+17.7%..+43.9%`** (`Muse-Glimmer IQ4_NL +43.9%`/`pp256 +54.6%`, `Q8_0` 1-die `+31.8%` / TP4 `+22.2%` & `pp2048 613.5` `+31.5%`, `Qwen3.8-27B` `+32.1%`/`+17.7%`, `F16`/`BF16` `+5.1%..+16.3%`); MoE (stacking on C12) **`+5.4%..+55.2%`** (`GLM-5.3 503.8` `+55.2%`, `MiniMax 415.3` `+38.6%`, `Inkling-2-Mini 791.3` `+22.7%`, `Step-3.7 695.6` `+20.8%`, `DeepSeek-V4.1 458.1`/`pp2048 566.4` `+19.3%`, `Inkling-2-Small 370.7` `+15.3%`, `Qwen4` 1-die `1,101.7` `+17.6%` / TP4 `1,317.1` & `pp2048 1,830.1` `+28.6%`, `Nemotron-3.5 768.2` `+13.0%`, `MiMo-V2.6 769.1` `+11.3%`, `NemoChonk` TP2 `973.5` `+17.4%` / TP4 `1,289.7`, `Hy4 585.8`). Reversible via `TOSH_C7_DISABLE=1` plus per-knob env overrides.

#### P2-2. Model-Specific High-Leverage Follow-Ups
| Model | Open Item | Expected Benefit / Context |
|---|---|---|
| **`Muse-Glimmer-1.5-30B`** | Reorder `wqkv_gate` adjacent to `build_qkv()` in `src/models/muse-glimmer.cpp` for 4-way `MUL_MAT_MULTI` (saving 52 `attn_inp` reads + launches/tok, analogous to C6 `Step-3.7`); benchmark `dflash-Muse-Glimmer-1.5-30B-Q4_K_M` (`1.75 GiB`). | Quick decode + speculative boost on 1-die and TP4. |
| **`NemoChonk-Nano-95B`** | (1) Long-context `LIGHTNING_INDEXER` + `TOP_K` prefill (`~363 ms` = `43%` of `pp512@64K`); (2) `28` remaining `ffn_down_shexp` AllReduces (28 of 72 collectives/tok on TP4); (3) MTP adaptive backoff `T=K+1 <-> T=1` graph-rebuild latency (`~50-60 ms`/switch). | Biggest remaining bottlenecks after `ae834a841` (`1,195 t/s` `pp512`, `63.9 t/s` MTP2). |
| **`MiMo-V2.6-Flash-MOPD`** | Benchmark `mtp-MiMo-V2.6-Flash-MOPD-Q8_0` and `dflash-Q8_0` drafters under TP4 (after P0-1 fixes `-ub 256` collective overhead). | Potential speculative decode boost above `48.7 t/s` TP4 AR. |
| **`Hy4-Flash`** | Unskip and wire up native MTP block (currently `TENSOR_SKIP`). | Speculative acceleration for 220B TP4 (`29.5 t/s` AR). |
| **`Qwen4-35B-A3B`** | Asynchronous PLE host gather overlap + small row-granular LRU cache (from Radiance audit: parallelism/overlap + small cache for code locality; do NOT port `O_DIRECT`). | Cuts cold/warm host PLE stall on 14.08 GB `Q5_0` table. |
| **`Inkling-2-Small`** | Add `IQ2_XS` `v2` / `TM=16` coverage (part of `C7`). | Improves remaining `IQ2_XS` projections. |
| **Verify-width occupancy & ISA check** | Disassemble Metal binary cache or run `64K-128K` long-context MTP verify timing sweeps (`K=1..5`) across `fa_dec_w64` `q2..q16` and `mul_mv_ext_w64` to verify zero scratch spills at verify widths (live `-lv 5` already confirmed flat `th_max=512` across `q8`/`q16`). | Guards against Exabit-style silent verify-only spills. |

---

### P3: Remaining Upstream `llama.cpp` Backport Tracks & Cross-Platform Verification

| Track | Scope & PRs | Relevance & Notes |
|---|---|---|
| **`U5` (Server Resilience)** | Persistent disk prompt cache (`#32303`), shared prompt prefixes across active slots (`#32358`), KV cache preemption (`#33562`), Unix socket service mode (`#31489`), synchronous model unloading (`#34351`). | Directly supports multi-agent serving and the Bellows Rust control plane; reconcile `#32358` carefully with ToshLLM `save_busy_prefix()` and SWA/DeepSeek-V4.1 constraints. |
| **`U6` (MoE Cache Audit)** | Audit upstream MoE cache (`#33473` borrow idle prefill compute buffer for decode expert cache, `#33963` in-graph expert lookup, `#34318` auto sizing, `#33130` looped-layer bank dedup) against `tosh-moe`. | Borrowing idle prefill scratch during decode is high-value on 32 GiB dies; note upstream `llama-moe-cache.cpp` currently throws on `-sm tensor` (layer-split only). |
| **`U8` (Decision + CUDA/HIP Parity)** | `Clef-2` (`#34533`, `qwen4exp` + `clef` decision head) and selective CUDA/HIP performance backports & Metal equivalents. | Medium priority after P0/P1 and C7. |
| **`B0` (`llama-pruned` branch)** | External Linux CUDA (`RTX 3090`/`4090`) and ROCm/HIP build/runtime verification before merging `llama-pruned` into `main`. | Checklist already prepared; macOS verification complete. |
| **Linux Dual-Boot / Training Track** | Evaluate a separate Linux boot volume on MacPro7,1 using `exabit-io/resize-amdgpu-bars` (unlocks 4x 32 GiB BAR0s behind PLX PEX 8747 switches + 4-die XGMI ring) + Exabit `.deb` stack (`python3-torch-gfx906` 2.15.0, `gfx906-rccl-topology`). | Best path for **Burn/CubeCL/PyTorch local training** and 56.7 TOPS `dp4a` dense prefill; budget for Linux caveats (post-boot 2.4 GB/s link warmup, firmware hop-table override, KFD `svm_range_evict` 34-275 ms stalls on `munmap`/`madvise`). |

---

## 2. Verified Hardware Topology & `gfx906` Microarchitectural Reference

### 2.1 MacPro7,1 macOS Metal / IOKit Topology (Measured Live)
From `ioreg -r -l -w 0 -n GFX0` and `llama-cli --list-devices`:
- **Two independent 2-die XGMI hives (`XGMI_HiveSize = 2`), NOT a 4-die ring under macOS:**
  - Duo A (`MTL0`, `MTL1`): `XGMI_HiveID = 4647982285908506405`, `ATY,vram_base = 0x88_0000_0000 / 0x80_0000_0000`, `BAR0 = 256 MiB`, `ATY,InterGpu_MaxLinkRateGbps = 21`.
  - Duo B (`MTL2`, `MTL3`): `XGMI_HiveID = 9354473006829883129`, `ATY,vram_base = 0x88_0000_0000 / 0x80_0000_0000`, `BAR0 = 256 MiB`, `ATY,InterGpu_MaxLinkRateGbps = 21`.
- Because both Duos have identical MC VRAM base addresses and distinct Metal `peerGroupID`s, `newRemoteBufferViewForDevice:` cannot form cross-Duo links on macOS. Bellows' `2 x 2` hierarchical collective `(0,1) <-> (2,3)` matches macOS exactly.
- Measured Metal AllReduce busbw: **`32.1-32.5 GB/s`** intra-Duo IFL (both hives symmetric), **`5.48 GB/s`** alg/bus (`~11 GB/s` bidirectional PCIe Gen3 x16) across all 4 cross-Duo pairs.

### 2.2 Shared `gfx906` Silicon Laws (Apply Identically to Metal & ROCm)
- **Peak MAC ceilings per die:** `14.2 TFLOP/s` FP32, `28.3 TFLOP/s` packed FP16 (`V_PK_FMA_F16` - Metal's ceiling), `56.7 TOPS` Int8 (`V_DOT4_I32_I8` / `dp4a` - ROCm only, no Metal intrinsic), no MFMA.
- **L1 cache is invalidated at the start of every kernel dispatch**, and `gfx906` has **no kernarg preload** (kernargs read from uncached host memory) -> kernel fusion has disproportionate payoff at decode.
- **VGPR sweet spot is `<= 64` VGPRs (4 waves/SIMD):** Do not starve registers below ~64 just to chase higher occupancy (Exabit lost 20-36% in MMVQ when halving VGPRs; 4-8 accumulator chains inside <= 64 VGPRs is optimal).
- **HBM2 bandwidth (`880-892 GB/s`) is insensitive to sclk/power caps** down to the `999 MHz` DPM floor (~83-115 W/die), while prefill scales linearly with sclk.

### 2.3 Where Bellows Already Leads Exabit (`mx-llama.cpp` `c782c317d`)
Preserve these strengths when porting ideas:
- **Decode & verify Flash Attention (`fa_dec_w64`):** Packs `BQ={2,4,8,16}` `(q_tok, gqa_head)` rows in LDS (already solves Exabit's #1 open S4 `GQA=6` 3x-KV-read bottleneck), adaptive split-KV up to 128, asymmetric `192/128`, `320/256`, `576/512`, native `bias_idxs`, and direct-`Q8_0` sparse decode FA.
- **Frontier MoE & low-bit TP4:** Wave64 `v2` + `FM=4` + `TM=16` across 1-4 bit & `MXFP4`/`NVFP4` quants + TP4 across 10 frontier MoE/hybrid architectures (Exabit's MoE cache is layer-split only).
- **GDN fusion with `rs_replay` active:** Bellows keeps producer/consumer folds ON during `rs_replay` MTP (Exabit `045f723e0` disables folds when `rs_replay` is active and defaults to 4x-RAM snapshots).
- **Mamba2 SSD + architecture glue:** Fused `SSM_SCAN`, `HC3`/`iHC`/`DSV4_HC_MIX`/`RELU_CLAMP_SQR`/`ATTN_RES_MIX_NORM`/`KV_NORM_STORE`/`DENSE_GATE_UP_ACT`, and `DeepSeek-V4.1` TP4 + U3 prefill pruning.
- **Verified unaffected by Exabit bug fixes:** `ggml-backend-meta.cpp:3468-3476` already guards `same_lanes` (`773721de3`), `argsort.metal:487-505` uses native 64-lane `TOPK_MOE` (`9d62cc602`), and `mul_mv_ext` is already capped at `ne11 <= 8` (`f43d7c274`).

---

## 3. Explicitly Rejected / Deferred Ideas (Do Not Re-Chase)

| Idea | Source | Verified Reason to Reject / Defer |
|---|---|---|
| Raise GDN `l2q`/`l2k` fusion cap from `T <= 8` to `T <= 63` | Exabit `7f996f2fd` comparison | `ggml-metal-ops.cpp:4680` has `min_t = 256` (`H >= 24`) / `512`; multi-slot decode (`-np 12..16`) is `T=1, B=12..16` and ALREADY fires `l2q`/`l2k`. At `T=9..63`, `gated_delta_net.metal` recomputes L2 norm redundantly across `32x-128x` threadgroups/head inside the `t` loop, hurting performance. Keep `T <= 8` (only test `<= 16` if benchmarking DFlash-16 verify). |
| Shader-driven peer collectives at small-batch decode | Radiance / Exabit XGMI study | Rejected by both Bellows (`~600 us/16 KiB`) and Exabit XGMI report section 7; live 2D sweep confirms One-Shot F16 wins by `+33%` at `pp16` and `+15%` at `pp32`. |
| Port HIP `dp4a` / `Q8_1` activation quant / inline GCN DPP asm / `MMVQ_MAX_BATCH_SIZE=16` | Exabit `mx-llama.cpp` | Metal lacks `dp4a` and inline GCN asm; Exabit themselves reverted `MMVQ_MAX_BATCH_SIZE 16 -> 8` (`f43d7c274`). |
| Replace `rs_replay` with snapshot ring or adopt `FP8` KV for speed | Exabit `mx-llama.cpp` | Snapshot ring costs 4x recurrent RAM; `FP8` KV halves decode throughput on `gfx906`. |
| KDA chunk-64 WY (`G=128`) & Radiance 2-kernel GDN (`A7`) | C5 campaign | Implemented, tested (`103/103` PASS), and reverted: `1.19x-2.73x` slower (KDA WY without WMMA) and `1.06x-2.06x` slower (`A7` vs upgraded 3-kernel chunk-64). |
| Unfused MoE `gate_up + act` without interleaved weight repacking | C6 campaign | Implemented, tested (`58/58` PASS), and dropped: `-0.3%..-2.7%` due to 4096B L1/HBM2 row-buffer aliasing on `gfx906`. |
| Cold PLE `O_DIRECT` I/O port or FP8/MXFP4 conversion of existing GGUFs | Radiance audit | Cold macOS tests proved queue-depth parallelism + small cache beat `O_DIRECT`; target GGUFs already run native `Q4_K`/`Q6_K`/`IQ4_NL`/`NVFP4`/`MXFP4`. |
