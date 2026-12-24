# Instructions for bellows-server

`bellows-server` is a standalone fork of `llama.cpp` integrating ToshLLM patches and custom AMD Radeon Pro Vega II Duo (`gfx906`, Metal wave64) single-die and 4-die tensor-parallel optimizations for Intel Mac Pro (`MacPro7,1`).

If `AGENTS.local.md` exists at the repository root, read it. It holds local user instructions (git-ignored) and takes precedence over this file.

---

## Git and Workflow Rules

- Ask the user for confirmation before each of these actions: `git commit`, `git push`, `gh pr create`, `gh pr comment`, `gh pr review`, `gh issue create`, `gh issue comment`.
- In commit messages, use `Assisted-by: <assistant name>`. Do NOT use `Co-authored-by:`.
- Keep commits concise and focused on one logical change.
- Before committing, check `git status`, `git diff --check`, and remove any stray files (notes, debug scripts, logs, temporary outputs).
- After every successful performance or capability update, update the benchmarks section in `README.md` with the verified results.
- Maintain the cross-model optimization matrix in `docs/optimization-matrix.md` throughout optimization and model-testing campaigns, recording for every optimization:
  - Which architectures exercise the kernel.
  - Which quantizations benefit.
  - CPU fallback counts and graph splits.
  - Per-die VRAM utilization.
  - Prefill and decode improvements.
  - Numerical correctness and regression results.
  - Remaining performance bottlenecks.

## Hardware and Testing Rules (MacPro7,1 / 4x Vega II Duo)

- Run GPU tests and benchmarks strictly sequentially (never run two GPU processes concurrently).
- Pin single-die tests and benchmarks to headless GPU 3 via `GGML_METAL_DEVICE_INDEX=3` (avoid stressing display-attached GPU 0).
- When running `test-backend-ops`, always pass narrow explicit `-o` and `-p` filters.
- For 4-die tensor-parallel runs, use `GGML_METAL_DEVICES=4 -sm tensor -ngl 99 -fa 1` (add `-ctxcp 0` for clean Qwen4 timing runs).
- Always pass `-no-cnv < /dev/null` when invoking `llama-completion` non-interactively so it does not block in `console::readline()`.
- Never run broad scans over `/Volumes/*` (external mounts can hang).

## Build

Standard Release build (CLI, server, tools, tests, embedded Metal shaders, dynamic MoE, no web UI):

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

## Code Style

- Use strictly ASCII characters in code, comments, and docs (avoid emdashes, unicode arrows, multiplication signs, or ellipses; use `-`, `->`, `x`, `...`).
- Do not split lines mid-sentence or hard-wrap comments to a fixed column width.
- Keep comments concise (1-2 lines) and only where code is not self-explanatory; do not reference the current chat or task in comments.
- Do not add redundant comments to code copied from elsewhere.
- `llama.cpp` uses its own Jinja engine in `common/jinja` (not Minja).

Commit message style:

```
metal : concise summary of the change

Assisted-by: MODEL-NAME
```

## Local References

- [docs/optimization-matrix.md](docs/optimization-matrix.md)
- [docs/optimization-roadmap.md](docs/optimization-roadmap.md)
- [docs/build.md](docs/build.md)
- [docs/multi-gpu.md](docs/multi-gpu.md)
- [docs/speculative.md](docs/speculative.md)
- [docs/development/HOWTO-add-model.md](docs/development/HOWTO-add-model.md)
- [tools/server/README.md](tools/server/README.md)
- [common/jinja/README.md](common/jinja/README.md)
