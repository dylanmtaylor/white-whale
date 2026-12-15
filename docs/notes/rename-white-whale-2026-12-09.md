<!-- status: record
conclusion: Staged White Whale rename: stages 1/1b merged and GPU-validated; stages 2/3 (image, service/container, crate/binary/library, x-ww headers) implemented and CPU-validated, GPU switch and the prefix-tier and checkout moves pending. 2026-12-15: every deprecated alias retired (docs/names.md).
link: ../../benchmarks/reports/ww-env-validation-20261209.md
-->
# White Whale rename: staged plan (2026-12-09)

The native Rust + CUDA DeepSeek V4.1 Flash TP2 engine is now named **White Whale**. This
document stages the rename so that no step changes serving behaviour without a GPU validation,
and so that names other tools depend on (model ids, LiteLLM routes, the served model name) are kept,
and the flags are renamed with an alias (`WW_*`, legacy `DS4_*` still read; stage 1b).

| Stage | Scope | Status |
|---|---|---|
| 1 | Branding in code-adjacent text, `engine` field in `/metrics` and the boot line, image label, alias-tag script | Merged and GPU-validated 2026-12-09 ([validation](../../benchmarks/reports/ww-env-validation-20261209.md)); alias tags `white-whale:latest` and `white-whale:ww-env-6c3a5e2` set |
| 1b | Environment prefix `DS4_*` → `WW_*` for every flag, legacy names kept as a deprecated alias | Merged and GPU-validated 2026-12-09 ([validation](../../benchmarks/reports/ww-env-validation-20261209.md)); production runs `ds4-flash-rs:ww-env-6c3a5e2` (`ww-env-latest`) |
| 2 | `white-whale:` image tags as the primary name; compose service/container `white-whale` (harness `white-whale-bench`); model-cli template/container | Merged; switched to production 2026-12-09 ([report](../../benchmarks/reports/rename-switch-20261209.md)): container `white-whale` on `white-whale:013676d` (= `white-whale:latest` = `ds4-flash-rs:ww-env-latest`), hashes = r82 ([Stage 2](#stage-2-image-name-service-and-container-names-implemented)) |
| 3 | Crate/binary/library `white-whale` / `libwhitewhale.a`, `x-ww-*` headers, warm-tier root, name checker | Merged; switched to production 2026-12-09 ([report](../../benchmarks/reports/rename-switch-20261209.md)): rebuilt, identity = r82, `x-ww-*` + `x-ds4-*` headers seen, prefix tier moved to `~/.cache/white-whale/prefix` (503 snapshots kept, `WW_HOST_PREFIX_DIR` in `~/llm/models/.env`). Checkout directory renamed to `~/llm/white-whale` 2026-12-10 (5b done) ([Stage 3](#stage-3-crate-binary-library-implemented)) |

## Never renamed (all stages)

| Identifier | Why it stays |
|---|---|
| Served model name `DeepSeek V4.1 Flash` (`src/api.rs` `MODEL_NAME`, `/v1/models` `id`, the `--served-model-name` check at `src/main.rs:156`) | Client and LiteLLM compatibility. |
| LiteLLM route names `DeepSeek V4.1 Flash (Rust TP2)`, `DeepSeek V4.1 Flash Rust (deepseek)`, `DeepSeek V4.1 Flash Rust (openai)` | Clients (Claude Code, omp, Pi, cron jobs) select by these names; LiteLLM spend logs key on them. |
| ~~`DS4_*` environment prefix~~ | Superseded by a user decision on 2026-12-09: the prefix IS renamed to `WW_*` (stage 1b), with `DS4_*` kept as a deprecated alias so recorded arm strings and old env files still work. Reports and raw results keep the names they were run with. |
| C preprocessor macros `DS4_RECIPE_PREFILL`, `DS4_FLASHINFER_PREFILL` (`-D` in `build.rs`), `DS4_MXFP8_TILES_ONLY`, `DS4_SELECTION_FIXTURE` | Compile-time macros, not environment variables (two share an env flag's spelling). `tools/env_rename.py` skips preprocessor lines, `-D` and the macro-only names. |
| ~~Native library `libds4.a`~~ | Renamed in stage 3 (`libwhitewhale.a`, `static=whitewhale`); internal, nothing outside the build and `tests/run_moe_pressure.sh` (which takes the path) used it. |
| Native C symbols `ds_*` / `ds4_*` and the snapshot magic `DS4KV004` | Binary compatibility: the prefix-tier and drafter-window files on disk are read by magic, and the symbols are the native ABI between `libwhitewhale.a`, the Rust externs and the standalone CUDA tests. Renaming buys nothing and would orphan every stored tier. Intentional, permanent. |
| Host cache dirs `~/.cache/ds4-flash-rs/prefix` (`compose.yml:124`, model-cli template line 184, `docs/serving.md:11`, `DS4_HOST_PREFIX_DIR` in `docs/engine.md`) and the in-container default `ds4-flash-rs/live` (`src/swap.rs:119`) | They hold the restart-persistent KV and drafter windows. Renaming orphans the stored prefixes (cold re-prime, ~180 s for six clients) and leaves the old data on `/home`. Stage 3 decision: the compose/template default stays here for one release cycle; migrate with `mv` (Stage 3 below), the next release switches the default to `~/.cache/white-whale/prefix`. The in-container live-swap fallback became `white-whale/live` (production sets `WW_PREFIX_DIR`, so it never used it). |
| `ds4-*` worktree names, `ds4-gdb:local` sidecar, the GPU lock `/tmp/ds4-gpu-job.lock` | Tooling names; the lock must stay shared between old and new harness checkouts. (The compose service/container names were renamed in stage 2.) |
| Winnow, LiteLLM, SearXNG | Unaffected. |

## Inventory (taken on `origin/main` before stage 1)

Command: `rg -n 'ds4-flash-rs|dsv41-flash-rust' --glob '!benchmarks/results/**'`; counts per file
(`rg -c`, cross-checked with `git grep -c` on `origin/main`). `rg` skips hidden files, so it
reports 144 files / 341 matches in the engine repo; the hidden `.dockerignore` (1 match, and it
matters for stage 3) is added below.

### Engine repo: 145 files, 342 matches

Excluded: `benchmarks/results/**`, 1,737 matching lines. Raw results and reports are historical
records: the image tags there name the images that were actually measured and are never rewritten.

Code, build, deploy, harness, tests and top-level files (30 files, 82 matches):

| File | Matches |
|---|---:|
| `benchmarks/experiment-ledger.md` | 14 |
| `README.md` | 7 |
| `benchmarks/harness/hang/hang_stacks.sh` | 6 |
| `tests/test_warm_bracket.py` | 6 |
| `benchmarks/harness/clear_mode3_hang.sh` | 5 |
| `benchmarks/harness/confidence_trace_boot.sh` | 5 |
| `benchmarks/harness/lib.sh` | 5 |
| `benchmarks/harness/README.md` | 4 |
| `Dockerfile` | 3 |
| `TODO.md` | 3 |
| `benchmarks/harness/hang/sidecar_dump.sh` | 2 |
| `benchmarks/harness/perf_capture.sh` | 2 |
| `benchmarks/harness/warm_bracket.sh` | 2 |
| `compose.yml` | 2 |
| `benchmarks/harness/nsys.yml` | 1 |
| `Cargo.lock` | 1 |
| `Cargo.toml` | 1 |
| `deploy/profiles/agentic.yml` | 1 |
| `deploy/profiles/c1-optimized.yml` | 1 |
| `deploy/profiles/coding.yml` | 1 |
| `deploy/profiles/cold-prefill.yml` | 1 |
| `deploy/profiles/concurrent-coding.yml` | 1 |
| `deploy/profiles/decode-optimized.yml` | 1 |
| `deploy/profiles/decode-round2.yml` | 1 |
| `deploy/profiles/expert-cache-lfu.yml` | 1 |
| `deploy/profiles/recipe-prefill.yml` | 1 |
| `deploy/profiles/shared-prefix-lfu.yml` | 1 |
| `deploy/profiles/tp2-prefill.yml` | 1 |
| `.dockerignore` | 1 |
| `src/swap.rs` | 1 |

Design docs under `docs/` (35 files, 72 matches):

| File | Matches |
|---|---:|
| `docs/notes/c6-host-path-2026-12-06.md` | 8 |
| `docs/notes/decode-warmup-2026-12-05.md` | 8 |
| `docs/notes/candidate-r68-2026-12-05.md` | 3 |
| `docs/notes/confidence-gate-policy-2026-12-07.md` | 3 |
| `docs/notes/eager-side-contexts-2026-12-07.md` | 3 |
| `docs/notes/prompt-arrival-order-2026-12-08.md` | 3 |
| `docs/notes/prompt-order-v2-2026-12-08.md` | 3 |
| `docs/notes/speculation-acceptance-study-2026-12-07.md` | 3 |
| `docs/notes/decode-step-graphs-2026-12-05.md` | 2 |
| `docs/notes/dense-grouped-launches-2026-12-07.md` | 2 |
| `docs/notes/expert-epilogue-2026-12-07.md` | 2 |
| `docs/notes/expert-grid-fit-2026-12-07.md` | 2 |
| `docs/notes/fetch-hiding-2026-12-06.md` | 2 |
| `docs/notes/flash-mla-lse-stride-fix-2026-12-05.md` | 2 |
| `docs/notes/prefill-copy-hiding-2026-12-08.md` | 2 |
| `docs/notes/prefill-scratch-recovery-2026-12-08.md` | 2 |
| `docs/notes/prompt-owner-rebalance-2026-12-08.md` | 2 |
| `docs/notes/scorer-epilogue-2026-12-07.md` | 2 |
| `docs/notes/stable-dot-ws-2026-12-07.md` | 2 |
| `docs/notes/c1-levers-2026-12-06.md` | 1 |
| `docs/notes/decode-graph-stage-bc-2026-12-06.md` | 1 |
| `docs/notes/development-history.md` | 1 |
| `docs/notes/drafter-host-time-2026-12-05.md` | 1 |
| `docs/engine.md` | 1 |
| `docs/notes/expand-prepare-v2-2026-12-07.md` | 1 |
| `docs/notes/nowait-arena-audit-2026-12-05.md` | 1 |
| `docs/notes/nowait-lfu-touch-2026-12-06.md` | 1 |
| `docs/notes/prefill-profile-2026-12-08.md` | 1 |
| `docs/notes/prompt-buffer-release-2026-12-06.md` | 1 |
| `docs/notes/prompt-lanes-2026-12-08.md` | 1 |
| `docs/notes/qkv-prep-fuse-2026-12-07.md` | 1 |
| `docs/notes/r4-9-hop-fusion-2026-12-06.md` | 1 |
| `docs/serving.md` | 1 |
| `docs/testing.md` | 1 |
| `docs/notes/upload-stream-2026-12-07.md` | 1 |

Reports under `benchmarks/reports/` (80 files, 188 matches; historical, stay as written):

| File | Matches |
|---|---:|
| `benchmarks/reports/e3-e4-20261205.md` | 7 |
| `benchmarks/reports/lse-stride-fix-validation-20261205.md` | 7 |
| `benchmarks/reports/r3-spec-k-solo-20261206.md` | 7 |
| `benchmarks/reports/candidate-r68-flags-20261205.md` | 6 |
| `benchmarks/reports/r70-c1-levers-20261206.md` | 5 |
| `benchmarks/reports/r71-collect-rows-20261206.md` | 5 |
| `benchmarks/reports/f9-graph-stage-bc-20261206.md` | 4 |
| `benchmarks/reports/lazy-capacity-gates-20261205.md` | 4 |
| `benchmarks/reports/local-vllm-prefill.md` | 4 |
| `benchmarks/reports/r3-kernels-20261206.md` | 4 |
| `benchmarks/reports/r69-early-staging-fetch-split-20261206.md` | 4 |
| `benchmarks/reports/r72-direct-staging-20261206.md` | 4 |
| `benchmarks/reports/r73-host-upload-argmax-20261207.md` | 4 |
| `benchmarks/reports/r74-trace-scorer-alloc-20261207.md` | 4 |
| `benchmarks/reports/r78-quality-prefill-20261208.md` | 4 |
| `benchmarks/reports/r81-oom-fix-arrival-v2-20261208.md` | 4 |
| `benchmarks/reports/c46-round3-20261127.md` | 3 |
| `benchmarks/reports/e0-e2-20261205.md` | 3 |
| `benchmarks/reports/f1-f3-peer-ring-meminfo-20261206.md` | 3 |
| `benchmarks/reports/f8-f2b-20261206.md` | 3 |
| `benchmarks/reports/prefix-discovery-round54.md` | 3 |
| `benchmarks/reports/quality-r68c-20261206.md` | 3 |
| `benchmarks/reports/r3-speculation-c1-20261206.md` | 3 |
| `benchmarks/reports/r76-gate-policy-contexts-20261207.md` | 3 |
| `benchmarks/reports/r77-warm-kernels-20261207.md` | 3 |
| `benchmarks/reports/r79-exactness-v3-20261208.md` | 3 |
| `benchmarks/reports/r82-prefill-kernels-20261208.md` | 3 |
| `benchmarks/reports/round60-production-profile.md` | 3 |
| `benchmarks/reports/agent-followups.md` | 2 |
| `benchmarks/reports/arena-ab-20261205.md` | 2 |
| `benchmarks/reports/attention-topk.md` | 2 |
| `benchmarks/reports/decode-round-1.md` | 2 |
| `benchmarks/reports/decode-round-2.md` | 2 |
| `benchmarks/reports/drafter-inputs.md` | 2 |
| `benchmarks/reports/e0-r68c-c1-20261205.md` | 2 |
| `benchmarks/reports/expert-cache.md` | 2 |
| `benchmarks/reports/f2-nowait-arena-20261205.md` | 2 |
| `benchmarks/reports/full-native-vs-vllm-20261204.md` | 2 |
| `benchmarks/reports/minimal-slot-fence-vs-latest-20261204.md` | 2 |
| `benchmarks/reports/paired-index.md` | 2 |
| `benchmarks/reports/peer-lifetime-round67-followup-20261204.md` | 2 |
| `benchmarks/reports/r4-1-tp-dense-20261206.md` | 2 |
| `benchmarks/reports/r75-kernel-levers-20261207.md` | 2 |
| `benchmarks/reports/release-trace-20261204.md` | 2 |
| `benchmarks/reports/release-trace-coding-20261205.md` | 2 |
| `benchmarks/reports/release-trace-core-20261205.md` | 2 |
| `benchmarks/reports/shared-prefix.md` | 2 |
| `benchmarks/reports/single-client-decode.md` | 2 |
| `benchmarks/reports/tool-return.md` | 2 |
| `benchmarks/reports/visible-answer-round60.md` | 2 |
| `benchmarks/reports/vllm-comparison-base-state-20261129.md` | 2 |
| `benchmarks/reports/alloc-flags-coding-20261205.md` | 1 |
| `benchmarks/reports/checkpoint-qualification-round52.md` | 1 |
| `benchmarks/reports/cold-prefill-optimization.md` | 1 |
| `benchmarks/reports/cold-prefix-rows-round62.md` | 1 |
| `benchmarks/reports/concurrent-edits.md` | 1 |
| `benchmarks/reports/cpu-experts.md` | 1 |
| `benchmarks/reports/default-profile-headline-20261127.md` | 1 |
| `benchmarks/reports/expert-shard-eviction-20261127.md` | 1 |
| `benchmarks/reports/expert-transfers.md` | 1 |
| `benchmarks/reports/f2-resident-nowait-20261205.md` | 1 |
| `benchmarks/reports/idle-prefill-round45.md` | 1 |
| `benchmarks/reports/kernel-scratch-round67.md` | 1 |
| `benchmarks/reports/pi-coding.md` | 1 |
| `benchmarks/reports/plain-scratch-round66.md` | 1 |
| `benchmarks/reports/prefill-parity-round55.md` | 1 |
| `benchmarks/reports/prefix-fix-benchmark-20261127.md` | 1 |
| `benchmarks/reports/profile-coding-404k-20261205.md` | 1 |
| `benchmarks/reports/r80-prefill-round-20261208.md` | 1 |
| `benchmarks/reports/round8-20261129.md` | 1 |
| `benchmarks/reports/rounds14-17-20261129.md` | 1 |
| `benchmarks/reports/scratch-headroom-round56b.md` | 1 |
| `benchmarks/reports/scratch-margin-round50.md` | 1 |
| `benchmarks/reports/scratch-preflight-round51.md` | 1 |
| `benchmarks/reports/scratch-threshold-round56.md` | 1 |
| `benchmarks/reports/slot-pool-internal-deps-20261204.md` | 1 |
| `benchmarks/reports/stream-gaps-round57.md` | 1 |
| `benchmarks/reports/vllm-comparison-20261129.md` | 1 |
| `benchmarks/reports/vllm-gap-coding-20261205.md` | 1 |
| `benchmarks/reports/xid-scratch-cache-20261204.md` | 1 |

### ~/llm, outside the engine repo: 7 files, 20 matches

| File | Matches |
|---|---:|
| `BENCHMARKS.md` | 4 |
| `model-cli/templates/models/dsv41-flash-rust.yml` | 4 |
| `models/dsv41-flash-rust.yml` | 4 |
| `model-cli/internal/compose/compose_test.go` | 3 |
| `README.md` | 2 |
| `models.yaml` | 2 |
| `model-cli/internal/templates/templates.go` | 1 |

The generated `lite-llm/litellm_config.yaml` has no match: LiteLLM only sees model names.

## Stage 1: branding only (merged and validated 2026-12-09, [validation](../../benchmarks/reports/ww-env-validation-20261209.md))

Branch `chore/rename-white-whale`. Zero behaviour change, no boot needed; nothing a tool parses
was renamed.

- [x] `Cargo.toml:6`: `description = "White Whale: ..."`. Package name unchanged, `Cargo.lock` unchanged.
- [x] `Dockerfile:2-3`: `LABEL org.opencontainers.image.title="White Whale"` plus a description. Metadata only: the next build gets a new image id with the same binary.
- [x] `src/api.rs:47-49`: `pub const ENGINE_NAME: &str = "White Whale"`. `MODEL_NAME` stays `"DeepSeek V4.1 Flash"`; `/v1/models` is unchanged (`owned_by: "local"`).
- [x] `src/api.rs:470-471,588`: `/metrics` gains a top-level `"engine": "White Whale"`. Consumers checked: the `tools/*.py` clients read named keys, and `benchmarks/harness/warm_bracket.py` `metrics_delta` skips non-numeric values.
- [x] `src/api.rs:766`: boot line `serving DeepSeek V4.1 Flash on <addr> (engine: White Whale)`. It still starts with `serving`, which is all that `benchmarks/harness/lib.sh:57` and `warm_bracket.sh:200` match (`grep -q "^serving"`); model-cli does not parse it.
- [x] `src/api.rs:2060`: the metrics unit test asserts the `engine` field.
- [x] `docs/engine.md:3`, `benchmarks/harness/README.md:3`, `deploy/profiles/README.md:3`: one intro sentence each, naming White Whale and pointing here. `deploy/` has no other README. The top-level `README.md`, `BENCHMARKS.md` and `docs/notes/benchmark-history.md` belong to the comparison work and were not touched.
- [x] `deploy/tag-alias.sh`: tags an existing image as `white-whale:<tag>` and `white-whale:latest` (default source `ds4-flash-rs:tp2-r82-20261208`, giving `white-whale:tp2-r82-20261208`). It only adds tags; `DRY_RUN=1` prints the commands. **Not run yet.** Run on the host with `env -u SHELLOPTS bash deploy/tag-alias.sh`; this is safe while the server runs because tags share the image id.

Validation (CPU only, `CUDA_VISIBLE_DEVICES=`, `CUDA_HOME=/usr/local/cuda`,
`DS4_FLASHINFER_DIR=~/.cache/flashinfer-946200de-handoff`, `CARGO_TARGET_DIR=/tmp/ds4-rename-target`):

- `cargo check --all-targets`: passes.
- `cargo test --release --locked --features recipe-prefill,flashinfer-prefill --bin ds4-flash-rs api::`: 26 passed, including `metrics_carry_the_runtime_flag_generation_and_block` with the new `engine` assertion. (A debug `cargo test` without features fails to link on missing native `ds_recipe_*`/`ds_cold_*` symbols; this diff touches no native code, and `docs/testing.md` documents release builds.)
- `python3 -m unittest discover -s tests -p 'test_*.py'`: 99 tests OK.
- `bash -n deploy/tag-alias.sh` and a `DRY_RUN=1` run.
- `sk-` secret grep over the diff: clean.

The first image built from this branch shows the change in its boot log (`docker logs <c> 2>&1 | grep '^serving'`) and in `/metrics | jq .engine`.

## Stage 1b: env prefix `DS4_*` → `WW_*` (implemented, GPU-validated 2026-12-09)

User decision (2026-12-09): every engine environment variable is renamed from `DS4_X` to `WW_X`.
`DS4_X` stays readable as a deprecated alias, so old env files, shell exports and recorded arm
strings keep working. Only variable NAMES change: the crate/binary `ds4-flash-rs`, `libds4.a`, the
`ds_*`/`ds4_*` native functions, image tags, the model-cli id `dsv41-flash-rust`, the
`~/.cache/ds4-*` directories, `ds4-gdb:local`, file magics (`DS4KV004`, ...), the C preprocessor
macros (see "Never renamed") and the LiteLLM settings are unchanged.

### Inventory

Counted with `tools/env_rename.py --check` (tracked + untracked, not ignored; tokens are
`DS4_[A-Z0-9][A-Z0-9_]*`, the `DS4_*` wildcard and a `^DS4_` regex anchor).

| | Before | After |
|---|---:|---:|
| Engine repo, in scope (everything except the exclusions below) | 7,033 tokens in 216 files, 382 distinct names | **0** |
| Historical, never edited: `benchmarks/reports/`, `benchmarks/results/`, `benchmarks/agent-followups/measurements/`, `benchmarks/micro/first-revision.patch` | 2,393 files | unchanged |
| `README.md` (6 tokens; env names only, converted after review to limit the merge conflict with the benchmark write-up) | 6 | 0 |
| Owned by the benchmark write-up (not touched here): `BENCHMARKS.md`, `docs/notes/benchmark-history.md` | — | done at merge: `BENCHMARKS.md` converted; `docs/notes/benchmark-history.md` kept verbatim as a historical record (exempt in `tools/env_rename.py`) |
| The alias itself (helpers, their tests, the pre-rename `tests/fixtures/production.ds4.env`, this document) | — | 202 tokens in 9 files, on purpose |
| ~/llm: `model-cli/templates/models/dsv41-flash-rust.yml` | 164 lines | 0 |
| ~/llm: generated `models/dsv41-flash-rust.yml` | 163 lines | unchanged until the GPU step runs `go run . sync` |
| ~/llm: model-cli Go code | 0 (no `DS4_` reference; no `CUDA_\|DS4_` env filter exists) | 0 |
| ~/llm: `BENCHMARKS.md` (3), `patches/lil-runtime/launcher.py` (3, a different stack's `DS4_OMP_NUM_THREADS`) | — | not this engine's flags / owned elsewhere |

Read sites after the change: 389 Rust reads through `crate::env::{var, var_os, flag}`, 40 native
reads through `ds_getenv_flag`, 3 build-time variables through `build_var`, 4 Python reads through
`ww_env.get`, and the bash drivers through `ww_env_import`. Registry (`src/env_registry.rs`): 315
read flags, 15 names that only deploy files set (`UNREAD`: compose interpolation such as
`WW_TP2_IMAGE`, retired settings such as `WW_MIXED_PREFILL_TURNS`), 6 test fixture names.

### Alias semantics (identical in every language)

- `WW_X` set: its value is used. `WW_X` unset and `DS4_X` set: the `DS4_X` value is used and
  `env: DS4_X is deprecated, use WW_X` is logged ONCE per variable per process.
- Both set and equal: the same deprecation line. Both set and different: the `WW_X` value wins and
  `env: warning: WW_X and DS4_X are both set and differ; using WW_X (DS4_X is deprecated)` is
  logged once. Values are never logged.
- Names outside the prefix (`CUDA_VISIBLE_DEVICES`, `HOME`, ...) pass through unchanged.
- Engine boot: `env::normalize_process_env()` is the first statement of `main` (single-threaded):
  every `DS4_*` variable in the process environment is logged once, exported under its `WW_`
  name when that is unset, and then removed (review fix: the native helper logged a second line
  for ~33 natively read production flags while `DS4_X` stayed set). From then on every Rust and native reader sees `WW_X`, so the boot log
  has exactly one line per legacy variable, never one per step, and the native fallback never fires
  in the server (it exists for the standalone native tests).
- `/admin/flags`: GET, `/metrics` `runtime_flags` and every answer report `WW_*` names. A POST may
  use `DS4_X`; it is normalised to `WW_X` (if one body names both spellings, the `WW_X` entry wins).
  The decode arena v2 allow-list and the class-A registry use the `WW_` names.

### Helpers (the only places that know the legacy prefix)

| Language | Helper | Notes |
|---|---|---|
| Rust | `src/env.rs`: `var`, `var_os` (drop-ins for `std::env::*`), `flag`, `resolve` (pure), `message`, `normalize_process_env`, `legacy_name`, `canonical_name` | std-only, so `build.rs` and `tests/hop_fusion_stage0.rs` include it by `#[path]`. Every `std::env::var(_os)` in `src/` now calls `crate::env::*`. |
| Build script | `build.rs` `build_var(name)` over `src/env.rs` | `WW_FLASHINFER_DIR`, `WW_CUDA_ARCH`, `WW_RECIPE_DIR`; `rerun-if-env-changed` for both spellings; a legacy hit is a `cargo:warning`. |
| C/CUDA | `native/env_flag.cuh`: `const char *ds_getenv_flag(const char *ww_name)` derives `DS4_<rest>` | header-only (included by `release_trace.cuh`, which `build.rs` pre-includes, and explicitly by every reader file), so `tests/moe_pressure.cu`, `tests/pooled_lifetime.cu` and `tools/check_prompt_selection.cu` need no extra link symbol. |
| Python | `tools/ww_env.py`: `get`, `resolve`, `normalize` (arm specs, POST bodies), `canonical_name` | `warm_bracket.py` (env reads; arm specs `X:DS4_A=1` become `WW_A`), `mock_engine.py` (POST aliases), `benchmarks/pi-edit/pressure_capture.py`. |
| bash | `tools/ww_env.sh`: `ww_env_import`, `ww_env_kv` | `lib.sh` imports on source and maps every `ENV=VAL` argument; `warm_bracket.sh`, `confidence_trace_boot.sh`, `clear_mode3_hang.sh`, `hang/hang_*.sh` import at the top. A legacy export is copied to `WW_X` and un-exported, so children (compose, the container) see only `WW_*`. |

Tooling: `tools/env_rename.py FILE|-` converts env files, compose `environment:` blocks, export
lists, arm strings and prose (`-i` in place, `--reverse` back to `DS4_` for a pre-rename image);
`--check [ROOT]` lists the remaining tokens outside the exclusions above (exit 1 if any). A line
containing `ww-env: legacy` keeps its legacy names (used for the `^DS4_` leak check in the
env dumps of `warm_bracket.sh` / `confidence_trace_boot.sh`). The historical r75 gate template
(`warm_bracket.py gate_script`) and the r3-kernels scripts (`clear_mode3_hang.sh`) are copied
through `env_rename.py`, so the copies speak `WW_*`.

### Guards and tests

- `src/env_registry/tests.rs`: every quoted `"WW_*"` literal in `src/`, `native/`, `build.rs`,
  `tests/*.{rs,cu}`, `tools/*.cu` must be in `FLAGS` (or a fixture) and every registered flag must
  still be read; no `std::env::var` in `src/` outside `src/env.rs`, no `getenv(` in native code
  outside `env_flag.cuh`, no direct `env::var("WW_` in `build.rs`, no `"DS4_*"` literal anywhere
  (a probe file with one bypass of each kind fails both tests). `old_and_new_production_env_resolve_identically`
  parses the pre-rename `tests/fixtures/production.ds4.env` (verbatim copy) and today's
  `benchmarks/harness/production.env`: same keys after mapping, every key known, and every
  registered flag resolves to the same value from either file (legacy source for the old file,
  canonical for the new). `runtime_flags_and_arena_audit_agree_on_both_files`: the `/admin/flags`
  store boot values and snapshot and the decode arena v2 refusal are identical for both files.
- `src/env.rs` tests (resolution table, messages, process fallback + normalisation), and
  `runtime_flags::tests::legacy_names_in_a_post_are_normalised_aliases`.
- `tests/test_ww_env.py`: Python helper, bash helper (subprocess), arm-spec aliases,
  `env_rename.py` round trip `production.ds4.env` ⇄ `production.env` byte for byte, macro/identifier
  preservation, `--check` clean, no direct `os.environ` read of a flag outside `ww_env.py`, every
  bash script that reads `WW_*` imports the alias. `tests/test_warm_bracket.py`: an image without
  the `io.whitewhale.env-prefix` label is refused before any destructive docker call.
- ~/llm: `model-cli/internal/templates/templates_test.go` asserts the template carries no legacy
  name and keeps the non-env `ds4-*` names.

### Compatibility traps

1. **A pre-rename image ignores every `WW_*` setting** and would boot on engine defaults. The
   Dockerfile now labels images `io.whitewhale.env-prefix=WW_`; `lib.sh server_up` and
   `warm_bracket.sh` refuse an image without the label. Run old images with the pre-rename
   checkout's own harness (`git worktree add /tmp/ds4-pre-ww 627e0f7`; `WT=` only swaps the
   `tools/` checkout and does not help), or convert the env with `tools/env_rename.py --reverse`.
   `deploy/profiles/tp2-prefill.yml` now defaults to the alias `ds4-flash-rs:ww-env-latest`
   (it defaulted to the pre-rename `tp2-r77-20261207`), so a hand-run compose without
   `WW_TP2_IMAGE` gets a `WW_` image or fails on a missing tag.
2. **Production order matters.** The ~/llm template names the stable alias
   `ds4-flash-rs:ww-env-latest` together with the `WW_*` env. **Merge ~/llm `chore/ww-env-prefix`
   only after `docker image inspect ds4-flash-rs:ww-env-latest` succeeds** (build step 0 below):
   otherwise the next `model-cli sync` + `switch` (or a harness `restore_production`) fails at
   `compose up` and leaves production down. Do not point the template back at
   `tp2-r82-20261208` while it uses `WW_*`: r82 would boot on engine defaults.
3. Host shell exports used for compose interpolation (`${WW_X:-default}`) must use the new names
   when compose is run by hand: compose interpolation bypasses the alias, so an exported `DS4_X`
   is silently ignored there (the harness maps legacy exports itself). Before a hand-run
   `docker compose up`, check with
   `env | grep -q '^DS4_' && echo "legacy DS4_* exports are ignored by compose; run: export \$(env | grep '^DS4_' | python3 tools/env_rename.py -)"`.
   Inside the container no extra guard is needed: a `DS4_*` name that does reach the engine (e.g.
   an old env file or `environment:` block) is logged at boot, one `env: ... is deprecated` line
   each, and still applied.
4. Historical scripts under `benchmarks/results/` (`arm.sh`, `check.py`) match `DS4_` in env dumps
   and logs; run them only through the converting copies above, or on pre-rename images.
5. `benchmarks/harness/override.yml` was regenerated: same settings, `RAYON_NUM_THREADS` now sorts
   before the `WW_*` block.

### CPU validation (2026-12-09)

The registry guard tests (and the whole binary test suite) link the native library and only
build with the features on: `cargo test --release --features recipe-prefill,flashinfer-prefill`
(a plain `cargo test` fails to link on the `ds_cold_*` / `ds_recipe_*` symbols; pre-existing).

- `CUDA_VISIBLE_DEVICES= CUDA_HOME=/usr/local/cuda WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff CARGO_TARGET_DIR=/tmp/ds4-rename-target cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: 429 passed, 102 ignored (GPU) in the binary; 14 passed, 1 ignored in `tests/hop_fusion_stage0.rs`.
- The same with `DS4_FLASHINFER_DIR` instead (build script re-ran on the variable change): same counts; the build prints `warning: ds4-flash-rs@0.1.0: env: DS4_FLASHINFER_DIR is deprecated, use WW_FLASHINFER_DIR`.
- `env -u SHELLOPTS bash tests/run_moe_pressure.sh <libds4.a>`: passes (every case; no deprecation line, the script exports `WW_*`). `ds_getenv_flag` checked standalone with g++: legacy-only, both-differ and canonical cases, one line each over three reads.
- `python3 -m unittest discover -s tests`: 114 tests OK (`tests/test_ww_env.py` new, incl. the gate-script conversion / fail-loud cases and the bash export case; `tests/test_warm_bracket.py` +1).
- `cd ~/llm/model-cli && go test ./...` (worktree): all packages ok (new `internal/templates` test).
- `bash -n` on every touched script, `tools/env_rename.py --check`: 0 remaining; `sk-` grep over both diffs: clean.
- The binary's boot step: `DS4_FOO=1 DS4_SPEC_K=3 WW_SPEC_K=4 ds4-flash-rs --help` prints one deprecation line for
  `DS4_FOO` and one conflict warning for `WW_SPEC_K` before the usage text.

### GPU validation (one new image, two boots; for the GPU owner)

**Run 2026-12-09 on `main` 6c3a5e2: every check passed, hashes identical to r82 in both boots, Xid 519 → 519;
production now runs `ds4-flash-rs:ww-env-latest`** ([report](../../benchmarks/reports/ww-env-validation-20261209.md)). The commands below are the ones that
were run, with the fixes found on the way.

Both boots are started by hand and left up while the checks run; production is stopped once with
`model-cli stop` and restored by an EXIT trap, so a failure anywhere brings it back. The C/C arms
run against the live server with `warm_bracket.py run` (the same code `warm_bracket.sh` uses),
cold prime on an empty prefix tier for both boots so their hashes compare directly. Run each block
in one `env -u SHELLOPTS bash` session.

```bash
# 0. Build (CPU + docker build only). The ww-env-latest alias is what deploy/profiles/tp2-prefill.yml
#    defaults to and what the ~/llm template names: it must exist before ~/llm chore/ww-env-prefix is merged.
E=<engine checkout of main>; cd $E                               # run 2026-12-09 from main 6c3a5e2
TAG=ds4-flash-rs:ww-env-$(git rev-parse --short=7 HEAD)
# deploy/build-image.sh host = the cargo build + root Dockerfile build with the revision label (portability)
nice -n 19 env -u SHELLOPTS CARGO_BUILD_JOBS=6 WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
  WW_RECIPE_DIR=/mnt/models/dsv41-flash-exl3/recipe bash deploy/build-image.sh host $TAG   # prints WW_
docker tag $TAG ds4-flash-rs:ww-env-latest
docker image inspect -f '{{index .Config.Labels "io.whitewhale.env-prefix"}}' ds4-flash-rs:ww-env-latest   # WW_

# 1. Boot 1: WW_ production env (benchmarks/harness/production.env) through the harness lib.
cd $E; export WW_IMAGE=$TAG WW_BENCH_OUT=/tmp/ww-env-boot1
# restore_production, not a bare model-cli switch: it strips the WW_* / setup exports apply_env made (with the
# ~/llm portability template a leaked WW_HOST_PREFIX_DIR / WW_GPUS would override models/.env in production)
model-cli stop; trap 'cd '"$E"'; source benchmarks/harness/lib.sh; server_down; restore_production' EXIT
source benchmarks/harness/lib.sh
server_up WW_STEP_TIMING=1 WW_MOE_STATS=0 || exit 1          # boots, waits for ^serving, leaves it up
docker exec dsv41-flash-exl3 env | grep -c '^DS4_'                # 0
docker exec dsv41-flash-exl3 env | grep -c '^WW_'                 # every production setting
docker logs dsv41-flash-exl3 2>&1 | grep -c 'is deprecated\|both set and differ'   # 0
docker logs dsv41-flash-exl3 2>&1 | grep '(engine: White Whale)'
H=(-H "Authorization: Bearer $API_KEY")                          # never echo the key
curl -s "${H[@]}" localhost:8001/admin/flags | jq -r '.flags|keys[]' | grep -vc '^WW_'           # 0
curl -s "${H[@]}" localhost:8001/metrics | jq -r '.runtime_flags.flags|keys[]' | grep -vc '^WW_' # 0
curl -s "${H[@]}" -H 'content-type: application/json' -d '{"set":{"DS4_SPLIT_ARGMAX":"1"}}' \
  localhost:8001/admin/flags | jq -c .applied                     # {"WW_SPLIT_ARGMAX":"1"}
curl -s "${H[@]}" -X POST localhost:8001/admin/flags/reset >/dev/null
python3 -I benchmarks/harness/warm_bracket.py plan --phases c6,c1,25k,needle C C > $WW_BENCH_OUT/plan.json   # default phases omit the needle
python3 -I benchmarks/harness/warm_bracket.py run --backend docker --plan $WW_BENCH_OUT/plan.json \
  --out $WW_BENCH_OUT --prime cold --prefix-dir $WW_BENCH_OUT/prefix-scratch
python3 -I benchmarks/harness/warm_bracket.py report --out $WW_BENCH_OUT --image $TAG   # C1/C2 hashes == r82
save_log boot1; exit                                             # trap: server_down + production back

# 2. Boot 2: the OLD DS4_ env reaching the container (the engine alias path), same image.
cd $E; export WW_BENCH_OUT=/tmp/ww-env-boot2
for f in compose.yml deploy/profiles/tp2-prefill.yml benchmarks/harness/override.yml; do
  python3 tools/env_rename.py --reverse $f > ${f%.yml}.ds4.yml; done
DC=(docker compose --env-file ~/llm/models/.env -f compose.ds4.yml -f deploy/profiles/tp2-prefill.ds4.yml \
    -f benchmarks/harness/override.ds4.yml)
model-cli stop
trap 'cd '"$E"'; "${DC[@]}" down --timeout 240; rm -f compose.ds4.yml deploy/profiles/tp2-prefill.ds4.yml benchmarks/harness/override.ds4.yml; restore_production' EXIT
source benchmarks/harness/lib.sh; load_key                       # API_KEY; lib.sh's alias import runs BEFORE the legacy exports
mkdir -p $WW_BENCH_OUT/prefix-scratch
set -a; . tests/fixtures/production.ds4.env; set +a              # verbatim pre-rename production.env (DS4_*)
export DS4_TP2_IMAGE=$TAG DS4_HOST_PREFIX_DIR=$WW_BENCH_OUT/prefix-scratch DS4_PLANS_DIR=$PWD/plans \
       DS4_RUN_UID=$(id -u) DS4_RUN_GID=$(id -g) DS4_STEP_TIMING=1 DS4_MOE_STATS=0
"${DC[@]}" up --no-build -d
until docker logs dsv41-flash-exl3 2>&1 | grep -q '^serving'; do
  docker ps -q -f name=dsv41-flash-exl3 | grep -q . || { echo "boot failed"; exit 1; }; sleep 5; done
docker exec dsv41-flash-exl3 env | grep -c '^WW_'                # 0 (the container only has legacy names)
N=$(docker exec dsv41-flash-exl3 env | grep -c '^DS4_'); echo $N
docker logs dsv41-flash-exl3 2>&1 | grep -c 'is deprecated, use WW_'   # == $N: exactly one line per variable
docker logs dsv41-flash-exl3 2>&1 | grep -c 'both set and differ'      # 0
docker logs dsv41-flash-exl3 2>&1 | grep 'is deprecated' | sort | uniq -d | wc -l   # 0 (no duplicate line)
curl -s -H "Authorization: Bearer $API_KEY" localhost:8001/admin/flags | jq -r '.flags|keys[]' | grep -vc '^WW_'  # 0
python3 -I benchmarks/harness/warm_bracket.py plan --phases c6,c1,25k,needle C C > $WW_BENCH_OUT/plan.json   # default phases omit the needle
python3 -I benchmarks/harness/warm_bracket.py run --backend docker --plan $WW_BENCH_OUT/plan.json \
  --out $WW_BENCH_OUT --prime cold --prefix-dir $WW_BENCH_OUT/prefix-scratch
python3 -I benchmarks/harness/warm_bracket.py report --out $WW_BENCH_OUT --image $TAG   # hashes == boot 1 == r82
docker logs dsv41-flash-exl3 > $WW_BENCH_OUT/boot2.server.log 2>&1; exit                  # trap: down + production back
journalctl -k -b | grep -ci xid                                  # unchanged across both boots

# 3. Production: only after ds4-flash-rs:ww-env-latest exists. Merge ~/llm chore/ww-env-prefix, then:
cd ~/llm/model-cli && go test ./... && env -u SHELLOPTS go run . sync && env -u SHELLOPTS go run . sync
git -C ~/llm diff --stat models/dsv41-flash-rust.yml lite-llm/litellm_config.yaml   # model file: DS4_ -> WW_ + image; LiteLLM: no change
model-cli stop; model-cli switch dsv41-flash-rust     # switch alone keeps a running container even when the image changed
docker exec dsv41-flash-rust env | grep -c '^DS4_'                # 0
docker logs dsv41-flash-rust 2>&1 | grep -c 'is deprecated'      # 0
```

On `chore/portability` (docs/notes/portability-2026-12-09.md) the steps above run unchanged: the new
machine-setup names (`WW_GPUS`, `WW_MODEL_DIR`, `WW_CUDA_DIR`, `WW_PORT`, `WW_API_KEY`) are Compose-only
with this workstation's values as defaults; `tools/env_rename.py --reverse` turns them into unset `DS4_*`
names in boot 2, which keeps the same defaults, and the key still comes from `LITELLM_MASTER_KEY` in
`~/llm/models/.env`. The GPU check added there runs in both boots (both see GPUs 1 and 2).

If a run instead goes through `warm_bracket.sh`, its exit trap gzips the server log to
`<out>/session.server.log.gz`: check it with `zgrep -c 'is deprecated' <out>/session.server.log.gz`.

## Stage 2: image name, service and container names (implemented)

Branches `chore/rename-stage2-3` in the engine repo and in `~/llm`. Nothing here touches the running container: the
switch to the new names happens in the GPU session below. Decisions:

| Item | Decision | Deprecated alias kept (one release cycle = until the release after the GPU session below) |
|---|---|---|
| Image name | `white-whale` is the primary repository. `deploy/build-image.sh` without a tag builds `white-whale:<short sha>` and moves `white-whale:latest`; an explicit tag (or `WW_TP2_IMAGE`) gets only that tag, `LATEST=1` also moves the moving tags. Tag drift check after every build (all names one image id). Releases are published as `ghcr.io/theogravity/white-whale:<version>` (`.github/workflows/release-image.yml`, see README "Pull a published image") | `ds4-flash-rs:ww-env-latest` is moved together with `white-whale:latest` by every default build, so pre-rename templates and profiles keep working. Historical `ds4-flash-rs:*` tags are never pruned (reports and arm strings name them) |
| `deploy/tag-alias.sh` | Reversed: tags the pre-rename alias (`ds4-flash-rs:ww-env-latest`, or the names given) from a `white-whale:*` image (default `white-whale:latest`), with the drift check | Retire with the alias |
| Labels | `io.whitewhale.image=white-whale` added to both Dockerfiles; `io.whitewhale.env-prefix=WW_` kept; the harness image gate (`require_ww_image`) is unchanged (label-based) | — |
| Compose defaults | `compose.yml` `image: white-whale:local`; `deploy/profiles/tp2-prefill.yml` `${WW_TP2_IMAGE:-white-whale:latest}`; the ten pinned overlays keep their historical images | — |
| Compose service | `white-whale` in `compose.yml`, every profile and every harness overlay (`override.yml` via `gen_override.py`, `core-compose.yml`, `nsys.yml`, the `confidence_trace_boot.sh` heredoc). The model pack path `/mnt/models/dsv41-flash-exl3` is unchanged (it is the pack's directory, not the service) | Historical copies (r3/r75 gate scripts) are converted on copy: `tools/env_rename.py --services` renames the service key to `white-whale` and other container references to `white-whale-bench`, only when the target worktree's `compose.yml` already has the new service |
| Containers | `white-whale` for this repo's `compose.yml` and for model-cli (template `container_name: white-whale`). The harness engine is **`white-whale-bench`** (`override.yml` `container_name`): with one name for both, the harness could not tell its own engine from production (`warm_bracket.sh` refuses when either runs; `restore_production` would see a leftover bench container as "already running"). `WW_PROD_CONTAINER` defaults to `white-whale` | `dsv41-flash-rust`: the harness (`lib.sh` `PROD_CONTAINERS`, `warm_bracket.sh` `PRODS`) counts it as production and stops it too; model-cli's new `previous_containers: [dsv41-flash-rust]` on the `white-whale` entry recognises it as running, stops/removes it on `stop`/`switch`, and `switch white-whale` replaces it with `white-whale` instead of reporting "already running" |
| model-cli | `white-whale` stays the canonical id; `models/white-whale.yml` is the primary template (real file), `models/dsv41-flash-rust.yml` the symlinked compatibility copy; template `image: ${WW_TP2_IMAGE:-white-whale:latest}` (override in `~/llm/models/.env`, which is untouched); `list` shows the deprecated alias indented and marks a legacy-container match `(legacy container dsv41-flash-rust)` | Alias id `dsv41-flash-rust` (`alias_of: white-whale`, deprecated), the compat compose file, `previous_containers` |
| Harness warm tiers | `~/.cache/ds4-warm-bracket` → `~/.cache/white-whale-bracket` (`PREFIX_ROOT` default); the first real `warm_bracket.sh` run moves an existing old root once, under the GPU lock | — |

The original plan (kept below for the record) had `dsv41-flash-rust` as canonical and the container unchanged; both
were superseded (the model-cli alias shipped the other way round on 2026-12-09, and the container is renamed now).

The GPU session for stages 2 and 3 is [one session below](#gpu-session-stages-2-and-3-one-production-down-window).

### Original stage 2 plan (superseded, kept as written)

Goal: `white-whale:` becomes the primary image name and `model-cli switch white-whale` works,
while every old name keeps working for at least one round.

Checklist:

- [ ] Tag production: `deploy/tag-alias.sh` (stage 1). From the next release on, build with both tags: `docker build -t white-whale:tp2-rNN-<date> -t ds4-flash-rs:tp2-rNN-<date> .` and move both `:latest` tags. After one round, drop `ds4-flash-rs` from the build command only; never `docker rmi` the historical `ds4-flash-rs:*` tags that reports and arm strings reference.
- [ ] Engine `compose.yml:4`: `image: white-whale:local` (local build tag).
- [ ] `deploy/profiles/tp2-prefill.yml:3`: default `${WW_TP2_IMAGE:-white-whale:tp2-r82-20261208}`. Since stage 1b it is the alias `ds4-flash-rs:ww-env-latest`; stage 2 moves it to a `white-whale:` alias. The other ten profiles pin historical images and stay.
- [ ] Harness defaults and examples: `benchmarks/harness/lib.sh:8` (comment), `benchmarks/harness/README.md:22,63`, `confidence_trace_boot.sh:37`, `clear_mode3_hang.sh:38`, `docs/testing.md:36`. `WW_IMAGE` stays required; only defaults and examples change.
- [ ] `~/llm/model-cli/templates/models/dsv41-flash-rust.yml:4`: `image: white-whale:tp2-rNN-<date>`. The service name and `container_name: dsv41-flash-rust` stay.
- [ ] model-cli code change (`~/llm/model-cli`), required before the new entry. Today two entries cannot share one compose file:
  - `sync` would emit a second set of LiteLLM `model_list` entries for the new id. Add an `alias_of: dsv41-flash-rust` field in `internal/config` so that sync emits routes once, under the unchanged names.
  - `list`, `root` and `switch` find the running model by `ContainerName`. Both entries would match, so `list` marks both as running, and `claude`/`omp`/`pi` without a name pick whichever comes first. Resolve aliases to one canonical entry (`white-whale`) and show the other as an alias.
  - `internal/templates/templates.go:20` maps the template file and stays as is (same compose file). `internal/compose/compose_test.go:116-133` keeps its fixture; add tests for alias resolution and single route emission.
- [ ] `~/llm/models.yaml`: add a NEW entry `id: white-whale`, `label: "DeepSeek V4.1 Flash (White Whale)"`, `alias_of: dsv41-flash-rust`, same `compose_file: models/dsv41-flash-rust.yml`. Keep `dsv41-flash-rust` as a deprecated alias with its routes. Do not rename the existing id: the repo rule is to add a separate entry, not rename ids to fit code.
- [ ] `go run . sync` twice (sync writes `litellm_config.yaml` before re-stamping model files), then `./install.sh`.
- [ ] Docs: `~/llm/AGENTS.md` and `~/llm/README.md:91` mention the new id. `BENCHMARKS.md:4` names both tags; coordinate with whoever owns that file.

Risks:

1. Two model-cli entries for one container: LiteLLM gets duplicate routes (identical `model_name`s become a load-balanced pair or fail validation), both entries appear as running, and resolving the default model is ambiguous. Only the `alias_of` code change mitigates this; without it, do not add the entry.
2. Tag drift: `ds4-flash-rs:latest` and `white-whale:latest` can point at different images if a release forgets one. Release check: `docker image inspect -f '{{.Id}}' ds4-flash-rs:latest white-whale:latest` must print the same id twice.
3. Recorded arm strings pin `DS4_IMAGE=ds4-flash-rs:...` (legacy spelling, still accepted by the harness); replaying an old experiment needs the old tag, so old tags are not pruned.
4. Changing the template's image reference makes compose recreate the container on the next `model-cli switch` or `up -d`, even though the image is the same. Do it in a maintenance window (six-client cold prime ~180 s; prefixes persist on disk).
5. Disk-cleanup or prune commands that filter on the repository `ds4-flash-rs` will miss the `white-whale` repository.

GPU validation (needs the GPUs; schedule with whoever owns them):

1. `env -u SHELLOPTS bash deploy/tag-alias.sh`; `docker image inspect -f '{{.Id}}' ds4-flash-rs:tp2-r82-20261208 white-whale:tp2-r82-20261208` prints one id twice.
2. Before switching: `docker exec dsv41-flash-rust env | grep '^WW_' | sort > /tmp/env-old`; save the r82 warm-bracket hashes.
3. `cd ~/llm/model-cli && go test ./... && go run . sync && go run . sync && ./install.sh`; `git -C ~/llm diff lite-llm/litellm_config.yaml` shows no change (same route names, count and `api_base`).
4. `model-cli list`: one running marker; `white-whale` listed, `dsv41-flash-rust` marked as alias.
5. `model-cli switch white-whale`; wait until `docker logs dsv41-flash-rust 2>&1 | grep '^serving'` prints `serving DeepSeek V4.1 Flash on ... (engine: White Whale)`.
6. `docker inspect -f '{{.Config.Image}}' dsv41-flash-rust` is `white-whale:tp2-r82-20261208`, and `docker inspect -f '{{.Image}}' dsv41-flash-rust` matches the id from step 1.
7. `docker exec dsv41-flash-rust env | grep '^WW_' | sort > /tmp/env-new; diff /tmp/env-old /tmp/env-new` is empty.
8. Smoke: native `/v1/models` (with key) returns `id: "DeepSeek V4.1 Flash"`; `/metrics | jq .engine` returns `"White Whale"`; one request through LiteLLM on each of the three routes returns an answer; `model-cli switch dsv41-flash-rust` reports "already running"; `eval $(model-cli claude)` prints the unchanged model name and compaction window (400000).
9. Greedy identity: warm-bracket hashes (C1, C6, 25k, 100k needle) equal the r82 production hashes. The image is identical, so this checks wiring; one round is enough.
10. Xid count (`journalctl -k | grep -ci xid`) unchanged.

## Stage 3: crate, binary, library (implemented)

Implemented on `chore/rename-stage2-3` together with stage 2 (same GPU session, above). Decisions:

| Item | Decision | Deprecated alias (one release cycle) |
|---|---|---|
| Cargo package / binary | `white-whale` (no `[[bin]]`; `Cargo.lock` updated, `--locked` builds pass). Crate ident `white_whale`; `src/runtime.rs` strips `concat!(env!("CARGO_CRATE_NAME"), "::")`, so alloc-trace labels keep their short form | — |
| Image binary | `/usr/local/bin/white-whale` (entrypoint) in both Dockerfiles, `.dockerignore` admits `target/release/white-whale`, docs in `/usr/share/doc/white-whale/` | Symlink `/usr/local/bin/ds4-flash-rs -> white-whale` (`docker cp -L` to copy it out) |
| Native library | `libwhitewhale.a`, `cargo:rustc-link-lib=static=whitewhale`. Find it with `ls -t $T/release/build/*/out/libwhitewhale.a $T/release/build/*/*/out/libwhitewhale.a \| head -1` (both cargo build-dir layouts, any crate dir); `tests/run_moe_pressure.sh` does this when called without an argument | — |
| C symbols, `DS4KV004` | Unchanged on purpose (see "Never renamed") | — |
| Harness/tooling | Derived, not hardcoded: `perf_capture.sh` pgrep `white-whale` then `ds4-flash-rs`, binary copied from the image entrypoint; `hang_stacks.sh` uses the entrypoint (or `ENGINE_EXE`) and counts frames of either crate ident (`ENGINE_CRATE` regex); `sidecar_dump.sh` tries both install paths; `nsys.yml` wraps `nsys launch` in `/bin/sh` picking whichever binary exists; `clear_mode3_hang.sh` reads the entrypoint; `analysis/nsys_callchains.py` strips either crate prefix; `draft_blend_replay.py` prints `--bin white-whale`. Pre-stage-3 images keep working with all of them | Both names accepted by the tools until the old images are no longer replayed |
| Response headers | `x-ww-effective-max-tokens`, `x-ww-requested-max-tokens`, `x-ww-default-max-tokens` (`src/api.rs`, tests in `src/api/context_tests.rs`, API.md "Response headers", `tools/context_limits.py`, which also accepts an old image's `x-ds4-*` only) | The `x-ds4-*` names are sent too, same values |
| `DSV41_API_KEY` | Kept as a deprecated key fallback (engine, `tools/ww_env.*` key order unchanged); documented as deprecated in CONFIGURATION.md and API.md | Yes; removal needs a client sweep first |
| Prefix tier | Compose/template default stays `~/.cache/ds4-flash-rs/prefix` (compose cannot branch on an existing directory, and the live production mounts it); new boot line `prefix tier: /prefix (N snapshots, X MiB of Y MiB disk), ram Z MiB` shows what a boot mounted (an empty tier after a path change is visible at once) | The old default; the next release switches it |
| Warm-bracket tiers | `~/.cache/white-whale-bracket` (stage 2 table) | One-time move |
| Live swap fallback | `$XDG_CACHE_HOME`/`~/.cache` + `white-whale/live` (only without `WW_SWAP_DIR` and `WW_PREFIX_DIR`) | — |
| Name checker | `tools/check_names.py` fails on live `ds4-flash-rs` (not as an image tag), `ds4_flash_rs`, `libds4`, `dsv41-flash-rust` outside an allow-list (every deprecated-alias site is listed with its reason) and the historical paths; in `tools/test_all.sh` (`names` step) and `tests/test_names.py` | Removing an alias = delete its ALLOW entry and fix what fails |

The GPU session (with the prefix-tier migration and the optional checkout rename) is [one session below](#gpu-session-stages-2-and-3-one-production-down-window).

## GPU session, stages 2 and 3 (one production-down window)

**Run 2026-12-09 03:16-04:05 PST ([report](../../benchmarks/reports/rename-switch-20261209.md)): steps 1-5a, 5c and a
fast step-6 subset passed; switched to production. Step 5b (checkout directory rename) was done on 2026-12-10 once no agent worktree was active (production stopped, `mv`, `git worktree repair`, ~/llm path mentions updated, re-sync, switch; `/plans` mount now `/home/theo/llm/white-whale/plans`). It had been deferred while agent
worktrees under /tmp hang off this checkout.** Non-interactive `codex exec` / `pi -p` need `< /dev/null` when stdin is
an open pipe (both waited 600 s otherwise).

Order matters: nothing moves a production tag or touches production's container until the new image has passed the
identity check, and production is down exactly once (step 5). Run each block in one `env -u SHELLOPTS bash` session.
The main checkout `~/llm/white-whale` is on another branch (`perf/prefill-round3` on
2026-12-09), so build from a CLEAN worktree of merged `main`.

```bash
# 1. Build with an explicit tag from a clean worktree of merged main. Production stays up; no tag it uses moves.
git -C ~/llm/white-whale fetch -q origin
git -C ~/llm/white-whale worktree add --detach /tmp/ww-release origin/main
E=/tmp/ww-release; cd $E; git status --short | wc -l                          # 0 (clean)
SHA=$(git rev-parse --short=7 HEAD); TAG=white-whale:$SHA
nice -n 19 env -u SHELLOPTS CARGO_BUILD_JOBS=6 WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
  WW_RECIPE_DIR=/mnt/models/dsv41-flash-exl3/recipe bash deploy/build-image.sh host $TAG   # explicit tag: nothing else moves
docker run --rm --entrypoint ls $TAG -l /usr/local/bin                       # white-whale, ds4-flash-rs -> white-whale
docker inspect -f '{{.Config.Entrypoint}} {{index .Config.Labels "io.whitewhale.image"}} {{index .Config.Labels "io.whitewhale.env-prefix"}}' $TAG

# 2. Identity: harness boot of the new image (project + container white-whale-bench). The exit trap restores
#    production with the CURRENT model-cli config: container dsv41-flash-rust on ds4-flash-rs:ww-env-latest (old image).
cd $E; XID0=$(journalctl -k -b | grep -ci xid)
WW_IMAGE=$TAG STOP_PRODUCTION=1 PRIME=cold PHASES=c6,c1,25k,needle WW_BENCH_OUT=/tmp/ww-stage23 \
  env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C C
#    report: C1/C6/25k/needle hashes == r82 / ww-env-6c3a5e2. If they differ: STOP here (no tag moved, production unchanged).
zgrep -c '^prefix tier' /tmp/ww-stage23/session.server.log.gz                 # 1 (the new boot line)
docker ps --format '{{.Names}} {{.Image}}' | grep -E '^(dsv41-flash-rust|white-whale)'   # dsv41-flash-rust ds4-flash-rs:ww-env-latest

# 3. Only if the hashes are equal: move the production tags to the validated image, check one image id.
env -u SHELLOPTS bash deploy/tag-alias.sh $TAG white-whale:latest ds4-flash-rs:ww-env-latest
docker image inspect -f '{{.Id}}' $TAG white-whale:latest ds4-flash-rs:ww-env-latest | sort -u | wc -l   # 1
#    (the running container keeps its old image id until step 5 recreates it)

# 4. model-cli: merge the ~/llm branch (based on main 85cff7b), sync, install. Production stays up.
cd ~/llm && git merge --ff-only origin/chore/rename-stage2-3 || git merge origin/chore/rename-stage2-3
cd ~/llm/model-cli && go test ./... && env -u SHELLOPTS go run . sync && env -u SHELLOPTS go run . sync && ./install.sh
git -C ~/llm diff --stat HEAD -- lite-llm/litellm_config.yaml                 # empty: LiteLLM unchanged (no restart)
model-cli list                                                                # white-whale ... (legacy container dsv41-flash-rust)
docker exec dsv41-flash-rust env | grep '^WW_' | sort > /tmp/env-old          # production still up

# 5. The ONE production-down window.
model-cli stop                                                                # compose down + legacy dsv41-flash-rust stop/rm (<= 240 s)
docker ps -a --format '{{.Names}}' | grep -cE '^(dsv41-flash-rust|white-whale)$'   # 0
#    5a. prefix tier: move ONLY the prefix subdirectory (the ledger's benchmark/profile dirs live beside it in
#        ~/.cache/ds4-flash-rs and stay there)
install -d -m 700 ~/.cache/white-whale
mv ~/.cache/ds4-flash-rs/prefix ~/.cache/white-whale/prefix                   # same filesystem: a rename
grep -q '^WW_HOST_PREFIX_DIR=' ~/llm/models/.env || echo "WW_HOST_PREFIX_DIR=$HOME/.cache/white-whale/prefix" >> ~/llm/models/.env
#    5b. optional: rename the checkout (production bind-mounts <checkout>/plans; it is down now)
mv ~/llm/white-whale ~/llm/white-whale
git -C ~/llm/white-whale worktree repair                                      # /tmp/ds4-*, /tmp/ww-* worktrees point at the old .git
grep -rIl --exclude-dir=white-whale --exclude-dir=.git custom-deepseek-4.1-flash-inference-engine ~/llm
#        2026-12-09: AGENTS.md (4), README.md (6), BENCHMARKS.md (2), model-cli/README.md (1),
#        model-cli/templates/models/white-whale.yml (1, the WW_PLANS_DIR default), generated models/white-whale.yml and
#        models/dsv41-flash-rust.yml (1 each, regenerated by sync). Outside ~/llm: the memory files
#        ~/.claude/projects/-home-theo-llm/memory/{project-engine-name-white-whale,ds4-rust-engine-c46-round3}.md;
#        no crontab, ~/.local/bin or systemd unit names the path.
sed -i 's#custom-deepseek-4.1-flash-inference-engine#white-whale#g' ~/llm/AGENTS.md ~/llm/README.md ~/llm/BENCHMARKS.md \
  ~/llm/model-cli/README.md ~/llm/model-cli/templates/models/white-whale.yml
cd ~/llm/model-cli && go test ./... && env -u SHELLOPTS go run . sync && env -u SHELLOPTS go run . sync && ./install.sh
#        (commit the ~/llm path change on a branch afterwards)
#    5c. back up: one boot, new container name, new image, migrated tier
model-cli switch white-whale                                                  # CheckImages first: white-whale:latest exists
until docker logs white-whale 2>&1 | grep -q '^serving'; do sleep 5; done

# 6. Smoke (production up again). Key: H=(-H "Authorization: Bearer $(grep ^LITELLM_MASTER_KEY= ~/llm/models/.env | cut -d= -f2-)"); never echo it.
docker exec white-whale env | grep '^WW_' | sort | diff /tmp/env-old -       # only WW_HOST_PREFIX_DIR-related differences (none inside: /prefix)
docker logs white-whale 2>&1 | grep -E '^serving|^prefix tier'                 # "prefix tier: /prefix (N snapshots, ...)" with N > 0
docker inspect -f '{{.Config.Image}} {{range .Mounts}}{{.Source}} {{end}}' white-whale   # white-whale:latest, .../white-whale/prefix
curl -s "${H[@]}" localhost:8001/v1/models | jq -r '.data[0].id'               # DeepSeek V4.1 Flash
curl -s "${H[@]}" localhost:8001/metrics | jq -r .engine                       # White Whale
curl -s -D - -o /dev/null "${H[@]}" -H 'content-type: application/json' localhost:8001/v1/messages \
  -d '{"model":"deepseek-flash","max_tokens":999999,"messages":[{"role":"user","content":"hi"}]}' | grep -i '^x-\(ww\|ds4\)-'   # both sets, equal values
uv run --no-project --with openai --with anthropic python tools/api_conformance.py --base http://127.0.0.1:8001
#   harnesses, one short task each (API.md "Client recipes"):
#   - Claude Code direct: ANTHROPIC_BASE_URL=http://127.0.0.1:8001, ANTHROPIC_MODEL=deepseek-flash
#   - Codex direct: model_providers.whitewhale.wire_api="responses", model deepseek-flash
#   - eval "$(model-cli pi --direct)"; eval "$(model-cli omp --direct)"
#   - opencode with the @ai-sdk/openai-compatible provider (model deepseek-flash)
#   - DeepSeek SDK style: OpenAI(base_url="http://127.0.0.1:8001").chat.completions.create(model="deepseek-chat", ...)
#   - LiteLLM: one request on each of the three routes, plus one WebSearch through LiteLLM (eval "$(model-cli claude white-whale)")
model-cli switch dsv41-flash-rust                                             # deprecation note + "already running"
model-cli list                                                                # white-whale running, no legacy note
pgrep -x white-whale | wc -l                                                  # 1
journalctl -k -b | grep -ci xid; echo "before: $XID0"                         # unchanged
# Tooling (production may stay up): hang/hang_stacks.sh stacks white-whale with DRY_RUN=1; perf_capture.sh needs a
# harness boot and can wait for the next GPU round.
git -C ~/llm/white-whale worktree remove /tmp/ww-release                     # (or the old checkout path if 5b was skipped)
```

Next release (after one cycle): drop `ds4-flash-rs:ww-env-latest` from `MOVING_TAGS`, the binary symlink, the `x-ds4-*`
headers, `previous_containers`, the `dsv41-flash-rust` compat compose copy and the harness's legacy production name;
default `WW_HOST_PREFIX_DIR` to `~/.cache/white-whale/prefix` in `compose.yml`, the template and
`tools/configuration.toml`; remove the matching `tools/check_names.py` ALLOW entries and fix what fails.

## Original stage 3 plan (superseded, kept as written)

Checklist:

- [ ] `Cargo.toml:2`: `[package] name = "white-whale"`. There is no explicit `[[bin]]`; the binary takes the package name. `Cargo.lock:409` regenerates (`--locked` builds need the updated lock committed).
- [ ] Crate ident becomes `white_whale`. `src/runtime.rs:1301-1302` strips the `ds4_flash_rs::` prefix from type names for labels; change it to `concat!(env!("CARGO_CRATE_NAME"), "::")` so that labels keep their short form.
- [ ] `build.rs` does not name the crate (it writes `libds4.a` to `OUT_DIR`). With cargo 1.100's build-dir layout, the archive moves from `target/release/build/ds4-flash-rs/<hash>/out/libds4.a` to `target/release/build/white-whale/<hash>/out/libds4.a`.
- [ ] `.dockerignore:6`: `!target/release/ds4-flash-rs` → `!target/release/white-whale`. Without it, the build context lacks the binary and `COPY` fails.
- [ ] `Dockerfile`: `COPY target/release/white-whale /usr/local/bin/white-whale`, `ENTRYPOINT ["/usr/local/bin/white-whale"]`, `/usr/share/doc/white-whale/`. Optionally add a compat symlink `/usr/local/bin/ds4-flash-rs -> white-whale` for one round, for tooling that copies the binary out by path.
- [ ] Tooling that names the binary or crate: `benchmarks/harness/nsys.yml:5` (nsys launch path); `benchmarks/harness/perf_capture.sh:13` (`pgrep -x ds4-flash-rs`; the process name follows the real file, so a symlink does not help) and `:16`; `hang/hang_stacks.sh:11,16,27,66-71` (`ENGINE_EXE`, `ENGINE_CRATE=ds4_flash_rs` frame filter); `hang/sidecar_dump.sh:3,12`; `clear_mode3_hang.sh:47`; `confidence_trace_boot.sh:23`. Derive the names instead of hardcoding: `ENGINE_EXE=${ENGINE_EXE:-$(docker inspect -f '{{index .Config.Entrypoint 0}}' "$IMG")}`, and the crate ident from `cargo metadata --no-deps --format-version 1 | jq -r '.packages[0].name' | tr - _`.
- [ ] `libds4.a` lookups: `tests/run_moe_pressure.sh` takes the archive as an argument and needs no change. Where docs or scripts show the archive path, use `ls -t <target>/release/build/*/*/out/libds4.a | head -1`, which works with any crate name. Historical design docs keep the old path as written.
- [ ] `tests/test_warm_bracket.py` (6 matches) has image-name fixtures; update only those that assert a default.
- [ ] CI: there is none in the repo (no `.github/`).
- [ ] Unchanged: cache dirs, `libds4.a`, the `WW_*` flag names (stage 1b; see "Never renamed").

Risks:

1. Build-context miss: forgetting `.dockerignore` gives `COPY failed: not found`. Worse, if the Dockerfile is not updated, a stale `target/release/ds4-flash-rs` left in the tree ships an old binary under a new tag. Mitigation: `cargo clean --release -p ds4-flash-rs` before the first build; check the image with `docker run --rm --entrypoint ls IMG -l /usr/local/bin`.
2. Debug tooling degrades silently: `pgrep -x ds4-flash-rs` finds nothing (perf records no pid), the cuda-gdb frame filter on `ds4_flash_rs` counts zero engine frames, nsys launches a path that does not exist. These only show up during an incident, so test every script in the same round.
3. Label prefixes (`src/runtime.rs:1301`) change the step-timing and trace keys if missed, which breaks comparisons across the rename in the analysis scripts.
4. Symbol names change (`ds4_flash_rs::...` → `white_whale::...`); saved perf/nsys reports and gdb scripts that match symbols need updating; old profiles compare only by short name.
5. Binary bytes change (symbol mangling, panic-location paths with `debug = 1`). Greedy outputs must stay bit-identical; a changed hash means a real codegen difference and blocks the round.
6. Every existing `CARGO_TARGET_DIR` rebuilds from scratch (new crate dir), including the native/FlashInfer part of `build.rs` (minutes).

Validation (GPU, after stage 2 is live):

1. CPU: `cargo check --all-targets`, CPU-only `cargo test`, the Python unittests, `bash -n` on every edited script, `env -u SHELLOPTS bash tests/run_moe_pressure.sh $(ls -t $CARGO_TARGET_DIR/release/build/*/*/out/libds4.a | head -1)`.
2. Build `white-whale:tp2-rNN-<date>` plus the `ds4-flash-rs:` alias tag; `docker run --rm --entrypoint ls IMG -l /usr/local/bin` shows `white-whale` (and the compat symlink if kept); `docker inspect -f '{{.Config.Entrypoint}}' IMG`.
3. Boot through model-cli; check `grep '^serving'` in the logs; the `docker exec dsv41-flash-rust env | grep '^WW_'` dump matches the pre-switch dump; `pgrep -x white-whale` finds one process.
4. Identity: warm-bracket hashes (C1, C6, 25k, 100k needle) are identical to the previous production image; one cold six-client prime lands within the ±8 % noise band (two samples max).
5. Tooling: `perf_capture.sh` (6 s), `hang/hang_stacks.sh` with `DRY_RUN=1` and then one real stack dump of the running container, and one boot of the `nsys.yml` overlay up to `serving`.
6. LiteLLM smoke on the three routes; Xid count unchanged.

## 2026-12-15: aliases retired

Every deprecated alias this note kept "for one release cycle" was removed on 2026-12-15 (user decision: only this
workstation had used the old names; branch `chore/retire-rename-shims`). The list and the replacement of each:
[names, Rename history](../names.md#rename-history). `tools/env_rename.py` stays for historical files;
`tools/check_names.py` now fails on the old names everywhere except the historical records.
