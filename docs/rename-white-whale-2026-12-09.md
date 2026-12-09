# White Whale rename: staged plan (2026-12-09)

The native Rust + CUDA DeepSeek V4.1 Flash TP2 engine is now named **White Whale**. This
document stages the rename so that no step changes serving behaviour without a GPU validation,
and so that names other tools depend on (model ids, LiteLLM routes, the served model name, the
`DS4_*` flags) are kept or aliased, not renamed.

| Stage | Scope | Status |
|---|---|---|
| 1 | Branding in code-adjacent text, `engine` field in `/metrics` and the boot line, image label, alias-tag script | Implemented on `chore/rename-white-whale` (not merged) |
| 2 | `white-whale:` image tags as the primary name; model-cli entry `white-whale` next to `dsv41-flash-rust` | Plan below; needs a model-cli code change and a GPU boot |
| 3 | Crate/binary `ds4-flash-rs` → `white-whale` | Plan below; needs a rebuild, identity run and tooling checks |

## Never renamed (all stages)

| Identifier | Why it stays |
|---|---|
| Served model name `DeepSeek V4.1 Flash` (`src/api.rs` `MODEL_NAME`, `/v1/models` `id`, the `--served-model-name` check at `src/main.rs:156`) | Client and LiteLLM compatibility. |
| LiteLLM route names `DeepSeek V4.1 Flash (Rust TP2)`, `DeepSeek V4.1 Flash Rust (deepseek)`, `DeepSeek V4.1 Flash Rust (openai)` | Clients (Claude Code, omp, Pi, cron jobs) select by these names; LiteLLM spend logs key on them. |
| `DS4_*` environment prefix (280+ flags) | Used by `compose.yml`, every `deploy/profiles/*.yml`, the model-cli template, env files, the harness arm strings (`WT=...,DS4_IMAGE=...,DS4_X=1`), `/admin/flags` names and every doc and report. Renaming breaks the replay of every recorded experiment and buys nothing. |
| Native library `libds4.a` / `cargo:rustc-link-lib=static=ds4` (`build.rs:147,157`) | Internal link name, not user-visible; `tests/run_moe_pressure.sh` and the docs take its path. |
| Host cache dirs `~/.cache/ds4-flash-rs/prefix` (`compose.yml:124`, model-cli template line 184, `docs/serving.md:11`, `DS4_HOST_PREFIX_DIR` in `docs/engine.md`) and the in-container default `ds4-flash-rs/live` (`src/swap.rs:119`) | They hold the restart-persistent KV and drafter windows. Renaming orphans the stored prefixes (cold re-prime, ~180 s for six clients) and leaves the old data on `/home`. Rename only with an explicit `mv` migration, if ever. |
| `ds4-*` worktree names, `ds4-gdb:local` sidecar, compose service/container `dsv41-flash-exl3` (engine `compose.yml`) and `dsv41-flash-rust` (model-cli template) | Tooling names; the harness `SERVICE` default and model-cli running detection (`ContainerName`) key on them. |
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
| `docs/c6-host-path-2026-12-06.md` | 8 |
| `docs/decode-warmup-2026-12-05.md` | 8 |
| `docs/candidate-r68-2026-12-05.md` | 3 |
| `docs/confidence-gate-policy-2026-12-07.md` | 3 |
| `docs/eager-side-contexts-2026-12-07.md` | 3 |
| `docs/prompt-arrival-order-2026-12-08.md` | 3 |
| `docs/prompt-order-v2-2026-12-08.md` | 3 |
| `docs/speculation-acceptance-study-2026-12-07.md` | 3 |
| `docs/decode-step-graphs-2026-12-05.md` | 2 |
| `docs/dense-grouped-launches-2026-12-07.md` | 2 |
| `docs/expert-epilogue-2026-12-07.md` | 2 |
| `docs/expert-grid-fit-2026-12-07.md` | 2 |
| `docs/fetch-hiding-2026-12-06.md` | 2 |
| `docs/flash-mla-lse-stride-fix-2026-12-05.md` | 2 |
| `docs/prefill-copy-hiding-2026-12-08.md` | 2 |
| `docs/prefill-scratch-recovery-2026-12-08.md` | 2 |
| `docs/prompt-owner-rebalance-2026-12-08.md` | 2 |
| `docs/scorer-epilogue-2026-12-07.md` | 2 |
| `docs/stable-dot-ws-2026-12-07.md` | 2 |
| `docs/c1-levers-2026-12-06.md` | 1 |
| `docs/decode-graph-stage-bc-2026-12-06.md` | 1 |
| `docs/development-history.md` | 1 |
| `docs/drafter-host-time-2026-12-05.md` | 1 |
| `docs/engine.md` | 1 |
| `docs/expand-prepare-v2-2026-12-07.md` | 1 |
| `docs/nowait-arena-audit-2026-12-05.md` | 1 |
| `docs/nowait-lfu-touch-2026-12-06.md` | 1 |
| `docs/prefill-profile-2026-12-08.md` | 1 |
| `docs/prompt-buffer-release-2026-12-06.md` | 1 |
| `docs/prompt-lanes-2026-12-08.md` | 1 |
| `docs/qkv-prep-fuse-2026-12-07.md` | 1 |
| `docs/r4-9-hop-fusion-2026-12-06.md` | 1 |
| `docs/serving.md` | 1 |
| `docs/testing.md` | 1 |
| `docs/upload-stream-2026-12-07.md` | 1 |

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

## Stage 1: branding only (implemented)

Branch `chore/rename-white-whale`. Zero behaviour change, no boot needed; nothing a tool parses
was renamed.

- [x] `Cargo.toml:6`: `description = "White Whale: ..."`. Package name unchanged, `Cargo.lock` unchanged.
- [x] `Dockerfile:2-3`: `LABEL org.opencontainers.image.title="White Whale"` plus a description. Metadata only: the next build gets a new image id with the same binary.
- [x] `src/api.rs:47-49`: `pub const ENGINE_NAME: &str = "White Whale"`. `MODEL_NAME` stays `"DeepSeek V4.1 Flash"`; `/v1/models` is unchanged (`owned_by: "local"`).
- [x] `src/api.rs:470-471,588`: `/metrics` gains a top-level `"engine": "White Whale"`. Consumers checked: the `tools/*.py` clients read named keys, and `benchmarks/harness/warm_bracket.py` `metrics_delta` skips non-numeric values.
- [x] `src/api.rs:766`: boot line `serving DeepSeek V4.1 Flash on <addr> (engine: White Whale)`. It still starts with `serving`, which is all that `benchmarks/harness/lib.sh:57` and `warm_bracket.sh:200` match (`grep -q "^serving"`); model-cli does not parse it.
- [x] `src/api.rs:2060`: the metrics unit test asserts the `engine` field.
- [x] `docs/engine.md:3`, `benchmarks/harness/README.md:3`, `deploy/profiles/README.md:3`: one intro sentence each, naming White Whale and pointing here. `deploy/` has no other README. The top-level `README.md`, `BENCHMARKS.md` and `docs/benchmark-history.md` belong to the comparison work and were not touched.
- [x] `deploy/tag-alias.sh`: tags an existing image as `white-whale:<tag>` and `white-whale:latest` (default source `ds4-flash-rs:tp2-r82-20261208`, giving `white-whale:tp2-r82-20261208`). It only adds tags; `DRY_RUN=1` prints the commands. **Not run yet.** Run on the host with `env -u SHELLOPTS bash deploy/tag-alias.sh`; this is safe while the server runs because tags share the image id.

Validation (CPU only, `CUDA_VISIBLE_DEVICES=`, `CUDA_HOME=/usr/local/cuda`,
`DS4_FLASHINFER_DIR=~/.cache/flashinfer-946200de-handoff`, `CARGO_TARGET_DIR=/tmp/ds4-rename-target`):

- `cargo check --all-targets`: passes.
- `cargo test --release --locked --features recipe-prefill,flashinfer-prefill --bin ds4-flash-rs api::`: 26 passed, including `metrics_carry_the_runtime_flag_generation_and_block` with the new `engine` assertion. (A debug `cargo test` without features fails to link on missing native `ds_recipe_*`/`ds_cold_*` symbols; this diff touches no native code, and `docs/testing.md` documents release builds.)
- `python3 -m unittest discover -s tests -p 'test_*.py'`: 99 tests OK.
- `bash -n deploy/tag-alias.sh` and a `DRY_RUN=1` run.
- `sk-` secret grep over the diff: clean.

The first image built from this branch shows the change in its boot log (`docker logs <c> 2>&1 | grep '^serving'`) and in `/metrics | jq .engine`.

## Stage 2: image tag prefix and model-cli alias entry (plan, not implemented)

Goal: `white-whale:` becomes the primary image name and `model-cli switch white-whale` works,
while every old name keeps working for at least one round.

Checklist:

- [ ] Tag production: `deploy/tag-alias.sh` (stage 1). From the next release on, build with both tags: `docker build -t white-whale:tp2-rNN-<date> -t ds4-flash-rs:tp2-rNN-<date> .` and move both `:latest` tags. After one round, drop `ds4-flash-rs` from the build command only; never `docker rmi` the historical `ds4-flash-rs:*` tags that reports and arm strings reference.
- [ ] Engine `compose.yml:4`: `image: white-whale:local` (local build tag).
- [ ] `deploy/profiles/tp2-prefill.yml:3`: default `${DS4_TP2_IMAGE:-white-whale:tp2-r82-20261208}`. That default is still `ds4-flash-rs:tp2-r77-20261207` today (stale against production r82); fix it in the same change. The other ten profiles pin historical images and stay.
- [ ] Harness defaults and examples: `benchmarks/harness/lib.sh:8` (comment), `benchmarks/harness/README.md:22,63`, `confidence_trace_boot.sh:37`, `clear_mode3_hang.sh:38`, `docs/testing.md:36`. `DS4_IMAGE` stays required; only defaults and examples change.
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
3. Recorded arm strings pin `DS4_IMAGE=ds4-flash-rs:...`; replaying an old experiment needs the old tag, so old tags are not pruned.
4. Changing the template's image reference makes compose recreate the container on the next `model-cli switch` or `up -d`, even though the image is the same. Do it in a maintenance window (six-client cold prime ~180 s; prefixes persist on disk).
5. Disk-cleanup or prune commands that filter on the repository `ds4-flash-rs` will miss the `white-whale` repository.

GPU validation (needs the GPUs; schedule with whoever owns them):

1. `env -u SHELLOPTS bash deploy/tag-alias.sh`; `docker image inspect -f '{{.Id}}' ds4-flash-rs:tp2-r82-20261208 white-whale:tp2-r82-20261208` prints one id twice.
2. Before switching: `docker exec dsv41-flash-rust env | grep '^DS4_' | sort > /tmp/env-old`; save the r82 warm-bracket hashes.
3. `cd ~/llm/model-cli && go test ./... && go run . sync && go run . sync && ./install.sh`; `git -C ~/llm diff lite-llm/litellm_config.yaml` shows no change (same route names, count and `api_base`).
4. `model-cli list`: one running marker; `white-whale` listed, `dsv41-flash-rust` marked as alias.
5. `model-cli switch white-whale`; wait until `docker logs dsv41-flash-rust 2>&1 | grep '^serving'` prints `serving DeepSeek V4.1 Flash on ... (engine: White Whale)`.
6. `docker inspect -f '{{.Config.Image}}' dsv41-flash-rust` is `white-whale:tp2-r82-20261208`, and `docker inspect -f '{{.Image}}' dsv41-flash-rust` matches the id from step 1.
7. `docker exec dsv41-flash-rust env | grep '^DS4_' | sort > /tmp/env-new; diff /tmp/env-old /tmp/env-new` is empty.
8. Smoke: native `/v1/models` (with key) returns `id: "DeepSeek V4.1 Flash"`; `/metrics | jq .engine` returns `"White Whale"`; one request through LiteLLM on each of the three routes returns an answer; `model-cli switch dsv41-flash-rust` reports "already running"; `eval $(model-cli claude)` prints the unchanged model name and compaction window (400000).
9. Greedy identity: warm-bracket hashes (C1, C6, 25k, 100k needle) equal the r82 production hashes. The image is identical, so this checks wiring; one round is enough.
10. Xid count (`journalctl -k | grep -ci xid`) unchanged.

## Stage 3: crate and binary rename `ds4-flash-rs` → `white-whale` (plan, not implemented)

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
- [ ] Unchanged: cache dirs, `libds4.a`, `DS4_*` (see "Never renamed").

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
3. Boot through model-cli; check `grep '^serving'` in the logs; the `docker exec dsv41-flash-rust env | grep '^DS4_'` dump matches the pre-switch dump; `pgrep -x white-whale` finds one process.
4. Identity: warm-bracket hashes (C1, C6, 25k, 100k needle) are identical to the previous production image; one cold six-client prime lands within the ±8 % noise band (two samples max).
5. Tooling: `perf_capture.sh` (6 s), `hang/hang_stacks.sh` with `DRY_RUN=1` and then one real stack dump of the running container, and one boot of the `nsys.yml` overlay up to `serving`.
6. LiteLLM smoke on the three routes; Xid count unchanged.
