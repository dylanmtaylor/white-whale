# Testing

How to run White Whale's test suites, for anyone changing the engine. Run the host-side Rust and Python tests from the root of the engine checkout. The Rust build compiles the CUDA sources and needs the CUDA toolkit (nvcc), but no GPU.

## CPU suite

```sh
env -u SHELLOPTS bash tools/test_all.sh          # add --quick to skip the debug cargo test
```

`tools/test_all.sh` runs every host-side check with `CUDA_VISIBLE_DEVICES=` (no GPU, no containers), in this order:

1. `bash -n` on every tracked `*.sh`
2. `py_compile` on `tools/` and `benchmarks/harness/`
3. `tools/env_rename.py --check .`
4. `tools/gen_configuration.py --check`
5. the Python unittest suite
6. `cargo test --release --locked` without features
7. the same with `--features recipe-prefill,flashinfer-prefill`
8. `benchmarks/harness/warm_bracket.sh` in `--dry-run` and `--mock` mode
9. `cargo test --locked` (debug)

It prints a summary with the test counts and exits 1 if any step failed.

- The cargo steps (6, 7, 9) run through `tools/ww_build.sh`: memory-capped, in the shared target directory ([AGENTS.md, "Build and test"](../AGENTS.md#build-and-test)).
  - Their compile phase is frozen while a benchmark measures.
  - The tests themselves run unfrozen once no GPU session is in progress ([ops review pass 2, N8](notes/code-review-ops-pass2-2026-12-13.md#n8-frozen-test-runs-fail-on-their-own-timeouts); [pass 3, R5](notes/code-review-ops-pass3-2026-12-13.md#r5-the-unfrozen-test-phase-overlaps-later-windows)).
  - The test phase sees no GPU ([review 2026-12-15, C](notes/review-transient-floor-and-draft-pinned-2026-12-15.md#c-the-gpu-job-lock-gap)):

    | Caller's `CUDA_VISIBLE_DEVICES` | Test phase |
    |---|---|
    | unset | runs with `CUDA_VISIBLE_DEVICES=` (no GPU visible) |
    | empty (`tools/test_all.sh`) | as set: no GPU, no lock |
    | non-empty | takes the GPU job lock: `WW_BUILD_TEST_LOCK` defaults to `WW_GPU_LOCK`; exit 75 while another job holds it |

  - Unit tests never sample GPUs through `/metrics`: `ApiConfig::default()` has `metrics_gpu` off under `cfg(test)`; the server reads `WW_METRICS_GPU` (default 1).
- Steps 5 and 8 also wait until no timed window is open (`tools/ww_build.sh --wait-windows`). Run `tools/test_all.sh` directly, not through the wrapper: a wrapped run freezes every step, and a frozen test fails its wall-clock timeouts after the thaw.
- The feature step needs `WW_FLASHINFER_DIR` (FlashInfer `946200de` checkout, on the workstation `/home/theo/.cache/flashinfer-946200de-handoff`; the wrapper finds it in `deploy/.env` or there when unset) and the model pack's `recipe/` (`WW_RECIPE_DIR`, default `/mnt/models/dsv41-flash-1214-exl3/recipe`).
- Without them the step is reported SKIP.

Individual steps:

```sh
env -u SHELLOPTS bash tools/ww_build.sh cargo test --release --locked
env -u SHELLOPTS bash tools/ww_build.sh cargo test --release --locked --features recipe-prefill,flashinfer-prefill
python3 -m unittest discover -s tests -p 'test_*.py'
```

### Test sandbox

No test reaches the host's docker, GPUs or systemd, production, or the real build markers and locks (since 2026-12-13, [ops review pass 5, I1–I3](notes/code-review-ops-pass5-2026-12-13.md#53-high-findings)). `tests/_sandbox.py` sets this up; every test module imports it first.

| Part | What it does |
|---|---|
| Deny stubs | `docker`, `nvidia-smi`, `systemctl`, `systemd-run` and `journalctl` go first on `PATH`; each logs its arguments to the run's `blocked.log` and exits 97. A test that needs a working fake puts its own stub before them |
| Private paths | `WW_MEASURING_FILE`, `WW_MEASURING_PROTOCOL`, `WW_GPU_LOCK`, `WW_BUILD_LOCK`, `WW_BUILD_STATE_DIR`, `WW_BUILD_TARGET` in a temporary directory; `WW_BUILD_SCOPE=0`; `WW_PROD_REPO` a scratch checkout whose `tools/ww` is a deny stub; `WW_RESTORE_CMD` a deny stub |
| Stub engine | `WW_TEST_SANDBOX_BASE`: a loopback HTTP server (`/health`, `/v1/models`). `tools/ww`, `tools/ww_env.py`, `lib.sh` and `warm_bracket.sh` use it instead of `127.0.0.1:8001` when neither `WW_BASE` nor `WW_PORT` is set |
| Second belt | `WW_TEST_SANDBOX=1` makes the production commands refuse ([details](#second-belt-ww_test_sandbox1)) |
| `_sandbox.env(**extra)` | The one environment helper: strips `SHELLOPTS` and every `WW_*` and retired-prefix name, re-applies the sandbox settings, then `extra`. `ww=True` leaves `WW_TEST_SANDBOX` out for a test that drives `tools/ww up` / `down` against its own fake docker |
| Verdict | A test that reached a deny stub fails, unless it is decorated with `_sandbox.expect_blocked(NAME)` ([details](#verdict)) |

#### Second belt (`WW_TEST_SANDBOX=1`)

- `tools/ww up`, `down`, `switch-image`, `unpin`, `rollback` and `deploy/build-image.sh` (except `DRY_RUN=1`) refuse
  with exit 3. The message says to unset it to run for real.
- `tools/test_all.sh` and CI set it for the whole suite.
- Never export it in a shell: outside a live sandbox directory every `lib.sh` driver refuses at its start
  ([pass 6, U3](notes/code-review-ops-pass6-2026-12-13.md#u3-a-leaked-ww_test_sandbox1-stops-production-and-refuses-its-restore)).

#### Verdict

- A test decorated with `_sandbox.expect_blocked(NAME)` asserts the calls with `_sandbox.blocked_since`.
- A blocked call outside a test fails the run at exit (status 1, the log printed).
- A clean run ends with `test sandbox: blocked-command log empty`.

#### Static checks

- `tests/test_sandbox.py` enforces the import and fails on any subprocess call that names `docker`, `nvidia-smi`, `systemctl`, `systemd-run`, `journalctl`, `tools/ww` or `build-image.sh` without a `# sandbox: <why it is safe>` comment (`// sandbox:` for `Command::new` in Rust tests).
- `WrapperFreezeScope` creates real systemd scopes: it runs only with `WW_TEST_REAL_SCOPES=1`, set by a person outside a GPU session.

Counts on 2026-12-09 (`fix/tests`):

| Suite | Passed | Ignored / skipped |
|---|---|---|
| Rust, without features | 421 | 92 ignored |
| Rust, with both features | 435 | 101 ignored |
| Rust debug, without features | 421 | 92 ignored |
| `tests/hop_fusion_stage0.rs` | 14 | 1 ignored |
| Python | 131 tests | 1 skipped |

The skipped Python test (`test_draft_blend_replay.CommittedCorpus`) needs the uncommitted draft-blend corpus plus the checkpoint tokenizer.

- Set `WW_DRAFT_BLEND_CORPUS` to the corpus.
- The author's copy is `~/.cache/ds4-pi-captures/draft-blend/corpus.json.xz`; default location `benchmarks/results/agents/draft-blend-20261208/corpus.json.xz`.

### Build features and the default build

The production image is always built with both native features: `deploy/build-image.sh` (host mode) and `deploy/Dockerfile.source` run `cargo build --release --locked --features recipe-prefill,flashinfer-prefill`.

- **Why opt-in:** the features stay opt-in (not `default`) because `flashinfer-prefill` needs an external FlashInfer checkout and `recipe-prefill` the model pack's `recipe/` kernels at build time, so a plain `cargo build`/`cargo test` must work without either.
- **Gating:** Rust code that calls a feature-only native symbol is `#[cfg(feature = ...)]`-gated like the native object.
- **Stand-ins:** where a call site is shared, `src/moe/recipe_off.rs` supplies same-signature stand-ins that return `cudaErrorNotSupported` (compiled only without `recipe-prefill`). Those paths are unreachable anyway: `WW_RECIPE_PREFILL=1`/`WW_TP2_PREFILL=1` fail at boot without the feature.
- **Result:** the full-feature build therefore compiles exactly the production code.
- **Warnings:** without both features the crate allows `dead_code` (feature-only helpers are unused there); the full-feature build keeps every warning on, and both builds are warning-free.

### Native build cache

`build.rs` runs nvcc in parallel and reuses objects from the shared cache ([Native build](setup.md#native-build)).

- **Shared target directory:** a rebuild after another checkout costs the Rust compile of the engine, not the nvcc
  compile of every unit ([measurements](notes/nvcc-build-cache-2026-12-13.md)).
  - When another checkout built last, `tools/ww_build.sh` runs `cargo clean -p` on the workspace packages, which
    deletes the engine's `OUT_DIR` objects.
  - The cache (`~/.cache/white-whale-nvcc`) lives outside every target directory, so `clean -p` never touches it and
    the kernels come back from it.
- `tests/nvcc_cache.rs` (9 tests, no GPU) covers the cache key (every flag, define, header byte, dependency path and
  toolchain change misses; another `OUT_DIR` hits), the `tmpxft` normalisation, the settings and the LRU eviction.
- With nvcc present it also compiles a small unit: a cache hit equals a fresh compile byte for byte, a touched but
  unchanged source hits, a changed header byte or define misses, an unusable cache directory only turns the cache
  off, and a failing unit names its file.
- To build without the cache (a fresh compile of every unit), set `WW_NVCC_CACHE=`; `WW_NVCC_JOBS=1` is the serial
  build. Both give the same `libwhitewhale.a`:

```sh
B="env -u SHELLOPTS bash tools/ww_build.sh"
WW_BUILD_TARGET=/tmp/serial WW_NVCC_JOBS=1 WW_NVCC_CACHE= $B cargo build --release --locked --features recipe-prefill,flashinfer-prefill
WW_BUILD_TARGET=/tmp/parallel $B cargo build --release --locked --features recipe-prefill,flashinfer-prefill
sha256sum /tmp/serial/release/build/white-whale/*/out/libwhitewhale.a /tmp/parallel/release/build/white-whale/*/out/libwhitewhale.a
```

## Ignored tests

Every `#[ignore]` attribute carries a reason string. All need hardware or local data except one offline helper.

- Some tests are compiled only with a feature, so the ignored count differs between the feature sets.
- The run's summary line gives the current count (`tools/test_all.sh` prints it).
- The total is not kept here: it drifted with every new GPU test (2026-12-13, [ops review pass 2](notes/code-review-ops-pass2-2026-12-13.md#4-docs-sample-10-claims)).

Counts per reason on 2026-12-09:

| Reason | Count | Notes |
|---|---|---|
| One inference GPU (`WW_TEST_DEVICE`, a CUDA device, an RTX PRO 6000) | 48 | kernel parity and timing fixtures |
| Two peer-capable GPUs (`WW_TEST_DEVICE` + `WW_TEST_PEER`, both inference GPUs) | 16 | includes `tests/hop_fusion_stage0.rs` |
| Checkpoint (`WW_TEST_PACK`/EXL3 pack) and one or two GPUs | 25 | real weights |
| GPU plus an opt-in engine flag | 12 | `WW_PREFILL_LT=1`, `WW_PREFILL_BLAS=1`, `WW_GPU_SLOT_TABLE=1`, `WW_FREE_ALL_DEVICES=1`, `WW_ASYNC_TRANSIENTS=1`, `WW_PROMPT_LANES=2`, `WW_DRAFTER=released` with prefix tiers (the test needs only a drafter, `spec_k > 0`: the 1214 pack's own head is enough); export the flag and run the test by name |
| Offline helper (`render_requests_for_replay`: `WW_RENDER_IN`, `WW_RENDER_OUT`, `WW_TEST_PACK`) | 1 | not a test |

Added since (dated):

- 2026-12-15 ([session pack-1214-inv](../benchmarks/reports/session-pack-1214-inv-20261215.md)):
  `model::tests::cuda_first_forward_matches_the_warm_forward` (checkpoint, both GPUs, `WW_FUSE_RESIDUAL=1` and
  `WW_HC_SIDE_STREAM=1`: run it with `production.env`'s `WW_*`, command in the `tools/test_gpu.sh` header).
- The same session fixed the three tests that failed on the 1214 pack; they pass with `tools/test_gpu.sh`'s own
  environment.

No ignored test is slow-on-CPU or flaky. `moe::tests::acquire_host_bench` (host-side benchmark) runs in the default suite.

Pack-dependent CPU tests (since 2026-12-13, [ops review M13](notes/code-review-ops-2026-12-13.md#m13-no-test-ci-the-release-path-is-unverified)):

- `chat::tests::checkpoint_goldens_and_plain_control_spelling` and `tokenizer_mode::tests::fast_and_parallel_ids_equal_hf` need the pack's `tokenizer.json` (`WW_PACK`, default `/mnt/models/dsv41-flash-1214-exl3`).
- They run in the default suite when the build script found the tokenizer (cfg `ww_pack`, `build.rs`). Without it they are compiled as ignored with the reason, so the run reports them as ignored, never as passed.
- `-- --include-ignored` without the pack fails them with the missing path. A pack mounted after the last build-script run needs a rebuild (`WW_PACK` changes rerun it) or `--include-ignored`.
- Python tests that need the pack or local data use `unittest` skips with the reason (`skipped '...'` in `-v` output).

## Continuous integration

`.github/workflows/ci.yml` runs on every push and pull request, without GPU, CUDA toolkit or model pack:

| Step | What |
|---|---|
| `bash -n` | every tracked `*.sh` |
| Docs checks | `check_links.py`, `check_names.py`, `gen_configuration.py --check`, `gen_notes_index.py --check`, `env_rename.py --check .` |
| Python suite | `python3 -m unittest discover -s tests -p 'test_*.py' -v`; the skipped tests are listed in a separate step |
| `cargo test -p ww-top --locked` | the CUDA-free dashboard crate, Rust 1.100.0 |

- **Release gate:** `release-image.yml` calls this workflow on the release tag (job `tests`) and publishes only when it passes.
- **Not in CI:** the engine crate's `cargo test`. Its build script compiles the CUDA kernels with nvcc, and the production features need the pack's `recipe/` kernels and a FlashInfer checkout. It runs on the GPU host with `tools/test_all.sh` before every promotion.
- Every action is pinned by commit SHA, with the tag in a comment.

`env -u SHELLOPTS bash tools/test_gpu.sh [--no-features] [TEST_FILTER]` runs the ignored tests on the GPUs; stop the
serving profile first and restart it afterwards ([commands below](#gpu-and-checkpoint-tests)).

- It runs them with `--include-ignored --test-threads=1` on `WW_GPUS` (default 1,2), with the engine flags of the
  command below and the production features.
- Its compile runs first through `tools/ww_build.sh` (memory cap, shared target directory, frozen in timed windows).
  Then each test target runs through the wrapper.

Before each target's tests, the test phase does three things in order:

1. It waits until no GPU session is in progress. A session's driver ends only once production is up or known DOWN.
2. It takes the [GPU job lock](../benchmarks/harness/README.md#gpu-job-lock) (`WW_GPU_LOCK`, default
   `/tmp/ds4-gpu-job.lock`) and holds it until the target's tests end.
   - Every harness boot holds it since [ops review pass 6, U1](notes/code-review-ops-pass6-2026-12-13.md#u1-libsh-drivers-boot-without-the-gpu-lock).
   - A lock held by another process stops the run with exit 75 ([pass 5, T3](notes/code-review-ops-pass5-2026-12-13.md#t3-the-gpu-test-gate-takes-no-gpu-lock)).
3. Right before the target's tests, it checks that no process holds one of the inference GPUs (`WW_BUILD_TEST_GATE`).
   A busy card stops the run with exit 1 (since 2026-12-13, [ops review pass 3, R5](notes/code-review-ops-pass3-2026-12-13.md#r5-the-unfrozen-test-phase-overlaps-later-windows); check after the wait: [pass 4, S4](notes/code-review-ops-pass4-2026-12-13.md#s4-the-gpu-tests-can-start-on-cards-production-is-booting-on)).

A session that holds the lock already passes it down, by the same reentrant rule as the drivers:

- an inherited descriptor (`WW_GPU_LOCK_FD`, or `flock /tmp/ds4-gpu-job.lock tools/test_gpu.sh`);
- an ancestor that holds it by the kernel's lock table (since 2026-12-13, [pass 7, V1](notes/code-review-ops-pass7-2026-12-13.md#v1-the-ancestor-rule-trusts-a-truncatable-owner-record)).

## GPU and checkpoint tests

The GPU suite needs exclusive use of both inference GPUs. Let active requests finish before stopping production.

- Run the commands below from the production checkout root (`tools/ww` reads its env files, [Operate](operate.md#commands)).
- `tools/test_gpu.sh` exports the engine flags the fixtures were validated with, sets `CUDA_VISIBLE_DEVICES` from `WW_GPUS`, builds through the wrapper and holds the GPU job lock during each target's tests.
- The suite includes checkpoint tokenizer, real EXL3, attention, peer-copy, speculative rollback and sampling fixtures.

```sh
tools/ww down
env -u SHELLOPTS bash tools/test_gpu.sh            # [--no-features] [TEST_FILTER] [-- libtest args]
tools/ww up
```

### FlashInfer SM120 prompt attention

The optional `flashinfer-prefill` feature compiles the DSV4 single- and dual-cache kernels from FlashInfer commit `946200de1ae94fc93fdd0926f0a13afd1fa7f0f1`.

- Set `WW_FLASHINFER_DIR` to the checkout root or installed FlashInfer package's `data` directory containing `csrc/` and `include/`. The build verifies the source hashes.
- On the serving process set `WW_FLASHINFER_PREFILL=1` to use the kernels during target prompt evaluation. Its prefix snapshots have a separate namespace.

```bash
cargo test --release --features flashinfer-prefill flash_prefill_workspace
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)" WW_TEST_DEVICE=0 \
  cargo test --release --features flashinfer-prefill cuda_flash_mla -- --ignored --nocapture
```

The serving image always carries the two-rank expert and FlashInfer kernels: `deploy/build-image.sh` builds with both features (the model pack's `recipe/` folder and the pinned FlashInfer source tree). Build a candidate image through the wrapper; it gets `white-whale:<sha>` and never moves `white-whale:latest`:

```sh
env -u SHELLOPTS bash tools/ww_build.sh deploy/build-image.sh host   # white-whale:<sha>
```

Never roll production by hand: no manual build or tag of `white-whale:latest` and no recreate of the production container ([ops review pass 5, T1](notes/code-review-ops-pass5-2026-12-13.md#t1-a-documented-manual-roll)). A tested candidate goes to production through [Image selection](operate.md#image-selection):

1. `LATEST=1 deploy/build-image.sh promote white-whale:<sha>` (the image a session tested) or `tools/ww switch-image white-whale:<sha>`;
2. then `tools/ww down && tools/ww up`.

`WW_FLASHINFER_PREFILL` is on in the TP2 profile. To try a different value, use a harness boot (`ENV=VAL` arguments), not production.

### SM120 E4M3 prompt index scores

`WW_PREFILL_INDEX_FP8=1` selects the native FP8 MMA scorer for target prompt evaluation and gives those prefix snapshots their own namespace.

- The scorer prepares each query row once, checks that every component round-trips through E4M3 with a per-head scale, and uses BF16 MMA for incompatible rows.
- The GPU selection fixture checks signed near-cutoff scores, earliest tie winners, complete position and block selections, and full selection timing at up to 524,288 positions.

```bash
CUDA_VISIBLE_DEVICES=<inference-gpu-uuid> WW_TEST_DEVICE=0 \
  cargo test --release cuda_index -- --ignored --test-threads=1 --nocapture
```

### Resident ratio-two compressor pooling

`WW_PREFILL_GPU_POOL_PAIRS=1` computes two-token gate-weighted pooling on the inference GPU during resident target prompt evaluation. At odd chunk boundaries the engine keeps the unpaired projected KV and gate row in the snapshot format. Verification uses the host pooling and capture path. The opt-in prefix namespace accounts for CPU and CUDA exponential rounding.

```bash
export CUDA_VISIBLE_DEVICES="$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' '/RTX PRO 6000/{print $2}' | paste -sd,)"
WW_TEST_PACK=/mnt/models/dsv41-flash-1214-exl3 WW_TEST_DEVICE=0 \
  cargo test --release pool_pairs -- --ignored --test-threads=1 --nocapture
```

### Batched SM120 MQA prompt scoring

`WW_PREFILL_BATCHED_MQA=1` scores four adjacent prompt queries against each 128-key tile. The option has its own prefix namespace.

- Eight warps share the tile's keys across queries. The adapter reads the native 132-byte key records directly and retains the engine's ordered FP32 head reduction.
- Production dispatch uses the four-query tile for contiguous scans with at least 16,384 keys, four queries and 1,048,576 query/key pairs.
- Smaller scans and per-query filtered candidates use the single-query scorer.
- A query that cannot round-trip through scaled E4M3 uses BF16.

The port follows the installed DeepGEMM `sm120_fp8_mqa_logits<32,128,false,4,128,2,3,188,128,256,float>` scheduling and MMA geometry.

- The reference header in vLLM image `sha256:3689a42b8a151bf85d72d03b733ec6f353dba5936ff2558b577687c4f5908aa0` has SHA-256 `6f6dbf1158c2e5571bb90835a673f74cfc64f4c28e22a0f3f77ce73c554d702c`.
- The native build compiles the adapter with nvcc and has no runtime dependency on DeepGEMM. [DeepGEMM license](../THIRD_PARTY_NOTICES.md)

Run the `cuda_index` fixtures above. They compare every MQA score bit against single-query E4M3 on quantized random data, check BF16 fallback, masked candidates, signed cutoffs and exact ties, and print complete top-k selection timings for both implementations.

### Sampled prompt top-512 selection

`WW_PREFILL_SAMPLED_TOPK=1` enables an exact top-512 selector on batches with multiple query rows, widths of at least 8,192 and either prompt MMA scorer enabled.

- It samples a threshold for each row, keeps every qualifying rank and sorts the compact row.
- Rows with fewer than 512 or more than 2,048 qualifiers use hierarchical tile selection.
- The ranking includes signed score order and the chronological tie break.
- The GPU fixture checks the two rescue branches, mixed rows, ties and masked positions against a CPU reference.

```bash
/usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_120f tools/check_prompt_selection.cu -o /tmp/check_prompt_selection
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)" WW_TEST_DEVICE=0 WW_BATCH_TOPK=1
/tmp/check_prompt_selection
for enabled in 0 1; do
  WW_PREFILL_SAMPLED_TOPK="$enabled" cargo test --release --locked cuda_index -- --ignored --test-threads=1 --nocapture
done
```

### Low-confidence tree speculation (`WW_TREE_LOWCONF`)

Four ignored tests (docs/notes/tree-speculation-lowconf-2026-12-09.md §8). Commands: the header of `tools/test_gpu.sh`.

| Test | Needs | Checks |
|---|---|---|
| `cuda_tree_attention_matches_the_chain_layout_and_the_masked_mean` | one GPU | The grouped decode attention (v1, v2, v3) over tree blocks of every shape must equal, bit for bit, the untouched per-session kernel run on each branch laid out as its own chain. Head 0 (zero query, zero sink) must match a host mean over the explicitly masked keys. |
| `cuda_tree_copy_and_pick_remap` | one GPU | The copy and pick-remap helpers. |
| `cuda_tree_lowconf_candidates_follow_the_markov_chain` | checkpoint | Branch 0 is the Markov chain, branch 1 starts at the runner-up, children are the chain's next token. |
| `cuda_e2e_tree_lowconf_identity` | checkpoint, production decode flags | See below. |

`cuda_e2e_tree_lowconf_identity` runs a ~2k-token and a ~34k-token greedy reasoning request, control and tree arms on one model (the long one past 32,768 positions: score mode 5 and the layer 24–36 filtered selection).

- Every arm commits the same tokens and leaves the same target attention snapshot (window rows, compressed sources, pending pair rows) and drafter snapshot as the control.
- Every tree arm fires with a later branch winning (the commit moves ran), the 2x2 arm with child hits.

### Six resident 404k-token code reviews

With the candidate profile running on an idle native endpoint, use its API key in `DSV41_API_KEY` or `LITELLM_MASTER_KEY`. Each invocation generates a fresh seed and submits six distinct Python modules concurrently in one pass.

- The receipt requires six admissions, zero prefix reuse or swapping, and completed streams.
- It also requires a single metrics observation with all six decoding and their full prompt token count resident before the first stream ends.
- The client samples available host RAM and free GPU memory on the `WW_GPUS` cards (default physical cards 1 and 2) for localhost runs.

```sh
python3 tools/six_capacity.py --base http://127.0.0.1:8001 --out six-capacity.json
```

### Two-GPU prompt index search

`WW_TP2_INDEX=1` alternates whole query tiles between both GPUs for contiguous target-prefill searches before layer 20. A search needs at least 128 query rows, 16,384 source positions and two tiles.

- **Ranks:** each rank runs the original tile geometry. The peer pulls query and weight rows into local scratch with a coalesced kernel, writes chronological top-512 IDs to the layer owner, and retires its stream before caller buffers can be released.
- **Memory:** each GPU can retain up to three peer index mirrors and a transfer workspace, capped at 256 MiB total and shared across sessions. VRAM pressure can reclaim these allocations.
- **Invalidation:** restoring or truncating a session invalidates its key identity.
- **Fallback:** limited peer access or an optional allocation failure uses the owner path.

The GPU test compares both rank directions, append-only mirror copies, truncation, eviction and the memory-cap fallback.

On two RTX PRO 6000 Blackwell cards, 512-query index-stage medians with resident mirrors (owner GPU versus split across both GPUs):

| Indexed positions | Owner GPU (ms) | Both GPUs (ms) | Batched-MQA owner (ms) | Batched-MQA both (ms) |
|---|---|---|---|---|
| 32,768 | 1.178 | 0.713 | 1.090 | 0.671 |
| 131,072 | 4.298 | 2.295 | 3.923 | 2.106 |
| 252,500 | 8.624 | 4.496 | 7.958 | 4.186 |

These are index-stage timings only; end-to-end request [TTFT](glossary.md#ttft) has not been qualified. The recommended TP2 profile enables the flag; set `WW_TP2_INDEX=0` to disable it.

```bash
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "${WW_GPUS:-1,2}" --query-gpu=uuid --format=csv,noheader | paste -sd,)"
WW_TEST_PACK=/mnt/models/dsv41-flash-1214-exl3 WW_TP2_INDEX=1 WW_PREFILL_INDEX_FP8=1 WW_PREFILL_SAMPLED_TOPK=1 \
  cargo test --release --locked cuda_peer_index -- --ignored --nocapture --test-threads=1
```

`WW_CP_INDEX=1` (default off, stage 1a of [context-parallel decode indexing](context-parallel-attention-2026-12-05.md)) splits the unfiltered decode index scans of layers 2/8/14/20 by 8,192-token block across both GPUs.

- One exchange per layer for all sessions; the two local top-512 lists are merged exactly (score mode 2 only).
- The model-free GPU test batches several sessions and compares picks and layer-20 candidate blocks with the unsharded scan, including after a rollback with rewritten keys.
- Validate the arena allow-list entry with `WW_DECODE_ARENA_POISON=1`.

Run it with and without the production selector flags:

```bash
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "${WW_GPUS:-1,2}" --query-gpu=uuid --format=csv,noheader | paste -sd,)"
WW_PREFILL_SAMPLED_TOPK=1 WW_BATCH_TOPK=1 \
  cargo test --release --locked --features recipe-prefill,flashinfer-prefill cuda_cp_index -- --ignored --nocapture --test-threads=1
cargo test --release --locked --features recipe-prefill,flashinfer-prefill cuda_cp_index -- --ignored --nocapture --test-threads=1
```
