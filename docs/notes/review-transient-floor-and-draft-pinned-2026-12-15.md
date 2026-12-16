<!-- status: record
conclusion: Review of feature/transient-margin (b4a4e929): MERGE-with-fixes. With WW_TRANSIENT_FLOOR_MIB at 0 or unset every changed path computes today's targets and takes no new reservation, check or eviction; the flag is registered everywhere and safe to flip mid-request; the reverted v2 left nothing behind. One Medium: the records do not state the decision (1.4 GiB target = decode phases only, met by WW_MOE_HEADROOM_MIB=1536; prompt phases recover by design) and still list it as open. Review of feature/pinned-draft-experts (30c5f11b): MERGE-with-fixes. Without a draft list every upload path is unchanged; the pinned copy is the upload layout byte for byte; boot validation is strict; the GPU test is ignored. One Medium: tools/make_plan.py adds a 128-expert (1.70 GB pinned) draft list by default to every plan built from new stats, before the GPU bracket. The two branches merge onto main with conflicts only in the generated CONFIGURATION.md and notes index; the regenerated merge passes the Python suite and the CPU cargo suite. GPU job-lock gap (2026-12-15 14:07): the process on GPUs 1 and 2 was the engine's unit-test binary, whose /metrics tests sample every visible GPU (ApiConfig::default() has metrics_gpu true), and tools/ww_build.sh's test phase neither hides the GPUs nor takes the GPU job lock unless WW_BUILD_TEST_LOCK is set; a session that holds only the lock between two boots is invisible to it. Proposed fix: metrics_gpu off in test defaults, and the wrapper's test phase runs with CUDA_VISIBLE_DEVICES= unless the caller set it (GPU-visible runs default WW_BUILD_TEST_LOCK to WW_GPU_LOCK).
link: code-review-ops-pass6-2026-12-13.md
-->
# Review: transient floor and pinned drafter experts; the GPU job-lock gap (2026-12-15)

Read-only review of two branches and one investigation, for whoever merges the branches or changes the build wrapper.
Scope: High and Medium findings only. CPU only: no GPU, no engine boot, no docker.

| Item | Subject | Verdict |
|---|---|---|
| [A](#a-featuretransient-margin) | `origin/feature/transient-margin` `b4a4e929` (base `0f6b1b3b`) | MERGE-with-fixes (A1, docs only) |
| [B](#b-featurepinned-draft-experts) | `origin/feature/pinned-draft-experts` `ac7ad5a3`, `30c5f11b` (base `23c09607`) | MERGE-with-fixes (B1, tool default) |
| [Merge](#merging-both-onto-main) | both onto `origin/main` `41da289d` | clean after regenerating two generated files |
| [C](#c-the-gpu-job-lock-gap) | a test binary on GPUs 1 and 2 during session transient-headroom | cause found; fix proposed, not built |

Line numbers are the branch heads' for A and B, and `origin/main` `41da289d` for C.

## A. `feature/transient-margin`

Checked and found correct:

- **Flag at 0 or unset is today's behaviour.** Every changed target reduces to the old expression:
  - `transient_floor::target(b, m, 0)` = `b + m` (`src/moe/transient_floor.rs:55`);
  - `Pressure::target` (pool passes `+ 64 MiB`), `reservation_target`, `recovery_target`, the plain reservation in
    `recover_transient_allocation`, `GpuBuffer` scratch recovery (`src/attention.rs:506`), `scratch_margin_now` and
    `scratch_recovery::margin()` all keep their margins;
  - `reserve_first(optimistic, preflight, 0)` = the old `!optimistic && !preflight` (`src/runtime.rs:1195`);
  - `keep_floor` and `keep_transient_floor` return before any CUDA call or measurement (`src/moe.rs:1972`, `:1258`);
  - `prepare_storage` still returns the native call's status first; the extra `keep_floor` is a no-op at 0
    (`src/moe.rs:8205`, `:8221`).
- **Registration:** `env_registry::FLAGS`, `runtime_flags::FLAGS` (103 entries, `Target::Cell`, not idle-only),
  `tools/configuration.toml`, generated `CONFIGURATION.md` (`gen_configuration.py --check` passes), harness
  `override.yml` and `gen_override.py`. Boot validation exists: `env_registry::refusal` runs every runtime flag's
  validator at boot (`src/env_registry.rs:366`), so an invalid value fails the boot as the toml note says.
- **Runtime switch mid-request:** the floor only changes eviction targets. Each read is self-contained (a flip between
  `reserve_first` and the target read gives a valid old-or-new target), and the pressure pass keeps the current
  group's slots (`group_start`) and waits for pending uses, as the existing OOM recovery does.
- **No v2 leftovers:** `git diff 753e73ef ed93fca4 -- src tools` is empty; the head adds only a doc comment. No
  `top_up_floor` remains.
- **Harness:** `production.env` and `override.yml` now carry `WW_MOE_HEADROOM_MIB=1536`, with the matching
  `tests/test_ww_env.py` row.
- **Tests:** Python suite 565 tests OK (21 skipped) on the branch.

### A1 (Medium): the records do not state the decision and keep it open

- **Where:**
  - `docs/notes/transient-headroom-2026-12-15.md:14` ("The target is ≥ 1.4 GiB free in every phase") and §5
    (`:105–109`: "Not promoted: no arm keeps ≥ 1.4 GiB in every phase");
  - `benchmarks/reports/session-transient-headroom-20261215.md:185` ("Decide the target", still an open item);
  - `benchmarks/experiment-ledger.md:17`, open item (1) of the 1214 pack ("VRAM floor in prompt phases … against the
    1.4 GiB target");
  - `CHANGELOG.md` `## Unreleased` (`:23–27`).
- **Problem:** the decision is made: the floor is not promoted and ships default-off, and the 1.4 GiB target applies
  to decode phases only, met by `WW_MOE_HEADROOM_MIB=1536` since `v0.2.1`. Prompt phases recover by design (the
  existing pressure pass and OOM recovery; no failed allocation). The records instead give "no arm meets the target"
  as the reason and leave the target question open. The next session would reopen it.
- **Fix:** a dated correction under the note's §5 and the report's §6 stating the decision and closing "Decide the
  target"; close open item (1) in the ledger with a pointer; in the CHANGELOG line, say the floor is an operator
  option for prompt-phase margin (a desktop on the inference GPUs), not a fix for a missed target.

## B. `feature/pinned-draft-experts`

Checked and found correct:

- **Absent `draft` list is today's behaviour.** `pick` returns the backbone cold entry for backbone keys and `None`
  for drafter keys without a table (`src/moe/draft_pinned.rs:116`), so `pinned` equals the old
  `cold_upload_pinned() && cold_experts().contains_key(&key)` for every key. `pinned_source` keeps `lite && !warms`,
  and the match arm keeps the old guard without them (`src/moe.rs:2924–3010`).
- **Identical device bytes:** the pinned copy is filled by `ds_moe_stage_full_fill`, and the CPU test checks it
  against `ds_moe_upload_parts`'s slot order for 1 and 8 pieces (`pinned_copy_layout_matches_the_pageable_upload`).
  The copy then takes the same pinned paths as backbone cold experts (legacy-stream async copy, or the fetch stream
  when `fetch_split` is set for that acquire).
- **Host RAM accounting:** 13,315,584 bytes per expert, the same in `tools/make_plan.py` (`SLOT_BYTES`), `API.md`
  and the boot log; `/metrics` `decode_moe.draft_pinned_bytes`; the 1626 MiB default is 128 experts (1.70 GB).
- **Boot validation:** `parse` runs before the cold table is set and rejects a non-object, a stage outside 0–2, an id
  outside 0–127, a non-integer and a duplicate (`draft_list_is_optional_and_strict`).
- **`WW_EXPERT_STATS`:** the dump stays valid JSON with `draft_stages`, `draft_experts`, `draft_misses`;
  `make_plan.py load_stats` validates the new rows; old files without them give no draft list.
- **Docs:** the four `/metrics` names are in `API.md`; `WW_COLD_PLAN` and `WW_EXPERT_STATS` toml notes updated.
- **GPU test:** `cuda_pinned_draft_experts_match_pageable` is `#[ignore]`.
- **Tests:** Python suite 569 tests, 2 failures, both inherited from the branch base `23c09607` and fixed on main
  (`test_ww.Packaging` model-cli mention in `FINDINGS.md` / `docs/pack-migration.md`, `test_ww_env` `DS4_*` token in
  `FINDINGS.md:908`; the branch touches neither file). On the merge (below) the suite passes.

### B1 (Medium): `make_plan.py` adds a draft list by default

- **Where:** `tools/make_plan.py:43` (`DRAFT_BUDGET_MIB = 1626`) and `:186` (`--draft-budget-mib` default).
- **Scenario:** after the merge every `WW_EXPERT_STATS` file carries `draft_misses`. The next plan built the usual
  way (`make_plan.py stats… <cold count>`, without `--base`) gets a 128-expert draft list. Booting it pins 1.70 GB of
  host RAM and changes the drafter's miss path, although the lever has no GPU measurement (note status open) and the
  toml note presents the list as built with `--base`.
- **Fix:** default `--draft-budget-mib` to 0 (no draft list) until the GPU bracket promotes the lever; keep 1626 as
  the documented value to pass explicitly. Adjust `tests/test_make_plan.py` and the help text.

## Merging both onto main

`git merge` of A, then B, onto a detached `origin/main` `41da289d` (not pushed):

- A merges cleanly.
- B conflicts only in generated files: `CONFIGURATION.md` and `docs/notes/README.md`. Regenerating them
  (`gen_configuration.py`, `gen_notes_index.py`) resolves both; `src/moe.rs` and `tools/configuration.toml`
  auto-merge.
- The merged tree passes the Python suite (OK, 21 skipped) and
  `tools/ww_build.sh cargo test --release --locked --features recipe-prefill,flashinfer-prefill` run with
  `CUDA_VISIBLE_DEVICES=` (913 + 6 + 14 + 9 passed, 0 failed).
- Whichever branch merges second regenerates the two files.

## C. The GPU job-lock gap

### What ran on the GPUs

- The harness refused boot P2 at 14:07:34: GPUs 1, 2 in use by
  `~/.cache/white-whale-target/release/build/white-whale/e19cfc8a03f4a595/out/white_whale-e19cfc8a03f4a595`
  (`P2-refused.out` of the session's raw data).
- That path is the engine's unit-test binary (`Running unittests src/main.rs`) of the feature build: this review's
  own `cargo test --features recipe-prefill,flashinfer-prefill` run printed the same hash. Not a build script.

### Which tests touch the GPUs

- `ApiConfig::default()` sets `metrics_gpu: true` (`src/api.rs:111`).
- With it, `GET /metrics` calls `live::gpus()`, which runs `cudaSetDevice(d)` and `cudaMemGetInfo` on every visible
  device (`src/api/live.rs:572`, `:594`): a CUDA primary context on each card, GPUs 1 and 2 included.
- Non-ignored tests that reach it with the default:
  - `auth_is_open_without_a_key_and_enforced_per_wire_with_one` (`src/api/conformance_tests.rs:721`, `/metrics`
    with `ApiConfig::default()`);
  - every caller of `streamed_metrics_samples_engine` (`src/api/context_tests.rs:283`, `/metrics` at `:339`;
    20 call sites).
- The liveness tests already opt out ("No `gpu[]` sampling: these tests never touch CUDA",
  `src/api/liveness_tests.rs:31`); the other test helpers do not.

### Why the wrapper let the tests start

- `tools/ww_build.sh` waits before the unfrozen test phase for `test_reason` (`:226`): an open window, a live
  protocol line, or a blocking container without a driver.
- Session transient-headroom's driver held the GPU job lock on fd 9 for its whole life but wrote no protocol line;
  only each `warm_bracket.sh` boot writes one (`benchmarks/harness/lib.sh:166`) and removes it at its end.
- Between boots F1 (harness done 14:07:31) and P2 the host showed no window, no protocol line and no
  `white-whale-bench`: to the wrapper, no session.
- The GPU job lock is taken only when `WW_BUILD_TEST_LOCK` is set (`:596`), which only `tools/test_gpu.sh` does. A
  plain `tools/ww_build.sh cargo test …`, as `AGENTS.md:57` and `docs/testing.md:35–36` document it, takes no lock and
  leaves every GPU visible. Only `tools/test_all.sh` hides them (`export CUDA_VISIBLE_DEVICES=`, `:35`).

### Proposed fix (not built)

1. **Tests stop sampling GPUs:** `metrics_gpu: !cfg!(test)` in `impl Default for ApiConfig` (`src/api.rs:111`).
   Production is unaffected: `ApiConfig::from_env` sets it from `WW_METRICS_GPU` (default 1). Test:
   `assert!(!ApiConfig::default().metrics_gpu)` beside a `from_env` check that it stays true without the variable.
2. **The wrapper's test phase hides the GPUs:** after `wait_until_clear tests`, when `CUDA_VISIBLE_DEVICES` is unset,
   export `CUDA_VISIBLE_DEVICES=` and log it, as `tools/test_all.sh` does. When the caller set it to a non-empty value
   and `WW_BUILD_TEST_LOCK` is unset, default `WW_BUILD_TEST_LOCK` to `${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}`, so
   GPU-visible tests follow the `tools/test_gpu.sh` rule (exit 75 while another job holds it; a caller's own lock
   counts as held).
   - Hiding rather than locking keeps CPU test runs possible during a long session, which holds the lock for hours.
3. **Sandboxed test** in `tests/test_harness_measuring.py`, next to `test_gpu_suite_takes_the_gpu_job_lock`:
   - a fake `cargo` on `PATH` writes `cvd=${CUDA_VISIBLE_DEVICES-unset}` for the test phase (no `--no-run`);
   - without `CUDA_VISIBLE_DEVICES`: exit 0 and the test phase saw `cvd=` (set, empty);
   - with `CUDA_VISIBLE_DEVICES=0,1` and a sibling process holding `WW_GPU_LOCK` (as in the existing test):
     exit 75, no test-phase call; with the lock free: exit 0 and the lock held during the test phase.

Item 1 alone closes the observed case; item 2 also covers any future test that touches CUDA without `#[ignore]`.
