<!-- status: record
conclusion: MERGE-with-fixes. Review of feature/ww-cli (44fd6a96, on main 612714f0). tools/ww replaces model-cli in the repo and becomes the harness's production stop/restore. Rendered with docker compose config, the new production container equals model-cli's on this host in image, project, container, user, restart, network, GPUs, port, command, prefix dir, model id, key and WW_DEFAULT_MAX_TOKENS. The one behaviour difference: compose.yml sets WW_DEBUG_SYNC="0", which two is_some() checks treat as on (a per-layer MoE flush); it needs a decision. Fixed on feature/ww-cli-fixes (112af49d): a restore from a linked worktree left production down; restore failures were silent; the client key could differ from the server key; vllm_reference did not wait for the GPUs; switch-image lost silently to the bridge; deploy/.env's 65536 cap reached harness boots. Open: production follows the restoring checkout's branch (WW_PROD_REPO pins it).
link: ../operate.md
-->
# Review: `tools/ww` replaces model-cli (2026-12-11)

Independent review of `origin/feature/ww-cli` (`44fd6a96`), diffed against `origin/main` (`612714f0`). The branch
adds `tools/ww` (stdlib Python: `up/down/status/logs/env/client/top/switch-image/rollback`). It switches
`benchmarks/harness/lib.sh` `stop_production` / `restore_production` from `model-cli` to `tools/ww`. Env and key
resolution go through `deploy/.env` plus its `WW_ENV_FILE` bridge, and nothing under `~/llm` is read by default.

**Verdict: MERGE-with-fixes.**

- Merge `feature/ww-cli-fixes` (`112af49d`, three commits on the branch, tests included).
- Before the first harness restore after the merge, decide finding 1 (`WW_DEBUG_SYNC`).
- Production stays up in every case the old path covered. The new path refused in one case: a harness run from a
  linked worktree. That case is fixed.

## Compose equivalence (finding list)

Method: `docker compose config` of both sources on this host, with the key redacted.

- **Old:** `-p models -f ~/llm/models/white-whale.yml`, which auto-loads `~/llm/models/.env`.
- **New:** `-p models --env-file <main>/deploy/.env --env-file ~/llm/models/.env -f compose.yml -f deploy/profiles/tp2-prefill.yml`. These are the files `tools/ww up` passes from the main checkout.

**Identical:** project `models`, container `white-whale`, image `white-whale:latest`, `user: 1000:1000`,
`restart: always`, `init`, `stop_grace_period: 4m`, `network_mode: host`, `runtime: nvidia`,
`NVIDIA_VISIBLE_DEVICES=1,2`, `CUDA_VISIBLE_DEVICES=0,1`, port 8001, the command (`--max-model-len 524288 --chunk-size 12288`),
the prefix bind `/home/theo/.cache/white-whale/prefix`, the model and CUDA mounts, `WW_MODEL_ID`,
`WW_DEFAULT_MAX_TOKENS=65536` (from `deploy/.env`), `WW_THINK_STYLE=none`, the key, and the healthcheck (quoting only).

Differences:

| # | Difference | Effect |
|---|---|---|
| 1 | `WW_DEBUG_SYNC: "0"` (compose.yml) — absent in model-cli's file | **Behaviour change.** `src/batch.rs:1012` and `src/prompt_lanes_forward.rs:465` test `var_os("WW_DEBUG_SYNC").is_some()`, so `"0"` flushes the deferred MoE finish after every MoE layer (`moe::flush_deferred_finish`). With model-cli the finish stays deferred into the next expand/prepare. Every harness boot has run with the flush; production via model-cli has not. Finding 1 |
| 2 | 16 names set explicitly to the engine defaults: `WW_ADAPTIVE_DRAFT_BUDGET(_TRACE)=0`, `WW_BATCH_DRAFT_BUDGET_PER_REQUEST=""`, `WW_COLD_CTAS=0`, `WW_COLD_RING=256`, `WW_DROP_UNSUPPORTED_TOOLS=0`, `WW_EXPERT_STATS=""`, `WW_MODEL_ALIASES=<default list>`, `WW_MOE_CUDA_GRAPH(_TRACE)=0`, `WW_MOE_STATS=0`, `WW_PEER_REDUCE=1`, `WW_PREFILL_SHARD_MIN_REMAINING=16384`, `WW_PREFILL_TIMING=0`, `WW_SPEC_ACCEPT=exact`, `WW_STEP_TIMING=0` | None: each parser was checked against its source default (empty strings are treated as unset where they appear) |
| 3 | 10 value-less pass-throughs (`WW_SPEC_K`, `WW_PREFIX_SHARE_*`, `WW_PREFIX_TURN_*`, `WW_SPEC_ACCEPT_EPS/DELTA`, `WW_SPEC_SAMPLING_*`, `WW_TP2_PREFILL_EXPERT_GIB`) | None for the restore, because `production_env` strips `WW_*`. A hand `ww up` from a shell that exports one passes it in |
| 4 | `pull_policy: never` missing | Low: `ww up` checks the image before compose. A hand `docker compose up` without the image would try a registry pull |
| 5 | `build: .` present | None: `ww up` passes `--no-build` |
| 6 | `/plans` source = `<checkout>/plans` | Same path from the main checkout. From a worktree it was the worktree's `plans/` (finding 2) |

## Findings (by severity)

1. **HIGH (open, needs a decision): `WW_DEBUG_SYNC="0"` turns on a diagnostic path.** See difference 1. The first
   `ww up` restore switches production from "no flush" to "flush per MoE layer". Outputs are most likely
   identical, because it is the same finish kernel launched earlier. The speed effect has not been measured.
   Pick one of these (none applied here, because each one changes either production or the harness's baseline):
   - (a) In `src/batch.rs` and `src/prompt_lanes_forward.rs`, test `== Ok("1")`, as `runtime.rs:1981` does. Then
     validate it as a candidate in the next bracket.
   - (b) Make it a pass-through (`WW_DEBUG_SYNC:`) in `compose.yml`, which keeps production as it is today.
   - (c) Accept the harness behaviour for production.

   The same `is_some()` pattern also applies to `WW_ACT_TRACE`, which no compose file sets.
2. **HIGH (fixed): a restore from a linked worktree left production down.** `deploy/.env` is gitignored, so a
   worktree has none, and `ww up` refused ("no env file"). `restore_production` discarded the output (`>/dev/null
   || true`).
   - Scenario: any driver run from `git worktree add ...` with `STOP_PRODUCTION=1`.
   - Even with an env file, production would have mounted the worktree's `plans/`, which disappears with the worktree.
   - Fix (`lib.sh`): `WW_PROD_REPO`. Default: this checkout when it has `deploy/.env`, else the main worktree when it
     has `deploy/.env` and `tools/ww`. The restore now logs to `<out>/restore.log` and prints `restore_production FAILED (exit N)` on failure.
   - Test: a real `git worktree`.
3. **HIGH (design, documented): production follows the restoring checkout's branch.** model-cli started production
   from a separately promoted template. `ww up` uses the checkout's `compose.yml` and profile. Today the main
   checkout is on `perf/prefill-round3`, whose compose files equal main's. A branch that changes a profile default
   would become production at the next restore, running on the old image. `docs/workstation.md` now says so.
   Pinning `WW_PROD_REPO` to a `main` checkout removes the risk.
4. **MEDIUM (fixed): the clients' key differed from the server's.** Compose gives the server
   `${WW_API_KEY:-${LITELLM_MASTER_KEY}}` merged over all env files. `ww_env.py`, `ww_env.sh`, `tools/ww` and
   `ww-top` instead walked the files one at a time.
   - Scenario: `deploy/.env` sets `WW_API_KEY=a` and the bridge sets `LITELLM_MASTER_KEY=b`. The server used `a`
     (checked with `compose config`), the clients sent `b`, and every request got 401.
   - The old test enshrined the mismatch ("the bridge wins").
   - Fix: look up name by name across all files (the bridge still wins for the same name), in all four
     implementations, with Python and Rust tests.
   - When `WW_ENV_FILE` names a file with only `LITELLM_MASTER_KEY`, both sides use that key (no change).
5. **MEDIUM (fixed): harness boots now read `deploy/.env`.** On this host that added `WW_DEFAULT_MAX_TOKENS=65536`
   to every harness engine; before, the harness read only `~/llm/models/.env`. It is now pinned empty in
   `HARNESS_PINS`, and the restore still gets it.
6. **MEDIUM (fixed): `vllm_reference.sh` checked the GPUs once, right after `stop_production`.**
   - A slow GPU release gave a spurious exit 1.
   - When another server held the GPUs, the EXIT trap restored White Whale onto busy GPUs: a crash loop under
     `restart: always`.
   - Fix: poll for up to 60 s (as `warm_bracket.sh` does). If the GPUs are still busy, set `RESTORE=0` with a loud message.
7. **MEDIUM (fixed): `switch-image` / `rollback` lost silently to the bridge.** `WW_TP2_IMAGE` in
   `~/llm/models/.env` (which AGENTS.md suggests for model-cli) or in the shell overrides `deploy/.env`. Both
   commands now warn when the image still resolves to something else. A newly created `deploy/.env` gets mode 600.
8. **LOW:**
   - `WW_ENV_FILE` survives `production_env`: a harness session that exports it starts production with only that
     file, without `deploy/.env` (`WW_DEFAULT_MAX_TOKENS`, the image choice). This is now documented. On this host,
     moving `WW_DEFAULT_MAX_TOKENS=65536` into `~/llm/models/.env` would make it robust.
   - `turn_ttft.sh end` smokes the engine directly unless `LITELLM_BASE` is set, so it no longer covers the LiteLLM
     route. This host's values are now in `docs/workstation.md`.
   - `vllm_reference.sh` needs `VLLM_COMPOSE=~/llm/models/dsv41-flash-exl3.yml` on this host (project dir
     `~/llm/models`, project `models`, both by default). Documented.
   - `ww up` does not stop another rotation model, as `model-cli switch` did. That is harmless in the harness,
     which frees the GPUs first.
   - `switch-image` to the current tag adds a no-op history line.
   - The pi/omp `client` lines are reconstructions that have not had a live run (API.md says so). The claude,
     codex and opencode lines match API.md "Client recipes" and the 2026-12-09 validation.
   - `clients.py` dropped its `pi-deepseek` check.
   - The `ww top` fallback needs an image with `white-whale top` (`feature/engine-top`).
   - The model-cli template is a second copy of the production settings, so the two drift (finding 1 is an
     existing example).

## Answers to the brief

- **Project `models`:** model-cli and `ww` address the same project and service, so `model-cli stop` and `ww down`
  are interchangeable. The harness always passes `-p white-whale-bench` (`lib.sh` `compose()`), so it stays
  distinct. No harness path uses `-p models` except `vllm_reference.sh`, which only acts on the
  `dsv41-flash-exl3` service.
- **Refusal without an env file:** justified. A default start would serve an open, keyless server on 0.0.0.0
  without the workstation's output cap. With finding 2 fixed, the only remaining case is a host without any
  `deploy/.env`, and the restore now reports it.
- **Missing image:** refused before compose and before the legacy container is stopped.
- **Legacy container:** `dsv41-flash-rust` is stopped and removed by `ww up` and by `stop_production`.
- **Leaking `WW_*`:** stripped as before (test). `WW_ENV_FILE` is kept on purpose (finding 8).
- **Waiting:** `--wait` with a 900 s timeout comfortably covers an 80-190 s boot (healthcheck start_period 300 s,
  interval 15 s). `/health` is bound only when the engine logs `serving`, and `ww` checks it again.
- **`env`, `-I`, exit codes:**
  - `ww env` and `status` print only where the key comes from.
  - `python3 -I` works because `tools/` is put on `sys.path` explicitly.
  - Exit codes: `up` exits with the compose exit code, or 1 on a failed health check. `status` exits 1 when not
    healthy.
- **switch-image / rollback:**
  - Other lines of `deploy/.env` are preserved.
  - History lines are `# ww: previous WW_TP2_IMAGE=<tag> (<UTC stamp>)`. Rollback consumes the last one, so
    repeated rollbacks walk back, and falls back to `CHANGELOG.md`.
  - Switching is idempotent apart from the extra history line.
- **Docs:** README, operate, setup, API and the harness README use `ww`. `docs/workstation.md` keeps the model-cli
  section, which is the right place. The "image first, then the template and `model-cli sync`" order is now
  stated there.

## Tests

- **Python suite:** 321 tests OK on `feature/ww-cli` and 323 OK on the fixes branch (5 skipped). `tests/test_ww.py`
  has 25 tests, not 39, against a fake `docker` and `mock_engine.py`. They check argv, the env files and file
  edits, which is meaningful for the wrapper. They cannot see compose-level differences, hence the rendered diff
  above. The branch adds 28 test functions in total.
- **`bash -n`:** 268 tracked scripts, 0 failures. `gen_configuration --check`, `check_names` and
  `env_rename --check` are clean.
- **cargo:** `cargo test -p ww-top --locked` on the fixes tree compiles and passes 18 (14 unit, including the new
  key-order case, plus 4 stub). The root `cargo test --release --locked --features recipe-prefill,flashinfer-prefill`
  was not run: the build slot never had 10 quiet minutes (another agent's release build, then a new
  `white-whale-bench` GPU session). Run it before merging; the only Rust change on either branch is in `ww-top`.
