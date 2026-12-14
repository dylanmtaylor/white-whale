<!-- status: record
conclusion: MERGE-with-fixes. Review of fix/env-parsing (b1b086b2, on main fa75b57d; code review H3, M5, M14). Boot-breakage sweep: no false rejection. 2,949 extracted WW_* assignments (672 distinct name/value pairs) from compose.yml, every profile, override.yml, production.env, deploy/.env.example, bundled-cuda.env, the harness pins, tools/test_gpu.sh, the harness drivers and plans, sessions AA-AC and the workstation's generated compose file (defaults and models/.env overrides) went through the engine's own verdict(); every refusal was an extraction artefact or WW_PDL=check outside a pdl-check build (by design), and no deployed name is unknown. Findings: M1 four production-set word settings (WW_HOT_PIN, WW_HOST_PAGE_POLICY, WW_POOL_CLASSES, WW_MEMINFO_CACHE) still read garbage as the default; M2 WW_BATCH_DRAFT_BUDGET_PER_REQUEST garbage or 0 booted and failed every draft step; L1 23 configuration texts still described the old fallbacks; L2 merging main 858f94e8 needs WW_PREFIX_DISK_OPTIONAL in BOOL01 and the build-wrapper names in EXTERNAL; L3 logged fallbacks remain (open). All but L3 fixed on review/env-parsing-fixes. Semantics of the 29 Rust and 33 native sites, the four exact-match native reads and the hot-path caching verified. Engine cargo test on the fixes branch merged with main 858f94e8: 822 + 6 + 17 passed; Python 428 OK. GPU gate G-0 before merge.
link: code-review-ops-2026-12-13.md
-->
# Review: strict environment parsing, `fix/env-parsing` (2026-12-13)

Independent CPU-only review of `origin/fix/env-parsing` (`b1b086b2`, base `main` `fa75b57d`), which fixes
[code review](code-review-ops-2026-12-13.md) H3 (garbage values boot silently), M5 (typos ignored) and M14
(environment reads in hot paths). For whoever merges it.

**Verdict: MERGE-with-fixes** (branch `review/env-parsing-fixes`, merged with `origin/main` `858f94e8`). The boot check
rejects nothing that this host, the repository's deploy files or the harness give the engine. The fixes close two
remaining silent paths and correct the generated configuration reference. Merge after the GPU gate (section 7).

## 1. Boot-breakage sweep (highest priority)

Method: every `WW_*` assignment was extracted and run, one name/value pair at a time, through the engine's own
`env_registry::verdict` and the native table (`ds_env_native_check_in`), in a temporary test of the review build. The
committed test `documented_and_harness_values_pass_the_boot_check` keeps the repository part of it.

| Source | How the value was taken |
|---|---|
| `compose.yml`, `deploy/profiles/*.yml`, `benchmarks/harness/override.yml` | `${VAR:-default}` at its default, and again with the harness identity pins exported |
| `~/llm/models/white-whale.yml` (workstation, generated) | at the defaults, and with `~/llm/models/.env` (`WW_HOST_PREFIX_DIR`, `WW_THINK_STYLE=none`; key lines not read) |
| `benchmarks/harness/production.env`, `deploy/bundled-cuda.env`, `deploy/.env.example` | every line; the example's commented lines as if uncommented |
| `benchmarks/harness/lib.sh` `HARNESS_PINS`, `tools/test_gpu.sh` | literal assignments, including the empty `WW_DEFAULT_MAX_TOKENS=` |
| Harness drivers, `benchmarks/harness/plans/*.md`, `docs/*.md`, `README.md`, `API.md` | every `WW_X=value` token |
| Sessions AA, AB, AC (`benchmarks/results/agents/session-a{a,b,c}-20261213/*.sh`, `run.log`) | every `WW_X=value` token, `BOOT_ENV` strings included |

Result: 2,949 assignments, 672 distinct pairs.

| Outcome | Pairs | Values |
|---|---|---|
| Accepted | all deployed values | includes `WW_DECODE_FUSE=prep,hop,entry`, `WW_PROMPT_ORDER=arrival:short=32768`, `WW_SPEC_VERIFY_SPLIT=64`, `WW_PREFIX_CHECKSUM=sha256`, `WW_TOKENIZER=fast`, `WW_COLD_PLAN=/plans/cold-planning.json`, `WW_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.5+survival:0.2`, `WW_MODEL_ID=DeepSeek V4.1 Flash`, `WW_CONFIDENCE_THRESHOLD=0.4`, `WW_PREFILL_SHARD_SHARE=0.7`, `WW_HOT_PIN=0`, `WW_POOL_CLASSES=0`, every empty value |
| Refused, by design | 1 | `WW_PDL=check` (tools/test_gpu.sh `--pdl-check`, plan `pdl-decode.md`): refused by a build without the `pdl-check` feature, accepted by the build that script makes |
| Refused, extraction artefacts | rest | shell expansions (`$v`, `$CAP`, `${WW_TEST_DEVICE:-0}`), comma-joined `/admin/flags` flip specs (`1,WW_PREFIX_QUEUE_PIN=1`), plan placeholders (`<N>`, `k`) |
| Unknown names | 0 deployed | only plan text of designs never built (`WW_LOOKUP_MIN_MATCH`, `WW_PREFIX_SHARE_ENDS`, ...) and the doc placeholder `WW_X` |

- **No false rejection.** No deployed name is unknown either, so production boots without the warning line.
- **Legacy names:** none on this host (`~/llm/models/.env`, the generated compose file, the harness); `check_names` 0.
- **Image:** the only `WW_*` the images set is `WW_BUILD_REVISION` (registered).
- **Floats and lists** (`WW_THINKING_TEMPERATURE`, tau values, `WW_GPUS=1,2`) are either runtime flags with their own
  validator (all deployed values pass) or not checked (setup names, paths, ids).

## 2. Findings

| # | Severity | Finding | Failing input | Status |
|---|---|---|---|---|
| M1 | Medium | The boot check covers runtime flags, `INTS`, `BOOL01` and the native table, but not the 20 `enum` settings that are neither runtime flags nor native reads. Four of them are set by production and read an unknown word as the default: `WW_HOT_PIN` (anything but 1/2 = no pin), `WW_HOST_PAGE_POLICY` (anything but cold/drop = keep), `WW_POOL_CLASSES` (anything but 1/2 = off), `WW_MEMINFO_CACHE` (logs once, cache off). The branch's rule "a bad value fails the boot" was not true for them. | `WW_HOT_PIN=true`, `WW_HOST_PAGE_POLICY=Cold`, `WW_MEMINFO_CACHE="2 "` boot and change production silently | Fixed: `env_registry::CHOICES` (the readers' words plus "0", which compose.yml and the workstation use) checked by `refusal`; test `silent_word_settings_fail_the_boot` |
| M2 | Medium | `WW_BATCH_DRAFT_BUDGET_PER_REQUEST` (`kind = "int"`) was in neither `INTS` nor the runtime flags. Its reader fails on garbage, but only at the first draft step, and then on every step. | `WW_BATCH_DRAFT_BUDGET_PER_REQUEST=4x` or `=0` boots; every draft call errors | Fixed: in `env::INTS` (1..=u32), read through `env::int_opt` |
| L1 | Low (docs) | 23 configuration texts (22 names) still described the pre-branch fallbacks, so `CONFIGURATION.md` was untrue: 11 bool defaults "on; any value but "0"", `WW_DECODE_GRAPH` "Any other value is off", `WW_DECODE_INDEX_MMA` "anything else is off", `WW_MOE_CACHE_MAX_GIB` "Invalid values count as unset at boot", `WW_PROMPT_BUFFER_RELEASE` "log an error and run without it", `WW_EARLY_STAGING`, `WW_FAST_ATTN_V3_MIN_ROWS`, `WW_MEMINFO_CACHE_PREQUERY` / `_STRICT`, `WW_ADMIN_FLAGS`, `WW_BENCH_ATTN`, `WW_MEMINFO_CACHE` | `WW_WIDE_STAGE=yes`: the reference said "on", the boot fails | Fixed in `tools/configuration.toml`, regenerated |
| L2 | Low (merge) | Merging `main` `858f94e8` breaks the registry tests: the new bool `WW_PREFIX_DISK_OPTIONAL` is missing from `BOOL01`, and the build wrapper and measurement names (`WW_BUILD_*`, `WW_MEASURE_*`, `WW_MEASURING_FILE` / `_PROTOCOL`, `WW_RESTORE_OWNER`) from `EXTERNAL`. The new integer flags (`WW_PREFIX_PERSIST_*`, `WW_PREFIX_DISK_TOUCH_S`) are runtime flags and pass. | `bool01_and_ints_match_the_configuration_kinds`, `unknown_names_are_reported` | Fixed in the merge |
| L3 | Low | Logged fallbacks remain outside the check: `WW_CP_INDEX_BLOCK` in range but not a multiple of 16 (logs, uses 8192); `WW_PROMPT_BUFFER_RELEASE_FLOOR_MIB` / `_IDLE_STEPS`, `WW_PEER_OUTPUT_RING` / `_MAX_MIB`, `WW_MEMINFO_CACHE_EVERY` / `_DRIFT_MIB` (log, feature off). None is set by production. | `WW_CP_INDEX_BLOCK=1030`, `WW_PROMPT_BUFFER_RELEASE_FLOOR_MIB=4G` | Open (F2) |
| L4 | Low | Behaviour changes not listed by the branch: an empty `WW_FREE_BATCH_SPIN_US` was `atoi("") = 0` µs and is now the default 15; values the boot readers used unclamped and the runtime validators refuse now fail the boot: `WW_INDEX_SELECT_BATCH_MIB` > 512 (reader: any > 0), `WW_IDLE_TOOL_PREFILL_MAX_TOKENS` > 524288 (reader clamps to the context), negative `WW_COLD_CTAS` (read as no cap). | none deployed | Recorded here |

## 3. Semantics of the migrated reads

- **Rust (29 sites).** Every valid value parses to the same number as before. Ranges are the old filters where one
  existed (`WW_OWNER_DIV` 2..=16, `WW_PROMPT_GROUPS` 1..=64, `WW_TP2_GROUP_ROWS` 128..=65535, `WW_TP2_MIN_ROWS`
  1..=65536, the slice counts 1..=8 / 1..=16, `WW_COLD_RING` ≥ 1). New upper bounds sit far above any meaningful value
  (u32 rows, 16 TiB in MiB) or match the consumer (`WW_CPU_EXPERTS_MAX_T` 1..=128 = the native init check). Empty and
  unset still give the default at every site. `WW_SHARD_VERIFY`'s budget and the checked count use one cached value
  (it was read twice).
- **Native (33 reads).** Each old rule reads every 0/1 value as before (`v[0]=='1'`, `!= '0'`, exact `"1"`); empty
  keeps its old meaning (off for the `== '1'` readers, on for the `!= '0'` ones). `WW_HOP_FUSION_TP_RETURN` keeps
  "push" for anything but `direct` among valid words. The integer readers agree with `INTS` (parity test).
- **The four exact-match reads** (`WW_EXPAND_PREPARE_V2`, `WW_FAST_ATTN_V2`, `WW_FAST_ATTN_V3`,
  `WW_FAST_ATTN_V3_MIN_ROWS`) accept exactly what their runtime validators accept, so the boot check covers them.
- **`BOOL01`** equals the 217 (now 218) `kind = "bool"` flags. No bool reader outside tests gives `2` or `auto` a
  meaning; the 0/1/2 settings (`WW_DECODE_GRAPH`, `WW_POOL_CLASSES`, `WW_HOT_PIN`, `WW_MEMINFO_CACHE`, ...) are
  `enum`. Readers documented as "any value but 0" now see only 0 or 1.
- **`WW_POOL_SLACK_FREE`.** The first-character rule ("1…" on, "00" automatic) was documented only in the toml note;
  the ledger (round 43) and API.md use exact `0` / `1`. `src/moe/meminfo.rs` still tests the first character, which is
  the same as `1` once the boot admits only 0/1.

## 4. Hot-path caching

- Every moved read is boot-only (`WW_DEBUG_SYNC`, `WW_ACT_TRACE`, `WW_Y_BF16`, `WW_H_BF16`, `WW_TREE_PROBE`,
  `WW_ADAPTIVE_DRAFT_BUDGET[_TRACE]`, `WW_BATCH_DRAFT_BUDGET_PER_REQUEST`, `WW_PREFILL_ROUTER_BOUNDS`,
  `WW_SHARD_VERIFY`), or the boot side of a runtime flag whose cell is still read at the same point
  (`WW_CONFIDENCE_THRESHOLD`, `_BATCH_DELTA`, `_TRACE` in `Gate::configured_with`, once per draft call). No runtime
  flag changes when it takes effect.
- The engine sets no `WW_*` variable after the boot check (only `CUDA_VISIBLE_DEVICES`, the cuBLAS variable, and the
  CLI's `WW_DRAFTER` / `WW_SPEC_K` before it), so a cached value is the value a fresh read would give.
- `WW_DEBUG_SYNC` and `WW_ACT_TRACE` still need exactly `1` (the 2026-12 fix). The lazy stage texts use the same
  `format!` strings, so the messages are unchanged when on.
- `env::var_os` skips the legacy lookup after `normalize_process_env`; a test calls that function too, which only
  removes the test's own legacy names.

## 5. M5: the host-side gap (follow-up F1)

Confirmed: no service has `env_file:`; `--env-file` (`tools/ww`, the harness) feeds only interpolation. A misspelled
name in `deploy/.env`, `~/llm/models/.env` or an `ENV=VAL` harness argument never reaches the engine, and a known
name that the compose files do not list is dropped as well.

Follow-up F1 (not built):

| Item | Specification |
|---|---|
| Where | `tools/ww up` and `tools/ww env --check`; the harness `apply_env` (lib.sh) before every boot |
| Names | each `WW_*` name from the env files `tools/ww` reads, the exported shell environment and the caller's `ENV=VAL` arguments: warn when it is not a `[flags]`, `[setup]` or harness/tool name (`tools/configuration.toml` plus the `EXTERNAL` list, exported as data so Python can read it) |
| Dropped names | warn when a known engine flag is set but no compose file in use lists it (`docker compose config` shows the resolved environment) |
| Values | run the engine's own check instead of a Python copy: a CUDA-free `white-whale check-env` action that calls `env_registry::check_boot` and exits; `tools/ww` runs it through `docker compose run --rm --no-deps white-whale check-env`, so it sees exactly the environment `up` would give |
| Severity | warnings by default; the harness makes them fatal (its typos waste GPU time) |
| Test | `tests/test_ww.py`: a typo in a temporary env file and a listed-but-not-passed name are both reported |

## 6. Conventions and tests

- Registrations: `WW_STRICT_ENV` in `FLAGS`, `BOOL01` and the toml (boot-only reason stated); the CONTRIBUTING rule
  is in place; `CONFIGURATION.md` regenerated (`--check` clean).
- Sampled toml notes (12): `WW_COLD_CTAS`, `WW_FULL_TAIL_ROWS`, `WW_MOE_HEADROOM_MIB` (compose 4096, profile 1024),
  `WW_COLLECT_SLICES` (profile 4), `WW_FAST_BUILD`, `WW_CPU_EXPERTS_MAX_T`, `WW_ENGRAM_RETURN_SLICES`,
  `WW_DECODE_GRAPH_MAX`, `WW_INDEX_SELECT_BATCH_MIB`, `WW_HOT_VERIFY`, `WW_ACT_TRACE`, `WW_CONFIDENCE_TRACE`: true.
  The untrue ones are L1.
- Tests are meaningful: the review's failing scenarios each fail the boot, every runtime validator refuses garbage
  with the 400 text, parser parity on probe values, the deploy scan, the source lints. Added: the M1 test and the
  documented/harness value scan.
- `check_names`: 0 live pre-rename names; `check_links` clean; notes index regenerated.

| Run | Result |
|---|---|
| Engine `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` (fixes branch, merged with `858f94e8`, `tools/ww_build.sh`) | 822 + 6 + 17 passed, 0 failed (128 + 0 + 1 ignored: GPU tests) |
| `python3 -m unittest discover -s tests` (fixes branch) | 428 OK, 5 skipped |

## 7. GPU gate

| Gate | Pass condition |
|---|---|
| G-0 | One production-flag boot of the new image (`tools/ww up` with `deploy/profiles/tp2-prefill.yml`, and the workstation's rotation entry): the boot reaches `/health` 200, the log has no `invalid environment` and no `unknown WW_* names` line, `/admin/flags` reports the production values, and the planning greedy digest matches the reference with the harness pins (`2bb91304ddcd`) |
| G-1 (cheap) | The same image with one bad value (`WW_HOT_PIN=true` via `docker run -e`): the boot fails before the model opens, with that line |

## 8. GPU gate run (appended 2026-12-13, [session AD](../../benchmarks/reports/session-ad-20261213.md))

| Gate | Result |
|---|---|
| G-0 | pass. `tools/ww up` (compose.yml + `deploy/profiles/tp2-prefill.yml`) of `white-whale:4c1fe9e` on a scratch tier: `/health` 200 after 77 s, no `invalid environment` and no `unknown WW_* names` line, `/admin/flags` = `production.env` (45 reported settings, none differs). Planning `2bb91304ddcd` with the harness pins and `c72046787758` with turn steps on; prime, coding prime, C1, `plan1` hashes unchanged. The workstation's rotation entry was not booted with this image (production not rolled) |
| G-1 | pass. `WW_HOT_PIN=true` and `WW_FAULT_EXIT_SECONDS=30s`: exit 1 after 0.5 s with the `invalid environment` line, no `Opened checkpoint`, port 8001 free |
