# Contributing

Engine conventions that apply to every change, for anyone who edits the engine, its tools or its docs.
Docs layout: [docs/README.md](docs/README.md); tests: [docs/testing.md](docs/testing.md).

## Runtime flags

Rule (2026-12-11): **every new engine flag is runtime-switchable by default**, so
[warm brackets](docs/glossary.md#bracket) can flip it on one primed engine instead of booting cold per arm:

| Arm type | Time per arm |
|---|---|
| Runtime flip on a primed engine | ~3 min |
| Cold boot | ~10–45 min |

- **How.** Register the flag in `FLAGS` (`src/runtime_flags.rs`) with three parts:
  - a strict validator;
  - the boot reader's own parse as `encode`;
  - an `Override` cell.

  The reader consults the cell (one relaxed load) before its boot path, so with no runtime change it behaves exactly
  as before. Cells change only at the top of the scheduler loop, between engine calls. Read the value once per step,
  per prompt layer, per draft call or at a request's admission; never cache it across those boundaries.
- **Identity.** A runtime value must behave exactly like a boot with that value: share the parse with the boot
  reader, and add a unit test (`src/runtime_flags/tests.rs`) that sets the flag through the store, reads it at the
  next boundary, returns to the boot value on reset, and refuses an invalid value with the store's 400 text.
- **Conditions.** A value that is only safe on some boots (a lookup wider than the warm-up verified, sharing on a
  boot where it would be inert) is refused in `condition_refusal`; a change that must not meet live sessions is
  `idle_only` (409 while a session is resident or waiting).
- **Boot-only needs a reason**, written in the flag's `note` in `tools/configuration.toml` ("Boot-only: ...").
  Valid reasons:
  - memory sized or allocated at boot;
  - a prefix-store namespace or snapshot key;
  - captured CUDA graphs, streams or threads created at boot;
  - per-session state whose layout depends on the value.

  The current list and the reasons: [docs/notes/runtime-flags-2026-12-11.md](docs/notes/runtime-flags-2026-12-11.md).
- Then regenerate `CONFIGURATION.md` (`python3 tools/gen_configuration.py`) and add the flag to the harness tests'
  value lists; warm-bracket usage: [benchmarks/harness/README.md](benchmarks/harness/README.md), "Runtime arm vs boot
  arm".

## Reading the environment

Rule (2026-12-13, [code review H3, M5, M14](docs/notes/code-review-ops-2026-12-13.md)): **a bad value fails the
boot; it is never read as the default.**

| Value kind | Rust reader | Native reader | Registered in |
|---|---|---|---|
| Integer | `env::int_or(name, default)` / `env::int_opt(name)` | `ww_env_int(name, default, lo, hi)` | `env::INTS` (range, unit) |
| Integer with its own parse (a bound that depends on another setting) | the module's strict parse, over a lookup | — | `env_registry::PARSED` (the boot check runs that parse) |
| 0/1 switch | exact `"1"` / `"0"` test, or `env::bool01_or` | `ww_env_bool01(name, default)` | `env_registry::BOOL01` (= `kind = "bool"` in the toml) |
| Word list | the module's own strict parser | `ww_env_choice(name, "a,b", default)` | the native table `native/env_check.cu` |
| Runtime flag | the flag's `encode` | the force cell | `runtime_flags::FLAGS` (its `valid` runs at boot too) |

- **No raw parse fallbacks.** Never `var(..).ok().and_then(|v| v.parse().ok()).unwrap_or(d)`, `atoi`,
  `v[0] == '1'` or `v[0] != '0'`. Sizes are plain integers in the unit of the name (`_MIB`: `4096`, never `4G`).
- **The boot check.** `env_registry::check_boot` validates every set `WW_*` value before the model opens, including
  the native table (`ds_env_native_check`), and lists unknown names (`WW_STRICT_ENV=1` makes them fatal). Add a
  new name to `FLAGS` and its kind to the table above; the registry tests fail until both agree with
  `tools/configuration.toml`.
- **Every integer is checked before the load** (2026-12-13, [API pass 2 N2](docs/notes/code-review-api-pass2-2026-12-13.md#n2-serve-time-settings-are-validated-after-the-model-load)):
  a `kind = "int"` setting without an entry in one of the tables above fails
  `every_integer_setting_is_checked_before_the_load`, even when its reader parses strictly after the load.
- **No environment reads in hot paths.** Code that runs per layer, per step or per draft call reads a boot-only
  value through a `OnceLock` (as `runtime::debug_sync_on`) and a runtime flag through its `Override` cell. Stage
  text for diagnostics is built lazily (`debug_sync_with(|| format!(..))`). `env_registry` tests lint `batch.rs`,
  `prompt_lanes_forward.rs` and `draft.rs`.

## Kernel variants chosen at launch (`WW_PDL`)

Rule (2026-12-12): **a launch-time lever must not cost the default path a single instruction.** Programmatic
dependent launch is the model ([note §9](docs/notes/pdl-decode-2026-12-12.md#9-lean-flag-off-path-2026-12-12)):

- **Two instantiations, chosen at launch.** A kernel that may carry the PDL attribute is a template whose last
  parameter is `bool Pdl`. The kernel never reads a mode.
  - It begins with `ww_pdl_wait<Pdl>();`. If it triggers, it ends with `ww_pdl_trigger<Pdl>();`.
    Both are empty when `Pdl` is false.
  - Launch it as `ww_launch(WW_PDL_KERNEL(kernel<..., Pdl>), grid, block, smem, stream, args...)` (`native/pdl.cuh`).
  - Name it with `false` everywhere else.
- **Identity.** The `Pdl = false` instantiation must compile to SASS that is byte-identical to the kernel before the
  conversion. Check with `python3 tools/sass_diff.py --base origin/main` (no GPU). The static check
  `pdl::tests::pdl_wait_placement_static_check` enforces the source rules.
- **Debug code is a build feature.** `WW_PDL=check` (the race amplifier) is compiled only with the cargo feature
  `pdl-check` (nvcc gets `-DWW_PDL_CHECK`). Production builds refuse `check` at boot and through `/admin/flags`.
  GPU identity and racecheck runs use `tools/test_gpu.sh --pdl-check`.

## Prefix-tier epoch

Rule (2026-12-13, [review P1](docs/notes/code-review-prefix-2026-12-13.md#p1-the-namespace-misses-the-engine-build-and-most-prompt-path-flags-high)):
**a change that can alter the KV bytes a prompt chunk writes bumps `PROMPT_PATH_EPOCH` (`src/prefix.rs`) in the same
commit.** The [prefix tier](docs/glossary.md#prefix-tier) keys every snapshot on two things:

- the epoch;
- the boot values of `PROMPT_NUMERICS_FLAGS`.

So a tier written under other arithmetic is a miss (a cold prefill), never a restore. The build itself is not hashed:
a docs-only or decode-only roll keeps the tier warm.

Checklist for a change on the prompt path (prefill kernels in `native/`, `src/attention*.rs`, `src/moe*.rs` prompt
groups, `src/residual.rs`, `src/model.rs` chunk handling):

- **Kernel or arithmetic change** (a new kernel, a different reduction order or tile split, a precision, a fused
  epilogue) on the prompt path: bump `PROMPT_PATH_EPOCH` and add a row to its table, even when the change is gated
  by a flag that is off by default (the flag's default path may still move).
- **New flag** that selects a prompt-path kernel, precision, row split or expert placement: add it to
  `PROMPT_NUMERICS_FLAGS` (sorted). A flag that only moves I/O, staging, memory, threads or decode stays out.
- **Gate** (a flag ANDed into a listed flag's read, so it can switch that flag's arithmetic off): list it in
  `PROMPT_NUMERICS_FLAGS` and as a (gate, gated) pair in `PROMPT_NUMERICS_GATES`, whatever it does itself
  ([pass-2 review N1](docs/notes/code-review-prefix-pass2-2026-12-13.md#n1-the-key-misses-two-gating-flags)).
- **New default** of a listed flag: bump the epoch (the key hashes the raw value, so an unset flag whose default
  changed would otherwise keep its key).
- **Runtime-switchable** prompt-numerics flag: list it in `RUNTIME_PROMPT_NUMERICS` (the test
  `prompt_numerics_flags_are_registered_and_the_runtime_ones_listed` enforces it) and say in its `note` that a
  runtime flip is not in the key. Prefer boot-only for new ones.
- **Bit-identical by construction** (shown by the identity gate on the cold path, with the same KV bytes): no bump;
  say so in the commit message.

When unsure, bump: the cost is one cold prefill per conversation, the alternative is restored KV of other arithmetic.

## Build script (`build.rs`)

Rule (2026-12-13): **the native build output depends only on the sources, the flags and the toolchain.** Units
compile in parallel and come from a shared object cache ([Native build](docs/setup.md#native-build)), so:

- Nothing in `build.rs` or `build_support/` may depend on the wall clock, the checkout path, the directory order or
  the worker count for its output. File mtimes only order cache eviction.
- Every nvcc input goes on the unit's argument list or is a file nvcc reads through `#include`: the cache key covers
  exactly those (plus the toolchain). A new environment variable that changes a compile becomes an nvcc argument in
  `build.rs`; never let nvcc read it directly.
- A header generated into `OUT_DIR` must not use `__FILE__`, and no debug or line-info flag (`-g`, `-G`,
  `-lineinfo`) may be added without checking `portable_out_dir` in `build_support/nvcc.rs`: either would put the
  checkout path into an object.
- Check a change to the build with `WW_NVCC_JOBS=1 WW_NVCC_CACHE=` against the default: the `libwhitewhale.a`
  hashes must match ([Native build](docs/setup.md#native-build)); `tests/nvcc_cache.rs` covers the key.

## Production promotions

- A promoted setting goes into `deploy/profiles/tp2-prefill.yml` (the production settings); roll it out with
  `tools/ww down` and `tools/ww up` ([docs/operate.md](docs/operate.md#upgrade-and-rollback)).
- The same setting goes into `deploy/compose.published.yml`, the single-file copy for the published image;
  `tests/test_compose_published.py` fails until both carry it. Its image default is `latest`, so a release needs no
  version edit there.
- A promoted value that differs from the engine default also goes into the README's no-clone `compose.yml`
  ([Run without cloning](README.md#run-without-cloning)), copied from `deploy/compose.published.yml`;
  `tests/test_readme_compose.py` fails until it does. The block's image default is `latest`, so a release needs no
  version edit there either.
- The image bundles `plans/*.json` at `/plans` (both Dockerfiles), so a new or changed plan reaches published users
  with the next release; `tests/test_bundled_plans.py` checks the copy and the plan table in
  [docs/setup.md](docs/setup.md#bundled-plans).
- A promoted image is the one the session tested, never a rebuild of HEAD at roll time
  ([Image selection](docs/operate.md#image-selection)). Two commands do it, and nothing else moves `latest` or the pin:
  - `LATEST=1 deploy/build-image.sh promote white-whale:<sha>`: a retag; production follows `white-whale:latest`.
  - `tools/ww switch-image white-whale:<sha>`: a pin.
- A change to the prompt path's arithmetic bumps the prefix-tier epoch ([below](#prefix-tier-epoch)) instead of a
  manual wipe.
- Repo scripts and docs use only public tools: `tools/ww`, Docker Compose with this repo's compose files, the HTTP
  API. When a host-private tool (such as a workstation's model rotation) offers something the repo needs, add it to
  `tools/ww` (or another tool in this repo) and use that; host integrations are described only in
  [docs/workstation.md](docs/workstation.md).
- Every production promotion adds a [CHANGELOG.md](CHANGELOG.md) entry (newest first: image tag, date, change,
  record links) and updates the current image in [docs/workstation.md](docs/workstation.md).
- A release tag (`git tag vX.Y.Z && git push origin vX.Y.Z`) needs a `## vX.Y.Z` CHANGELOG section first. The release
  workflow publishes the image and creates the GitHub Release with that section as its notes.

## Builds and harness drivers

Rule (2026-12-13): builds run beside GPU sessions, so measurements must say when they are timed.

- **Builds.** Run cargo and image builds through `tools/ww_build.sh` (memory cap, shared target directory, frozen
  during timed windows; [AGENTS.md, "Build and test"](AGENTS.md#build-and-test)). Scripts that build call it too
  (`tools/test_all.sh` does).
- **Timed windows.** A harness driver that measures calls `measure_begin <label>` / `measure_end` (`lib.sh`) around
  every client run whose times, rates or step costs are results; Python drivers use `ww_measure.window()`
  (`tools/ww_measure.py`). Boots, primes, identity-only runs and analysis stay outside, so builds can use that time.
- **Check.** `tests/test_harness_measuring.py` fails on a driver that sources `lib.sh` without a window (unless it is
  listed with its reason in `EXEMPT`), on unpaired calls, and on a boot or build inside a window. The windows per
  driver: [harness README](benchmarks/harness/README.md#builds-beside-a-gpu-session).

## Secrets

- Keys never go on a command line (every user can read argv): curl through `ww_curl` / `auth_header_file`
  (`tools/ww_env.sh`), Python clients read the environment, CLI key options take `env:NAME` or `file:PATH`
  ([harness key handling](benchmarks/harness/README.md#key-handling); `tests/test_harness_keys.py` enforces it).

## Tests, CI and harness drivers

- Every push and pull request runs `.github/workflows/ci.yml` (Python suite, docs checks, `bash -n`, `ww-top` tests);
  a release publishes only when it passes. The engine crate's tests run on the GPU host
  ([testing, Continuous integration](docs/testing.md#continuous-integration)).
- A test that needs the model pack or local data skips visibly (Rust: `#[cfg_attr(not(ww_pack), ignore = "...")]`;
  Python: `skipTest` / `skipUnless` with the reason); it never returns early and passes.
- A harness driver that can stop production (`server_up`, `stop_production`) calls `install_restore_trap` (`lib.sh`)
  before the first of them, or has its own `EXIT` handler that calls `restore_at_exit`
  (`tests/test_harness_restore.py` enforces it; [restore rule](benchmarks/harness/README.md#configuration)).
- Never set an `EXIT` trap after `server_up` or `install_restore_trap`: add cleanup with `harness_at_exit <cmd>`
  (`lib.sh`; [ops review pass 3, R2](docs/notes/code-review-ops-pass3-2026-12-13.md#r2-the-restore-trap-can-still-be-skipped-by-the-script)).

## Documentation

- Follow the [documentation guidelines](docs/documentation-guidelines.md): the document map, the form rules and the
  checks to run before a docs commit.
- Use the terms defined in the [glossary](docs/glossary.md), and link to it at a term's first use.
- Working rules for agents (layout, build/test, benchmarking): [AGENTS.md](AGENTS.md).
