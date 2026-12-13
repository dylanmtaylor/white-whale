# Contributing

Engine conventions that apply to every change, for anyone who edits the engine, its tools or its docs.
Docs layout: [docs/README.md](docs/README.md); tests: [docs/testing.md](docs/testing.md).

## Runtime flags

Rule (2026-12-11): **every new engine flag is runtime-switchable by default**, so warm brackets can flip it on one
primed engine (~3 min per arm) instead of booting cold per arm (~10–45 min).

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
- **Boot-only needs a reason**, written in the flag's `note` in `tools/configuration.toml` ("Boot-only: ..."):
  memory sized or allocated at boot, a prefix-store namespace or snapshot key, captured CUDA graphs, streams or
  threads created at boot, or per-session state whose layout depends on the value. The current list and the reasons:
  [docs/notes/runtime-flags-2026-12-11.md](docs/notes/runtime-flags-2026-12-11.md).
- Then regenerate `CONFIGURATION.md` (`python3 tools/gen_configuration.py`) and add the flag to the harness tests'
  value lists; warm-bracket usage: [benchmarks/harness/README.md](benchmarks/harness/README.md), "Runtime arm vs boot
  arm".

## Reading the environment

Rule (2026-12-13, [code review H3, M5, M14](docs/notes/code-review-ops-2026-12-13.md)): **a bad value fails the
boot; it is never read as the default.**

| Value kind | Rust reader | Native reader | Registered in |
|---|---|---|---|
| Integer | `env::int_or(name, default)` / `env::int_opt(name)` | `ww_env_int(name, default, lo, hi)` | `env::INTS` (range, unit) |
| 0/1 switch | exact `"1"` / `"0"` test, or `env::bool01_or` | `ww_env_bool01(name, default)` | `env_registry::BOOL01` (= `kind = "bool"` in the toml) |
| Word list | the module's own strict parser | `ww_env_choice(name, "a,b", default)` | the native table `native/env_check.cu` |
| Runtime flag | the flag's `encode` | the force cell | `runtime_flags::FLAGS` (its `valid` runs at boot too) |

- **No raw parse fallbacks.** Never `var(..).ok().and_then(|v| v.parse().ok()).unwrap_or(d)`, `atoi`,
  `v[0] == '1'` or `v[0] != '0'`. Sizes are plain integers in the unit of the name (`_MIB`: `4096`, never `4G`).
- **The boot check.** `env_registry::check_boot` validates every set `WW_*` value before the model opens, including
  the native table (`ds_env_native_check`), and lists unknown names (`WW_STRICT_ENV=1` makes them fatal). Add a
  new name to `FLAGS` and its kind to the table above; the registry tests fail until both agree with
  `tools/configuration.toml`.
- **No environment reads in hot paths.** Code that runs per layer, per step or per draft call reads a boot-only
  value through a `OnceLock` (as `runtime::debug_sync_on`) and a runtime flag through its `Override` cell. Stage
  text for diagnostics is built lazily (`debug_sync_with(|| format!(..))`). `env_registry` tests lint `batch.rs`,
  `prompt_lanes_forward.rs` and `draft.rs`.

## Kernel variants chosen at launch (`WW_PDL`)

Rule (2026-12-12): **a launch-time lever must not cost the default path a single instruction.** Programmatic
dependent launch is the model ([note §9](docs/notes/pdl-decode-2026-12-12.md#9-lean-flag-off-path-2026-12-12)):

- **Two instantiations, chosen at launch.** A kernel that may carry the PDL attribute is a template whose last
  parameter is `bool Pdl`. It begins with `ww_pdl_wait<Pdl>();` and, if it triggers, ends with
  `ww_pdl_trigger<Pdl>();`; both are empty when `Pdl` is false. Launch it as
  `ww_launch(WW_PDL_KERNEL(kernel<..., Pdl>), grid, block, smem, stream, args...)` (`native/pdl.cuh`). Name it with
  `false` everywhere else. The kernel never reads a mode.
- **Identity.** The `Pdl = false` instantiation must compile to SASS that is byte-identical to the kernel before the
  conversion. Check with `python3 tools/sass_diff.py --base origin/main` (no GPU). The static check
  `pdl::tests::pdl_wait_placement_static_check` enforces the source rules.
- **Debug code is a build feature.** `WW_PDL=check` (the race amplifier) is compiled only with the cargo feature
  `pdl-check` (nvcc gets `-DWW_PDL_CHECK`). Production builds refuse `check` at boot and through `/admin/flags`.
  GPU identity and racecheck runs use `tools/test_gpu.sh --pdl-check`.

## Production promotions

- A promoted setting goes into `deploy/profiles/tp2-prefill.yml` (the production settings); roll it out with
  `tools/ww down`, the prefix-tier wipe when the prompt path changed, and `tools/ww up`
  ([docs/operate.md](docs/operate.md#upgrade-and-rollback)).
- Repo scripts and docs use only public tools: `tools/ww`, Docker Compose with this repo's compose files, the HTTP
  API. When a host-private tool (such as a workstation's model rotation) offers something the repo needs, add it to
  `tools/ww` (or another tool in this repo) and use that; host integrations are described only in
  [docs/workstation.md](docs/workstation.md).
- Every production promotion adds a [CHANGELOG.md](CHANGELOG.md) entry (newest first: image tag, date, change,
  record links) and updates the current image in [docs/workstation.md](docs/workstation.md).
- A release tag (`git tag vX.Y.Z && git push origin vX.Y.Z`) needs a `## vX.Y.Z` CHANGELOG section first. The release
  workflow publishes the image and creates the GitHub Release with that section as its notes.

## Secrets

- Keys never go on a command line (every user can read argv): curl through `ww_curl` / `auth_header_file`
  (`tools/ww_env.sh`), Python clients read the environment, CLI key options take `env:NAME` or `file:PATH`
  ([harness key handling](benchmarks/harness/README.md#key-handling); `tests/test_harness_keys.py` enforces it).

## Documentation

- Follow the [documentation guidelines](docs/documentation-guidelines.md): the document map, the form rules and the
  checks to run before a docs commit.
- Use the terms defined in the [glossary](docs/glossary.md), and link to it at a term's first use.
- Working rules for agents (layout, build/test, benchmarking): [AGENTS.md](AGENTS.md).
