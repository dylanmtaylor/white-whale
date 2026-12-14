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

## Documentation

- Follow the [documentation guidelines](docs/documentation-guidelines.md): the document map, the form rules and the
  checks to run before a docs commit.
- Use the terms defined in the [glossary](docs/glossary.md), and link to it at a term's first use.
- Working rules for agents (layout, build/test, benchmarking): [AGENTS.md](AGENTS.md).
