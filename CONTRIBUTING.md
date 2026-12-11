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

## Production promotions

- Every production promotion adds a [CHANGELOG.md](CHANGELOG.md) entry (newest first: image tag, date, change,
  record links) and updates the current image in [docs/workstation.md](docs/workstation.md).
- A release tag (`git tag vX.Y.Z && git push origin vX.Y.Z`) needs a `## vX.Y.Z` CHANGELOG section first. The release
  workflow publishes the image and creates the GitHub Release with that section as its notes.

## Documentation

- Follow the [documentation guidelines](docs/documentation-guidelines.md): short paragraphs, lists and tables for
  enumerated facts, one place per fact.
- Use the terms defined in the [glossary](docs/glossary.md), and link to it at a term's first use.
- Before committing a docs change, run `python3 tools/check_links.py`, `python3 tools/check_names.py` and the docs
  tests (`python3 -m unittest discover -s tests -p 'test_docs*'`).
