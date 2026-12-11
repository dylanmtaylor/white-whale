# Changelog

Production images, newest first: one entry per image with its tag, date, change and record. `white-whale:<short sha>` tags are this workstation's per-commit promotions ([workstation](docs/workstation.md)); tagged versions are published by the release workflow as `ghcr.io/theogravity/white-whale:<version>` ([pull a published image](docs/setup.md#pull-a-published-image)), which also creates the GitHub Release for the tag with the notes taken from this file's section for that version (`## vX.Y.Z`: add one above the table before tagging; none exists yet). Back to the [README](README.md).

Each image is the previous engine plus the listed change; outputs at temperature 0 are bit-identical across all of them. Any older tag is a rollback ([procedure](docs/operate.md#upgrade-and-rollback)).

| Image | Since | Change | Record |
|---|---|---|---|
| `white-whale:a56ac98` (= `latest`) | 2026-12-11 | 59 runtime-switchable flags; `WW_PREFIX_TURN_STEPS` built, off | [session J](benchmarks/reports/session-j-20261211.md) |
| `white-whale:79e7cbe` | 2026-12-11 | `WW_PREFIX_SHARE=1`: concurrent prompts with a common prefix compute it once (six cold 25.6k edits 12.4 → 3.4 s); `WW_HEAD_PARALLEL_MIXED=1`: greedy text independent of concurrent decode, fresh prompts during decode ~18 % sooner | [session G](benchmarks/reports/session-g-20261211.md), [head-parallel mixed](benchmarks/reports/head-parallel-mixed-20261211.md) |
| `white-whale:e7f7602` | 2026-12-11 | `WW_THINK_STYLE` flag (terse on 2026-12-10 to 11, then `none`: paired runs showed no effect) | [ledger](benchmarks/experiment-ledger.md) "Think-style verification" |
| `white-whale:28ff1bc` | 2026-12-10 | `WW_SPEC_SAMPLING_ADAPTIVE_TAU`, unset | [session F](benchmarks/reports/session-f-20261210.md) |
| `white-whale:aa5341d` | 2026-12-10 | opt-in `WW_THINKING_TEMPERATURE`, `WW_SPEC_ACCEPT=typical`, both off | [session E](benchmarks/reports/session-e-20261210.md) |
| `white-whale:31c2377` | 2026-12-10 | `WW_SPEC_SAMPLING=1` (exact speculative sampling at T > 0); `WW_PREFIX_GRID=1` (restores at chunk multiples, crossing turns ~1 s sooner) | [session C](benchmarks/reports/session-c-20261210.md), [session D](benchmarks/reports/session-d-20261210.md) |
| `white-whale:da0c298` | 2026-12-09 | default-off spec probe, gate levers, prefix grid code | [app baseline](benchmarks/reports/app-baseline-20261209.md) |
| `ds4-flash-rs:ww-env-6c3a5e2`, `ds4-flash-rs:api-efaf4ca` | 2026-12-09 | r82 engine with `WW_*` names, direct harness API ([API.md](API.md)), rename stage 2/3 | [env validation](benchmarks/reports/ww-env-validation-20261209.md), [direct-API validation](benchmarks/reports/direct-api-validation-20261209.md), [rename switch](benchmarks/reports/rename-switch-20261209.md) |

`ds4-flash-rs:ww-env-latest` is a deprecated alias of `white-whale:latest`, kept for one release cycle ([names](docs/names.md)).
