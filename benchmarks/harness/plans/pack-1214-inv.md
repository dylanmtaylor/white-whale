# Plan: session pack-1214-inv (2026-12-15)

The two items that block `v0.2.0` on the 1214 pack ([session pack-1214](../../reports/session-pack-1214-20261214.md),
open items): three GPU tests that fail on 1214, and the VRAM floor below 1.4 GiB.

## Item 1: the three failing GPU tests

| Step | What | Gate / output |
|---|---|---|
| 1 | Test binaries of `origin/main` (`bacedfdb`) and the `1017-pack` tag (`c4c6b70c`, no pack check), both built through `tools/ww_build.sh` with the 1214 recipe and tokenizer | `bin/white_whale-{main,1017}` |
| 2 | Each of the three tests from both binaries, identical env: `tools/test_gpu.sh`'s exports (T); the mixed test also with `production.env`'s `WW_*` (P) | Same verdict on both binaries = not the 1214 branch |
| 3 | Diagnostic binaries (temporary patch `diag.patch`, not committed): `cuda_mixed_diag` (solo twice, batches `abc`, `ac`, `ab`, `acb`, the test's invalid-session batch, solo again; first-step KV vs solo) and the peer-staging test printing per case the differing elements, rows and max difference | Where the difference enters (prompt step, decode step, order, residency) |
| 4 | Flag arms of the mixed diagnostic: `WW_HEAD_PARALLEL_MIXED` 0/1, `WW_DECODE_FUSE`, `WW_PDL`, as the step-3 output points | Which setting, if any, changes the result |
| 5 | End to end, on a held harness boot: three short (< 64 tokens, no store point: fresh every time) and three ~2–6k fresh prompts (unique per boot), concurrent then solo, greedy | Batch = solo texts, or the evidence of where it breaks |

Verdict per test: (a) test hard-codes something 1017-specific or stale, (b) pre-existing code defect, (c) 1214 regression.

## Item 2: VRAM headroom

`WW_MOE_HEADROOM_MIB` and `WW_MOE_CACHE_GIB` are boot-only (`expert_headroom()` is a `OnceLock`; the budget is read
once per device cache), so arms are boots.

| Boot | Setting | Order |
|---|---|---|
| A1 | 1024 / 80 (control, production) | 1 |
| B1 | `WW_MOE_HEADROOM_MIB=1536` | 2 |
| A2 | control | 3 |
| C1 | `WW_MOE_CACHE_GIB=79` (or a larger headroom if B shows the per-MiB slope and 79 cannot bind; decided from A1 `/metrics`) | 4, only if B1 misses 1.4 GiB |
| B2 / C2 | second sample of a promotion candidate | 5 |

Each boot: production settings + harness pins, `WW_PREFIX_TURN_STEPS=1` at boot (production's schedule, as boot F),
`PRIME=cold`, arm `C` phases `c6,c1`, then held: planning greedy (4 tasks), planning C1 T = 1 halves A + B (seed 1000
discarded warm pass, then seed bases 1000 and 20261210), coding guard C6 404k `--rounds 4`.

- VRAM: `nvidia-smi --query-gpu=timestamp,index,memory.free,memory.used,memory.total -lms 1000 -i 1,2` from boot to
  release; min `memory.free` per GPU per phase (phase windows from `runs.log` and the harness log).
- Speed / misses: planning T = 1 tok/s (both seeds), C1 404k, C6 404k (arm `c6`) and the coding guard, expert misses
  per step (`/metrics` deltas, `summ.py`).
- Identity: prime, `A1` / C1, planning greedy digest (`04b240a7b7a0` with turn steps at boot) unchanged on every arm.
- Decision: the smallest setting that keeps ≥ 1.4 GiB free in every phase with a tok/s change inside ±8 % (decode
  band) is promoted (`deploy/profiles/tp2-prefill.yml`, `deploy/compose.published.yml`, README block, harness
  `production.env`); otherwise production stays unchanged and the trade-off is reported.

## Rules and budget

- One session driver holds the GPU job lock (fd 9) for the whole session; every test run and harness boot inherits it.
- GPUs 1, 2 only; Xid before and after every stage, stop on a change; `/home` ≥ 80 GiB; scratch tiers deleted.
- Builds before the GPU part (test binaries) or between boots, never inside a timed window.
- Production (container `white-whale`, image `white-whale:latest` = `9a40c5e`, started by the workstation's rotation
  tool, [workstation](../../../docs/workstation.md)) restored at the end by that tool (driver EXIT trap), health 200 and
  a chat answer checked.
- Budget: GPU tests ~1 h; boots ~50 min each, 4–5 boots.
