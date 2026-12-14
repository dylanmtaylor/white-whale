# Drafter select in one read-back (`WW_DRAFT_BATCH_SELECT`): held planning arm (plan, 2026-12-13)

**Status: run in [session AC](../../reports/session-ac-20261213.md) (2026-12-13, alone on a held engine, `W C S C` at both seeds): −0.0094 / −0.0087 ms per step, identical texts; above the −0.01 bar, kept off.** Earlier: written, not run. GPU plan for the free part of the drafter select: one arm in the next held planning
bracket. For whoever runs the next held engine ([round-2 note §10.3](../../../docs/notes/planning-gap-round2-2026-12-13.md#103-what-a-device-side-gate-could-remove)).

| Flag (runtime, default off) | What it changes |
|---|---|
| `WW_DRAFT_BATCH_SELECT=1` | Every request's Markov chain and confidence head are enqueued first; one synchronous copy reads all ids and confidence logits (today: ids, then logits, two round trips per request) |

- **Why now:** the flag was boot-only and was measured only once, on the 404k coding fixture (r68, flat:
  [report](../../reports/candidate-r68-flags-20261205.md)). Since branch `feature/drafter-split` it is read once per
  draft call through `/admin/flags`, so it costs one flip on a held engine instead of a boot.
- **Expected:** −0.018 ms per step (traced: the copy 1 → copy 2 idle on device B, session Z's NT2 capture, note §10.3).
  Untraced it is likely smaller (the gap holds traced API calls; `GPU_SCALE` 0.825 on that capture).
- **Identity:** bit-identical by construction (same kernels, same inputs, same stream order; the host checks run per
  request in the same order). Greedy and T = 1 texts must not change.

## Where it runs

As an extra arm `S` in the next held planning C1 T = 1 bracket on an image that has this branch (for example the
[decode-fuse bracket](decode-fuse.md)), or alone on a held engine. No boot of its own.

| Arm | Flip spec |
|---|---|
| `C` | `C` (production; `WW_DRAFT_BATCH_SELECT` unset) |
| `S` | `S:WW_DRAFT_BATCH_SELECT=1` |

Per seed: a discarded warm-up pass `W` (control), then the arms; halves A (`plan-configurator-state,plan-rust-async`)
and B (`plan-fastapi-review,plan-dashboard-spec`) each, `--temperature 1 --seed-base <seed>`:

| Seed | Order (alone) | Order (inside another bracket) |
|---|---|---|
| 1000 | `W C S C` | `S` after that bracket's first control |
| 20261210 | `W C S C` | `S` before that bracket's last control |

~6.5 min per arm (session U): alone ≈ 55 min for both seeds plus the boot; inside another bracket +13 min.

**Constraints:** as in the [round-2 plan](planning-gap-round2.md): one GPU job at a time, `env -u SHELLOPTS`, every
command < 10 min (polls ≤ 60 s), two samples (the two seeds), the harness identity pins `WW_PREFIX_TURN_STEPS=0` and
`WW_THINK_STYLE=none`, a new Xid or fatal line stops the session, production restored by the exit trap.

## Gates and decision

Per arm, halves A + B combined (session U's `u_table.py`): step ms = decode s / batch steps, against the average of
the seed's two controls.

| Gate | Check | Pass |
|---|---|---|
| G1 greedy identity | harness arm `plan1` with the flag flipped on (or the `C S C` harness arms) | hash equal to the control |
| G2 T = 1 identity | per-task text hashes of `S` against `C` at each seed | equal; `spec_sampling` `steps`, `proposed`, `accepted` deltas equal |
| G3 the arm ran | `GET /admin/flags` after the flip | `WW_DRAFT_BATCH_SELECT` = `1` |
| G4 faults | Xid before and after, fatal-line grep | unchanged, none |

| Outcome | Decision |
|---|---|
| −0.01 ms per step or better at both seeds, G1–G4 pass | Promote (the flag is exact and free): `deploy/profiles/tp2-prefill.yml`, `production.env`, CHANGELOG, ledger |
| Above −0.01 ms at either seed | Keep off; record the two numbers in the ledger; reopen only with the device-side gate (b4) |
| Any identity gate fails | Defect: stop, keep off |
