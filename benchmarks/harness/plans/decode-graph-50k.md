# Decode graphs at planning contexts: same-boot bracket and go / kill (plan, 2026-12-12)

**Status: steps 0 and 1 run in [session Q](../../reports/session-q-20261212.md) (2026-12-12): identity passes once the test discards its first pass; the graph arm is +1.5 ms per step: killed. Step 2 not run (no promotion possible).** GPU plan for the [decode-graph note](../../../docs/notes/decode-graph-50k-2026-12-12.md): measure what
`WW_DECODE_GRAPH=2` (L2 without the production wires) is worth on the solo planning step at ~50k before anyone builds
the production-compatible L2 (10–12 days). Nothing here has used a GPU.

**Order.** Run after step 1 of the [planning-gap round](planning-gap-round.md) (the T = 1 nsys capture), on an image
built from `feature/decode-graphs-50k` (or a later `main` with it merged).

| Step | What | GPU time |
|---:|---|---:|
| 0 | GPU identity test `cuda_e2e_decode_graph_identity` | ~25 min |
| 1 | Held bracket on one `WW_DECODE_GRAPH=2` boot: guards, `plan1`, planning T = 1 halves | ~1.5 h |
| 2 | Production control boot for the same phases (what the `=2` boot gives up) | ~45 min |
| 3 | Read, decide, record | CPU |

**Constraints:** as in the [planning-gap round](planning-gap-round.md) (one GPU job at a time, `env -u SHELLOPTS`, every
command < 10 min, two samples per T = 1 measurement at seed bases 1000 and 20261210, the harness identity pins
`WW_PREFIX_TURN_STEPS=0` and `WW_THINK_STYLE=none`, a new Xid or fatal line stops the session, production restored by
the exit trap).

## Step 0: identity on the GPU (~25 min)

Production stopped (`tools/ww down`), then the command in [`tools/test_gpu.sh`](../../../tools/test_gpu.sh) (decode-graph
section): `WW_DECODE_GRAPH=2` plus the production decode flags, filter `cuda_e2e_decode_graph_identity`, `--nocapture`.

| Gate | Pass |
|---|---|
| Tokens and attention snapshot, every arm against the first (eager) arm, ~2k and ~34k prompts | equal |
| Decode steps per arm | ≥ 200 |
| Graph arms: replays | > 0 |
| `capture_host_syncs`, failed or mismatched recordings | 0 |
| Arm after the runtime flag change: `flag_invalidations` | > 0, tokens still equal |
| Xid before / after | unchanged |

A failure stops the plan: record the log line and the first differing token in the ledger.

## Step 1: held bracket on a `=2` boot (~1.5 h)

**Boot and guards** (the `C` arm is the boot value, i.e. graphs on; `E` switches them off at runtime):

```bash
WW_IMAGE=white-whale:<sha> STOP_PRODUCTION=1 HOLD=1 PRIME=cold BOOT_ENV="WW_DECODE_GRAPH=2" \
  PHASES=c6,c1,25k,plan1,needle \
  env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh E:WW_DECODE_GRAPH=0 C E:WW_DECODE_GRAPH=0 C
```

- The boot line must show hop fusion and the upload stream refused (`WW_DECODE_GRAPH="2"`), and
  `decode graph arena on device N: 20 MiB for 36 rows`.
- After each arm, keep `/metrics` `decode_graph`: `active_mode`, `steps`, `last_step`, `graph_replays`,
  `graph_captures`, `graph_fallbacks`, `graph_evictions`, `flag_invalidations`, `host_syncs`, `capture_host_syncs`.
- Every flip drops every held graph (the `E` flip too), so each `C` arm starts with no graphs: its first steps per
  row bucket warm up and record (capture + instantiate, cost not measured). Record `graph_captures` per phase and
  read the step ms of a phase only where its captures are a small share of its steps; for the planning T = 1 halves,
  run one discarded `plan1` request after each flip to `C` (review 2026-12-12, finding M1).

**Then planning T = 1 on the held engine** (halves A and B at both seeds, arms E, C, E per seed, as step 2 of the
planning-gap round; flips through `python3 -I benchmarks/harness/warm_bracket.py flip --base $B '<spec>'`):

| # | Runs | Approx. min |
|---:|---|---:|
| 1–6 | Seed 1000: E, C, E, each halves A and B | 6 × 3–5 |
| 7–12 | Seed 20261210: E, C, E, each halves A and B | 6 × 4–6 |
| 13 | `touch <out>/RELEASE`: report and restore | 2 |

**Mixed prefill + decode guard** (on the held engine, once per arm E and C, ~5 min each):
`python3 tools/mixed_prefill_decode.py --seed <fresh> --waves 3`; decoders' aggregate and the cold prompts' TTFT.

## Step 2: production control (~45 min)

Same phases on production flags (no `BOOT_ENV`), arms `C C`, plus the planning T = 1 halves at both seeds. This prices
what a `=2` boot loses (hop fusion, upload stream, prompt buffer release) and keeps the bracket honest: the E arm of
step 1 is not production.

## Step 3: gates and decision

| Gate | Measure | Pass |
|---|---|---|
| G1 identity | `plan1` hash in every arm equal to the session's `prime-plan1`; the r82 digests in `c6`, `c1`, `25k`, `needle`; once, the full greedy planning set (`app_build.py --tasks planning`, C arm) `2bb91304ddcd` | Every hash equal |
| G2 speed | planning C1 step ms and tok/s, C against both neighbouring E arms, both seeds | the decision table below |
| G3 guards | C1 404k step, C6 404k forward, 25k C6, needle 2/2, mixed prefill + decode | C1 ≤ E spread + 0.1 ms; C6 ≤ +0.5 ms; 25k ±1 %; mixed decoders ±2 %, cold TTFT ≤ +5 % |
| G4 memory | warm-bracket VRAM floor per arm; graphs held (`/metrics` `graphs`) | C ≥ E − 0.3 GiB per device; fills per token ≤ 1.05 × E |
| G5 graph health | `capture_host_syncs`, `capture_failed`, `node_mismatch`, `region_failed`, `disabled` | all 0 / false |
| G6 faults | Xid before and after, fatal-line grep, no `class=out_of_memory` | unchanged, none |

**Decision** (planning C1, C − E, both seeds; also the note's §5):

| Bracket | PDL-era replay of `A` (step 1 capture of the planning-gap round, `nsys_host_replay.py`) | Verdict |
|---|---|---|
| ≤ −0.25 ms | ≤ −0.25 ms | Build L2 (note §3.2: device-side hop sequence counters, stand-in streams, upload-stream ordering, re-merge onto `forward_group`), then this plan's gates on production wires |
| ≤ −0.25 ms | > −0.25 ms | Park until PDL lands; re-trace |
| −0.15 to −0.25 ms | any | Park; reopen when a capture prices `A` ≤ −0.3 ms |
| > −0.15 ms | any | **Kill graphs at planning contexts** |

The bracket is an upper bound for L2 on production wires: the `=2` boot's eager arm issues more host calls per layer
(no hop fusion), and graphs remove more of them.

## Records

- A report in `benchmarks/reports/`, raw data under `benchmarks/results/agents/<session>/`, a ledger entry and the
  open-item line "Decode graphs at planning contexts".
- The note gets a dated measurement section (never a rewrite).
