# Planning-gap round 2: traces first, then the cheap exact levers (plan, 2026-12-13)

**Status: step 1 run in [session Z](../../reports/session-z-20261213.md) (2026-12-13); steps 2–9 not run.** GPU plan for the [round-2 note](../../../docs/notes/planning-gap-round2-2026-12-13.md): planning
C1 T = 1, White Whale 168.8 / 166.7 tok/s (session U, `WW_PDL=1`, `WW_SPEC_VERIFY_SPLIT=64`) against vLLM 188.
Production: `white-whale:f82531f`. Nothing here has used a GPU; the harness additions of step 1 are untested.

**Order.**

1. Step 1: the traces. vLLM per kernel (never done, ≤ 25 min) and our post-PDL T = 1 step (≤ 15 min).
2. Steps 2–4: the cheap exact levers (split-verify normaliser, expert misses, launch-fusion groups).
3. Steps 5–9: the larger items, re-ranked from step 1's tables before any is built.

**Constraints (every step).**

| Rule | Detail |
|---|---|
| One GPU job at a time | `WW_GPU_LOCK`; never beside a CPU build or a second heavy CPU job (oomd, 2026-12-09) |
| Scripts | `env -u SHELLOPTS bash …`; long drivers under `nohup`, polled every ≤ 60 s by one waiter |
| Command length | Every command < 10 min. Planning T = 1 halves: A = `plan-configurator-state,plan-rust-async`, B = `plan-fastapi-review,plan-dashboard-spec` (3–6 min each) |
| Samples | Two per T = 1 measurement: seed bases 1000 and 20261210, each halves A + B. Arms C X C (X P C P C for promotions, as session U), each seed opened with a discarded control pass |
| Identity pins | The harness pins `WW_PREFIX_TURN_STEPS=0`, `WW_THINK_STYLE=none`, `WW_IDLE_OWN_OUTPUT=0`. References: `warm_bracket.sh` phase `plan1` (its stored hash), planning greedy `2bb91304ddcd` (turn steps off), the r82 digests in `c6`, `c1`, `25k`, `needle` |
| Exact levers | T = 1 per-task text hashes equal in every arm of a seed (same draws), `spec_sampling` counters equal |
| Faults | A new Xid, a fatal line or a greedy hash difference stops the session. Production is restored by the driver's exit trap (`tools/ww up`); last line `production: up` |
| Records | Report in `benchmarks/reports/`, raw data under `benchmarks/results/agents/<session>/`, a ledger entry, the open-item line "Planning-decode gap ledger"; keep both SQLite exports on the host (round 1's NT export was lost) |

## Step 1: traces, vLLM per kernel and our post-PDL step (≤ 40 min GPU)

**Why.** Every vLLM component in both rounds is a configuration or a step time; every White Whale number in the
round-2 ledger comes from pre-PDL captures. The ranking of steps 5–9 depends on both.

### 1a. Our production T = 1 step (≤ 15 min)

```bash
WW_IMAGE=white-whale:f82531f STOP_PRODUCTION=1 ARMS="NT2=prod@n" \
  NSYS_APP_ARGS="--temperature 1 --seed-base 1000" NSYS_AFTER_TOKENS=3000 NSYS_DUR=4 \
  nohup env -u SHELLOPTS bash benchmarks/harness/verify_rows.sh > /tmp/r2-nt2.log 2>&1 &
```

- Cold boot under `nsys.yml` with production settings (PDL and the split on), the planning history, 3,000 decode
  tokens, a 4 s capture, export, restore: ~12–15 min. Poll `tail -2 /tmp/r2-nt2.log` until `production: up`.
- Copy `NT2.sqlite` to `/tmp/vrc2/` (kept; not committed).

### 1b. vLLM's planning T = 1 step (≤ 25 min)

Pre-checks (CPU): the vLLM image `dsv41-flash-1017-exl3-3bpw-sm120-lmcache` exists; `$NSYS_DIR`
(default `/opt/nvidia/nsight-systems/2026.5.2`) exists; ≥ 20 GB free on `/home`.

```bash
H=$PWD/benchmarks/harness
VLLM_COMPOSE=$HOME/llm/models/dsv41-flash-exl3.yml VLLM_PROJECT_DIR=$HOME/llm/models VLLM_PROJECT=models \
  VLLM_EXTRA_COMPOSE=$H/nsys-vllm.yml ARMS="V1|!env -u SHELLOPTS bash $H/vllm_nsys_arm.sh V1" \
  nohup env -u SHELLOPTS bash $H/vllm_reference.sh benchmarks/results/agents/<session>/vllm-trace > /tmp/r2-v1.log 2>&1 &
```

- Boot ~6–7 min (vLLM 5.4 min + `nsys launch`), warm-up ~1 min, the arm ≤ 7 min (planning half A at T = 1,
  seed 1000; capture 4 s, 90 s into the first task; `DELAY` / `DUR` / `TIMEOUT` override), compose down and
  production restore ~3 min.
- vLLM's `/metrics` before and after the arm give its untraced step for the same text (`summarize.py` of the vLLM
  reference). A traced step more than 15 % above the reference's 16.86 ms means node tracing distorts the graph
  replay: report it and read only kernel durations, not gaps.
- If the boot fails under `nsys launch` (the LMCache server's CUDA IPC, the worker processes), the driver restores
  production; record the error and retry once with `--trace=cuda` only.

### 1c. Analysis (CPU, after the restore; each < 5 min)

```bash
A=benchmarks/harness/analysis
nsys export -t sqlite -o /tmp/vrc2/V1.sqlite /path/to/V1.nsys-rep
python3 -I $A/nsys_vllm_step.py /tmp/vrc2/V1.sqlite > V1.step.txt
python3 -I $A/nsys_vllm_step.py /tmp/vrc2/NT2.sqlite 'STEP_KERNEL=^gather_embed$' > NT2.step.txt
python3 -I $A/nsys_idle_ledger.py /tmp/vrc2/NT2.sqlite --pairs > NT2.ledger.txt
python3 -I $A/nsys_launch_ledger.py /tmp/vrc2/NT2.sqlite > NT2.launch.txt
python3 -I $A/nsys_drafter.py /tmp/vrc2/NT2.sqlite > NT2.drafter.txt
python3 -I $A/nsys_host_replay.py /tmp/vrc2/NT2.sqlite --scenario untraced GPU_SCALE=0.92   # adjust to 15.7-15.8 ms
python3 -I $A/nsys_host_replay.py /tmp/vrc2/NT2.sqlite --scenario untraced --scenario freeP --scenario PR \
  --scenario PX --scenario PG --scenario PGR --scenario PGRX GPU_SCALE=<calibrated> FUSE_GROUPS=prep,dot,hop,entry,markov
```

(`NT2` already runs with PDL, so its `untraced` is today's step; the `P…` scenarios add nothing for PDL there.)

**Read and decide:**

| Check | Expected (round-2 note) | Decision |
|---|---|---|
| D1 vLLM per family: all-reduce, MoE at 6 rows, attention, dense, DSpark drafter, sampling, idle gaps (CPU-expert waits) | unknown | One table per component against NT2's; re-rank steps 5–9 by the largest per-component difference |
| D2 vLLM drafter + sampling per step | ≤ 11.3 ms fixed part in total | If vLLM's drafter is ≥ 0.6 ms cheaper than ours: step 7 (drafter split) moves up |
| D3 NT2 `spec_verify_norm` + `_part` + `_finish` | 0.25–0.35 ms | < 0.12 ms: drop step 2 |
| D4 NT2 expert fetch on the critical path, `PX` | 0.5–0.8 ms | < 0.25 ms: drop steps 3 and 5 |
| D5 NT2 `PR`, `PG` | −0.44, −0.21 (N2) | `PG` < −0.10: drop step 4; `PR` < −0.25: drop step 9 |
| D6 P2P expert fetches (> 4 MiB peer copies) in NT2 | ~3.9 per step | Attribute the source (backtraces) before designing the "miss on the holding card" item |

## Steps 2–4: the cheap exact levers

### Common gates

| Gate | Command | Pass |
|---|---|---|
| G1 identity, greedy | `warm_bracket.sh` phases `plan1`, `c6`, `c1`, `25k`, `needle` per arm | every hash equal |
| G2 speed, planning T = 1 | held boot; halves A + B at seeds 1000 and 20261210; C X C per seed | the step's bar against the **average** of the neighbouring controls at **both** seeds, and better than each control |
| G3 identity, T = 1 (exact levers) | the same runs | per-task text hashes and `spec_sampling` counters equal across arms of a seed |
| G4 guards | the same bracket | C1 404k not worse than −0.3 %; C6 404k forward ≤ +0.5 ms; 25k C6 within ±1 % |
| G5 faults | Xid before and after, fatal-line grep | unchanged, none |

**Held bracket (runtime-flag items):**

```bash
WW_IMAGE=white-whale:<sha> STOP_PRODUCTION=1 HOLD=1 PRIME=cold PHASES=c6,c1,25k,plan1,needle \
  nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C X:<FLAG>=<value> C > /tmp/r2-bracket.log 2>&1 &
```

Then the T = 1 halves on the held engine (flip with `python3 -I benchmarks/harness/warm_bracket.py flip --base $B '<spec>'`,
`/admin/flags` read back after each flip; `/metrics` before and after each run; a session `hold.sh` patterned on
session U's), `touch <out>/RELEASE` at the end.

| Step | Item (note §) | Flag (runtime) | Modelled | Effort | G2 bar | Kill rule |
|---:|---|---|---:|---|---|---|
| 2 | Split-verify normaliser: q half on a side stream after the draw (e1), loads prefetched in the fold (e2) | built as `WW_SPEC_VERIFY_HOIST_Q=1`, `WW_SPEC_VERIFY_PREFETCH=8\|16` (2026-12-13; [plan](verify-normaliser.md)) | −0.1 to −0.2 (T = 1) | 1–2 d | −0.08 ms per step | < −0.05 ms at either seed, or D3 < 0.12 ms |
| 3 | Expert misses: planning-aware cold plan (g1) | boot-only (`WW_COLD_PLAN`): cold arms C / X / C, `PRIME=warm` on one tier | −0.1 to −0.3 | 1–2 d + stats run | −0.12 ms per step and `expert_cache.misses` per step −40 % | misses per step down < 25 %, or 25k / C6 fills up > 10 % |
| 4 | Exact launch-fusion groups: `prepare` into `mx_project`, hop pollers into consumers and publishes into producers, the sum's consumers (a) | built as `WW_DECODE_FUSE=prep,hop,entry` (2026-12-13; [plan](decode-fuse.md), whose gates replace this row's: 855 launches per step without the `dot` and `markov` groups and the pushes) | −0.15 to −0.21 | 4–6 d | −0.12 ms per step | < −0.07 ms; or launches per step down < 1,000 |

**Step 2, before the bracket:** `tools/test_gpu.sh` "Split verification and device feed" with the new modes added
to `spec_verify_split_kernel_matches_the_single_block` (every output float equal) and
`cuda_spec_sampling_verify_split_matches` (per-step tokens equal). ~15 min.

**Step 3, stats run (one held boot, ~45 min):** production settings + `WW_EXPERT_STATS=/out/stats-planning.json`
(boot env; it vetoes nothing in production), planning T = 1 halves A + B at both seeds; then on the host
`python3 tools/make_plan.py` with the existing coding stats and the planning file (weight 1 : 1 first). Then cold arms
(each a boot + prime + planning halves, ~25 min; split into < 10-min commands with `HOLD=1`). Identity: prime hashes,
`plan1`, coding `A1_TURN1` (the cold plan touches the prompt path's ring / slot choice).

**Step 4, before the bracket:** the PDL static check covers the new kernels (`pdl::tests::pdl_wait_placement_static_check`);
a GPU identity test per group (outputs bit-equal against the unfused chain on recorded decode inputs, both devices,
flag-mode hops); `/metrics` gets `decode_fused_launches` so the bracket shows the launches removed.

## Steps 5–9: re-ranked after step 1

| Step | Item (note §) | Modelled | Effort | Precondition | Gate | Kill rule |
|---:|---|---:|---|---|---|---|
| 5 | Adaptive expert-cache cap (g2) | −0.2 to −0.5, minus what step 3 took | 3–5 d | D4 holds after step 3 | G1–G5; C6 404k VRAM floor ≥ 100 MiB and no `class=out_of_memory` | misses per step at planning not down ≥ 40 % beyond step 3 |
| 6 | Shared expert on the idle card (d2) | −0.10 to −0.25 | 3–5 d | D1 shows vLLM's MoE entry cheaper | −0.1 ms per step | < −0.06 ms |
| 7 | Drafter dense split over both cards (b1). **Stopped 2026-12-13, not built** ([note §11](../../../docs/notes/planning-gap-round2-2026-12-13.md#11-measured-the-drafter-forward-per-kernel-the-dense-split-b1-not-built-2026-12-13): already split; ceiling −0.05 ms) | −0.15 to −0.25 | 5–8 d | D2 | −0.12 ms per step | < −0.08 ms |
| 8 | Device-side gate, one read-back (b4) | −0.05 to −0.10 | 2–3 d | the exhaustive sigmoid test passes (all finite f32 logits, device = host bits) | −0.05 ms; T = 1 identical text | < −0.03 ms |
| 9 | Optimistic resident dispatch (c) | −0.3 to −0.44 | 8–12 d | D5 `PR` ≤ −0.25 after steps 3–5, and a trace of the existing `WW_RESIDENT_NOWAIT=1` path at 50k (boot-only: one cold traced arm) shows ≤ 10 µs of device-side cost per layer | −0.25 ms per step; fills ×≤ 1.05 | > +0 ms on C1 404k or C6; or `PR` < −0.25 |

**Program stop rule.** After steps 2–4: if planning T = 1 is below 172 tok/s at both seeds (modelled 173–177),
re-trace (1a) and re-rank from the new replay before building step 5.

## Time budget

| Step | GPU time | Boots |
|---|---:|---:|
| 1a + 1b traces | ~40 min | 2 |
| 2 normaliser | GPU tests 15 min + held bracket ~1.75 h | 1 |
| 3 cold plan | stats ~45 min + 3 cold arms ~1.5 h | 4 |
| 4 fusion groups | GPU tests ~20 min + held bracket ~2 h | 1 |
| 5–9 per item | 1.5–2.5 h | 1–3 each |
