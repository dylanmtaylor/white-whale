<!-- status: measured
conclusion: Decode expert balance (planning-gap ledger rank 4). Session O traces: the two GPUs run equal expert work per step (3.40 / 3.51 ms, 291 / 291 jobs) but split each layer pass unevenly (|jobs difference| 2.95 of 14.7, 79 % per step, 21 % per layer); the chains end 49 us apart per pass (1.93 ms per traced step), 1.22 ms of it with the layer's combine waiting on the peer. The hot set is partitioned by expert parity, nothing is movable today. Static re-partition (-0.12 ms ideal) and owner swap (-0.09) are below the kill line and not bit-exact (prompt batches pre-reduce the peer's rows, FP16). Built: replicated hot experts placed per pass (WW_BALANCE_PLAN boot-only + WW_EXPERT_BALANCE runtime), exact by the rank-slot combine; modelled -0.20 / -0.34 ms per traced step at a 10 / 20 % movable job share. GPU pending: stats, identity test, bracket. Measured in session Q (2026-12-12, §7): exact (identity test passes on the event and the fused-collect path; two concurrent sessions hash-equal; every bracket hash equal); planning-decode stats give a 0.172 route share at 1 GiB per GPU and a 0.111 / 0.131 job share (greedy / T = 1), but planning C1 T = 1 gains only -0.13 / -0.14 ms (bias 1 / 0) against one neighbouring control and +0.03 / -0.08 ms against the other (control drift 0.21 ms): below the -0.15 ms gate at seed 1000, not promoted; C3 inconclusive.
link: ../../benchmarks/harness/plans/expert-balance.md
-->
# Decode expert balance across the two GPUs (2026-12-12)

Design study and CPU build for lever rank 4 of the
[planning-gap ledger](planning-gap-ledger-2026-12-12.md#4-levers-ranked-deliverable-c): balance the routed-expert work of
a decode step between the two GPUs. For whoever runs the GPU plan
([expert-balance.md](../../benchmarks/harness/plans/expert-balance.md)) or reopens the lever.

- Branch `feature/expert-balance` from `main` `544ceb5c`. Nothing was run on a GPU.
- **Inputs:** the session O planning C1 captures `NT` (T = 1) and `NG` (greedy), 271 and 284 traced steps
  ([session O](../../benchmarks/reports/session-o-20261212.md),
  [trace](../../benchmarks/results/agents/session-o-20261212/trace/); the SQLite exports stay on the workstation).
- **Tools (new):** [nsys_expert_balance.py](../../benchmarks/harness/analysis/nsys_expert_balance.py) (per layer
  pass: jobs, chain ms, end times, hop-poll spin per GPU) and
  [expert_balance_model.py](../../benchmarks/harness/analysis/expert_balance_model.py) (prices the options).
- **Raw output:** [results/agents/expert-balance-20261212/](../../benchmarks/results/agents/expert-balance-20261212/).

Terms used below:

| Term | Meaning |
|---|---|
| Pass | One layer's routed experts in one decode step (one engine-thread NVTX `moe` range) |
| Owner | The device that runs the pass's combine (`finish`): the layer's primary in the decode code |
| Peer | The other device; it receives the routes and `x`, runs its experts and sends its rows back |
| Job | One distinct routed expert on one device (up to 16 rows; `gridY` of the gate/up `project` launch) |
| Chain | One device's expert kernels of a pass: `rotate_input`, gate/up `project`, `prepare_down`, down `project`, `rotate_output` |
| Lag | End of the peer's chain minus end of the owner's chain |

## 1. Measured: how a decode step's experts split today

### 1.1 Per device and per pass (traced, planning C1)

| Quantity | NT (T = 1) | NG (greedy) |
|---|---:|---:|
| Expert chain ms per step, device 0 / device 1 | 3.400 / 3.509 | 3.418 / 3.511 |
| Jobs per step, device 0 / device 1 | 290.8 / 291.2 | 293.5 / 292.7 |
| Jobs per pass, owner / peer | 7.03 / 7.65 | 7.05 / 7.64 |
| \|end0 − end1\| per pass: mean, median | 48.7, 29.9 µs | 44.6, 28.4 µs |
| \|end0 − end1\| p90 / p99 | 141 / 215 µs | 118 / 202 µs |
| Sum of \|end0 − end1\| per step | 1.930 ms | 1.779 ms |
| Peer ends last | 66.3 % of passes | 65.6 % |
| Owner waits on the peer (Σ lag > 0) | 1.216 ms per step | 1.132 |
| Peer waits on the owner (Σ lag < 0) | 0.714 ms per step | 0.648 |
| Peer chain starts after the owner's | 11.4 µs mean | 11.4 µs |
| `hop_poll` spin in the passes, owner / peer | 1.453 / 0.448 ms per step | 1.375 / 0.438 |

- **Bytes follow jobs.** Every routed expert is one full EXL3 slot (12.7 MiB), and a decode job reads its whole
  weight once, so a device's bytes are its jobs × 12.7 MiB (291 jobs ≈ 3.6 GiB per device per step).
- **Chain time follows jobs** (median by job count): 31 µs at 1, 61 at 4, 95 at 8, 130 at 12, 164 at 16, 201 at 20;
  about 8.5 µs per job.
- **The waits:** the owner spins 37 µs per pass on average for the peer's rows; the peer spins 11 µs. The 1.45 ms of
  owner spin per step is most of session O's 0.82 ms of flag and hop waits on the critical path.

### 1.2 Systematic or per step?

| Measure | NT | NG |
|---|---:|---:|
| Owner − peer jobs per pass: mean, sd | −0.61, 3.69 | −0.59, 3.65 |
| \|owner − peer\| = 0 / 1 / 2 / 3 / 4+ jobs | 10.9 / 20.6 / 19.5 / 14.6 / 34.4 % | 11.8 / 20.5 / 19.8 / 14.2 / 33.7 % |
| Variance of the difference that is per layer (systematic) | 20.9 % | 21.7 % |
| Share of \|end0 − end1\| in the 5 / 10 worst layers | 17.8 / 32.6 % (uniform 12.5 / 25) | 16.3 / 30.7 % |

- **Mostly per step.** 79 % of the job-difference variance changes from step to step inside a layer. The device totals
  per step are equal; one pass's split is a draw of the step's routing.
- **Not a few hot layers.** The worst five layers hold 18 % of the idle time against 12.5 % if uniform. Some layers
  lean one way: the per-layer `--layers` table shows layer 26 at 3.8 / 8.5 jobs (owner / peer) and layer 22 at
  9.0 / 5.2.
- **The static placement explains the systematic 21 %:** which hot experts carry more routes per layer decides the
  layer's mean difference. The per-step 79 % follows the routing.

## 2. What decides placement today

| Mechanism | Rule | Code |
|---|---|---|
| Expert parallelism | The layer's stage owner (device 0 for layers 0–19, device 1 for 20–39) computes experts with `expert % WW_OWNER_DIV == 0` (div 2: even), the peer the rest; `WW_OWNER_INVERT` mirrors it; a session home on the other stage swaps the roles | `src/moe.rs` `on_primary`, `primary_has`, `parities`; native `owner_expert` in `build_decode_descriptors*`, `pd_*`, the CPU-expert publisher |
| Pinned hot set (`WW_HOT_PIN=1`) | Every expert outside the cold plan is loaded once, on its parity device, and pinned: 5,219 / 5,241 experts (64.7 / 65.0 GiB) | `load_hot_set` |
| Cold plan (`WW_COLD_PLAN`) | 4,900 experts in pinned host memory; at decode a routed cold expert is fetched into an LFU slot on its parity device | `load_cold_plan`, `acquire_routed` |
| Decode builders | One block per device: thread e takes expert e if it is on this device's side, builds rows and jobs in expert-major order | `build_decode_descriptors_fast` |

- **The hot set is partitioned, not replicated.** No expert has a slot on both devices, so per-step job placement
  (option i) has nothing to move today.
- `WW_OWNER_DIV` 3 and 4 were monotonically worse for prompt chunks (c46-cold27). Decode was not measured, but the
  decode imbalance is a per-step spread around an already equal mean, which a different divisor does not narrow.

## 3. Where the reduce combines device partials, and whether its order can stay fixed

**Decode (the path this lever changes):**

- Each owner row is written to its rank slot `token * K + rank` of `weighted` by the owner's expert chain.
- Each peer row is computed into the peer's compact output, collected (`ds_moe_peer_collect` + `scatter_peer`, or the
  hop-fusion collect) and copied bit for bit into its rank slot.
- `finish` adds the K slots in rank order from 0.0, then the shared expert, then rounds to BF16.
- **The combine order is fixed by the rank, not by the device.** Moving a job moves where a slot's value is computed,
  never the order of the sum. A row's arithmetic does not depend on the device: same weight bytes (both copies are the
  full-slot layout), same fp32 input (the staged `x` crosses as fp32), same kernels and split count (`splits` is 8 for
  decode passes; `logical_plan` takes it from all routes, not one device's).
- The existing GPU test `peer_experts_match_single_device_in_both_directions` (src/moe.rs) asserts that expert-parallel
  decode equals single-device decode bit for bit, i.e. two extreme placements agree.

**Prompts (not changed):**

- From 128 rows the peer pre-reduces its rows per token (`WW_PEER_REDUCE`, `reduce_rows`), with `WW_HALF_COLLECT=1`
  in FP16, and `finish_peer` adds that sum in the slot of the token's first peer expert.
- **Which experts sit on the peer therefore changes prompt bits.** Any option that moves experts for prompts as well
  (a static re-partition, an owner swap) changes the prompt KV and every greedy digest.

## 4. Options

| Option | What moves | Modelled ms per traced step, C1 | C3 (estimate) | Exact? | Effort |
|---|---|---:|---:|---|---|
| (i) Per-step placement, hot set as today | Nothing: no expert is on both devices | 0 | 0 | – | – |
| (i′) Per-step placement of a replicated subset | Replicated experts present in the pass go to the lighter chain | −0.11 / −0.20 / −0.34 / −0.42 at a movable job share of 5 / 10 / 20 / 30 % | −0.27 / −0.45 at 10 / 20 % | Yes (§3, decode only) | Built here (~1 d CPU); GPU ~0.5 d |
| (ii) Static re-partition by measured load | A per-layer expert-to-device table for the hot set | −0.117 (ideal per-layer shift, fitted in sample: an upper bound) | ~−0.16 | **No**: prompt pre-reduce (§3) | 3–5 d: per-layer tables at ~20 sites, host and native |
| (iii) Per-layer owner swap | Parity rule mirrored per layer | −0.091 (in sample) | ~−0.12 | **No**: same | 1–2 d |
| Ideal: every expert on both devices | Any split per pass | −0.513 | ~−0.69 | Yes | VRAM: impossible (2 × 130 GiB) |

**How the numbers are made** ([expert_balance_model.py](../../benchmarks/harness/analysis/expert_balance_model.py),
[NT.model.txt](../../benchmarks/results/agents/expert-balance-20261212/NT.model.txt)):

- Per pass the MoE span is `max(chain(owner jobs), start lag + chain(peer jobs))`, with `chain` the traced median by
  job count. Today's modelled span is 4.22 ms per traced step.
- Each option is priced as the change of the summed span. NG gives the same figures within 0.006 ms.
- (i′) draws each job movable with probability f and places movable jobs on the lighter chain, as the engine's rule
  does.
- **C3 is scaled, not traced:** the [C3 note](multi-session-c3-2026-12-11.md) measured the mean job difference growing
  from 2.9 to 3.9 (×1.34); no C3 capture exists on this host. More jobs per pass at C3 also make more of them movable,
  so the scaling is a lower estimate for (i′).
- **Traced to untraced:** the traced step is 18.84 ms against 17.16 untraced (×0.91), and the solo planning step is
  partly host-paced (host lead < 10 µs in 71 % of layers, session O). Expect 0.55–0.9 × the traced figure: (i′) at
  f = 10 % ≈ −0.11 to −0.18 ms, at 20 % ≈ −0.19 to −0.31 ms.

**The movable job share f is not known yet.** It is the share of a pass's jobs whose expert is in the replica set. No
`WW_EXPERT_STATS` file survives on this host (the cold plan's source, `/tmp/c46/expert-stats.json`, is gone), so the
GPU plan records one first. The hot set covers 99.8 % of decode routes with 65 % of the experts, so routing is skewed;
how skewed the top few per layer are is the open number.

**VRAM:** a replica costs one 12.7 MiB slot on its second device, out of the expert-cache budget
(`WW_MOE_CACHE_GIB=80`, of which the hot set pins ~65 GiB; the rest holds decode fills of cold-plan experts). 1 GiB
per device is 80 replicas per device, 4 per layer. Replicas displace LFU slots, so the 404k guards (19.5 % cold
routes) watch for extra fills.

## 5. Built: replicated experts placed per pass (option i′)

| Piece | What |
|---|---|
| `WW_BALANCE_PLAN=<file>` (boot-only) | `{"replicate": {"<layer>": [experts]}}`; `load_hot_set` loads each listed hot expert also on its non-parity device and pins it. Needs `WW_HOT_PIN=1`. Boot-only because the replicas are VRAM allocated and filled at boot |
| `WW_EXPERT_BALANCE=0\|1` (runtime, idle-only until gated) | Per waiting expert-parallel backbone decode pass: the distinct experts of the pass; a replica resident on both devices is movable; the rule places the movable ones (most jobs first, then ascending expert id) on the primary while its jobs minus the bias do not exceed the peer's, else on the peer |
| `WW_EXPERT_BALANCE_BIAS` (runtime, default 1) | Jobs the primary may carry above the peer (its chain starts ~11 µs, about one job, earlier) |
| Device side | The host arms a per-device, per-thread side mask (`ds_moe_side_mask_arm`, 384 bits) that both decode builders read instead of the parity rule for the pass, then disarms it after the pass's builds (late fetch passes included). Prompts and every other builder caller see the parity rule |
| Host side | The routes' device split (`local` / `remote`, acquires, collect order, gather map, grid fit) uses the same placement |
| Counters (`/metrics` `decode_moe`) | `expert_balance_passes`, `_movable_jobs`, `_moved_jobs`, `expert_jobs_dev0` / `_dev1`; with `WW_EXPERT_BALANCE_TIMING=1` also `expert_ms_dev0` / `_dev1` (CUDA event spans around each device's chain) and `hop_wait_ms` (the primary's wait from its chain's end to the landed collect) |
| Tool | [tools/make_balance_plan.py](../../tools/make_balance_plan.py): most-routed hot experts from `WW_EXPERT_STATS` under a per-device GiB budget and a per-layer cap, prints the decode-route share covered; `--synthetic N` for the identity test |

**Not applied:** drafter layers, CPU-expert layers, the no-wait path, `WW_GPU_DISPATCH_VERIFY=1`, prompts.

**Tests:**

| Test | Kind | Checks |
|---|---|---|
| `balance::tests::rule_balances_synthetic_loads` | CPU | 5,000 random passes: fixed experts never move; the result equals the best achievable `primary − peer` (exhaustive over the movable set; unit jobs exact, one job slack with two-job experts); order-independent; mean imbalance cut by more than 3× at a 25 % movable share |
| `expert_balance_keeps_the_rank_slot_combine` | CPU | 400 random passes × 6 placements: every rank slot written once with the same route's value; the rank-order sum is bit-identical to the parity rule, all-primary and all-peer |
| `balance::tests::plan_*`, `bias_values_round_trip`, `side_mask_follows_roles` | CPU | Plan parsing and its errors; bias encoding; the mask under swapped roles |
| `expert_balance_flags_switch_at_runtime` | CPU | Idle-only switch, bias and timing reach the readers; reset |
| `tests/test_make_balance_plan.py` | Python | Replica devices, budget per device, layer cap, cold experts skipped, synthetic plan format |
| `cuda_expert_balance_identity` | GPU, ignored | ~2k and ~34k prompts; arms off / on / on bias −2 / off on one model: identical tokens over ≥ 200 decode steps, identical attention and drafter snapshots, jobs moved in every "on" arm |

## 6. Kill rule

- **Plan:** a stats-built plan at 1 GiB per device covering < 10 % of decode routes (modelled < −0.1 ms untraced):
  stop, record the share.
- **Identity:** any token or snapshot difference in `cuda_expert_balance_identity`, or a planning greedy hash
  different from `2bb91304ddcd` with the switch on: a defect; stop.
- **Speed:** below −0.15 ms per step and below +1.5 % on both seeds at planning C1 T = 1 (the plan's gate): reject;
  a clear regression on C1 404k, C6 or 25k: reject.
- **Trace check (the ledger's kill rule):** if the owner-wait sum (Σ lag > 0) falls by less than 30 % in a traced
  "on" step, the waits are not imbalance-driven; record it and stop.

## 7. Measured: session Q (2026-12-12)

[Session Q report §4](../../benchmarks/reports/session-q-20261212.md#4-decode-expert-balance-ww_balance_plan-ww_expert_balance),
image `white-whale:cc596d8`.

| Item | Result |
|---|---|
| `cuda_expert_balance_identity` | pass with `production.env` exported and one discarded first pass (as written it compared every arm with the cold first request, which differs by itself); synthetic plan, event collect and the production fused collect |
| Two concurrent sessions (planning greedy `--clients 2`) | hash-equal under C and B on the production collect path |
| Stats (planning T = 1 halves A + B, seed 1000; no 25k wave) | 160 replicas at 1 GiB per GPU, route share 0.172 |
| Job share (engine counters) | 0.111 on `plan1` greedy, 0.131 at planning T = 1, 0.089 at C3: the kill check (≥ 0.10) passes at C1 |
| Planning C1 T = 1, seed 1000 (same text) | B −0.130 / +0.025 ms, B2 (bias 0) −0.138 / −0.079 ms against the neighbouring controls; controls drift −0.21 ms over the group |
| Greedy guards on the plan boot | flat: C1 404k 19.41 / 19.50 / 19.54 ms, C6 forward 38.55 / 38.48 / 38.80 ms, 25k 740.8 / 746.6 / 741.0 tok/s (C B C) |
| C3 T = 1 | inside the control spread (8.6 %, texts differ): no verdict |

- **Verdict: not promoted** (gate −0.15 ms or +1.5 % against both neighbours at both seeds: missed at seed 1000).
  The model's −0.20 ms at a 10 % share (−0.25 ms at 13 %) is not reached: about half of it, inside the drift.
- The no-plan production control (review M1) ran with phases c6, c1, 25k only, so its expert-cache state differs from
  the plan boot's (whose arms also ran `plan1`): C1 404k 18.71 / 18.68 ms, C6 forward 37.18 / 37.20 ms, 25k 752.8 /
  747.9 tok/s, against 19.41–19.54 / 38.48–38.80 / 740.8–746.6 on the plan boot. The difference is confounded with
  the planning phase's cache churn (C6 fills 8.2k against 20–23k) and is not a measured replica cost.
- Reopen only with a larger movable share (a 2 GiB plan needs the M1 control first, run with the plan boot's phases)
  or with a trace showing the owner wait falls (the note's trace check), since the measured gain is half the model's.
