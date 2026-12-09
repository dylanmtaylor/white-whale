<!-- status: rejected
conclusion: Arrival order v2 (short-prompt bypass, pending prefix pins); not promoted in r81, v3 rejected in r82.
link: ../../benchmarks/reports/r81-oom-fix-arrival-v2-20261208.md
-->
# Prompt order v2: short-prompt bypass with a burst bound, and pending prefix pins (2026-12-08)

Branch `experiment/prompt-order-v2` (from `main` 79580a7, which has r80's `WW_PROMPT_ORDER=rr|arrival|arrival:N` and
`WW_HEAD_PARALLEL_MIXED`). Built, unit-tested and simulated on the CPU; **measured on the GPUs in r81 and not
promoted** (section 7a). Follows the r80
verdict on arrival order ([r80 report](../../benchmarks/reports/r80-prefill-round-20261208.md) §5.2,
[v1 design](prompt-arrival-order-2026-12-08.md)): mean first token −40 % on the six-client prime, but (a) a short
request behind a cold 196k prompt waited 12.6 s instead of 2.5 s, and (b) the early finishers' 404k checkpoints aged
out of the RAM prefix tier, so the first measured C6 wave restored 3–4 of 6 sessions from disk (−9 %).

## Summary

- `WW_PROMPT_ORDER=arrival[:N]:short=T[:burst=K]` (components in any order; bare `short` = 16384; `burst` defaults
  to 2; `burst` without `short` is an error). A prompt whose **remaining** tokens (`prompt_len − pos`, re-read every
  step) are ≤ `T` runs before longer ones: shortest remaining first, then earlier arrival. Long prompts keep arrival
  order (and the `:N` guard). **Burst bound:** a short pick that passes over an earlier arrival counts; after `K` of
  them in a row the next chunk follows the plain arrival rule over all candidates, which resets the count. So the
  oldest waiting prompt runs at least one chunk in every `K + 1` picks (every `K + 2` with a `:N` guard, §1) —
  including a long prompt whose own tail has dropped under `T`. `WW_PROMPT_LANES=2` with `short=` is refused at boot.
- `WW_PREFIX_PENDING_PIN=0|1` (unset = on with a `short=` order, off otherwise, so `rr` and r80's `arrival` /
  `arrival:N` are unchanged). When a prompt finishes, two of its prefix checkpoints (target + DSpark sidecar each)
  are pinned in the RAM tier: `last_compute` (the last full-chunk checkpoint, what an agent's next, longer turn
  restores) and the final one (what an identical re-send restores). A pin ends when a later admission restores the
  entry, when a step ends with no prompt prefilling, or at the cap of 3/4 of the RAM tier (final-checkpoint pins
  dropped first, `last_compute` pins kept).
- Simulated (calibrated on r80): starvation probe short TTFT **1.1 s** (rr 2.9, arrival 11.9; measured rr 2.37 /
  arrival 12.4 server-side), prime identical to `arrival` (mean first token 121.9 vs 203.1 s, wall +3.4 % in the
  model, +2.0 % measured in r80), agents workload short-turn TTFT mean / max 1.16 / 6.0 s (rr 1.68 / 7.2, arrival
  2.35 / 34.7). RAM tier after the six-client cold wave: early finishers kept **6/6** with pins (3/6 without).
- `rr` is untouched (the scheduler returns `None` before reading anything; pins are off); `arrival` and `arrival:N`
  without `short=` make the same picks as r80 (same code path, `short` is `None`; the v1 tests pass unchanged).

## 1. Policy

`prompt_order::Scheduler::select_candidates` (`src/prompt_order.rs`), called from `Model::step_batch` with one
`Candidate { arrival, remaining }` per session that would run a chunk under round robin:

1. `rr` → `None` (every prefilling session runs, the old loop).
2. With `short`: among candidates with `remaining ≤ T`, take the one with the fewest remaining tokens (ties: earlier
   arrival). If it is the earliest arrival of all candidates, it runs and the burst count resets. Else, if fewer than
   `K` short picks in a row have passed over an earlier arrival, it runs and the count increments (`short_first`).
   Else the bound fires (`burst_yields`) and step 3 decides.
3. Arrival rule (r80, unchanged): the earliest arrival over **all** candidates, or the second-earliest when the `:N`
   guard yields (`guard_yields`); the burst count resets.

Notes:

- **Why the bound follows the oldest prompt, not "long" prompts.** The first version bounded short picks only while
  a long candidate waited. The simulator's stream workload showed the hole: a 196k prompt's last 11k tokens are
  themselves "short", so it lost the bound's protection and waited behind every newer 4.8k prompt until the stream
  stopped (long TTFT 50.5 s, same as no bound). Counting picks that pass over the earliest arrival protects it in
  every phase (23.8 s with `K = 2`).
- **`K = 2` default** covers a short prompt's chunk plus its checkpoint tail (a 4.8k prompt runs as 4736 + 57 rows,
  the tail ending at the last 64-token boundary), so one short prompt completes between two long chunks.
- **`:N` guard with shorts:** it counts consecutive chunks of one session, so an interleaved short chunk restarts the
  oldest prompt's streak; with shorts in between, the guard does not yield (test
  `burst_bound_gives_the_oldest_prompt_one_chunk_in_k_plus_one`). When the guard does yield (the oldest ran `N` in a
  row with no short waiting), that arrival-rule pick resets the burst count without running the oldest, so up to `K`
  short picks can follow: with a guard the bound is one chunk in every `K + 2` picks (review 2026-12-08, randomized
  check of the Rust rule), still live. A short candidate that is itself the earliest arrival bypasses the guard (it
  finishes within `T` / chunk picks).
- **Bound with a `:N` guard: one chunk of the oldest prompt in every `K + 2` picks** (not `K + 1`): a guard yield is an
  arrival-rule pick that resets the burst count without running the oldest prompt.
- **Two prompt lanes** (`WW_PROMPT_LANES=2`, default off, r80 go-on failed): the two-lane selection takes the first
  two candidates in short-first order and has no burst bound, so `WW_PROMPT_LANES=2` together with a `short=` order
  is **refused at boot** (`prompt_order::check_lanes`, test `two_lanes_are_refused_with_a_short_order`). `arrival` /
  `arrival:N` with two lanes stay allowed as in r80.
- **Warm-up** keeps round robin (`self.warming`), as in v1.
- Same per-chunk work as round robin: only the step a chunk runs in changes.

## 2. Simulator (`benchmarks/harness/analysis/prefill_pipeline_sim.py policies`)

A step-level model of `step_batch` (no input file needed). `Picker.pick` mirrors `Scheduler::select_candidates` line
for line; `prefill_pipeline_sim.py fixture tests/prompt_order_fixture.json` writes 21 pick sequences (7 orders ×
probe / stream / agents, up to 60 steps each, 984 picks) that the Rust test `scheduler_matches_the_simulator_fixture` replays (the
Python test checks the file is current). Model:

- Chunk time: r78 prime median per 12k-chunk position (`FULL_MS`), partial chunks `70 ms + rows/12288 × (full − 70)`;
  prefix stores before checkpoint chunks 150 ms × pos / 404k; checkpoint boundaries = `model.rs` `checkpoints()`.
- A step with decoders adds `14.3 + 4.4 × n` ms (C1 18.7 / C6 40.7 ms); prompt chunks in such steps cost +20 ms
  under the arrival family (head-parallel kept on, r80's +19.7 ms) and ×1.45 under rr (head-parallel off in mixed
  steps; r80 MR 1.30–1.55 s vs ~0.95 s). 2.5 tokens per decode step. Requests are admitted at step boundaries.
- Calibration: rr prime 203.1 s (measured 204.2–204.8), arrival prime mean first token 121.9 s / first 33.9 s
  (measured 121.5 / 34.7), arrival wall 210.0 (measured 208.0–209.2); probe rr short 2.9 s (server 2.37), arrival
  11.9 s (server 12.37 / 12.63), long 18.9 / 15.3 s (measured 18.7–20.4 / 15.7–15.9).

Workloads: **prime6** six 404k cold prompts at t = 0 (128 output tokens); **probe** r80's `mixed_short.py` (cold
195,743 at t = 0, cold 4,793 at t = 4 s); **agents** one cold 404k at t = 0 while five agents run turns on restored
120k–380k histories (new suffix 1.5k–9k tokens, 300–900 output tokens, 2–8 s tool time) until 420 s; **stream** a cold
196k at t = 0 and a cold 4.8k every 0.6 s (60 of them, an overload: the burst bound's case). Times in s,
server-side (client adds ~0.14 s).

| prime6 (6 × 404k) | mean first token | first / last | wall |
|---|---:|---|---:|
| `rr` | 203.1 | 203.1 / 203.1 | 203.1 |
| `arrival` | 121.9 | 33.9 / 210.0 | 210.0 |
| `arrival:4` | 126.7 | 41.2 / 209.7 | 209.7 |
| `arrival:short=16384` (any `burst`) | 121.9 | 33.9 / 210.0 | 210.0 |
| `arrival:4:short=16384` | 126.6 | 40.3 / 209.7 | 209.7 |

| probe (196k at 0 s, 4.8k at 4 s) | short TTFT | long TTFT |
|---|---:|---:|
| `rr` | 2.9 | 18.9 |
| `arrival` | 11.9 | 15.3 |
| `arrival:4` | 4.8 | 16.1 |
| `arrival:short=16384:burst=1` | 2.0 | 16.1 |
| **`arrival:short=16384`** (burst 2) | **1.1** | **16.1** |
| `arrival:short=16384:burst=4` / no bound | 1.1 | 16.1 |

| agents (cold 404k + 5 agents' short turns) | short turns | short TTFT mean / max | cold 404k TTFT |
|---|---:|---|---:|
| `rr` | 116 | 1.68 / 7.19 | 52.4 |
| `arrival` | 126 | 2.35 / 34.67 | 33.9 |
| `arrival:4` | 126 | 1.98 / 35.70 | 37.5 |
| `arrival:short=16384:burst=1` | 126 | 1.28 / 10.68 | 39.1 |
| **`arrival:short=16384`** | 126 | **1.16 / 5.99** | **39.2** |
| `arrival:short=16384:burst=4` | 126 | 1.06 / 4.06 | 39.2 |
| `arrival:short=16384`, no bound | 126 | 1.02 / 2.15 | 39.2 |

(rr completes fewer turns in the same 420 s: its mixed chunks run without head-parallel attention.)

| stream (196k + a 4.8k every 0.6 s, overload) | short TTFT mean / max | long TTFT |
|---|---|---:|
| `rr` | 20.1 / 29.6 | 63.2 |
| `arrival` | 14.3 / 14.9 | 15.3 |
| `arrival:short=16384:burst=1` | 13.8 / 15.1 | 19.8 |
| **`arrival:short=16384`** | 12.9 / 15.0 | **23.8** |
| `arrival:short=16384:burst=4` | 11.1 / 14.7 | 32.0 |
| `arrival:short=16384`, no bound | 1.1 / 1.5 | 50.3 (= end of the stream) |

Reading: the bypass fixes the starvation case and makes short turns faster than rr in the agent pattern, at
+5.3 s on a cold 404k against plain arrival (still −13 s against rr, which loses head-parallel in mixed steps). The
prime is unchanged from arrival: its six prompts are never short. `burst=4` is slightly better for the agents'
short turns at no cost to the cold prompt in that workload, but costs the long prompt +8 s under overload; `K = 2`
stays the default as specified.

**RAM prefix tier after the six-client cold wave** (`ram_tier()`: replay of the store events through
`PrefixCache::remember`'s FIFO-LRU, 6 GiB, entry size = `payload_size(pos)` + sidecar, 723 MB at 404k): sessions
whose final checkpoint is still in RAM when the wave ends:

| order | no pins | pending pins |
|---|---|---|
| `rr` | 6/6 | 6/6 |
| `arrival` / `arrival:short=16384` | 3/6 (sessions 3–5) | **6/6** |

Measured in r80: wave 1 restored 3–4 of 6 from disk under arrival, 1 of 6 under rr (the model does not include the
measured waves' own admissions and stores, which explains rr's one).

## 3. Pending prefix pins (the RAM retention policy)

**What evicted the early finishers.** The RAM tier is one FIFO-LRU (`PrefixCache::ram`, `remember` pops the front;
restores move an entry to the back). Each 404k prompt stores ~2.4 GB of checkpoints (12k, 24k, 49k, 98k, 196k, 393k,
404k; 723 MB for the last one). Under rr the six prompts store each level together, so the six final checkpoints are
the last six entries (4.0 GiB of 6 GiB). Under arrival, session 1's final store is followed by sessions 2–6's ~12 GB
of stores, so it and session 2's are gone by the time the next wave arrives. Nothing in the decode path reads the
tier: only an admission (`start_request` → `restore_at`) does.

**Why not "pin until the session's first decode step".** The checkpoint's consumer is the session's *next request*
(its next agent turn, or the next C6 wave), which arrives after the session has ended. A pin released at the first
decode step (or at session end) would be released before any consumer exists: in r80's cold C6 warm-up wave the
first client had finished before the last one started prefilling. The pin therefore has to outlive the session but
must stay bounded. Lifecycle (`src/prefix.rs`, `src/model.rs`):

- **Pin:** at the end of the step in which a session's prompt finishes with an `Ok` result
  (`prompt_order::pin_events`), `Model::pin_finished_prompt` pins, among the checkpoints the session passed
  (`points[..next_point]`), `model::pin_targets`: **`last_compute`** = `(prompt_len − 1) / chunk × chunk` (kind
  `Compute`; e.g. 393,216 for a 404,000-token prompt) and the **final** checkpoint `points[..next_point].last()`
  (kind `Final`; 403,968), stored at chunk starts or restored at admission. Why both (review 2026-12-08): an agent's
  next turn is the history plus 1.8k–10k tokens; its own `checkpoints()` list contains the old `last_compute` whenever
  the prompt still ends in the same chunk (~57 % of sampled turns) and the old final checkpoint almost never
  (~0.6 %); an identical re-send (the C6 waves) restores the final one. `PrefixCache::pin_pending` pins the target
  entry and the DSpark sidecar if they are in RAM (nothing is read from disk). An error at the last chunk pins
  nothing. Cost: a second ~700 MB entry per 400k session.
- **While pinned:** `remember` evicts the oldest *unpinned* entries; if only pinned entries are left, the new entry
  stays out of RAM (its disk copy, if any, was already written by `save`). With no pins, `remember` runs its old loop
  unchanged.
- **Release, whichever comes first:**
  1. *consumed* — a later admission restores the entry from RAM (`restore_at` / `read_draft`; also when the RAM copy
     fails to decode and leaves RAM);
  2. *burst over* — a step ends in which no session of the step is prefilling (finished, errored, cancelled or
     swapped-out sessions do not count): all pins end and the pinned entries move to the newest end of the LRU in pin
     order, so plain LRU continues from the moment the last prompt finished;
  3. *cap* — pins hold at most 3/4 of `WW_PREFIX_RAM_MIB` (4.5 GiB at 6 GiB). Over the cap the oldest `Final` pins
     are dropped first; a `Compute` pin may then drop the oldest `Compute` pins, a `Final` pin that would need that is
     refused. Six 404k sessions pin 6 × 2 × ~0.7 GB = 8.6 GB: the six `last_compute` pins (4.0 GiB) fit, most final
     pins are dropped, so identical re-sends of early finishers may again restore from disk while agent-style next
     turns hit RAM. An entry larger than the cap is never pinned.
- **No leak:** a session that errors or is dropped holds nothing itself; its pin (if its prompt had finished) ends at
  the next step without a prefilling prompt, by restore, or by the cap. Pins only reorder eviction inside the RAM
  budget (`ram_bytes ≤ ram_limit` always; checked by `check_invariants` in the tests). If the server goes idle with
  pins held (all clients gone mid-burst), they stay until the next step — bounded by the cap, and harmless.
- Counters (`/metrics` `prompt_order`, whole boot): `prefix_restored_from_ram`, `prefix_restored_from_disk`,
  `prefix_pins`, `prefix_pins_consumed`, `prefix_pins_released`, `prefix_pins_capped`, `prefix_pinned`,
  `prefix_pinned_bytes`, plus `prefix_pending_pin`. The block appears whenever `WW_PROMPT_ORDER` is set (or pins are
  on), so the control arm should set `WW_PROMPT_ORDER=rr` to get the same counters.

## 4. Exactness

Scheduling and cache placement only. Which chunk runs in which step changes; every chunk is the one round robin would
run (same rows, checkpoints, replay and pruning decisions), and per-session outputs do not depend on the order (v1
§4; the mock-engine test `outputs_do_not_depend_on_order_slots_or_guard` now also covers `arrival:short=8`,
`arrival:2:short=12:burst=1` and `arrival:short=1000`). Pins change only which RAM entries are evicted; a restored
entry is byte-identical whichever tier it comes from (disk entries are checksummed). As in v1, a different set of
prefix hits can change the prompt kernel family of the remaining tail (a restore is not guaranteed bit-identical to
computing the prefix); the benchmark arms start with an empty tier and the hashes gate it.

## 5. What changed

| File | Change |
|---|---|
| `src/prompt_order.rs` | `Short`, `Order::Arrival { guard, short }`, parser for `short` / `short=T` / `burst=K` components, `label()` round trip; `Candidate`; `Scheduler::select_candidates` (short-first + burst bound, then the r80 rule) and `select_lanes_candidates`; `select` / `select_lanes` kept as test wrappers; `parse_pending_pin`, `Config::pending_pin`; `PinView` / `pin_events`; stats `short_first`, `burst_yields`, `prefix_pending_pin` + the prefix-tier counters; tests |
| `src/model.rs` | `Model::pending_pin`; boot line mentions pins; `step_batch` builds candidates with `remaining` and calls `select_lanes_candidates`; end of step: `pin_events` → first-token stats (unchanged condition), `pin_finished_prompt`, `release_pending` when no prompt is left; `pin_finished_prompt` |
| `src/prefix.rs` | `tier_stats`; `PrefixCache::pins` / `pinned_bytes`; `remember` skips pinned entries (old loop when no pins); `pin_pending`, `release_pending`, `unpin_consumed` (called by RAM restores and draft reads), restore counters; test helpers and tests |
| `src/prompt_lanes.rs` | tests: `Order::arrival(..)` constructor |
| `benchmarks/harness/analysis/prefill_pipeline_sim.py` | `policies` and `fixture` subcommands (§2) |
| `tests/prompt_order_fixture.json`, `tests/test_prompt_order_sim.py` | shared pick fixture; simulator tests (calibration, policy results, pins, determinism, fixture freshness) |
| `benchmarks/harness/gen_override.py`, `override.yml` | `WW_PREFIX_PENDING_PIN` (bare key) |
| `docs/engine.md` | `WW_PROMPT_ORDER` row (v2 syntax), new `WW_PREFIX_PENDING_PIN` row |

Not touched: `native/dense.cu`, `src/moe.rs`, `src/api.rs` (the `/metrics` block grows through the serialized
`prompt_order::stats::Stats`), TODO, ledger, reports, deploy, `production.env`.

## 6. Tests (CPU)

- `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` (`CUDA_VISIBLE_DEVICES=`):
  **400 passed, 0 failed, 100 ignored** (bin; 395 before the review added `an_undecodable_ram_entry_leaves_ram_with_its_bytes_and_its_pin`, then `pin_targets_take_last_compute_and_the_final_checkpoint`, `pending_pins_serve_an_agents_growing_next_turn`, `prefix::at_the_cap_final_pins_go_first_and_compute_pins_stay`, `two_lanes_are_refused_with_a_short_order`) + 10 passed (lib); warnings: the same 11 bin + 4 test as `main`.
  New: `parses_short_orders_labels_and_the_pin_default`, `short_prompts_run_first_fewest_remaining_then_arrival`,
  `burst_bound_gives_the_oldest_prompt_one_chunk_in_k_plus_one`,
  `remaining_counts_drive_the_class_and_the_bound_follows_the_oldest`,
  `a_session_finishing_mid_step_leaves_the_candidates`, `lanes_take_short_first_then_arrival`,
  `scheduler_matches_the_simulator_fixture` (984 picks), `short_order_serves_a_late_short_prompt_without_waiting_for_the_long_one`,
  `pin_events_pin_ended_prompts_and_release_when_no_prompt_is_left`,
  `pin_lifecycle_has_no_leak_across_errors_drops_and_restores` (mock engine + real RAM tier: six sessions, one errors
  mid-prompt, one dropped mid-decode; pinned checkpoints never evicted during the burst, zero pins after it, the same
  run without pins loses the first session's checkpoint), `prefix::pending_pins_survive_other_stores_and_end_at_release_or_restore`,
  `prefix::pins_hold_at_most_three_quarters_and_never_block_forever`.
- Negative controls: `<=` instead of `<` in the burst check fails 4 scheduler tests; disabling the pin-aware eviction
  fails the 3 pin tests.
- `env -u SHELLOPTS bash tests/run_moe_pressure.sh <target>/release/build/ds4-flash-rs/*/out/libds4.a`: exit 0.
- `python3 -m unittest discover -s tests`: 99 OK (7 new in `test_prompt_order_sim.py`).
- `gen_override.py`: 161 production, 115 experimental.

## 7. A/B plan (GPU; run in r81, results in 7a)

Image: build this branch (`cargo build --release --locked --features recipe-prefill,flashinfer-prefill`, then
`docker build`, e.g. `ds4-flash-rs:prompt-order-v2-<sha>`). Drivers: copy r80's `arm.sh` / `arm8.sh` / `session*.sh` /
`mixed_short.py` into a new results dir and point `WW_BENCH_OUT` there. Cold arms (fresh boot, empty prefix tier),
order **C / X / C**, production.env + `WW_STEP_TIMING=1 WW_PREFILL_TIMING=1`:

```sh
R=benchmarks/results/agents/r81-<date>      # copy of r80-20261208's drivers
W="WT=/tmp/ds4-arrival2 WW_IMAGE=ds4-flash-rs:prompt-order-v2-<sha>"
env -u SHELLOPTS bash $R/arm.sh  C1 full  $W WW_PROMPT_ORDER=rr WW_STEP_TIMING=1 WW_PREFILL_TIMING=1
env -u SHELLOPTS bash $R/arm8.sh C1M mixed $W WW_PROMPT_ORDER=rr
env -u SHELLOPTS bash $R/arm.sh  X1 full  $W WW_PROMPT_ORDER=arrival:short=16384 WW_STEP_TIMING=1 WW_PREFILL_TIMING=1
env -u SHELLOPTS bash $R/arm8.sh X1M mixed $W WW_PROMPT_ORDER=arrival:short=16384
env -u SHELLOPTS bash $R/arm.sh  C2 full  $W WW_PROMPT_ORDER=rr WW_STEP_TIMING=1 WW_PREFILL_TIMING=1
env -u SHELLOPTS bash $R/arm8.sh C2M mixed $W WW_PROMPT_ORDER=rr
# optional: isolate the pins (X without them reproduces r80's wave-1 disk restores)
env -u SHELLOPTS bash $R/arm.sh  XNP abxn  $W WW_PROMPT_ORDER=arrival:short=16384 WW_PREFIX_PENDING_PIN=0
# optional: poison boot (the non-last head-parallel chunk -> decode transition now also follows short chunks)
env -u SHELLOPTS bash $R/arm.sh  XP primet $W WW_PROMPT_ORDER=arrival:short=16384 WW_DECODE_ARENA_POISON=1
```

Gates (X against the mean of C1 / C2):

- **Six-client 404k prime:** wall within +2 %, mean TTFT −35 % or better (`six_streams` `ttft_mean_s`), 6/6 hashes.
  Expect r80's arrival numbers (208–209 s, −40 %): the prime has no short prompt.
- **Starvation probe** (`mixed_short.py`, two seeds): short TTFT ≤ 1.3 × the rr control's (2.5 s → ≤ 3.25 s);
  simulated 1.1 s + client overhead. Long TTFT ≤ rr's. `prompt_order.short_first` > 0, `burst_yields` 0 expected
  (one short prompt).
- **First C6 wave after the prime** (`C6 404k x2`, wave 1) within noise of control (r80: −9 % without the fix);
  `prompt_order.prefix_restored_from_disk` delta across the C6 phase = **0** (and `grep -c 'prefix tier=disk'` in the
  server log over that phase), `prefix_pins` ≥ 6 during its cold warm-up wave, `prefix_pinned` 0 at the end of each
  phase (no pin outlives a burst), `prefix_pins_capped` 0.
- **Decode phases:** C1 step ms, C6 `forward_ms`, 25k tok/s within noise; hashes C6 18/18, C1 3/3, 25k 2/2 identical.
- **100k needle** hash identical (r68c 2/2). Note r80's pre-existing first-chunk OOM after decode pressure (§7 there;
  another branch is fixing it): an `HTTP 500 ... out of memory` on the needle is not a gate failure of this lever if
  the control hits it too.
- **No Xid**, no core / fatal / hang.

## 7a. GPU result (r81, [report](../../benchmarks/reports/r81-oom-fix-arrival-v2-20261208.md) §5)

Arms as planned (C = `rr`, X = `arrival:short=16384`, pins default on), plus XNP (pins off) and a new agents probe
(`r81-20261208/agents_probe.py`: five agents' growing histories, 1.6k–9k new tokens and 64 output tokens per turn,
one cold ~401k prompt after 20 s).

- Prime 206.4 s vs 204.5 / 205.2 (+0.7 %), mean first token 120.1 vs 203.9 s (−41 %), hashes identical everywhere
  (prime, C6, C1, 25k, 100k needle), poison boot clean (52 mixed chunks, 75,176 checks).
- Starvation probe: short TTFT 0.66 / 0.82 and 0.68 / 1.37 s vs rr 2.43–3.24 s; `short_first` 4.
- Agents probe: median short TTFT 2.7–4.4 vs 6.2–8.4 s, turn latency −31 %, cold prompt 43.5–46.4 vs 56.5–60.6 s;
  **max 29.2 / 36.8 s vs rr ≤ 10.1 s** (seed 730011, both X boots): a turn of 31,080 tokens restored only 12,288
  (its previous 22,753-token turn's final checkpoint is not in its restore list), so 18.8k tokens remained, above
  `T`, and it waited behind the cold prompt under the arrival rule. Real agent turns restore the previous
  `last_compute`, leaving up to 12,287 + the new tokens, so this class is common at `T = 16384`.
- **First C6 wave after the prime −19 %** (417.4 vs 512.6 / 510.7 tok/s): 6 of 12 restores from disk (rr 1); pins 57
  made, 0 consumed, 12 capped. Without pins (XNP) 4 from disk and 462.8 (r80's −9 %): the `last_compute` pins occupy RAM
  the identical re-sends' final checkpoints need. Wave 2, C1, 25k flat.
- Not promoted (decode phase and tail regressions). Next: a threshold that covers a restored agent turn (e.g.
  `short=32768`, or remaining measured against the previous turn) and a pin policy that does not displace final
  checkpoints (or pins off), measured with the same bracket, agents seed 730011 as the tail gate.

## 8. REVIEW-CHECKLIST

- [ ] `rr`: `select_lanes_candidates` returns `None` before reading candidates; `pending_pin` false; the
      `first_token_watch` vector is built exactly when it was before (stats enabled) and the first-token condition is
      unchanged (`was_prefill && !is_prefill && Ok`).
- [ ] `arrival` / `arrival:N` without `short`: the `short` block is skipped; the arrival rule is the r80 code (now over
      `Candidate`s); `select_lanes_candidates` with `short = None` sorts by `(arrival, slot)` as before; pins off.
- [ ] `remaining = prompt_len − pos` is read per step after suspended / finished sessions are filtered out.
- [ ] Burst count: increments only on short picks that pass over the earliest arrival; resets on any arrival-rule pick
      and on a short pick of the earliest arrival.
- [ ] `PrefixCache::remember` with no pins is the old loop; with pins it never evicts a pinned key and never exceeds
      `ram_limit`; every pinned key stays in `ram` (the restore error path unpins before the entry is dropped).
- [ ] (Resolved, §9: `last_compute` is pinned too.) The final pinned point is the one an **identical re-send** restores (`points[..next_point].last()`, same span as
      `store_prefill`). Review 2026-12-08: an agent's next turn (longer prompt) restores at its own `checkpoints()`
      list, which contains the pinned final point only ~0.6 % of the time (120k–400k histories, +1.8k–10k tokens);
      it restores the previous `last_compute` (~57 %, not pinned) or a geometric boundary. See §9.
- [ ] `release_pending` runs at the end of every non-warm-up step with no live prefilling session, including steps that
      ended a session with an error.
- [ ] Python `Picker.pick` and Rust `select_candidates` agree (fixture); regenerate the fixture after changing either.

## 9. Doubts and open points

- **Resolved: pin target for growing agent turns (review 2026-12-08, Major).** The first version pinned only the
  final checkpoint (`last_prefix`, e.g. 403,968 for a 404,000-token prompt). A next turn of 407,500 tokens has restore
  points `…, 393216, 405504, 407488`, so it restores 393,216 and never the pinned entry (restorable in 0.6 % of 2,000
  sampled turns, `last_compute` in 57 %). Now `last_compute` is pinned as well and kept in preference at the cap (§3).
  Test `model::tests::pending_pins_serve_an_agents_growing_next_turn`: six sessions finish in arrival order while two
  cold 404k prompts keep storing (RAM tier scaled 1/1000); every next turn (history + 1.8k–10k) whose list contains
  the old `last_compute` restores it from a pinned RAM entry (15 of 15 in 36 turns); with final-only pins 0 of 15
  restore it from RAM. Negative control: dropping the `Compute` target fails it.
- **Six-session re-sends under the cap.** With two pins per session, six 404k sessions exceed the cap, so final pins
  are dropped first: the C6 wave-1 gate (identical re-sends, `prefix_restored_from_disk` 0) may now see some disk
  restores for early finishers. If it does, the A/B should report it beside an agents-pattern measurement; the cap
  preference favours the agent pattern by design.

- **The prime gate is at the edge.** r80 measured arrival's prime at +2.0 % (208.6 vs 204.6 s); the simulator says
  +3.4 %. v2 does not change the prime (no short prompts), so the "+2 %" gate may fail on noise alone. The lever's
  value is in mixed traffic (probe, agents); judge the prime with r80's bracket in mind.
- **Pin release deviates from the brief.** The brief asked for "pin until the session's first decode step, released at
  first decode / on error / on session drop". No decode reads the tier; the consumer is the next request, which comes
  after the session ends, so that lifecycle would not keep anything in RAM when it matters. Implemented instead:
  consumed-by-restore / end-of-burst / cap (§3). Session error or drop releases nothing directly, but cannot hold a pin
  beyond the burst.
- **Long bursts.** If prompts prefill without pause (busy agent fleet), pins only end by restore or by the cap; under
  the cap the oldest pins go first. A finished prompt whose next turn never comes holds RAM until the burst ends.
  That is at most 3/4 of the tier and only displaces other prompts' intermediate checkpoints.
- **Pins and the idle tool prefill.** `idle_tool_step` stores RAM-only checkpoints outside `step_batch`; it runs when
  no request is active, normally after a release. With pins held it cannot evict them.
- **Agent-workload numbers are a model.** Restored-history turns assume RAM restores at admission cost nothing (same
  for every policy), 2.5 tokens per decode step, and r78 chunk times at all positions. The rr comparison includes
  rr's head-parallel-off penalty in mixed steps (production behaviour), which is part of why the cold prompt is
  faster under the arrival family.
- **`T = 16384` with 12,288-row chunks** makes prompts of up to ~1.3 chunks short. A turn whose suffix is 12k–16k runs
  two chunks ahead of a cold prompt (bounded by `K`).
- **Admission order vs. arrival:** with more requests than `WW_MAX_SEQS`, waiting requests are admitted by the API
  scheduler, not by remaining length; a short request can still wait for a slot.
- **`WW_PROMPT_LANES=2` + `short`**: no burst bound in the two-lane selection (lanes stay default-off).
