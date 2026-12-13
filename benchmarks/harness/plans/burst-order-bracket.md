# Burst order, burst-aware eviction and share extents: GPU bracket (plan, 2026-12-13)

**Status: not run.** The four changes of the
[design note](../../../docs/notes/burst-ttft-and-share-extents-2026-12-13.md) §6 are built on branch
`feature/burst-order` (note §7 "Built"; flag names as built, which differ from the note's proposals):
runtime `WW_PROMPT_ORDER`, `WW_PREFIX_EVICT=oldest|burst` (+ `WW_PREFIX_EVICT_BURST_S`, default 300),
`WW_PREFIX_SHARE_EXTENT=chunk|step` (the note's `WW_PREFIX_SHARE_ENDS=0|1`), and the masked-step share window (no
flag: always on, a no-op under rr). All three flags are runtime-switchable at any time. Predictions, identity argument and
kill rules are in the note; this file is the session.

**Constraints.**

- One GPU job at a time (`WW_GPU_LOCK`); never beside a CPU build. `env -u SHELLOPTS bash` for every script.
- Every command < 10 min. Long ones run in the background (`nohup`), polled every ≤ 60 s by one waiter.
- Two samples per measured arm, controls bracketing the candidate.
- Each burst arm is a **cold boot with an emptied private tier**: the gate depends on what the RAM tier holds after a
  cold burst, and no endpoint flushes the tier. Runtime flags are still set at boot (`BOOT_ENV`) here; their runtime
  switch is checked once in step 1.
- Export `API_KEY` for the client commands: `edit_scaling.py` and `agents_probe.py` read it (session Q's 25k stats
  wave failed without it).
- Leave production on its current image and settings at the end (the harness exit trap).

## 0. Image and CPU checks (~15 min, CPU)

- `env -u SHELLOPTS bash deploy/build-image.sh host` on the feature branch; note the tag (`white-whale:<sha>`).
- `WW_FLASHINFER_DIR=... cargo test --release --locked --features recipe-prefill,flashinfer-prefill` and the Python
  suite green. The new tests (names in the note §7): `prefix::tests::burst_eviction_*`, `bursts_open_close_*`,
  `prefix_share::tests::step_extents_*`, `shared_extent_*`, `share_valid_at_*`, `a_masked_leader_*`,
  `prompt_order::tests::a_runtime_order_flip_*`, `runtime_order_values_*`, `runtime_flags::tests::prompt_order_*`,
  `eviction_and_share_extent_flags_*`. Earlier wording of this line: eviction order under rr and FCFS (rr victim sequence unchanged
  with `burst`), share extents at `last_prefix` and at clips, masked-leader windows.

## 1. Runtime switch and identity (~10 min GPU)

- Held boot, flags at production values:
  `STOP_PRODUCTION=1 HOLD=1 PRIME=none WW_IMAGE=<tag> env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh` (background).
- `python3 -I benchmarks/harness/warm_bracket.py flip 'A:WW_PROMPT_ORDER=arrival:short=32768'`: accepted (production sets
  `WW_HEAD_PARALLEL_MIXED=1`; the boot must also set `WW_PREFIX_PENDING_PIN=0`, else the flip is refused by design:
  400 "refused, the change would leave an audited path: WW_PROMPT_ORDER=... on a boot without WW_PREFIX_PENDING_PIN").
  So boot this held engine with `BOOT_ENV="WW_PREFIX_PENDING_PIN=0"`. `/metrics` `prompt_order.mode` then reads
  `arrival:short=32768:burst=2` and `order_flips` 1.
- `flip 'E:WW_PREFIX_EVICT=burst,WW_PREFIX_SHARE_EXTENT=step'`, then `flip C`: both accepted; `/metrics`
  `prefix_evict.mode` = `burst` and `prefix_share.extent` = `step`, then back to `oldest` / `chunk`.
- `plan1` on each of C and A (greedy identity fixture): hash `2bb91304ddcd` on both.
- Release the hold (`touch <out>/RELEASE`).

## 2. A1: the burst arms (~90 min GPU)

Six cold boots, in this order: **C1 X1 X2a C2 X2b R**.

| Arm | `BOOT_ENV` (on top of production.env) | Role |
|---|---|---|
| C1, C2 | `WW_PREFIX_PENDING_PIN=0 WW_PREFIX_EVICT=oldest` | rr controls (`oldest` set only so `/metrics` has the `prefix_evict` block) |
| X1 | `WW_PROMPT_ORDER=arrival:short=32768 WW_PREFIX_PENDING_PIN=0 WW_PREFIX_EVICT=oldest` | r82 V3a on today's settings (mechanism: disk restores expected) |
| X2a, X2b | `WW_PROMPT_ORDER=arrival:short=32768 WW_PREFIX_PENDING_PIN=0 WW_PREFIX_EVICT=burst` | candidate |
| R | `WW_PREFIX_PENDING_PIN=0 WW_PREFIX_EVICT=burst` (rr) | no-change check for rr |

Per arm (each line one command, < 10 min):

1. Boot held with an emptied tier (background):
   `STOP_PRODUCTION=1 HOLD=1 PRIME=none BOOT_ENV="..." WW_IMAGE=<tag> env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh`.
2. Warm-up: one 64-token chat request (no first-request penalty in the prime).
3. `/metrics` snapshot, then the **prime** (~3.5 min), from `tools/`:
   `uv run -q --with tokenizers==0.22.2 python six_streams.py --seed 26611502719397 --input 404000 --output 128 --rounds 1 --base $WW_BASE`.
   Per-client `ttft_s`, `last_s`, `decode_tok_s` and `sha256` are in its row list.
4. **C6 cold burst** (wave 0, 768-token outputs, ~4 min):
   `uv run -q --with tokenizers==0.22.2 python long_decode.py --histories ../benchmarks/results/agents/vllm-gap-coding-20261205/histories.json --clients 6 --output 768 --rounds 1 --base $WW_BASE`.
5. **Waves 1–2** (identical re-sends, ~1 min): the same command with `--rounds 2`. `/metrics` snapshot after.
6. Engine log filtered to `prefix tier=` (RAM / disk per restore) and `prompt_order`.
7. **Agents probe**, seeds 730001 and 730011 (one command each, ~3 min):
   `python3 -I benchmarks/results/agents/r82-20261208/agents_probe.py --seed <s> --base $WW_BASE`. Skip on X1 and R.
8. Release the hold; the exit trap restores production after the last arm.

**Metrics and gates** (the note's [kill rule](../../../docs/notes/burst-ttft-and-share-extents-2026-12-13.md#26-kill-rule-a1)):

| Metric | Source | Prediction (X2) | Gate |
|---|---|---|---|
| Per-client greedy hashes: prime, C6 waves 0–2 | `six_streams.py`, `long_decode.py` | = C1 | any difference stops the session |
| Prime first / mean / last TTFT | `six_streams.py` rows | ~30.5 / ~106.9 / ~183.8 s | mean ≤ −35 % vs C; last ≤ +2 % |
| C6 burst last TTFT, completion | `long_decode.py` wave 0 | ~192.9 s, ~197.8 s | completion ≤ +5 % vs C |
| Wave 1 tok/s, first-token max | `long_decode.py` round 1 | = C | within ±3 % of the C mean |
| Wave 1–2 restores RAM / disk | engine log `prefix tier=` | = C (X1: ~3 disk) | X2 disk ≤ C's |
| `prefix_evict` victims by class (`victims_oldest`, `victims_earlier_burst`, `victims_current_burst`, `kept_out`) | `/metrics` | current-burst victims > 0 on X2, R | – |
| Wave 1 RAM / disk / miss per burst | `/metrics` `prefix_evict.bursts[]` (`restores_ram`, `restores_disk`, `restore_misses`; one burst per wave) | X2 = C | X2 `restores_disk` ≤ C's |
| Agents probe: worst and median short TTFT, cold 401k | probe JSON | r82 V3a: max 9.9 s, p50 2.5 s | max ≤ 1.3 × C's max |
| R vs C | all of the above | equal | rr must not move |
| Xid, fatal lines | `lib.sh` | unchanged | any change stops |

## 3. B1: share extents (~25 min GPU)

Four cold boots **L1 S1 S2 L2** (L = `WW_PREFIX_SHARE_EXTENT=chunk`, S = `WW_PREFIX_SHARE_EXTENT=step`; production
order rr). The flag is runtime-switchable, but each arm needs an emptied tier (the edits must be cold), so boots stay.
Per boot:

1. Held boot with an emptied tier, warm-up request.
2. `python3 tools/edit_scaling.py --clients 6 --waves 2 --vary 7` (~1.5 min; wave 0 is the measured cold fan-out).
3. `python3 tools/edit_scaling.py --clients 1 --waves 2 --vary 7`.
4. `/metrics` before and after; log lines `prefix share restore`, `prefix tier=`, `prefill tokens=`.

| Metric | Prediction (S) | Gate |
|---|---|---|
| Hashes, both waves, C6 and C1 | = L1; L1 = L2 | any difference stops |
| `prefix share restore tokens=25600 ... extent=step` lines in wave 0; `/metrics` `prefix_share.restores_step_end` | 5 | missing: stop and check the 25,600 key |
| `prefix_share` `fallbacks`, `pinned` at the end | 0, 0 | – |
| Slowest wave-0 first token | ~2.2 s (L: ~2.8 s, unmeasured since session L) | ≥ 0.3 s below both L on both S |
| Wave 1, C1 tok/s | flat | ±8 % |

Then on S2's held engine (before releasing it): the 404k shared fan-out
`uv run -q --with tokenizers==0.22.2 python six_streams.py --shared --seed 20261211 --input 404000 --output 128 --base $WW_BASE`
(session G: 36.6 s; share at 393,216, so S should equal it within ±8 %).

## 4. B2: masked leader under arrival order (~10 min GPU)

One held boot: `BOOT_ENV="WW_PROMPT_ORDER=arrival:short=32768 WW_PREFIX_PENDING_PIN=0 WW_PREFIX_SHARE_EXTENT=step"`.

- Send one cold ~400k prompt in the background (`python3 -I tools/cold_prefill.py 127000,<new seed>`; 127,000 words ≈
  400k tokens as in `long_ctx.sh`); 2 s later `python3 tools/edit_scaling.py --clients 6 --waves 1`.
- Gate: `prefix_share` `followers` 5, `fallbacks` 0, `window_masked_restarts` > 0 (the fix fired), five restore lines; the six edits' slowest first token ≤ the 404k
  prompt's TTFT + 3.5 s. The pre-fix behaviour (followers fall back after 2 s) would show `fallbacks` 5 and
  ~+10 s.

## 5. Time budget

| Step | GPU time |
|---|---:|
| 1. Runtime switch and identity | ~10 min |
| 2. A1, six boots × ~15 min (X1 and R without the probe: ~9 min) | ~80 min |
| 3. B1, four boots × ~5 min + the 404k shared fan-out | ~25 min |
| 4. B2 | ~10 min |
| Total | **~2 h 5 min** (+15 min CPU before) |

## 6. Promotion

Per the note: A1 (`arrival:short=32768`, `WW_PREFIX_PENDING_PIN=0`, `WW_PREFIX_EVICT=burst`) only together with the B2
window rule (built unconditionally), since production runs `WW_PREFIX_SHARE=1`. B1 (`WW_PREFIX_SHARE_EXTENT=step`) on
its own gate. Each promotion:
template, `production.env`, profile default, CHANGELOG, ledger, the note's status line, BENCHMARKS.md "Where vLLM still
wins" §1–2.
