<!-- status: measured
conclusion: Session D measured the split on the planning set: per client C2 70 %, C3 58-60 % of C1 (190.8 tok/s), up to 64 % with less prefill overlap. On identical text the C3 loss is 90 % step time (17.2 -> 27.1 ms, ~12.9 ms fixed + ~4.7 ms per added session) and 10 % tokens per step (3.283 -> 3.112). The expert pass is ~44-50 % of the growth (distinct experts 19 -> 40 per layer), the drafter ~20 %, and host time on the C3 critical path is small (1.5 ms). Prefill overlap costs ~1.2x its time share. Bar re-baselined to C3 >= 60 %; build lever 1 (prefill interleave, +3-6 %) or lever 2 (cross-home batched drafting, +2-3.5 %); lever 4 killed, lever 3 -1 to +2 %.
link: ../../benchmarks/reports/session-d-20261210.md
-->
# Multi-session decode at ~50k: why C2/C3 clients get 53–62 % of C1 (2026-12-10)

CPU-only analysis and plan; **the §3 measurement ran in session D (2026-12-10): measured cost model and lever ranking in [the report](../../benchmarks/reports/session-d-20261210.md#36-the-cost-model-of-the-note-measured)**; the §2 table below is the pre-measurement estimate. Branch `docs/next-levers` from `main` `31c23779`.
Evidence is limited to data already in the repo. Numbers marked *(est.)* are estimates; the rest are cited.

**Update 2026-12-11 ([C3 note](multi-session-c3-2026-12-11.md)):** lever 2 below (cross-home batched drafting) is
moot in production. `WW_HOMES` is unset, so every session has the same home, and the drafter already runs as one
grouped `propose_many` call; the serial per-home path exists only with `WW_HOMES=2`. The C3 note re-ranks the levers
against vLLM's C3 run.

## 0. Summary

- **The finding** ([app baseline](../../benchmarks/reports/app-baseline-20261209.md#concurrency-1-pass-each)):
  - C1: 239.0 tok/s, 4.267 tokens per step, 17.85 ms step.
  - C2: 150.9 / 187.7 tok/s per client (63 / 79 %).
  - C3: 126.8 / 147.1 / 133.0 (53 / 62 / 56 %).
  - Aggregate decode is 1.42× C1 at C2 and 1.70× at C3.
- **New from the existing records (§1.2).** Session B's request rows split the per-client rates by what the other
  clients were doing. This is a CPU re-analysis of `c1-1.jsonl`, `c2.jsonl` and `c3.jsonl`.
  - A request that decodes next to **two** other decoders runs at **134.0 tok/s (56 %)**, with 3.6 % of its time
    overlapping other clients' prefill.
  - Next to **one**: **164.7 tok/s (69 %)**.
  - Requests that overlap other clients' prefill for 17.6 % of their decode time run at **119.0 tok/s**. That is below
    full three-way decode.
  - So there are two losses: the multi-session step itself (the larger), and decode stalls behind other sessions'
    prompt processing (8.8–10.1 % of clients 0/1's decode time at C3).
- **Not a 50k regression.** The same per-client curve shows up everywhere:
  - short decode C1/C4/C6 is 430.5 / 763.7 / 777.7 aggregate, i.e. 44 % per client at C4 and 30 % at C6
    ([BENCHMARKS.md](../../BENCHMARKS.md));
  - 404k C6 is ~26 % (525.9 / 6 against 331.2).
  - C3 at 56 % sits on that curve. The six-stream tuning at 404k did not make ~50k worse; it never targeted per-client
    speed at 2–3 sessions.
- **The bar.** In the cost model (§2) the part that cannot be removed is expert bytes (more distinct experts per layer
  with more rows; cross-session dedup already exists and the pass runs at 84–93 % of peak bandwidth). Expert growth
  alone caps C3 at **~71–73 % *(est.)***, so 70 % needs every other per-session cost near zero.
- **Realistic levers.** Prefill/decode interleave, cross-home batched drafting, a session-count-aware width and gate,
  and host time per session. Together **+5–12 % per client at C3 *(est.)***, i.e. ~60–64 % of C1.
- **Next step.** Measure the split in one GPU session (~3 h, §3) before building anything.

## 1. Evidence

### 1.1 Rates by concurrency

| Workload | C1 | C2 | C3 | C4 | C6 | Source |
|---|---:|---:|---:|---:|---:|---|
| App fixture ~50k, per-client decode tok/s | 239.0 | 150.9 / 187.7 | 126.8 / 147.1 / 133.0 | — | — | app baseline |
| Same, aggregate (sum of per-client) | 239.0 | 338.6 (1.42×) | 406.9 (1.70×) | — | — | derived |
| Short decode, aggregate | 430.5 | — | — | 763.7 (1.77×) | 777.7 (1.81×) | BENCHMARKS.md |
| 404k coding, aggregate | 331.2 (6.19 tok/step, 18.68 ms) | — | — | — | 525.9 (1.59×; 52.8 ms step, 4.62 tok/step per sequence) | BENCHMARKS.md |

Greedy outputs are batch-invariant: client 0 reproduces the C1 task hashes at C2 and C3. So every lever below can be
held to the T = 0 identity gate.

### 1.2 Per-request split of session B's C2/C3 runs (new, CPU)

Method:

- Each request row has `began`, `ttft_s` and `end`. Prefill = [began, began + ttft], decode = [began + ttft, end].
- On a 10 ms grid, count how many other clients were decoding and whether any was prefilling.
- Requests with < 3 s of decode are dropped. Script:
  [`scripts/overlap.py`](../../benchmarks/results/agents/app-baseline-20261209/scripts/overlap.py), run from `app/`
  on the three jsonl files.

| Run | Client | Decode s | Share of decode time with 0 / 1 / 2 other decoders | Others prefilling |
|---|---:|---:|---|---:|
| C2 | 0 | 345.6 | 0.149 / 0.851 | 0.108 |
| C2 | 1 | 347.2 | 0.153 / 0.847 | 0.012 |
| C3 | 0 | 411.3 | 0.026 / 0.239 / 0.735 | 0.101 |
| C3 | 1 | 442.9 | 0.089 / 0.229 / 0.682 | 0.088 |
| C3 | 2 | 329.9 | 0.002 / 0.082 / 0.916 | 0.018 |

| Run | Mean other decoders during the request | Requests | Decode s | tok/s | Share of C1 (239.9 on the same filter) | Prefill-overlap share |
|---|---:|---:|---:|---:|---:|---:|
| C1 | 0 | 9 | 206 | 239.9 | 100 % | 0 |
| C2 | ~1.0 | 17 | 532 | 164.7 | 69 % | 0.055 |
| C2 | ~0.5 | 5 | 93 | 171.6 | 72 % | 0.133 |
| C3 | ~2.0 | 24 | 701 | **134.0** | **56 %** | 0.036 |
| C3 | ~1.5 | 7 | 339 | **119.0** | 50 % | **0.176** |
| C3 | ~1.0 | 3 | 60 | 185.4 | 77 % | 0.019 |

Reading (n is small, and the tasks differ by client: clients 1 and 2 run renamed variants):

- **Steady three-way decode is 56 % of C1.** This is the multi-session step plus the multi-session drafting policy.
  It is not prefill: only 3.6 % overlap.
- **Prefill overlap costs more than its share.** The ~1.5 bin would interpolate to ~149 tok/s between 164.7 and
  134.0, but measures 119.0 with 17.6 % overlap. That fits decode nearly stopping while another client's prompt
  chunks run *(est.: −20 % at 17.6 % overlap)*. A 12,288-token chunk at the measured ~10–12k tok/s cold prefill is
  ~1–1.2 s. The ledger's round 57/58 stream stall under concurrent cold prefills was ~1.31 s.
- **C2 is near the 70 % bar** (69 % on fully overlapped requests). The bar is missed mainly at C3 and on
  prefill-overlapped requests.

### 1.3 What the code does per session (verified paths)

| Part | Behaviour with n sessions | Source |
|---|---|---|
| Width and gate | K = `WW_SPEC_K_SOLO` = 9 only when exactly one session verifies, else K = 7. Policy `fixed:0.4+survival:0.2` solo, `fixed:0.5+survival:0.2` multi; `WW_CONFIDENCE_BATCH_DELTA=0.1` is inert under the policy | `src/model.rs:1646-1656`, `src/spec_width.rs:46`, production profile; `src/confidence.rs:479-485`, `CONFIGURATION.md` |
| Verify rows | All sessions in one `decode_group` while rows ≤ 512; one `forward_batch` | `src/model.rs:1953, 2425-2446` |
| Dense projections | One MX tile up to 48 rows (`WW_VERIFY_MX_TILES_UPTO=48`), so weights are read once per step at C1–C3 | `src/runtime.rs:4512`, `src/decode_graph.rs:147-165` |
| Vocab head | `WW_HEAD_TOKEN_TILES=8` | `src/runtime.rs:4520-4527` |
| Experts | One expert pass over all rows per layer; `unique_experts` dedups across sessions | `src/moe.rs:6055, 5907` |
| Distinct experts per layer vs rows | 8: 28.3, 16: 51.0, 24: 69.4, 38: 91.7. Two sessions at 8 rows each touch ~51 against 2 × 27.1 = 54.2 (cross-session union only ~6 % sub-additive) | [r4-10 stage 0 §1](r4-10-stage0-2026-12-06.md) |
| Expert pass bandwidth | 1.32 / 1.19 TB/s = 93 / 84 % of peak (C6 / C1); 13,315,584 B per expert | [r73 roofline](kernel-roofline-r73-2026-12-07.md) |
| Expert reloads | 0.57–0.58 % of distinct selections at C6 404k | [expert transfers](../../benchmarks/reports/expert-transfers.md) |
| Attention | n = 1: `forward_dev`; n > 1: `attention::forward_group`, one grouped sparse launch with cols = max(span + width) rounded to 64 (span ≤ top-k 512 + window 128, so padding is small); index select batched (`WW_INDEX_SELECT_BATCH=1`); `apply_span` per session | `src/batch.rs:73-94`, `src/attention.rs:3498-3865` |
| Host per layer | 323 µs at C1; attention issue 143 µs + 32 µs per session; `res_acquire` +13 µs per session; ~47 µs per session per layer in total ≈ 1.9 ms per added session per step on the engine thread | [r4-10 stage 0, host table](r4-10-stage0-2026-12-06.md) |
| Drafter | `WW_BATCH_DRAFT=1`: `draft::propose_many` groups sessions, but sessions on different homes draft serially; `WW_EXPERT_PARALLEL_DRAFT=0`. draft_ms 1.9 (C1) → 7.2 (C6) | `src/model.rs:2341-2375`, `src/draft.rs:134`; [speculation study §3b](speculation-acceptance-study-2026-12-07.md#3b-a-neural-draft-model-or-mtp-head) |
| Step timing | `WW_STEP_TIMING=1` (runtime-switchable) prints `step-timing steps=256 sessions= base_rows= draft_width= draft_ms= forward_ms= finish_ms=` for steps with ≥ 2 sessions only | `src/model.rs:307-414` |

Measured multi-session costs at 404k, the only multi-session splits on record:

- C1 → C6 critical path ([idle attribution](idle-attribution-2026-12-06.md); pre-r69, so absolute values are stale):

  | Part | C1 (ms) | C6 (ms) |
  |---|---:|---:|
  | Step | 26.77 | 80.03 |
  | Expert pass | 6.42 | 18.75 |
  | Attention / indexer | 3.32 | 12.75 |
  | Copies | 2.05 | 12.22 |
  | Host | 1.05 | 10.95 |
  | Hops | 3.10 | 3.80 |

- K9 against K7 at C6: −1.2 % at 404k, −3.3 % at 25k; +3.2 % at C1. Each extra drafted position costs ~0.64 ms at C6
  ([spec K by sessions](spec-k-by-sessions-2026-12-06.md)).
- Batch delta 0.1: C6 +0.9 % at 25k (499.1 → 503.8)
  ([batch-adaptive confidence](../../benchmarks/reports/batch-adaptive-confidence.md)).

## 2. Per-step cost model at ~50k *(est., to be replaced by §3's measurement)*

Anchors: C1 step 17.85 ms with ~5.66 verify rows (1 + 4.655 proposed). Expert pass ≈ distinct per layer × 40 layers ×
13.3 MB / 2 GPUs / 1.27 TB/s ≈ **0.21 ms per distinct expert per layer**. That gives 5.3 ms at 25.5 distinct, against
the 6.42 ms measured at C1 404k.

| Component (ms) | Scales with | C1 | C2 | C3 |
|---|---|---:|---:|---:|
| Verify rows per step | sessions × (1 + proposed); multi K = 7, gate 0.5 | 5.7 | ~9.5–11 | ~14–17 |
| Fixed: dense (one tile ≤ 48 rows), router/shared, residual, tail, peer TP, hops | flat | ~8.5 | ~8.5 | ~8.5 |
| Expert pass | distinct experts (≈ 20 / 32–38 / 45–55 per layer) | ~4.2 | ~6.7–8.0 | ~9.5–11.5 |
| Attention + indexer | per session (~1.2 at 50k) | ~1.2 | ~2.4 | ~3.6 |
| Drafter | 1.9 + ~1.06 per added session (C6 7.2) | ~1.9 | ~3.0 | ~4.0 |
| Copies + host on the critical path | ~1.5 per added session (404k pre-r69: +4.0; since cut by r69–r73) | ~2.0 | ~3.5 | ~5.0 |
| **Step** | | **~17.8** | **~24–25** | **~31–33** |
| Per client at C1's 4.27 tokens/step | | 239 | ~171–178 (72–74 %) | ~129–138 (54–58 %) |

- **The model reproduces the measured C3 rate without any acceptance loss.** That leaves two cases the existing data
  cannot separate:
  - (a) Multi steps keep ~4.2 tokens per session (code-heavy text, where K7/gate 0.5 costs little) and the step is
    ~31 ms.
  - (b) Multi steps lose ~15–25 % of tokens per session (as at 404k: 6.19 → 4.62), and the step is shorter (~24–27 ms).
  - §3 measures which.
- **The growth from C1 to C3 is ~13–15 ms *(est.)*:**

  | Part | Share of the growth |
  |---|---:|
  | Expert bytes | ~45 % |
  | Drafter | ~15 % |
  | Attention | ~17 % |
  | Host/copies | ~21 % |

- **Ceiling.** If only expert bytes grew (C3 at K9-like rows: ~55 distinct, +7.3 ms) and tokens per session stayed at
  4.27, C3 would run 4.27 / 25.2 ms = 169 tok/s = **~71 %** (~73 % at K7 rows). The 70 % bar is at the physical
  ceiling of the current expert path.

## 3. Measurement plan (next GPU session, ~3 h, production down)

All arms use `tools/app_build.py` (v2 defaults, ~40–65k prompts) with session B's identity references: C1
`f734cd21075a`, and the C2/C3 client hashes in `c2.jsonl`/`c3.jsonl`.

| Step | Boot | Runs | Gives | Minutes |
|---|---|---|---|---:|
| M1 | production.env + `WW_STEP_TIMING=1` | default set C1 (control, hash), C2, C3 at T = 0; planning set C3 at T = 1 | `step-timing` lines for multi steps (sessions, base_rows, draft_width, draft_ms, forward_ms, finish_ms); per-request `speculative` lines (solo vs multi rounds, proposed, accepted) → case (a) or (b) of §2; per-request rows for the §1.2 overlap split | 60 |
| M2 | nsys light: `benchmarks/results/agents/r79-20261208/nsys-light.yml`, `WW_NVTX=1` | 6 s steady C3, 6 s C2, 2.5 s C1 at ~50k (app fixture mid-turn) | `nsys_idle_ledger.py <sqlite> --layers --top 16 --json` per concurrency: critical-path kernels by family, copies, host, hops (the §2 rows, measured) | 45 |
| M3 | `WW_MOE_STATS=1` + `WW_CONFIDENCE_POLICY=none/none WW_CONFIDENCE_THRESHOLD=0 WW_CONFIDENCE_TRACE=1` (measurement-only boot, timing ignored) | default set C3 at T = 0, one pass | distinct experts per layer vs rows at 50k (replaces the 404k table); a C3 confidence trace for `confidence_replay.py` (multi-side policies, CPU) | 40 |
| CPU | — | §1.2 overlap split on M1's jsonl; prefill-overlap tok/s from step-timing timestamps | stall cost per prefill second | — |

Decision outputs of the session:

1. The step split at C2/C3 (expert / attention / drafter / host / idle).
2. Tokens per session per multi step against solo.
3. Decode-step slowdown while another session prefills.
4. The replayed gain of multi-side gate policies.

## 4. Candidate levers, ranked

Gains are per client at C3 on the app fixture *(est.)*. Identity risk is for T = 0 hashes.

| # | Lever | Mechanism | Expected | Identity risk | Effort | Screen before GPU A/B |
|---|---|---|---:|---|---|---|
| 1 | **Decode-priority prefill interleave** while ≥ 1 session decodes: slice another session's prompt chunk (e.g. 12,288 → 3–4k rows) with decode steps between slices, or a per-step prefill-row budget | §1.2: overlap costs ~1.1× its time share; clients 0/1 at C3 overlap 9–10 % | +3 to +8 % on overlapped clients; TTFT of the prefilling session up | medium: the chunk split can change the prefilling session's rows (prefill parity; the [prefix-grid](prefix-grid-2026-12-09.md) work shows which splits are provably the same) | 1.5–2 days | M1 overlap split; hash gate on the prefilling client |
| 2 | **Cross-home batched drafting:** one `propose_many` over sessions of both homes instead of serial per home | draft 1.9 → ~4.0 ms at C3; serial homes double the launches | +2 to +4 % | none (drafter changes speed only; greedy commits the target argmax) | 1–1.5 days | M1 `draft_ms` by sessions; M2 drafter span on the path |
| 3 | **Session-count-aware width and gate:** treat n ≤ N (2 or 3) as solo (K9, `fixed:0.4+survival:0.2`) via a `WW_SOLO_MAX_SESSIONS=N` (default 1) | rows are cheap at C2/C3: dense flat to 48 rows, experts sub-linear | 0 to +3 % (K9 at C6 was −1.2 %, at C1 +3.2 %; C3 between) | none (hashes equal across K7/K9 and gate arms) | 0.5 day | M3 trace replay (gate side exact); K side needs a GPU arm |
| 4 | **Host time per session on the critical path:** grouped `apply_span`, `res_acquire` per session, then [r4-6b](r4-6b-host-light-headsplit-2026-12-07.md) | ~47 µs per session per layer ≈ 1.9 ms per added session of engine-thread time; on the path only if host-bound | 0 to +4 % | none (issue order only) | 1–3 days | M2: host share of the C3 critical path; kill if < 1 ms |
| 5 | **Attention row grouping:** one `apply_span` and one index pass for all sessions | per-session loops inside `forward_group` | 0 to +2 % | low (kernel shapes; bit-exact tests exist for grouped attention) | 1–2 days | M2 attention family at C3 |
| 6 | **Batch-delta value** (`WW_CONFIDENCE_BATCH_DELTA`) | inert under `WW_CONFIDENCE_POLICY`; the multi side is `fixed:0.5+survival:0.2` | covered by #3 | none | 0 | M3 replay |
| — | **Expert-fetch dedup across sessions** | already done (`unique_experts`); the union is ~6 % sub-additive across sessions; the pass is at 84–93 % of peak; reloads are 0.6 % of selections | ~0 | — | — | not a lever; recorded so it is not re-proposed |

- **Combined *(est.)*:** +5 to +12 % at C3, i.e. ~60–64 % of C1 on fully overlapped requests. More on clients that
  overlap prefills.
- **Beyond these:** only fewer distinct experts per step (fewer wasted rows, or expert placement that halves cross-GPU
  reads) moves the ceiling. Neither has a design here.

## 5. Kill criteria

1. **M1/M2 show the expert pass ≥ 50 % of the C1 → C3 step growth**, and levers 2–5 together add < 3 ms → re-baseline
   the bar to **C3 ≥ 60 %** (the expert ceiling minus fixed per-session costs) and close the ledger item with the
   measured split.
2. **Per lever:** an A/B (two samples, A/B/A bracket, [two-sample rule](../../benchmarks/experiment-ledger.md)) that
   gains < +2 % per client at C3 on the default set, and is not positive on the planning set at T = 1 → drop.
   Any T = 0 hash change on a non-prefilling client → reject.
3. **Lever 1:** median TTFT of the prefilling session up > 30 % at C3, or any prefill hash change it cannot justify
   as a provably equal split → reject.
4. **Lever 3:** M3 replay < +1 % on the multi side → do not build the K side.
5. **Lever 4:** host < 1 ms of the C3 critical path in M2 → do not build.

## Sources

[App baseline (session B)](../../benchmarks/reports/app-baseline-20261209.md) and its raw rows
(`benchmarks/results/agents/app-baseline-20261209/app/{c1-1,c2,c3}.jsonl`),
[planning set (B2)](../../benchmarks/reports/app-planning-20261210.md), [BENCHMARKS.md](../../BENCHMARKS.md),
[idle attribution](idle-attribution-2026-12-06.md), [C6 host path](c6-host-path-2026-12-06.md),
[r73 roofline](kernel-roofline-r73-2026-12-07.md), [r4-10 stage 0](r4-10-stage0-2026-12-06.md),
[spec K by sessions](spec-k-by-sessions-2026-12-06.md), [confidence gate policy](confidence-gate-policy-2026-12-07.md),
[batch-adaptive confidence](../../benchmarks/reports/batch-adaptive-confidence.md),
[expert transfers](../../benchmarks/reports/expert-transfers.md),
[session-parallel attention](session-parallel-attention.md).
