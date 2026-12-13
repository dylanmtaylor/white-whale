<!-- status: promoted
conclusion: Session AA (2026-12-13, section 12): the protect re-test on the fixed image matches the essays prediction (pass 2 prime 3/3, waves 12/12 from RAM against 7/12 without) but fails the own-output gate again (hits 4 vs 5, disk fallbacks 11 vs 2; 37 stores kept out of RAM): not promoted. Correction (2026-12-13, section 11, CPU): WW_PREFIX_PROTECT_LAST failed in session X because a restore released the protection before the idle replay image was stored, not because supersession sees only chunk multiples (the engine supersedes per 64-token block; the essays replay reproduces all 270 essay restore tiers of the nine boots with that model). Fixed on fix/chain-store-supersede (a restore keeps the protection); predicted with protect: essays pass 2 3/3 from RAM (measured 0/6), C6 wave 1 6/0; GPU re-test pending (plan section 8.5). Session X (2026-12-13, section 10): WW_PREFIX_EVICT=chain promoted (white-whale:c7d35c8: first warm C6 wave 511.4 -> 542.9 tok/s mean, wave-1 restores 5/1 -> 6/0 from RAM, r82 digests unchanged, the 400k essays' pass 2 no worse than oldest); WW_PREFIX_PROTECT_LAST=1 not promoted (own-output images at six ~370k sessions fall back to disk 11 of 15, user turns +1.7 / +2.1 s; essays 0/6 from RAM, 3.9 s): the engine supersedes only chunk-multiple entries and a restore releases protection, so the section 9.7 fix is inert on the GPU; FCFS + chain not promoted (first warm wave -1.9 % passes, closed-loop user-turn median +0.6 / +0.7 s fails the brief's fallback check). Review fix C1 (section 9.7): under chain + WW_PREFIX_PROTECT_LAST an idle own-output or tool-replay image (RAM-only) supersedes its conversation's older entries and takes over their protection, so it is no longer evicted before every protected last_prefix; protect off: unchanged. Round 2 (section 9, CPU): an entry-level replay of session W reproduces every arm's RAM bytes, burst counters and wave-1 restore sources; FCFS + burst lost prompts 1-2's last_prefix to the last prompt's last_compute / last_prefix, whose asynchronous images land after the burst closed (LRU), and rr lost the prompts that finished a step early. Built WW_PREFIX_EVICT=chain (superseded entries first, shallowest first; then LRU; protected last checkpoints after both, WW_PREFIX_PROTECT_LAST): all six kept under both orders at 6 GiB; a larger RAM tier is not proposed (~1.3 GiB host headroom). GPU plan section 8 of the bracket plan. Session W (2026-12-13, section 8): B1 promoted (WW_PREFIX_SHARE_EXTENT=step in production on white-whale:f82531f: six cold 25.6k edits 3.46 / 3.54 -> 2.63 / 2.63 s, every hash = a cold WW_PREFIX_SHARE=0 reference); A measured, not promoted (FCFS + WW_PREFIX_EVICT=burst: prime first / mean / last 30.9 / 107.0 / 183.0 s with identical hashes, but the first warm C6 wave -3.9 % against rr, gate +-3 %; plain FCFS -9.2 %). Original conclusion: CPU design study of the two prompt-side gaps to vLLM. (A) Burst TTFT: vLLM's 49 / 159 / 269 s is first-come-first-served on a slower prefill; the same order here (arrival:short=32768, scaled from r82 V3a/V3b to the 2026-12-09 production rates) predicts 30.5 / 106.9 / 183.8 s for the six-client 404k prime (rr: 180.3 / 181.0 / 181.2). The decode-wave loss that blocked r81/r82 is not GPU sharing but the 6 GiB RAM prefix tier's LRU: staggered prompts store their whole checkpoint sets one after another, so the earliest prompts' last_prefix snapshots go to disk (3 of 6 predicted and measured for V3a). A burst-aware eviction (WW_PREFIX_EVICT=burst: inside one burst evict the shallowest position first) keeps rr's retained set, predicted to bring the first warm wave back within +-3 % of rr. Hybrids, shortest-remaining-first and decode priority do not beat plain FCFS on mean or last TTFT (decode work is conserved); the 768-token cold burst completes +4.4 % later under FCFS from small-batch decode (still 75–79 s ahead of vLLM). A per-request priority hint is worth a two-class field after A1, not before. (B) The six-edit fan-out: the shared extent can be any cold step end both prompts have, not only a chunk multiple; for the fixture that is last_prefix 25,600 (first differing token 25,603, checked with the pack tokenizer), a legacy checkpoint every request already stores, so no schedule or numerics change: modelled 3.44 -> ~2.5 s on session G's image (~2.8 -> ~2.2 s on today's production, baseline unmeasured since session L). The share window never fires under rr (the clock restarts every step the leader advances; a prefilling leader has no stream to back up); under arrival order a masked leader ages it and the followers lose the dedup, so the clock must count only steps the leader was offered a chunk. GPU plan burst-order-bracket.md.
link: ../../benchmarks/harness/plans/burst-order-bracket.md
-->
# Burst TTFT ordering and sub-chunk share extents (2026-12-13)

Design study for the two remaining prompt-side gaps to vLLM ([BENCHMARKS.md, "Where vLLM still wins"](../../BENCHMARKS.md#where-vllm-still-wins) §1–2). For whoever builds the
flags and runs the [bracket plan](../../benchmarks/harness/plans/burst-order-bracket.md).

CPU-only: code and raw data read, no cargo, no container, no GPU. Branch `design/burst-order` from `main` `3c154659`.
Every prediction below is an estimate from measured rates; the measured inputs are linked where they are used.

**Inputs**

| Source | Used for |
|---|---|
| [Final comparison raw data](../../benchmarks/results/agents/final-vllm-20261209/) (`N*`/`V*.prime.jsonl`, `N*`/`V*.jsonl`) | Per-client TTFT and completion of both engines: the prime, the C6 cold burst (wave 0), waves 1–2 |
| [r81](../../benchmarks/reports/r81-oom-fix-arrival-v2-20261208.md), [r82](../../benchmarks/reports/r82-prefill-kernels-20261208.md) and their raw `V3a`/`V3b`/`C3`/`X6` files | Arrival order v2/v3 per client, restore sources, pins |
| [Session D](../../benchmarks/reports/session-d-20261210.md) §3.1, [session F](../../benchmarks/reports/session-f-20261210.md) §C | Prefill-overlap cost, the decode-priority interleave measurement |
| [Head-parallel mixed report](../../benchmarks/reports/head-parallel-mixed-20261211.md), [ledger open items](../../benchmarks/experiment-ledger.md#open-items-2026-12-09) | Identity across concurrency |
| [Shared-prefix dedup note](shared-prefix-dedup-2026-12-10.md), [session G](../../benchmarks/reports/session-g-20261211.md) and its `S1/server.log.gz` | The share planner and the fan-out timeline |
| [Session L](../../benchmarks/reports/session-l-20261211.md) §3 | Narrow and wide prompt-step costs after `WW_COLD_RESIDENT_FIRST` |
| `src/prompt_order.rs`, `src/prefix_share.rs`, `src/prefix.rs` (`remember`, pins), `src/prefix_turn.rs`, `src/chat.rs` | What the scheduler, planner and RAM tier do today |

## 1. Summary

| Item | Finding | Recommendation | Predicted effect (estimate) |
|---|---|---|---|
| A1 order | vLLM is FCFS; FCFS on this engine's prefill beats vLLM's first, mean and last client | `WW_PROMPT_ORDER=arrival:short=32768`, `WW_PREFIX_PENDING_PIN=0`, made runtime-switchable | prime 30.5 / 106.9 / 183.8 s vs vLLM 49.1 / 159.1 / 269.1 |
| A1 wave guard | r81/r82's wave-1 loss is RAM-tier retention, not GPU sharing | `WW_PREFIX_EVICT=burst` (new, runtime) | first warm wave after a cold burst within ±3 % of rr |
| A1 burst completion | FCFS decodes finished clients at small batch: +4.4 % on the 768-token burst | accept; no hybrid or decode priority recovers it | C6 cold burst completes ~198 s vs rr 189 s, vLLM 273–277 s |
| A2 priority hint | Clients behind LiteLLM cannot send it | two-class field after A1 | only when batch and interactive prompts overlap |
| B1 share extents | Extents may be any common cold step end; the fixture's is `last_prefix` 25,600 | `WW_PREFIX_SHARE_ENDS=1` (new) | six edits 3.44 → ~2.5 s (session G image), ~2.8 → ~2.2 s (today) |
| B2 window | Never fires under rr; ages wrongly under arrival order | count only steps the leader was offered a chunk | fan-out behind a cold prompt keeps its dedup |

## 2. A1: the burst model

### 2.1 What is measured

Six cold 404k prompts sent together ([final comparison](../../benchmarks/results/agents/final-vllm-20261209/), medians of 3 runs; per-client values from `*.prime.jsonl`):

| Engine | First client s | Mean s | Last client s | Decode of the earlier finishers |
|---|---:|---:|---:|---|
| White Whale rr | 180.3 | 181.0 | 181.2 | all six together after the last prompt (153–160 tok/s per client) |
| vLLM | 49.1 | 159.1 | 269.1 | clients 1–5 at 6.3 tok/s while the next prompts prefill (128 tokens over 20 s) |

- vLLM serves the prompts one at a time: TTFTs 49.1, 92.9, 137.4, 180.9, 225.0, 269.1 s (V1). Its per-prompt slot is ~44 s.
- White Whale's rr total (181 s) is 1.49× faster. The ratio on first and mean is the ordering, not the prefill speed.

The arrival-order arms ran in r82 on the r81-era env (rr prime 204–206 s then). Per client (`r82-20261208/V3a.prime.jsonl`, `V3b`):

| Arm | Slots s (TTFT differences) | Last s | Mean s | Clients 1–5 decode during the burst |
|---|---|---:|---:|---|
| V3a (`arrival:short=32768`, pins off) | 34.4, 34.4, 34.4, 34.3, 34.9, 34.8 | 207.2 | 120.6 | 11.5–13.2 tok/s (128 tokens in ~10 s) |
| V3b (pins on) | 34.5, 34.7, 35.5, 34.7, 34.7, 34.4 | 208.5 | 121.7 | 11.9–13.0 tok/s |
| rr controls (CC, C1, C2, C3) | – | 203.9–204.8 | 203.7–204.6 | – |

- An FCFS slot is 1/6 of the rr total plus 0.6 %: one prompt at a time loses almost nothing in aggregate rate.
- The cold C6 burst after the prime (768-token outputs, `V3a.jsonl` wave 0) stretches more: slots 35.0, 35.6, 35.8, 36.7,
  37.1, 37.7 s, last TTFT 217.9 s against rr's 204.5 s (C3), completion 222.2 s against 212.8 s (+4.4 %).
- The slot growth there (0.6, 0.8, 1.7, 2.1, 2.7 s with 1–5 finished clients decoding) is the decode work of the finished
  clients. Their 768 tokens trickle out at ~4 tok/s, one decode round per ~1 s prompt step.

### 2.2 Why the first warm wave lost 5–16 % (r81, r82)

The decode-wave gate that failed was **wave 1 of the C6 phase**: identical re-sends of the cold C6 burst, which restore
each prompt's `last_prefix` snapshot. r82 counted the restore sources: rr 11 RAM / 1 disk over waves 1–2, V3a 9 / 3,
V3b 6 / 6. The wave's first tokens took 1.8–2.4 s (V3a) and 2.8–3.5 s (V3b) instead of 1.2 s.

The RAM tier explains the count exactly. Store sizes from r82 §5.3 (42 stores, 12.9 GB per prime): 1.83 KB per token.

| Store point of a 404k prompt (chunk 12,288) | Position | Size |
|---|---:|---:|
| pow2 × chunk | 12,288 / 24,576 / 49,152 / 98,304 / 196,608 | 22 / 45 / 90 / 180 / 360 MB |
| `last_compute` | 393,216 | 720 MB |
| `last_prefix` (what an identical re-send restores) | 403,968 | 739 MB |
| Total per prompt / six prompts | | 2.16 GB / 12.9 GB |

`WW_PREFIX_RAM_MIB=6144` (6.44 GB) and `PrefixCache::remember` evicts the oldest unpinned entry first.

| Order | Store order | Retained at the end of the burst | `last_prefix` on disk |
|---|---|---|---:|
| rr | by position, all six at each point | six `last_prefix` (4.43 GB) + 2.0 GB of the `last_compute` entries | 0 (measured: 1 of 12 restores) |
| FCFS, LRU | prompt by prompt, each prompt's seven stores together | prompts 6, 5, 4 complete (6.47 GB) | prompts 1–3: **3** (V3a measured 3) |
| FCFS, pins on | as above, plus `Compute` pins on the staggered sessions | pins crowd out finals (r82: 57 pins, 14 capped) | 6 (V3b measured 6) |

So the loss comes from which snapshots the LRU keeps, not from decode sharing the GPUs with prefill chunks. Wave 2 is flat
in every arm (532–533 against 537–549 tok/s) because wave 1 has re-stored everything. The essays' decode waves (271 / 287
against 295–308 tok/s in V3a) restore the primed contexts the same way. The essay prime itself has `max_tokens: 1`, so
no decode overlaps it.

**Lever: burst-aware eviction (`WW_PREFIX_EVICT=burst`).** Inside one burst, evict the lowest-position unpinned entry
first (oldest first on a tie). Entries from earlier bursts go first, oldest first, as today.

- A burst starts when a prompt begins prefilling while none is. It ends when none is prefilling, or after
  `WW_PREFIX_EVICT_BURST_S` (default 300 s), so a busy agent mix cannot freeze the order for hours.
- Under rr the stores already arrive in position order, so the victim sequence is today's (no change).
- Under FCFS the retained set becomes rr's: the six `last_prefix` entries stay, and wave 1 restores from the same sources.
- Pins (`set_share_pins`, pending pins) keep their meaning: the rule only orders the unpinned victims.
- Restored bytes are identical from RAM and disk, so the rule cannot change any output.

A larger RAM tier is the other fix. It costs host RAM against the 32 GB OS reserve; the rule costs nothing.

### 2.3 Predictions per ordering

Scaling: the FCFS ratios of r82 (TTFT_k over the rr control's last TTFT) applied to the final comparison's rr medians.
Prime rr reference: 204.3 s (CC, C1, C2, C3 last-TTFT mean) → 181.2 s. C6 burst: 204.5 s (C3) → 181.0 s.

**Prime, six cold 404k, 128-token outputs:**

| Ordering | First s | Mean s | Last s | Earlier finishers' decode | Basis |
|---|---:|---:|---:|---|---|
| rr (production) | 180.3 | 181.0 | 181.2 | together at the end | measured |
| FCFS (`arrival:short=32768`) | **30.5** | **106.9** | **183.8** | 12–13 tok/s during the burst | V3a/V3b ratios |
| Hybrid: FCFS for k = 1, then rr | 30.5 | ~157.6 | ~183 | | composed |
| Hybrid, k = 2 | 30.5 | ~137.3 | ~183 | | composed |
| Hybrid, k = 3 | 30.5 | ~122.0 | ~183 | | composed |
| Shortest remaining first | = FCFS | = FCFS | = FCFS | | equal prompts: the running one always has the least left |
| FCFS + decode priority (finished clients decode to completion before the next chunk) | 30.5 | ~107.9 | ~185.8 | each done in ~0.4 s at C1 | +0.4 s per earlier finisher |
| vLLM | 49.1 | 159.1 | 269.1 | 6.3 tok/s | measured |

**C6 cold burst after the prime, six cold 404k, 768-token outputs:**

| Ordering | First s | Mean s | Last s | Burst completion s | Basis |
|---|---:|---:|---:|---:|---|
| rr (production) | 180.1 | 180.8 | 181.0 | 189.4 | measured (N1) |
| FCFS | 31.0 | 111.1 | 192.9 | ~197.8 (+4.4 %) | V3a ratios |
| FCFS + decode priority | 31.0 | ~114.3 | ~197.5 | ~199.8 | +2.3 s per finisher (768 tokens at ~330 tok/s) |
| Hybrid, k = 2 | 31.0 | ~138.9 | ~185 | ~193 | composed |
| vLLM | 43.5 | 156.9 | 270.6 | 276.7 | measured (V1; V3 42.7 / 154.8 / 267.1 / 272.7) |

**First warm wave after the cold burst (C6 wave 1, tok/s):**

| Ordering | Wave 1 | Restore sources (waves 1–2) | Basis |
|---|---:|---|---|
| rr | 489.6–512.1 | 11 RAM / 1 disk | measured (N1–N3; r82 507–511) |
| FCFS, LRU | −5 % (483.8 in r82) | 9 / 3 | measured V3a, before async stores |
| FCFS + `WW_PREFIX_EVICT=burst` | = rr, within ±3 % | = rr's | retained-set argument (§2.2) |
| vLLM | 373.9–375.8 | – | measured |

Readings:

- **Plain FCFS is the best ordering.** It beats vLLM's first client by ~19 s and its mean by ~52 s (prime), and keeps the
  last client ~85 s ahead. Every hybrid has the same first client, a worse mean and the same last client.
- **Decode priority moves decode work, it does not remove it.** A finished client's tokens cost about the same per token
  in a mixed step as in a pure decode step, so serving them first delays every later prompt by that work. Session F's
  interleave (a finer version of the same idea) measured −0.5 % decode and +12 % TTFT. Not recommended.
- **The +4.4 % burst completion is inherent to FCFS.** The finished clients decode at batch 1–5 instead of 6, which costs
  more GPU time per token. No reordering removes it short of holding their decode until the burst ends, which would undo
  the TTFT gain. It stays inside the guard proposed below (+5 %) and 75–79 s ahead of vLLM's completion.
- **Shortest-remaining-first** only differs from FCFS for mixed sizes. `short=32768` already serves short prompts first,
  bounded by `burst=2`, and r82 fixed the agent-turn tail with that threshold (worst short turn 9.9 s, rr 9.9–10.2 s).

**Recommended:** `WW_PROMPT_ORDER=arrival:short=32768` with `WW_PREFIX_PENDING_PIN=0` and `WW_PREFIX_EVICT=burst`.

| Metric (prime) | Recommended (estimate) | rr | vLLM |
|---|---:|---:|---:|
| First client | 30.5 s | 180.3 s | 49.1 s |
| Mean | 106.9 s | 181.0 s | 159.1 s |
| Last client | 183.8 s | 181.2 s | 269.1 s |
| First warm wave after a cold burst | rr ±3 % (489.6–512.1 tok/s) | 489.6–512.1 | 373.9–375.8 |

### 2.4 Identity

Changing the order changes which prompt chunk shares a step with which decoders, and which decoders batch together.

| Path | Why the text does not change | Evidence |
|---|---|---|
| Prompt chunks beside decoders | `WW_HEAD_PARALLEL_MIXED=1` (production since 2026-12-11) keeps the head-parallel split in mixed steps | [Report](../../benchmarks/reports/head-parallel-mixed-20261211.md): fresh planning C3 = solo per client 12/12; fresh prompts during a 6-client wave = solo 12/12 |
| Chunks the split does not take (≤ 128 rows, several spans, replay window) | Take the gathered path the same way solo and concurrent | [Ledger](../../benchmarks/experiment-ledger.md#open-items-2026-12-09), identity line |
| Decode batch composition (C1 beside a chunk vs C6 at the end) | Greedy commits the target's argmax per row | r81 BX1/BXNP, r82 V3a/V3b: prime 6/6, C6 18/18, C1 3/3, 25k 2/2, 100k needle = rr references |
| Shared prefixes | Followers restore at keyed step ends; any leader gives the same snapshot | [Share note §4](shared-prefix-dedup-2026-12-10.md#4-the-identity-argument) |
| `WW_PREFIX_EVICT` | Changes RAM vs disk, not the bytes restored | `PrefixCache` stores the same snapshot in both tiers |

Gate: every per-client greedy hash under every ordering equals the rr reference; any difference is a defect. T = 1 texts
are outside the gate, as for every promotion.

### 2.5 Flags

| Flag | Today | Proposed |
|---|---|---|
| `WW_PROMPT_ORDER` | boot-only (`prompt_order::configured`, `OnceLock`) | runtime-switchable through `/admin/flags`, any time. The scheduler reads the override once per step; a change resets `streak` and `short_run`. Same grammar, no new component (no hybrid or SRPT mode: §2.3) |
| `WW_HEAD_PARALLEL_MIXED`, `WW_PREFIX_PENDING_PIN` | defaults follow the boot order | keep their boot values on a runtime flip. Refuse the flip (409) when either is unset at boot, so a flip never changes their meaning. Production sets `MIXED=1`; add `WW_PREFIX_PENDING_PIN=0` explicitly |
| `WW_PREFIX_EVICT` | – | new, `lru` (default) or `burst`; runtime, any time (read at each eviction) |
| `WW_PREFIX_EVICT_BURST_S` | – | new, default 300, 10–3600; the longest a burst holds the position order |
| `/metrics` | `prompt_order` counters | add `prefix_tier.evict` (`burst` victims by class: earlier burst, current burst) |

### 2.6 Kill rule (A1)

- **Stop:** any per-client greedy hash differs from the rr reference.
- **Mechanism:** with `burst`, wave 1's disk restores must be ≤ the rr controls'. If they are and wave 1 is still outside
  ±3 % of the control mean, the retention explanation is wrong: stop and re-diagnose, do not tune.
- **Promote** when, on both samples: mean prime TTFT ≤ −35 % against rr; prime last client ≤ +2 %; C6 burst completion
  ≤ +5 %; wave 1 within ±3 % of the control mean; agents-probe worst short turn ≤ 1.3 × rr's max; the cold 401k of the
  agents probe not slower.
- **Reject** on any other regression outside the band. If only `WW_PREFIX_EVICT=burst` passes (rr unchanged, FCFS still
  fails elsewhere), keep the eviction default-off and record it.

## 3. A2: a per-request priority hint

| Question | Answer |
|---|---|
| Who could send it? | Direct-API harnesses and batch jobs (the PR-review cron). Claude Code, omp and Codex go through LiteLLM's routes and send no such field |
| What would it change? | The order key becomes (class, arrival): an interactive prompt passes queued batch prompts; batch prompts age back into arrival order after a bound |
| Value under rr | None: every prompt runs each step |
| Value under FCFS | A 404k interactive prompt behind a 404k batch prompt waits ~30 s less |
| Cost | Parse a `priority` field (vLLM-compatible: lower runs first; also an `x-ww-priority: batch` header) on the three wires, one key in `Candidate` |

Worth exposing as a two-class hint once A1 is promoted, not before. Without FCFS it has nothing to reorder.

## 4. B1: sub-chunk share extents

### 4.1 Where the 3.4 s goes

Session G S1 log (`session-g-20261211/S1/server.log.gz`), six cold 25,625-token edits, wave 0:

| Interval | Time | What runs |
|---|---:|---|
| Arrival → restores | 2.07 s | leader `[0, 12288)`, `[12288, 24576)`; five followers wait |
| Restores → leader done | 1.14 s | five RAM restores at 24,576 (~1 ms each), then six steps `[24576, 25600)` (~0.18 s each) |
| Leader done → last follower done | 0.22 s | six final blocks `[25600, 25625)`, ~43 ms each |
| Total (client: slowest first token) | 3.44–3.47 s | |

The followers' cost is the five redundant `[24576, 25600)` steps (~0.9 s), not the restore.

### 4.2 Can an extent end below the chunk multiple with identity?

A restore is identical to cold only at a step end of the follower's own cold schedule
([prefix-grid note §4](prefix-grid-2026-12-09.md), [turn-steps note](turn-ttft-sub-grid-2026-12-11.md)). Two consequences:

- An extent derived from *which other prompts are running* cannot become a step end: the follower's cold schedule would
  then depend on concurrency, and its text with it.
- An extent that is **already a step end of both prompts' cold schedules** needs no change at all. Those points are the
  chunk multiples, `last_compute`, the turn clips (`prefix_turn::clips_with`, prefix-stable) and `last_prefix`.

The edit prompts render as `<｜System｜>` + the reasoning-effort line + `<｜User｜>` + module + instruction +
`<｜Assistant｜><think>` (`chat.rs`). Tokenized with the pack's tokenizer (`tokenizers` 0.22.2): all six are 25,625 tokens
long, and the first differing token is at 25,603 (the start-function number). So the keys at 25,600 are equal, and 25,600
is every prompt's `last_prefix`: a step end of every cold run and a snapshot every request already stores.

**Design (`WW_PREFIX_SHARE_ENDS=0|1`, idle-only runtime like `WW_PREFIX_SHARE`):**

1. At admission, `Member` also keeps the tier keys at the prompt's step ends above its last chunk multiple:
   `last_prefix` and the turn clips (one more point of the SHA chain each).
2. The shared extent of F and L is the largest X in both step-end sets with equal keys, and with equal step-end sets
   below X. That second condition holds when both prompts have the same `last_compute` (the clip scan starts there).
   Otherwise X falls back to the common chunk multiple, as today.
3. X = `last_prefix` or `last_compute`: already a store point of L, nothing is inserted. X = a turn clip: inserted as a
   RAM-only share point (`insert_extents`, `POINTS_MAX` 4, superseded rule unchanged).
4. `highest_published` and the `pos.is_multiple_of(chunk)` test take the step-end set instead of chunk multiples only.
   `share_valid` keeps its expert-path filter. A restore at `last_prefix` is a legacy restore with the DSpark sidecar
   read, exactly like an identical re-send.

With it, the fixture runs: the leader's three steps (the last `[24576, 25600)` alone), then one step with five restores at
25,600 and six 25-row final blocks.

**Real fan-outs:** prompts of unequal length have different `last_prefix` positions, so only shared turn clips (and chunk
multiples) apply. A clip at the start of the final user message would cover "shared context, distinct instruction" fan-outs.
It changes cold numerics for every prompt that gets one and adds a narrow step (~0.12 s since session L). Not proposed until a
real sub-agent trace shows siblings sharing more than ~1k rows past the last chunk multiple.

### 4.3 Cost and expected gain

| Item | Value |
|---|---|
| Extra stores per leader | 0 for `last_prefix` / `last_compute` extents; ≤ 4 RAM-only for clip extents |
| Size | 1.83 KB per token: 47 MB at 25,600; ~370 MB at 200k; ~740 MB at 404k |
| Pins | the highest published point per waiting follower (as today), capped at half the RAM tier |
| Followers' extra wait | one leader step `[24576, 25600)`: ~0.18 s (session G), ~0.12 s after session L |

| Six cold 25.6k edits, slowest first token | Today | `WW_PREFIX_SHARE_ENDS=1` (estimate) |
|---|---:|---:|
| Session G image (`79e7cbe`) | 3.44–3.47 s (measured) | 2.07 + 0.18 + ~0.26 ≈ **2.5 s** |
| Production after session L | ~2.8 s (not measured since L: wide steps −14 %, narrow 266 → 123 ms) | ~1.78 + 0.12 + ~0.26 ≈ **2.2 s** |
| vLLM | 2.7 s (final comparison), 3.12 s ([2026-12-11 reference](../../benchmarks/reports/vllm-planning-reference-20261211.md)) | |

### 4.4 Kill rule (B1)

- **Stop:** any request hash on an S boot differs from the L boots, or L1 ≠ L2.
- **Not firing:** no `prefix share restore tokens=25600` line (five per S wave 0 expected), or `fallbacks` > 0: stop and
  check the key at 25,600 before any timing reading.
- **Promote** when the slowest wave-0 first token is ≥ 0.3 s lower on both S boots than on both L boots, and wave 1, C1
  and the 404k shared fan-out stay within ±8 %.

## 5. B2: the share window with a slow leader

What the code does (`prefix_share::plan`):

- The window is the time since the planner last saw the leader's position move, checked once per step.
- Under rr a prefilling leader runs a chunk every step, so its position moves every step and the clock restarts. No
  window value fires, however long the steps are (six 404k chunks: ~6 s per step).
- A prefilling leader has no output, so a slow-reading client cannot back it up. A leader that leaves the step (suspended,
  not ready, cancelled) releases its followers at once, without the window.
- The planned `WINDOW_MS=500` arm with a slow-reading leader ([shared-prefix plan](../../benchmarks/harness/plans/shared-prefix-bracket.md), follow-ups) therefore cannot exercise anything. Drop it.

Where the window does fire: **arrival order**. A leader masked by an earlier arrival does not move, so after 2 s its
followers fall back (`done`), become prompt-order candidates and recompute the shared prefix after the leader.

- For six 25.6k edits behind one cold 404k prompt, that is ~5 × 2 s of redundant prefill (estimate).
- **Fix (required before A1 ships with `WW_PREFIX_SHARE=1`, which production runs):** advance the stall clock only in
  steps where the prompt order offered the leader a chunk. A masked step restarts it, like a moved position.
- Under rr nothing changes (the leader is never masked). CPU test: a masked leader for 10 windows, followers still
  waiting; the leader runs, followers restore at the extent.

## 6. Open

- Build on a feature branch: runtime `WW_PROMPT_ORDER`, `WW_PREFIX_EVICT`, `WW_PREFIX_SHARE_ENDS`, the masked-step window
  rule; CPU tests for each (eviction order under both orders, extents at `last_prefix` and clips, masked windows).
- GPU: [burst-order-bracket.md](../../benchmarks/harness/plans/burst-order-bracket.md).
- Not covered: bursts of unequal prompt sizes (the short bypass decides those), and the interaction with
  `WW_IDLE_OWN_OUTPUT` replays (they run only when idle, so never inside a burst).

## 7. Built (2026-12-13, branch `feature/burst-order`)

Appended after the build; §1–6 are unchanged. CPU: `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` 741 passed (16 new tests), Python suite 348 OK. GPU: not run ([plan](../../benchmarks/harness/plans/burst-order-bracket.md)).

**Names as built** (two differ from §2.5 / §4.2):

| Proposed | Built | Values (default first) | Runtime |
|---|---|---|---|
| `WW_PREFIX_EVICT=lru\|burst` | `WW_PREFIX_EVICT` | `oldest`, `burst` | any time (read at every eviction) |
| `WW_PREFIX_EVICT_BURST_S` | same | 300, 10–3600 | any time (read at every burst tick) |
| `WW_PREFIX_SHARE_ENDS=0\|1` | `WW_PREFIX_SHARE_EXTENT` | `chunk`, `step` | any time (step-end keys taken at admission under `step`; the planner reads it per step) |
| `WW_PROMPT_ORDER` runtime | same grammar | `rr`, `arrival[...]` | any time, refused in two cases (below) |
| masked-step window | no flag | – | always on; a no-op under rr |

**A1, burst-aware eviction** (`src/prefix_evict.rs`, `PrefixCache::remember`):

- *Burst*: opens at the admission of a foreground prompt while none is open (warm-up and idle replays excluded); closes
  at the end of the first scheduler step after which no prompt is left prefilling; after `WW_PREFIX_EVICT_BURST_S` it
  closes and the next one opens at once if prompts still prefill.
- *Membership*: an entry belongs to the burst open when it was stored at its store point, restored or read (RAM or
  disk) at its position. Own-output images carry no position and count as earlier.
- *Shallowest*: the smallest prompt position of the snapshot (a DSpark sidecar carries its target's position).
- *Order under `burst`*: unpinned entries not of the open burst first, oldest first; then the open burst's
  shallowest, oldest first on equal positions. A new durable entry (disk copy or just-restored bytes) shallower than
  the burst's shallowest evictable entry stays out of RAM (`kept_out`); RAM-only entries (share points) are always
  inserted. Without an open burst `burst` is the LRU.
- CPU model of the r82 prime (scaled 1/64: 42 stores of 2 x the tier): `oldest` + FCFS keeps `last_prefix` of prompts
  4–6 only (the measured V3a pattern); `burst` + FCFS keeps all six and the same positions rr keeps (2 x 6,144 +
  6 x 6,312 scaled); `burst` + rr equals `oldest` + rr after every store.
- `/metrics` `prefix_evict` (when the flag is set): victims by class and by position, `kept_out`, and the last 8 bursts
  with `restores_ram` / `restores_disk` / `restore_misses` (the first warm wave is one burst).

**A1, runtime `WW_PROMPT_ORDER`.** Why it was boot-only: `prompt_order::configured` is a `OnceLock`, the `Scheduler`
was built once in `Model::open`, and the defaults of `WW_HEAD_PARALLEL_MIXED` and `WW_PREFIX_PENDING_PIN` follow the
boot order. Built: the value is an interned text cell; `Model::step_batch` calls `Scheduler::sync(current())` once per
step before the selection. Semantics:

- A flip applies from the next step boundary to every prompt still prefilling (admitted before or after it): the order
  is a per-step choice over `Session::arrival`, which every admission gets whatever the order, so there is no
  per-prompt state to migrate. The task's "prompts admitted after the flip" is the subset that matters for a bracket
  arm; nothing restricts earlier ones.
- A flip resets the `arrival:N` streak and the short-burst count (the new order starts as at boot).
- Mid-burst flips are allowed: outputs do not depend on the order (the r81/r82 gate; CPU test: rr→arrival and
  arrival→rr at step 10 of a burst give the rr outputs).
- Refused (400, `condition_refusal`) when the order differs from the boot's while `WW_HEAD_PARALLEL_MIXED` is unset
  in the merged view or `WW_PREFIX_PENDING_PIN` was unset at boot (their defaults follow the boot order), and for a
  `short=` order beside `WW_PROMPT_LANES=2`. §2.5 said 409; the audit path answers 400.

**B1, common-step-end rule** (`prefix_share::shared_extent`, `share_valid_at`). With `step`, the shared extent of F and
L is the largest X such that (1) F and L have the same last full chunk and equal keys at every chunk multiple up to it,
(2) X is a cold step end of both above it (a turn clip or `last_prefix`) with equal keys, and (3) their step ends
between the last full chunk and X are equal (compared in order, position and key). F restores at X only if X is
`last_prefix` or a turn clip that keeps the cold expert path. Proof for the six edits: every prompt is 25,625 tokens,
so `checkpoints` = 12,288 / 24,576 / 25,600 and the cold steps are [0, 12,288), [12,288, 24,576), [24,576, 25,600),
[25,600, 25,625) for all six, with no clips (single-turn). The first differing token is 25,603, so the keys at
12,288, 24,576 and 25,600 are equal. The steps below 25,600 have the same rows, horizons and tokens in both prompts, so
L's state (and DSpark window) at 25,600 is F's cold state there, and 25,600 is F's own `last_prefix` checkpoint, which L
already stores: no new store and no schedule change. CPU simulation: followers restore at 25,600 (5 restores), prefill
25 rows each instead of 1,049, all first tokens in the leader's step, state, window and first token equal to cold; a
fixture diverging at 25,560 falls back to 24,576.

**B2, window ageing.** `Member::masked` records that the prompt order passed over a prefilling candidate in the last
step; in the next plan a leader with that flag restarts its followers' clock like a moved position
(`prefix_share.window_masked_restarts`). The clock therefore counts only steps in which the leader was offered a chunk
(the plan sees the mask one step late, so the first offered step restarts it once more). CPU test: a masked leader for
ten 500 ms windows keeps both followers waiting; when it runs they restore at the extent, no fallback; the same stall
without the mask still falls back.

## 8. Measured (2026-12-13, session W)

Appended after the GPU session; §1–7 are unchanged. Record: [session W](../../benchmarks/reports/session-w-20261213.md)
(image `white-whale:f82531f`, `main` `f82531fd`).

| Item | Prediction | Measured | Verdict |
|---|---|---|---|
| B1, six cold 25.6k edits, slowest first token | ~2.2 s (chunk ~2.8 s) | step 2.63 / 2.63 s, chunk 3.46 / 3.54 s | **promoted** (`WW_PREFIX_SHARE_EXTENT=step`) |
| B1 identity | restored = cold | 24 / 24 requests = a cold `WW_PREFIX_SHARE=0` reference; 5 step-end restores per arm, fallbacks 0 | pass |
| B1, 404k shared fan-out | flat | 37.2 s (step) vs 37.0 s (chunk); session G 36.6 s | pass |
| A1, prime first / mean / last, FCFS + `burst` | 30.5 / 106.9 / 183.8 s | 30.9 / 107.0 / 183.0 s (rr 180.0 / 180.7 / 180.9) | as predicted |
| A1, first warm C6 wave | rr ± 3 % | FCFS + `burst` −3.9 % (2 of 6 `last_prefix` from disk); FCFS + `oldest` −9.2 % (3 of 6); rr itself 1–2 of 6 | **fail**: not promoted |
| A1, C6 cold burst completion | +4.4 % | +1.6 % | pass |
| A1, identity | equal to rr | prime and C6 waves 0–2 = the r82 digests in all six boots | pass |
| Agents probe, worst short turn | ≤ 1.3 × rr | 1.34 × (median 2.5 s against 5.6–7.8 s) | fail |
| B2, masked leader | followers keep the dedup | `window_masked_restarts` 4, fallbacks 0 | pass |

What the counters say about §2.2's retention argument:

- It explains most of the loss: plain FCFS loses exactly the predicted 3 snapshots, `burst` keeps one more.
- It does not explain all of it. The six deepest snapshots should fit under shallowest-first, yet at least one `last_prefix`
  is missing at the start of wave 1. In wave 1, a new burst, every wave-0 entry is "earlier" and goes oldest first, so a
  disk restore can push out the next prompt's snapshot. rr loses 1–2 of 6 to the same 6 GiB tier.
- Next: record the RAM tier's positions at each burst's end, then try earlier-burst victims by depth or a larger
  `WW_PREFIX_RAM_MIB` (ledger open items).

## 9. Round 2: what the RAM tier held, and the `chain` rule (2026-12-13, CPU)

Appended after session W; §1–8 are unchanged. CPU only (no GPU, no container), branch `feature/burst-evict-r2` from
`main` `21b87d5d`. GPU plan: [burst-order-bracket.md §8](../../benchmarks/harness/plans/burst-order-bracket.md#8-round-2-chain-eviction-plan-2026-12-13).

### 9.1 Method: an entry-level replay of session W

The engine logs no per-store line, but the store order follows from the logs, and every replayed counter can be
checked against `/metrics`. Tool: [`prefix_tier_replay.py`](../../benchmarks/harness/analysis/prefix_tier_replay.py)
(test: `tests/test_prefix_tier_replay.py`).

| Input | Use |
|---|---|
| `runs/server.log.gz` | Prefill completion order and seconds of the prime and C6 wave 0; wave-1 restore order and tier |
| `prefix.ls` (disk tier listing) | Snapshot sizes; RAM bytes = file − 72-byte header |
| `runs/metrics-{prime,c6}-after.json` | `prefix_tier.ram_bytes`, `prefix_evict.bursts[]`: the check |
| `checkpoints()` (src/model.rs), chunk 12,288 | Store points 12,288 / 24,576 / 49,152 / 98,304 / 196,608 / 393,216 (`last_compute`) / `last_prefix` |

- **Sizes:** 27.2 / 49.2 / 93.2 / 181.2 / 357.1 / 709.1 / 728.3–728.6 MB, plus a 0.39 MB DSpark sidecar each: 2.145 GB per
  404k prompt.
- **Order:** arrival order stores prompt by prompt in completion order. Round robin stores by chunk step; a prompt
  that finished its prefill more than 1.5 s before the others is one step ahead (C1: 404,155, 4.0 s early; C2:
  404,155 and 404,160, 2.4–2.9 s early).
- **Late landings:** `/metrics` counts 84 stores per wave (6 prompts × 7 checkpoints × target and sidecar), but only
  80 inside the wave's burst (82 in X1's C6 wave). The burst closes after the final prefill step; the asynchronous
  images of the last prompt's `last_compute` and `last_prefix` land in a later decode step, with no burst open.
- **Check:** with these inputs the replay equals the measurement in all six arms: RAM bytes after the prime and after
  C6 to the byte, every counter of bursts 1–5 (stores, victims by class, restores from RAM / disk), and the prompt and
  tier of every wave-1 restore.

### 9.2 What was evicted, by what, and why

The prime ends the same way per arm (same rule, same order); the table is C6 wave 0, which wave 1 re-sends.

| Arm | Order / rule | `last_prefix` gone at the end of wave 0 | Evicted by | Rule step | Wave-1 RAM / disk (replay = measured) |
|---|---|---|---|---|---:|
| C1 | rr / `oldest` | 404,155 | 404,156's `last_prefix` store | LRU: 404,155 stored its `last_prefix` in the step the other five stored `last_compute`, so it was older than five `last_compute` | 5 / 1 |
| C2 | rr / `oldest` | 404,155, 404,160 | 404,156's and 404,165's `last_prefix` stores | LRU, the same: both finished a step early | 4 / 2 |
| X1a | FCFS / `oldest` | 404,170, 404,156, 404,155 (prompts 1–3) | prompts 4–6's `last_compute` stores | LRU: each prompt's 2.15 GB set pushes out the oldest | 3 / 3 |
| X1b | FCFS / `oldest` | 404,151, 404,155, 404,165 (prompts 1–3) | the same | the same | 3 / 3 |
| X2a | FCFS / `burst` | 404,155, 404,160 (prompts 1–2) | the last prompt's `last_compute` (709 MB) and `last_prefix` (729 MB), landing after the burst closed | no open burst, so `burst` is the LRU: the oldest entries are prompts 1–2's `last_prefix` | 4 / 2 |
| X2b | FCFS / `burst` | 404,165, 404,160 (prompts 1–2) | the same | the same | 4 / 2 |

What the RAM tier held at the end of wave 0 (targets; sidecars omitted):

| Arm | Entries | Bytes |
|---|---|---:|
| C1 | 5 `last_prefix`, 3 `last_compute` | 5.77 GB |
| X1a | the full checkpoint sets of prompts 4–6 (minus prompt 4's 12,288) | 6.42 GB |
| X2a | 4 `last_prefix` (prompts 3–6), 4 `last_compute`, the last prompt's 49,152–196,608 | 6.39 GB |

Answers to session W's open questions:

- **The "unexplained" first wave-1 disk restore** is not a wave-1 effect. Both missing snapshots were gone before
  wave 1 began, pushed out by the two late landings. Wave 1's 4 earlier-class victims (X2a/X2b burst 5) are the two
  disk restores inserting their bytes; they evict non-final entries, no third `last_prefix`.
- **The rule recovered only part of the loss** because the shallowest-first order holds only while a burst is open.
  The two largest stores of a wave land just after it closes.
- **rr's own misses** are the prompts that finished one step early (`oldest`, not the order).

### 9.3 Accounting: what fits in the 6 GiB tier

| Quantity | Size | Share of 6,442 MB |
|---|---:|---:|
| One prompt's checkpoint set (7 targets + 7 sidecars) | 2,148 MB | 33 % |
| Six sets (what FCFS stores per wave) | 12.9 GB | 200 % |
| What wave 1 restores: six `last_prefix` + sidecars | 4,374 MB | 68 % |
| Room left beside them | 2,068 MB | 32 %: two `last_compute` (1,418 MB) fit, a third does not |

The rules of session W only keep all six with the whole sets resident. Replay at larger tiers, `last_prefix` lost at
the end of wave 0:

| `WW_PREFIX_RAM_MIB` | FCFS + `oldest` | FCFS + `burst` | rr + `oldest` (C1 / C2) |
|---:|---:|---:|---:|
| 6,144 | 3 | 2 | 1 / 2 |
| 8,192 | 2 | 1 | 0 / 0 |
| 10,240 | 1 | 1 | 0 / 0 |
| 12,288 | 0 | 0 | 0 / 0 |

### 9.4 Candidates

Each rule replayed on each arm's schedule (`last_prefix` lost at the end of wave 0 / wave-1 disk restores):

| Rule | rr (C1, C2) | FCFS (X1a/b, X2a/b schedules) | Note |
|---|---|---|---|
| `oldest` | 1–2 / 1–2 | 3 / 3–4 | session W |
| `burst` | 1–2 / 1–2 | 1–2 / 2–3 | session W; late landings are LRU, and wave 1 (a new burst) evicts earlier entries oldest first |
| Earlier bursts by depth too (ledger candidate, `--rule depth`; not built) | 0 / 0 | 0 / 0 | keeps stale deep snapshots: below |
| **`chain`** | **0 / 0** | **0 / 0** | built (§9.5) |
| `chain` + `WW_PREFIX_PROTECT_LAST=1` | 0 / 0 | 0 / 0 | built; bounds over-subscribed waves |

Two synthetic scenarios (`prefix_tier_replay.py --scenarios`; same sizes, 100k sizes scaled from the 393,216 file):

- **Why not depth for earlier bursts:** it ranks the entries of all closed bursts by size, not by age. Six 404k
  sessions and their warm wave, then six 100k sessions (burst B) and theirs, then two new 404k prompts (burst C):
  depth evicts B's six 100k `last_prefix` (the newest) and keeps four idle 404k ones, so B's next turns restore 6 of
  6 from disk. `chain` evicts the idle 404k ones first (oldest finals): 0 of 6.
- **Over-subscription:** n cold 404k prompts in arrival order, room for eight `last_prefix`, then the warm wave in 22
  orders (in order, reversed, 20 random). Without protection a disk restore evicts the oldest final, which can be
  the next prompt's snapshot; with protection the restored bytes stay out instead.

| n | Lost at the end of the wave | Wave-1 disk restores, mean / max: `chain` | `chain` + protect | depth | `burst` |
|---:|---:|---:|---:|---:|---:|
| 9 | 1 (`chain`) | 3.14 / 9 | **1.00 / 1** | 2.68 / 5 | 4.59 / 9 |
| 10 | 2 (`chain`) | 4.91 / 10 | **2.00 / 2** | 4.64 / 7 | 6.18 / 10 |

### 9.5 Built: `WW_PREFIX_EVICT=chain` and `WW_PREFIX_PROTECT_LAST`

Both runtime (`/admin/flags`), read at every store and eviction; defaults unchanged (`oldest`, protection off).
Reference: [CONFIGURATION.md](../../CONFIGURATION.md), `src/prefix_evict.rs`, `PrefixCache::chain_store` /
`chain_victim` in `src/prefix.rs`.

| Class (victim order) | Members | Order within |
|---|---|---|
| 1. Superseded | entries whose prefix has a deeper durable store: at each durable store at P, the same tokens' keys at every tagged position below P (targets and sidecars, in RAM, in flight or keyed) | shallowest first, oldest on ties |
| 2. Final | every other unprotected entry (own-output images, share points, consumed snapshots) | oldest first |
| 3. Protected | each prompt's last durable store (target and sidecar) until a restore reads it, a deeper store supersedes it, or 64 newer protected keys exist | oldest first |

- **Kept out:** a durable newcomer stays out of RAM when it is itself superseded (victim in class 2 or 3), or when the
  victim is protected and the newcomer is not. An awaited share extent is always inserted (review M1).
- **Untouched:** pins (pending, share) are never victims; RAM-only stores are always inserted. Share points and
  own-output KV snapshots never supersede and are never protected. Idle own-output and tool-replay images do both when
  `WW_PREFIX_PROTECT_LAST=1` (§9.7, review C1); with protection off they are class 2 like the others. No burst state
  is used.
- **Cost:** one extra pass over the prompt's token keys per durable store (the same SHA chain `keys_at` computes for
  the store key), only under `chain`.
- **Shared prefixes:** a checkpoint several prompts pass through (a common system prompt, a fan-out's chunk
  multiples) is superseded as soon as one of them stores deeper. A later prompt that shares only that prefix finds it
  on disk more often than under the LRU (not measured; share followers restore through pins, which are unaffected).
- **`/metrics` `prefix_evict`:** `protect_last`, `victims_superseded`, `victims_final`, `victims_protected` (and per
  burst).
- **Tests** (CPU, `src/prefix.rs`): the session W replay at the 1/64 scale of the existing prime tests reproduces
  `oldest` (prompts 1–3 lost), `burst` (prompts 1–2 lost; wave 1 in X2a's order RAM, RAM, disk, RAM, RAM, disk) and rr
  with one or two early prompts; `chain` with and without protection keeps all six under arrival order and both rr
  variants. Lockstep rr: `chain` ends with `oldest`'s RAM set. Protection: 9 → 1 wave-1 disk restores at nine
  prompts. Pins, share points, own-output images and awaited extents are unaffected.

### 9.6 RAM tier size

Raising `WW_PREFIX_RAM_MIB` to 8–12 GiB is **not proposed**: the host has no 4 GiB to give.

- Session W recorded no host `free` or RSS. Inputs instead: the [requirements budget](../requirements.md#memory-and-storage-budget)
  and a sample of today's idle production (2026-12-12, both RAM tiers empty).

| Item | GiB |
|---|---:|
| Host `MemTotal` | 246.8 |
| OS reserve (32 GB rule) | −32 |
| Allowed for the engine and the page cache | 214.8 |
| Engine cgroup at idle (pinned cold experts, process), measured | 63.5 |
| Live-KV RAM tier + prefix RAM tier at six sessions, full | 48 + 6 |
| Other host processes (desktop, agents), measured | ~3 |
| Engram page cache (requirements: ~100 GB) | ~93 |
| Sum at six sessions with both tiers full | ~213.5 |
| Headroom | **~1.3** (< 4 GiB) |

- The requirements budget gives the same answer: ~236 GB (~220 GiB) against 214.8 GiB allowed.
- `chain` makes the larger tier unnecessary for this fixture: 6 GiB holds the six `last_prefix` with 2 GB to spare.

### 9.7 Review fix C1: idle replay images take over the protection (2026-12-13, CPU)

[Review](burst-evict-r2-2026-12-13-review.md) C1 (high): idle own-output and idle tool-replay images are RAM-only
(`Model::store_replay`, `src/model.rs`), so §9.5 left them in class 2. Production runs `WW_IDLE_OWN_OUTPUT=1`, and
that image is the snapshot the next turn restores (no disk copy). With protection on, pressure evicted every such image
before any protected `last_prefix`, the reverse of `oldest`.

**Fixed** (branch `review/burst-evict-r2-fixes`):

| Store | `chain`, protect off | `chain` + protect |
|---|---|---|
| Durable checkpoint | supersedes; not protected | supersedes; protected |
| Idle replay image (RAM-only) | as before: class 2, supersedes nothing | supersedes the older entries of its prefix; protected only when it superseded a protected key (the protection moves to the newest image; one slot pair per conversation, the 64-key cap unchanged) |
| Share point, own-output KV snapshot (RAM-only) | class 2 | class 2 (unchanged) |

- The superseded `last_prefix` (on disk) becomes a class-1 victim; a deeper image of the same conversation supersedes
  the previous image and takes the protection again. A restore of the image releases it, as for any protected key.
- Tests (`src/prefix.rs`): `protect_last_moves_to_the_idle_replay_image` (four RAM slots, conversation A's protected
  `last_prefix` + two other protected checkpoints + A's image, then a fourth durable store: the `last_prefix` goes, the
  image stays; without the marking the image was the victim) and `replay_store_is_inert_without_protect_last` (protect
  off: same residents, supersession and protection with and without the marking).
- `cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: 751 passed, 0 failed (122 ignored);
  `python3 -m unittest discover -s tests`: 351 OK (5 skipped).
- Not measured on the GPU. Before promoting protection: the multi-turn `WW_IDLE_OWN_OUTPUT=1` run at six 404k sessions
  (plan §8.2 block 2).

## 10. Measured (2026-12-13, session X)

Appended after the GPU session; §1–9 are unchanged. Record: [session X](../../benchmarks/reports/session-x-20261213.md)
(image `white-whale:c7d35c8`, `main` `c7d35c81`).

| Item | Prediction (§9) | Measured | Verdict |
|---|---|---|---|
| rr + `chain`: wave-1 restores | 6 / 0 | 6 / 0 on R1 R2 R3 (C: 5 / 1 twice) | as predicted |
| rr + `chain`: first warm C6 wave | rr's | 542.1 / 551.8 / 534.8 against 512.1 / 510.6 tok/s (+6.2 %) | **promoted** |
| Identity | equal | prime and C6 waves 0–2 = the r82 digests on all nine boots | pass |
| Replay tool | equals the measurement | every `chain` boot: all six `last_prefix` resident before wave 1, wave-1 sources equal; C6 wave 0's class split differs by 2–3 entries and one sidecar | outcome equal |
| rr + `chain` + protect: C6 | 6 / 0 | 6 / 0, 539.7 / 540.8 tok/s | as predicted |
| Protect, own-output images (§9.7) | each next turn restores its image from RAM | 4 of 15 per sample; the other 11 restore below the image, from disk; user turns +1.7 / +2.1 s against `chain` alone | **fail**: not promoted |
| 400k essays' pass 2 (context-restore note §5 hazard) | `chain`: 0 / 6 from RAM, ~3.9 s | `chain` 3 / 3 (2.58–2.62 s), `oldest` 1 / 5 and 3 / 3, `chain` + protect **0 / 6** (3.93 / 3.92 s) | hazard only with protect |
| FCFS + `chain`: first warm wave | rr ± 3 % | −1.9 % against rr + `chain` (6 / 0 on both) | pass |
| FCFS + `chain`: prime first / mean / last | 30.5 / 106.9 / 183.8 s | 31.9 / 108.7 / 186.4 s (Y1 last 190.1) | close |
| FCFS: agents-probe worst short turn | reported | 1.06 × and 1.34 × rr's worst | reported |
| FCFS: closed-loop user-turn median | unchanged (the brief's fallback check) | 1.71 → 2.29 / 2.42 s | **fail**: not promoted |

What the measurement says about §9.5:

- **Supersession works only at chunk multiples.** `chain_store` takes as candidates the tagged entries at multiples of
  the prefill chunk (12,288). The CPU model and the unit tests (`chunk: 1`) treat every position as a candidate.
  - In the C6 fixture this makes no difference: the superseded entries are the grid checkpoints (144 per boot), and
    the six `last_prefix` stay as ordinary entries that fit.
  - The essays' prime `last_prefix` is therefore never superseded, which is why the context-restore hazard does not
    occur under `chain` alone.
  - An idle replay image never supersedes its conversation's `last_prefix` and never inherits its protection.
- **A restore releases protection before the image is stored.** The replay restores the protected `last_prefix`
  first (`forget_chain` on every restore), so even a candidate there would hand over nothing.
- **Consequence for protect:** images rank below every protected checkpoint, the review C1 inversion. With six ~370k
  own-output sessions every fallback comes from disk. In the essays the waves' protected stores push out the prime's
  six snapshots (0 of 6 from RAM).
- **Images are lost under every rule at six long sessions:** 5 of 15 next turns restore their image under `oldest`
  and `chain` (`chain` serves 8 of the 10 fallbacks from RAM instead of 2).

Open (ledger): supersession at non-chunk positions with a protection hand-over that survives the replay's restore,
modelled with RAM-only images in the replay tool before another GPU round; FCFS needs an answer for the worst short
turn and the closed-loop user turns.

## 11. Correction: why protect failed, and the fix (2026-12-13, CPU)

Appended after session X; §1–10 are unchanged. CPU only, branch `fix/chain-store-supersede`. It corrects the cause
given in §10 ("supersession works only at chunk multiples") and in the
[session X report §3](../../benchmarks/reports/session-x-20261213.md#3-multi-turn-own-output-check-six-370k-sessions).

### 11.1 Supersession already covered every 64-token block

- **Code:** `chain_store` filters its candidates by `self.chunk`, the cache's key block. `PrefixCache::new` sets it
  to `PREFIX_BLOCK_TOKENS` (64) on every boot. The prefill chunk (12,288) only enters the key namespace and the
  store schedule. A `last_prefix`, a turn or end clip and an image are therefore candidates. A 12,288 key block could
  not even key a `last_prefix` at 369,664 (`keys_at` rejects it).
- **Replay:** [`prefix_tier_replay.py --essays`](../../benchmarks/harness/analysis/prefix_tier_replay.py) replays
  session X's 400k essays (C6 phase, the probes' cold ~401k prompts, then both essay passes from the log). With 64-token
  supersession and the engine's release on restore, it reproduces the tier of every essay restore on all nine boots.

| Model | C1 C2 R1–R3 Y1 Y2 | P1 / P2 |
|---|---|---|
| 64-token supersession, restore releases protection (the engine) | 30 / 30 restore tiers each | 30 / 30 each |
| Only chunk multiples superseded (§10's explanation) | 30 / 30 each | 26 / 30, 25 / 30 (pass 2 prime: 3 from RAM predicted, 0 measured) |

- Every boot has 30 essay restores: pass 1 waves 12, pass 2 prime 6, pass 2 waves 12.
- **Why `chain` alone kept 3 of 6 in pass 2:** in three contexts both waves' `last_prefix` falls in the prime's
  64-token block (the same key: nothing deeper is stored, the prime's snapshot stays). In the other three the waves
  store one block deeper, which supersedes the prime's `last_prefix`, and it is evicted first. It was superseded, not
  "never superseded".
- The §9.7 unit test passes at key block 1 and 64 alike (its positions are 64-token multiples). It missed the
  defect because it stored the image without the replay's restore before it.

### 11.2 The defect: a restore released the protection

Every restore and DSpark read called `forget_chain`, which dropped the key's protection.

- **Own-output:** the idle replay restores its conversation's protected `last_prefix`, then stores the image. The
  restore had already released the protection, so the image inherited nothing and ranked below every other protected
  checkpoint (11 of 15 next turns fell back to disk on P1 / P2).
- **Essays:** the waves' restores released the prime's same-block `last_prefix`; the other three were superseded; the
  waves' own stores were protected. All six prime snapshots went before any protected entry: 0 of 6 from RAM.

### 11.3 The fix

| Event | Before | After |
|---|---|---|
| Restore or DSpark read (RAM or disk) | clears superseded and protected | clears superseded only (`read_chain`); the protection stays |
| Deeper durable store of the same prefix | supersedes, takes the protection | unchanged |
| Idle replay image (RAM-only, protection on) | protected only if it superseded a protected key | unchanged; the key is now still protected when the image is stored |
| Entry leaves RAM, 64-key cap | protection ends | unchanged |

- Unchanged: `oldest`, `burst`, `chain` with protection off (protection is inert there), the kept-out rule, pins,
  share points, own-output KV snapshots.
- A conversation that is read but never continued keeps its protection, as one stored and never read did before.
  The 64-key cap and the oldest-first order inside the protected class bound it. The replay's synthetic scenarios
  (§9.4: over-subscription, stale deep snapshots) give the same numbers with and without the fix.
- Tests (`src/prefix.rs`, key blocks 1 and 64, production positions):
  `protect_last_survives_the_replay_restore_and_moves_to_the_image`,
  `own_output_images_stay_resident_with_protect_last`, `chain_supersedes_at_every_key_block`; the review C1 tests
  now run at both key blocks.
- With the fix reverted (`read_chain` releasing the protection), the first fails at "a restore must not release the
  protection"; the other two pass, as does the C1 test at both blocks.
- `cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: 751 + 6 + 14 passed, 0 failed (122 + 1
  ignored); `python3 -m unittest discover -s tests`: 355 OK (5 skipped).

### 11.4 Prediction for the GPU re-test

`prefix_tier_replay.py --essays benchmarks/results/agents/session-x-20261213 --fixed` and the C6 replay with
`--protect --fixed` (estimates from the replay, not measured):

| Phase | P measured (session X) | P predicted with the fix | R measured (`chain` alone) |
|---|---|---|---|
| C6 wave 1, RAM / disk | 6 / 0 | 6 / 0 | 6 / 0 |
| Essays pass 1 waves, RAM of 12 | 5 | 7 | 7 |
| Essays pass 2 prime, RAM / disk | 0 / 6 | **3 / 3** | 3 / 3 |
| Essays pass 2 waves, RAM of 12 | 9 | 12 | 7 |

- The essays' pass-2 TTFT should then be `chain`'s (2.58–2.62 s), not 3.9 s (estimate).
- Not modelled: the probes' short agent turns before the essays, and the own-output run (turn clips, end clips and
  the replay schedule are not in the replay tool). The unit test at six ~370k conversations gives 12 of 12 image hits
  with protection and 8 with it off; the pre-fix engine also gave 12 there, so it does not reproduce session X's 4 of
  15 and the own-output counts need the GPU. Re-test arm:
  [burst-order-bracket.md §8.5](../../benchmarks/harness/plans/burst-order-bracket.md#85-re-test-rr--chain--protect-on-the-fixed-image-plan-2026-12-13).

## 12. Measured: the protect re-test on the fixed image (2026-12-13, session AA)

Record: [session AA](../../benchmarks/reports/session-aa-20261213.md) §4, image `white-whale:3e03ef8` (includes the
§11 fix). One pair, R1 (rr + `chain`) and P1 (+ `WW_PREFIX_PROTECT_LAST=1`); session X's burst procedure without the
agents probe.

| Item | R1 | P1 | §11.4 prediction |
|---|---:|---:|---|
| Essays pass 2 prime, RAM / disk | 3 / 3 | 3 / 3 | 3 / 3 both |
| Essays pass 2 waves, RAM of 12 | 7 | **12** | R 7, P 12 |
| C6 wave 1, RAM / disk; tok/s | 6 / 0; 580.9 | 6 / 0; 583.8 | 6 / 0 |
| Own-output next turns: image hits / fallbacks from disk | 5 / 2 | 4 / **11** | (not modelled) |
| `kept_out` during the own-output run | 0 | 37 | – |

- **The fix is right for the essays:** every essays count equals the replay's prediction.
- **The own-output failure is a different cause:**
  - P keeps 37 own-output stores out of RAM while six protected ~370k `last_prefix` entries hold most of the 6 GiB
    tier, so the next turns' images land on disk (11 fallbacks, as session X's 11).
  - Paired user turns +0.36 s mean, texts 28/28 equal.
  - The fix keeps protection across a restore; it does not make room for the image that replaces the protected entry.
- **Not promoted.** Reopen with protection that ends when the conversation's next image is stored, or a cap on
  protected bytes; gate on the own-output check first.

