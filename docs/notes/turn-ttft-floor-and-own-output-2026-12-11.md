<!-- status: promoted
conclusion: Measured in session S (2026-12-12, section 15, image white-whale:34713c6): round 5 passes every gate and WW_IDLE_OWN_OUTPUT=1 is in production. Codex-like clients get no replay, wait or proof (udx2's empty-reasoning turn is now resends_neutral); a drop-reasoning client beside an exact one never waits; matched user-turn median 0.236 / 0.249 s against 1.041 / 1.202 s (vLLM 0.18-0.27 s); restored = cold. yields stayed 0 (the arrival rule was not exercised on the GPU); thinking-off conversations get no reuse (review r5 F2). Round 5 built 2026-12-12 on feature/own-output-r5 (section 14, CPU only, GPU bracket = plan section 8): an exact re-send proves a conversation only when the re-sent turn carried a non-empty reasoning (an empty-reasoning exact re-send is neutral), and no idle replay step starts while a generation request has arrived but is not queued yet (an arrival counter checked before every step, SeqCst, ordering argued in section 14.2). Measured in session R (2026-12-12, section 13, image white-whale:32cd104): round 4 is exact (KE restored = cold, GSM8K 169 / 190, guards flat) and fast (matched user-turn median on E 0.21-0.27 s against 0.93-1.51 s on W in 9 of 10 exact-client runs; the review's first check as predicted: prompt_proofs 2 per run, a turn-0 8,192-row replay, replays_capped 0; prompt_proofs 0 on HISTORY=0 and Codex-like steps), but not promoted: two cost gates fail as written. A Codex-like client was proven by one exact re-send of an empty-reasoning turn and got two <= 512-row replays (no wait), and in the mixed arm the drop-reasoning client waited 161 ms once behind a 576-row replay admitted 10 ms after its request arrived. Next: proof only from re-sends whose prediction carried a non-empty reasoning, and an arrival check before a replay step. Round 4 built 2026-12-11 on feature/own-output-r4 (section 12, CPU only, GPU bracket = plan section 7): WW_IDLE_OWN_OUTPUT_MAX_ROWS default 24,576; a prompt proof credits a conversation whose first finished prompt already shows a re-sent reasoning in a tool-call turn (Codex never does; one wasted replay per conversation at most); the restore at 36,864 after a length stop is the chunk grid (the next prompt crosses a chunk multiple), not a missing store; fixture --tasks planning-tools and a per-request matched criterion. Measured in session P (2026-12-11, section 11, image white-whale:70dfce5): round 3 is exact (KE restored = cold, GSM8K 169 / 190 unchanged, guards flat) and its cost gates pass (Codex-like client: no replay, no wait, session delta -0.03 to +0.06 s; a drop-reasoning client beside an exact one never waits; six sessions wall +1.1 %), but the speed gate fails: the exact client's user-turn median is <= 0.30 s on 1 of 8 runs (E 0.24-1.22 s, W 0.57-1.55 s) because the first re-send of a conversation only proves it and 8,192-token length stops exceed WW_IDLE_OWN_OUTPUT_MAX_ROWS; FIRST=1 equals E (the alone exception needs proof since review fix M2). Not promoted; production rolled onto 70dfce5 with the flag off. Round 3 built 2026-12-11 on feature/own-output-r3 (section 10, CPU only, GPU bracket = plan phase 3): replays only for conversations whose re-sends were proven to match (checked at admission by key, WW_IDLE_OWN_OUTPUT_FIRST), cold steps never split but long-step replays only while the conversation is alone (WW_IDLE_OWN_OUTPUT_STEP_ROWS), a RAM budget (WW_IDLE_OWN_OUTPUT_RAM_WATERMARK), whitespace-only reasoning rendered empty, skip reasons and per-request waits observable. Measured in session N (2026-12-11, section 9): option (b) WW_IDLE_OWN_OUTPUT is exact and real clients that return the reasoning (Claude Code, omp) re-send their output token for token; with a 2 s user think time user TTFT median 1.45-1.53 -> 0.23-0.24 s and every session -0.52 to -4.71 s, but on re-sends that do not match (recorded chains, Codex) it loses +0.28 to +2.41 s per session: not promoted; next a per-conversation confirm before replaying; (a) not run (review H1). Measured in session L (2026-12-11, section 8): resident-first cold experts are bit-exact and promoted (narrow prompt steps 266 -> 123 ms, rho 0.86-0.87 on turn-step tails, far above the 0.5-0.7 estimate), turn steps pass the session-level criterion on top of them and are promoted (planning tool turns 1.07 -> 0.22 s median, sessions -2.4 to -5.3 s), rank 2 rejected; options (a) and (b) for user turns remain open. Round 2 of the agent-turn TTFT gap (ours 0.90-1.35 s mean, vLLM 0.21-0.43 s), CPU study on session J's raw data. (1) The narrow prompt-step floor is PCIe bytes, not latency: a 128-1,024-row step's MoE time is 0.1806 ms per cold-plan expert read (fit over 135 steps, intercept -7.7 ms, 74-76 GB/s over both GPUs) and everything else hides under it; a ~512-row step = 294 ms = 242 MoE (1,410 cold reads, 18.8 GB) + 39 attention + 14 other. Wide steps stream every cold-plan expert from host memory even when an LFU slot already holds a copy (acquire_for_group checks the cold plan before the slot map); the <= 127-row slot path does not, which is why it is cheaper. Best option: resident-first cold experts (WW_COLD_RESIDENT_FIRST, same S8B kernel, expected bit-exact; the device-descriptor path already classifies by slot presence): ~512-row step 294 -> 124-172 ms at an estimated 50-70 % residency; plus a VRAM-neutral LFU growth arm (WW_COLD_RING=96, WW_MOE_CACHE_GIB=82). Prefetch <= 44 ms, CPU experts a new output class, 128-row splits and zero-copy are worse. (2) Own-output reuse: a restore from decode-written KV is a new output class (decode and prompt kernels differ), deterministic per chain; an exact alternative replays [B_k, E_k) at idle with assistant-end clips. Modelled on session J (turn steps + resident-first, rho 0.5): all-class TTFT 0.63 s -> 0.20 s with the own-output snapshot (tool 0.11, user 0.27; delta snapshot 6-20 MB per response, no GPU time), -> 0.45 s with the exact replay at the fixture's 0.25-0.5 s gaps and 0.25 s when the replay fits the gap. (3) Session-level criterion (paired chain sum per session + one cold multi-turn start): turn steps would have scored -1.50 / -1.73 s per session (-15 / -24 %), a pass. Recommended: build resident-first, re-bracket turn steps under the session criterion, then the exact own-output replay; the own-output snapshot as an opt-in arm with a quality gate. Built 2026-12-11 on feature/own-output-prefix (section 2.5, CPU only): (b) as WW_IDLE_OWN_OUTPUT=1|solo (end clips, foreground end-clip stores, idle replay of the rendered next prompt on its cold stops, stores after each step), (a) as WW_PREFIX_OWN_OUTPUT_KV=1 (delta decode-KV snapshot in its own key space, a new output class).
link: ../../benchmarks/harness/plans/turn-ttft-round2.md
-->
# Agent-turn TTFT, round 2: the narrow prompt-step floor and own-output reuse (2026-12-11)

CPU-only design study (no build, no GPU) on branch `design/turn-ttft-round2` from `main` `c494ec47` (contains
`dab3f431`, session J). Directive: close the agent-turn TTFT gap to vLLM (vLLM 0.21–0.43 s mean, White Whale
0.90–1.35 s, user turns ~1.6 s). Inputs:

- [Session J report](../../benchmarks/reports/session-j-20261211.md) and its raw directory
  `benchmarks/results/agents/session-j-20261211/`: 1,985 `prefill-timing` lines from the `*.engine.log.gz` of every
  boot, 268 planning requests (`*.jsonl`: L, B, L-pair, B-pair, I, R), `/metrics` before and after each step.
- The round-1 design [turn-ttft-sub-grid-2026-12-11.md](turn-ttft-sub-grid-2026-12-11.md) (§8: measured) and its
  [review](turn-ttft-sub-grid-2026-12-11-review.md) (M4: option 2 re-modelled at ~0.37 s all-class).
- Code: `src/moe.rs` (`acquire_for_group`, `run_group`, `launch_cold_rows`, `load_hot_set`, `prefetch_*`),
  `native/recipe_prefill.cu` (`recipe_group`, `ds_cold_stage`, `ds_recipe_group_cold`), `native/moe.cu` (`pd_scan`),
  `src/model.rs` (`finished_tool`, `idle_tool_step`), [static-expert-placement.md](static-expert-placement.md).

Reproduction scripts are in section 7. Step medians below exclude the `qmt` quality-probe steps (4 concurrent
requests, their phases overlap decode) unless stated.

## 1. Lever 1: the narrow prompt-step floor

### 1.1 Decomposition of a prompt step by row count (session J, all planning boots, medians)

| Rows (bucket) | n | Total ms | MoE ms | Attention ms | Other ms | Cold-plan reads (ring) | Slot uploads | Slot evictions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 14 (1–32) | 152 | 48.9 | 36.7 | 6.5 | 4.1 | 0 | 70 | 7 |
| 50 (33–63) | 138 | 101.0 | 79.7 | 10.9 | 7.0 | 0 | 262 | 88 |
| 64 (64–127) | 7 | 109.0 | 89.5 | 13.0 | 8.8 | 0 | 277 | 101 |
| 128 | 9 | 210.6 | 167.6 | 34.6 | 4.6 | 938 | 0 | 0 |
| 192 (129–256) | 17 | 235.5 | 188.5 | 34.9 | 11.0 | 1,099 | 0 | 0 |
| 320 (257–384) | 10 | 260.8 | 213.3 | 36.9 | 9.7 | 1,282 | 0 | 0 |
| **512 (385–640)** | 20 | **293.8** | **241.9** | 38.9 | 13.8 | **1,410** | 0 | 1 |
| 832 (641–1,000) | 20 | 335.9 | 286.9 | 46.8 | 15.6 | 1,608 | 0 | 4 |
| 1,024 (clip steps) | 50 | 344.3 | 315.2 | 22.1 | 6.4 | 1,753 | 0 | 4 |
| 10,752 (4,097–12,288) | 245 | 1,086.7 | 804.1 | 219.6 | 69.5 | 2,325 | 0 | 797 |

Source: `prefill-timing` fields `total_ms`, `moe_ms`, `attention_ms`, `cold_hits_x1000_ms` (= count),
`uploads_x1000_ms`, `slot_evictions_x1000_ms`; "other" = total − MoE − attention (routes, expand, Engram apply,
move20, shared expert, embed, `hc_attn`; each ≤ 6 ms at 512 rows). `upload_malloc_sum`, `upload_evict_sum`, `cap_*`
are ≤ 0.6 ms on every narrow bucket (session J's finding stands: not the buffer release).

**The ~512-row step (294 ms):**

| Part | ms | Share | Evidence |
|---|---:|---:|---|
| Cold-expert DMA (MoE) | 242 | 82 % | 1,410 cold-plan experts × 13.32 MB (`SLOT_BYTES`) = 18.8 GB in 242 ms = 77.6 GB/s over both GPUs |
| Attention | 39 | 13 % | ~1 ms per layer at ~50k context |
| Router, expand, Engram apply, move20, shared expert | 14 | 5 % | per-field medians above |
| Slot uploads, mallocs, evictions, `cap_*` | ≈ 0 | – | counts 0–1 |

**Bandwidth, not latency or serialisation.** Over the 135 steps of 128–1,100 rows, a least-squares fit gives
`moe_ms = −7.7 + 0.1806 × cold_reads` (73.7 GB/s marginal; median per-step rate 75.7 GB/s, ~38 GB/s per GPU; the
Nsight capture of 196k chunks measured the ring DMA at 46 GB/s per GPU, ledger line 1423). The intercept is ~0, so
the hot-expert S8B work, the per-layer router wait and the ring hand-offs all hide under the copies. The task's
estimate (1,500 × 13.3 MB = 20 GB at ~25 GB/s per GPU ≈ 0.4 s) has the right bytes; the link runs ~1.5x faster than
assumed, and nothing else is on the critical path. The distinct cold set grows slowly with rows:
`cold ≈ 237.4 × rows^0.289` (965 at 128 rows, 1,440 at 512, 1,760 at 1,024). This is why every narrow step costs
~0.2–0.35 s whatever its row count.

**What runs today (`src/moe.rs`):**

- Steps of ≥ 128 rows (`recipe_eligible`) run `run_group`. `acquire_for_group` checks `cold_experts()` **before**
  the slot map: every cold-plan expert routed in the step is DMA'd from its pinned host copy into the 256-slot VRAM
  ring (`ds_cold_stage`, copy stream) and run by `ds_recipe_group_cold` on the side stream. This happens even when
  the LFU already holds a slot copy of that expert.
- Steps of ≤ 127 rows take the slot path: `touch` → hit, else upload into an LFU slot (evicting). Their cost is
  `≈ 30 ms + 0.18 ms per uploaded expert` (the same 0.18 ms per expert): **they read only the cold experts that are
  not resident.** That is the whole difference between a 64-row step (109 ms) and a 128-row step (211 ms).
- Per layer the order is: attention → router → [cold DMA on the copy stream ∥ hot S8B on the main stream] → cold
  S8B on the side stream → peer collect. Layer L's DMA starts only after its routes exist, and the next layer's
  attention waits for the MoE. The copy engine idles during attention, dense and router: (294 − 242) / 40 ≈ 1.3 ms
  per layer, ≤ 52 ms per step.

**How much of a narrow step's cold set is already resident (ρ).** No counter splits it today, so it is estimated
three ways:

- LFU room: capacity 12,902 slots (`/metrics` `expert_cache.capacity`, both GPUs) − 10,460 pinned hot experts
  (15,360 − 4,900 cold in `plans/cold-local.json`) = 2,442 LFU slots, drafter experts included. That is room for
  ≤ 50 % of the 4,900 cold experts, filled with the ones decode and small steps used most.
- Small-step uploads against the cold-set fit: 50-row steps upload 204 experts on B (narrow tails, LFU intact) and
  356 on L (8k-row tails evict ~500–850 LFU slots each) against ~736 expected cold experts. That gives ρ ≈ 0.72 (B)
  and 0.52 (L).
- Working range: **ρ = 0.5–0.7.** The GPU plan's first arm measures it (new counter, §1.3).

### 1.2 Options, ranked (ms saved per ~512-row step of 294 ms)

| Rank | Option | Saved per ~512-row step | Identity | Effort |
|---:|---|---|---|---|
| 1 | **Resident-first cold experts** (`WW_COLD_RESIDENT_FIRST=1`). A wide group uses an LFU slot when the cold-plan expert is resident (peek, no LFU stamp, so decode's eviction order is unchanged); only the misses go through the ring | **122–170 ms** (step 294 → 172 / 148 / 124 ms at ρ 0.5 / 0.6 / 0.7); 128-row step 211 → 94–128 ms; 1,024-row clip step 344 → 152–201 ms | **Bit-exact expected** (gate). Same `recipe_group<intermediate>` S8B template for the hot group and the cold side stream (`ds_recipe_group` vs `ds_recipe_group_cold`, no CTA cap in production), same 128-row jobs per expert, per-row outputs to fixed slots, per-token reduce afterwards in rank order. The device-descriptor path (`WW_GPU_PROMPT_DESC=1`, `pd_scan`) already classifies hot by **slot presence**, so it is resident-first. It was byte-identical to the host path on a 6.2k prompt (ledger line 1650) | Small: reorder `acquire_for_group` / `run_group`'s `is_cold`, add a counter. Runtime-switchable on an idle engine (pure dispatch) |
| 2 | **Grow the LFU, VRAM-neutral** (`WW_COLD_RING=96`, `WW_MOE_CACHE_GIB=82`). The ring needs ~29–32 cold experts per layer and device on the widest chunks (2,325–2,527 per 8–12k step / 80); 96 slots is three layers. The 160 freed slots × 13.32 MB = 1.98 GiB per GPU go to the expert cache: +~320 LFU slots (+13 %) | With rank 1: ρ +~0.06 → **+15–20 ms**. Alone: 0 (wide steps ignore the LFU) | Bit-exact (residency only) | None (two boot flags); gate the six-404k prime for VRAM margin |
| 3 | **Per-layer cold prefetch in prompt steps.** The router of layer L+1 runs on the attention input (decode's `WW_PREFETCH` machinery), and the predicted non-resident cold experts are DMA'd during L+1's attention | ≤ 1.3 ms per layer of idle copy engine: **≤ 44–52 ms**; realistically 20–30 ms (decode recall 58.7 %, ledger line 1600; wrong guesses take link time) | Bit-exact (weights movement only; compute uses the real routes) | Medium. Decode's version was rejected (extra router and read-back > hidden uploads, ledger 1605) |
| 4 | **CPU experts for part of the remaining cold set.** Rows per cold expert are few (~2–4). The recipe CPU runtime runs ~0.2 ms per expert job on a 20-core pool, vs 0.18 ms per expert on the link; run in parallel it could take ~40–60 % of the misses | After rank 1, 30–60 ms | **New output class** (CPU int8 hi/lo arithmetic ≠ GPU S8B) | High. CPU experts were rejected three times in decode (ledger `cpuexp1`, round 38, `sf1`); host RAM bandwidth is shared with Engram gathers and decode |
| 5 | **Upload misses into the LFU on narrow steps** (slot-path semantics for ≤ 1,024 rows). Consecutive steps reuse the uploads | Helps consecutive steps only: multi-clip cold prompts (session J: 7 clips × ~1,750 overlapping cold sets). Single tool turns: 0 beyond rank 1 | Bit-exact (as rank 1) | Small. Evicts decode's residents: judge on C1/C6 decode and on the clip cost, only after rank 1 |
| – | **Split a ~500-row tail into ≤ 128-row steps** | **Worse.** The slot path costs 30 + 1.2 ms per row, so 4 × ~125-row steps ≈ 4 × 180 = 0.72 s vs 0.29 s; 4 × 128-row ring steps = 0.84 s. The fixed cost is paid per step. It also changes the cold schedule (new key namespace) | – | Rejected |
| – | **Zero-copy (UVA) kernels on the host copies** | **Worse.** Same bytes at ~5 GB/s effective (static placement findings: latency-bound GEMM tile loads) vs ~38 GB/s per GPU ring DMA: ~15x slower | – | Rejected (measured 2026-11-29) |
| – | **Route-aware row ordering** | **0 ms:** the distinct expert set, and so the bytes, do not change | – | Rejected |
| – | **Raise `WW_MOE_CACHE_GIB` without shrinking the ring** | +ρ, but takes VRAM from the six-404k KV and transients (round 42 left ~2 GiB headroom) | – | Only via rank 2 |

**Effect on the round-1 numbers** (rank 1 at ρ 0.5–0.7):

- Turn-step clip cost (K − KL, one 1,024-row clip step): +0.25–0.52 s → ~+0.11–0.3 s.
- 7-clip many-clip solo: +1.83 s → ~+0.8–1.1 s.
- Wide 8–12k chunks: MoE there is compute-bound (0.075 ms per row; the 420 ms of cold DMA largely overlaps), so
  cold prefill gains little. This is a guard, not a goal.

**Not in scope but measured.** Every request ends with the small `[last_prefix, len)` step: tool 56 ms
(35 rows), user 70 ms. That step is what makes `last_prefix` a store point, and it keeps the slot path. Rank 1 does
not change it.

### 1.3 What to build (rank 1)

- `WW_COLD_RESIDENT_FIRST` = `0` (today) | `1` (resident-first, peek without stamping) | `probe` (count only: today's
  dispatch, plus a count of how many ring reads had a resident slot copy). Runtime-switchable with `idle_only` like
  `WW_PREFIX_TURN_STEPS`.
- Counters: see 1.4 (built as `cold_from_cache` / `cold_from_host` / `cold_host_resident`, not the names first
  proposed here).
- Applies to `run_group` (host descriptors, production). `launch_cold_rows` (device descriptors) is already
  resident-first. The ≤ 127-row slot path is unchanged.
- CPU tests: with a resident cold expert, the hot group gets exactly the job and row lists the ring group would
  have had (slot pointer aside), in the same expert order. The GPU arithmetic identity is the bracket's first gate.

### 1.4 Built (branch `feature/cold-resident-first`, CPU only, not yet on a GPU)

**The claim, checked against the code.** It holds as stated.
- Steps of ≥ 128 rows (`recipe_eligible`: target prefill, `batch >= 128`, backbone layer) run `run_group` with
  `recipe` on. Before this branch, `acquire_for_group` returned a cold-plan expert's pinned host pointer before it
  looked at the slot map. `run_group` then sent every such expert through the ring, resident or not.
- Steps under 128 rows run with `recipe` off: no split, so `acquire_for_group` touches the LFU (a hit uses the slot)
  or uploads the expert into a slot from its pinned copy.

**Why the wide path went to the host first.** No layout or kernel constraint: the order was never reconsidered.
- **Same bytes, same layout.**
  - `load_cold_plan` packs each cold expert into `SLOT_BYTES` of pinned memory with `ds_moe_stage_full_fill`, the
    full-slot packer.
  - A cold expert's LFU slot is a straight copy of that buffer (`upload_slot`, `WW_COLD_UPLOAD_PINNED` default 1;
    with 0, the same packer from the checkpoint).
  - A ring slot is a straight copy as well (`ds_cold_stage`).
  - So a resident slot holds byte for byte what the ring would hold.
- **Same kernel.** `ds_recipe_group_cold` (ring, side stream) and `ds_recipe_group` (`ds_moe_run_dev` mode 3, hot
  group) both run `recipe_group<intermediate>`. Only the stream differs, plus a CTA cap that production leaves off
  (`WW_COLD_CTAS=0`).
- **History.** The cold check dates from static placement phase 1 (`9d4b25da`, 2026-11-29). It was written to
  replace the uploads of a wide group's misses with reads of the pinned copy, before phase 2 (`WW_HOT_PIN`, the
  static hot set) left the LFU as a ~2.4k-slot cache that holds mostly cold experts used in decode. Nobody revisited
  the order after that. The device-descriptor path written later (`3f2d942c`, `pd_scan`) classifies by slot
  presence, i.e. it is already resident-first.

**What `WW_COLD_RESIDENT_FIRST` does** (`0` / unset = today, `1`, `probe`; other values fail the boot).
- `run_group` builds its lists with `group_lists`:
  - **Pass 1** acquires every non-cold expert in route order, as before. Cold-plan experts are deferred. Before
    the branch their acquire returned before any state change, so deferring them changes nothing.
  - **Pass 2**, after every upload and eviction of the group, peeks the slot map for each deferred expert: no LFU
    stamp and no count, so decode's eviction order is the same under every value. Under `1`, a resident expert's
    jobs and rows go to the hot list at its slot pointer; the rest go to the ring.
  - **Pass 3** writes the lists in route order.
- **Eviction guard.** A peeked slot has no stamp newer than `group_start`, so until the hot kernel is issued it sits
  in `DeviceCache::borrowed`, which `can_evict_key` refuses. This covers the scratch / cold-stream recovery that may
  evict between the lists and the launch.
- `acquire_for_group` lost its cold branch (now a `debug_assert`). `COLD_HITS` (`cold_hits_x1000_ms`) is counted in
  `run_group`, with the same value (ring reads).
- **Runtime.** Registered in `/admin/flags` with `idle_only` until the GPU gate shows identity. Read once per wide
  group (one prompt layer on one device); cells change only between engine calls, so a step sees one value.

**Identity argument (expected bit-exact; GPU gate 1 decides).**
- The expert's jobs (128-row splits, relative begins) and rows (token, output slot or compact index, f16-rounded
  weight) are the same in either list; only the expert pointer differs. A CPU test checks this.
- The weight bytes behind both pointers are identical (above).
- `recipe_group` computes per row and per job: gather and quantise per row; the persistent S8B GEMM takes whole
  (job, N-tile) items over the full K, so a tile's result does not depend on the other jobs or the CTA count;
  `k_d_out` and `recipe_scatter` write each row's output to its own slot.
- The per-token reduce runs afterwards, in rank order, on the same output slots. So moving an expert between the
  side-stream group and the main-stream group cannot change any value.
- The ordering is unchanged too: the cold group already waits on the null stream's prior work, and the null
  stream waits on its `done`.

**Counters.**

| Where | Field | Meaning |
|---|---|---|
| `prefill-timing` (per step, `WW_PREFILL_TIMING=1`) | `cold_from_cache=` | cold-plan experts served from a resident slot |
| | `cold_from_host=` | ring reads (= `cold_hits_x1000_ms`) |
| | `cold_host_resident=` | ring reads whose slot copy was resident (`probe` only) |
| `/metrics` `expert_cache` | `cold_from_cache`, `cold_from_host`, `cold_host_resident` | the same, summed over devices since boot (API.md) |

- ρ = `cold_host_resident / cold_from_host` under `probe`, or `cold_from_cache / (cold_from_cache + cold_from_host)`
  under `1`.
- `analysis/prefill_timing.py` prints both shares.

**Zero-code arm (rank 2).** `WW_COLD_RING=96` and `WW_MOE_CACHE_GIB=82` stay boot-only (they size allocations).
Both plan values are valid:
- `cold_ring` accepts any positive integer. Both ring users batch by it, so `ds_cold_stage` never gets more than
  the ring holds.
- `WW_MOE_CACHE_GIB` accepts any finite non-negative number.

**Not covered.** The device-descriptor path (`WW_GPU_PROMPT_DESC=1`, off in production) does not feed the new
counters: its cold rows are already the non-resident ones.

## 2. Lever 2: reusing the response the engine just generated ("own output")

### 2.1 The size of the problem (measured)

| Data | Class | n | Previous output, median / mean tokens | Own-output rows in the recomputed tail | TTFT mean / median s |
|---|---|---:|---|---|---|
| think-style-verify (round-1 note §2.1, 125 requests) | tool | 77 | 150 / 658 | – | 1.068 / 1.230 |
| | user | 32 | 8,192 / 5,597 | – | 1.407 / 1.328 |
| Session J L (flag off) | tool | 45 | 196 / 842 | 11 % of tail rows (tail median 8,976) | 1.036 / 1.183 |
| | user | 28 | 8,192 / 7,037 | 58 % (tail median 10,904) | 1.552 / 1.378 |
| Session J B (turn steps) | tool | 45 | 234 / 1,215 | **52 %** (tail median 615) | 0.551 / 0.388 |
| | user | 24 | 8,192 / 6,844 | **67 %** (tail median 8,516) | 1.366 / 1.210 |

- Fixture shape: tool results are ~10 tokens (new message median 10), user messages ~85. Per task, N / M = 1.6–2.1
  tool turns per user turn on session J (2.4 on think-style-verify).
- **20 of 24 B user turns follow a `length` stop** (the fixture's 8,192 `max_tokens` while thinking); 4 follow
  `tool_calls`. Length alone says the client re-sent the generated output in full (next prompt ≥ previous prompt +
  output) for 18/20 (B) and 23/24 (L). The rest render shorter (reasoning re-tokenised, −514 to −1,661 tokens). Token
  identity cannot be checked from the logs; the plan counts hits.
- With turn steps, what a turn recomputes is mostly the engine's own output. vLLM computes 287–441 rows per request
  because it reuses the blocks its decode wrote.

### 2.2 The identity question

**Decode-written KV ≠ cold-prefill KV of the same tokens. They are not bit-identical.** The two passes run
different kernel families:

| | Decode (writes the output's KV) | Cold prefill of the same tokens |
|---|---|---|
| Rows per launch | 1 + drafted tokens per verify step (adaptive) | the step's rows (64 to 12,288) |
| MoE | expert-parallel resident decode kernels (`ds_moe_run_dev`, grid fit) | S8B `recipe_group` on full slots plus the cold ring |
| Attention, indexer, compressor | decode attention (`WW_FAST_ATTN_V3`, group attention), decode index | FlashInfer prefill, prompt indexer v2, row-count-sensitive cuBLASLt / MXFP8 tiles (round 55) |

The static-placement findings already record "one byte-exact answer per prompt kernel family". So a restore of the
decode-written KV gives the next turn a **new output class**:

- The text is deterministic for a given chain: decode is batch-invariant, and the snapshot holds what this engine
  wrote.
- It differs from a cold re-send of the same prompt, and from the same prompt after the snapshot has been evicted or
  the engine restarted.
- vLLM has the same property: its reused decode blocks are not its cold prefill either.

The exact alternative recomputes the output in the next prompt's cold shapes.

### 2.3 Options

**(a) Own-output snapshot, opt-in (`WW_PREFIX_OWN_OUTPUT=1`, new output class)**

- **What happens.** When a request finishes, the engine snapshots the live session at its last fed position
  N (prompt + output − 1) into a separate key namespace (`own-v1`). Two variants:
  - a delta snapshot: the rows `[B_k, N)` above the request's own `last_prefix` snapshot (the parent, pinned), plus
    the window and the DSpark sidecar;
  - a full snapshot.

  A later prompt whose tokens up to N equal the stored ids restores it and computes `[N, len)`. If no snapshot
  exists or the ids differ, it falls back to today's exact path.
- **Store cost.**

  | Snapshot | Size | Copy time |
  |---|---|---|
  | Delta, 8,192-token output | 1,790 B/token × 8,192 + 5.2 MB window + ~0.4 MB sidecar = **~20 MB** | D2H ≈ 1 ms |
  | Delta, 234-token tool output | **~6 MB** | – |
  | Full, at 48k context | 87 MB (session J: 30 async stores, 2.82 GB) | – |
  | Full, at 404k context | 721 MB | ~30 ms |

  - The data is in **bytes per token**. The task's "~87 MB per 64-token block" is the size of a whole 48k snapshot;
    a 64-token block is 115 KB.
  - At six 400k sessions, with one live own snapshot per session (replaced at each response): ≤ 120 MB delta, or
    4.3 GB full. The full variant would evict half of the 6 GiB RAM tier, so build the delta variant.
- **GPU time: none.** So it has no session F effect on other clients' p95. The copy is the async-store path that
  already copies every request's `last_prefix`.
- **TTFT (model, §2.4):** tool 0.114 s, user 0.267 s, all classes **0.20 s** (from 0.63 with turn steps + rank 1).
  Without turn steps: 0.23 s.
- **Gates.** Not identity but:
  - determinism (a fresh-boot chain re-send gives the same texts);
  - flag off = production digests;
  - single-turn probes unchanged;
  - quality on probes whose history holds the model's **own** outputs. `quality_multiturn.py` cannot see it: its
    assistant turns are gold exemplars, not generated. A chained GSM8K probe and a needle-after-own-summary probe
    are needed (plan §0).
  - Measure the own-snapshot hit rate.

**(b) Exact own-output replay at idle (assistant-end clips)**

- **What happens.**
  - The turn-step clip rule gains assistant **ends**: B = floor64(index after `<｜end▁of▁sentence｜>` + 1), chosen
    greedily with the same gap m over the union of starts and ends in `(last_compute, last_prefix)`. That is
    prefix-stable: EOS positions are token-defined.
  - After a response, the idle replay restores the request's `last_prefix` B_k and runs P_{k+1}'s cold step
    `[B_k, E_k)`. It stores at E_k, the next prompt restores there, and the next prompt recomputes only
    `[E_k, len)`.
  - At gap 1,024, E_k is a clip when the output is ≥ 1,024 tokens past the previous clip: user turns after long
    thinking, and long tool outputs. Short tool outputs keep the B_k restore.
- **Why today's idle tool prefill does not do this** (`Model::finished_tool`; each condition excludes the fixture):
  - `session.pos > WW_IDLE_TOOL_PREFILL_MAX_TOKENS` (32,768): every planning session is 37–70k.
  - `emitted >= limit`: length stops are excluded, and 20/24 user turns follow one.
  - fewer than 512 generated tokens: most tool turns (median output 150–234).
  - It stores at `last` = floor64(len − 1). That is a step end of the next prompt only when the next prompt ends in
    the same 64-token block, because no end clip exists.
  - It starts after a 200 ms idle delay and is interrupted by any admission. In session J's I arm no request
    restored at a replay's `last`.

  Raising the cap was rejected in session F: the replay ran whole `[last_compute, last)` tails, up to 12k rows,
  while the other client waited. With end clips the replay is only the output, `[B_k, E_k)`.
- **The session never loses.** `[B_k, E_k)` is a step of P_{k+1}'s own cold schedule:
  - A request that arrives mid-replay waits at most for the rest of a step it would have run itself.
  - A request that arrives before the replay starts runs it in the foreground.
  - Compared with today's schedule, the only cost is the split: the next prompt runs `[B_k, E_k)` and
    `[E_k, last_prefix)`, one extra small or narrow step, ~0.05–0.15 s with rank 1.
- **Costs.**
  - Cold multi-turn prompts get one more clip step per selected end, bounded like turn steps by 12,288 / m per chunk.
  - One more snapshot per qualifying response; build it as the same delta as (a).
  - GPU time per response: the output's rows. A 234-row tool output is one narrow step (0.12–0.17 s with rank 1);
    an 8k user-turn output is ~1.0 s. Other clients' decode waits that long: the session F risk. Mitigation: a
    `solo` mode (replay only when no other session is resident) or a row cap while others decode; gate on the C2 p95.
- **TTFT (model):**
  - At the fixture's gaps (tool 0.5 s, user 0.25–0.5 s): tool 0.25 s, user 0.83 s, all 0.45 s.
  - When the replay fits the gap (real users take longer than the ~1.2 s an 8k replay needs): user 0.27 s, all
    **0.25 s**.
  - End clips at gap 256 move tool turns to 0.24 / 0.18 s.

**(c) Hybrid by output length (token-defined, so deterministic)**

- Outputs ≤ R tokens (R ≈ 2,048) get end clips and the exact replay (b); it fits a 0.5 s tool delay with rank 1.
- Longer outputs (the user turns after long thinking) use the own-output snapshot (a) when opted in.
- Expected: tool ~0.24 s (exact), user ~0.27 s (new class only on turns after long outputs), all ~0.24 s.
- Do not mix (a) and (b) by **timing** (own snapshot if the replay has not finished). The output would then depend on
  timing, and the engine would be nondeterministic.

### 2.4 Modelled TTFT per class (session J requests)

Method: each request's measured steps; a narrow step (128–4,096 rows) is scaled by the rank-1 model (MoE =
`max(27 + 0.075 × rows, (1 − ρ) × 0.1806 × cold(rows))`, non-MoE `44 + 0.02 × rows` ms); small steps use `30 +
1.2 ms/row`. Add 12 ms outside the steps (measured median TTFT − Σ steps: 11.8 ms on B, 11.5 on L). The model
reproduces the measured means within 0.01 s at ρ = 0.

| Arm (B = turn steps on) | ρ | tool mean / median | user mean / median | all mean |
|---|---:|---|---|---:|
| B measured | – | 0.551 / 0.388 | 1.366 / 1.210 | 0.786 |
| B + rank 1 | 0.5 | 0.407 / 0.253 | 1.167 / 1.056 | 0.632 |
| B + rank 1 | 0.7 | 0.361 / 0.200 | 1.093 / 0.997 | 0.580 |
| B + rank 1 + (a) own snapshot | 0.5 | **0.114 / 0.092** | **0.267 / 0.206** | **0.203** |
| B + rank 1 + (b) exact replay, fixture gaps, m 1,024 | 0.5 | 0.251 / 0.204 | 0.831 / 0.981 | 0.446 |
| B + rank 1 + (b), replay fits the gap | 0.5 | 0.197 / 0.192 | 0.270 / 0.209 | 0.250 |
| L measured (production) | – | 1.036 / 1.183 | 1.552 / 1.378 | 1.158 |
| L + rank 1 (no turn steps) | 0.5 | 0.872 / 1.035 | 1.336 / 1.217 | 0.980 |
| L + (a), no turn steps | 0.5 | 0.109 / 0.092 | 0.227 / 0.194 | 0.228 |
| vLLM (round-1 note §2.4) | – | – | 0.18–0.27 | 0.21–0.22 |

- "first" requests are unchanged by (a) and (b).
- The model ignores the extra cold clip steps (charged in §3) and assumes the client re-sends the generated tokens
  exactly when the length check passes.

### 2.5 Built (branch `feature/own-output-prefix`, 2026-12-11, CPU only, not yet on a GPU)

Both options are built as default-off flags; the phase 2 bracket decides
([plan](../../benchmarks/harness/plans/turn-ttft-round2.md#4-phase-2-separate-session-after-the-02-build)).
The names differ from section 2.3 and the first plan draft:

| Option | Flag | Values | Runtime switch |
|---|---|---|---|
| (b) exact re-prefill at idle | `WW_IDLE_OWN_OUTPUT` | `0` (default), `1`, `solo` | idle engine only (end clips re-key the turn-step namespace) |
| (b) row cap | `WW_IDLE_OWN_OUTPUT_MAX_ROWS` | `0..=524288`, default 16,384, `0` = no cap | any time (read when a replay is admitted) |
| (a) decode-KV snapshot | `WW_PREFIX_OWN_OUTPUT_KV` | `0` (default), `1` | any time (read at a request's admission) |

#### (b) How the replay is scheduled

- **End clips.** With `WW_PREFIX_TURN_STEPS` in effect, `prefix_turn::clips_with` also proposes the block of the
  token after every `<｜end▁of▁sentence｜>` in the last chunk. Starts and ends form one ascending candidate list
  under the same greedy gap, so the selection stays prefix-stable. Key component: `prefix_turn::ENDS_NAMESPACE`.
- **Foreground stores at end clips.** A prompt stores a snapshot at every end clip above its restore (they are added
  to `Session::points`). A next turn whose own replay never ran restores at the previous end clip, not far back.
- **The rendering.** At a clean finish (no error, no stop string) `own_output::virtual_next` rebuilds what the chat
  template re-sends: prompt + every generated token (the final one of a length stop included) + `</think>` when the
  output stopped inside the reasoning + `<｜end▁of▁sentence｜>` + `<｜User｜>`. Its last 64-token block is E.
- **Queueing** (`own_output::IdleSlot`):
  - `1`: every finished response is queued (at most 8 behind the current replay); a replay replaces a pending tool
    replay;
  - `solo`: only a response that finished with no other session resident or waiting;
  - a newer rendering or a foreground prompt of the same conversation drops the replays it supersedes.
- **Running.** Only when no session is resident or waiting (the scheduler's idle branch), at once (no 200 ms delay).
  The replay is admitted like today's idle replay (exact lookups only), then runs the **foreground** step rule with
  the next prompt's own stops above the restore (`own_replay_points`: its checkpoints below E, its end clips, E).
  Each store is made right after the step that reaches it, in the RAM tier.
- **Interruption.** An admission drops the running replay after its current step; the stores it made stay. The
  usual replay is one step (`[previous clip, E)`), so an arriving next turn waits at most for the rest of a step it
  would run itself, then restores at E. Under `1` waiting replays survive an admission; under `solo` they are dropped.

#### (b) The five gaps of the idle tool prefill (section 2.3)

| Gap | Handling |
|---|---|
| `WW_IDLE_TOOL_PREFILL_MAX_TOKENS` (32,768) | Not applied. `WW_IDLE_OWN_OUTPUT_MAX_ROWS` caps the rows the replay computes (E minus its restore), not the context |
| Length stops excluded | Included: the final sampled token is kept (`Session::final_token`) and `</think>` is appended when the reasoning was open |
| 512-token minimum output | None. Short outputs replay too; whether E is an end clip of a longer next prompt follows the gap (`own_output::end_is_clip`, counted as `replay_end_clips`); otherwise E serves a next prompt ending in E's block |
| Store point not a step end of the next prompt | E is an end clip (or the next prompt's last 64-token block) and the replay runs the next prompt's cold stops, so the store is at a cold step end |
| Interrupted by the next request | Stores right after each step; single-step replays are never lost; superseded replays are dropped instead of run |

**Identity (expected bit-exact; GPU gate KE vs restored decides).** `own_replay_points` gives every replay step the
horizon the next prompt's cold step has, so the plans are equal in every field (rows, decoder skip, DSpark observe,
replay). `own_output_replay_runs_the_next_prompts_cold_steps` checks this for 5 conversations × 2 chunks × 3 gaps ×
14 turns and every restore the replay can land on, plus the DSpark window at E. A next prompt that crosses a chunk
multiple has another schedule: its replay is idle time only (no restore, counted by the hit counters).

#### (a) What the snapshot holds and how it restores

- **At a clean finish** (`Model::store_own_kv`): the state at the last fed position N, as a delta over the parent
  (the newest stored point of the request that the tier holds, in its own domain; else the parent it restored; else
  0): every sliding window, the compressed KV and index rows above the parent, the pending pair at N
  (`AttentionState::encode_snapshot_from`), and the DSpark window at N. About 1.8 KB per token above the parent plus
  5.2 MB of windows. Residual streams and expert placement carry no state across positions, so `WW_H_BF16` and the
  expert cache need nothing.
- **Key** (`PrefixCache::own_key`): the schedule domain, `OWN_NAMESPACE`, the span, the first N tokens and N. Disjoint
  from every prefill key. RAM tier only, at most 64 indexed (`PrefixCache::own`).
- **Restore** (`PrefixCache::restore_own`): the entry with the most tokens below the prompt length whose key matches;
  the parent image is fetched (RAM or disk) and spliced with the delta (`AttentionState::splice_delta`). An exact
  restore that reaches N's 64-token block wins (`kv_prefer_exact`). The log line is
  `prefix grid restore=own-output-kv`.
- **Derived sessions.** A request restored from one stores only its last 64-token block, in a separate domain
  (`DERIVED_NAMESPACE`) that no exact lookup reads; it shares nothing (`WW_PREFIX_SHARE`). Its own finish snapshot
  uses that block (or the inherited parent) as the parent.
- **Identity stance: a new output class; quality-gated, not identity-gated.** Decode kernels are not prompt kernels,
  so the next turn's text can differ from a cold re-send, and from the same prompt once the snapshot is evicted.
  Flag off: no lookup, no store, no key change.

#### Counters, tests, harness

- `/metrics` `own_output` (API.md): replay queue, start, completion, interruption, drops, skips, caps, rows, ms, end
  clips, end-clip stores, exact restores; decode-KV stores, bytes, ms, restores, rows saved, prefer-exact, missing
  parents. `prefill-timing` lines of replay steps carry `own_output=1`.
- CPU tests: `src/own_output_tests.rs` (flags, rendering, the idle slot's queueing and interruption, images, the
  planner claim, end clips as store points), `prefix.rs` (key namespaces; a delta restored over its parent is the
  full state), `attention_snapshot.rs` (delta splice), `runtime_flags/tests.rs`.
- Harness: `turn_ttft.sh` arms W / E / Es / O / KE / KW and `select KIND=own-exact`; `turn_ttft.py classes` counts
  `own-output-exact` and `own-output-kv` per class; `quality_multiturn.py --chain K` (the model's own answers as
  history); `tools/needles.py --own-turn` (a needle from the document and a fact from the model's own answer).

**Not built.** The note's "any" mode that interleaves a replay with other sessions' decode: `1` replays only on an
idle engine. A request that arrives during a replay step waits for that step (at most one chunk).

## 3. A session-level success criterion

The class-wise kill rule rejected turn steps on two numbers: a per-request mean of −0.278 s against a −0.3 bar on
one half, and the worst cold pick's +0.52 s against a +0.3 bar. A user feels the whole agent session, not one class.

**Definition.**

- A session is one fixture task chain: 1 first request + N tool turns + M user turns. Session J has N = 3–9, M = 2;
  in general N ≈ 2–5 × M.
- ΔS = Σ over the session's requests of (TTFT_arm − TTFT_base), from the **paired chain re-send** (same prompts, same
  order, open loop, fresh boots), **plus p_cold × Δcold**.
- Δcold is the cold-start cost of a multi-turn prompt: the mean K − KL over the cold picks.
- p_cold = 1 is conservative: every session pays one cold multi-turn prefill. Production restores most first
  requests.

**Pass (all of):**

1. Mean ΔS ≤ −max(0.5 s, 10 % of the base session Σ TTFT) on **each** half.
2. No single session has ΔS > +0.2 s.
3. Pathological cold start: the worst measured cold cost (many-clip solo) ≤ the mean |ΔS| of the half. A session
   that pays it still nets ≥ 0.
4. Unchanged guards: the identity gates of the option, C1 / C6 / prime within ±8 %, the other client's C2 p95
   ≤ 0.34 s, no Xid.

**Turn steps (session J) under this criterion:**

| Half | Session | Base Σ TTFT s (L-pair) | ΔS chain s | + Δcold (mean +0.318, worst +0.516) |
|---|---|---:|---:|---|
| a | `plan-configurator-state` | 10.49 | −1.96 | −1.64 (worst −1.44) |
| a | `plan-fastapi-review` | 9.36 | −1.67 | −1.35 (worst −1.15) |
| b | `plan-dashboard-spec` | 7.84 | −2.35 | −2.03 (worst −1.83) |
| b | `plan-rust-async` | 6.51 | −1.75 | −1.43 (worst −1.23) |

Results against the rules:

| Rule | Half a | Half b | Result |
|---|---|---|---|
| 1. Mean ΔS with p_cold = 1 | −1.50 s (−15 % of 9.93) | −1.73 s (−24 % of 7.18) | **pass** |
| 2. Worst session | −1.15 s (worst cold pick included) | – | **pass** |
| 3. Pathological cold vs mean session gain | 7-clip solo +1.83 s vs 1.81 s: fails by 0.02 s | 1.83 vs 2.05 s | Half a is at noise level. With rank 1 the 7-clip cost falls to ~+0.8–1.1 s, a clear pass |

So under the session criterion turn steps would have **passed** rules 1–2. They miss rule 3 on one half by 0.02 s,
where the class rule rejected them. In class terms, ΔS(N, M) = Δfirst + Δcold + N·Δtool + M·Δuser, with session J's
paired class means (tool −0.55 s, user −0.08, first +0.01, cold +0.32):

- M = 2, N = 4: **−2.05 s**;
- M = 2, N = 10: **−5.38 s**.

**Projected sessions** (N = 4, M = 2, class means of §2.4 at ρ 0.5; base = production L, Σ 7.99 s; cold clips
charged at ~+0.15 s each with rank 1):

| Arm | Session Σ TTFT s | ΔS s |
|---|---:|---:|
| Rank 1 alone | 6.78 | −1.21 |
| Turn steps + rank 1 | 4.73 | −3.26 |
| + (b) exact replay, fixture gaps | 3.58 | −4.41 |
| + (b), replay fits the gap | 2.24 | −5.75 |
| + (a) own snapshot | 1.76 | −6.23 |
| vLLM (7 × ~0.21 s) | ~1.5 | – |

## 4. Recommendation

1. **Build rank 1** (`WW_COLD_RESIDENT_FIRST`, with `probe` and the counters). Bracket it first, in one boot with
   runtime flips ([plan](../../benchmarks/harness/plans/turn-ttft-round2.md) phase 1). It is expected bit-exact and
   lowers every narrow step by ~0.12–0.17 s, including turn-step clips. Add the ring / LFU arm (rank 2) in the same
   session.
2. **Re-bracket `WW_PREFIX_TURN_STEPS=1` on top of rank 1** under the session criterion (same session, runtime flip;
   the restores are already exact and complete).
3. **Then build (b), the exact own-output replay with end clips**, on the turn-step machinery: end clips in
   `prefix_turn::clips`, replay target E_k, no 32,768 cap for output-only replays, length stops included, delta
   snapshots, a `solo` mode. It keeps the engine's restored = cold rule. It is never worse for the session itself,
   and covers the 1.1–1.4 s user turns whenever the user takes longer than the replay.
4. **Build (a) as an opt-in arm**, measured for quality, not identity. Promote it only on the user's decision to
   accept a new output class (vLLM's trade). It is the only option that reaches vLLM-like all-class TTFT (0.20 s) at
   the fixture's 0.25–0.5 s user gaps and at C ≥ 2 without p95 risk.

## 5. Kill rules

- **Rank 1:**
  - any planning greedy hash, guard digest or decode-step count differs from flag off (it is meant bit-exact; there
    is no quality fallback);
  - narrow-step (128–1,024 rows) MoE median falls by < 20 %;
  - the measured ρ is < 0.3;
  - C1 / C6 / prime / 25k outside ±8 % of session J's L receipts;
  - any Xid.
- **Rank 2:** prime VRAM margin < 1.4 GiB, any OOM or scratch-recovery event at six 404k, or no gain on top of
  rank 1.
- **Turn steps re-bracket:** the session criterion (§3) on both halves, plus session J's identity gates (flag off =
  `2bb91304ddcd`, restored = cold, B-pair = B).
- **(b):**
  - a restored request differs from its cold re-send under end clips;
  - end-clip restores < 60 % of eligible responses;
  - the session criterion fails;
  - the other client's C2 p95 > 0.34 s with the replay on (then `solo` only, and re-measure).
- **(a):**
  - two fresh-boot chain re-sends differ (nondeterminism);
  - chained-GSM8K accuracy is outside the flag-off result ± 2 points (200 questions), or the answer flips are
    asymmetric (more than 2:1 against);
  - a needle after the model's own summary is lost;
  - any tool-call parse error on the planning fixture;
  - own-snapshot hit rate < 70 % of follow-on requests.

## 6. Risks and unknowns

- ρ is estimated, not measured. Below ~0.3, rank 1 saves < 80 ms and turn steps stay marginal. The `probe` arm settles
  it in the first 10 minutes.
- Rank 1 changes which stream runs a resident cold expert's rows: the main-stream hot group grows and the side stream
  shrinks. Arithmetic should not change (§1.2). If a hash changes, the cause is a GEMM or scratch choice keyed to
  group size. Stop and bisect with `probe`.
- Peek without stamping keeps the LFU's eviction order as today. A stamping variant might raise ρ later, but
  changes decode residency: decide on counters.
- (a) and (b) assume the client re-sends the generated tokens. Clients that drop `reasoning_content` from the
  history (DeepSeek's API guidance) re-send neither, and neither option helps (nor does vLLM).
- Tool-call re-rendering (generated DSML tokens vs the template's rendering of the parsed call) could miss at the
  call. The hit counters decide; vLLM's 287–441 rows suggest the re-render matches to within a few blocks.

## 7. Reproducing the numbers

All from `benchmarks/results/agents/session-j-20261211/`:

- **Steps:**
  - parse every `prefill-timing pos=` line of `*/*.engine.log.gz` into key=value fields (the `*_x1000_ms` fields
    are counts);
  - drop run `qmt`;
  - bucket by `rows` and take medians (§1.1);
  - fit `moe_ms` on `cold_hits_x1000_ms` for 128 ≤ rows ≤ 1,100 (n = 135), and `log(cold)` on `log(rows)` over the
    same steps.
- **Requests:**
  - `rows[]` of each task record in `{L,B,L-pair,B-pair,I,R}/*.jsonl` (`class`, `prompt_tokens`, `engine_restored`,
    `output_tokens`, `prev_finish`, `tool_s`, `ttft_s`);
  - join to steps on (boot, step, `prompt=`);
  - previous output = the preceding row's `output_tokens` in the same task;
  - new message = prompt − previous prompt − previous output.
- **Sessions:** Σ `ttft_s` per (step, task) of `L-pair` / `B-pair`. K − KL from the report's cold table.
- **ρ:** the 33–63-row bucket's `uploads_x1000_ms` per boot (B 204, L 356) against `237.4 × 50^0.289`.
- **LFU room:** `/metrics` `expert_cache.capacity` 12,902; cold plan 4,900 experts (`plans/cold-local.json`).

## 8. Measured (session L, 2026-12-11)

GPU session on `white-whale:a4421c3`; full record: [session L report](../../benchmarks/reports/session-l-20261211.md).

**Section 1 against the measurement:**

| Item | Estimated here | Measured |
|---|---|---|
| Identity of rank 1 | bit-exact expected | Bit-exact. GPU test: 0 differing elements in 8 configurations. Every session hash (planning, chains, cold picks, multi-turn GSM8K, prime, coding prime, C1) equals flag off |
| ρ on narrow steps | 0.5–0.7 | **0.86–0.87** on turn-step tails (tool turns route to the experts decode just used); 0.50 on flag-off narrow steps; 0.36–0.38 on 8–12k chunks |
| ~512-row step | 294 → 124–172 ms | 297 → 149 ms (385–640 rows). All 128–1,024-row steps: 266 → 123 ms median, MoE 214 → 73 ms |
| Wide chunks | little gain (compute-bound) | 1,056 → 909 ms on 8–12k chunks (MoE 749 → 599). The six-404k prime is flat (186.7 s) |
| 7-clip cold prompt | +0.8–1.1 s | +0.96 s (without rank 1: +1.81 s) |
| Rank 2 | ρ +~0.06 | +322 LFU slots, no TTFT gain (tool +0.005 s, user −0.016 s): rejected |

**Session criterion (section 3), turn steps + rank 1 against production, mean ΔS per session:**

| Seed | Half a | Half b | Worst session |
|---|---|---|---|
| 20261210 | −2.41 s (−32 %) | −2.80 s (−39 %) | −2.24 s |
| 1000 | −5.21 s | −5.17 s | – |

- All three rules pass on both halves.
- So do the increments: rank 1 alone −0.88 / −0.98 s; turn steps on top of rank 1 −1.53 / −1.82 s.

**Section 2.4's projection:**

| Class | Projected (B + rank 1, ρ 0.5) | Measured, seed 20261210 | Measured, seed 1000 |
|---|---|---|---|
| `tool` mean / median | 0.407 / 0.253 s | 0.449 / 0.221 s | 0.310 / 0.235 s |
| `user` mean | 1.167 s | 1.477 s | 0.634 s |

User turns still carry their ~8–12k-row tails: options (a) and (b) remain the next work.

**Not foreseen.** Turn steps give multi-turn prompts a new cold schedule, so 5 of the 6 coding-prime prompts of the
harness (each with one clip) change their greedy text. The harness pins `WW_PREFIX_TURN_STEPS=0` to keep its
flag-off references (`benchmarks/harness/lib.sh`).

## 9. Measured (session N, 2026-12-11): option (b)

GPU session on `white-whale:c47ad99`; full record: [session N report](../../benchmarks/reports/session-n-20261212.md).
Option (a) was not run (review H1).

**Section 2.3 (b) against the measurement:**

| Item | Expected here | Measured |
|---|---|---|
| Identity | exact (the replay runs the next prompt's cold steps) | Exact: restored at E = cold re-send (sha, 599 = 599 decode steps); the cold plan contains the replay's step |
| Clients re-send the generated tokens | assumed when the length check passes (§2.4) | Claude Code 9/10, omp (anthropic) 11/12 token-exact; omp (deepseek) 9/12 (an empty reasoning comes back as `" "`); Codex 3/18 (drops the reasoning) |
| User TTFT, replay fits the gap | 0.270 / 0.209 s mean / median | Closed loop with a 2 s user think time: 0.706 / 0.236 s (greedy), 0.339 / 0.232 s (T 1); W 1.534 / 1.529 and 1.486 / 1.450 |
| User TTFT at the fixture's gaps | 0.831 / 0.981 s | ~3 ms user gap: median 1.15 s (6/8 restore at E but wait for the replay step) |
| "The session never loses" | a request waits at most for the rest of a step it would run itself | Holds only when the prompt extends the rendering. On re-sends that do not (session J's recorded chains, Codex) the arrival waits for a step it cannot use and runs it again: sessions +0.28 to +2.41 s |
| Replay step | up to a chunk, ~1.0 s | 135–195 ms (≤ 896 rows), 883–897 ms (8,192), 1,243 ms (12,288) |

**Not foreseen.**
- Short outputs replay too (`end_clip=0`), but their E is a step end of the next prompt only when that prompt ends in
  E's block. Otherwise the replay is idle time only.
- Under six concurrent sessions the engine is rarely idle: 3 of 23 replays started. The foreground end-clip stores
  still give 10 restores and +46 % disk writes.

**Next for (b):**
- A per-conversation confirm: replay only after a matched rendering.
- No waiting on a replay whose rendering the arriving prompt does not extend.
- `" "` reasoning treated as empty.
- Re-bracket with the closed-loop user-delay protocol.

## 10. Round 3 built (branch `feature/own-output-r3`, 2026-12-11, CPU only)

Built on `origin/main` `0dbca445` after session N (§9) and the review's §7; not on a GPU yet. Everything is behind
`WW_IDLE_OWN_OUTPUT` (flag off: no key, no check, no rendering change); the replay's compute is unchanged, so the
§2.5 identity argument and the plan-equality test still hold. GPU bracket:
[plan phase 3](../../benchmarks/harness/plans/turn-ttft-round2.md#6-phase-3-round-3-separate-session-after-its-build).

| Fix (§9 "Next") | Built | Settings |
|---|---|---|
| Per-conversation confirm | `own_output::Conversations`: state `unknown`, `matches` or `mismatches(n)` per conversation, checked at every admission by key, replay or not | `WW_IDLE_OWN_OUTPUT_FIRST` = `0` (default: wait for proof) or `1` |
| No waiting on a useless step | Cold steps never split; long-step replays start only while their conversation is alone; admissions classified as handoff or preemption; per-request wait | `WW_IDLE_OWN_OUTPUT_STEP_ROWS` (default 1,024; 0 = no bound) |
| `" "` reasoning as empty | Whitespace-only reasoning of a re-sent assistant turn renders as an empty one (`chat.rs` `blank_reasoning_as_empty`) | the flag itself |
| Review M1 (RAM churn) | Budget of replay snapshots not yet used by their next turn | `WW_IDLE_OWN_OUTPUT_RAM_WATERMARK` (default 50 %; 0 = no check) |
| Review G-b3 (observability) | `skipped_by_reason`, `preempted`, `handoffs`, `waits` / `wait_ms` / `wait_max_ms`, `resends_matched` / `resends_mismatched`; `requests[].own_output_wait_ms` | – |

### 10.1 The conversation state machine

- **Identity** is the prefix tier's own key chain (`PrefixCache::chunk_keys`, fixed span 128). A conversation is
  anchored at its last finished prompt's last 64-token block below the final token:
  - every later prompt of the conversation starts with those tokens;
  - a client that drops the reasoning changes only the generation prompt's last token, which the anchor excludes;
  - a shared system prompt is not a shared conversation (the anchor covers the whole prompt);
  - up to 64 conversations, the oldest finish falls out; a schedule change (turn steps, end clips) clears the table.
- **Finish:** `virtual_next` renders the prediction as before; its end block E and the key of its first E tokens are
  recorded under the conversation, whether or not a replay will run.
- **Admission check:** one hash pass over the prompt up to the furthest tracked position. The conversation is the
  entry with the longest anchor the prompt holds. A prompt longer than that conversation's last prompt is a re-send:
  it **matches** when its first E tokens hash like the prediction's (exactly the condition for a restore at E), else
  it is a **mismatch**. A retry (not longer) changes nothing.

| State | Replay of the next finish | Then |
|---|---|---|
| `unknown` (first turn) | only with `WW_IDLE_OWN_OUTPUT_FIRST=1` (else `skipped_by_reason.unproven`) | the next admission checks the prediction |
| `matches` | yes | a mismatch: `mismatches(1)` |
| `mismatches(n)`, proven before, n < 2 | yes (Claude Code's `cd <cwd> &&` drop, 1 in 10, costs no replay) | a match: `matches` |
| `mismatches(n)`, never proven or n ≥ 2 | no (`skipped_by_reason.mismatch`) | a match: `matches` |

Per client class (unit test `conversations_prove_their_clients_at_admission`): an exact client (Claude Code, omp's
anthropic route) replays from its second turn; Codex (reasoning dropped) never, or only its first turn with `FIRST=1`.

### 10.2 Waiting: the step is never split

- **Why not split.** A replay step is a cold step of the next prompt:
  - its rows and horizon decide the decoder skip, the DSpark observe rows and the bounded-replay rows (`plan_step`);
  - the head-parallel (≤ 128 rows) and expert (`WW_FULL_TAIL_ROWS`) paths follow the row counts;
  - a split adds a step end the next prompt's cold prefill does not have: another cold schedule, which session L
    showed changes greedy texts (§8, "Not foreseen": one extra clip changed 5 of 6 coding-prime texts).

  The unit test `the_step_bound_uses_the_cold_steps_and_never_splits_them` checks both halves: the rows
  `replay_step_rows` computes for the bound are the next prompt's cold steps, and a split at the bound is not the cold
  schedule.
- **What the bound does instead.** A replay whose largest step exceeds `WW_IDLE_OWN_OUTPUT_STEP_ROWS` starts only if
  its conversation is alone: it is proven (a re-send matched at least once; with `FIRST=1` an unproven conversation
  never takes this exception, review r3), it finished with no other session resident or waiting, and nothing was
  admitted since (else `skipped_by_reason.step_rows`). Short-step replays (≤ 1,024 rows, ~200 ms in session N) run for every proven
  conversation.
- **Preemption.** The model thread runs a replay step synchronously and admits only between steps, so an arrival
  waits for at most the step in flight (and, on a replay's first step, its restore). At the admission the running
  replay is dropped:
  - a **handoff** when the arriving prompt extends the replay's rendering: it restores at the replay's stores and runs
    the remaining steps itself, the same cold steps, so finishing the replay first saves nothing ("wait only if the
    remaining replay is shorter than its own prefill" is therefore always "do not wait");
  - a **preemption** otherwise.

  The wait is measured per request from its arrival to the step's end (`requests[].own_output_wait_ms`; totals
  `waits`, `wait_ms`, `wait_max_ms`).
- **Overlap on a second stream** (the request prefilling while the replay's step finishes) is not built:
  - steps run on one prompt lane, and the stores need the step's state on the model thread;
  - a second lane (`WW_PROMPT_LANES=2`) makes the grid, and with it the turn-step schedule, inert;
  - two concurrent prompt steps need a second set of prompt-sized transients that the memory budget does not hold.

  The proof and the bound make the wasted step rare instead.

### 10.3 Re-send normalisation, RAM budget, `solo`

- **Whitespace-only reasoning** (`" "`, `"\n"`, …) in a re-sent assistant turn renders as an empty one.
  - The OpenAI and DeepSeek fields (`reasoning_content`, `reasoning`), Anthropic `thinking` blocks and Responses
    reasoning items all reach the same `Message::Assistant`, so one rule covers every wire.
  - The engine itself generated `<think></think>` for an empty reasoning, so omp's deepseek route now matches.
  - A model whose own reasoning is whitespace only (rare), re-sent faithfully, now misses: a lost replay only.
  - Claude Code's dropped `cd <cwd> && ` prefix is other tokens: left as a miss.
- **RAM budget.** Replays store full snapshots, RAM tier only.
  - A replay is skipped when the snapshots of replays whose next turn has not arrived yet, plus its own
    (`AttentionState::snapshot_bytes` per store point), would exceed the watermark share of `WW_PREFIX_RAM_MIB`
    (`skipped_by_reason.watermark`).
  - A conversation's snapshots leave the budget at its next admission (served or missed) or when the tier evicts them.
  - At 400k tokens (~0.7 GB per snapshot) and the production 6 GiB tier, four pending replays fit under 50 %.
  - The foreground end-clip stores (+46 % disk writes at six sessions, §9) are unchanged: they serve every client
    whose history is self-consistent, Codex included.
- **`solo`:** a replay is queued only for a response that finished alone, and any admission drops every waiting
  replay; the proof and the RAM budget apply as under `1`; the step bound never fires (a queued `solo` replay is
  alone until an admission drops it). `skipped_by_reason.busy` counts queued replays dropped before they ran (both
  modes).

### 10.4 Harness

- `tools/app_build.py --user-delay S` (session N's `ud_app_build.py` think time) and `--resend exact |
  drop-reasoning | space-reasoning` (Codex-like and omp-deepseek-like clients); rows carry `own_output_wait_ms`.
- `turn_ttft.py closed-loop` (one closed-loop run) and `closed-pair A B [--max-session-delta S]` (per-class TTFT,
  ΔS per session, B's waits; exit 5 over the gate); `turn_ttft.sh` steps `ud1 ud2 udt1a udt1b udt2a udt2b udc6` with
  `USER_DELAY=` and `RESEND=`.

### 10.5 Tests (CPU)

- `cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: 657 unit tests pass (8 new: the state
  machine per client class, identity by key chain, eligibility, the RAM budget, the step bound on the cold steps and
  the non-split, the wait overlap, handoff versus preemption, whitespace reasoning on four wires), 114 ignored; the
  existing own-output tests (plan equality included) unchanged and green; the runtime-flag tests cover the three new
  flags. Integration tests 6 + 14; `ww-top` 21 (fixture regenerated for `requests[].own_output_wait_ms`).
- Python: 333 tests pass, 5 skipped (3 new: user delay and re-send modes, `closed-loop` arguments, `closed-pair` and
  its gate).

## 11. Measured (session P, 2026-12-11): round 3

GPU session on `white-whale:70dfce5` (`perf/prefill-round3` = `origin/main` `70dfce51`); full record:
[session P report](../../benchmarks/reports/session-p-20261212.md). Arms W, E and EF (E + `WW_IDLE_OWN_OUTPUT_FIRST=1`
at boot), closed loop, same step order per boot ([plan §6.1](../../benchmarks/harness/plans/turn-ttft-round2.md#61-session-p-amendments-2026-12-12-before-gpu-time)).

**Section 10 against the measurement:**

| Item | Expected (§10) | Measured |
|---|---|---|
| Proof per conversation | an exact client replays from its second turn; Codex never | Exact: `resends_matched` 117, `resends_mismatched` 47 (the drop-reasoning steps); Codex-like steps: `replays_started` 0, `waits` 0, skipped `unproven` + `mismatch` = the finished responses |
| Bounded waits | at most one ≤ 1,024-row step (~200 ms), longer only while alone | 220–292 ms on bounded steps; 496, 817, 971 ms with no user think time, one of them a new task's first request behind the previous task's long-step replay (alone exception) |
| Mixed clients (review M4) | the mismatching client unaffected | 0 waits on E and EF; user mean within ±5 % of W, sessions lower |
| RAM watermark | skips under load | 0 watermark skips; the RAM tier is at its 6 GiB cap from the fourth step on, filled by foreground stores |
| `FIRST=1` | first-turn replays for exact clients | None: the first replay after an 8k-token answer is an 8k-row step, above `STEP_ROWS`, and the alone exception needs proof (review M2). EF = E within ±3.2 % |
| User TTFT (exact client, 2 s think time) | ~0.23 s as in session N's round 2 | Median 0.24–1.22 s (W 0.57–1.55 s); ≤ 0.30 s on 1 of 8 runs |

**Not foreseen.**
- In this fixture half the user turns are a conversation's first re-send. Turn 0 of the planning tasks often ends in
  a length stop with no tool round trip, so turn 1 is the proving turn and recomputes the answer as on W. Round 2
  replayed those turns without proof, hence session N's 0.23 s.
- After an 8,192-token answer the replay needs ~17.6k rows from the 36,864 restore point: above
  `WW_IDLE_OWN_OUTPUT_MAX_ROWS` (16,384), `replays_capped`. Both arms then restore at 36,864, not at the previous
  prompt's `last_prefix` (the length-stop re-render, §2.1).

**Next for (b):**
- `WW_IDLE_OWN_OUTPUT_MAX_ROWS` 24,576.
- A fixture whose first turns end in tool calls (the tool round trips prove the conversation before its first user
  re-send).
- A request-matched session criterion: medians of n = 4 user turns are dominated by text divergence (`udt2b`
  +1.08 s: a length stop on E where W's text made tool calls).
- Separately, the restore after a length stop (arm-independent, ~1 s per such turn).

## 12. Round 4 built (branch `feature/own-output-r4`, 2026-12-11, CPU only)

Built on `origin/main` `f1568577` after session P (§11); not on a GPU yet. Everything stays behind `WW_IDLE_OWN_OUTPUT`;
the replay's compute is unchanged, so the §2.5 identity argument and the plan-equality test still hold. GPU bracket:
[plan §7](../../benchmarks/harness/plans/turn-ttft-round2.md#7-round-4-separate-session-after-its-build).

| §11 "Next" | Built |
|---|---|
| `MAX_ROWS` 24,576 | `WW_IDLE_OWN_OUTPUT_MAX_ROWS` default 16,384 → 24,576 (two 12,288-row chunks). `WW_IDLE_OWN_OUTPUT_STEP_ROWS` still decides per cold step within the cap |
| Proof costs the first re-send | The prompt proof (§12.1): a conversation whose first finished prompt already shows a re-sent reasoning in a tool-call turn is credited before any re-send is checked. `FIRST` unchanged |
| A fixture whose first turns end in tool calls | `tools/app_build.py --tasks planning-tools` (§12.4) |
| A request-matched criterion | `turn_ttft.py closed-pair --matched` (`matched_compare`, plan §7) |
| The restore after a length stop | Explained, nothing to store (§12.3) |

### 12.1 The prompt proof

**Rule** (`own_output::resent_reasoning_in_tool_turn`, on token ids). The prompt holds a history assistant turn of
this shape, with no `<｜User｜>` or `<｜Assistant｜>` inside it:

`<｜Assistant｜><think>` R `</think>` [text] `｜DSML｜`… (a tool-call block) … `<｜end▁of▁sentence｜>`, with R at least
one token.

This is the structure the engine generates. The chat template re-renders it token for token when a client returns the
reasoning. It is read from the prompt alone, so no prediction is needed.

**Where it applies** (`Conversations::finish`, `Standing`, `eligible`, `alone_at_finish`):
- **Scope:** only while the conversation is `unknown` and not yet hinted, and only while no other hinted
  conversation still waits for its first checked re-send (review r4 F1, §12.6). The scan runs over the finished prompt
  at every finish that meets these conditions: for a linking client once, at its first finish; for a client whose
  requests never link, at every finish while no hint is outstanding. Counter: `/metrics` `own_output.prompt_proofs`.
- **Effect:** the first finish is queued as if proven (`hinted`), long steps included while the conversation is alone.
  `FIRST` keeps its meaning (replay without any evidence).
- **The first checked re-send decides.** A match: `matches`, proven. A miss: `mismatches(1)` and never proven, so no
  further replay until a later re-send matches. The prompt proof never sets `proven`.

**Which conversations it reaches.** The prompt proof can only fire on a request whose history already has an
assistant tool-call turn:
- A conversation the engine first sees mid-way: the planning fixture's 40k frozen history, a resumed client session,
  a restart, an eviction from the 64-entry table, a schedule change.
- Not a fresh conversation's first request (no history). There the tool round trip is the earlier proof: request 1
  is a re-send of request 0's tool call (§12.4).
- In session P's planning fixture every task's turn 0 carries the frozen history: turn 0 is credited, its 8k-token
  answer replays while the client thinks, and turn 1 restores at E. Round 3 made turn 1 only prove the conversation:
  that was half the user turns.

**Why each part.** Each part of the rule keeps a client class out:

| Part | Excludes |
|---|---|
| R non-empty | Codex and every client that drops the reasoning: `<think></think>` with tools offered. A whitespace-only R renders empty while the flag is on (`blank_reasoning_as_empty`) |
| `<think>` right after `<｜Assistant｜>` | Thinking off (`<｜Assistant｜></think>`) |
| A tool-call block before the end | Requests without tools, where the template drops every reasoning before the last user text, and answer-only turns. The block is a control token, so it cannot come from message text |
| Closed by `<｜end▁of▁sentence｜>` with no `<｜User｜>` / `<｜Assistant｜>` inside | The generation prompt at the end and anything outside the assistant turn |

The real template is checked per wire in `chat.rs` `the_own_output_prompt_proof_reads_the_rendered_template`:
- true: OpenAI `reasoning_content`, the DeepSeek route's `reasoning`, Anthropic `thinking`, a Responses reasoning
  summary;
- false: Codex (dropped), Responses with only encrypted reasoning, a whitespace reasoning with the flag on, thinking
  off, no tools.

**False-positive analysis.** A false positive is a prompt that passes the rule but whose next re-send does not match
the prediction.

| Case | Why it passes | Cost |
|---|---|---|
| A client that returns the reasoning but re-serialises something else: tool-call arguments, a trimmed reasoning, Claude Code's dropped `cd <cwd> && ` | R is present | One replay, then `mismatches(1)`, never proven: no more replays |
| A recorded or foreign history: another engine's reasoning, a scripted chain (session N's recorded chains) | The structure is there; the text is not the engine's | One replay; the scripted next turn misses |
| A Responses client that returns a reasoning **summary** | The summary renders as R | One replay unless the summary is the engine's own reasoning text |
| The synthetic frozen history in `app_build.py` | Synthetic reasoning, re-sent by an exact client | None: an exact client re-sends the engine's own turns exactly too |

**Bound and Codex.**
- **Bound:** at most one wasted replay per conversation for a client whose requests link to their conversation
  (`FIRST=1`'s bound, but only for clients whose prompts show a re-sent reasoning), and engine-wide at most one
  credited conversation waiting for its first check at a time (§12.6). A client that re-sends the reasoning but
  changes earlier tokens (prunes old tool results, moves a system block) never links, so each of its requests is a new
  unknown conversation: it gets one hinted replay, then none while that hint stays unresolved (until the entry leaves
  the 64-entry table).
- **What a wasted replay costs:** idle GPU time, plus at most one step of waiting for an arrival during it.
  - A ≤ 1,024-row step: ~0.2 s.
  - A credited long step runs only while the conversation is alone, so the arrival is almost always its own next
    prompt. A miss is a preemption: up to one step, ~1.1–1.3 s at 12,288 rows.
- **Codex:** never re-sends a reasoning, so its prompts never pass (0 `prompt_proofs` is a gate, plan §7). The
  fixture's Codex-like client now drops the frozen history's reasoning too (`app_build.py resent_history`); before,
  it re-sent that history with reasoning, which no Codex does.

### 12.2 `MAX_ROWS` within the step bound

- The cap bounds the replay's total rows (E − restore); `STEP_ROWS` bounds its largest cold step, as before.
- A replay after an 8,192-token length stop that crosses a chunk multiple: 17,536 rows in steps of 12,288 + 5,248
  (§12.3). It now passes the cap. Its 12,288-row step is above 1,024, so it starts only for a credited conversation
  that is alone.
- Above 24,576: a single response longer than ~2 chunks, or a restore more than two chunks back. These stay capped.

### 12.3 The restore at 36,864 after a length stop: the chunk grid

Correction to §11 and the session P report, which attributed it to the length-stop re-render (§2.1). Session P W
`ud1`, `plan-configurator-state` (log `W/ud1.engine.log.gz`):

| Turn | Prompt | Previous `last_prefix` | Restore | Why |
|---|---:|---:|---|---|
| 0 | 37,944 | – | – (cold) | |
| 1 | 46,221 | 37,888 | `turn` 37,888 | Same last full chunk (36,864): 37,888 is a clip of turn 1's cold schedule |
| 2 | 54,477 | 46,208 | `grid` 36,864 | Crosses 49,152 |

Turn 2 is the case in question:
- Its cold schedule runs [36,864, 49,152) as one full-chunk step, and clips exist only above `last_compute` = 49,152.
- So 46,208, and every point between 36,864 and 49,152, is not a cold step end. A restore there would not be cold
  (round 55).
- The furthest exact restore is 36,864.

What the cause is not:
- **Not a missing store.** Turn 1 stored at 46,208. Turn 2 cannot use any store in that range under the cold
  schedule.
- **Not the `</think>` append.** The client re-sent the length-stopped reasoning with the template's `</think>`, token
  for token (turn 2's prompt is exactly turn 1's rendering plus the next message).
- **Not the length stop as such.** A next prompt that stays in the same chunk restores at the previous `last_prefix`
  (turn 1).

Frequency: an 8,192-token answer plus a ~85-token message crosses a 12,288 chunk multiple in ~2 of 3 turns.

Consequences:
- **W:** keeps recomputing ~17.6k rows (~2.0 s instead of ~1 s). Restoring at 46,208 would need a step end there in
  the cold schedule, i.e. turn clips inside full chunks. That is another cold schedule for every long prompt (new
  greedy texts, like a turn-step gap change). Not built; reopen if the turn-steps schedule is ever revised.
- **E:** the replay runs exactly turn 2's cold steps from 36,864 to E (54,400, an end clip of turn 2), which 24,576
  admits (§12.2).

Unit test: `the_restore_after_a_length_stop_is_the_chunk_grid` (these numbers, end clips on and off).

### 12.4 Fixture: `--tasks planning-tools`

- The four planning tasks as `<id>-tools`, with their own projects. The first user turn is prefixed with `TOOLS_FIRST`:
  call the run tool with `ls -la` and nothing else before planning (canned result: empty output). Turns 1–2 and the
  canned results are unchanged; the planning set's frozen hash is unchanged.
- Each task's first request ends in a short tool call, so the tool continuation is the conversation's first re-send:
  the proof comes before the long answer. This also holds without a frozen history (`--history 0`), where the prompt
  proof has nothing to read.
- `turn_ttft.py` halves `h1t` / `h2t`; `turn_ttft.sh` takes them via `TASKS=`.

### 12.5 Tests (CPU)

- **Rust** (`cargo test --release --locked --features recipe-prefill,flashinfer-prefill`): 671 unit tests pass, 117
  ignored; integration tests 6 + 14 (1 ignored). New:
  - `the_prompt_proof_reads_a_resent_reasoning_in_a_tool_call_turn` (token-level positives and negatives);
  - `the_prompt_proof_credits_a_conversations_first_finish_only` (exact, a hinted client whose re-sends miss, Codex;
    the scan skipped once hinted);
  - `the_restore_after_a_length_stop_is_the_chunk_grid`;
  - `chat.rs` `the_own_output_prompt_proof_reads_the_rendered_template` (ten clients and wires).

  Updated: the eligibility test (hint cases), the flag defaults (24,576) in `flags_parse_strictly` and
  `runtime_flags/tests.rs`.
- **Python** (`python3 -m unittest discover -s tests -p 'test_*.py'`): 338 tests pass, 5 skipped (4 new).
  `test_app_build.py` gains `test_planning_tools_set` and `test_drop_reasoning_drops_the_history_reasoning_too`
  (the frozen-prompt hash now covers the default and planning sets only); `test_turn_ttft.py` gains `MatchedCriterion`
  (2 tests).

### 12.6 Review fixes (2026-12-11, round 4 review `docs/notes/own-output-r4-2026-12-12-review.md` on `review/own-output-r4`)

- **F1 (unlinked clients).** `Conversations::finish` calls the prompt proof only when no other conversation is hinted,
  still `unknown` and waiting for its first checked re-send. One outstanding hint engine-wide: a never-linking client
  gets one wasted replay, not one per request (a long step while alone, and replay snapshots in the watermark budget
  that its next admission never releases). Several resumed sessions starting at once are credited one after the other
  (each after the previous one's first re-send was checked). Test
  `a_client_that_never_links_gets_one_hinted_replay` (three unlinked requests: one replay; the deferral; the cap
  released by a checked re-send, match or miss).
- **F2.** Plan §7 step 2b: the `planning-tools` halves with `HISTORY=0`, where the prompt proof has nothing to read and
  only the tool round trip proves the conversation (the fresh-session mechanism).
- **F5.** §12.1 no longer says the scan runs once per conversation.

## 13. Measured (session R, 2026-12-12): round 4

GPU session on `white-whale:32cd104` (`perf/prefill-round3` = `origin/main` `32cd104d`: round 4 with the review fixes F1,
F2, F4, F5); full record: [session R report](../../benchmarks/reports/session-r-20261213.md). Arms W and E, one cold boot
each, the plan §7 steps in the same order (E first for the review's first check).

**Section 12 against the measurement:**

| Item | Expected (§12, review) | Measured |
|---|---|---|
| Prompt proof on the frozen history | one per task, turn 0 replays ~8.3k rows, turn 1 restores at its end | `prompt_proofs` 2 per exact run (= tasks); `own-output replay tokens=46080 from=37888 rows=8192`; turn 1 restored at 46,080 (0.225 s) |
| No proof without history (F2) | `HISTORY=0`: `prompt_proofs` 0, the tool round trip proves | 0 / 0; matched user median 0.213 / 0.257 s (W 1.135 / 0.668) |
| `MAX_ROWS` 24,576 | the 17,536-row length-stop replay runs | runs (`from=36864 rows=17536`); `replays_capped` 0 on every step |
| Codex never proven | `replays_started` 0, `prompt_proofs` 0 | `prompt_proofs` 0; `replays_started` 0 on `udx1`, **2** on `udx2`: an empty-reasoning response (1 reasoning token) re-sent as rendered is an exact match, which proves the conversation; the next two replays (384 / 512 rows) missed |
| Mixed clients (F3) | a wait possible behind a long turn-0 step | one 161 ms wait behind a 576-row (bounded) replay admitted 10 ms after the drop-reasoning client's request arrived |
| User TTFT | ≤ 0.30 s matched | 0.215–0.274 s on 9 of 10 runs; `udt1b` 0.625 s on two matched turns (one conversation's first checked re-send mismatched, so it recomputed as on W) |
| Six sessions | replays skipped busy, sessions ± 8 % | 15 of 16 skipped `busy`; sessions −9.9 % to +1.8 %; user median 2.49 → 1.75 s; disk tier writes +46 % (8.70 → 12.68 GB) |

**Not foreseen.**
- The "Codex never matches" premise holds only while every response has a reasoning: a tool-call turn generated with
  an empty reasoning is re-sent identically by a dropping client. One such turn is enough to prove the conversation.
- The bounded-step rule bounds the wait, not its occurrence: a replay can be admitted between a request's arrival and
  its queueing.

**Next for (b), round 5:**
- Count a re-send as proof only when the predicted rendering carried a non-empty reasoning (else the conversation
  stays `unknown`).
- Before admitting a replay step, check for requests that arrived but are not yet queued (HTTP arrival counter or the
  tokenizer queue), or wait a short idle delay.
- Re-run only the Codex-like and mixed steps (`udx1`, `udx2`, `udm1`, `udm1s`) with W as the in-session control; the
  speed, load and identity results stand.

## 14. Round 5 built (branch `feature/own-output-r5`, 2026-12-12, CPU only)

Built on `origin/main` `75bf8657` after session R (§13); not on a GPU yet. It fixes the two cost gates session R
failed; everything else is round 4 unchanged (the replay's compute, the prompt proof, `MAX_ROWS` 24,576, the step
bound). GPU bracket: [plan §8](../../benchmarks/harness/plans/turn-ttft-round2.md#8-round-5-separate-session-after-its-build).

| Session R failure | Round 5 rule |
|---|---|
| `udx2`: a Codex-like client re-sent an empty-reasoning turn exactly; the match proved the conversation (2 replays) | An exact re-send proves a conversation only when the re-sent assistant turn carried a **non-empty reasoning**; an exact re-send of an empty-reasoning turn is **neutral** |
| `udm1`: a 576-row replay was admitted 10 ms after the drop-reasoning client's request arrived (161 ms wait) | No idle replay step starts while a generation request has **arrived but is not queued yet**; checked before every step |

The own-output replay on `ud1` that session R measured (8,192 rows, 37,888 → 46,080; turn 1 restored at 46,080 in
0.225 s) is kept as it is.

### 14.1 Proof only from a re-sent non-empty reasoning

**Rule** (`own_output::reasoned`, `Conversations::admit`):
- At a finish the prediction records whether its rendering re-sends a non-empty reasoning: the prompt opened the
  thinking segment (`<｜Assistant｜><think>`) and the first generated token is not `</think>`. A length stop inside
  the segment with at least one token counts; no output, `</think>` first, and thinking off do not.
- At the next admission an exact re-send of a prediction **with** a reasoning moves the conversation as before
  (`matches`, proven). An exact re-send of a prediction **without** one is neutral: the state does not move, and the
  conversation stays `unknown` if it was. A miss is a miss either way.
- A hinted conversation (§12.1) keeps its credit through a neutral re-send; its first informative re-send decides.
- Counter: `/metrics` `own_output.resends_neutral` (counted in neither `resends_matched` nor `resends_mismatched`).

**Why it is enough.** The only re-send that tells an exact client from a dropping one is a turn with a reasoning:
Codex renders `<think></think>` for every history turn, which is exactly the engine's rendering when the reasoning
was empty. A whitespace-only reasoning counts as non-empty at token level, but no client's re-send can match it while
the flag is on (`blank_reasoning_as_empty` renders it empty), so it can only miss.

**Case of session R `udx2`:** turn 1 request 3 answered with `</think>` first (1 reasoning token, no text). Its exact
re-send is now neutral; the following re-sends drop a non-empty reasoning and miss, so the conversation is never
proven: 0 replays.

### 14.2 No replay step in front of an arriving request

**Mechanism** (`scheduler::Preparing`, `schedule_with_flags`):
- The HTTP handler of every generation request (not `count_tokens`) increments a shared counter on entry and
  decrements it right after its job is in the scheduler queue, or when it returns without one (bad request, 429).
- Before every idle replay step (the first of a replay and each later one), when an idle replay waits or runs, the
  model thread loads the counter. Nonzero: no step; it waits (1 ms ticks) for the queue or a flag change, and admits
  the request as soon as it is queued. Zero: it checks the queue once more, then runs the step.
- Counter: `/metrics` `own_output.yields` (deferral episodes; counted only with `WW_IDLE_OWN_OUTPUT` on, so a flag-off `/metrics` gains no `own_output` block from tool-replay deferrals).
- It also defers today's tool replays (`WW_IDLE_TOOL_PREFILL_MAX_TOKENS`), which share the idle slot.

**Race argument.** Handler: increment I, queue send S, decrement D, in program order; I and D are `SeqCst`. Scheduler
before a step: load L (`SeqCst`), then, only when L reads 0, `try_recv` R. For a request whose I precedes L:

| Order | What the scheduler sees |
|---|---|
| D after L | L reads ≥ 1: no step |
| D before L | L reads D's value or a later one, so D synchronizes with L; S is sequenced before D, so S happens-before R: R finds the job and it is admitted before any step |

So a step starts only when no request that reached its handler before L is still being prepared or waiting in the
queue. A request whose I follows L arrived after the decision and waits for at most the one step in flight (the
bounded-step rule, unchanged).

**Not covered:** the time between a request's headers (its `/metrics` arrival, the origin of `own_output_wait_ms`) and
its handler, i.e. the body read. On this host the clients are local (sub-millisecond); session R's case was 10 ms of
template and tokenizer work, which the counter covers.

### 14.3 Tests (CPU)

- **Rust** (`cargo test --release --locked --features recipe-prefill,flashinfer-prefill`): 694 unit tests pass, 119
  ignored; integration tests 6 + 14 (1 ignored). New:
  - `only_a_non_empty_reasoning_is_reasoned` (the rule on token ids, session R's `</think>`-first case);
  - `an_exact_resend_of_an_empty_reasoning_turn_is_neutral` (Codex-like clients with one and two empty-reasoning
    turns: neutral, then misses, never proven, no replay; exact clients proven by the first re-sent reasoning; a
    hinted conversation keeps its credit);
  - `api.rs` `a_request_being_prepared_preempts_the_next_replay_step` (a request arriving right after replay step 1
    and queued 50 ms later: no step between its arrival and its admission; control without the count: the remaining
    steps run in front of it).

  Updated: the `Check` literals (new `neutral` field) and the test engine's `finish` (the `reasoned` argument).
- **Python** (`python3 -m unittest discover -s tests -p 'test_*.py'`): 343 tests pass, 5 skipped (none new: the
  harness is unchanged).

## 15. Measured (session S, 2026-12-12): round 5, promoted

GPU session on `white-whale:34713c6` (`perf/prefill-round3` = `origin/main` `34713c6c`: round 5 with the review fix
F1); full record: [session S report](../../benchmarks/reports/session-s-20261213.md). Arms W and E, one cold boot each,
plan §8 steps (`ud1`, `udx1`, `ud2`, `udx2`, `udm1`, `udm1s`), E first; KE identity and one C1 guard.

**Section 14 against the measurement:**

| Item | Expected (§14, review r5) | Measured |
|---|---|---|
| First check | as session R | `prompt_proofs` 2, `replays_capped` 0, `from=37888 rows=8192`, turn 1 restored at 46,080 (0.236 s); length-stop replay `from=36864 rows=17536`, turn 2 at 54,400 (0.249 s) |
| §14.1 neutral re-send | `udx2`'s `</think>`-first turn no longer proves | `resends_neutral` 1, `resends_matched` 0, `prompt_proofs` 0, `replays_started` 0 on `udx2` (session R: 2 replays); `udx1` 0 as well |
| §14.2 arrival rule | no replay step in front of an arriving request | client 1 of `udm1` / `udm1s` never waits (session R: one 161 ms wait); `yields` 0 in every step: no arrival coincided with a pending replay, so the rule did not act |
| Exact-client waits | ≤ one step, own conversation | one per `ud1` / `ud2` (237.9 / 241.9 ms), each a handoff to the client's own multi-step replay started ~1 s before the arrival |
| Speed (regression) | session R's matched user median | 0.236 / 0.249 s against W 1.041 / 1.202 s (session R 0.227 / 0.251) |
| Identity | restored = cold | KE `plan-fastapi-review/2.0` cold sha `f448429daaeb` = restored; guard C1 3/3, 18.68 ms |
| F2 frequency | – | the planning fixture is thinking on throughout: 0 thinking-off conversations; 1 of 108 responses non-reasoned |

**Not foreseen.** Client 1's user median on `udm1` was +15 % (n = 4) with no wait on either arm. At T = 1 its
prompts on E were longer (375 / 1,067 computed rows against 159 / 581 on W); the one equal-prompt pair is +1 %. The
plan's ±5 % clause compares different texts at T = 1, so it is reported, not gated (review F3 replaced it with the
wait-cause rule).

**Promoted:** `WW_IDLE_OWN_OUTPUT=1` with the round 4 defaults (profile, `production.env`, rotation template). The
harness pins it to 0 (`lib.sh`) so turn-step runs keep the turn1 references. Open: F2 (thinking-off conversations get
no reuse), F4, F5, G-b3 disk writes at six sessions, and a GPU observation of `yields` > 0.
