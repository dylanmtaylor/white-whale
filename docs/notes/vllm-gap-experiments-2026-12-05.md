<!-- status: measured
conclusion: The E0–E4 experiment plan for the six-stream 404k gap; E3 (arena v2) promoted, the rest measured in the E-series entries.
link: ../../benchmarks/reports/e3-e4-20261205.md
-->
# Next experiments to close the vLLM gap (2026-12-05, afternoon)

Target: six-stream 404k coding decode, native ~299 tok/s (~100 ms per step after `WW_LAZY_CAPACITY=1`) versus vLLM 430 tok/s (66 ms per step, same tokens per step). Source of numbers: `benchmarks/reports/profile-coding-404k-20261205.md`, `alloc-flags-coding-20261205.md`, `arena-ab-20261205.md`, `vllm-gap-coding-20261205.md`.

## Where the remaining ~34 ms sit (per 404k step, untraced estimates)

| Block | ms | Status |
|---|---:|---|
| Host expert acquisition: `cudaFree` of reclaimed transients, event bookkeeping, host code | ~25 after lazy capacity (43 before) | lazy capacity removed `capacity()` on miss-free layers; ~456 of 704 allocations per step remain because 0.75 misses per layer leave ~21 layers running `capacity()` |
| Attention-phase `cudaMalloc` of per-step transients | ~11 | sizes change every step, so the pool misses |
| Owner-only attention + indexer while the peer idles | ~27 wall | two-home threading (branch ready) targets ~7 of it |
| 40 route read-back syncs | ~17.6 | includes genuine GPU wait; API overhead part unknown |
| Drafter host time | 7–9 | batch-select and owner pinning in qualification; rest is allocation churn and misses |
| Expert fetches: 29.9 per step (20.2 peer copies, 9.7 host uploads) | ~2.3 serialized + the `capacity()` they trigger | code-tuned pinned set still misses on 404k coding |

## Experiments, ranked by (expected ms × likelihood) / cost

E0. **Done 2026-12-05 (re-profiled `tp2-r68b`): the step is 90.8 ms traced (was 116.9) and ~80 ms untraced. `res_acquire` is 15.8 ms (was 43.3); 604 `cudaFree` per step remain, 11.7 ms of the 28.8 ms both-idle time. `res_wait` is 24.5 ms, all GPU wait for the router behind owner-only attention: API overhead 0.16 ms. [Report](../../benchmarks/reports/e0-e2-20261205.md).** **Re-profile after each promotion** (GPU, 30 min each): light nsys of one 404k coding wave with `nsys_families.py`, to re-baseline the table above. Always first.

E1. **Done 2026-12-05: both rejected.** `WW_RESIDENT_NOWAIT=1` −0.8 / −0.9 %, `WW_POOL_CLASSES=2` −0.4 / −0.8 %, 25k flat, outputs identical. **Env-only re-tests in the new regime** (GPU, ~1.5 h, A/B/A on the coding fixture): `WW_RESIDENT_NOWAIT=1` (deferred miss check; flat or worse before lazy capacity, when the step was bound by other host work), `WW_POOL_CLASSES=2` on top of the promoted set (pool misses −5× in traces; was flat on essays), `WW_FAST_BUILD` already on. Expected 0–5 ms; cheap, so worth settling.

E2. **Done 2026-12-05: not promoted.** `cold-local` leaves 19.5 % of 404k coding decode routings on cold experts. The coding-404k plan gave coding +5.2 / +5.3 % (fills ×0.58) but 25k −4.3 / −5.0 % (fills ×2.44); essays were −0.6 %. A merged 404k + Nov 29 plan gave +3.7 / +4.4 % and −3.4 %. Both fail the 25k and fills gates: the fixed pin budget trades the two workloads against each other. **Re-plan the pinned hot set from 404k coding routing statistics** (GPU ~2 h + plan build): record `WW_EXPERT_STATS` on the coding fixture, build a new `plans/cold-*.json` with `tools/make_plan.py`, A/B fills per token and tok/s on coding, then check 25k C6 and essays for regressions (the Nov 30 code+prose plan lost 5.5 % on coding; a coding-404k plan should not). Fewer misses cut uploads, peer copies and the remaining `capacity()` calls. Expected 3–8 ms.

E3. **Done 2026-12-05: promoted (`WW_DECODE_ARENA=2 WW_DECODE_ARENA_MIB=128`, image `tp2-r68c-20261205`).** Coding +11.2 to +11.8 % (~348 tok/s), forward −8.6 ms per step, 25k C6 +6 %, 400k essays +12 to +13 %, needles 5/5, fills ×0.99–1.01, outputs identical; the 256 MiB cap was as fast with coding fills ×1.08. [Report](../../benchmarks/reports/e3-e4-20261205.md). **Decode arena v2: per-step bump arena with same-stream reuse** (code 1–2 days, then GPU A/B/A). The v1 free-list arena lost because its fenced quarantine needed ~2–3 layers of working set and hit its cap, taking expert-cache room (fills tripled at 25k). v2: reset per step, reuse buffers only on the owner device's main stream where stream order alone guarantees the previous use completed (no fence), exclude anything a side stream or the peer reads (same exclusion list as v1), cap ~256 MiB, log the per-step high-water mark. Removes most of the ~25 + 11 ms of allocator churn without a standing cache-room cost if the per-step working set is a few hundred MiB. Risk: the indexer selection workspace (46 MiB per session at 404k) dominates the working set; see E5.

E4. **Done 2026-12-05: rejected.** The threads run clean (no failed or stopped steps) and save 6.1 ms per step against serial two-home, but threaded two-home codes at 198 against 313 tok/s single home (−37 %), 25k wave 0 −13 %, fills ×5, VRAM floor 8 MiB. Serial two-home changes outputs from boot to boot, so bitwise identity is untestable. Branch pushed, not merged. [Report](../../benchmarks/reports/e3-e4-20261205.md). E7 (per-home batched drafting) is moot unless two-home recovers ~40 ms per step. **Two-home decode with per-home issuing threads** (GPU 1 day): branch `experiment/two-home-threads` a3d9db9, reviewed. Expected 0–7 ms; also the only lever for the owner-only attention phase. Validate with `WW_LAZY_CAPACITY=1` on (frees would otherwise couple the threads).

E5. **Indexer selection workspace diet** (code 1–2 days): chunk the per-session score buffer (r × W floats, W = context/4) so the per-step transient volume drops several-fold; helps E3's cap and cache room, and may trim the 3.4 ms indexer. Lossless if the top-k merge is exact.

E6. **Dropped 2026-12-05 (E0 measured): the API overhead is 0.16 ms per step (3 µs per call); 24.1 of the 24.5 ms is waiting for `route_topk_kernel`. The ceiling is ≤ 0.4 ms.** **Route read-back without `cudaMemcpy` syncs** (multi-day): GPU-written routes into a pinned mapped mailbox polled by the host; removes 40 blocking API calls per step but not the wait for the router kernel. Gain bounded by the API overhead share of the 17.6 ms; measure that share in E0 before building.

E7. **Per-home batched drafting** (after E4): with sessions on two homes the drafter proposes one session at a time; batching per home recovers grouped-draft efficiency.

Not worth re-running: reclaim floors, pool classes alone, CPU experts, lookahead prefetch, TP attention, async transients, the stream-wide slot fence, full-step graphs with step-level miss fallback.

## Order of execution
GPU: finish the candidate-r68 flag qualification → E0 → E1 → E2 → E4 → (E3 when ready) → E0 again. **Status 2026-12-05 22:40 PST:** E3 promoted, E4 rejected; next on the GPUs is E0 on `tp2-r68c`. **Status 2026-12-05 17:27 PST:** r68 qualification, E0, E1 and E2 are done; next on the GPUs is E4, then E3. CPU in parallel: E3 implementation now (worktree from `candidate/r68`), E5 after E0 confirms the indexer workspace share.

## Round 2 (2026-12-05, 23:40 PST): re-ranked after the r68c profile

Source: [E0 on r68c and C1 404k](../../benchmarks/reports/e0-r68c-c1-20261205.md).

**The step.**

- Light trace: 80.0 ms per 404k coding step; untraced ~71 ms (7.0 draft + 62.1 forward + 1.8 finish).
- Both GPUs busy 17.9 ms, one alone 44.6, both idle 17.5.
- The host waits 33.9 ms per step in the route read-back. During that wait the owner GPU runs attention and the indexer (15.7 ms) and idles 9.8 ms waiting for the peer: expert tail and P2P fetches 3.4, the TP-dense half and wires 3.5, both idle 2.9.

**The gap.**

- **C1 404k:** native ~222 against vLLM 272. Native lands more tokens per step (5.9 against 5.0), but its steps take 26.7 ms against 18.4.
- **C6 404k:** native ~337–351 against vLLM 375–430.
- **25k C1:** native leads by 40 %.

| Rank | Item | Block (traced ms per step) | Lever | Expected ms | Cost | Risk |
|---:|---|---|---|---:|---|---|
| 1 | F1 | Peer-collect destination in `forward_resident`: 34.8 `cudaMalloc` (4.5) + 5.5 `cudaFree` (3.8) in `res_launch`, then reclaimed by `capacity()` (most of `res_acquire`'s 56 frees, 1.8) | Persistent grow-only per-device collect buffers (two, for `retired_collect`), reused in owner-stream order. **Measured 2026-12-06, not promoted** ([report](../../benchmarks/reports/f1-f3-peer-ring-meminfo-20261206.md)): safe (ordering test 4/4, identical outputs), but coding +1 % inside the noise and the step only −0.8 to −1.2 ms; fills ×1.13, the 25k VRAM floor 130 against ~960 MiB, and the ring holds 72–90 MiB (not ~16). Merged default-off | 3–6 | ~1 day + A/B/A | low, lossless |
| 2 | F2 | Both-idle host acquisition after every read-back (17.5) | Re-test `WW_RESIDENT_NOWAIT=1` on r68c: the host now waits on the GPU, unlike E1. **Blocked 2026-12-05:** arena v2 refuses itself under NOWAIT, and `WW_MOE_STATS=1` disables the NOWAIT branch, which voids E1 ([report](../../benchmarks/reports/f2-resident-nowait-20261205.md)). **Measured and rejected 2026-12-06** ([report](../../benchmarks/reports/f2-nowait-arena-20261205.md)): no-wait ran on every resident layer, but coding fell 7.3–7.6 %, forward time rose 5 ms and fills rose ×1.6. Resident hits are never LFU-touched on the no-wait path | 0–5 | arena audit + allow-list change, then 2 boots | low |
| 3 | F3 | `cudaMemGetInfo` 36.5 calls (1.25, 0.74 GPU-synchronous) | Free-VRAM accounting from own allocations, one real query per step. **Rejected as built 2026-12-06** ([report](../../benchmarks/reports/f1-f3-peer-ring-meminfo-20261206.md)): the verify boot found a 442 MiB in-step overestimate on device 0 (an untracked ~450 MiB transient at a coding-wave tail), and only 46 % of coding checks would have been served from the estimate. Merged default-off | 0.5–1 | 0.5 day | low |
| 4 | F4 | Expert fetches: 31.9 per step, 5.6 ms of both-idle time with the copy engine busy | Pin budget and placement with freed room; issue the peer's P2P fetches at route time | 2–4 | 1–2 days | medium (trade with 25k, as in E2) |
| 5 | F5 | Owner idle behind the peer's TP-dense half + wires (3.5) | Measure `WW_TP_DENSE=0` at decode | −2 to +2 | 0.3 day + quality gates | medium (output class)  **Measured 2026-12-06 as R4-1: not promoted** ([report](../../benchmarks/reports/r4-1-tp-dense-20261206.md)). At equal chunk: C1 step −1.78 ms, C6 forward −4.95 ms. The flag needs chunk ≤ 512 (prime +125 %). The decode-only form is exact but costs 2.17 GiB per GPU of expert cache (fills C1 ×1.98) |
| 6 | F6 | Drafter `router_wait` (1.73 per window) | GPU-routed drafter MoE (the resident path) | 1–1.5 | 2 days | low-medium |
| 7 | F7 | Indexer scoring 3.5 + top-k 2.9 GPU-ms (owner only) | One-pass radix select; fused score + threshold | 1–2 | 3 days | low if exact |
| 8 | F8 | Owner-only attention phase (26.8 wall) | Context-parallel decode attention (phase-0 kernels exist; no KV mirror) | 2–5 | 2–3 weeks | high |
| 9 | F9 | ~5,060 launches per step | Full-step graphs. **Stage B/C (attention + dense + router segment, `WW_DECODE_GRAPH=2`) measured 2026-12-06, not promoted** ([report](../../benchmarks/reports/f9-graph-stage-bc-20261206.md)): identity holds and multi-device captures work, but C1 404k gains only −0.33 ms per step (+1.3 %, inside cross-boot noise), because both GPUs idle just 1.14 ms per C1 step in the replaced segments (C6 0.76). Fills ×1.16 at C1. Merged default-off; B2 and indexer/compressor capture dropped | 5–10 (measured: 0.3 for stage B/C) | 4–8 weeks | high |

**Status of the earlier items.**

- E1–E4 are done.
- **E5 stays parked**: the arena has 0 coding fallbacks, and the indexer class peaks at 50 MiB.
- **E6 stays dropped.**
- Two-home decode and TP decode attention stay rejected.
- E7 is moot.

**Not possible.**

- **Drafting step N+1 during step N.** The drafter needs step N's verified tokens and hidden state.
- **Starting the router before attention ends.** The router reads the post-attention residual.

The shared expert and peer staging are already issued before the read-back, so nothing routing-free is left to move ahead of it.

**Order of execution.**

- GPU: F4 next. F8 stage 1a and F2b were measured 2026-12-06 and not promoted ([report](../../benchmarks/reports/f8-f2b-20261206.md)). F8 is exact, but C6 and C1 are flat (`forward_ms` 67.04 against 67.64 / 66.57; the estimated −1.5 to −2.7 ms did not appear); fills ×1.02 and −0.3 GiB on the GPU 1 coding floor. F2b fixed F2's fills (×0.98–1.04), but the no-wait path costs +2.0 ms per C1 step (−7.1 %) and C6 −4.2 %. Both are merged default-off. F9 stage B/C was measured 2026-12-06 and not promoted (C1 −0.33 ms per step; [report](../../benchmarks/reports/f9-graph-stage-bc-20261206.md)); its gating profile puts the remaining C1 idle on the owner waiting for the peer (2.85 ms per step in `res_wait`), so F5 and F8 also apply to C1. F2 was measured and rejected 2026-12-06 (−7.5 % coding, fills ×1.6; [report](../../benchmarks/reports/f2-nowait-arena-20261205.md)). F1 and F3 were measured 2026-12-06: F1 is not promoted and F3 is rejected as built ([report](../../benchmarks/reports/f1-f3-peer-ring-meminfo-20261206.md)).
- CPU in parallel: locate F3's untracked ~450 MiB class (`WW_ALLOC_TRACE` with the verify mode) before any F3 retry. F8 stage 1a is in `main` default-off (measured flat 2026-12-06); an nsys capture with the flag on should precede stages 1b and 1c.
- C1 profile done (F9 gating, 2026-12-06): 26.7 ms per step, 4.2 ms both-idle, `res_wait` 9.2 ms with 2.85 ms owner idle behind the peer.

## Round 3

Target: the C1 404k step. Native commits 5.86–5.96 tokens per step against vLLM's 4.95, but takes 26.6 ms per step against 18.6, so the per-step latency is the gap (220 against 272 tok/s).

| Item | Lever | Status |
|---|---|---|
| R3-1 | Speculation settings, env-only: `WW_SPEC_K` 9 / 11, `WW_CONFIDENCE_THRESHOLD=0.3`, `WW_ADAPTIVE_DRAFT_BUDGET=1` | **Measured 2026-12-06, nothing promoted** ([report](../../benchmarks/reports/r3-speculation-c1-20261206.md)). K9: C1 227.7 against 220.4 / 220.7 (+3.2 %), 6.35 tokens per step at +1.27 ms, but 25k −3.3 % and C1 fills ×1.08. K11 is flat at C1 and costs C6 −4.1 %. Threshold 0.3: C1 flat, C6 +3.0 % (one sample). The adaptive budget is inert at one session. Hashes are identical in all 10 boots |
| R3-2 | Kernel work on the owner-only attention/indexer phase: indexer scoring 3.4 + top-k 2.8 ms and attention core 7.9 GPU-ms per C6 step, all on the critical path | **One-tile dense policy measured 2026-12-06, not promoted** ([report](../../benchmarks/reports/r3-kernels-20261206.md)). `WW_VERIFY_MX_TILES_UPTO=64/48`: exact; `wq_b` / `wo_b` halve at 33–40 rows (owner `mx_project` −1.5 ms per C6 step), but C6 `forward_ms` is flat. Each GPU is idle ~40 of ~79 ms per step. 25k runs 15–34 rows. Merged default-off |
| R3-3 | GPU clock locking (needs sudo): production launches of `mx_project` ran ~2× slower than standalone, attributed to bursty load at stock clocks | open |
| R3-4 | Session-count-specific drafter width (9 at one decoding session, 7 when batched; a code change). C6-targeted repeat of the confidence gate (`WW_CONFIDENCE_BATCH_DELTA=0`). F5 for the owner's 2.85 ms peer wait. Multi-row indexer scorer (`WW_DECODE_INDEX_MMA=3`) | **Multi-row scorer measured 2026-12-06** ([report](../../benchmarks/reports/r3-kernels-20261206.md)): exact; scorer −35 to −45 % per launch, C6 `forward_ms` −0.95 ms, C1 step −0.21 ms (+0.8 %), C6 tok/s inside the band. Held back by one unattributed stall at an nsys capture stop (not reproduced); merged default-off. The CT3 repeat was rejected (C6 −0.9 %, 25k −1.1 %). **Session-aware drafter width (R3-4a) measured 2026-12-06: promoted** ([report](../../benchmarks/reports/r3-spec-k-solo-20261206.md)): `WW_SPEC_K_SOLO=9`, C1 404k 227.5 against 220.2 / 220.5 (+3.2 %), C6 and 25k at the controls, hashes identical, C1 fills ×1.07; live on `tp2-r68d-20261206`. `WW_CONFIDENCE_BATCH_DELTA=0` and F5 are open |

What R3-1 established:

- Extra verification rows are not free at C1. Each extra drafted position costs ~0.64 ms (drafter plus verify).
- Positions 8–9 of the code drafter still land ~0.49 tokens per step, which is why K9 wins at C1. Past 9 positions there is cost and no gain.
- The batched regime (C6, 25k) loses with wider drafts, as in November. A width that depends on the number of decoding sessions is the remaining speculation lever for C1.
- It is worth about +3 %, a seventh of the gap. The rest is step latency.

What R3-2 and R3-4 established (2026-12-06):

- The owner-phase kernels are not the C6 step's bottleneck. Removing 1.5 ms of owner `mx_project` time (and 1.4 ms on the peer) left C6 `forward_ms` flat; each GPU stays idle about half of every step. The step is held by host-side work and the per-layer route read-back, not by kernel time in the owner phase.
- The multi-row scorer does reach the step: it removes 1.15 ms of scoring per C6 step and `forward_ms` drops 0.95 ms. Why this saving reaches the step and R3-2's does not is not established; one difference is that the scorer runs only on the four index layers, ahead of the selection chain.
- Kernel levers in this phase are worth ≤ 1 ms per step. The gap to vLLM needs the host and synchronisation side: F5, graphs, the peer wait.

What R3-4a established (2026-12-06):

- A width tied to the number of verifying sessions keeps K9's C1 gain (+3.2 %, 227.5 tok/s) without its batched cost: C6 and 25k multi-session steps are unchanged, and only their solo tails (16 % / 9 % of decode steps) draft at 9.
- The wider C1 draft costs ×1.07 expert fills per committed token, reproduced across two samples. That cost is already inside the C1 throughput.
- C1 is now ~227.5 against vLLM's 272: the per-step latency (27.9 ms against 18.6) is still the gap.
