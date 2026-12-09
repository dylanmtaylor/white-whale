<!-- status: measured
conclusion: Round 4 design, ranking and per-item gates (remove idle time, not kernel time); most items measured in r69–r73.
link: ../../benchmarks/reports/r4-1-tp-dense-20261206.md
-->
# Round 4: closing the vLLM gap by removing idle time, not kernel time (design, 2026-12-06)

CPU-only desk design: no GPU runs. Inputs: [round 1–3 list](vllm-gap-experiments-2026-12-05.md), [research note](research-vllm-gap-2026-12-05.md), the reports [R3 kernels](../../benchmarks/reports/r3-kernels-20261206.md), [E0 on r68c + C1](../../benchmarks/reports/e0-r68c-c1-20261205.md), [R3-1 speculation](../../benchmarks/reports/r3-speculation-c1-20261206.md), [F1/F3](../../benchmarks/reports/f1-f3-peer-ring-meminfo-20261206.md), [F9 stage B/C](../../benchmarks/reports/f9-graph-stage-bc-20261206.md), [F8/F2b](../../benchmarks/reports/f8-f2b-20261206.md), [E3/E4](../../benchmarks/reports/e3-e4-20261205.md), TODO item 1, the December ledger entries, [owner-phase kernels](owner-phase-kernels-2026-12-06.md), [session-parallel attention](session-parallel-attention.md), [context-parallel attention](../context-parallel-attention-2026-12-05.md), [decode pipelining](decode-pipelining.md), and the nsys analysis text outputs in `benchmarks/results/agents/{e0-r68c-c1-20261205,f9-graph-bc-20261206,r3-kernels-20261206}/` (`*.families.txt`, `*.wait-split.txt`, `*.graph-gate.txt`, `*.owner-phase.txt`). Code read: `src/batch.rs` (`forward_layers`, `forward_layers_lanes`), `src/moe.rs` (`forward_resident`), `src/parallel_dense.rs`, `native/parallel_dense.cu`, `native/moe.cu` (collect), `src/runtime.rs` (TP-dense eligibility, halves), `src/decode_arena_v2.rs` (allow-list).

## 0. Summary

- **Production r68c:** C6 404k coding 336–351 tok/s against vLLM 376 (same session) to 430 (earlier). C1 404k 220 tok/s against 272: the step is 26.6 ms against 18.2–18.6 ms, though native commits 5.9–6.0 tokens per step against 5.0. Native leads at 25k C6 (525 against ~490–510) and on 400k essays (215–221 against 188–207).
- **What the data says about the gap.**
  - **Each GPU idles about half of every step**: ~40 of 79 ms at C6, 13.2 / 11.6 of 26.7 ms at C1.
  - **Kernel time is not the limit.** Native runs at ~50 % of its own perfect-overlap floor and ~30 % of the HBM ceiling (§1).
  - **At C1 the gap is per-layer handoff latency.** Each layer makes about 6 cross-GPU hops (2 TP-dense round trips, the route/x staging, the collect) plus one host round trip. With both GPUs idle, kernels already queued and waiting on cross-device events take 3.59 ms of the C1 step. The owner waits on the peer's TP-dense halves for another 1.63 ms. In total that is ~0.2 ms per layer against vLLM's ~2 in-graph all-reduces per layer, i.e. ~8 ms per step, which is the whole C1 gap.
  - **At C6 the owner-phase critical path is not stable.** Kernel savings there convert to step time at 0 (R3-2) to 0.83 (R3-4) (§2). The large idle blocks at C6 are structural: the peer has nothing to do during the owner's attention (26.8 ms wall), and the MoE phase (40 ms wall for ~20 ms of expert time per GPU) is padded by fetches, host acquisition and handoffs.
- **Round 4 has three tracks:**
  1. **Cheap probes of the latency hypothesis** (R4-1 to R4-5): env flags, one carry-over code flag, and one sudo step.
  2. **Lossless latency removal inside the layer:** hide expert fetches behind resident experts, fuse the hops.
  3. **One structural bet:** two session groups interleaved per layer on the resident path, context-gated. This is the only lever sized for the C6 one-GPU-alone time, and it keeps a single owner per layer, a single thread and a fixed issue order, so it is deterministic by construction.
- **Recommended first new experiment: R4-1, `WW_TP_DENSE=0`** (env-only, with an X48 companion arm). It removes 4 of the ~6 hops per layer.
  - Expected: −1.1 ms per C1 step (+4 %) and −0.5 to −2.6 ms per C6 step.
  - Cost: one ~1.5 h GPU session.
  - Its result decides R4-6, R4-9 and part of R4-10.
- **R4-1 measured 2026-12-06: not promoted; hop hypothesis confirmed** ([report](../../benchmarks/reports/r4-1-tp-dense-20261206.md)). See "R4-1 result" below. In short:
  - `WW_TP_DENSE=0` forces `--chunk-size` ≤ 512, so the prime is +125 %.
  - At equal chunk and memory the C1 step is −1.78 ms and C6 `forward_ms` −4.95 ms.
  - The decode-only form (`WW_DECODE_FULL_DENSE=1`) is bit-exact, but its 2.17 GiB per GPU of copies lose C6 through fills.
  - R4-6 reopens, R4-9 is eligible, R4-10 stays parked. New items: R4-1b and R4-1c.

## 1. Plateau statement

The HBM bandwidth was measured with the GPU copy probe at 600 W: **1,702.71 / 1,703.12 GB/s** per card ([`benchmarks/reports/roofline.md`](../../benchmarks/reports/roofline.md), [`results/workstation/hardware-600w.json`](../../benchmarks/results/workstation/hardware-600w.json)). The packed bytes come from [`roofline-packed-600w.json`](../../benchmarks/results/workstation/roofline-packed-600w.json).

| Byte class | C1 404k pass | C6 404k pass |
|---|---:|---:|
| Dense, FP32 residual and FP8 head, once per pass (0.0786 × 2 + 3.6684 + 3.3273 + 0.6826) | 7.84 GB | 7.84 GB |
| Routed experts, 13.3 MB each | ~17.4 GB (~33 distinct per layer) | ~64 GB (~121 distinct per layer) |
| KV gather + index-key scan | ~0.35 GB | ~2.0 GB |
| **Total** | **~25.6 GB** | **~74 GB** |

- The expert bytes are derived from the measured `project` time (10.55 / 38.94 GPU-ms per step) at ~1.65 TB/s achieved, so they carry ±20 %.
- KV gather: rows × 640 × 584 B × 40 layers. Index keys: 132 B per key on layers 2/8/14/20 and the filtered layers.

**C1 404k:**

| Bound | Step | tok/s at 5.86 tokens per step |
|---|---:|---:|
| Bandwidth, both cards in parallel (3.406 TB/s) | ~7.5 ms | **~780** |
| Bandwidth, layer-staged (dense on the owner, experts split) | ~9.9 ms | ~590 |
| Perfect overlap of today's kernels (26.7 GPU-ms ÷ 2) | 13.4 ms | ~440 |
| vLLM | 18.4 ms | 272 |
| Native, K9 (one sample) | | 227.7 |
| Native, r68c baseline | 26.6 ms | 220 |

**C6 404k:**

| Bound | Step | tok/s at ~24.7 committed tokens per step |
|---|---:|---:|
| Bandwidth | ~21.7 ms | **~1,100** |
| Perfect overlap of today's kernels (80.4 GPU-ms ÷ 2) | 40.2 ms | ~615 |
| vLLM | | 376–430 |
| Native, multi-row scorer (one pair) | | 348.8 |
| Native, r68c baseline | ~71 ms untraced | 336–351 |

Native is at ~50 % of its own kernel-overlap floor and ~20–30 % of the bandwidth ceiling at both concurrencies, so more kernel speed cannot close the gap. Every remaining millisecond is idle time created by the per-layer owner/peer/host handoff chain. The 25k regime is the exception: there the step is expert-bandwidth-bound and native leads. Any lever that raises expert bytes (splitting a batch) must therefore stay off at 25k.

## 2. What the measurements already rule in and out

**Conversion of saved GPU time into step time:**

| Change | GPU or host time removed | Step change | Conversion |
|---|---|---|---:|
| R3-4 multi-row scorer, C1 | −0.24 GPU-ms | −0.21 ms | 0.88 |
| R3-4 multi-row scorer, C6 | −1.15 GPU-ms (scoring) | −0.95 ms forward | 0.83 |
| E3 arena v2, C6 | −18.7 ms traced allocator host time | −8.6 ms forward | 0.46 |
| F9 stage B/C, C1 | 1.14 ms addressable both-idle | −0.33 ms | 0.29 |
| F1 ring, C6 | −8.3 ms traced `res_launch` alloc/free | −0.8 to −1.2 ms step | ~0.15 |
| R3-2 one-tile dense, C6 | −1.47 owner and −1.37 peer GPU-ms | ~0 | ~0 |
| F8 stage 1a, C6/C1 | ~−3 owner GPU-ms (indexer half) | flat | ~0 |

**Reading.**

- **C1 is a clean serial chain.** Owner-chain savings convert at ~0.9. C1 estimates below use 0.8.
- **C6 is not a clean chain.** Savings convert only when they shorten what the owner is not already waiting behind: the scorer feeds the selection chain directly, while the TP-dense halves end in a join with the peer.
- **C6 estimates use 0.3 for owner-phase savings and 0.5 for MoE-phase idle removal.**

**C1 step, 26.7 ms (F9 G0 capture, `G0-c1.*`):**

| Block | ms per step | What it is |
|---|---:|---|
| Attention phase wall | 10.28 | Owner chain: kernels 6.79, waiting on the peer's TP halves 1.63, both idle 1.85. TP-dense joins are 151 per step at a 22 µs p50 (owner-phase doc) |
| MoE phase wall | 11.60 | Expert `project` 5.1 / 5.5 GPU-ms per GPU; the rest is router, read-back, host acquire (1.06) and launch (1.77), staging, collect and fetches |
| Outside phases | 4.85 | Drafter, head, sampling, residual between phases |
| Both GPUs idle | 5.7 | Of which **launched, waiting on a cross-device event 3.59**; copy engine busy (fetches) 1.30; host API and code ~0.8 |
| One GPU alone | 15.3 | The owner/peer alternation |

**C6 step, 80.0 ms traced / ~71 ms untraced (E0 NS capture):**

| Block | ms per step | What it is |
|---|---:|---|
| Attention phase wall | 26.8 | GPU-busy summed 23.25; owner chain 19.34 kernels + 3.99 TP-join waits + 2.72 both idle |
| MoE phase wall | 40.0 | GPU-busy summed 45.8 out of 80 possible; expert `project` 19.05 / 19.90 per GPU |
| Outside phases | 13.25 | Drafter window 7.65, of which only 0.71 GPU-ms is drafter kernels; head, finish and sampling 2.4 |
| Both GPUs idle | 17.5 | Copy engine busy 5.59, waiting on an event 4.86, `cudaFree` 2.25, host 1.5, `cudaMemcpy` 1.0, launch latency 0.86, meminfo 0.49, malloc 0.43 |
| Host in `res_wait` | 33.9 | Owner idle 9.8 of it: the peer runs experts 2.25, P2P fetches 1.15, its TP half 1.86 and wires 1.65; 2.86 with nothing running |

**The brief's options, checked against these numbers:**

- **(a) Cross-layer, session-group software pipelining.** This is the only option sized for the one-GPU-alone time: 44.6 ms per C6 step. Analysis in R4-10.
- **(b) Head-split attention on both GPUs (vLLM-style).**
  - Context-parallel is closed for decode. Stage 1a (index split) was exact and flat. Stage 2 (sharded attention plus merge) must move 9.5 MB per layer at 36 rows (~6.6 ms per step at the measured 54 GB/s) to save ≤ 3.3 ms of attention.
  - Session-parallel (two homes) is closed: E4 measured −37 %, fills ×5 (2.5 GiB of duplicated dense per GPU), the drafter tripled, and serial two-home was itself non-reproducible from boot to boot.
  - Head-split TP attention (`WW_DECODE_TP`, code kept) lost 20 % at 6 × 400k because the peer KV mirror takes expert-cache room. It was never measured at C1, where the mirror is one session (~0.72 GB). It also removes one hop per layer (no `wq_b` return wire; `wo_b` becomes one partial-sum exchange).
  - **What would change:** a C1-only gate with an on-demand mirror. Screened as R4-6, after R4-1 says whether hops or compute dominate.
- **(c) The route read-back off the critical path.** Little is left here:
  - The API cost is 0.14 ms per step (E6 dropped).
  - The device-side no-wait path was measured slower twice (F2: −7.5 %; F2b: +2.0 ms per C1 step even at a 5.9 % fix-up share).
  - A redundant router on the peer removes only the routes copy, which already runs in parallel with the x staging. The peer's expert launch is still issued by the host after the owner's acquire, so the peer cannot start earlier.
  - Drafter-predicted routing is the lookahead router again (−9 / −16 % measured).
  - The only form that remains is fewer and cheaper hops around the read-back (R4-9) and, much later, a host-free resident MoE (R4-11).
- **(d) Graph-capturing the whole owner phase.** F9 measured it: 1.14 ms (C1) and 0.76 ms (C6) of both-idle time is addressable, and the measured gain was −0.33 ms. As a stand-alone lever it is closed. It is useful only as the host-issue reducer that R4-10 needs.
- **(e) Peer prefetch of the next layer's expert tiles.** Cross-layer prefetch needs the next layer's routes, i.e. the lookahead router (−9 / −16 %). The in-layer version (start computing while fetches land) is R4-7.
- **(f) Clock locking.** No clock data exists: every capture ran without `--gpu-metrics-devices`. The only datum is that removing the clock lock cost ~5 % at 25k on 2026-11-29 (601 → 573, `vllm-comparison-base-state-20261129.md`). This is R4-2.
- **(g) Other items from the idle breakdown:**
  - 5.59 ms of C6 both-idle time has the copy engine busy while launched expert kernels wait for their fetch (R4-7).
  - The 3.59 ms of C1 cross-device event latency (R4-1, R4-9).
  - The drafter window is host-bound (R4-8).
  - F1's capped one-slot ring was never run (R4-5).

## 3. Ranked list

Scoring:

- **Weighted ms** = C6 `forward_ms` saved + 2.67 × C1 step ms saved. The factor 2.67 = 71 / 26.6 weights a 1 % gain at C1 the same as a 1 % gain at C6.
- **Score** = weighted ms × likelihood ÷ engineering days.
- Days include the GPU sessions under the 2-sample cap.

| Rank | ID | Lever | C6 ms | C1 ms | Weighted | p | Days | Score |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | R4-0 | Carry-over: `WW_SPEC_K_SOLO=9` (drafter width 9 when one session decodes; branch `experiment/spec-k-by-sessions`) | 0 | −0.93 (+3.5 %) | 2.5 | 0.6 | 0.3 | 5.0 |
| 2 | R4-2 | GPU clock lock (R3-3, sudo) | −2.1 | −0.8 | 4.2 | 0.35 | 0.4 | 3.7 |
| 3 | **R4-1** | **`WW_TP_DENSE=0` (F5), plus an X48 companion arm** | −1.0 | −1.1 | 3.9 | 0.4 | 0.6 | **2.6** |
| 4 | R4-6 | C1 screen of head-split TP attention (`WW_DECODE_TP=1`, arena v2 off in both arms) | ~+2 (mirror) | −1.5 | 4.0 (C1 only) | 0.25 | 0.7 | 1.4 (screen) |
| 5 | R4-3 | Clear the multi-row scorer (`WW_DECODE_INDEX_MMA=3`) through the fault rule | −0.95 | −0.21 | 1.5 | 0.75 | 1.0 | 1.1 |
| 6 | R4-5 | F1 capped ring: `WW_PEER_OUTPUT_RING=1 WW_PEER_OUTPUT_RING_MAX_MIB=8` | −1.0 | 0 | 1.0 | 0.35 | 0.4 | 0.9 |
| 7 | R4-7 | Fetch hiding: resident experts first, fetched experts in a late launch | −3.0 | −0.7 | 4.9 | 0.4 | 2.5 | 0.78 |
| 8 | R4-8 | F6: GPU-routed drafter MoE | −1.25 | −0.4 | 2.3 | 0.5 | 2.0 | 0.58 |
| 9 | R4-9 | Hop fusion: P2P-store staging and collect with flag waits instead of copy + cross-device event | −0.8 | −0.8 | 2.9 | 0.3 | 4.0 | 0.22 |
| 10 | R4-10 | Two session groups per layer on the resident path (`WW_DECODE_PIPELINE` revived), context-gated | −7 | 0 | 7 | 0.3 | 10 (+1.5 stage 0) | 0.20 |
| 11 | R4-11 | Host-free resident MoE for C1 (F9 stage D with in-graph miss fallback) | −1 | −2 | 6.3 | 0.15 | 20 | 0.05 |

**Rank-order notes.**

- R4-0 is already queued; it is listed so that the order of GPU sessions is complete.
- R4-6 is conditional on R4-1. If removing the hops (R4-1) gains little, head-split attention (also fewer hops, plus the mirror cost) will not gain either, and R4-6 is skipped.
- R4-10 has the largest absolute upside (C6 only) but the worst cost and track record. Its stage 0 (1.5 days, mostly CPU) is the gate.

**If everything above rank 9 lands at its expected value:**

- **C1:** −0.93 − 0.8 − 1.1 − 0.21 − 0.7 − 0.4 ≈ −4.1 ms, i.e. 26.6 → ~22.5 ms per step, ~255–260 tok/s against vLLM's 272.
- **C6:** −2.1 − 1.0 − 0.95 − 1.0 − 3.0 − 1.25 ≈ −9.3 ms of a ~71 ms step, ~390 tok/s against vLLM's 376–430. R4-10 is the only item that could add a step change of 7–12 ms more.

## 4. Experiments

**Common protocol (every GPU item).** The F8/F9/R3 `abx` boot:

- production.env (r68c) plus `WW_MOE_STATS=0 WW_STEP_TIMING=1` and the arm's flags;
- 600 W on GPUs 1 and 2, a fresh prefix tier, GPU core dumps on, the hang watchdog, and an env check (`docker exec … env`);
- the workload per boot:
  1. cold six-client 404k coding prime;
  2. C6 (`tools/long_decode.py --histories results/agents/vllm-gap-coding-20261205/histories.json --clients 6 --output 768 --rounds 2`);
  3. C1 (`--clients 1 --rounds 2`, run after C6 so the six prompts prefill cold together);
  4. 25k C6 (`tools/edit_scaling.py --clients 6 --waves 2 --vary 7`).

Brackets are C / X / C, 2 samples. Promotion candidates add 400k essays (`long_ctx.sh WORDS=127000 WAVES=2`), 400k needles (5/5), and an arena poison boot (`WW_DECODE_ARENA_POISON=1`) when the change touches buffer lifetimes.

**Common gates:**

- identical `rows[*].sha256`: prime 6/6, C6 18/18, C1 3/3, 25k 2/2. For a declared class change, the quality probe instead: GSM8K-200 ≥ 197, HumanEval-164 ≥ 159 item-identical or better (`quality-r68c-20261206.md`), and needles 5/5;
- fills ≤ 1.05× the control mean (coding, C1, 25k);
- 25k C6 within 3 %;
- the VRAM floor ≥ control − 100 MiB, unless documented;
- no Xid (17 → 17), no core, no fatal line, watchdog silent;
- C1 and C6 above both neighbouring controls and outside the known flag-off bands (C1 220.0–223.9; C6 `forward_ms` 65.9–67.6).

### R4-1: `WW_TP_DENSE=0` (F5)

- **Mechanism.**
  - `WW_TP_DENSE=1` splits the large attention projections (`wq_b`, `wo_b`, and the index layers' TP-eligible ones) by output row across the owner and the peer (`parallel_dense.rs`, eligibility at ≥ 32 M elements).
  - Each split costs a round trip: the input crosses, the peer computes on its legacy stream behind whatever it is running (its expert tail, its P2P fetches), and the BF16 result crosses back before the owner can continue.
  - That is ~3.8 joins per layer (151 per C1 step).
  - With the flag off, the owner holds the full matrices for its 20 layers. VRAM is neutral per GPU: today each GPU holds half of its own 20 layers plus half of the other 20.
- **Expected.**

  | | C1 | C6 |
  |---|---|---|
  | Joins removed | 2.6 ms of owner-chain time (1.6 waiting, 1.0 both idle; owner-phase doc) | 5.0 ms of joins (4.0 waiting, 1.0 idle) |
  | Owner compute added (the full projections) | `wq_b` 20 → ~39 µs and `wo_b` 19 → ~38 µs: +38 µs per layer, +1.5 ms | At four tiles +41 µs × 2 per layer, +3.3 ms; with `WW_VERIFY_MX_TILES_UPTO=48` (exact, merged default-off) +21.5 × 2, +1.7 ms |
  | Net on the owner chain | −1.1 ms (range −0.3 to −1.6) | −1.7 ms (X48 arm −3.3 ms) |
  | At conversion 0.3–0.8 | | −0.5 to −2.6 ms |

  - The peer's legacy stream also loses 3.04 GPU-ms per C6 step of TP work, which today queues ahead of its expert pass.
- **A/B.**
  - Session 1: C / X (`WW_TP_DENSE=0`) / XT (`WW_TP_DENSE=0 WW_VERIFY_MX_TILES_UPTO=48`) / C.
  - Record prime seconds: the prompt path also loses its TP dense and head-parallel halves (`linear_dev_halves` returns `None` without peer weights).
  - Before the GPU arms, run a CPU check of whether the decode output-row split is bit-exact against a full matrix (`mx_splits(full_rows, cols)` fixes the split-K boundaries, so it should be). The prefix namespace includes the flag, so fresh tiers are mandatory anyway.
- **Gates.**
  - Common gates.
  - Plus **prime within +3 %**. If decode wins but prime loses, a decode-only variant needs the peer halves duplicated on the owner (+0.84 GB per GPU, ~63 expert slots). It must then pass fills at C6 and 25k, and is re-planned as its own item.
  - If hashes differ, run the quality probe.
- **Risk.** Low for safety: fewer cross-device readers, and arena v2's allow-list does not involve the flag. Medium for promotion: the prime regression and the output class.
- **Days.** 0.6: 0.1 CPU check, one ~1.5 h GPU session, report.
- **R4-1 result (2026-12-06, [report](../../benchmarks/reports/r4-1-tp-dense-20261206.md)).**
  - **Two design assumptions were wrong.**
    - The binary refuses `--chunk-size` > 512 without TP dense (`model.rs` `max_chunk`; ledger round 21). So the arm also needs `WW_PREFILL_CHUNK=512`, and the prime takes 485 s against 214–217 (+125 %).
    - The decode-only variant costs 4.34 GiB (2.17 per GPU), not 0.84 GB. `WW_DECODE_FULL_DENSE=1` already implements it: owner copies used only when not prefilling.
  - **Exactness.**
    - The CPU check holds. Packed MX halves use `mx_splits(full_rows, cols)`, and the ignored two-GPU test asserts bit equality for modes 3/4/7.
    - FD kept every hash on the GPU.
    - X / XT / P changed outputs through the chunk-512 prompt path (X = XT class `3b519e8d`, P class `ce714d6d`; prime identical).
  - **Measured, one boot each, controls A1 / A2 / A3:**

    | Arm | Change | C1 step | C6 `forward_ms` | Other |
    |---|---|---|---|---|
    | Controls | | 27.84–27.85 ms | 66.15–67.07 | C1 227.6–227.7, C6 342.0–349.8, 25k 527.3–528.7 tok/s |
    | P | TP on, chunk 512 | 27.51 | 65.20 | coding fills ×0.71 |
    | X | TP off, chunk 512 | **25.73** | **60.25** | C1 244.3, C6 396.2 tok/s |
    | XT | X + `VERIFY_MX_TILES_UPTO=48` | 25.73 | 59.82 | |
    | FD | `WW_DECODE_FULL_DENSE=1` | 27.07 | 66.41 | `draft_ms` +1.8; fills C1 ×1.98, coding ×1.59; C6 338.7, 25k 552.1 |

  - **TP off at equal chunk (X against P): C1 −1.78 ms, C6 −4.95 ms.** That is ~11.8 µs per removed join at C1; owner compute for the full projections is cheaper than the joins.
  - **The head split pays.** `finish_ms` is +0.65 ms with it off.
  - **Decision: not promoted** (X: prime; FD: fills and C6). No nsys gate.
  - **New items:**
    - R4-1c: release prompt-sized resident buffers after prompts. Lossless; P measured coding fills ×0.71 and C6 forward −1.3 ms.
    - R4-1b: owner copies of `wq_b` / `wo_b` only, paid for by R4-1c.

### R4-2: GPU clock lock (R3-3)

- **Mechanism.** Both GPUs idle about half of every step in µs–ms gaps. At stock boost the clocks may sag between bursts.
  - The only measurement: removing the lock cost ~5 % at 25k (2026-11-29). Neither engine has been measured locked at 404k.
  - The step is latency-bound (C1 kernels at 2–8 rows), so higher sustained SM and memory clocks shorten every kernel on the chain.
- **Expected.** +2–5 % on both fixtures: C1 −0.5 to −1.3 ms, C6 −1.4 to −3.5. This helps vLLM too. It closes the gap only if native, with more short kernels and more idle time, gains more. Production throughput gains either way.
- **A/B.**
  - Step 0, CPU only: add `--gpu-metrics-devices=1,2 --gpu-metrics-frequency=10000` to the next nsys gate of any other item. That gives the first SM and memory clock samples inside the idle gaps.
  - Then the user runs `! sudo nvidia-smi -i 1,2 -lgc <max>,<max>` and `-lmc <max>,<max>` (values from `nvidia-smi -q -d SUPPORTED_CLOCKS`) between arms: C (unlocked) / L (locked) / C (unlocked, `-rgc -rmc`).
  - Optionally one vLLM C1 wave per state.
- **Gates.**
  - Common gates.
  - Power stays ≤ 600 W per card.
  - No thermal throttle reason in `nvidia-smi -q -d PERFORMANCE` during the arm.
  - Hashes identical: clocks do not change arithmetic.
- **Risk.** Low. Thermals at 600 W sustained; the lock must be persisted (a systemd unit) to count as production.
- **Days.** 0.4, plus a user sudo step.

### R4-3: clear the multi-row scorer (R3-4) through the fault rule

- **Mechanism.** Already measured and exact: scoring −35 to −45 % per launch.
  - Held only by one stall right after an nsys capture stop (GX3), not reproduced in 5 other mode-3 boots.
- **Expected.** −0.95 ms forward at C6, −0.21 ms at C1, essays +3.2 % (one pair).
- **A/B.** The clearing schedule from the R3 report:
  - fix gdb symbolisation in the watchdog sidecar under `nsys launch`;
  - 3–4 gate boots with mode 3 and 2 with mode 1;
  - 2–3 `abx` boots with mode 3 and core dumps on.

  No new bracket is needed: the X3 bracket stands.
- **Gates.** No stall or Xid in the new boots. Hashes are already identical.
- **Risk.** Low. If the stall reproduces with mode 1 too, it is an nsys-stop artefact and does not block the scorer.
- **Days.** 1.

### R4-5: F1 with a one-slot, 8 MiB cap

- **Mechanism.** The persistent peer-collect destination removes the `res_launch` `cudaMalloc` (34.8 per step, 4.5 ms) and the 720 µs `cudaFree` calls (5.5 per step, which synchronise the device).
  - As built (2 slots, uncapped), the ring grew to 72–90 MiB for prefill-sized requests and failed fills (×1.13) and the 25k VRAM floor.
  - Decode collects are ≤ 6.5 MB (alloc trace), so a cap of 8 MiB with 1 slot keeps the ring at ≤ 16 MiB across both devices.
- **Expected.** The measured −0.8 to −1.2 ms per C6 step should hold; 0 at C1 (allocator calls there are ~0.25 ms per step).
- **A/B.** C / X (`WW_PEER_OUTPUT_RING=1 WW_PEER_OUTPUT_RING_MAX_MIB=8`) / C.
- **Gates.** Common gates, and ring grows after warm-up = 0.
- **Risk.** Low. The ordering test already passes 4/4.
- **Days.** 0.4.

### R4-6: C1 screen of head-split TP decode attention (`WW_DECODE_TP=1`)

- **Mechanism.**
  - Heads 0–31 run on the owner and 32–63 on the peer, from mirrored window rings, compressed rows and picks.
  - The q heads stay where `wq_b` computed them, so the `wq_b` return wire goes away.
  - `wo_a` halves are local, and `wo_b` becomes one partial-sum exchange.
  - This is the vLLM structure minus TP experts.
  - At C1 it halves the owner's attention core (1.46 ms critical) and `wo_a` (0.92 ms), and removes ~1–2 hops per layer.
  - The mirror cost scales with sessions, which is why it lost 20 % at 6 × 400k.
- **Expected.** C1 −1.0 to −2.0 ms, if R4-1 shows hops matter. C6 negative (mirrors), so production would need a gate on decoding sessions (= 1) with an on-demand mirror (~0.72 GB per 404k session; ~13 ms to copy at 54 GB/s, or appended incrementally).
- **A/B.** Screen only, because arena v2's allow-list refuses `WW_DECODE_TP`: Ca (`WW_DECODE_ARENA=0`) / X (`WW_DECODE_ARENA=0 WW_DECODE_TP=1`) / Ca, on C1 and C6.
- **Gates.**
  - For the screen: C1 gain > 1 ms against the arena-off controls.
  - Outputs differ (the `wo_b` split changes the sum order), so a later production arm needs the quality probe.
- **Risk.**
  - High for production: mirror lifetime, an arena v2 audit, and a session-count switch mid-request.
  - Low for the screen.
- **Days.** 0.7 for the screen; 7–10 for a gated production version.

### R4-7: fetch hiding: resident experts first, fetched experts in a late launch

**Status 2026-12-06: implemented as `WW_FETCH_SPLIT=1` and promoted (r69, image `tp2-r69-20261206`), together with the idle-ledger lever N1 (`WW_EARLY_STAGING=1`).** Alone, fetch split took C6 404k `forward_ms` 66.4 → 61.3 ms (estimate −3.0) and C1 +0.9 %; N1 alone C1 +4.7 % and C6 −1.4 ms; both C6 −6.1 ms, C1 +6.1 %, 25k +3.8 %, outputs identical. [Report](../../benchmarks/reports/r69-early-staging-fetch-split-20261206.md)

- **Mechanism.**
  - Today `forward_resident` acquires all routed experts on the host (a miss uploads H2D or copies P2P from the other GPU's pinned copy), builds descriptors and launches one fused expert pass per device.
  - That launch waits for every fetch on its stream, so the GPUs sit idle with the copy engine busy: 5.59 ms per C6 step both-idle, 1.30 at C1, plus 1.15 ms of owner idle behind peer P2P fetches. There are 31.9 fetches per C6 step at ~232 µs each.
  - The fix:
    1. build the first descriptor set with `skip_missing = 1` (the builder already supports it, used by the no-wait path) over the slots resident before this layer's acquires;
    2. launch it immediately;
    3. issue the fetches;
    4. launch a second build plus pass for only the fetched experts after their copy events, on the same stream.
  - Decode writes expert outputs into rank slots (`token·K + rank`), and the K-way sum runs in `finish`. The order in which experts are computed does not change any sum, so the change is **bit-identical**.
  - This differs from F2b's no-wait path: the host still reads routes and acquires first (no counts-mirror wait, no device-side builder before the kernels), so the per-layer path the waiting mode already runs is unchanged except for the split launch.
- **Expected.**
  - Per miss layer the hidden time is min(fetch ~232 µs, resident pass ~0.5 ms per GPU at C6) minus the second launch's cost (~15 µs).
  - C6 has ~0.8 misses per layer: up to ~5 ms of GPU idle, i.e. −2 to −4 ms forward at conversion 0.5 (expected −3).
  - C1 (~2.7 fetches per step): −0.5 to −0.9 ms.
- **A/B.**
  - Model-free identity test first, on GPU 1 when free: a resident pass with forced misses, split versus fused, `assert_eq!` on the bits of `weighted`.
  - Then a poison boot, then C / X (new flag `WW_LATE_MISS_LAUNCH=1`) / C.
  - nsys gate in X: both-idle "copy engine busy" should fall from 5.59 to ≤ 2 ms.
- **Gates.** Common gates, identical hashes.
- **Risk.** Medium.
  - The second pass on the same stream must not reuse descriptor storage the first pass is still reading: use separate descriptor regions.
  - P2P fetches into the peer still serialise behind queued legacy-stream peer copies (F1/F3 probe). The fetch should go on the copy stream that already carries them; check with the gate capture.
- **Days.** 2.5: 1.5 code and tests, 1 GPU.

### R4-8: F6, GPU-routed drafter MoE

- **Mechanism.**
  - The drafter window is 7.65 ms per C6 step for 0.71 GPU-ms of kernels.
  - Its MoE is host-routed: `router_wait` 1.73 ms per window at C6 and 0.43 ms per C1 step (3 read-backs), plus `ep_groups`/`ep_hot`.
  - Route the drafter's MoE through the target's resident path: device top-k, device descriptors, one read-back for LFU touches, and no host top-k.
- **Expected.** C6 −1 to −1.5 ms, C1 −0.3 to −0.5.
- **A/B.** C / X (new flag `WW_DRAFT_RESIDENT=1`) / C.
  - The target-path GPU-routing outputs were "deterministic, not identical to the host path" in November (CUDA libm near-ties). If the drafter's routes flip, the drafts change but the outputs cannot: greedy verification is exact.
  - **Hashes must stay identical.** Acceptance per round may move; report it.
- **Gates.** Common gates, plus learned acceptance within ±0.02 of the control.
- **Risk.** Low to medium: drafter expert residency (its 384 experts are LFU-held, not pinned).
- **Days.** 2.

### R4-9: hop fusion: P2P stores and flag waits instead of copy + cross-device event

- **Mechanism.**
  - At C1, with both GPUs idle and kernels already queued, cross-device event waits take 3.59 ms per step (~90 µs per layer over ~6 hops, ~15 µs per hop). vLLM pays ~2 in-graph all-reduces per layer at ~10 µs.
  - The fix:
    - the owner's FFN-prepare and top-k kernels write x and the packed routes straight into the peer's staging buffer through the P2P mapping, then set a flag word;
    - the peer's descriptor build polls the flag, with a bounded spin and a fallback to the event path;
    - symmetrically, the peer's reduce kernel stores its per-token sums into the owner's collect slots, and `finish` polls.
  - This removes 2 copy launches and 2 cross-device event waits per layer, but keeps the host read-back.
  - The same bytes land in the same places, so it is bit-identical.
- **Expected.** C1 −0.5 to −1.2 ms; C6 −0.5 to −1.
- **A/B.**
  - A model-free two-GPU ordering test in the style of the F1 ring test, including a negative control.
  - Then a poison boot, then C / X / C.
- **Gates.** Common gates, plus 0 flag-timeout fallbacks.
- **Risk.** High.
  - P2P stores into memory whose lifetime the arena and the pool manage. The Xid 31 history (peer lifetime rounds 48 and 67) says every peer-written buffer must be persistent: use the persistent descriptor storage, not pooled memory.
  - Spin-waiting kernels need guaranteed forward progress: launch the poller only after the producer's launch is enqueued, and give it one CTA.
- **Days.** 4. Do it only if R4-1 confirms that hop latency is what C1 pays for.

### R4-10: two session groups interleaved per layer on the resident path

- **Mechanism.**
  - The C6 batch is split into two fixed groups by session slot (3 + 3; deterministic). Each layer is issued on the single engine thread in a fixed order:
    1. attn(A, L), FFN entry(A, L);
    2. attn(B, L), FFN entry(B, L);
    3. res_wait(A) → acquire + launch experts(A, L);
    4. res_wait(B) → acquire + launch experts(B, L);
    5. finish(A), finish(B).
  - Both groups keep one owner per layer, so there is no dense duplication (E4's fills ×5) and no second drafter: the drafter stays batched across both groups.
  - Every queue is single-stream, as today. The peer runs experts(A, L) while the owner runs attn(B, L), which fills the peer's idle owner-phase time.
  - Per-row arithmetic does not depend on batch composition: the dense kernels pass the batch-invariance tests, attention is per row, and expert outputs go to rank slots. The 2026-11-29 two-lane prototype gave hashes identical to the single batch (6/6).
  - **This is the revived `WW_DECODE_PIPELINE`.** It lost at 25k in November, where host per-layer costs dominated and splitting re-read the ~150 shared experts. It was never ported to the resident path (CUDA 719 when combined).
- **Expected (C6 404k).**
  - Owner work per layer after the split: attention for both groups ~0.48 ms + owner expert half ~0.56 ms (×1.15 for experts no longer shared across groups) + ~0.2 ms other ≈ 1.24 ms. The peer's is ~0.84 ms.
  - The owner-bound floor is ~50 ms per target pass, against 70.1 traced.
  - Host issue for two groups is ~1.0 ms per layer (~42 ms per step) and becomes the binding constraint unless the attention segment replays as F9 `=2` graphs.
  - Realistic: −6 to −10 ms forward (expected −7). C1: 0 (one session, gated off). 25k: gated off (bandwidth-bound; splitting costs +15–25 % expert bytes).
  - Gate the split on ≥ 4 decoding sessions and mean context ≥ 128k.
- **Stage 0 (1.5 days, go/no-go).**
  - From the existing NVTX captures (CPU only), model per-layer host issue time per group (launch counts per range ÷ 2 versus fixed per group) and the owner/peer busy split by layer.
  - Measure the expert-byte inflation by re-grouping the recorded C6 routes (`WW_EXPERT_STATS` from a later gate boot, or the E2 statistics) into two groups of three sessions: distinct experts per layer, A + B against A ∪ B.
  - **Kill** if inflation > 30 % or if the modelled host time per step exceeds the modelled GPU floor without graphs.
- **Stage 1 (8–10 days).**
  - Port `forward_layers_lanes` to `forward_resident`: per-lane `PeerWork` links, router mailboxes, descriptor regions and collect destinations, all persistent.
  - Extend the arena v2 audit: lanes run on the same streams, so the same-stream reuse rule holds per lane order. Add `WW_DECODE_PIPELINE` to the allow-list as `Either` after a poison boot.
  - Unit test: the lane-split resident pass is bitwise equal to the single pass on recorded routes.
- **A/B.** Poison boot, then C / X (`WW_DECODE_PIPELINE=1`) / C, plus an nsys gate (one-GPU-alone time should fall from 44.6 ms), then essays and needles.
- **Gates.** Common gates; identical hashes required, since this lever is meant to be exact. VRAM floor ≥ control − 100 MiB: the second set of lane transients is ~50–100 MiB.
- **Risk.** High: the lane/peer buffer-lifetime history (error 719 in November), the host-issue ceiling, and expert inflation.
- **Days.** 10, plus 1.5 for stage 0.

### R4-11: host-free resident MoE for C1 (F9 stage D)

- **Mechanism.** Capture the post-routing segment (descriptor build, expert pass, collect, finish) into the decode graph. Resident hits run entirely on the GPU; a device-side miss flag aborts to the eager path for that layer.
- **Expected.** The host round trip per layer at C1 (route D2H, wake, acquire 27 µs, launch 45 µs): ~2 ms per C1 step at a ~0.8 conversion.
- **A/B.** As F9.
- **Risk.**
  - The miss problem of stage A §0, and LFU touches without host reads.
  - F2b showed that a device-built path can add latency instead of hiding it.
- **Days.** ~20. Revisit only after R4-1, R4-7 and R4-9.

## 5. Not in Round 4 (and why)

- **F4: the pin budget and plan.** E2's trade is zero-sum between 404k coding and 25k. It returns only if R4-1, R4-5 or R4-7 frees VRAM.
- **F7: radix select.** R3-4 already took the scorer; the selection chain is ~2.9 ms at C6 at conversion ≤ 0.3.
- **F3: meminfo cache.** Blocked until the untracked ~450 MiB transient is located (CPU task, `WW_ALLOC_TRACE` + verify).
- **The stage-boundary move (layer 20 → 21) for balance.** In a serial chain, balance between the GPUs does not shorten the step. It matters only once R4-10 overlaps them.
- **Already measured and closed:**
  - CT3 / K11 / adaptive budget;
  - E4 two-home threads;
  - F2 / F2b no-wait;
  - F9 B2 and indexer capture;
  - F8 stages 1b/1c;
  - arena v1;
  - async transients;
  - the slot fence;
  - CPU experts;
  - the lookahead prefetch;
  - two-chunk prefill.

## 6. Order of GPU sessions

| Session | Items | GPU time |
|---|---|---|
| 1 | R4-0 (queued), then R4-1 with its XT arm | ~1.5 h + ~1.5 h |
| 2 | R4-2 after the user's sudo step; R4-5 in the same session | ~1.5 h each |
| 3 | R4-3 clearing boots (can interleave with any session's controls) | |
| 4 | R4-6 screen, only if R4-1 gains ≥ 0.7 ms at C1 (**met 2026-12-06: 1.78 ms at equal memory**) | |
| — | R4-7 and R4-8 code in parallel on the CPU, then one session each | |
| — | R4-10 stage 0 on the CPU at any time; stage 1 only on a stage-0 go | |
| — | R4-9 only if R4-1 and R4-6 confirm that hops pay | |

Re-profile (light nsys, now with GPU metrics) after each promotion.
