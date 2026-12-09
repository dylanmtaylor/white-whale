<!-- status: open
conclusion: C1 host-time ledger and replay model: graphs not cost-effective; PDL (−0.16 to −0.52 ms modelled) is the only open launch lever.
link: ../../benchmarks/experiment-ledger.md#open-items-2026-12-09
-->
# C1 launch removal: host-time ledger, options and plan (2026-12-08)

CPU-only design study. No GPU, container or harness was used. Branch `docs/c1-launch-removal` from `main` `7d0cbec` (production r77: C1 18.67 ms per step, 331.4 tok/s at 6.19 tokens per step).

**Inputs**

- The r77 light nsys captures in `/tmp/r77/nsys` (not committed):
  - `GCC-c1` is the C1 control (126 steps).
  - `GX2-c1` is a second C1 capture of the same image; it has the same host path, and X2 changes only the indexer scorer.
  - `GC-c1` is host-only. Its `.nsys-rep` has no CUPTI kernel table; a fresh `nsys export` confirms this, so the r77 report's "GC C1 capture is empty" is a capture defect, not an export defect.
- The fixed `nsys_idle_ledger.py` outputs in `benchmarks/results/agents/r77-20261207/` (`GCC-c1.ledger.txt`, `.json`).
- Two new tools in `benchmarks/harness/analysis/`:
  - `nsys_launch_ledger.py`: host wall, API calls and launches per phase and layer, with the GPU time of what each phase issued.
  - `nsys_host_replay.py`: a trace-driven host-time model. It replays a capture with a changed engine-thread timeline and is the CPU go/no-go (§1.7).
- Raw outputs: [`benchmarks/results/agents/c1-launch-removal-20261208/`](../../benchmarks/results/agents/c1-launch-removal-20261208/).

**Production feature set assumed** (`benchmarks/harness/production.env`, checked against `GCC.env`):

- hop fusion `staging,tp,collect` (flag mode, direct TP return);
- `WW_EARLY_STAGING=1`, `WW_FETCH_SPLIT=1`, `WW_HC_SIDE_STREAM=1`, `WW_UPLOAD_STREAM=attn,route`;
- decode arena v2 (128 MiB), `WW_LAZY_CAPACITY=1`, the confidence policy.

Note: **`WW_SPLIT_ARGMAX=1` is on** in production.env and in every r77 arm. The brief says "split argmax off"; this note follows production.env.

## 0. Answer first

1. **Traced host time overstates the C1 lever about threefold.**
   - The critical-path walker books **2.20 ms** of host on the traced C1 path (GCC; GX2 2.40).
   - The replay model, calibrated to the untraced step, says a host that costs nothing (syncs kept) would shorten the untraced step by only **0.73–0.77 ms**.
   - The rest is tracer inflation, plus near-critical paths that take over: the peer chain, hop pollers, the blocking read-backs.
2. **The host is not the largest launch-related cost at C1. Kernel→kernel transitions are.**
   - About 2,500 same-stream transitions per step lie on the path at ~0.3 µs each.
   - Removing them all would be worth −0.63 ms. That is as much as the whole host, and only programmatic dependent launch (PDL) or fusion removes them. CUDA graphs do not.
3. **Graphs are not cost-effective at C1 on r77.**
   - F9 stage B/C revived (attention + dense + router per layer): **−0.14 ms** (−0.09 to −0.20).
   - Adding an expert-pass graph and a host-free tail: **−0.40 ms** (−0.11 to −0.53 with a 25 / 5 µs replay cost).
   - Cost: 2–5 weeks, +0.25 GiB VRAM per device and a fills risk. Almost all of (a)'s value sits in 4 of the 40 layers (0, 1, 19, 20), where a blocking copy resets the host's lead.
4. **Recommendation:**
   - **PDL on the hot same-stream kernel chains**, behind a dispatch-only flag: −0.16 to −0.52 ms modelled, 5–9 days, bit-exact by construction.
   - **Asynchronous in-layer copies** (Engram unpack, layer-20 hand-off): −0.10 ms, 2–3 days.
   - Graphs only if a later capture shows the host back on the path.
   - Program expectation: **−0.35 to −0.75 ms, i.e. 17.9–18.3 ms per step, 338–345 tok/s.**
5. **The requested stage-1 gate of −1 ms is out of reach for any launch-removal stage.** The model's floor for everything host- and launch-related is −1.48 ms (17.19 ms, 360 tok/s). §3 proposes gates sized to the model.

## 1. Host-time ledger at C1 on r77

All figures in §1.1–1.6 are **traced** (light nsys) unless marked otherwise. The traced C1 step is 20.40–20.44 ms; untraced it is 18.67.

### 1.1 Per phase (GCC-c1, `nsys_launch_ledger.py`, 120 full steps; per step)

| Phase | Host wall ms | Launches | Waits / records | Launch API ms | Blocking ms | GPU time issued (dev0 / dev1, ms) | Host ÷ GPU |
|---|---:|---:|---:|---:|---:|---|---:|
| Owner attention (`attention`, both devices' TP halves) | 6.34 | 1,657 (41.4 / layer) | 241 / 248 | 3.60 | 0.01 | 6.85 / 6.75 | 0.47 |
| Expand gap (`expand_prepare`, Engram, prepare) | 0.82 | 160 | 76 / 80 | 0.36 | 0 | 0.31 / 0.31 | 1.34 |
| MoE entry (router, top-k, shared expert, staging) | 2.25 | 600 | 80 / 160 | 1.31 | 0 | 1.67 / 1.65 | 0.68 |
| `res_wait` (route read-back, host blocked) | 3.66 | 0 | – | 0 | 3.46 | – | – |
| Expert acquire (`res_acquire`) | 0.59 | 87 | 2 / 2 | 0.21 | 0 | 0.15 / 0.15 | 1.91 |
| Expert launch (`res_launch`) | 1.60 | 536 | 2 / 2 | 1.22 | 0 | 6.29 / 6.30 | 0.13 |
| `res_finish` + rest of `moe` | 0.21 | 40 | 40 / 0 | 0.09 | 0 | 0.02 / 0.02 | – |
| Between layers (Engram gather, layer-20 hand-off) | 1.44 | 185 | 75 / 73 | 0.42 | 0.56 | 0.49 / 0.46 | 0.93 |
| Step tail: head + sampling + commit | 0.62 | 37 | 11 / 12 | 0.08 | 0.40 | 0.27 / 0.35 | 0.36 |
| Step tail: **drafter** (3 MTP stages, head, Markov select) | 1.72 | 220 | 8 / 13 | 0.47 | 0.92 | 0.92 / 1.51 | 0.33 |
| Step tail: next-step prologue | 0.03 | 4 | 0 / 2 | 0.01 | 0.00 | – | – |
| **Total** | **19.29** | **3,525** | **536 / 593** | **7.78** | **5.35** | 17.0 / 17.5 | |

- **Host / GPU** is (host wall − blocking) ÷ the kernel time of the work that phase issued, both devices summed.
  - Below 1, the phase issues faster than its kernels run, so it builds a lead.
  - Above 1, it consumes the lead.
- **The engine thread is busy 13.9 ms of the 19.3 ms traced step**; it blocks for the other 5.35 ms (3.46 of that in `res_wait`).
- **API calls per step:**
  - 3,525 launches (2.21 µs each traced);
  - 536 `cudaStreamWaitEvent` and 593 `cudaEventRecord`, i.e. **13.4 waits and 14.8 records per layer**;
  - 193 async copies, 195 `cudaEventQuery`, 66 blocking calls;
  - 3 `cudaMemGetInfo` at 45 µs each;
  - only **18 `cudaSetDevice`** (0.003 ms): there is no device-switch churn.
  - The 3,530 `cuKernelGetName` calls (0.30 ms) are the tracer's, not the engine's: no source file calls it.
- GC (host-only) and GX2 reproduce these figures within 3 % (`GC-c1.launch-ledger.txt`, `GX2-c1.launch-ledger.txt`).

### 1.2 Per layer (launches; host µs in brackets)

| Layer class | Attention | Expand | MoE entry | Acquire | Expert launch | Finish | Between | Launches / layer | Host issue µs / layer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain (e.g. 3–7, 9–12, 21–23) | 38 (141–149) | 4 (18) | 15 (54–57) | 2 (13–16) | 13 (39–42) | 1 (3) | 4 (19–20) | 77–78 | 290–300 |
| Indexer layers 24 / 28 / 32 / 36 | 49 (180) | 4 | 15 | 2 | 13 | 1 | 4–5 | 89 | 332–337 |
| Compressor + indexer layers 2 / 8 / 14 / 20 | 61–62 (240–260) | 4 | 15 | 2 | 13 | 1 | 4 | 100–101 | 393–422 |
| Layer 0 (after the step tail; Engram gather for layer 1 in "between") | 38 (163) | 4 (66) | 15 (81) | 2 | 13 | 1 | 17 (242, 0.29 sync copies) | 90 | 620 |
| Layer 13 (Engram gather for layer 14) | 38 | 4 (66) | 15 (76) | 2 | 13 | 1 | 17 (209) | 90 | 558 |
| Layer 19 (hand-off D2H to GPU 2) | 38 | 4 | 15 | 2 | 13 | 1 | 4 (278) | 77 | 552 |

Mean: **81.6 launches and 331 µs of host issue per layer**, against roughly 410 µs of GPU path per layer. That is 3,264 launches in the 40 layers and 261 in the tail.

### 1.3 How far the host is ahead: `res_wait` per layer

The host blocks in `res_wait` for **91 µs per layer on average**, which is its lead over the GPU at the read-back. The exceptions:

| Layer | Mean wait µs | Layer-steps with < 10 µs (no lead) |
|---|---:|---:|
| 0 | 5 | **97 %** |
| 1 | 54 | 12 % |
| 13 | 32 | **42 %** |
| 2–39 other | 65–164 | 2–17 % |

The per-layer route read-back resets the lead every layer: the host cannot bank the 3.66 ms per step of `res_wait` slack across layers.

In steady layers, attention issue (~145 µs per layer, host ÷ GPU 0.47 summed over both devices) runs barely ahead of the owner's attention kernels. Where a burst of 1–2 µs kernels (`prepare`, `mx_sum`) meets 2 µs launches, the GPU catches up locally ("c host issue (attn)", ~10 µs per layer).

Where the lead is zero, host issue is on the path:

- step start (layers 0–1, after the tail's proposal read-back);
- after the two synchronous Engram unpack copies (layers 0→1 and 13→14: pageable `cudaMemcpy` H2D of 17–35 KB, 130–230 µs each, because they drain the legacy stream);
- after the synchronous layer-19→20 hand-off (`move_activation`, D2H of 400–820 KB, 160–260 µs).

### 1.4 On the critical path (walker, `nsys_idle_ledger.py`, GCC-c1: 20.44 ms per step)

Kernels 16.58 ms, copies 0.75, **host 2.20**, hop latency 0.07, **back-to-back / launch latency 0.82**.

| Host on the path, by phase | ms / step | By layer | ms / step |
|---|---:|---|---:|
| Owner attention issue (`c host issue (attn)`) | 0.67 | Layer 0 | 0.37 |
| Step tail / drafter host (`b5`) | 0.56 | Layer 1 | 0.28 |
| MoE entry issue | 0.28 | Layers 13 / 14 (Engram) | 0.14 |
| Between ranges (expand, Engram, hand-off) | 0.27 | Layers 19 / 20 (hand-off) | 0.15 |
| Acquire / launch decisions (`b2`) | 0.16 | Tail (40) + pre | 0.51 |
| `cudaMemGetInfo` / `cudaMalloc` / event queries (`b3`) | 0.13 | Other 34 layers | ~0.74 (~22 µs per layer) |
| Sync wake-ups, sync copies | 0.11 | | |

**Launch gaps on the path:**

- 0.77 ms of same-device back-to-back gaps: about 2,500 transitions at 0.2–0.4 µs, every one of them "launch issued" (the host was ahead);
- 0.05 ms of launch-to-start latency;
- 0.07 ms of cross-device hop latency.

The top on-path pairs (`--pairs`) are the dense triple and the hop kernels:

| Pair | ms / step |
|---|---:|
| `prepare → mx_project` | 0.044 + 0.025 |
| `mx_project → mx_sum` | 0.043 + 0.025 |
| `mx_sum → hop_poll` | 0.028 |
| `expand_prepare_v2 → stable_dot` | 0.036 + 0.030 (legacy-implicit) |
| `hop_interleave_split → expand_prepare_v2` | 0.027 |
| `mx_sum → mix_update` | 0.024 |
| `mx_sum → qkv_prep` | 0.021 |
| `hop_poll → hop_interleave_split` | 0.017 |
| `hop_push → prepare` | 0.017 |

### 1.5 Host-bound or GPU-bound, per phase

| Phase | Verdict | Evidence |
|---|---|---|
| Owner attention, layers 2–39 | **GPU-bound with a thin lead.** Host issue is hidden except for ~10 µs per layer of local catch-up | host ÷ GPU 0.47; host waits 65–164 µs at the next read-back |
| Owner attention, layers 0, 1, 14, 20 | **Host-bound** (no lead after a sync) | `res_wait` < 10 µs in 97 % of layer-0 steps; 0.65 ms on the path at layers 0–1 |
| Expand gap | Host-bound locally, but small (4 launches) | host ÷ GPU 1.34; 0.35 ms on the path, mostly layers 0 / 13 / 19 |
| MoE entry | Mostly GPU-bound | host ÷ GPU 0.68; 0.28 ms on the path |
| Route read-back → expert pass | **GPU-bound** | top-k end → first expert kernel takes 41.8 µs (p50 40.1), but the owner idles only **4.3 µs** of it (p50 2.5): the shared expert covers the round trip (`GCC-c1.readback-chain.txt`). The wake → first expert launch is 5.2 µs |
| Expert pass (`res_launch`) | **GPU-bound** | host ÷ GPU 0.13 (536 launches, 12.6 ms of GPU work) |
| Acquire / finish | Host-bound but short | 2 + 1 launches per layer; 0.16 ms on the path |
| Step tail (head, sampling, commit) | GPU-bound plus sync round trips | host ÷ GPU 0.36; 2 sample/commit read-backs |
| **Drafter** | **GPU-bound** | 1.71 ms wall, device 1 busy 1.51 of it (§1.6) |

### 1.6 The drafter's share

Per C1 step (`nsys_drafter.py`, `nsys_c1_next.py tail`):

- **Window (traced):** 1.72 ms of the 20.4 ms step.
  - Forward: 1.15 ms (3 MTP stages + drafter head).
  - Select: 0.57 ms (9 sequential `markov_parts` + confidence + read-back).
- **Calls:**
  - 220 launches, i.e. **6.2 % of the step's launches**;
  - 0.47 ms of launch API;
  - 1.46 ms of API time in total, of which 0.92 ms blocks: 3 drafter `router_wait` (0.35), 2 proposal read-backs (0.52), expert-miss uploads (0.05).
- **GPU:** device 1 is busy 1.51–1.56 ms and device 0 0.92 ms (0.50 of that spinning in `hop_poll`).
- **Host-gated idle of the drafter GPU inside the window: 0.16 ms.**
  - Only ~0.04 ms of it is launch issue, plus ~0.02 ms of host code.
  - The rest is the proposal read-back round trip (0.075), the router gate (0.014) and copies.
- **Model (§1.7):**
  - drafter launches and host code free (`D`): **−0.015 ms** untraced;
  - the whole tail's non-blocking host work free (`T`): **−0.075 ms**.
- **Conclusion:** the drafter is serial tail time, but **GPU time, not host time**. Moving its launches off the path is worth ≤ 0.02 ms. Its levers are kernels and the copies (logits P2P 52 µs, expert-miss H2D 63 µs; c1-next-levers §2.2).

### 1.7 Host-time model: what launch removal can buy (CPU go/no-go)

`nsys_host_replay.py` replays every GPU op with its traced duration under:

- stream order;
- event edges (record → wait chains resolved through op-less streams);
- legacy NULL-stream implicit synchronization (blocking streams only);
- elastic hop pollers (each poller matched to its push or signal on the other device);
- the engine thread's calls in their original order, with blocking calls waiting for their replayed completion.

Scenarios then change only the host timeline. Validation and calibration:

- **`base` reproduces the trace within 1 %:** GCC 20.20 against 20.40 ms; GX2 20.14 against 20.34. At C6 the model is 2.4 % pessimistic, so only deltas are read there.
- **Tracer overhead accounts for only part of the trace/untraced gap.** Removing CUPTI's per-call host overhead (0.7 µs per launch, 0.3 µs per other call, `cuKernelGetName`) recovers only 0.38 of the 1.75 ms between them. The trace therefore also inflates kernel time.
- **Kernel scale.** A kernel-duration scale of **0.93** puts `untraced` on the measured 18.67 ms (18.70). All scenarios below use it.

**Results, C1, untraced-calibrated (Δ against `untraced` = 18.70 ms; GX2 in brackets):**

| Scenario | What changes | Δ C1 ms |
|---|---|---:|
| `free` | host infinitely fast (every non-blocking call and host gap = 0; blocking waits kept) | **−0.73** (−0.78) |
| `freeSR` | `free` + no in-layer sync copies + no route read-back wait | −0.77 |
| `P` | PDL everywhere: same-stream kernel→kernel gap 0.3 → 0 µs | **−0.63** (−0.62) |
| `P` at 0.15 µs | half of the gap removed | −0.32 |
| `P`, dense family only (`prepare`, `mx_project`, `mx_sum`, `stable_dot`, …) | ideal / half | −0.31 / −0.16 |
| `P`, dense + hop + MoE chain | ideal / half | −0.52 / −0.26 |
| `A` | F9 stage B/C graphs on every layer (eager index/compressor body), 12 µs per replay | **−0.14** (−0.20) |
| `L0` | graphs on layers 0, 1, 19, 20 only | −0.13 (−0.14) |
| `A_all` | `A` with the bodies captured too | −0.19 |
| `B` | expert-pass graph, every layer (zero GPU cost assumed) | −0.19 (−0.21) |
| `AB` / `ABT` | + tail host free | −0.33 / −0.40 (−0.39 / −0.46) |
| `S` | Engram unpack + layer-19 hand-off made asynchronous | **−0.10** (−0.11): Engram alone −0.06, hand-off alone −0.01 |
| `R` | route read-back wait removed, zero GPU cost | −0.33 (F2b measured +2.0 ms for the real sync-free path) |
| `E` | every launch 0.5 µs cheaper | −0.15 |
| `C` | 3 : 1 fusion everywhere, GPU work unchanged (upper bound) | −0.75 |
| `T` / `D` | step-tail host free / drafter host free | −0.075 / −0.015 |
| `SABTP` | S + A + B + T + P | −1.16 |
| `freeSRP` | everything host- and transition-related | **−1.48** (17.22) |

**Sensitivity** (`GCC-c1.host-replay-sensitivity.txt`):

- Graph replay cost 5 / 25 µs moves `A` to −0.17 / −0.09 and `B` to −0.31 / **+0.06**.
- Launch latency (0.5–2 µs) and wake latency (1–6 µs) move every Δ by ≤ 0.05.
- Recalibrating with a 1.2 µs CUPTI launch overhead (kernel scale 0.94) shrinks `free` to −0.58 and leaves `P` unchanged.

**At C6** (GCC-c6, deltas only): `free` −1.54, `P` −0.69 (dense family at half −0.16), `B` −0.41, `A` −0.18, `S` −0.06. No option makes C6 worse in the model.

**Why the walker's 2.20 ms shrinks to ~0.75.**

- Under the trace, a host that costs nothing saves 1.06 ms (`free` at kernel scale 1), not 2.20. The rest is the next-longest path:
  - the peer's TP halves and expert half;
  - the hop pollers (1.75 ms of flag-wait spans on the path);
  - the blocking read-backs, which bind as soon as the host stall is gone.
- The untraced host is also cheaper, so its lead is larger.

## 2. Options

### (a) F9 stage B/C revived: head + tail graphs per layer (attention, dense, router, shared expert)

**What exists.** `WW_DECODE_GRAPH=2` is on `main`, default off and refused by four production features:

- multi-device capture (head 19 nodes, tail 37);
- a fixed per-device region (19.6 MiB);
- row buckets and fingerprints.

It was measured on r68c: −0.33 ms of 26.6, every C1 step fully replayed, fills ×1.16, VRAM −0.2 to −0.27 GiB per device ([report](../../benchmarks/reports/f9-graph-stage-bc-20261206.md)).

**Expected at C1 on r77: −0.14 ms** (−0.09 to −0.20). Graph-addressable both-idle time is now **0.29 ms** per step (`nsys_graph_gate.py`: attention 0.20, expand 0.04, MoE entry 0.06), against 1.14 at r68c when F9 got −0.33. C6: −0.18 modelled. At r68c it was +1.1 % (noise) with a 36-row bucket cap: 31 % of C6 404k steps fall back.

**Exactness.**

- A replay launches the captured kernels with the captured arguments. It is bit-exact if every input sits at the captured address and every per-step value is data.
- F9's answer to arena v2's bump allocation is to keep the graph segments out of the arena:
  - segment transients bump-allocate from a fixed region (`Runtime::graph_cursor`), so every replay sees the capture's addresses;
  - the eager body runs with the cursor off on ordinary arena-v2 slices;
  - per-step values (rotary rows, `FastTok` descriptors, window pairs) go through device tables uploaded before the replay;
  - fingerprints (dense-scratch epoch, TP staging epoch, arena base, read-back buffer, attention workspace address) drop and recapture a stale graph.
- **Arena v2 does not refuse graphs**: `WW_DECODE_GRAPH` is not on its allow-list (stage-B/C §2.5; `src/decode_arena_v2.rs` lists only `WW_MOE_CUDA_GRAPH`). The refusals are the four below.
- No `cudaGraphExecKernelNodeSetParams` is needed. A persistent per-step argument buffer (the device tables) already removes per-replay updates. Node updates would cost ~1 µs per node, as much as the launch they replace.

**What breaks with each production feature, and the fix:**

| Feature | What exactly breaks | Fix | Days |
|---|---|---|---:|
| Hop fusion `staging,tp,collect` (`src/hop.rs:275`) | A poller's expected sequence number is a kernel argument, so a replay would wait for a stale value. The landing buffers and flags are fixed (never freed: R4-9 §5.5), so addresses are not the problem | **Device-side counters** (R4-9 §5.4): each channel keeps `sent[ch]` on the producer side and `expected[ch]` on the consumer side in device memory, incremented by the push/poll kernels themselves. Eager and graph paths must both use them, or the two counters drift on the first eager fallback. Pollers inside a graph are legal: a device-side spin is an ordinary kernel node | 3 |
| TP push/poll (`tp`) | as above, plus the peer's half joins the capture | F9's multi-device capture already forks the peer stream through the projection's event waits; the hop side stream needs a capture stand-in, like F9's TP side streams | in the above |
| Early staging (`WW_EARLY_STAGING`, staging push on the hop / stage stream) | the stage stream is registered with the lifetime tracker (`join_readers` would record on a capturing stream) | an unregistered stand-in stream during recording (F9 §3 pattern); fork/join by events inside the capture is supported | 1 |
| HC side stream (`src/residual.rs:464`, `dense_contexts.rs:152`) | ineligible under any graph mode (F9's tail records `expand_prepare` and adopts `h` / `mix`) | the same stand-in: fork on an event, run the HC kernels on the side stream, join before the router. CUDA graphs express this as a fork/join; the cuBLAS side contexts must be created before capture (r76 already does this at boot) | 1.5 |
| Upload stream `attn,route` (`src/upload_stream.rs:81`) | F9 keeps its own fixed tables and its router read-back is an external event node in the graph; the upload stream falls back inside a capture | keep the per-layer table upload **eager**, on the upload stream, before the tail replay (legacy waits `copied` with an eager `cudaStreamWaitEvent`), and record `topk_done` as an external event node so `up` runs the route D2H eagerly. No memcpy node with a host source inside the graph, so no per-step graph update | 1.5 |
| Runtime flags (`src/runtime_flags.rs:376`) | every `/admin/flags` change is refused (400) on a graph boot, so no warm bracket | fold the flag-store epoch into the fingerprints (a flip drops every graph), and make `WW_DECODE_GRAPH` itself dispatch-only (replay only when on) | 1 |
| Fetch split / fetch stream, lazy capacity | not in this segment (expert pass) | – | – |
| Prompt release (`src/prompt_release.rs:33`) | refuses graphs | not in production.env; leave refused | – |

**Total and risk.**

- **Engineering: 10–12 days** (above + re-merging F9's segments onto the r77 attention: v2 kernels, `QKV_PREP_FUSE`, grouped dense; plus identity tests), plus 3 GPU days.
- **Risk: medium.**
  - Multi-device capture is proven.
  - The hop counters are new protocol.
  - +0.25 GiB per device cost F9 5–16 % more fills.

**ms per day: ~0.01.**

**Variant (a′), graphs only on layers 0, 1, 19, 20:** −0.13 for the same machinery cost. The value is where the lead is zero, but the refusals have to be lifted anyway.

### (b) Expert-pass graph on resident layers

**How many layers acquire nothing.**

- The r77 C1 phase filled 908 experts over 372 steps: **2.4 fills per step**, so ≤ 6 % of the 40 layers per step need an acquire.
- F2b measured the no-wait fix-up on 5.9 % of C1 layers.
- Not the ~0.3 per step of the brief. About **94 % of C1 layers are fully resident**.

**What a graph needs.**

- Today's 13 expert-pass launches per layer take grids and arguments from the host's acquire (jobs, rows per expert, slots).
- A replayable pass needs fixed-geometry kernels: upper-bound grids that read counts and slots from device memory. That is the `WW_RESIDENT_NOWAIT` kernel family.
- F2b measured that path at **+2.03 ms per C1 step** (+50 µs per layer: device builders, counts wait, read-back), with bookkeeping fixed.
- A miss still needs the host (acquire, upload), so every layer keeps the read-back sync. The graph would replace only the 13 launches after it.

**Value: −0.19 ms at zero GPU cost** (−0.31 to +0.06 with the replay cost; C6 −0.41).

- It comes from the host reaching the next layer's attention sooner, not from the read-back chain: that chain is already hidden, with 4.3 µs of owner idle per layer.
- `cudaGraphExecKernelNodeSetParams` on 13 nodes per replay costs as much as launching them.

**Days: 8–12. Risk: high** (fixed-geometry GPU cost, the fills / LFU bookkeeping of F2b). **Not recommended.**

### (c) Programmatic dependent launch, or fewer and bigger kernels, without graphs

**PDL.**

- How it works:
  - Launch with `cudaLaunchKernelEx` and `cudaLaunchAttributeProgrammaticStreamSerialization = 1`.
  - Put `griddepcontrol.wait` (`cudaGridDependencySynchronize()`) in the dependent kernel before its first read of a predecessor's output and before its first write to anything a predecessor reads.
  - The dependent grid's CTAs then launch while the predecessor drains, so the same-stream boundary (0.2–0.4 µs on the trace, plus the drain/fill ramp the trace books as kernel time) overlaps.
- **Exact by construction:**
  - same kernels, same arithmetic, same order;
  - `griddepcontrol.wait` is a no-op when the kernel is launched without the attribute, so one binary serves both arms.
- **Transitive safety:** a kernel completes only after its own wait returned, so a chain of PDL launches orders like the plain stream. A kernel launched with the attribute but without the wait could finish before its predecessor. Hence the rule: **attribute only on kernels whose source has the wait**.
- **Interaction:**
  - Nothing is refused. Event waits, legacy implicit edges and copies keep full serialization (the attribute only relaxes a kernel → kernel edge in one stream).
  - Hop pollers can take it: spin first, then wait, so the flag latency overlaps the predecessor's tail.
  - Captured graphs keep PDL as programmatic edges, so a later graph stage keeps the gain.
- **Unknowns for a GPU probe:**
  - whether the driver honours the attribute on the **legacy NULL stream** the engine issues on (`ds_stream()` returns 0);
  - how much of the 0.3 µs, and of the drain ramp, it recovers on sm_120.
- **Model:** dense family −0.16 (half) / −0.31 (ideal); + hop + MoE chain −0.26 / −0.52; all −0.32 / −0.63. C6: −0.16 (dense, half) / −0.69 (all, ideal).
- **Days:**
  - 5 for the dense family: a `ds_launch` helper, waits in `prepare`, `mx_project`, `mx_sum`, `stable_dot` (incl. WS), counters, the identity / "honoured" test, the probe;
  - +4 for hop, MoE and attention chains;
  - +3 for weight prefetch before the wait (stage 4 below).
- **Risk: low to medium.** A misplaced wait is a data race; the identity tests catch it only probabilistically, so the review rule is mechanical (§3 checklist).
- There are 303 `<<<` launch sites in `native/`. The hot set is ~20 kernels.

**Fewer, bigger kernels (~90 → ~30 per layer).**

- The model's ceiling for 3 : 1 fusion everywhere at unchanged GPU work is −0.75. GPU work does not stay unchanged:
  - `WW_FUSED_GEMV` (prepare + project + sum) was 4–5 % slower from its serial last-CTA sum;
  - `WW_DENSE_GROUPED` removed ~120 launches per step (estimate: `wq_a` + `wkv` grouped on 40 layers) and measured flat at C1 (r77 X3: 18.85 against 18.86–18.91);
  - owner-phase item E (an exact fused GEMV with a parallel ordered reduction) was estimated at −0.2 to −0.3 and rejected.
- Exact only kernel by kernel, with new reduction orders proved equal. **Weeks; medium-high risk. Not as a launch lever.** Fusions that are kernel wins anyway still count double (roofline §), but PDL gets the transition part without touching arithmetic.

### (d) Persistent megakernel for the owner attention phase

- One launch per layer that runs keys → qk → softmax → pv (plus the dense projections) from device-side work queues.
- **Bound:** the attention share of `free` plus the attention transitions, ≲ −0.3 ms at C1.
- **Cost:** 4–8 weeks. The block decompositions change, so exactness has to be re-proved for every kernel, and the TP halves and hop pushes have to live inside it.
- **Risk: high. Not recommended.**

### (e) Cheaper launches

| Item | Now | Value |
|---|---|---|
| Launch cost itself (`cudaLaunchKernelEx`, argument buffers, fewer per-launch lookups) | 2.21 µs traced, ~1.5 untraced; driver-bound | `E` (0.5 µs cheaper each): −0.15 ms. Not attainable without graphs; `cudaLaunchKernelEx` is not cheaper than `<<<>>>`. Realistic ≤ −0.03 |
| `cudaSetDevice` churn | 18 per step, 0.003 ms | none |
| `cudaStreamWaitEvent` / `cudaEventRecord` | 13.4 / 14.8 per layer (0.58 ms traced API per step) | halving them ≈ 0.05 ms of host, hidden behind the lead except at layers 0/1/14/20: ≈ −0.01 |
| `cudaMemGetInfo` | 3 per step × 45 µs, 0.08 on the traced path (b3) | a non-launch micro-item: serve the remaining calls from `WW_MEMINFO_CACHE`: ≈ −0.03 to −0.05 |
| Drafter launches off the critical path | 220 per step | `D`: −0.015 (§1.6) |

### (f) Not in the brief: remove the syncs that reset the lead

- **Asynchronous Engram unpack** (`native/engram.cu:73`, a pageable synchronous `cudaMemcpy` on layers 0→1 and 13→14):
  - Stage the gathered rows in a pinned ring (17–35 KB, so the 32 KiB upload-stream slots are too small) and `cudaMemcpyAsync` before `unpack`.
  - Same bytes.
  - **−0.06 ms** modelled; 1.5 days; low risk.
- **Asynchronous layer-20 hand-off** (`move_activation`):
  - `WW_DECODE_PEER_MOVE=1` exists, but is refused by arena v2 ("the source drops on return") and by hop fusion, and was −2 % in an old, pre-arena measurement.
  - It needs the source kept alive until the peer copy completes (a stream-ordered drop) and an arena-v2 audit entry.
  - −0.01 alone, **−0.10 together with the Engram copy** (`S`); +1 day; medium risk.
- **Route read-back** (`R`): −0.33 at zero GPU cost, but the only sync-free design measured lost 2 ms (F2 / F2b). Not a candidate.

### Ranking

C1 Δ is the untraced model (central, with its range). ms per day uses the central value.

| # | Option | C1 Δ ms | C6 | Exact | Days | Risk | ms / day |
|---:|---|---:|---|---|---:|---|---:|
| 1 | **(c) PDL, dense family** | −0.16 (−0.31 ideal) | −0.16 | yes | 5 | low | 0.03–0.06 |
| 2 | **(f) S: async Engram unpack + hand-off** | −0.10 | −0.06 | yes | 2.5 | low / med | 0.04 |
| 3 | **(c) PDL, + hop + MoE + attention chains** | further −0.10 to −0.32 | further −0.2 to −0.5 | yes | +4 | low-med | 0.03–0.08 |
| 4 | (c) PDL weight prefetch before the wait | not modelled (drain overlap of weight-streaming GEMVs) | + | yes | +3 | med | ? |
| 5 | (e) `cudaMemGetInfo` remainder | −0.03 to −0.05 | small | yes | 1 | low | 0.04 |
| 6 | (a) F9 B/C revived (or a′) | −0.14 (−0.09 to −0.20) | −0.18 | yes | 13–15 | med | 0.01 |
| 7 | (a)+(b)+tail | −0.40 (−0.11 to −0.53) | ~−0.6 (A + B, not run combined) | yes | 25+ | high | 0.016 |
| 8 | (b) expert-pass graph | −0.19 at zero GPU cost; likely positive with the fixed-geometry kernels | −0.41 | yes | 8–12 | high | ≤ 0.02 |
| 9 | (c) fewer, bigger kernels | ≤ −0.75 upper bound; measured fusions flat or slower | ? | per kernel | 20+ | med-high | – |
| 10 | (d) megakernel | ≲ −0.3 | ? | re-prove | 20–40 | high | < 0.015 |
| – | (e) launch cost, waits, `cudaSetDevice`, drafter launches | ≤ −0.03 each | – | yes | – | – | – |

## 3. Recommendation and staged plan

**Do not revive graphs now.**

- At r77 the C1 host has a lead in 36 of 40 layers.
- Graphs remove host issue that is already hidden, and leave the kernel→kernel transitions, which the model prices as large as the whole host, untouched.
- Do the transitions first (PDL), then the two lead-resetting syncs. Re-run the model on the resulting capture before deciding on graphs.

| Stage | Content | A/B mode | Days | Gate (all stages: identical `rows[*].sha256` in every phase, `check.py` PASS, Xid unchanged, no fatal line) |
|---|---|---|---:|---|
| **0 (done here, CPU)** | host-replay model on GCC / GX2 / GC; go for PDL, no-go for graphs | – | – | – |
| **1a** GPU probe (GPU owner) | standalone: a chain of the C1-shape dense triples (6 rows: `wq_a`, `wkv`, `wo_b`, shared `w1`) ×1,000 on the **legacy stream**, with and without the attribute; untraced wall per transition, plus a `%globaltimer` check that the dependent's first instruction runs before the predecessor's last CTA ends | – | 0.5 | **go if ≥ 0.15 µs saved per transition and overlap seen on the legacy stream.** If not honoured there, the fallback is the per-thread default stream (`cudaStreamPerThread`), which changes implicit-sync semantics and needs its own audit (+3 days) |
| **1b** `WW_PDL=dense` | `ds_launch_pdl` helper; `griddepcontrol.wait` as the first statement of `prepare`, `mx_project` (all tile / WS variants), `mx_sum`, `stable_dot`; counter `pdl_launches`; runtime-flags registry entry (dispatch-only: per-launch attribute, identical kernels) | **warm** bracket `C X1:WW_PDL=dense C X1 C`, phases `pre,c6,c1,25k`, 2 samples; then one cold nsys gate (GC vs GX1) | 4 | **C1 ≤ −0.12 ms in both samples** (model −0.16 half / −0.31 ideal; control spread ~0.06); C6 d+f+f not worse (≤ +0.1 ms); 25k ≥ −0.5 %; nsys: on-path back-to-back for the dense pairs ≤ 60 % of GCC. **Kill the PDL program if C1 > −0.06 ms in both samples** |
| **2** `WW_PDL=dense,hop,moe,attn` | waits in the hop poll/push/interleave kernels (poll: spin, then wait), expert `rotate_input` / `project` / `prepare_down` / `rotate_output` / scatter / finish, `route_topk`, `expand_prepare_v2`, the attention v2 chain and `qkv_prep` | warm, as 1b (X2 against X1 and C) | 4 | C1 ≤ −0.10 ms beyond stage 1; C6 d+f+f ≤ −0.2 or flat (keep-gains) |
| **3** `WW_ENGRAM_ASYNC=1` (+ the hand-off) | Engram unpack through a pinned ring + `cudaMemcpyAsync`; then the layer-20 hand-off as a stream-ordered peer copy with a v2 allow-list entry and a poison boot | warm for the Engram flag (dispatch-only); **cold** A/B/A for the hand-off (arena audit, boot refusal) | 1.5 + 1 | C1 ≤ −0.04 (Engram) / ≤ −0.08 (both), C6 flat; poison boot clean |
| **4** PDL weight prefetch | in `mx_project` / `stable_dot` / expert `project`, issue the first weight-tile loads (weights only, never activations) before the wait | warm | 3 | C1 ≤ −0.05 beyond stage 2 or drop (keep-gains on C6) |
| **5 (conditional)** graphs (a′ / a + T) | only if a capture of the stage-1–4 build, run through `nsys_host_replay.py`, prices `A` ≥ 0.3 ms (the host back on the path because kernels got faster) | cold A/B/A (capture is boot-time) unless the runtime-flags graph epoch is built first | 13–15 | C1 ≤ −0.3, fills ≤ ×1.05, VRAM floor ≥ control − 0.3 GiB |

**Program expectation (stages 1–3): −0.35 to −0.75 ms**, i.e. C1 17.9–18.3 ms per step, **338–345 tok/s**.

**On the requested gate "stage 1: C1 −1 ms or better".** No stage can pass it. The model bounds:

- an infinitely fast host (syncs kept) at −0.73 ms;
- PDL everywhere at −0.63;
- everything host- and transition-related together at −1.48.

The only single item near −1 ms would be the ideal of PDL on every kernel combined with graphs (`AP` −0.80, `ABTP` −1.09), i.e. the whole program, not stage 1. If −1 ms per stage stays the bar, the conclusion is that **launch removal is not where C1's next millisecond is**. That millisecond is in kernels:

- the expert pass, 5.3 ms of the path;
- owner attention dense + indexer, 4.9;
- the step tail (head + drafter), 1.86 ms busy on device 1;
- and the 1.75 ms of hop-poller spans, which are cross-device dependency time.

### REVIEW-CHECKLIST (for the stage-1b/2 implementer)

**Default path**
- [ ] `WW_PDL` unset / `0`: every launch goes through `<<<>>>` exactly as today, or `cudaLaunchKernelEx` with no attributes (identical semantics); `/metrics` omits `pdl_launches`.
- [ ] Parse: unset / empty / `0` / a comma list of `dense,hop,moe,attn`; anything else is a startup error (unit test).

**Ordering (per kernel given the attribute)**
- [ ] The kernel source calls `griddepcontrol.wait` (or `cudaGridDependencySynchronize()`) **before its first global read of any buffer a predecessor writes and before its first global write to any buffer a predecessor reads**. Only weights, constants, `__grid_constant__` arguments and shared-memory setup come before it. A grep-able marker comment sits at each wait.
- [ ] The attribute is set only on launches of kernels that contain the wait (a static table keyed by kernel symbol, checked by a unit test against the `.cu` sources).
- [ ] No kernel calls `griddepcontrol.launch_dependents` (early trigger) in stage 1. Implicit triggering at CTA exit only.
- [ ] Pollers: spin on the flag, then wait, then exit. The consumer of a poller keeps its own wait.
- [ ] Cross-stream edges (event waits, legacy implicit sync, upload-stream `copied` / `ready`, hop side stream) are unchanged; PDL relaxes only same-stream kernel → kernel edges.

**Scope**
- [ ] Decode only (`!target_prefill`) in stage 1; prompt chunks keep plain launches.
- [ ] Arena v2: no lifetime change (same streams, same order of completion as observed by events). Add an allow-list entry "audited either way" with this argument; one poison boot anyway.
- [ ] Hop fusion, upload stream, HC side stream, early staging, fetch split: no refusal needed (argue each in the doc).
- [ ] Runtime flags: registered as dispatch-only (B1-type); flipping between steps changes only launch attributes.

**Tests / observability**
- [ ] GPU identity test: outputs bit-identical with the flag on / off for every family (counters assert the PDL launches ran).
- [ ] "Honoured" test: `%globaltimer` stamps show overlap on the legacy stream (non-vacuity).
- [ ] Negative control: a test kernel with the wait moved after its first read shows a mismatch under a slow-predecessor schedule (a delay loop) in at least one of N runs, to prove the test can see a misplaced wait.
- [ ] `gen_override.py` EXTRA, `override.yml` regenerated, `docs/engine.md` row; `git diff | grep 'sk-'` clean.

## 4. Ceiling

C1 at 6.19 tokens per step:

| Assumption | C1 step ms | tok/s |
|---|---:|---:|
| Today (r77, untraced) | 18.67 | 331.5 |
| **Host on the path → 0.5 ms (model: the untraced host on the path is 0.77 ms)** | **18.40** | **336.4** |
| Host on the path → 0 (`free` / `freeSR`) | 17.90–17.94 | 345–346 |
| Recommended program (PDL + async copies), expected | 17.9–18.3 | 338–345 |
| + every same-stream transition gone (`freeSRP`, all host and launch effects) | 17.19 | **360** |
| Naive arithmetic on the traced walker: (20.44 − 2.20 + 0.5) × 18.67 / 20.42 | 17.13 | 361 (overstated: it assumes the traced 2.2 ms is untraced, removable host and that no other path takes over) |
| Kernel floor: on-path kernels 16.58 traced × 0.93 + on-path copies 0.75 | ~16.2 | ~382 (not reachable by launch removal) |

The r77 plateau sentence "below ~17 ms only decode graphs help" should read: **below ~17.9 ms nothing host-side helps, and below ~17.2 ms nothing launch-side helps.** The next 1–2 ms at C1 are kernel time (expert pass, owner attention, drafter) and cross-device dependency time (pollers).

## 5. Caveats and not verified

- **The model is a replay, not a measurement.**
  - It omits SM and copy-engine contention, allocator-implicit syncs and any change in kernel duration from overlap.
  - Same-stream gaps are a constant 0.3 µs.
  - It is 1 % optimistic at C1 and 2.4 % pessimistic at C6.
- The untraced calibration is one uniform kernel scale (0.93). Kernel inflation under CUPTI is certainly not uniform.
- **PDL is priced only as the removal of the measured end → start gap.** Real PDL can do better (drain overlap, prefetch before the wait) or worse (not honoured on the legacy stream). Stage 1a decides it in half a day.
- **Pollers are matched to producers heuristically:** 29,502 of 32,249 matched. Unmatched pollers keep their traced span, which is conservative for every scenario.
- **The F9 replay cost** (12 µs for a two-device replay of ~10 runtime calls) is an estimate. `B` changes sign between 5 and 25 µs.
- **Single image, single workload** (r77 C1 404k coding, warm prefix). Steps at other row counts or with more fills (the C1 phase averages 2.4 fills per step) were not split out.
- **Not built:** every option above. Only the two analysis tools and their outputs are committed.

## Files

- `benchmarks/harness/analysis/nsys_launch_ledger.py` (new): per-phase and per-layer host / launch ledger.
- `benchmarks/harness/analysis/nsys_host_replay.py` (new): the host-time replay model and its scenarios.
- [`benchmarks/results/agents/c1-launch-removal-20261208/`](../../benchmarks/results/agents/c1-launch-removal-20261208/):
  - `GCC-c1.launch-ledger.txt` (`--layers`), `GX2-c1.launch-ledger.txt`, `GC-c1.launch-ledger.txt` (host-only);
  - `GCC-c1.host-replay.txt` (all scenarios, GX2 cross-check, PDL subsets, S split), `GCC-c1.host-replay-sensitivity.txt`, `GCC-c6.host-replay.txt`;
  - `GCC-c1.readback-chain.txt` and `readback_chain.py` (top-k → expert-pass chain);
  - `GCC-c1.sync-copies.txt` and `syncs.py` (synchronous copies by layer);
  - `GCC-c1.graph-gate.txt` (F9's gating metric on r77), `GCC-c1.drafter.txt`, `GCC-c1.tail.txt`, `GCC-c1.api-census.txt`.
- The nsys captures and exports stay in `/tmp/r77/nsys` (not committed: the exports contain the container environment).
