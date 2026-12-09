<!-- status: open
conclusion: Host-light redesign of the head split: −0.45 to −0.70 ms expected for ~8.5 days; not started.
link: ../../benchmarks/experiment-ledger.md#open-items-2026-12-09
-->
# R4-6b: a host-light, C1-gated head split (`WW_DECODE_TP_SOLO`), CPU design study (2026-12-07)

CPU-only. No GPU, container or harness was touched. Branch `docs/r4-6b-host-light-headsplit` from `main` `0e0e82a` (production r71: C1 404k 23.03 ms per step, 275 tok/s; C6 `forward_ms` 53.6).

**Inputs.**

- The r70 R4-6 screen ([r70 report](../../benchmarks/reports/r70-c1-levers-20261206.md), Step 8). Its read-only SQLite exports in `/tmp/r70-nsys`:
  - `GSC-c1` = XS: `WW_DECODE_TP=1`, arena off, 90 steps, traced 28.38 ms;
  - `GC-c1` = the control: r69 production, arena v2 on, 95 steps, traced 26.95 ms.
  - Both ran the r69 env (no hop fusion, no HC side stream), C1-only boots.
- The r71 production C1 capture `/tmp/r71-nsys/GX1C-c1` (104 steps, traced 24.72 ms) as the baseline for the new design.
- [R4-6](r4-6-c1-headsplit-2026-12-06.md) (incl. §8 exactness fix, §9 screen), [idle attribution](idle-attribution-2026-12-06.md), [C1 next levers](c1-next-levers-2026-12-06.md) (branch `docs/c1-next-levers`), [R4-9 hop fusion](r4-9-hop-fusion-2026-12-06.md), [C1 levers](c1-levers-2026-12-06.md), upload stream (`experiment/upload-stream`, `docs/notes/upload-stream-2026-12-07.md`).
- Code on `main`:
  - `src/attention.rs`: `forward_group` gate `:2529`, `forward_group_tp` `:3170`, `tp_mirror` `:709`;
  - `src/runtime.rs`: `buffer` `:1978`, `buffer_on` `:2755`, `on_device` `:2768`, `tp_decode_ready` `:2796`, `tp_grouped_halves` `:3016`;
  - `src/parallel_dense.rs` (`project` `:349`, `project_split` `:500`, `project_halves` `:567`), `src/moe.rs` (`run_pressure` `:650`), `src/decode_arena_v2.rs:111`;
  - `native/attention.cu:1017` (`ds4_peer_fork`), `native/dense.cu:680` (`ds_pinned_h2d`), `native/hop.cu`.

**Tool.** `benchmarks/harness/analysis/nsys_api_census.py` (new, read-only, committed here):

- `api`: CUDA API calls per step on the engine thread, plus host busy time = window − blocking syncs;
- `kernels A B`: whole-step kernel time per (name, device);
- `shapes`: per-launch duration by grid;
- `polls`: hop poller spans by neighbour kernels.

Per-range figures come from the existing `nsys_range_api.py`. All figures are **traced** (light nsys) unless marked untraced. µs per layer = ms per step ÷ 40.

## 0. Verdict

**1. Host. The paper host model is a GO.** The as-built path added **+7.9 ms of host busy time per step** (traced): 15.6 → 23.5 ms, or +198 µs per layer.

- Nearly all of it reached the critical path, because the host lost its ~140 µs lead in attention: host on the path went 1.9 → 9.9 ms.
- The top items (§1):
  1. 561 more kernel launches per step;
  2. an allocator churn loop: expert-miss pressure passes free every idle pooled peer transient, and the next layers `cudaMalloc` them again;
  3. +38 µs per layer of Rust host code;
  4. +1,665 event records and waits per step;
  5. three extra pinned uploads and two 2-D copies per layer.
- The host-light design (§3) adds **≈ +26 µs per layer of host issue** (+1.0 ms per step, traced) against r71 production. It removes the churn entirely: persistent buffers, arena v2 on.
- **Host on the path is estimated at 1.7–1.85 ms per step,** against 1.66 for r71 and 1.89 for the r70 control. That is under the 1.9 target and far under the 3 ms stop line.

**2. Kernels. The premise of the brief does not hold.** The screen's "18.9 → 13.7 ms of kernels on the path" is not a kernel saving. It is a critical-path-walk artefact of a host-bound step (§2):

- **Whole-step GPU busy time rose** on both GPUs (+0.87 / +0.74 ms).
- **Nothing besides attention was split.** The indexer kernels are unchanged (`score_mma_keys` 409 / 413 µs per step), yet "attention/indexer" fell 2.05 ms on the path. The expert pass "fell" 1.29 ms, residual 0.64 ms and router 0.51 ms. They ran in the shadow of the host.
- **What is actually split:**
  - the attention core, measured 40.3 → 30.4 µs per layer per GPU (0.75×, not 0.5×);
  - `wo_a`, 23.2 → 16.6 µs (0.72×);
  - and it removes the `wq_b` return wait (~9 µs per layer in r71).
- **The earlier "realistic 17.97 ms" was the right order of magnitude.**

**3. Net, with the host-light design:**

| | ms per step |
|---|---:|
| On-path saving, traced | **−0.79 (stage 1) / −0.90 (stage 2)** |
| Expected, untraced | **−0.45 to −0.70** |
| Ideal (exact 0.5× kernels, free hops) | −1.42, i.e. a C1 floor of **21.6 ms** |

**C1 ≈ 22.3–22.6 ms (280–284 tok/s, +2–3 %).** The brief's stage target of **≤ 21 ms is not reachable by this lever.** With the queued levers (L1/L1b/L2/L3) and R4-2, the cumulative projection reaches 21.0–21.5 ms (§7).

**4. Recommendation.**

- **Do not start the build now.**
  - It is exact and the host problem is solved on paper, but it is a −0.6 ms lever costing ~8.5 days: score ≈ 0.6 × 0.5 ÷ 8.5 ≈ **0.035**.
  - L1 scores 0.08.
- **Queue it after L1/L1b/L2/L3.** Its descriptor bundle reuses L1's upload ring.
- **Use the stage gates of §6** (≥ 0.4 ms below both controls). The ≤ 21 ms target belongs to the cumulative plan, not to this lever.

## 1. Host-cost inventory of the as-built `WW_DECODE_TP=1` path (XS = GSC-c1 against GC-c1)

### 1.1 Whole step, engine thread (the only issuing thread in both captures)

| | GC (control, arena on) | XS (as-built, arena off) | Δ per step | Δ per layer |
|---|---:|---:|---:|---:|
| Traced step | 26.95 ms | 28.38 ms | +1.43 | |
| API calls | 8,933 | 12,594 | +3,661 | +91.5 |
| Blocking syncs: `cudaEventSynchronize` + sync `cudaMemcpy` | 11.37 ms | 4.89 ms | −6.48 (the host stopped waiting: it became the bottleneck) | |
| **Host busy (window − blocking)** | **15.58 ms** | **23.49 ms** | **+7.91** | **+198 µs** |
| Host on the critical path (ledger) | 1.89 ms | 9.92 ms | +8.03 | |

Host busy for r71 production (GX1C-c1) is 14.92 ms of 24.72. That baseline is used in §3.

### 1.2 By API call, whole step (traced; mean µs per call in brackets)

| Call | GC per step | XS per step | Δ calls per layer | Δ ms per step | Where it comes from in XS |
|---|---:|---:|---:|---:|---|
| `cudaLaunchKernel` | 3,253 (2.21) | 3,814 (2.27) | **+14.0** | **+1.44** | Peer: q rotation, 4 attention kernels, `window_rows`, out rotation, `wo_a` half ×3. BF16 `wo_b` exchange: `pack_bf16` ×2 and `unpack_cols` ×2 per layer (`project_halves` default path). Minus the q `interleave` |
| `cudaMalloc` | 9.7 (16.3) | 108.7 (13.2) | +2.5 | **+1.28** | Pool misses on pooled transients: 68 per step inside `attention` (peer `q_peer`/`o_peer`/`packed_peer`/picks/`tok_peer`/`peer_freqs`/`peer_table`, `buffer_on` `:2755`, exact-length pool, `WW_POOL_CLASSES=0`), 22 inside `moe` |
| `cudaFree` | 9.8 (13.1) | 109.1 (10.3) | +2.5 | **+0.99** | **102 per step inside `res_acquire`**, in bursts of 16–153 frees in ~7 % of layers: an expert miss → `reserve` → `run_pressure` (`moe.rs:650`) → `trim_scratch` frees every idle pooled buffer. The next layers `cudaMalloc` them again. Each burst also starts with `cudaMemGetInfo` (30–51 µs) and ~16 fence record/wait pairs |
| `cudaStreamWaitEvent` | 745 (1.14) | 1,540 (0.90) | +19.9 | +0.54 | `ds_tp_project_split` fork/join, `project_halves` exchange (2 per direction), `ds4_peer_fork`, pool fences |
| `cudaEventRecord` | 925 (0.48) | 1,796 (0.48) | +21.8 | +0.42 | same, plus one after every pinned upload (`ds_pinned_h2d`) |
| `cudaMemcpyPeerAsync` | 302 (4.38) | 384 (4.25) | +2.05 | +0.31 | packed rows, picks, compressed delta / ring (copy engine, owner stream) |
| `cudaMemcpyAsync` (pinned H2D) | 180 (2.22) | 300 (2.35) | +3.0 | +0.30 | peer rotary angles, peer `FastTok`, peer window pairs (each preceded by a ring-slot `cudaEventSynchronize`, +3 per layer, +0.28 ms of short blocking) |
| `cudaMemcpy2DAsync` | 0 | 80 (3.21) | +2.0 | +0.26 | `project_halves` BF16 input exchange |
| `cudaEventQuery` | 6 | 125 | +3.0 | +0.10 | pool epoch fences on peer transients |
| `cudaEventCreate` / `Destroy` | 3 / 3 | 78 / 78 | +1.9 each | +0.06 | `ds4_peer_fork` creates and destroys an event per layer (`native/attention.cu:1017`) |
| `cudaMemGetInfo` | 4.6 (39.6) | 6.0 (40.5) | | +0.06 | pressure passes |
| `cudaSetDevice` | 13 | 18 | | +0.001 | **Negligible:** `cudaSetDevice` is 0.17 µs. The "churn" is not the switch itself, but the per-call `on_device` bookkeeping in Rust (below) |
| **Σ non-blocking API** | 11.0 ms | 16.9 ms | | **+5.85** | |

### 1.3 By range (`nsys_range_api.py`), per layer

| Range | GC µs per layer | XS µs per layer | Δ | Of which |
|---|---:|---:|---:|---|
| `attention` (incl. `attn_q`) | 176.5 (API 131.8, host code 44.8) | 319.8 (API 237.0, host code 82.8) | **+143** | launches +32.8, `cudaMalloc` +25.8, pinned H2D +7.2 and its slot sync +7.0, peer copies +7.2, stream waits +9.0, records +7.0, 2-D copies +6.3, event query/create/destroy +2.5, **Rust host code +38.0** |
| `res_acquire` | 29.0 | 57.8 | **+29** | `cudaFree` +23.5, `cudaMemGetInfo` +1.5 (pressure passes) |
| `moe` minus `res_acquire` and blocking | | | ~+15 | `cudaMalloc` (22 per step), event record/wait from pool fences |
| `res_launch` | 47 | 46 | 0 | unchanged |

**The Rust host code (+38 µs per layer, `forward_group_tp`)** comes from:

- two `format!` name builds and `vector_ptr` hash lookups for the peer sink;
- a full `toks.clone()` plus the pointer rebase loop;
- the `ring_map` linear search per window pair;
- `words()` re-encoding of the descriptor tables twice;
- 8 pooled checkouts, each with an epoch-fence advance (`buffer` `:1978`);
- `on_device` save/restore pairs: 6 per layer, each re-entering `buffer` with `arena_bypass`;
- `tp_mirror` capacity checks.

### 1.4 Top contributors (traced ms per step of the +7.9)

| # | Contributor | ms | Removable by design? |
|---|---|---:|---|
| 1 | **Allocator churn**: `cudaMalloc` + `cudaFree` + `cudaMemGetInfo` + pressure fences | **~2.5** | **Yes, fully.** Persistent peer buffers and landings, arena v2 on, and no extra VRAM pressure from the duplicate `wo_a` rows (stage 2) |
| 2 | **Extra launches** (+14 per layer) | **1.44** | Partly. +11 per layer remain (the peer's work is real). The BF16 pack/unpack exchange (+4) disappears with fp32 landings. A peer-chain graph (optional stage 3) removes almost all of it |
| 3 | **Rust host code** in the TP path | **1.52** | Yes, mostly. The descriptor rebase stays (~2–3 µs per layer); names, lookups, pool checkouts and `on_device` go to boot-resolved pointers |
| 4 | **Event records/waits** (+42 per layer) | **0.96** | Yes. Flags replace them: 3 per layer remain (the side-stream fork and join) |
| 5 | **Copies and uploads** (+7 per layer: peer copies, pinned H2D, 2-D copies; plus their slot syncs) | **1.15** | Yes. One multi-segment push replaces the peer copies, and the peer descriptors ride the owner's existing upload: −1 upload per layer even against the control |
| 6 | Event create/destroy/query | 0.16 | Yes (persistent events, no pool fences) |

**Caveat: the arena-off confound.** No arena-off nsys control exists. The bracket prices arena-off at ~1.1 ms of untraced C1 step (SA/SB 27.42 / 27.47 against 26.45 / 26.27). So at most ~1 ms of the +7.9 is the arena-off pool path rather than `WW_DECODE_TP` itself. Contributor 1 needs both: arena off puts peer and owner transients in the pool, and the mirrors plus the duplicate `wo_a` rows supply the pressure (C1 fills ×1.23).

## 2. Kernel side: what the screen actually split, and the 13.7 vs 17.97 discrepancy

### 2.1 Whole-step kernel time (`nsys_api_census.py kernels GC GSC`)

| Kernel group | GC per GPU per layer | XS per GPU per layer | Note |
|---|---:|---:|---|
| Attention core: `fast_keys_g` + `fast_qk_g` + `fast_softmax_g` + `fast_pv_g`, 64 heads → 32 + 32 | 40.3 µs (keys 6.6, qk 19.0, softmax 3.0, pv 11.7) | **30.4 µs per half** (keys 6.4, qk 12.8, softmax 2.6, pv 8.7) | 0.75×. At 10 rows: 47.1 → 34.6 µs (keys 7.8 → 7.3, qk 23.3 → 15.9, softmax 3.1 → 2.6, pv 12.9 → 8.8). Only `qk` and `pv` shrink; `keys` (640 gathered rows, head-independent) and `softmax` sit near their floors |
| `wo_a` (`mx_project` grid 128×{1,2}×4 → 64×{1,2}×4) | 23.2 µs | **16.6 µs per half** | 0.72×: split-K stays 4 (`full_rows = 8192`, the exactness fix), so each half still runs 2+ waves of a latency-bound kernel |
| `transform_heads` | 3.6 per layer | 5.6 | +1 rotation launch per GPU per layer on the peer, ~2 µs each |
| `window_rows` | 0.8 | 1.6 | the peer ring receives the same writes |
| `pack_bf16` / `unpack_cols` | 0 | 1.0 / 0.85 per launch | BF16 `wo_b` exchange (`project_halves`) |
| **Indexer** (`score_mma_keys` …) | 409 µs per step (dev 0) | 413 | **unchanged: not split** |
| Expert pass, router, residual, head | | | unchanged within ±1 % |
| **GPU busy per step** | dev 0 13.60 / dev 1 14.99 ms | 14.47 / 15.73 ms | **+0.87 / +0.74 ms: total work went up** |

### 2.2 Why the walked path showed 13.7 ms of kernels

The ledger walks each step backward from the next `gather_embed`. At each gap it follows the binding predecessor. In XS the binding predecessor of most gaps is the host's launch call, because the host was 8 ms slower. So the walk passes through "host issue (attn)" and allocator segments. Everything the GPUs executed while the host was catching up is off the walked path. These sum to −5.2 ms:

| Group on the path | GC | XS | Δ | Real? |
|---|---:|---:|---:|---|
| owner attention/indexer | 3.61 | 1.56 | −2.05 | **Partly.** The core half is real (−0.40 ms at 40 layers). The indexer did not change: the rest is shadow |
| owner attention dense | 1.79 | 0.68 | −1.11 | **Partly.** `wo_a` −0.26 ms is real. The rest (`wq_a`, `wkv`, compressor: unsplit) is shadow |
| expert pass | 6.54 | 5.25 | −1.29 | **No:** shadow (per-launch durations unchanged, fills ×1.23 higher) |
| residual/hc/engram | 1.95 | 1.31 | −0.64 | No |
| router/shared/staging | 1.59 | 1.08 | −0.51 | No |
| peer TP-dense half | 1.68 | 2.10 | +0.42 | Real: `wq_b` split and `wo_b` halves still run |
| Σ | 18.92 | 13.71 | −5.21 | **Real kernel content: about −0.66 ms** (core −0.40, `wo_a` −0.26) |

**So the screen split exactly what R4-6 §1 said it would:**

- the attention core (qk/softmax/pv per head, not `keys`);
- `wo_a` by group;
- the q and output rotations.

**It did not split:** the indexer, the q/kv prep (`wq_a`, `wkv`, norms, compressor), `wo_b` (already TP), or anything in MoE. The earlier doc's realistic −0.93 ms (17.97) predicted a 0.6× core, about 0.5× `wo_a` and no hop change. The measured kernels give −0.66 ms of kernel content (0.75× core, 0.72× `wo_a`). Removing the `wq_b` return wait (below) brings the path figure back to ≈ −0.8 to −0.9 ms.

### 2.3 Path model per layer against r71 production (µs, C1 10 rows, traced)

**r71 production (fused TP hops).**

- `wq_b`: the owner runs its half (20), then a return poll that waits **9.0 µs mean** (`nsys_api_census.py polls GX1C-c1`: 43 owner TP-return polls per step per GPU, mean 8.9–9.1 µs, half of them `wq_b`), then `interleave`.
- Then `wkv` … indexer, core 40.3, `wo_a` 23.2.
- `wo_b`: push of the full 320 KB `down`, the peer half 20, the direct return; the owner waits ~9 µs, then `interleave_split`. After `wo_a` that is ~30 µs.

**Head split** (stage 2 form, §3):

| Segment | Change | µs |
|---|---|---:|
| `wq_b` return wait + `interleave` | gone (the peer keeps its q half) | **−10** |
| Attention core | 40.3 → 30.4 | **−9.9** |
| `wo_a` | 23.2 → 16.6 | **−6.6** |
| Peer lag into the exchange | side push of the ~33 KB payload (3.5) + fork + poll wake ≈ 5.5. The peer's half then reaches the owner after a 160 KB push (6.4) + wake (1). The owner's `wo_b` starts ~12.9 µs after its own `wo_a` instead of immediately, but no longer waits ~9 µs for the return | **+3.9** (stage 2) / **+6.7** (stage 1: the peer's push runs on its legacy stream ahead of its own `wo_b`) |
| **Net per layer** | | **−22.6 (stage 2) / −19.8 (stage 1)** |
| **Per step (40 layers)** | | **−0.90 / −0.79 ms traced** |

Ideal (0.5× core and `wo_a`, zero exchange cost): −41.8 µs per layer, −1.67 ms traced.

## 3. Design: `WW_DECODE_TP_SOLO=1`

### 3.1 Flag and gate

- **`WW_DECODE_TP_SOLO`**: unset / `0` = today's path; `1` = on. The ungated `WW_DECODE_TP` stays the research path and stays `Off` in the arena allow-list.
- **Requires** `WW_HOP_FUSION` with `tp` in flag mode, `WW_GROUP_ATTN/ROT/WIN=1` and `WW_FAST_ATTN=1`. Anything else gives a boot refusal line and the flag is inert.
- **Gate, evaluated once per scheduler step before layer 0** (all 40 layers use the same mode within a step). All must hold:
  - `SpecWidth::solo_step(verifying)` (`src/spec_width.rs:63`);
  - no prompt rows;
  - every span has `pos ≥ 64` and no replay window;
  - rows ≤ R_solo = `WW_SPEC_K_SOLO + 1` (10);
  - hop fusion enabled (it turns itself off after a timeout);
  - not capturing;
  - `tp_decode_ready`;
  - the session's mirror is `Ready` (§3.6).
- **Per-layer fallback** inside a gated step (a capacity check fails, a missing peer weight) runs today's TP-dense layer. The owner holds the full KV, window and picks, so this is always possible. The mirror is then marked `Stale` and rebuilt.
- **Counters:** `tp_solo_steps`, `tp_solo_layers`, `tp_solo_fallbacks{reason}`, `tp_solo_mirror_{builds,bytes,releases}`. **Boot line:** `decode tp solo: on (landings 0.4 MiB per GPU, R 10)`.

### 3.2 Per layer: what moves where (owner A, peer B; host order = listed order)

| # | Stream | Work | Replaces (r71) |
|---|---|---|---|
| 1 | A legacy | `wq_a`, q norm, then **fused `wq_b` "keep" variant**: push `qr` (40 KB fp32) into B's existing TP-input landing; A computes heads 0–31 into `q_home` | `ds_tp_project_fused` without the return: no direct-store signal on B, no poll / `interleave_split` on A |
| 1b | B legacy (same native call, one `cudaSetDevice`) | poll TP_IN; B's `wq_b` half (heads 32–63) into the **persistent `q_peer`**; **q rotation** on B (rotary rows from B's per-step slot) | B's return signal |
| 2 | A legacy | `wkv`, kv norm, pack, A's q rotation (32 heads), compressor, indexer (`apply_span`, unchanged). The host builds A's `FastTok`, A's window pairs (moved out of `finish_span`: they are pure geometry), **B's `FastTok` (rebased) and B's pairs** into **one** pinned bundle; one H2D to A | Today 2 uploads (`FastTok`, pairs): **−1 upload per layer** |
| 3 | A hop side stream | **HS push** (kind `HS_PAYLOAD` on B): segments packed window rows (10 KB), picks (≤ 20 KB), B's descriptors (0.8 KB), B's pairs (0.2 KB), compressed delta rows (0–1.2 KB, stage 2). One kernel, ≤ 6 segments, the last CTA publishes | as-built: 3–4 peer copies, 2–3 peer uploads, `ds4_peer_fork` |
| 4 | B legacy (one `cudaSetDevice`) | poll `HS_PAYLOAD`; (stage 2) `append_rows` of the delta into the mirror; 4 attention kernels on 32 heads with descriptors **in the landing**; `window_rows` (pairs in the landing); output rotation; `wo_a` groups 4–7 (stage 2: written with row stride 8192 straight into B's `HS_DOWN` landing, cols 4096–8191); **push** that half (160 KB fp32, 2-D: 10 rows × 16 KB) into A's `HS_DOWN` (stage 2: on B's side stream) | — |
| 5 | A legacy | 4 attention kernels (32 heads), `window_rows`, output rotation, `wo_a` groups 0–3 into A's `HS_DOWN` cols 0–4095, **push** that half into B's `HS_DOWN`; **poll** A's `HS_DOWN` | r71 `wo_b` input push of the full `down` |
| 6 | B legacy | poll B's `HS_DOWN`; `wo_b` half (`ds_project`, x = B's `HS_DOWN`) with the **direct return** into A's TP-return landing plus the signal (as r71) | r71 `wo_b` peer half |
| 7 | A legacy | A's `wo_b` half (x = A's `HS_DOWN`); poll TP return; `interleave_split` | unchanged |
| 8 | A legacy | `SideJoin`: wait `side_done` (the push read arena slices) | — |

**Hops per layer.**

| | r71 production | Head split |
|---|---|---|
| Hops per layer | 4 fused (`wq_b` in, out; `wo_b` in, out) | 5 channels: `qr` in, HS, down ×2 concurrent, `wo_b` return |
| On the path | | 3: HS lag, down exchange, return |
| Wire bytes on the path | 320 KB `down` + 330 KB `wq_b` return | 33 + 160 + 100 KB |

**Producer before poller, in host order:**

- `HS_PAYLOAD`: 3 → 4.
- B's `HS_DOWN`: 5 → 6. The B half of step 6 is issued after step 5.
- A's `HS_DOWN`: 4 → 5.
- TP return: 6 → 7.

`ds_hop_wait`'s pending-slot refusal enforces all four. The native entry points keep the order inside one call where both sides are in the same call (1/1b). The Rust caller issues 2 → 3 → 4 → 5 → 6 → 7.

**Landing reuse (write after read), checked by extending `engine_plan` in `tests/hop_fusion_stage0.rs`:**

- **B's `HS_PAYLOAD`.**
  - Readers: B's attention and `window_rows` of layer L.
  - Next writer: A's push for L+1, on a side stream forked from A's legacy stream after A's TP-return poll of L.
  - That poll waits B's signal, which B issues after its `wo_b` half, which follows the readers on B's stream.
- **A's `HS_DOWN`.**
  - Reader: A's `wo_b` half of L.
  - Next writer: B's push for L+1. It follows B's poll of `HS_PAYLOAD`(L+1), which follows A's fork past A's `wo_b`(L).
- **B's `HS_DOWN`.**
  - Reader: B's `wo_b` half of L.
  - Next writer: A's push for L+1, on A's legacy stream after A's TP-return poll of L, which follows B's signal after the reader.
  - B's own local writes for L+1 come later on B's stream.
- **Role swap at layer 19 → 20.** Device 1 consumes as peer of L19 and as owner of L20. The same chains hold, because each next writer is gated by a poll whose producer follows the previous reader. The model checker's two-chain mode covers both links.

### 3.3 Landing kinds and persistent buffers (`native/hop.cu`)

`KINDS` 4 → 6. Each kind is allocated on both GPUs (each GPU consumes as peer for one half of the layers and as owner for the other). Plain `cudaMalloc` at boot, release-trace tag `hop.cu`, zeroed, boot canary. Never pooled, never in an arena, never grown.

| Kind | Bytes at R = 10 | Content |
|---|---:|---|
| 4 `HS_PAYLOAD` | 64 KiB (33 KB used, regions 256 B aligned) | packed rows, picks, descriptors, pairs, delta rows |
| 5 `HS_DOWN` | 320 KiB | `wo_b` input, 10 × 8192 fp32: one half written locally, one half pushed |
| Persistent per-device peer buffers (plain `cudaMalloc`, `hop.cu` tag, outside pool/arena) | `q_peer` 640 KiB, `o_peer` 640 KiB | the peer's q and attention output (32 heads × 512 × 10 rows fp32) |
| Peer rotary rows | in L1's upload ring if `WW_UPLOAD_STREAM` is on, else a 2-slot per-step region (2 × 10 × 64 fp32) | one H2D per step per device, not per layer |
| Attention workspace | existing persistent `scratch()` per device | unchanged |

About 1.7 MiB per GPU in total.

- **Push kernel.** `Segments` grows from 2 to ≤ 6 contiguous segments plus one optional 2-D segment `(rows, row_bytes, src_stride, dst_stride)` for the `down` halves. Integer 16-byte moves only, as today.
- **Stage 1 form.** A "dual-destination" variant also writes the same 2-D rows into the producer's own landing half. That avoids a stride change in `wo_a`'s `mx_sum`; stage 2 replaces it with an `ldy` (output row stride) argument on the grouped-half launch.

### 3.4 Host: no per-layer decisions on the peer, no `cudaSetDevice` churn

- **Descriptors are identical to the owner's except 7 pointer fields** (`FastTok` `src/attention.rs:3552`: prior, current, cache, picks, sink, q, out). Every pointer B needs is fixed for the episode:
  - B's ring and its mirror base: per session and layer, fixed while `Ready`;
  - landing offsets;
  - `q_peer`/`o_peer`;
  - the boot-resolved sink pointer.
- The host therefore rebases with a precomputed per-layer table (7 adds per row, ~1 µs per layer). It writes the result into the owner's existing bundle upload. **No per-layer H2D, allocation, event or lookup on B.**
- The only per-step peer upload is the rotary rows (one H2D per device per step, or none with L1's ring).
- **Precomputed at mirror-build time, per (session, layer):** sink pointer, `wo_a` upper-rows pointer, `wo_b` peer weight, ring and mirror pointers, landing offsets. No `format!` and no `HashMap` lookups on the hot path.
- **Native entry points**, each with one `cudaSetDevice` round trip (0.17 µs per switch):
  - `ds_tp_project_fused_keep` (steps 1/1b);
  - `ds_hs_peer_attend` (step 4, all of B's launches in one call);
  - `ds_hs_owner_down` (step 5's push and poll);
  - `ds_tp_project_landed` (steps 6/7: the existing fused projection with x already landed on both sides).

**Host model per layer, against r71 production (traced µs; `cudaLaunchKernel` 2.23 µs traced):**

| Item | Δ calls | Δ µs |
|---|---:|---:|
| B launches: q rotation, poll HS, 4 attention, `window_rows`, out rotation, `wo_a` ×3, push down. Minus B's `wq_b` return signal. (Stage 2: `append_rows` on ~4 layers per step) | +11.1 | +24.8 |
| A launches: + HS push, + poll `HS_DOWN`; − `wq_b` return poll, − q `interleave` | 0 | 0 |
| Side-stream fork/record/join (as staging) | +3 event calls | +1.5 |
| Bundle: one upload instead of two (slot sync + H2D + record) | −3 | −4.5 |
| `cudaSetDevice` round trips (2 per layer) | +4 | +0.7 |
| Rust: rebase, bundle fill, sequence bookkeeping, gate (once per step) | | +3.5 |
| **Total** | | **≈ +26 µs per layer = +1.04 ms per step** |

Against the as-built's +198 µs per layer.

**Is it on the path?**

- **Slack.** In r71 the host blocks 7.5 ms per step in `res_wait` / `cudaMemcpy` (traced) and is busy 14.92 ms. The design adds 1.04, and the GPU path shrinks ~0.9, so ~5.6 ms per step of blocking slack remains.
- **The attention lead.** In r71 the host issues owner attention ~140 µs ahead of the GPU ([C1 next levers §1.1](c1-next-levers-2026-12-06.md)).
  - Per layer the design adds ~26 µs of issue and the GPU consumes attention ~22 µs faster: the lead falls to ~90 µs, still positive.
  - B's chain (step 4) is flag-gated, so issuing it after A's indexer issue costs B nothing while the host is ahead.
- **Exposed host.**
  - The step start (layer 0, issued right after the proposal read-back, 0.39 ms on the path today) and the layer-20 handoff each add one layer's peer issue: ≈ +0.05 ms.
  - `res_acquire` / `res_launch` are unchanged: no allocations, no pressure passes from transients.
- **Host on the path ≈ 1.66 + 0.05 to 0.2 = 1.7–1.85 ms per step.** That is under the 1.9 ms target and the 3 ms stop line: **paper GO.**
- **Optional stage 3,** only if nsys shows exposure: capture B's chain (steps 4 and 6) as one CUDA graph per layer.
  - Fixed addresses already hold. `cols` is 640 at long context. Rows are padded to R_solo with GRAPH_DUMMY_ROW-style pad descriptors.
  - The pollers read their expected sequence from a device-side per-channel counter that they advance themselves, which makes the graph replayable.
  - That cuts +24.8 µs per layer to ~3.

### 3.5 Arena v2 compatibility

New allow-list entry `("WW_DECODE_TP_SOLO", Audited::Either, …)`. `WW_DECODE_TP` stays `Off`. The audit:

1. **No arena slice is ever a remote-store target.** Remote stores go only to boot landings (`HS_PAYLOAD`, `HS_DOWN`, TP input/return). The mirror is written only by copy-engine copies on A's legacy stream (build, ring re-sync) and by B's local `append_rows` from the landing.
2. **Arena slices read by pushes.**
   - A's side push reads `packed`, the picks slice and A's device bundle (L1 ring slot or arena). `SideJoin` (step 8) joins the side stream before the layer returns, so before any of them can drop. This is the staging argument.
   - The `qr` push reads `qr` on A's legacy stream (same-stream reuse, as r71).
   - A's `down` half lives in its landing, not the arena.
3. **B's kernels read only B-resident persistent memory:** landings, mirror, rings, `q_peer`/`o_peer`, peer weights (`PeerWeight`, static), the persistent attention workspace. **Every buffer B writes is persistent.**
4. **A's arena slices** (`q_home`, `o_home`, `kv`, `scratch_*`, `freqs`) are touched only on A's legacy stream, as in `forward_group`.
5. **Poison boot** (`WW_DECODE_ARENA_POISON=1`) with the flag on, plus the allow-list unit test (`Either` accepts 0/1/unset only).

**Why the as-built path was refused.** Its peer transients came from `buffer_on` (pool, `arena_bypass`). In the new path no peer transient exists, so `buffer_on` / `on_device` are not called from it.

### 3.6 Mirror strategy

**States per session:** `Absent → Building → Ready → (Stale → Building) → Releasing → Absent`.

**Build (when the gate would be on except for the mirror, after `WW_DECODE_TP_SOLO_MIN` = 8 consecutive solo steps).** The minimum avoids C6 wave-tail thrash, where one session finishes last.

- **What is copied:**
  - the compressed values of every source the peer's layers read (GPU 2: sources 2/8/14, 3 × 202,075 rows × 584 B; GPU 1: source 20, 404,151 rows): 354 + 236 MB;
  - the 20 window rings per device: 5 MB each.
- **Into:** one plain `cudaMalloc` per (session, source), with the release-trace tag `tp-solo-mirror`, outside pool and arena.
  - Capacity = rows + 25 % (C1 adds ≤ ~0.4 k rows per request), capped at the session's `max_bytes`.
  - Charged through `moe_cache.reserve`, which evicts LFU expert slots (as F8's link and `PeerWeight`). It never OOMs.
- **How.** A non-blocking copy stream on A, created through `ds_create_stream` (a registered reader stream). 0.59 GB at ~54 GB/s ≈ 11 ms, off the path. The session keeps decoding on the single-GPU path. The completion event is polled with `cudaEventQuery` at step start, never synchronized.
- **The source must not move during the copy.** `with_tail` growth of the owner's rows (reallocation) first drains the copy stream: `cudaStreamSynchronize` on that stream only, in the growth path, before the old range is freed. The build records `synced = len_at_build`.
- **Catch-up:** the first gated step's HS push carries `[synced, len)` for each source. It is bounded by the delta region (64 rows); a larger gap does one copy-engine catch-up on A's legacy stream before the push.

**Maintain (stage 2).**

- **Compressed rows.**
  - Each step the source layer's HS push carries the new rows `[synced, len)`, ≤ 2 rows per source.
  - B's `append_rows` copies them from the landing into the mirror before its attention. The rows a layer reads at this step include the row compressed in it.
  - `Rows::truncate` already lowers `synced` on rollback (`attention.rs:692`). The next push re-sends from there.
- **Rings.** B's `window_rows` applies the same pairs as A, so the ring mirror stays equal. Any epoch change (a prompt chunk, a restore, a non-gated step that wrote the ring) marks the mirror `Stale`. One 256 KiB ring copy per layer at the next gated step, on A's legacy stream before the push, as `tp_ring` does today.
- **Stage 1** keeps the as-built maintenance: `tp_mirror` / `tp_ring` with copy-engine deltas on A's legacy stream, about 4 peer copies per step, plus `GpuBuffer` mirrors that stay allocated.

**Release.**

- **When:** after `WW_DECODE_TP_SOLO_KEEP` = 16 consecutive non-solo steps, at session end, at swap-out or suspend, and on any `Stale` + non-solo state.
- **How:**
  1. Record `released` on B's legacy stream at the first non-solo step. Its last reader is the previous step's peer chain.
  2. At a later step start, when `cudaEventQuery(released)` is complete, hand the allocations to the deferred free list (the `WW_FREE_BATCH` all-stream-fenced path) and return the bytes to the expert cache budget.
  3. The `wo_a` upper rows (330 MiB per GPU, `PeerWeight`) are registered reclaimable with `reserve` rather than freed: re-uploading costs 13 ms of H2D.
- **Cost:** one `cudaEventQuery` per step while `Releasing`, and one batched free of ≤ 4 allocations (≤ 0.5 ms host, once per C1 → C6 transition, at a step boundary).
- **C6 then carries no mirror**, so C6 VRAM and fills equal production.

**Not a viable stage-1 screen: rebuilding the mirror every step.** 0.59 GB per step is ~11 ms per step of copy (6.5 ms on GPU 2 before layer 0's peer attention can start). That swamps a −0.8 ms lever. Stage 1 uses the existing incremental copy-engine maintenance instead.

### 3.7 Kernel time on the path: the target

| Basis | On-path kernels | Note |
|---|---:|---|
| Screen, walked (XS) | 13.71 ms | an artefact: host-bound shadow (§2.2) |
| R4-6 §1, realistic | 17.97 (−0.93) | GB-c1 basis, assumed 0.6× core, ~0.5× `wo_a` |
| **Measured split kernels** | **−0.66 ms** of kernel content | core 0.75×, `wo_a` 0.72× |
| **This design, path, traced** | **−0.79 (stage 1) / −0.90 (stage 2)** | adds the `wq_b` return removal (−0.40) and subtracts the exchange lag (+0.16 / +0.27) |
| Ideal | −1.67 | 0.5× everything split, free hops |

## 4. Exactness

The §8 equality chain (links 1–7, GPU-verified on r69: `cuda_tp_wo_a_halves_match_full_matrix`, `cuda_tp_head_split_attention_matches_single_gpu`, `cuda_tp_wo_b_halves_match_gathered_projection`) is unchanged. The r70 screen confirmed it end to end: hashes identical in every phase. What the new handoffs change:

| Handoff | Bytes | Why bit-exact |
|---|---|---|
| `qr` → B (TP input) | fp32, integer copy | the r71 production wire |
| B's `wq_b` half kept locally | | the same `ds_project` half launch (`full_rows = rows`, prompt flag and tiles as `linear_dev`, link 1). Only the destination changes (`q_peer` instead of the TP-return landing) |
| `HS_PAYLOAD` (packed BF16 rows, int32 picks, descriptors, pairs, compressed rows) | raw bytes, integer 16 B moves | B reads byte-identical inputs. The descriptors differ from A's only in the 7 pointer fields (a CPU test compares every non-pointer field) |
| `append_rows` (stage 2) | raw bytes | the mirror ends byte-identical to the as-built copy-engine delta |
| Attention, 32 + 32 heads | | link 4, plus a 32-head stride canary in the identity test (the LSE lesson) |
| `wo_a` halves | | link 6 (`grouped_half_launch`, split-K 4). Stage 2's `ldy` is an address-only change and gets its own GPU identity test with a negative control (wrong stride must differ) |
| `HS_DOWN` exchange | **fp32 both ways** (the r71 decode wire precision; no BF16 pack) | each side's `wo_b` input row is the same fp32 values production pushes as the full `down`. The `wo_b` halves run over the full K (link 7) |
| `wo_b` return + `interleave_split` | | r71 production (direct return) |

**Merge order.**

- No cross-device floating-point reduction exists anywhere in the design. Every output element is computed entirely on one GPU: q heads, attention heads, `wo_a` groups and `wo_b` output rows.
- The "merge" is placement only: `interleave_split`, and the 2-D `down` halves landing in fixed columns. The order is fixed by construction.
- So greedy outputs equal single-GPU outputs, and **a session's tokens do not depend on whether it decoded solo.** The sha256 gate applies (prime 6/6, C6 18/18, C1 3/3, 25k 2/2), not the quality probe.

**A BF16 `down` wire** would also be exact (the `wo_b` `prepare` rounds its input to BF16 RN first, link 7) and would save ~2 µs per layer. It is left out, as the brief asks for fp32 wires, and listed as a later option.

## 5. Memory

| Item | GPU 2 (peer of layers 0–19) | GPU 1 (peer of 20–39) | Lifetime |
|---|---:|---:|---|
| Compressed-value mirror (404k session) | 354 MB | 236 MB | per solo episode, released (§3.6) |
| Window-ring mirrors | 5 MB | 5 MB | same |
| `wo_a` upper-group rows (`PeerWeight`) | 330 MiB | 330 MiB | first use, reclaimable |
| As-built duplicate `wo_a` lower rows on the owner | +330 MiB (stage 1 only) | +330 MiB | removed in stage 2 (native row-offset / scales argument on the half launch) |
| Landings `HS_PAYLOAD` + `HS_DOWN`, `q_peer`/`o_peer` | 1.7 MiB | 1.7 MiB | boot, permanent |
| **Total, stage 2** | **≈ 0.71 GB ≈ 53 expert slots** | **≈ 0.59 GB ≈ 44 slots** | |
| Total, stage 1 | ≈ 1.06 GB | ≈ 0.94 GB | |

- **C1 headroom.** r71 C1 floors are GPU 1 112–520 MiB and GPU 2 420–848 MiB over the bracket arms, with `WW_MOE_HEADROOM_MIB=1024` held.
  - The mirror never OOMs: `reserve` evicts LFU slots.
  - 53 slots are ~0.8 % of the ~80 GiB cache. By F8's analogy (0.26–0.36 GB → fills ×1.02–1.03), expect C1 fills ×1.03–1.06, about +0.03–0.1 ms per step.
  - The screen's ×1.23 came from arena off, never-released mirrors from the earlier C6 phase (the ungated path mirrored all six sessions), the duplicate rows and the churn. None of that remains in stage 2.
- **C6.** The gate is off with ≥ 2 verifying sessions, and the mirror is released after 16 non-solo steps or at session end. Only the 1.7 MiB of landings and the reclaimable `wo_a` rows remain, and `reserve` takes those rows back under pressure.
  - **Gate:** the C6 coding VRAM floor ≥ control − 100 MiB, and `tp_solo_mirror_bytes` = 0 at the end of C6.

## 6. Stage plan

### Stage 0 (CPU, this document): GO/NO-GO on the host model

- **Host on the path ≈ 1.7–1.85 ms per step (≤ 3 ms required): GO.**
- **Lever value −0.45 to −0.70 ms untraced: below the bar to start now (§0).** If it is started, the stages are:

### Stage 1 (CPU 4 days + GPU 1 day): flags for q, HS and `down`; persistent peer buffers; as-built mirror maintenance

**CPU work.**

- Native: kinds 4–5, ≤ 6-segment and 2-D push, the four entry points, B's chain with one `cudaSetDevice`.
- Rust:
  - gate;
  - pointer-rebase table;
  - bundle (pairs moved ahead of the attention launch);
  - persistent `q_peer`/`o_peer`;
  - the arena allow-list entry;
  - counters.
- The as-built `tp_mirror`/`tp_ring` maintenance is kept, and so are the duplicate `wo_a` rows.

**Tests.**

- CPU:
  - gate predicate;
  - descriptor equality except pointers;
  - landing layout and capacity refusals;
  - allow-list.
- Model checker: `engine_plan` + HS kinds, both links, the role swap; negative controls `PollBeforePush` and an HS push forked before A's return poll (WAR).
- Mock CUDA: issue order and refusals.
- GPU identity (ignored, production stopped):
  - `cuda_tp_solo_layer_matches_single_gpu`: layers 0, 2, 20; 1/8/10 rows; poison landings; skip-wait negative control;
  - the three §8 tests re-run.

**A/B (2-sample cap).**

- Poison boot first.
- **C / X / C:** production r71 env against + `WW_DECODE_TP_SOLO=1`, arena v2 on in all arms.
- Workload: prime, C6 404k, C1 404k (2 waves), 25k C6 (1 wave).

**Gates.**

- Hashes identical in every phase.
- **C1 step ≥ 0.4 ms below both controls** (the brief's ≤ 21 ms is unreachable by this lever: §0).
- C6 `forward_ms` and 25k within the control band (the gate is off). Fills ≤ 1.05 at C6.
- `tp_solo_fallbacks` 0 after warm-up; hop timeouts and order violations 0.
- Xid 17 → 17, no core, watchdog silent.

**nsys (one C1 boot).**

- Host on the path ≤ 2.0 ms.
- No `cudaMalloc`/`cudaFree` in `attention` or `res_acquire` beyond the control.
- Attention-range host ≤ control + 30 µs per layer.
- Whole-step attention core per GPU ≈ 30 µs per half.

### Stage 2 (CPU 2.5 days + GPU 1 day): incremental mirror in the HS push, lifecycle, `wo_a` duplicate removal, `ldy`, side-stream `down` push

**Tests.**

- State-machine unit tests: build, catch-up, stale, rollback, release, growth drain.
- Release under the swap/suspend paths.
- `append_rows` identity.
- `ldy` identity with a negative control.
- Mirror-bytes accounting through `reserve`.

**GPU.**

- Poison boot.
- C / X / C as in stage 1, plus a **C1 → C6 → C1 sequence boot** that checks release and rebuild: mirror builds = C1 requests, bytes 0 after C6, coding floor ≥ control − 100 MiB.
- 400k needles 5/5 and one essay arm (prefix restore → `Absent` → build).

**Gates.** Stage 1's, plus C1 ≥ 0.1 ms better than stage 1.

### Stage 3 (optional, CPU 2 days + GPU 1 day): B's chain as a per-layer graph

Device-side sequence counters for its pollers. **Only if** stage 2's nsys shows the host on the path ≥ 2.0 ms or the attention lead under 30 µs.

### Days and score

| | Days |
|---|---:|
| Stages 1–2 | **8.5** |
| Stage 3 (optional) | +3 |
| Score | expected −0.6 ms × p 0.5 ÷ 8.5 ≈ **0.035** |

### Risks

- **Xid 31.**
  - Every remotely written byte is a boot landing.
  - The mirror is written only by A's copy engine and B's own kernel.
  - No peer buffer is pooled. `buffer_on` is not reachable from the solo path; assert it in debug builds.
  - Mirror release only behind an event that follows the last peer reader, then a fenced deferred free.
  - Growth of the owner's rows drains the build stream first.
- **Host lead erosion.** If the real per-layer host cost is above ~60 µs traced (2× this model), the attention lead goes negative and the step turns host-bound again, as in the screen. The stage-1 nsys gate measures this before stage 2.
- **Gate thrash at C6 wave tails.** The 8-step minimum and the 16-step keep are guesses. Watch `tp_solo_mirror_builds` in C6 and 25k.
- **Pending-slot interplay.** The "keep" `wq_b` and the "landed" `wo_b` variants use the TP input / return channels in a different pattern from r71. The pending-slot checks refuse a second producer before a wait, and the model checker must cover a gated layer followed by a fallback layer.
- **L1 interplay.** The bundle and the peer rotary rows should use L1's ring when `WW_UPLOAD_STREAM=attn` is on. Without L1 they use `ds_pinned_h2d` (one slot per layer).
- **Measurement.** C1 brackets have shown a 0.01–0.18 ms C–D spread. A 0.4 ms gate is ≥ 2× that.

### REVIEW-CHECKLIST

1. **Producer before poller** for each of the 5 channels in every code path, including errors after a producer is enqueued (drain, then disable fusion). `ds_hop_wait` refusals stay 0.
2. **Write-after-read** on `HS_PAYLOAD` and both `HS_DOWN` landings across L → L+1 and across the 19 → 20 role swap. The model checker includes the negative controls.
3. **No remote store to non-landing memory.** grep every P2P pointer passed to a kernel.
4. **B's descriptors.** Non-pointer fields equal A's (CPU test). Pointers fall inside B-resident persistent ranges (debug assert against the registered range table).
5. **Arena audit.** The side push's sources are joined (`SideJoin` on every return path). No `buffer_on` / `on_device` on the solo path. Poison boot clean.
6. **Mirror.**
   - Build reads only `[0, len_at_build)`.
   - Owner-row growth drains the build stream.
   - Rollback lowers `synced`.
   - Epoch change → `Stale`.
   - Release waits `released`, then frees through the fenced batch path.
   - Bytes are charged and credited through `reserve`.
7. **Gate.** Evaluated once per step. The solo predicate is shared with `SpecWidth`. Prompt rows, replay, rows > R, hop disabled and capture all turn it off.
8. **Exactness.**
   - fp32 wires;
   - `full_rows = 8192` for `wo_a` halves;
   - `ldy` is address-only;
   - the identity tests use `to_bits`, with poison and skip-wait negative controls;
   - a 32-head stride canary.
9. **Counters and boot line** present. Fallbacks are counted per reason.
10. **Flag off ⇒ byte-identical call sequence to r71** (mock test).

## 7. Expected C1 and the cumulative projection

C1 basis: r71 23.03 ms per step, 6.33 tokens per step, 275 tok/s. vLLM: 272 tok/s.

| Step | C1 ms per step | tok/s | Source |
|---|---:|---:|---|
| r71 production | 23.03 | 275 | measured |
| + L1/L1b/L2/L3 (C1 next levers, expected) | 22.5–22.7 | 279–281 | [c1-next-levers §4](c1-next-levers-2026-12-06.md) |
| + head split, stage 2 (this design, expected −0.45 to −0.70) | **21.8–22.25** | **285–290** | §2.3, conversion 0.85, minus fills and host exposure |
| Head split alone on r71 | **22.3–22.6** (central 22.4) | **280–284** (283) | |
| + R4-2 clock lock (expected −0.8, unmeasured, needs sudo) | 21.0–21.45 | 295–301 | [vllm-gap-round4](vllm-gap-round4-2026-12-06.md) |
| Head split ideal (0.5× kernels, free hops) on r71 | 21.6 | 293 | floor of this lever |

The head split is the largest single exact C1 lever left after L1, but it is **≈ −0.6 ms, not −5 ms**. Reaching ≤ 21 ms at C1 needs it, the L-series and R4-2 together.

## 8. Reproduce

```
T=benchmarks/harness/analysis
python3 $T/nsys_api_census.py api /tmp/r70-nsys/GSC-c1.sqlite        # §1.1–1.2 (and GC-c1, /tmp/r71-nsys/GX1C-c1)
python3 $T/nsys_range_api.py /tmp/r70-nsys/GSC-c1.sqlite attention,res_acquire,res_launch,moe   # §1.3
python3 $T/nsys_api_census.py kernels /tmp/r70-nsys/GC-c1.sqlite /tmp/r70-nsys/GSC-c1.sqlite     # §2.1
python3 $T/nsys_api_census.py shapes /tmp/r70-nsys/GSC-c1.sqlite mx_project,fast_qk_g,fast_pv_g,fast_keys_g,fast_softmax_g
python3 $T/nsys_api_census.py polls /tmp/r71-nsys/GX1C-c1.sqlite      # §2.3 (TP-return wait 9 us)
```

The `res_acquire` free bursts (§1.2) came from a one-off listing of the API calls inside 400 `res_acquire` ranges of GSC-c1: 26 of 400 contained 16–153 `cudaFree` calls, each burst preceded by `cudaMemGetInfo` and fence record/wait pairs. The exports stay in `/tmp`, because they contain the container env.
