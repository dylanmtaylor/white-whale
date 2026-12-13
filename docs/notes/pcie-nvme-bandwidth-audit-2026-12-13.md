<!-- status: open
conclusion: CPU audit of every PCIe and NVMe transfer path (nsys exports of sessions H and O, prefill-timing and restore events, code). Per copy the GPU links are used fully: every multi-MB H2D and peer copy runs at 56-57 GB/s (Gen5 x16 practical ~57), including the 13.32 MB expert uploads from pinned memory, and sub-MB peer and D2H copies at 49-53 GB/s. In aggregate they are mostly idle (C1 decode: 3-6 % of the window per link) because the transfers are latency-critical bursts, not streams; more copy streams, copy engines or NUMA-local pools would not help (one copy saturates a direction; the host is one NUMA node). The under-used paths are the pageable or serial ones: disk restores of the prefix tier at 1.4-1.7 GB/s (~12 % of the Gen5 x4 drive: one buffered read plus SHA-256 on the scheduler thread), boot loads at 2.8-3.1 GB/s (~22 %), snapshot installs at 11-26 GB/s pageable (20-45 %), drafter expert misses at 30 GB/s through two synchronous pageable copies (~53 %), the prompt cold-expert ring at ~66 % of the link during narrow-step MoE (DMA starts after the routes, the cold group waits for the whole batch), and Engram page faults at queue depth <= 24. Ranked: (1) the queued restore-offthread lever plus O_DIRECT reads (six-context restore modelled 2.6 -> 1.1-1.3 s), (2) drafter misses from pinned memory (C1 +0.2-1 %, new, small), (3) per-expert cold-ring events (new, bit-exact; narrow prompt steps -1 to -4 ms, wide chunks up to -40 ms, the ring micro decides), then the queued pinned install, O_DIRECT boot loads (-40 s per boot), high-queue-depth Engram gathers and O_DIRECT tier writes. Micro-benchmarks for the next GPU session: benchmarks/micro/pcie-bandwidth-20261213.cu and nvme-tier-io-20261213.py (not run).
link: ../../benchmarks/micro/README.md
-->
# PCIe and NVMe bandwidth audit: are the links used? (2026-12-13)

User question: "are we properly using the full PCIe bandwidth available (PCIe 5 x16 for the GPUs, x4 for the SSDs)?"

- **CPU only.** Nothing ran on a GPU (a GPU session was running). Sources:
  - the nsys exports of session O (`NT`, `NG`: planning C1 at T 1 and greedy, `white-whale:a4421c3`) and session H
    part 3 (`N2`, `N7`: C1 with confidence caps 2 / 7), all four decode captures;
  - `prefill-timing` lines of sessions J and L, the turn-TTFT note §1, the context-restore note §1–2;
  - the ledger's prompt captures (rounds 19, 21, 29, `c46-cold9`), boot lines, the code paths named below.
- Sessions M, T and U kept no `CUDA_MEMCPY` export; no prompt-chunk capture exists after r82. The tables below say
  where a number is older or modelled.
- New tool: `benchmarks/harness/analysis/nsys_memcpy.py <sqlite>...` prints every memcpy grouped by device, kind,
  memory kind, size class and API, with GB/s **while copying**, per-step counts, link occupancy and concurrency of the
  large uploads. All decode numbers below come from it.

## Summary

- **Per copy, the GPU links run at full speed.** Every multi-MB transfer measured runs at 56–57 GB/s:
  - 13.32 MB expert uploads from pinned memory at 56.1–56.9 GB/s (234 µs each);
  - 2.2 MB peer copies at 56.0–56.7 GB/s;
  - sub-MB peer and D2H copies at 49–53 GB/s (fixed per-copy cost).
  - Gen5 x16 gives ~63 GB/s raw and ~57 GB/s after packet overhead, so these are at the practical ceiling.
- **In aggregate, the links are mostly idle.** In C1 decode each GPU's link carries 0.4–1.3 ms of expert uploads per
  18–21 ms step (3–6 % of the window). The transfers are latency-critical bursts: a miss costs one 234 µs copy that
  the layer waits for. Raising bandwidth would not shorten that.
- **These levers do not apply:**
  - More copy streams or copy engines: one copy already saturates a direction. Same-GPU uploads never overlapped in
    any trace, and needed not to.
  - NUMA-local pinned pools: the 9965WX is one NUMA node. Both GPUs sit on separate host bridges of that node
    (`nvidia-smi topo`: `NODE`), and host memory delivers 251.8 GB/s against 2 × 57 GB/s.
- **The under-used paths are the pageable, synchronous or serial ones** (table, §2):

| Path | Today | Share of the link |
|---|---:|---:|
| Disk restores of the prefix tier | 1.4–1.7 GB/s | ~12 % of the drive |
| Boot loads | 2.8–3.1 GB/s | ~22 % |
| Snapshot installs | 11–26 GB/s | 20–45 % |
| Drafter expert misses | 30 GB/s | ~53 % |
| Prompt cold-expert ring during narrow-step MoE | – | ~66 % |
| Engram page faults | queue depth ≤ 24 | – |

## 1. Ceilings on this host

| Link | Hardware | Ceiling used here | Source |
|---|---|---|---|
| GPU 1 / GPU 2 host link | RTX PRO 6000, Gen5 x16 (`nvidia-smi`: gen 5, width 16) | **~57 GB/s** per direction pinned (63 raw); ~25–30 GB/s pageable | this audit's traces: 56.9 GB/s per pinned 13.3 MB copy, 28.5–30.6 GB/s pageable |
| GPU ↔ GPU peer | through the root complex, no NVLink | **54 GB/s** one way, **105 GB/s** both ways | ledger (residency census) |
| Peer SM stores (hop pushes) | kernel stores into peer memory | ~37 GB/s | R4-9 hop-fusion note |
| Host memory | 9965WX, 1 NUMA node (NPS1), 48 threads | 251.8 GB/s | AGENTS.md (`check_host.sh --bandwidth`) |
| `/mnt/models` (checkpoint, Engram tables) | Samsung 9100 PRO 2 TB, Gen5 x4 (32 GT/s x4) | ~12–14 GB/s sequential (spec); random 4 KiB IOPS-bound, high only at deep queues | `/sys/class/nvme`, ledger (10 GB/s single-thread direct read) |
| `/home` (prefix tier `~/.cache/white-whale/prefix`, live swap `prefix/live`) | Samsung 9100 PRO 2 TB, Gen5 x4; **93 % full** (129 GB free) | same | `df`, `models/.env` `WW_HOST_PREFIX_DIR` |
| `/` | Crucial T700 2 TB, Gen5 x4 | not on an engine path | `lsblk` |
| `/mnt/nvme` (swap file, nsys exports) | Samsung 983 DCT, Gen3 x4 | not on an engine path | `lsblk` |

- **Copy engines:** the traces cannot show the count (`cudaDevAttrAsyncEngineCount`); the micro-benchmark prints it.
  It matters only for duplex traffic (H2D ∥ D2H or peer-out) on one card, not for same-direction throughput.
- **`/home` space:** the configured tier budgets add up to 192 GiB (`WW_PREFIX_DISK_MIB` 64 GiB, of which 65 GB is
  already in use, + `WW_SWAP_DISK_MIB` 128 GiB). The drive has 129 GB free, so a long swap-heavy run can fill it.
  A nearly full drive also writes more slowly. This is not a bandwidth item; it is noted for the operator.

## 2. Transfer paths: achieved against achievable

Decode numbers are per C1 step (18.8 / 17.9 ms in `NT` / `NG`). Counts give the range over `NT`, `NG`, `N2` and
`N7`. **GB/s is the rate while the copy runs.** **Utilisation** is that rate against the ceiling.

| # | Path (code) | Bytes per event | Events | Achieved | Achievable | Utilisation | Bound by |
|---|---|---|---|---:|---:|---:|---|
| 1 | Decode expert miss → LFU slot (`upload_slot` → `ds_fetch_copy_h2d`, fetch stream, portable pinned cold-plan copy) | 13,315,584 B | GPU A 1.6–3.5, GPU B 2.5–4.8 per step | 56.1–56.9 GB/s | ~57 | **~100 % per copy**; link busy 3–6 % of the window | **Latency**: one 234 µs copy per miss on the layer's path. Exposed 0.63–0.78 ms per step (idle ledger `d H2D expert fetch` 0.22–0.30 + `a P2P expert fetch` 0.41–0.48; GPU B's uploads show in nsys as `PtoP pinned→device`, same rate) |
| 2 | Drafter expert miss (`upload_slot` → `ds_moe_upload_parts`: `Layer::Draft` keys are not in `plans/cold-local.json`) | 13,271,040 + 44,544 B, two **synchronous** `cudaMemcpy` from the mmapped checkpoint | 0.10–0.49 per step (GPU B, legacy stream) | 28.5–30.6 GB/s | ~57 | **~53 %** | **Pageable source + host sync**: 443 µs instead of 234 µs, and the engine thread blocks (idle ledger `b4 host sync cudaMemcpy` 0.10–0.11 ms per step on GPU B) |
| 3 | Prompt cold ring (`ds_cold_stage`: one copy stream per GPU, `n` copies, **one** `copied` event; `ds_recipe_group_cold` waits for it) | 13.32 MB × ~18 per layer per GPU (512-row step, before resident-first) | 1,410 per ~512-row step (session J); ~200 from host after resident-first (ρ 0.86; estimate) | 38 GB/s per GPU averaged over the MoE phase (fit 0.1806 ms per read, 74–76 GB/s over both); 46 GB/s per GPU on 196k chunks (`c46-cold9`, older build) | ~57 | **~66 %** (narrow) / ~81 % (wide) | **Serialisation**: DMA starts only after the layer's routes; the link idles during attention, router and dense (~1.3 ms per layer); the cold group waits for the last copy; per-layer imbalance between the GPUs (cold plan 5.6 % mean, 15 % worst layer by parity) |
| 4 | Decode peer copies (`cudaMemcpyPeerAsync`: half-vocab f32 logits `native/sample.cu:311` / `:1177`, MoE collect, staging) | 2.2–2.3 MB; 0.17–0.77 MB; ≤ 64 KiB | 1.2; 1–3; ~2 per step | 56.0–56.7; 49–53; 18–44 GB/s | 54 | ~100 % / ~95 % / latency | **Latency** below ~1 MB (fixed ~1–2 µs per copy); 0.07 ms of peer link time per step in total |
| 5 | Decode hop pushes (`hop_push_kernel`, SM stores into the peer's landing) | small at C1, ~0.96 MB at C6 per layer | ~82 per step | ~37 GB/s SM-store rate (R4-9) | 54 | ~70 % | **Latency**: hop latency exposed 0.03–0.04 ms per step (idle ledger); not a bandwidth cost |
| 6 | Decode small copies (descriptors, rotary rows, window pairs, router read-backs) | 0.1–4 KiB | ~67 H2D + ~22 D2H per GPU per step | 0.2–1.8 GB/s | – | ~0 % | **Per-copy latency** (0.35–0.55 µs) and stream switches; addressed by `WW_UPLOAD_STREAM=attn,route` (r73) |
| 7 | Prompt peer exchanges (x push, peer sums, `wo_b` halves and result, flash-page mirror, layer-20 hand-off) | 63–503 MB per layer or chunk | every layer of a chunk | 51–56 GB/s per copy (rounds 21, 29, `c46-cold9`) | 54 one way / 105 both | ~95–100 % one way; ≤ 50 % of duplex when one direction at a time | **Serialisation with compute**: the r29 profile had ~9.5 ms per layer exposed at ~54 GB/s; slicing, FP16 collect, copy-hide and peer pages have since cut it, but **no prompt capture after r82** says how much is left |
| 8 | Snapshot install at restore (`Rows::with_tail` → `ds4_attn_upload`, `Window::on` → `ds4_attn_window`; copies > 256 KiB skip the pinned ring) | 722.8 MB per ~401k context (~8 components) | 1 per restored session | 11–26 GB/s (28–65 ms) | ~50–57 pinned | **20–45 %** | **Pageable + synchronous**, inside the session's first tail step |
| 9 | Prefix store D2H (`prefix_store::issue`, store streams, 16 MiB pieces into a pinned slot) | 722.8 MB | 1 per store point | not traced (pinned) | ~50–57 | expected high | Asynchronous since r82 (`WW_PREFIX_STORE_ASYNC=1`); off the path |
| 10 | Disk restore (`PrefixCache::read_blob`: one buffered `read_exact` into a fresh `Vec`, then SHA-256, on the scheduler thread) | 722.8 MB file | 3–5 of 6 per essays pass | **1.4–1.7 GB/s** effective (0.42–0.51 s per file) | ~12–14 GB/s (drive), ~2 GB/s per core (SHA-256 with SHA-NI) | **~12 % of the drive** | **Serialisation** (one file at a time, GPUs idle) + **single-thread hash** + single buffered read |
| 11 | Live-KV swap resume from disk (`swap.rs`: `read_exact_at` + SHA-256) | ~0.9–1.0 GB at 524k (estimate) | per disk resume | ~1.5 GB/s (0.62 s, 2026-11-26 events) | ~12–14 | ~12 % | Same as #10 |
| 12 | Disk stores (`PrefixCache::land` persist thread: SHA-256, buffered `write_all`, rename, no fsync) | 722.8 MB | 8.70 → 12.68 GB per six-session `udc6` run with own-output (+46 %) | ~1–2 GB/s per thread (hash-bound, page cache); writeback later | ~12 GB/s | low, by design | **Off the critical path.** Cost is page-cache use: 9–13 GB per run of dirty, then clean pages that the RAM tier already holds, competing with Engram and expert pages |
| 13 | Engram row gathers (`engram.rs`: 24 rayon threads read mmapped rows; production keeps readahead, `WW_ENGRAM_RANDOM_READ=0`) | 128 B + 16 B per row (two tensors) | 8,192 × 24 × 2 = 393k rows per 8k chunk | warm 40–170 ms, cold (after C6, Engram 23–27 of 104 GiB resident) 440–570 ms per chunk | drive IOPS at deep queues | IOPS-bound | **Latency by design**: synchronous page faults, queue depth ≤ 24 (one per thread). Random hint rejected (ledger); mlock a trade-off (not deployed) |
| 14 | Boot: cold plan (`load_cold_plan`) and hot set | 65.3 GB (60.8 GiB) / 139.3 GB (129.7 GiB) | once per boot | **2.8 / 3.1 GB/s** (23 s / 45 s, session O boot) | ~10–14 GB/s (drive) | **~22 %** | mmap page-fault reads (readahead 128 KiB) and the pack copy; the hot set's H2D is ~1.2 s of it (65 GB per GPU at 57 GB/s, both links at once) |
| 15 | Engram prompt rows H2D (`ds_engram_unpack`, pageable `cudaMemcpyAsync`) | 28.3 MB per Engram layer per 8k chunk | 2 per chunk | ~25–30 GB/s (pageable class) | ~57 | ~50 % | Pageable; ≤ 1 ms per chunk at stake |
| 16 | Prompt embedding (`WW_GPU_EMBED=1`, zero-copy gather from the pinned BF16 table) | 10 KiB per row | 126 MB per 12k chunk | ~30 GB/s (`embed_ms` 3.6–4.6) | ~57 | ~55 % | UVA gathers are latency-bound; ≤ 2 ms per chunk at stake |

**How to read it:**

- Rows 1, 4 and 7 are at the link's practical rate per copy, so the PCIe link is not the limiter.
- Rows 2, 3, 8, 10, 11, 13 and 14 leave bandwidth unused for a reason in the code: a pageable source, a serial
  thread, a single hash, a whole-batch event, or a shallow queue. §3 lists a lever for each.
- **Inbound link of the consuming GPU.** Every byte a GPU consumes crosses that GPU's own x16 link inbound, whether
  it comes from host (H2D) or from the peer (P2P in). Routing an upload through the other card therefore never adds
  bandwidth: only moving the work to the other card would. Moving the work is the expert-balance lever, not a PCIe
  one.
  - Decode misses are uneven: GPU B takes 1.5–1.8× GPU A's misses (3.4–3.9 against 1.9–2.6 per step in `NT` / `NG`),
    and so carries most of the exposed fetch time (0.41–0.48 ms against 0.22–0.30).
  - That is input for [expert balance](expert-balance-2026-12-12.md) (residency per device), not a transfer lever.

## 3. Levers for the under-used paths

All gains are **modelled** from the rows above. None was measured.

| Lever | Path | Exact change | Expected gain (metric) | Effort | Measure (micro case, §4) |
|---|---|---|---|---|---|
| **A. Off-thread parallel restores + parallel hash + O_DIRECT** | #10, #11 | Restore-offthread (context-restore E1/E1b: worker pool, `Restoring` state, BLAKE3 or per-16 MiB SHA-256 on N threads). **Add:** read the file with `O_DIRECT` in 16 MiB aligned pieces, 8 in flight, straight into the image buffer, instead of one buffered `read_exact` into a zeroed `Vec`. This skips the page-cache copy and the zero-fill faults, and leaves the page cache to Engram and experts. Apply the same to `swap.rs` reads | Per 722.8 MB file 0.42–0.51 s → ~0.08–0.15 s; **six-context restore 2.6 → 1.1–1.3 s** (restore note, E1 + E1b); live disk resume 0.62 → ~0.15 s | Medium (E1 2–3 days, already designed); O_DIRECT +0.5 day | `nvme-tier-io tier`: today's buffered read + SHA (cold and warm) against O_DIRECT 1/4/8/16 in flight, per-chunk hash on 1–16 threads, six parallel restores |
| **B. Pipelined cold ring + next-layer prefetch** | #3 | (a) `ds_cold_stage` records one event per expert (or per 4) and `ds_recipe_group_cold` launches per landed sub-batch, so cold S8B overlaps the remaining copies. Same `recipe_group` template, same jobs and row slots, so bit-exact by the resident-first argument. (b) Turn-TTFT rank 3: issue the predicted non-resident cold experts of layer L+1 during layer L+1's attention | (a) the cold group's compute stops waiting for its whole batch: narrow steps (after resident-first ~2–3 host reads per layer per GPU) **−1 to −4 ms per step** (median 123 ms); wide 8–12k chunks (~18 host reads, ~4 ms of DMA per layer per GPU) **0 to −40 ms per ~0.9 s chunk**, depending on how much of the cold group's compute today trails the hot group. (b) Estimated ≤ 44–52 ms before resident-first, when every cold-plan read crossed the link; now only 1 − ρ ≈ 14 % of them do on turn steps: ≤ ~7 ms. Agent-turn TTFT, burst TTFT, cold prefill | (a) small–medium; (b) medium | `pcie-bandwidth ring`: wait-all vs per-expert events, attention-then-copies vs copies-overlap-attention, n = 18 and 4; then `prefill-timing` `moe_ms` against `cold_from_host` |
| **C. Drafter misses from pinned memory** | #2 | Give `Layer::Draft` experts a pinned host copy so `upload_slot` takes the async fetch-stream path (`cold_upload_pinned` branch). Today `load_cold_plan` keys only `Layer::Backbone`. Pin the drafter experts that decode misses (a `draft` list in the plan from `tools/make_plan.py`, e.g. 128 × 13.3 MB = 1.7 GB) rather than all 384 (5.1 GB, too much host RAM) | Per miss 0.44 ms host-blocking → 0.23 ms async: −0.04 to −0.2 ms per C1 step (0.10–0.49 misses per step; the idle ledger's `b4` 0.10–0.11 ms on GPU B in `NT` / `NG` is the upper bound there) → **C1 +0.2 to +1 %** | Small (plan field + key type in `load_cold_plan`) | `pcie-bandwidth drafter`; next decode capture: `b4 host sync cudaMemcpy` on GPU B → ~0; `nsys_memcpy.py` row `HtoD pageable <=32MiB` disappears |
| **D. Pinned asynchronous install** | #8 | Context-restore rank 4: a 64 MiB pinned double-buffered ring per GPU (or `cudaHostRegister` of RAM-tier entries), copies on a per-GPU copy stream, `Installing(event)` state at first use | 11–26 → ~50 GB/s; six contexts' install 0.17–0.39 → ~0.05 s, **−0.15 to −0.25 s** of the six-context restore (only if `target_gpu_install_ms` ≥ 25 ms per context, the note's kill rule) | Medium–high (3–4 days) | `pcie-bandwidth install`: sync pageable vs pinned ring vs `cudaHostRegister` (+ its cost), six snapshots over both GPUs |
| **E. O_DIRECT boot loads** | #14 | `load_cold_plan` and the hot-set load read each layer's extents with `O_DIRECT` (8–16 MiB aligned reads, 8 in flight) into a pinned staging ring and pack from there, instead of faulting the mmap and dropping the pages afterwards (`drop_host_pages`) | 65 + 139 GB at ~10 GB/s ≈ 20 s instead of 68 s: **−40 to −45 s per boot**. No serving gain; GPU sessions boot 5–15 times. Also no boot-time eviction of Engram pages | Medium | `nvme-tier-io seq`: buffered 8 MiB reads vs O_DIRECT at 1/4/8/16 in flight on a shard |
| **F. Engram gathers at drive queue depth** | #13 | Two-phase gather: hash every row of the chunk first (cheap), issue `madvise(MADV_WILLNEED)` on each needed 4 KiB page (asynchronous readahead of exactly those pages), then copy the rows. An io_uring batch of 4 KiB reads into a private row buffer is the alternative | Cold chunks (after C6) 440–570 ms of Engram → ~150–250 ms if the drive delivers ≥ 3× the QD-24 IOPS at QD 64+; 0 on warm chunks. Part is already hidden by `WW_OVERLAP_PREFILL_ENGRAM=1`. First prompt after a decode wave | Medium | `nvme-tier-io random`: O_DIRECT 4 KiB IOPS at QD 1/4/8/24/32/64 over shards 47/48. **Kill:** < 2× from QD 24 to 64 |
| **G. Tier writes without page-cache residue** | #12 | Persist thread: `O_DIRECT` 16 MiB writes (header padded to 4 KiB, file format v5) or `fdatasync` + `POSIX_FADV_DONTNEED` after the rename. The RAM tier already holds the bytes | No bandwidth gain. Keeps 9–13 GB per six-session run out of the page cache. Value only if Engram residency measurably drops today | Small | `nvme-tier-io tier` (write variants); on a GPU run, `fincore` of shards 47/48 before and after a `udc6` run. **Gate:** ≥ 5 GiB of Engram lost today |
| (H. Engram rows and embed pinned) | #15, #16 | Pinned staging for the 28 MB Engram row upload | ≤ 1 ms per 8k chunk | Small | `pcie-bandwidth sweep` (pageable vs pinned, 64 MiB) |

**Not levers:**

| Option | Why not |
|---|---|
| More H2D streams or copy engines for the uploads | A single copy runs at 56.9 GB/s; the `conc` case checks 1 vs 2 streams |
| NUMA-local pinned pools | One NUMA node |
| Zero-copy expert reads | ~5 GB/s, latency-bound tile loads; rejected 2026-11-29 |
| Decode cold prefetch | Rejected: the extra router and read-back cost more than the uploads they hid (ledger) |
| Routing an upload through the peer | The consumer's inbound link carries the bytes either way (§2) |
| `WW_ENGRAM_RANDOM_READ=1` | Rejected: synchronous random reads cost more than readahead pollution. Lever F changes the queue depth, not the hint |

## 4. Micro-benchmarks for the next GPU session (written, not run)

All are model-free and run with production stopped. Each finishes in ≤ 10 min (expected ~3–5 min).

- **`benchmarks/micro/pcie-bandwidth-20261213.cu`.**
  - Build: `nvcc -O2 -std=c++17 -arch=sm_120 -o /tmp/pcie-bw benchmarks/micro/pcie-bandwidth-20261213.cu`
    (CPU, ~20 s; compiled clean on 2026-12-13).
  - Run: `CUDA_VISIBLE_DEVICES=<uuid1>,<uuid2> /tmp/pcie-bw [filter]` on the two inference GPUs.
  - Cases (filter substring in brackets):

    | Case | Measures | For |
    |---|---|---|
    | `props` | `asyncEngineCount`, peer access | §1 |
    | `sweep` | H2D / D2H at 256 B–64 MiB from pinned (portable), pageable and registered memory, incl. the 13.32 MB slot and the 2.3 MB logits | rows 1, 2, 8, 15 |
    | `ring` | One layer's cold set (18 and 4 experts): wait-all event vs per-expert events, attention-then-copies vs copies-overlapping-a-1.3 ms-kernel | lever B |
    | `conc` | 1 vs 2 H2D streams, duplex H2D ∥ D2H, both GPUs at once | "not levers" |
    | `portable` | Portable pinned memory from the other device's context (`PtoP pinned` label) | row 1 |
    | `peer` | `cudaMemcpyPeerAsync` one way and both ways (4 KiB–126 MB), SM-store pushes at C1/C6 sizes | rows 4, 5, 7 |
    | `small` | Kernel → 256 B copy → kernel round, in order vs copy stream + event | row 6 |
    | `install` | 722.8 MB sync pageable vs pinned 64 MiB ring vs `cudaHostRegister`; six snapshots over both GPUs | lever D |
    | `drafter` | Two synchronous pageable copies vs one pinned async copy | lever C |

- **`benchmarks/micro/nvme-tier-io-20261213.py`** (`python3 -I … tier|seq|random|all`; no GPU; Python stdlib, `cc` for
  the random-read helper).

  | Group | Measures | For |
  |---|---|---|
  | `tier` | On `/home` (scratch dir, removed afterwards): today's write (SHA + buffered write, later fsync) and read (buffered read + SHA, cold via `POSIX_FADV_DONTNEED` and warm); O_DIRECT write and read at 1–16 in flight; per-16 MiB SHA-256 on 1–16 threads; BLAKE3 if installed; six restores in parallel | levers A, G |
  | `seq` | 4 GB of shard 10 on `/mnt/models`: buffered vs O_DIRECT at 1/4/8/16 in flight | lever E |
  | `random` | O_DIRECT 4 KiB random reads over the Engram shards 47/48 at QD 1–64 | lever F |

  The `seq` and `random` groups drop the shards' pages from the page cache, so run them with production stopped.

## 5. Already queued vs new

| Lever | Status |
|---|---|
| A (off-thread parallel restores + parallel hash) | **Queued**: restore-offthread (context-restore E1/E1b; BLAKE3 or chunked SHA-256). **New detail:** O_DIRECT reads, and the same treatment for live-swap resumes (#11) |
| D (pinned asynchronous install) | **Queued** at lower priority (context-restore rank 4, with a kill rule) |
| B(b) next-layer cold prefetch | **Queued in name**: turn-TTFT §1.2 rank 3, never built. Its gain shrank with resident-first (ρ 0.86) |
| B(a) per-expert ring events | **New** |
| C drafter misses pinned | **New** |
| E O_DIRECT boot loads | **New** |
| F Engram at drive queue depth | **New** (the random hint and mlock were tried and are different levers) |
| G tier writes without page-cache residue | **New** (measure first) |
| H pinned Engram rows | New, not worth it alone |

## 6. Ranked recommendation

1. **A: restore-offthread with O_DIRECT reads.**
   - The largest user-visible gap on a PCIe/NVMe path: the six-context restore, 2.6 s against vLLM 1.5 s, modelled
     1.1–1.3 s.
   - It is already designed. Fold the O_DIRECT read into it and run the `tier` micro first: it splits read from hash,
     which is the restore note's open question 1.
2. **C: drafter misses from pinned memory.**
   - Small effort and certain: C1 +0.2–1 %.
   - The gain scales with the drafter's miss rate: 0.10–0.19 misses per step in `N2` / `NT` / `NG`, 0.49 at
     confidence cap 7 (`N7`). The `b4` line of a decode capture is the check.
3. **B(a): per-expert cold-ring events.**
   - Bit-exact and small–medium effort; −1 to −4 ms per narrow prompt step, up to −40 ms per wide chunk.
   - Measure the `ring` case first. If per-expert events gain < 0.1 ms on the 18-expert layer, drop B(a) and B(b)
     both.
4. **D: pinned asynchronous install**, only past its kill rule (`target_gpu_install_ms` ≥ 25 ms per context in the
   context-restore bracket).
5. **E: O_DIRECT boot loads.** No serving gain; about −40 s per boot of every GPU session.
6. **F: Engram at drive queue depth.** Only if the `random` micro shows the IOPS headroom.
7. **G: tier writes without page-cache residue.** Only if `fincore` shows Engram loss over a six-session run.

**Also for the next GPU session (one capture, no code):**

- Take one nsys capture of a cold ~200k prompt chunk sequence on today's production, then run `nsys_memcpy.py` and
  `nsys_idle_ledger.py`.
- No prompt capture exists after r82, so row 7 (prompt peer exchanges) and the per-copy rate of the ring under
  resident-first (row 3) are the two numbers this audit could not refresh from data.

## 7. Measured: the micro-benchmarks (2026-12-13, session Z)

Run in [session Z](../../benchmarks/reports/session-z-20261213.md) on GPUs 1 and 2 with production stopped (full tables:
report §5–§7; raw [`micro/`](../../benchmarks/results/agents/session-z-20261213/micro/)). §1–§6 stay as written.

| Path | §2 today | Measured here |
|---|---:|---:|
| Pinned H2D, 13.32 MB | 56.1–56.9 GB/s | 57.5 GB/s (231.6 µs); D2H 57.2; `asyncEngineCount` = 2 |
| Pageable H2D, 13.32 MB / 64 MiB | 28.5–30.6 (mmapped) | 41–43 / 32 (heap) |
| Peer, one way / both ways | 54 / 105 | 56.5 / 106.7 |
| Two GPUs at once / duplex on one GPU | – | 114 / 100.5 GB/s |
| Drafter miss (2 sync pageable vs pinned async) | 443 µs | 344–365 vs 232 µs |
| Snapshot install 722.8 MB, sync pageable | 11–26 GB/s | 29.7 GB/s (24.3 ms) |
| Disk restore, buffered read + SHA-256 | 1.4–1.7 GB/s | 1.58 GB/s (458 ms); O_DIRECT read 14.3; chunked SHA-256 on 8 threads 17.3 |
| `/mnt/models` sequential | boot 2.8–3.1 | buffered 7.5, O_DIRECT 9.0 |
| Engram random 4 KiB | queue depth ≤ 24 | 285k IOPS at QD 24, 535k at QD 64 |

**Lever verdicts (§3):**

| Lever | Verdict |
|---|---|
| A | supported: ~50–90 ms per 722.8 MB file instead of 458 |
| B(a) | survives its kill bar: −0.20 ms at 18 experts |
| B(b) | the largest ring lever: copies overlapping attention −1.18 ms at 18 experts, −0.93 at 4 |
| C | real per copy but ~0.01–0.03 ms per planning step: NT2 has 0.08 drafter misses per step |
| D | killed: the pinned 64 MiB ring installs at 26 GB/s, below today's 29.7; `cudaHostRegister` costs 46 ms per install |
| E | holds: −40 to −45 s per boot |
| F | holds: ×1.9 IOPS at QD 64 |
| G | no bandwidth case |
| "Not levers" | confirmed: two streams equal one |

**Decode trace refresh (session Z NT2, planning T = 1):**

- Expert uploads per step: 1.06 on device A, 2.28 on device B (CUPTI labels them PtoP: portable pinned memory).
- Plus 0.08 drafter pageable copies at 24.4 GB/s (544 µs each).
- Each link is busy 1.3 % / 3.1 % of the window.
