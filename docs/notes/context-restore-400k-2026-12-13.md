<!-- status: open
conclusion: CPU design study of the last restore gap to vLLM (six cached ~401k contexts: 2.6 s against 1.5 s). The time is not the copy: the six snapshots are 4.34 GB (722.8 MB each), which at 50 GB/s per GPU is a ~0.05 s copy floor, and today's synchronous pageable install (11-26 GB/s) sits inside the first prompt step. Measured on five runs (12-09 N1-N3, session V N1-N2): last first token = request preparation 0.49-0.52 s (tokenizing ~1.4 MB of text; the 32 MiB text cache misses) + disk restores 0.42-0.51 s each, serial on the scheduler thread with the GPUs idle (read + SHA-256 of 722.8 MB; 3/4/3/5/5 of the six were on disk, evicted from the 6 GiB RAM tier by the waves' own last_prefix stores) + about 0.1 s per client for the one-session tail steps, run one after another (5 x 0.094-0.102 s). Recommended: (E1) disk restores off the scheduler thread, in parallel, at admission, plus (E2) a 128 MiB text cache: modelled 0.85-1.1 s (vLLM 1.45 s). (E3) letting the prefix tier borrow the idle 48 GiB live-tier budget keeps all six in RAM: modelled ~1.2 s alone, ~0.75 s with E2. Keeping KV resident in VRAM (b) saves only the install (~0.2 s over six) for 2.6 GB of expert cache on GPU 0; compression (d) is not needed. Hazard: WW_PREFIX_EVICT=chain (unmerged, feature/burst-evict-r2) marks the prime's last_prefix as superseded by the waves' deeper stores, so all six would come from disk (~3.9 s modelled). GPU plan: benchmarks/harness/plans/context-restore-bracket.md.
link: ../../benchmarks/harness/plans/context-restore-bracket.md
-->
# Restoring six cached ~401k contexts: where the 2.6 s goes (2026-12-13)

Design study for the third remaining gap to vLLM ([BENCHMARKS.md, "Where vLLM still wins"](../../BENCHMARKS.md#where-vllm-still-wins)
§3): the 400k essays' second pass brings back six cached ~401k contexts in 2.6 s [2.5–3.0] on White Whale (RAM
prefix tier) and 1.5 s [1.4–1.5] on vLLM (GPU prefix cache). Session V's provisional N1 / N2 measured 3.54 / 3.34 s
against V1's 1.42 s ([RESUME.md](../../benchmarks/results/agents/final-vllm-20261213/RESUME.md)).

CPU only: code and raw data read; no cargo, no container, no GPU. Branch `design/context-restore` from `main`
`9d1ee96e`. Figures are **measured** (a log line, a `/metrics` field or a timing event, linked) or **modelled**
(arithmetic on measured rates, marked).

## Summary

- **The copy is not the gap.** Six snapshots are 4.34 GB, 2.60 GB on GPU 0 and 1.74 GB on GPU 1. At 50 GB/s per
  GPU that is a ~0.05 s copy floor. Today's synchronous pageable install runs at 11–26 GB/s inside the first prompt
  step of each client, roughly 0.03–0.06 s per context.
- **What the 2.6 s is, for the last of the six clients** (five runs, §2):
  - request preparation: 0.49–0.52 s (body, template, tokenizing ~1.4 MB of text);
  - disk restores: 0.42–0.51 s each, serial on the scheduler thread while both GPUs idle; 3 / 4 / 3 / 5 / 5 of the
    six snapshots were on disk;
  - RAM restores: ~0.015 s each;
  - tail steps: ~0.1 s per client, one session at a time.
- **vLLM's 1.5 s is not a copy saving either.** It holds all six in VRAM, computes ~42 tokens per request, and
  finishes the six in about two scheduler iterations of ~0.45 s, after its own tokenization (§3).
- **Recommended: E1 + E2** (§4):
  - E1: move disk restores off the scheduler thread and run them in parallel at admission;
  - E2: raise the text cache from 32 to 128 MiB;
  - modelled 0.85–1.1 s for the six, identity unaffected, no VRAM, +96 MiB RAM.
- **E3:** let the prefix tier borrow the idle live-tier budget so the six stay in RAM. Modelled ~1.2 s alone and
  ~0.75 s with E2. Today's image can measure the ceiling with no code (`WW_PREFIX_RAM_MIB=16384` arm, plus a
  prime-only re-run).
- **Hazard:** the unmerged `WW_PREFIX_EVICT=chain` would send all six to disk on this fixture (§5).

## 1. The fixture and what is restored

- `benchmarks/harness/long_ctx.sh` with `SERVER=external WORDS=127000 WAVES=2`, run twice (BENCHMARKS.md method, row 9).
- Each run of `tools/long_ctx_decode.py` sends:
  - a **prime**: six contexts (seeds 4242–4247) plus `"Reply with OK."`, `max_tokens` 1; prompts 400,629–401,064 tokens;
  - **two waves**: the same contexts plus a rotating essay topic, 800 tokens each.
- The second run's prime is the row in question: identical prompts, so each restores its own `last_prefix`
  snapshot (floor64(len − 1)).
- **Restore kind (measured):** every pass-2 prime request in session V reports `restore_kind` `exact`,
  `restore_label` `last_prefix` and `restore_rows` 0 (`N1/N2.metrics-essay-400k2.json` `requests[]`).
  - No turn-step clip and no own-output snapshot is involved: the prime is one user message with no assistant end,
    and no idle replay runs without a proven conversation.
  - The snapshot is the plain prime checkpoint.

### 1.1 Snapshot layout and bytes (code: `src/attention_snapshot.rs` `payload_size`, `src/attention.rs` constants)

| Part | Per token | At 400,896 tokens |
|---|---:|---:|
| Compressed KV, owners 2 / 8 / 14 (ratio 2), 584-byte `fp8_ds_mla` record + 132-byte index row | 3 × 358 B | 430.6 MB |
| Compressed KV, owner 20 (ratio 1) | 716 B | 287.0 MB |
| Sliding windows: 40 layers × 127 rows × 512 × BF16 | (fixed) | 5.2 MB |
| Header (magic, key, SHA-256) + snapshot magic and position | (fixed) | 88 B |
| **File** | **1,790 B + 5.2 MB** | **722,805,848 B** |
| DSpark sidecar (separate file) | (fixed) | 393,304 B |

- The formula reproduces the disk-tier listings to the byte: 709,058,648 at 393,216 and 722,920,408 at 400,960
  (`final-vllm-20261209/N1.prefixls`).
- **Six contexts** (`last_prefix` 400,576 / 400,704 / 400,896 ×2 / 401,024 ×2): 4.336 GB (4.04 GiB).
- **Per GPU**, from the measured split of a 403,968 restore (`benchmarks/results/context/kv-restore-events.jsonl`:
  GPU 0 436.5 MB in 26 components, GPU 1 291.8 MB in 22):
  - GPU 0 holds owners 2 and 20 (1,074 B per token), GPU 1 owners 8 and 14 (716 B per token);
  - six contexts: **2.60 GB on GPU 0, 1.74 GB on GPU 1**.

### 1.2 The restore path (code)

| Step | Where | Thread / stream | Cost |
|---|---|---|---|
| Lookup | `Model::start_request` → `PrefixCache::restore_at` (`src/model.rs` ~2044, `src/prefix.rs` ~1288) | the **scheduler thread**, one admission after another; no step runs meanwhile | — |
| RAM hit | `decode_target` → `AttentionState::decode_prefix`: **zero-copy** (`PackedRows::Prefix` slices the `Bytes` image); only the 5.2 MB windows are copied | scheduler thread | ~0.015 s (measured, log spacing §2) |
| Disk hit | `read_blob`: `read_exact` of the whole file into a `Vec`, then **SHA-256 over 722.8 MB** on that thread; then decode, then `remember` (into the RAM tier) | scheduler thread, blocking | 0.42–0.51 s (measured, §2); 0.48–0.51 s `target_lookup_read_ms` at 728 MB (2026-11-26 events) |
| GPU install | lazy, per component at its first use in the session's first prompt step: `Rows::with_tail` → `ds4_attn_upload`; `Window::on` → `ds4_attn_window` (`src/attention.rs`, `native/attention.cu`) | inside the step; **synchronous `cudaMemcpy` from pageable memory**; only copies ≤ 256 KiB take the pinned ring (`ds_pinned_h2d`, `native/dense.cu`) | 28–65 ms per 728 MB, 11–26 GB/s (2026-11-26 events; the code path is unchanged) |

- **Copy granularity:** one `cudaMemcpy` per component, i.e. 8 compressed-row buffers of 26–234 MB (values and index
  rows per owner) plus 40 window rings of 130 KB.
- **Overlap:** none.
  - The install is serialised with compute: a host-blocking copy, issued the first time a layer reads the buffer.
  - The two GPUs' halves are copied one after the other.
  - The six clients' installs happen in their own tail steps, one client at a time.
- **Already lazy per layer:** option (c) of the brief is today's behaviour, only synchronous and unpipelined.

### 1.3 The live-KV swap tier is not involved

- `WW_LIVE_*` (48 GiB RAM, 128 GiB disk) holds images of interrupted in-flight requests. Rotations happen when more
  than `WW_MAX_SEQS` (6) sessions are live (`src/swap.rs`).
- A finished request leaves nothing there. In pass 2, `swap` shows `ram_reads` 0, `disk_reads` 0 and
  `peak_ram_bytes` 0 (`final-vllm-20261209/N2.metrics-essay-400k2.json`).
- **It is not faster either** (2026-11-26 events, 524k):
  - a live RAM resume costs 0.26 s of timed operations (deserialize 0.19 + install 0.065);
  - a live disk resume costs 0.87 s (read + SHA 0.62);
  - these are the same mechanics as the prefix tier.
- **Its 48 GiB budget sits unused at ≤ 6 sessions.** That is what E3 borrows (§4).

## 2. Measured decomposition of the 2.6 s

Sources:

- the server logs (`prefix tier=ram|disk tokens=N` is printed when a lookup returns; `prefill tokens=… seconds=…`
  when a prompt's last step finishes);
- the client `ttft_s` (`*-400k2.jsonl`);
- session V's `requests[]` (`prepare_ms`).

**Arrival** (t0) is the first-finished client's server completion minus its client TTFT. Session V's `started_at`
agrees with this to 11 ms. Segments, for the **last** client (the row's number):

- **A**: arrival to the first restore line. This is preparation, plus the first disk read when the first restore
  came from disk (N1, V-N1).
- **B**: first to last restore line. This is the remaining restores, serial, plus the first admitted client's own
  tail step when it ran between them.
- **C**: last restore to last prompt completion. These are the remaining tail steps, one session per forward.

| Run (image) | RAM / disk (pass-2 prime) | A | B | C | A + B + C | Client last TTFT |
|---|---|---:|---:|---:|---:|---:|
| N1 (r82, 2026-12-09) | 3 / 3 | 0.91 (0.44 + first disk read) | 1.11 | 0.47 | 2.48 | 2.50 |
| N2 (r82) | 2 / 4 | 0.49 | 2.00 | 0.49 | 2.98 | 2.99–3.01 |
| N3 (r82) | 3 / 3 | 0.49 | 1.63 | 0.49 | 2.60 | 2.62 |
| V-N1 (e2b992d, 2026-12-13) | 1 / 5 | 1.03 (0.52 + first disk read) | 2.03 | 0.47 | 3.53 | 3.54 |
| V-N2 (e2b992d, partial run) | 1 / 5 | 0.52 | 2.30 | 0.51 | 3.33 | 3.33–3.34 |

Per item (all measured from the same logs):

| Item | Value | Note |
|---|---:|---|
| Request preparation (`prepare_ms`) | 0.523–0.544 s (V-N1, V-N2, all 8 prime requests) | arrival to queued: body, JSON, chat template, tokenization. 12-09 had no `requests[]`; A = 0.49 s there |
| Disk restore, per file | 0.42–0.51 s, median ~0.47 (18 disk restores, spacing of consecutive lines) | 722.8 MB read + SHA-256 on the scheduler thread |
| RAM restore, per file | 0.003–0.017 s | zero-copy decode |
| First admitted client's tail step | 0.09–0.13 s | prepared ~10–20 ms ahead of the others, admitted alone; includes its install |
| Remaining tail steps | 0.094–0.102 s each (C / 5) | ≤ 63 rows at ~401k depth plus the lazy install of that context |
| First-token emission | the last five clients' `ttft_ms` are equal to 0.1 ms (V: 3,521.5 ms) | tokens leave at the end of the prompt phase, so for the row only the last completion matters |

**Model** (with these constants: within 0.05 s of the 12-09 runs and V-N1, 0.16 s high on V-N2, whose disk restores averaged 0.44 s; each run's own item values sum to its total exactly):

    T_last ≈ prepare (0.52) + n_disk × 0.47 + n_ram × 0.015 + first tail (0.12) + 5 × 0.097

- **Shares in the median run (N3, 2.62 s):**
  - preparation 0.49 s (19 %);
  - three disk restores 1.49 s (57 %);
  - three RAM restores and the first tail 0.13 s (5 %);
  - five tails 0.49 s (19 %).
- **Session V was slower** (3.33–3.54 s) only because 5 of 6 were on disk instead of 3–4. Every per-item cost is
  the same as on 12-09.
- **Copy time:** the install sits inside the tails. From the 2026-11-26 events it is 0.03–0.06 s of each
  ~0.097 s tail (**modelled** share; the bracket measures it, §6).

### 2.1 Where the six snapshots were, and why

The tier of every restore is in the log (measured). The pass-2 prime found 1–3 of its six `last_prefix` snapshots in RAM:

| Run | RAM | Disk |
|---|---|---|
| N1 | 400,896; 401,024 ×2 | 400,576; 400,704; 400,896 |
| N2 | 401,024; 400,896 | 400,576; 400,704; 400,896; 401,024 |
| N3 | 401,024 ×2; 400,896 | 400,576; 400,896; 400,704 |
| V-N1 | 401,024 | 400,704; 400,576; 400,896 ×2; 401,024 |
| V-N2 | 401,024 | 400,896 ×2; 400,704; 401,024; 400,576 |

- **Why (LRU, 6 GiB `WW_PREFIX_RAM_MIB`):**
  - each pass-1 wave stores its own six `last_prefix` (6 × ~0.72 GB + sidecars = 4.35 GB per wave);
  - the 6.44 GB tier holds about eight such entries;
  - after wave 1 it holds wave 1's six plus whatever wave 1 had just read. Wave prompts whose own `last_prefix`
    equals the prime's (shared context) restore the prime snapshot and refresh it; others restore at 393,216 or at
    a wave-0 snapshot.
  - Example, N2: wave 1 read 401,024 ×2 from RAM and 400,896 from disk (re-inserted into RAM), and pass 2 found one
    401,024 and one 400,896 in RAM.
- **Capacity needed to keep the six (modelled):** they must outlive the two waves' 12 `last_prefix` stores, i.e.
  6 × 0.723 + 12 × 0.724 ≈ 13.0 GB (12.2 GiB) of LRU. A 16 GiB tier keeps all six with margin; 12 GiB is borderline.
- **The session W/X tier replay tool was not run on this fixture.**
  - `prefix_tier_replay.py` (branch `feature/burst-evict-r2`, not on `main`) replays session W's store schedule: a
    404k prime plus C6 coding histories, with its own inputs (`runs/flags-boot.json`, `prefix.ls`, per-phase
    `/metrics`).
  - The essays' waves restore at a mix of points that depends on the tokenized boundary of each context, and the
    engine log already gives the tier of each restore.
  - Its capacity accounting (§9.3 of the [session W note](burst-ttft-and-share-extents-2026-12-13.md); 2.15 GB per
    prompt set, 6 GiB holds six `last_prefix` with 2 GB to spare) is used above.

## 3. Why vLLM's 1.5 s is 1.5 s

Measured from `final-vllm-20261209/V1.prom-essay-400k{,2}.txt`, pass 2 = prime + two waves, 18 requests:

- `prompt_tokens_cached_by_source{source="device"}` 7,215,488 of 7,216,251 prompt tokens. Every cached token came
  from GPU memory: no host or LMCache restore, **no copy**.
- 763 tokens computed in total, ~42 per request.
- `request_prefill_time_seconds` mean 0.52 s, `request_queue_time_seconds` mean 0.29 s.
- Prime client TTFTs: one or two at 0.57–0.79 s, the other four at 1.41–1.47 s.

So vLLM pays roughly:

- its own preparation (tokenization of the same ~1.4 MB text; **modelled** at about our 0.5 s, not measured
  separately);
- two scheduler iterations of tiny suffix prefill at ~401k depth (~0.45 s each, **modelled** from the means above).

Its block-table work is negligible. **Our per-client tail (0.097 s) is ~4–5× cheaper than vLLM's iteration.** We
lose on:

1. serial disk restores that stall the scheduler (1.4–2.3 s of the 2.5–3.5 s);
2. tails run one session at a time (0.47–0.51 s for five, against vLLM's batched iterations).

**Copy-bound floor (brief item 2).**

- X = 0.723 GB per context; six contexts = 4.34 GB (2.60 GB on GPU 0).
- At 50 GB/s (PCIe 5 x16 per GPU, both GPUs concurrent): **0.052 s**. Even all on one link it is 0.087 s.
- So six × X / 50 GB/s is far below 1.5 s, and **the copy alone can match vLLM**.
- Keeping contexts resident is therefore not required to close the gap. It saves at most the install, 0.17–0.39 s
  for six at today's 11–26 GB/s pageable rate, 0.05 s at the floor.

## 4. Options, ranked

Each option lists:

- expected time for the six (last client), from the §2 model with control = 2.6 s (n_disk 3) and V-like = 3.4 s
  (n_disk 5);
- VRAM and RAM cost, identity argument, effort and kill rule.

Identity throughout: a restore installs **the same bytes** the snapshot holds. Every option below changes when and
how the bytes move, not which bytes or which kernels read them. Only option 8 touches kernels.

### Rank 1: E1, asynchronous parallel disk restores (the brief's (a), applied to the part that costs)

- **What:**
  - At admission the scheduler computes the keys (as today). It finds the deepest candidate in RAM (as today), else
    a disk path.
  - On a disk hit it hands the read + SHA-256 + decode to a worker pool (`WW_PREFIX_RESTORE_THREADS`, default 6;
    pattern: the existing async store path, `PrefixCache::land`).
  - The session waits in a `Restoring` state; the scheduler keeps stepping the other sessions.
  - When the image lands it is inserted into RAM (`remember`, as today) and the session enters prefill at that
    position.
  - Runtime flag `WW_PREFIX_RESTORE_ASYNC=0|1`; 0 = today's path.
- **Expected:** T ≈ 0.52 + max(0.5, 0.12 + (n_ram − 1) × 0.097) + n_disk × 0.097.
  - **1.31 s** at n_disk 3, **1.50 s** at n_disk 5, 1.63 s at n_disk 6 (modelled).
  - The six SHA-256 passes run on six cores at once (Threadripper 9965WX); reading 4.3 GB of page cache in
    parallel is memory-bandwidth trivial.
- **E1b (optional, file format v5):** per-16 MiB-chunk SHA-256 list in the header, verified on N threads. A disk
  restore then takes ~0.1–0.15 s, giving **~1.1–1.2 s** at any n_disk.
  - Not needed for the target; it keeps the integrity check.
  - Do not skip verification: the check guards torn or corrupted files, and a wrong-bytes restore is silent.
- **Cost:** no VRAM. RAM: up to six transient images (4.3 GB) in flight. Today a disk hit already inserts its image
  into the RAM tier, so peak use is the same as six serial hits.
- **Identity:** same file, same verification, same decode, same install. Only the wall-clock order of admissions
  changes, which the r81/r82 order-independence gate already covers (prompt order does not change outputs).
  Check: per-client hashes = pass 1, and = control.
- **Effort:** medium (2–3 days).
  - Session state `Restoring`; a channel per pending restore.
  - Cancellation: a request dropped while restoring frees its image.
  - Grid and turn candidates: an async miss must fall back to the next candidate exactly as the sync loop does, so
    do the RAM pass for all candidates first and send only the deepest disk candidate.
  - `/metrics` `prefix_tier.async_restores`, `restore_wait_ms`.
  - CPU tests: fallback order equals the synchronous loop; dropped request; disk error falls back as today.
- **Kill rule:**
  - drop E1 if the bracket's `WW_TIMING_RESTORES` events show `target_lookup_read_ms` < 0.15 s per file (the read
    was not the cost);
  - or if parallel restores take > 2× a serial one each (contention): then only E1b helps.

### Rank 2: E2, a larger text cache (request preparation)

- **What:** `TextCache::BUDGET` 32 MiB → 128 MiB (`src/chat.rs`), as `WW_AGENT_TEXT_CACHE_MIB` (boot or runtime).
- **Why it misses today:**
  - one essay span is ~1.4 MB of text + 1.6 MB of ids ≈ 3.0 MB;
  - pass 1 inserts 18 spans (6 primes + 2 × 6 wave texts) ≈ 54 MB, so the primes are evicted before pass 2.
- **Expected:**
  - preparation 0.52 → ~0.05 s (**modelled**: session V's warm exact-repeat 505k request takes 0.108 s to its
    first token, cache hit included);
  - −0.45 s on every arm: control **~2.15 s**, with E1 **~0.85–1.05 s**.
  - It helps any client that re-sends a long message span verbatim, such as agent histories with large tool outputs.
- **Cost:** +96 MiB host RAM worst case; no VRAM.
  - The lookup is a linear scan of ≤ 64 entries with early-exit string comparisons. An entry count limit of 64 is
    unchanged.
- **Identity:** the cache returns the ids of the identical text, so the ids are the same as a fresh encode. Its
  existing contract holds: only complete ordinary-text spans are cached.
- **Effort:** small (hours).
- **Kill rule:** if the bracket's prime-only re-run (§6 step P3b) shows `prepare_ms` > 0.15 s with the prime texts
  cached, preparation is not tokenization. Look at body read and template rendering instead.
- **Honesty note:** vLLM also tokenizes every request. E2 shortens our front end, not the restore. It belongs in the
  row because the row is client-observed, and BENCHMARKS.md should say which part moved.

### Rank 3: E3, the prefix tier borrows the idle live-tier budget

- **What:**
  - Prefix RAM limit = `WW_PREFIX_RAM_MIB` + (live RAM limit − live RAM in use), capped by a new
    `WW_PREFIX_RAM_BORROW_MIB` (e.g. 10,240).
  - A live-tier write that needs space first evicts borrowed prefix bytes, so the live tier keeps its guarantee.
  - Worst-case RAM is unchanged: prefix + live ≤ 6 + 48 GiB, as in the [session W §9.6 budget](burst-ttft-and-share-extents-2026-12-13.md#96-ram-tier-size).
- **Expected:**
  - with ≥ 12.2 GiB effective all six restore from RAM: **~1.2 s** alone (0.52 + 6 × 0.015 + 0.12 + 5 × 0.097),
    **~0.75 s** with E2;
  - E1 is then idle on this fixture but still covers real overflow.
- **Cost:**
  - In practice the borrowed GiB come out of the page cache while the live tier is idle. The Engram row cache
    (~93 GiB) lives there, so the decode guard must hold.
  - No VRAM.
- **Identity:** same bytes, from RAM instead of disk.
- **Effort:** medium (1–2 days). Cross-tier eviction on the swap write path (`SwapStore` reservation → prefix
  `evict_borrowed`); `/metrics` `prefix_tier.borrowed_bytes`.
- **Kill rule:** the bracket's M arm (`WW_PREFIX_RAM_MIB=16384`, today's image, no code) must show 6 / 6 from RAM
  and ≤ 1.3 s.
  - If it shows ≥ 1.6 s with 6 / 6 RAM, the tails are not what §2 says. Re-profile before building.
  - Reject if the essay decode waves or the C6 wave lose > 3 %: page-cache pressure on Engram.

### Rank 4: (a)/(c) pinned, asynchronous, pipelined install

- **What:**
  - At admission (or at E1 landing), issue the six images' H2D copies on a per-GPU copy stream from pinned staging.
    Either register RAM-tier entries with `cudaHostRegister` at insert, or chunk through a pinned ring of 64 MiB
    slots.
  - Both GPUs run concurrently; one copy per component (8 large ones).
  - The first step's per-layer use waits on the component's event instead of copying (`with_tail` / `Window::on`
    check an `Installing(event)` state).
  - This is the brief's (c) made asynchronous: the copy of layer i+1 overlaps the compute of layer i.
- **Expected:**
  - the tails lose their install share (**modelled** 0.03–0.06 s of each 0.097 s); for the five tails ≈
    **−0.15 to −0.25 s**;
  - six copies at ~50 GB/s, both GPUs concurrent: ~0.05 s total, hidden behind preparation and the first tail.
- **Cost:**
  - 64–256 MiB pinned staging per GPU, or registering up to 6 GiB of RAM-tier entries (registration cost to be
    measured; a pinned ring avoids it).
  - No VRAM change: the destination buffers are the ones allocated today.
- **Identity:** same bytes. The event fence orders the copy before the first read.
  - Risk: a component read before its event (missed wait). Test it with `WW_DEBUG_SYNC` and a model-free GPU test
    comparing installed buffers byte for byte.
- **Effort:** medium-high (3–4 days, touches `attention.rs` state handling and native upload code).
- **Kill rule:** build only if the bracket's `target_gpu_install_ms` shows ≥ 25 ms per context. Below that, the
  tails are compute and this gains < 0.13 s.

### Rank 5: (b) a VRAM warm set of recently finished contexts

- **What:** keep a finished session's compressed rows (truncated to its `last_prefix`, see below) resident with LRU
  eviction to nothing, since the RAM and disk snapshots exist. A lookup that hits the warm set adopts the buffers
  instead of restoring.
  - Compressed rows are append-only, so the rows below `last_prefix` are the prefill's own bytes.
  - The window rings are overwritten by the tail and decode, so the 5.2 MB windows must come from the snapshot.
  - At `last_prefix` (a multiple of 64) there is no pending unpaired compressor row.
- **Expected:** saves the RAM/disk lookup and the install. It is equivalent to E3 + rank 4 on this fixture:
  **~1.0–1.1 s** alone, ~0.55–0.65 s with E2.
  - Marginal over E1 + E2 + E3: ≤ 0.2 s for six.
- **Cost:** 2.60 GB on GPU 0 and 1.74 GB on GPU 1 for six 401k contexts, about 3 % / 2 % of the 80 GiB expert
  cache, held between bursts.
  - VRAM is full by design (the expert cache fills it: `N1.smi.csv` reads 94,894–96,850 MiB used per card throughout
    the essays).
  - Pass 2's wave boundaries already log `MoE allocation OOM … physical_free` 0.8–2.0 GB and scratch-recovery
    evictions.
  - The warm set must yield instantly to scratch and expert growth.
  - Every byte it holds is an expert slot the next decode wave may miss.
- **Identity:** same bytes (the GPU rows are the source of the snapshot); windows restored from the snapshot as today.
- **Effort:** high (≥ 1 week): session-state surgery, truncation, eviction hooks into the MoE allocator and scratch
  recovery, interaction with `WW_DECODE_TP` mirrors.
- **Kill rule:** not before E1 + E2 + E3 are measured. Then only if the remaining gap to vLLM is > 0.2 s and the C6
  decode guard holds with 2.6 GB fewer expert slots on GPU 0.

### Rank 6: (d) compression: no

- The copy is ~0.05 s at the floor. The snapshot already stores the `fp8_ds_mla` records the kernels read, and the
  windows are BF16 by preference.
- Compressing the images would add CPU or GPU work to save copy time that is not on the critical path. Not proposed.

### Not ranked: batching the five tails into one forward

- 5 × 0.097 → ~0.15–0.2 s if one forward could take six sessions' ≤ 63-row tails (**modelled**: the MoE expert set
  is shared).
- It needs a multi-session prompt step.
  - `WW_PROMPT_LANES=2` (two sessions on two streams) failed its go-on gate in r80.
  - Routing tails through the decode/verify batch path uses decode kernels: a new output class
    ([turn-TTFT note](turn-ttft-floor-and-own-output-2026-12-11.md)).
- Not proposed until E1–E3 are in and the tails are the largest remaining item.

### Summary table

| Rank | Option | Six restores, last client (modelled) | VRAM | Host RAM | Identity | Effort |
|---:|---|---:|---|---|---|---|
| — | control | 2.6 s (n_disk 3), 3.4 s (n_disk 5) | — | — | — | — |
| 1 | E1 async parallel disk restores (+ E1b chunked verify) | 1.3–1.6 s (1.1–1.2 s) | 0 | transient, = today | same bytes | medium |
| 2 | E2 text cache 128 MiB | −0.45 s on any arm | 0 | +96 MiB | same ids | small |
| 1 + 2 | **recommended** | **0.85–1.1 s** (vLLM 1.45 s) | 0 | +96 MiB | same | medium |
| 3 | E3 borrow the idle live-tier budget | 1.2 s; 0.75 s with E2 | 0 | worst case unchanged; page cache −6…10 GiB when idle | same bytes | medium |
| 4 | pinned async pipelined install | −0.15 to −0.25 s | 0 | 64–256 MiB pinned per GPU | same bytes, event fences | medium-high |
| 5 | VRAM warm set | ≤ −0.2 s beyond 1–3 | 2.6 / 1.7 GB | 0 | same bytes | high |
| 6 | compression | none | — | — | — | not proposed |

## 5. Hazard: `WW_PREFIX_EVICT=chain` on this fixture

`chain` (built on `feature/burst-evict-r2`, `44d92d78`, not merged; [session W note §9.5](burst-ttft-and-share-extents-2026-12-13.md))
evicts **superseded** entries first. Superseded means: at a durable store at P, the same tokens' keys at every tagged
position below P are marked.

- On the essays this rule works against pass 2:
  - a wave prompt shares its context with the prime;
  - the prime's `last_prefix` lies inside that shared context, so it is tagged (by the prime's store, and again when
    a wave restores it);
  - each wave stores a deeper `last_prefix` with the same tokens up to that point, so the prime's snapshot becomes
    superseded and is evicted first.
- **Prediction (modelled):** 0 of 6 in RAM at pass 2. T ≈ 0.52 + 6 × 0.47 + 0.12 + 5 × 0.097 ≈ **3.9 s** (control 2.6).
- The general pattern is a branch point: one long context, several different questions. "A deeper store exists" does
  not mean "no prompt will come back here".
- **Before `chain` is promoted, the essays' pass 2 must be in its bracket** (ledger line). A fix would exempt a key
  restored by a prompt that later diverged, i.e. a branch point.
- E1 and E3 also blunt the hazard: E1 because disk restores no longer serialise, E3 because the tier is larger.

## 6. GPU bracket

[`benchmarks/harness/plans/context-restore-bracket.md`](../../benchmarks/harness/plans/context-restore-bracket.md)
(~1.5 h, today's production image, no new code):

- control and `WW_PREFIX_RAM_MIB=16384` boots, two each, A/B/A/B;
- `WW_TIMING_RESTORES=1` on every boot: read, deserialize and install per restore;
- page-cache residency of the six files before pass 2 (`fincore`);
- a prime-only double re-run after pass 2 (P3a: mix; P3b: all six in RAM plus text-cache hits), which measures the
  floor E1 + E2 + E3 aim at, on today's code;
- hashes vs pass 1, and the essays' decode waves plus a C6 wave as the guard.

The `chain` hazard arm runs only if `feature/burst-evict-r2` is merged first.

## 7. Open questions the bracket answers

1. **Disk restore split.** Read vs SHA-256: `target_lookup_read_ms` against `fincore` page-cache residency of the
   six files. Is the 0.47 s hash-bound (modelled ~0.35 s at ~2 GB/s), or partly drive reads?
2. **Install share of a tail.** `target_gpu_install_ms` per context. Decides rank 4.
3. **Is preparation tokenization?** P3b's `prepare_ms` with the text cache warm. Decides E2.
4. **Does 16 GiB keep all six in RAM, and what is the all-RAM time?** M arm. Decides E3.
