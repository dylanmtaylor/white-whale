<!-- status: promoted
conclusion: Session AC (2026-12-13, section 12): WW_PREFIX_QUEUE_PIN=1 promoted alone on the control (two pairs: synchronous fallbacks 1 / 0 -> 0 / 0, pass-2 last TTFT 0.77 / 0.83 s against 0.81 / 0.81, hashes and C6 unchanged). Session AB (2026-12-13, section 11): round 3 measured on the GPU; WW_PREFIX_RESTORE_DIRECT killed (engine disk reads 0.22-58 s against 0.15-0.17 s buffered, essays pass-2 last TTFT 0.83 / 58.6 / 47.6 s against 0.81 s; hashes and counters fine), WW_PREFIX_QUEUE_PIN exercised (sync_reads 1 -> 0) but not judged beside the direct reads; production unchanged on the restore path. Built 2026-12-13 (section 10, feature/restore-direct, CPU bench only, not measured on the GPU): WW_PREFIX_RESTORE_DIRECT (O_DIRECT snapshot reads, 4 workers x 64 MiB, in-order digest; cold 721 MB XXH3 file 197 -> 53.5 ms, six at once 495 -> 335 ms, SHA-256 files 335 -> 293 ms, hash-bound) and WW_PREFIX_QUEUE_PIN (a queued request's RAM hit is pinned until admission; unit test reproduces A1's two synchronous fallbacks); WW_BOOT_DIRECT reasoned, not built; GPU arms: plan Round 3. Session Y (2026-12-13, section 9): WW_PREFIX_RESTORE_ASYNC=1 and WW_TOKENIZER=fast promoted on white-whale:7e6a429; the essays' second pass (six cached ~401k contexts) 2.46 / 2.95 s -> 0.82 s (vLLM 1.45 s; all-warm floor 0.69-0.71 s), disk reads 0.38-0.44 s serial (SHA-256) -> 0.13-0.18 s from queue time (XXH3), preparation 0.5 s -> 10-17 ms; every hash unchanged; WW_AGENT_TEXT_CACHE_MIB=128 not promoted (~10 ms over the fast tokenizer). Built 2026-12-13 (section 8, feature/restore-offthread, CPU only): E1 WW_PREFIX_RESTORE_ASYNC (off; disk reads start at queue time on WW_PREFIX_RESTORE_READERS=6 threads, a request is admitted only after its read lands, staging <= 6 images, failures fall back to the synchronous read); E2 WW_AGENT_TEXT_CACHE_MIB (default 32, arm 128); WW_PREFIX_CHECKSUM default xxh3 (file magic names the algorithm, SHA-256 files still verify; 722.8 MB in memory: SHA-256 320.8 ms, XXH3 15.5 ms; cold file end to end: SHA-256 sequential 526 ms, XXH3 pipelined 222 ms = the read alone; a native build adds nothing on this path); the live swap tier uses the same checksum; E3 design only. GPU arms: plan Round 2. Original conclusion: CPU design study of the last restore gap to vLLM (six cached ~401k contexts: 2.6 s against 1.5 s). The time is not the copy: the six snapshots are 4.34 GB (722.8 MB each), which at 50 GB/s per GPU is a ~0.05 s copy floor, and today's synchronous pageable install (11-26 GB/s) sits inside the first prompt step. Measured on five runs (12-09 N1-N3, session V N1-N2): last first token = request preparation 0.49-0.52 s (tokenizing ~1.4 MB of text; the 32 MiB text cache misses) + disk restores 0.42-0.51 s each, serial on the scheduler thread with the GPUs idle (read + SHA-256 of 722.8 MB; 3/4/3/5/5 of the six were on disk, evicted from the 6 GiB RAM tier by the waves' own last_prefix stores) + about 0.1 s per client for the one-session tail steps, run one after another (5 x 0.094-0.102 s). Recommended: (E1) disk restores off the scheduler thread, in parallel, at admission, plus (E2) a 128 MiB text cache: modelled 0.85-1.1 s (vLLM 1.45 s). (E3) letting the prefix tier borrow the idle 48 GiB live-tier budget keeps all six in RAM: modelled ~1.2 s alone, ~0.75 s with E2. Keeping KV resident in VRAM (b) saves only the install (~0.2 s over six) for 2.6 GB of expert cache on GPU 0; compression (d) is not needed. Hazard: WW_PREFIX_EVICT=chain (unmerged, feature/burst-evict-r2) marks the prime's last_prefix as superseded by the waves' deeper stores, so all six would come from disk (~3.9 s modelled). GPU plan: benchmarks/harness/plans/context-restore-bracket.md.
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

## 8. Built (2026-12-13)

Branch `feature/restore-offthread` (from `main` `c7d35c81` plus this note). CPU only: cargo tests and a CPU
micro-benchmark, no GPU, no container. Every lever is a runtime flag, default off or unchanged; GPU arms:
[plan, "Round 2"](../../benchmarks/harness/plans/context-restore-bracket.md#round-2-the-built-levers-featurerestore-offthread-2026-12-13).

### 8.1 E1: asynchronous disk restores (`WW_PREFIX_RESTORE_ASYNC`, `WW_PREFIX_RESTORE_READERS`)

Code: `src/prefix_restore.rs` (pool, design comment), `PrefixCache::prefetch` / `restore_at` (`src/prefix.rs`),
`Model::prefetch_restore` (`src/model.rs`), `RestoreHold` / `enqueue` / `retry_restores` (`src/api/scheduler.rs`).

- **Start at queue time.** When a job enters the scheduler's waiting list, `Model::prefetch_restore` computes the
  admission's restore candidates with the function `start_request` now uses (`restore_candidates`; legacy points,
  grid and turn candidates). `PrefixCache::prefetch` walks them deepest first, as `restore_at` does:
  - a key in RAM, or an asynchronous store in flight (it lands in RAM before the lookup): nothing to read;
  - a key whose read already started: join it (one read per snapshot);
  - the first key with a disk file: a reader thread runs `PrefixCache::read_file`, the function the synchronous
    path calls (size and identity checks, the whole payload, its checksum).
- **Ordering guarantee.** A job holding a read is not runnable (`Waiting::runnable`) until the read has landed, bytes
  or error. It is passed over, never admitted to prefill early; jobs behind it and resident sessions keep running.
  It also triggers no live-tier rotation while it waits (rotation needs a runnable waiter). Admission order among
  runnable jobs is unchanged (FIFO).
- **Use at admission.** `restore_at` is unchanged in its walk. At each position: RAM first, then the staged bytes of
  that key, then the disk file. Staged bytes go through the same decode and the same `remember` (into RAM) as a
  synchronous disk hit. So the same verified bytes are restored, and the tiers end in the same state.
  - If the candidates changed between queue time and admission (a deeper snapshot landed in RAM meanwhile), the
    staged bytes are not used and are freed (`unused`).
- **Failure.** A failed read (size, identity, checksum, I/O) or staged bytes that do not decode fall through to the
  synchronous read of that key. It reads the file again; if the file is still bad it is discarded and the walk goes
  on to the next shallower candidate, down to a cold prefill: exactly the path without the flag.
- **Bound.** A slot is held from a read's start until its bytes are taken or every job naming it is gone (admitted
  elsewhere, cancelled). A read whose jobs were cancelled keeps its slot until its thread ends. At most
  `WW_PREFIX_RESTORE_READERS` slots (default 6): staging is at most 6 x 0.72 GB = 4.3 GB at ~401k tokens. That is the
  same peak as today: a synchronous disk hit inserts its image into the RAM tier anyway.
  - A job that finds every slot busy is retried in queue order when one frees (`full`).
  - If it is admitted before that, it reads synchronously, as today (`sync_reads`).
- **Threads.** One thread per read, hashing on one core. Up to six readers beside decode take six of the 24 cores;
  the C6 decode guard in the bracket covers it.
- **Observability.**
  - `/metrics` `prefix_restore_async`: reads started / joined / landed / failed / consumed / unused / full,
    `sync_reads`, reader time, waits, in-flight readers and staging bytes (now, peak).
  - `requests[]`: `restore_disk_ms` (read + checksum of the admission's disk restore, either path) and
    `restore_wait_ms` (queue entry to landing).
  - Log: `prefix tier=disk tokens=N async read_ms=M`; with `WW_TIMING_RESTORES=1` the `kv_restore` event adds
    `target_async_read_ms`.
- **Modelled** (note §4 rank 1): six clients 1.31 s at n_disk 3, 1.50 s at n_disk 5 (control 2.6 / 3.4 s).

### 8.2 E2: text cache budget (`WW_AGENT_TEXT_CACHE_MIB`)

- `TextCache::BUDGET` (32 MiB) became `WW_AGENT_TEXT_CACHE_MIB` (1..=1024, default 32, read at each lookup and
  insert, so runtime-switchable). The 64-entry cap is unchanged.
- **The tokenization path, checked:**
  - `Prompt::encode` merges adjacent ordinary text and calls the tokenizer once per merged span. The essay prime is
    one span of ~1.4 MB (one user message).
  - The cache is keyed by the span's full text. A lookup compares lengths first, so a miss is cheap, and a hit
    returns the ids of the identical text.
  - Requests are prepared in parallel (`spawn_blocking`, one per request), so six concurrent preparations already
    use six cores. The cost is per request.
  - **Measured** (CPU, `tokenizers` 0.22.2 Python binding, same Rust core, the pack's `tokenizer.json`): 1.02 MB of
    English-like text encodes in 0.34 / 0.41 s (two runs), one thread. That scales to ~0.5 s at 1.4 MB, the measured
    `prepare_ms` (0.52–0.54 s).
  - The cost is the pre-tokenizer regex and the BPE merges, not SIMD-friendly hashing. There is no cheap
    identity-safe speedup inside one encode: `encode_fast` (no offsets, same ids) is only 2–5 % faster (§8.5).
    Splitting a span at proven pre-tokenizer boundaries and encoding the pieces in parallel would be the next lever;
    it needs a proof that the split never changes a pre-token. Not built.
  - So the cache is the lever: pass 1 inserts 18 spans of ~3 MB (6 primes + 12 wave texts), 32 MiB holds about ten,
    and the primes are evicted before pass 2. 128 MiB holds all 18 (test
    `a_128_mib_budget_keeps_the_six_primes_through_two_waves`).
- **Modelled:** −0.45 s on every arm (preparation 0.52 → ~0.05 s). Cost: up to +96 MiB host RAM.

### 8.3 Snapshot checksum (`WW_PREFIX_CHECKSUM`)

- **Format.** The file magic names the payload checksum:
  - `DS4KV004`: SHA-256 (every file written before this branch);
  - `DS4KV4B3`: BLAKE3;
  - `DS4KV4X3`: XXH3-128, as its canonical 16 bytes plus 16 zero bytes.

  Every kind has the same 72-byte header (magic, key, 32-byte digest), the same key and namespace (the namespace
  still hashes `DS4KV004`), and the same payload.
- **Reads** verify every file with the algorithm its magic names, under any setting. Verification is never skipped.
  Test `every_checksum_verifies_plain_and_pipelined_and_refuses_a_flipped_byte` covers each kind:
  - plain and pipelined reads both pass;
  - a flipped payload byte, a truncated file, or another algorithm's digest under the magic is refused.
- **Writes** use `WW_PREFIX_CHECKSUM`, read at each disk store.
  - **Default `xxh3`** (user decision 2026-12-13, on the in-memory table below). The cold-file runs confirm it end to
    end after session X; if XXH3 is not the best there, that is reported before the default changes again.
  - Runtime-switchable rather than boot-only: no state depends on it but the files written while it is in effect,
    and reads accept every kind, so there is no boot-only reason (CONTRIBUTING.md).
- **Live-KV swap images** (`src/swap.rs`): a spilled live image is hashed with the same `Checksum`
  (`checksum_now()` at the write). The algorithm and the digest stay in memory with the image: the anonymous file
  never outlives the process, so it carries no tag. A damaged image still fails closed (test
  `every_checksum_kind_guards_a_disk_image`).
- **Pipelined read** (the `WW_PREFIX_RESTORE_ASYNC` readers only; the synchronous path is unchanged): the payload is
  read in 64 MiB pieces on a scoped thread while the reader hashes the pieces already read (`read_hashed`). Same
  bytes, same digest.
- **Rollback.** An image older than this branch does not know `DS4KV4X3` or `DS4KV4B3`. It reads such a file as a
  wrong identity and discards it, so each costs one cold prefill instead of a restore (CHANGELOG, "Next image").
- **GPU hashing: parked.** Once a CPU hash hides behind the disk read, the read dominates, and moving the hash to the
  GPU would only add a copy.
- **Threat model.** The threat is corruption of our own files (truncation, partial write, bit rot), not an
  adversary. So a non-cryptographic 128-bit hash is an adequate guard, and the choice is about speed.
- **Algorithms:**
  - `xxh3` is XXH3-128 from `twox-hash`, which picks AVX2 or SSE2 at run time.
  - `xxhash-rust` chooses its path at compile time. The portable image is built without a target CPU, so it would
    run SSE2 there.
  - The digest field holds the canonical big-endian 16 bytes, then 16 zero bytes.
- **Micro-benchmark:** `benchmarks/micro/checksum` is a standalone crate with no engine code.
  - Payload: 722.8 MB, best of 3 runs.
  - Pinned to the cores outside the CPU-expert pools: 5, 11, 17, 23 and their SMT siblings.
  - Built twice: portable (the default image) and native (`-C target-cpu=znver5`, which adds gxhash).

**In memory** (2026-12-13, measured; ms for 722.8 MB, GB/s in brackets):

| Hash | Dispatch | Portable build | Native build (znver5) |
|---|---|---:|---:|
| SHA-256 (`sha2`), 1 thread | SHA-NI, run time | 320.8 (2.25) | 317.9 (2.27) |
| BLAKE3, 1 thread | AVX-512, run time | 76.3 (9.5) | 76.1 (9.5) |
| BLAKE3, rayon x4 / x8 | AVX-512, run time | 19.5 / 13.4 | 19.8 / 14.6 |
| XXH3-128 `twox-hash` (`xxh3`), 1 thread | AVX2, run time | **15.5 (46.7)** | 36.6 (19.7) |
| XXH3-128 `xxhash-rust`, 1 thread | compile time: SSE2 portable, AVX-512 native | 20.2 (35.7) | 17.5 (41.1) |
| CRC32C (32-bit, speed reference only) | SSE4.2, run time | 28.3 (25.5) | 29.1 (24.9) |
| gxhash-128, 1 thread | compile time (AES/AVX2 required) | does not build | 14.6 (49.6) |
| SHA-256, 12 chunks in parallel, x4 / x8 | SHA-NI | 80.1 / 69.0 | 80.3 / 67.1 |

- **SHA-256 is the cost.** At 320 ms it is ~0.32 s of today's 0.42–0.51 s disk restore (the rest is the read).
- **XXH3-128 on its portable run-time AVX2 path** (15.5 ms) is within 1 ms of the fastest native-only hash (gxhash,
  14.6 ms). For this path the native build adds nothing (15.5 vs 14.6 ms), so the portable image stays.
- **Open question (not blocking):** why does the native znver5 build make `twox-hash` XXH3 slower (36.6 ms against
  15.5 ms portable)? `xxhash-rust` gets slightly faster there.
- Cold-file end-to-end runs (sequential and pipelined read + hash): see the table below.

**Cold file, end to end** (2026-12-13, measured after session X).

- Setup:
  - one 722.8 MB file on the `/home` drive, where the prefix tier lives;
  - before each run the file is dropped from the page cache (`posix_fadvise(DONTNEED)` on that file only);
  - best of 2 runs, ms;
  - a warm page-cache read alone (zero-filled buffer + `read_exact`) takes 155–161 ms.
- The two read paths:
  - sequential: read the file, then hash it (today's synchronous path);
  - pipelined: hash each 64 MiB piece while the next is read (the asynchronous readers).

| Hash | Portable sequential | Portable pipelined | Native sequential | Native pipelined |
|---|---:|---:|---:|---:|
| none (read only) | 202.5 | 217.3 | 198.3 | 206.1 |
| SHA-256 | 525.6 | 339.6 | 522.5 | 367.6 |
| BLAKE3 (1 thread) | 260.0 | 220.3 | 272.4 | 218.6 |
| XXH3-128 `twox-hash` (`xxh3`) | 227.6 | **222.0** | 249.2 | 223.5 |
| XXH3-128 `xxhash-rust` | 233.0 | 218.7 | 217.3 | 215.7 |
| CRC32C (32-bit) | 238.7 | 220.6 | 234.4 | 229.6 |
| gxhash-128 | — | — | 225.7 | 218.2 |

**What the cold runs show:**

- **SHA-256 stays visible.** Sequential is 526 ms, today's disk restore (matching the measured 0.42–0.51 s). Even
  pipelined it is 340 ms, because the hash (2.25 GB/s) is slower than the read.
- **Every fast hash hides behind the read.** Pipelined, BLAKE3, both XXH3 builds, CRC32C and gxhash all land at
  216–230 ms, within the noise of the read alone (206–217 ms). Even sequential, XXH3 adds only ~25 ms.
- **The end-to-end confirmation holds.** `xxh3` (portable, run-time AVX2) is at the read floor: 222 ms pipelined
  against 526 ms for today's sequential SHA-256, −0.30 s per disk restore. No other algorithm is measurably better
  end to end, so the default stays `xxh3`.
- **The native build does not move the end-to-end number** (223.5 vs 222.0 ms), so the native build is not
  recommended for this path.
- **What remains is the read itself.** It is page faults and copying into a fresh 723 MB buffer (the warm read alone
  is 155–161 ms), not the drive.

### 8.4 E3: borrowing the idle live-tier budget (design only, not built)

- **Flag:** `WW_PREFIX_RAM_BORROW_MIB` (default 0 = off; a cap on the borrowed bytes). Not built: no flag is
  registered until the code exists.
- **Rule.**
  - Live free = `WW_SWAP_RAM_MIB` − live RAM in use (`SwapStore` `ram_bytes`).
  - Watermark = one live image at the maximum context (target snapshot + DSpark sidecar at `max_ctx`, ~1.8 GB at 1M
    tokens), so a suspend never has to wait for more than the borrowed bytes it frees.
  - Borrow = min(`WW_PREFIX_RAM_BORROW_MIB`, live free − watermark), never below 0.
  - Prefix RAM limit = `WW_PREFIX_RAM_MIB` + borrow, recomputed at every `remember`.
- **Only durable entries are borrowed.** An entry with a disk copy may sit in borrowed space; RAM-only entries
  (share points, own-output and tool-replay images) must fit in the base `WW_PREFIX_RAM_MIB`. Dropping a borrowed
  entry therefore never loses a snapshot.
- **Giving it back.** `Model::suspend` runs on the scheduler thread, as every prefix operation does. Before
  `SwapStore::put` it asks the prefix tier to return what the put needs: evict borrowed entries (LRU among the bytes
  above the base limit) until prefix RAM ≤ base + the new borrow. Freeing `Bytes` costs milliseconds; no locking
  across threads is needed. The borrowed total is published to the swap tier's accounting, so its own free-space
  test sees the borrowed bytes as used.
- **Worst case unchanged.** Prefix + live ≤ `WW_PREFIX_RAM_MIB` + `WW_SWAP_RAM_MIB` (6 + 48 GiB) at every moment.
  With six sessions and both tiers full the host keeps its ~1.3 GiB headroom; borrowing takes only budget the live
  tier is not using.
- **Cost.** In practice the borrowed GiB come out of the page cache while the live tier is idle (Engram rows live
  there): the plan's M arm (`WW_PREFIX_RAM_MIB=16384`) measures that pressure and the all-RAM ceiling before this is
  built. `/metrics` would add `prefix_tier.borrowed_bytes`.

### 8.5 Tests

- New CPU tests:
  - pool (`src/prefix_restore_tests.rs`): a ticket is not ready and its bytes can not be taken before the read lands;
    the slot bound (reads in flight + staged images, cancelled reads hold their slot, joins take none); a failed
    read lands as an error and unblocks its job; strict parsing;
  - tier: an asynchronous restore installs the synchronous restore's bytes; an injected failed read and an
    undecodable image fall back to the synchronous read (same bytes); a damaged file is discarded and the lookup
    misses, as without the flag; a RAM hit needs no read; both checksums verify and refuse a flipped byte;
  - scheduler (`src/api.rs`): with a fake slow reader, the job behind a reading job is admitted first, and the
    reading job only after its read landed, with its bytes (or its error) staged;
  - text cache sizing (`src/chat.rs`) and the four flags' runtime switch and reset (`src/runtime_flags/tests.rs`).
- Totals:
  - `cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: 742 passed, 0 failed, 122
    ignored (unit), plus 6 and 14 passed (integration);
  - the same after merging `origin/main` `b4834a92` (session X);
  - Python (`python3 -m unittest discover -s tests`): 351 tests OK, 5 skipped.
- **Tokenizer** (the engine test `tokenize_speed`, CPU, the pack's tokenizer, 1.21 MB of text, 350,000 ids):
  - `encode` 285–295 ms, `encode_fast` 279–280 ms, with the same ids. Dropping offsets saves ~2–5 %: not worth a
    change.
  - The cost is the pre-tokenizer and BPE, and the text cache is the lever (§8.2).

## 9. Session Y: measured (2026-12-13)

[Report](../../benchmarks/reports/session-y-20261213.md). Image `white-whale:7e6a429` (`origin/main` `7e6a4290`: this
branch + `review/tokenizer-fast-fixes`); six held cold boots, each with the essays' two passes, P3a, P3b and C6.

| Arm | Pass-2 last TTFT | From disk | Disk read + checksum | Preparation |
|---|---:|---:|---|---|
| C1 (sync, SHA-256, hf) | 2.46 s | 3 | 384–392 ms, serial | 490–594 ms |
| C2f (sync, SHA-256, fast) | 2.95 s | 5 | 381–442 ms, serial | 11–17 ms |
| A1 (async, XXH3, hf) | 1.64 s | 5 | 134–164 ms (2 of 5 synchronous) | 477–545 ms |
| **A2f (async, XXH3, fast) = production** | **0.82 s** | 4 | 149–167 ms, from queue time | 10–11 ms |
| T1 / T2 (async + 128 MiB text cache, hf) | 0.78 / 0.78 s | 5 / 5 | 161–183 ms, from queue time | 1–5 ms |

**Against the model (§4):**

- **E1 alone** with SHA-256 reads was modelled at 1.31–1.50 s. A1 measured 1.64 s with XXH3 reads, because two of
  its five disk restores fell back to the synchronous read: their RAM entries, present at queue time, were evicted by
  the async images before admission. A follow-up is in the ledger.
- **E1 + E2** were modelled at 0.85–1.1 s; measured 0.78 s (T) and 0.82 s (A2f).
- **The all-warm floor (P3b) is 0.69–0.71 s**, as modelled (0.65–0.75 s). The remaining 0.1 s is the serial tail
  steps plus the GPU installs (`target_gpu_install_ms` median 58 ms per context, 31–89 ms).

**Kill rules:**

- E1's: disk reads are not < 0.15 s on today's path (0.38–0.44 s), so E1 holds.
- E2's: P3b preparation is 1 ms, so preparation is tokenization.
- Rank 4 (pinned asynchronous install): at the threshold, a candidate for the last ~0.1 s.

**Decisions:**

- **`WW_PREFIX_RESTORE_ASYNC=1` and `WW_TOKENIZER=fast` are promoted.**
  - Identity: every essay, C6 (r82 digests), prime, C1 and `plan1` hash unchanged.
  - Decode guards: no loss.
- **`WW_AGENT_TEXT_CACHE_MIB` stays 32.** Over the fast tokenizer it saves ~10 ms per prompt.
- **E3 not built.** With 0.82 s against vLLM's 1.45 s it is no longer needed for this row. Measure the M arm first if
  it is reopened.


## 10. Built: O_DIRECT reads and queue-time pins (2026-12-13)

Branch `feature/restore-direct` (from `main` `3e03ef82`). **Built, measured on the CPU bench, not measured on the
GPU.** CPU only: cargo tests and a standalone disk micro-benchmark, no GPU, no container. Both levers are runtime
flags, default off. GPU arms:
[plan, "Round 3"](../../benchmarks/harness/plans/context-restore-bracket.md#round-3-o_direct-reads-and-queue-pins-featurerestore-direct-2026-12-13).

Inputs:

- the [PCIe / NVMe audit §7](pcie-nvme-bandwidth-audit-2026-12-13.md#7-measured-the-micro-benchmarks-2026-12-13-session-z)
  (session Z: buffered read 1.58 GB/s effective, `O_DIRECT` 14.3 GB/s, lever A ~50–90 ms per file; pinned install
  ring killed);
- [session Y](../../benchmarks/reports/session-y-20261213.md) open items: two RAM hits of A1 evicted before admission;
  GPU install ~58 ms per context.

### 10.1 `WW_PREFIX_RESTORE_DIRECT`, `WW_PREFIX_RESTORE_CHUNK_MIB`, `WW_PREFIX_RESTORE_HASH_THREADS`

Code: `src/prefix_direct_io.rs` (the read), `src/prefix_direct.rs` (flags, `/metrics`), `PrefixCache::read_target` /
`read_direct` (`src/prefix.rs`).

- **Which reads.** Every target snapshot read: the synchronous restore, the `WW_PREFIX_RESTORE_ASYNC` readers and the
  own-output parent fetch. DSpark sidecars (≤ 2 MiB) and the re-check before a discard stay buffered.
- **How.**
  - The whole file lands in one page-aligned anonymous mapping (zero pages until written, so no 0.7 GB memset;
    transparent huge pages advised).
  - `WW_PREFIX_RESTORE_HASH_THREADS` workers (default 4) `pread` pieces of `WW_PREFIX_RESTORE_CHUNK_MIB` (default 64)
    concurrently with `O_DIRECT`.
  - The reading thread checks the header once the first piece lands (magic, key), then runs the checksum the magic
    names over each piece in file order as soon as it and every piece before it have landed.
  - The restored `Bytes` are a slice of the mapping past the 72-byte header: the same length and content as the
    buffered `Vec`. A RAM-tier entry holds at most 4 KiB more than its length (the mapping is page-rounded).
- **Verification unchanged.** The same size check, header tag, key check and full digest compared with the header.
  A failure takes the same fallback as a buffered failure: the asynchronous reader's admission re-reads
  synchronously; the synchronous path discards a damaged file and goes on to the next shallower candidate.
- **The hash threads are read workers.** XXH3-128 and SHA-256 are sequential digests: a piece can only be hashed after
  the one before it. Session Z's 17.3 GB/s "chunked SHA-256 on 8 threads" hashes 16 MiB chunks independently, which is
  a different digest (a new file format). Not built: the brief keeps the format and its verification. So the workers
  raise the read queue depth, and the digest runs in order beside them.
  - XXH3 (46 GB/s in memory, §8.3) stays below the read time: the read is the bound.
  - SHA-256 (2.25 GB/s) is the bound: files written before 2026-12-13 restore in ~285 ms instead of ~456 ms.
- **Fallback.** A file system that refuses `O_DIRECT` (`EINVAL` at the open or the first read) is read buffered,
  with one log line per process (`prefix direct read: O_DIRECT unsupported here`) and `/metrics`
  `prefix_restore_direct.fallbacks`. tmpfs accepts `O_DIRECT` since Linux 6.6; the fallback is unit-tested by
  injection.
- **Coherence.** A file still dirty in the page cache (a persist thread just wrote it) is correct under `O_DIRECT`:
  the kernel writes the range back before a direct read.
- **Threads.** Up to `WW_PREFIX_RESTORE_READERS` reads at once, each with its workers: 6 x 4 = 24 short-lived threads,
  mostly blocked in I/O. The C6 decode guard in the bracket covers it.

**Micro-benchmark** (`benchmarks/micro/restore-direct`, 2026-12-13, measured;
[raw](../../benchmarks/results/agents/restore-direct-20261213/bench-run1.txt)):

- It compiles the engine's `src/prefix_direct_io.rs` and mirrors the two buffered paths of `src/prefix.rs`.
- Source: a real 721,087,448-byte snapshot of the production tier (SHA-256 file, ~401k tokens), copied as a
  SHA-256 and an XXH3 file into a scratch directory on `/home` (the tier's drive), removed afterwards.
- Cold: `posix_fadvise(DONTNEED)` on the file before every run (no root).
- 3 runs per row; ms per file (min / median / max). Production (`white-whale`) was serving; no bench container ran.

| Path | SHA-256 file | XXH3 file |
|---|---|---|
| Synchronous restore today (`read_exact` + digest) | 455.3 / 455.8 / 502.7 | 195.3 / 198.0 / 220.7 |
| Async reader today (64 MiB pipelined) | 332.8 / 335.2 / 336.3 | 188.2 / 197.2 / 199.0 |
| Direct, 64 MiB x 1 | 284.1 / 284.5 / 285.6 | 76.0 / 79.1 / 79.9 |
| Direct, 64 MiB x 2 | 282.7 / 285.4 / 287.6 | 51.9 / 52.5 / 54.3 |
| **Direct, 64 MiB x 4 (default)** | 291.2 / 292.9 / 294.2 | **53.4 / 53.5 / 54.2** |
| Direct, 64 MiB x 8 | 305.3 / 307.8 / 350.5 | 58.9 / 60.4 / 62.2 |
| Direct, 16 MiB x 4 | 325.7 / 326.1 / 326.6 | 51.7 / 51.9 / 52.4 |
| Direct, 16 MiB x 8 | 325.3 / 326.4 / 328.8 | 51.5 / 51.8 / 51.9 |

Six XXH3 files at once (six readers, wall time for all six, ms, min / median / max):

| Path | ms |
|---|---|
| Async readers today (64 MiB pipelined) | 486.1 / 495.3 / 502.8 |
| Direct, 64 MiB x 4 each | 332.6 / 334.5 / 335.1 |
| Direct, 64 MiB x 2 each | 330.6 / 331.8 / 335.3 |

**What it shows:**

- **XXH3 file: 197 → 53.5 ms per file (−144 ms, ×3.7).** That is 13.5 GB/s, at the drive's measured `O_DIRECT` rate
  (14.3 GB/s, session Z), inside lever A's predicted 50–90 ms.
- **Six at once: 495 → 335 ms.** 4.3 GB in 0.33 s is 13 GB/s: the drive is the bound, not the threads.
- **SHA-256 file: 335 → 285–293 ms.** The digest is the bound; more workers only add contention (x8 308 ms).
- **Workers:** 2 and 4 are equal for XXH3 (52.5 / 53.5 ms); 1 is 79 ms; 8 is slower. The default stays 4 (one
  sample; 2 is an equal choice).
- **Chunk:** 16 MiB is 1.6 ms faster than 64 MiB on XXH3 and 33 ms slower on SHA-256 (more lock hand-offs per
  hashed byte); 64 MiB stays the default.
- **Today's two buffered paths are equal on XXH3** (~197 ms): the cost is page faults and the page-cache copy, as
  §8.3 concluded ("What remains is the read itself").
- One bench run (three runs per row); a second run was skipped because a bench container started.

**Modelled for the essays' pass 2** (estimate, not measured): A2f's last three clients waited for about one read
(149–168 ms) plus a ~0.1 s tail step each. With ~55–90 ms reads (four concurrent disk restores share the drive at
~13 GB/s: ~0.22 s for all four, the first done sooner), the last TTFT should fall from 0.82 s towards the all-warm
floor (0.69–0.71 s): **~0.72–0.78 s**.

### 10.2 `WW_PREFIX_QUEUE_PIN`

Code: `QueuePins` / `QueuePin` (`src/prefix_restore.rs`), `PrefixCache::prefetch_with` / `queue_pin` / `pinned`
(`src/prefix.rs`), `RestoreHold::Pinned` (`src/api/scheduler.rs`), `Model::prefetch_restore` (`src/model.rs`).

- **When.** At queue time `prefetch_with` walks the admission's candidates deepest first, as for an asynchronous read.
  When the deepest present candidate is in RAM (or an asynchronous store in flight to it), the job pins that key and
  its DSpark sidecar key.
- **What a pin does.** `PrefixCache::pinned` covers the queue pins, so every eviction order (`oldest`, `burst`,
  `chain`, with or without `WW_PREFIX_PROTECT_LAST`) passes over a pinned entry: it is simply not a victim. When only
  pinned entries are left, a new durable entry stays out of RAM (its disk copy exists), as with the other pins.
- **Release.** The pin lives in the job's `RestoreHold` and drops after `start` at admission (the restore has read
  RAM by then), or with the job when it is cancelled or fails. Two jobs naming one key keep it until both are gone.
- **Bound.** One pin per queued job (target + sidecar). The queue pins hold at most 3/4 of the RAM tier
  (`pin_cap`); a pin beyond that is refused (`capped`) and the job proceeds unpinned, as without the flag.
- **Independent of `WW_PREFIX_RESTORE_ASYNC`.** With the flag off, `prefetch_restore` runs the walk for the pin only
  and starts no read.
- **Why it fixes A1.** In A1 two prompts' `last_prefix` were in RAM at queue time; the images of two earlier
  admissions' disk restores (inserted into RAM by `disk_hit`) evicted them before their admission, so each read the
  disk synchronously (~140 ms). Pinned, the victims are other entries.
- **Test at the production key block (64)**: `queue_pins_keep_queued_ram_hits_through_other_admissions`. Six prompts
  of 657 tokens, checkpoints at 640, an 8-entry RAM tier holding P2–P5 and four other entries, P0–P1 on disk only.
  The six are queued at once and admitted in FIFO order, under `chain` and `oldest`:
  - without the pin: staged, staged, **sync, sync**, RAM, RAM (A1's two synchronous fallbacks);
  - with the pin: staged, staged, RAM, RAM, RAM, RAM; every pin released after admission.
- **Cost.** A mutex-guarded set lookup per entry an eviction scan visits (tens of entries).
- **Observability:** `/metrics` `prefix_queue_pin` (`taken`, `released`, `capped`, `evictions_refused`, `held`,
  `peak_held`).

### 10.3 `WW_BOOT_DIRECT`: not built (reasoning only)

- **The lever** (audit lever E): read the cold plan and the hot set at boot with large `O_DIRECT` requests instead of
  faulting the checkpoint mapping (~204 GB at 2.8–3.1 GB/s, ~68 s).
- **What session Z says:** on one `/mnt/models` shard, buffered 8 MiB reads reach 7.5 GB/s and `O_DIRECT` 9.0 GB/s
  (one in flight; more in flight does not help).
- **So most of the gain is the large reads, not `O_DIRECT`** (estimates): 204 GB / 7.5 GB/s ≈ 27 s buffered, 204 GB /
  9.0 GB/s ≈ 23 s direct, against ~68 s today. `O_DIRECT` adds ~4 s and keeps the boot from pushing Engram rows out
  of the page cache.
- **Why not built here.** The boot loads live in `src/weights.rs` and the expert loaders (`src/moe*.rs`), outside this
  branch's files, and the packing step after each read must stay byte-identical. It is a separate branch with its
  own boot-time GPU check (load time, then the G-0 hashes).

### 10.4 Tests

- New CPU tests:
  - `a_direct_read_equals_the_buffered_read_and_refuses_what_it_refuses` (`src/prefix_restore_tests.rs`): every
    checksum kind, chunks of 1, 2 and 64 MiB on 1–16 workers, a payload that is not a multiple of 4 KiB; a flipped
    byte, a truncated file, a file shorter than the header and a wrong key are refused; the injected `EINVAL` answers
    "read buffered" and counts a fallback.
  - `queue_pins_keep_queued_ram_hits_through_other_admissions` (above).
  - `queue_pins_are_released_shared_and_capped`: release on drop, shared keys, the 3/4 cap, a new store evicts the
    one unpinned entry, the flag off pins nothing.
  - scheduler (`src/api.rs`) `a_queue_pin_is_held_until_admission_and_released_with_the_job`: a pinned job is
    runnable at once, still holds its pin when `start` restores, and no pin is left after the run (admitted or
    dropped with its client).
  - `direct_restore_and_queue_pin_flags_switch_at_runtime_and_reset` (`src/runtime_flags/tests.rs`) and the flags'
    values in the store's parse and encode tests.
- Totals (2026-12-13, this branch):
  - `cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: 769 passed, 0 failed, 122 ignored
    (unit), plus 6 and 14 passed (integration);
  - Python (`python3 -m unittest discover -s tests -p 'test_*.py'`): 371 tests OK, 5 skipped.

### 10.5 Review (2026-12-13)

MERGE-with-fixes: [review note](restore-direct-2026-12-13-review.md). Fixed on `review/restore-direct-fixes`: a queue
pin on a store still in flight counted 0 bytes against the cap (now its bound, after publishing ready stores), and a
direct-read worker panic could hang the read. Measured there: `O_DIRECT` also wins on page-cache-resident and
just-written files.

## 11. Session AB: round 3 measured, `O_DIRECT` reads killed (2026-12-13)

Record: [session AB](../../benchmarks/reports/session-ab-20261213.md) §5, image `white-whale:bccab1e8`, plan
[round 3](../../benchmarks/harness/plans/context-restore-bracket.md#round-3-o_direct-reads-and-queue-pins-featurerestore-direct-2026-12-13).
One sample per arm; the second samples were dropped after the first pair failed the kill rule.

| Arm | Pass-2 last TTFT (s) | Disk reads (ms) | Pass-2 wave max TTFT (s) | `sync_reads` |
|---|---:|---|---|---:|
| C (production) | 0.81 | 156–169 | 0.69, 0.71 | 1 |
| D (direct) | 0.83 | 221–12,232 | 13.02, 7.50 | 1 |
| Q (direct + queue pin) | 58.59 | 6,734–58,097 | 16.32, 0.75 | 0 |
| D, 2 hash threads | 47.59 | 732–47,132 | 1.04, 0.70 | 0 |

- Hashes, prompt tokens, C6 (r82 digests, +0.4 to +0.7 %) and every fallback / failure counter are as required.
- **`WW_PREFIX_RESTORE_DIRECT`: killed** (disk reads not below 0.10 s; TTFTs up to 72× worse). The §10.1 bench
  numbers do not reach the engine. Hypothesis (not traced): the reads are of snapshots written minutes earlier in
  the same boot, beside decode, new stores and the CPU-expert pools; `O_DIRECT` skips the page-cache copy the
  buffered path reads and waits for writeback of any dirty range. Reopen only with direct reads limited to files
  that are not resident (`mincore` / the tier's own store record).
- **`WW_PREFIX_QUEUE_PIN`: exercised, not judged.** C and D each had one synchronous fallback, Q none
  (`evictions_refused` 4, `held` 0 at the end), but Q's TTFT is the direct reads'. Reopen as its own arm on the
  control boot.

## 12. Session AC: the queue pin alone, promoted (2026-12-13)

[Report](../../benchmarks/reports/session-ac-20261213.md), image `white-whale:a6c6072`. Round 3's "pin exercised"
row, on the control path (no direct reads), two pairs of held cold boots:

| Arm | Pass-2 last TTFT (s) | Synchronous fallbacks (pass 1 / pass 2 / end) | Pin taken / evictions refused | C6 tok/s |
|---|---:|---|---|---:|
| C1 | 0.81 | 1 / 1 / 1 | – | 563.9 |
| P1 (`WW_PREFIX_QUEUE_PIN=1`) | 0.77 | 0 / 0 / 0 | 39 / 3 | 564.8 |
| C2 | 0.81 | 0 / 0 / 0 | – | 562.8 |
| P2 | 0.83 | 0 / 0 / 0 | 39 / 2 | 563.0 |

- The control's fallback (139.6 ms) came in pass 1, a wave restore; it occurs on some boots only (C2 had none).
- Pass 2 does not move (mean 0.80 against 0.81 s); hashes = pass 1, prompt tokens equal, C6 = r82 digests.
- Promoted on the net-benefit rule: it removes the fallback when there is one and is flat elsewhere.

