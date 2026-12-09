<!-- status: promoted
conclusion: Split argmax over per-half candidates (`WW_SPLIT_ARGMAX`); not promoted in r73, live since r75 with the batched follow-up.
link: ../../benchmarks/reports/r73-host-upload-argmax-20261207.md
-->
# Split argmax: select the target token from per-half candidates (`WW_SPLIT_ARGMAX`, 2026-12-07)

> **Follow-up (branch `experiment/r73-followups`, 2026-12-07): batched selection, §10.** All split sessions of a head pass now select in one call (one peer launch, one copy, one merge, one id read-back per step); not yet measured.
>
> **Result (r73, 2026-12-07): exact, not promoted.** Identity and poison (544,333 / 0) clean, `fallback_sampled` 0. Head wire and `interleave` gone, tail both-idle 50 → 17 µs (C1); C1 step flat (23.03); at C6 the per-session selection round trips (doubt 2) add +0.30 ms step-tail host and +0.11 ms `cudaEventSynchronize` to the traced path. Batch the per-session peer reductions before re-measuring. [Report](../../benchmarks/reports/r73-host-upload-argmax-20261207.md)

CPU-only implementation. No GPU, container or harness was touched. Branch `experiment/split-argmax` from `main` `fae6d6b` + `docs/c1-next-levers` (lever 5 / L3 of [C1 next levers](c1-next-levers-2026-12-06.md), question 2). Default off; with the flag unset every call takes today's code path.

## 1. What it removes

The step tail at C1 (`nsys_c1_next.py tail`, GX1C-c1, [§2.1](c1-next-levers-2026-12-06.md)) has, in T1 "head + sampling":

- head `mx_project` 238 µs on the peer and 230 µs on the owner: the 129,280-row vocabulary head is tensor-parallel, owner ids [0, 64,640), peer ids [64,640, 129,280);
- then **the logits P2P, 2.33–2.59 MB, 41–46 µs, with both GPUs idle** (10.9 MB, 193 µs at C6);
- then `interleave` 2.0 µs, `score_parts` 4.3 µs, `finish_parts` 1.6 µs and the 36 B read-back.

The head runs through `ds_tp_project` (`native/parallel_dense.cu:451`) on the copy + event path, not hop fusion: it is outside the fused class (`TP_MAX_HALF_ROWS` 16,384 < 64,640, `src/hop.rs:73`; it counts as `hop_fusion_tp_other_shapes`, the "tail wires" of [R4-9 §1](r4-9-hop-fusion-2026-12-06.md) H8).

With `WW_SPLIT_ARGMAX=1` the two halves stay where they were computed. Each GPU reduces its half to 253 `(value, id)` winners per row (one per 256 columns); only the peer's winners cross the link (2,024 B per row: 18 KB at C1's 9 rows instead of 2.3 MB); the owner merges both lists.

## 2. Today's rule, exactly (`main`)

- `best` (`native/sample.cu:9–12`):
  `if (a.id < 0 || b.id < 0) return {0.f,-1}; return b.value > a.value || (b.value == a.value && b.id < a.id) ? b : a;`
- Candidate per column (`score_parts`, `native/sample.cu:39–47`): the fp32 logit `s` as stored by the head (no rounding in the selection; the head's own output rounding, BF16 for mode 7 via `round_output`, happens inside `head_gemv` before the store and is the same on both paths), `id = i` if `isfinite(s)`, else `-1`. Columns past the row end and empty warps carry the identity `{-INFINITY, INT_MAX}` (`:37`, `:26`).
- Reductions: `warp_best` (shuffle tree), `block_best` (8 warps), `finish_parts` over the per-block winners (`:51`), all with `best`.
- **So:** fp32 compare (`>` and `==` on the stored fp32 values; +0 == −0), **ties go to the smallest id (first index of the maximum)**, and **any non-finite logit in a row (NaN, +inf or −inf) makes the row's id −1**, which `ids_from_host` (`src/confidence.rs:223`) rejects as an error. The Rust entry is `Runtime::sample` (`src/runtime.rs:2276` on `main`): `ds4_argmax` for temperature 0, else `ds4_sample`.
- Sampling (`ds4_sample`) is a Gumbel-max per column: `s/T − log(−log u)` (T ≥ 1) or `s − T·log(−log u)` (T < 1), `u` from Philox keyed on `(column id, row within the call)` and the per-request seed (`:41–45`), then the same `best` reduction. No softmax, top-p, top-k or penalties exist anywhere in the engine.

## 3. Why any partition gives the same winner (tie-break proof)

Let a row's candidates be `c_i = (v_i, i)` with `v_i` finite, or `c_i = ⊥ = (0, −1)` if not.

1. On finite candidates, `best` returns the maximum of the strict total order `(v, i) ≻ (v', i') ⇔ v > v' ∨ (v = v' ∧ i < i')`. Ids are distinct within a row, so two different candidates are always comparable and never equal: `best` is the max of a total order, hence **commutative and associative**.
2. The identity `e = (−∞, INT_MAX)` loses to every finite candidate (`v > −∞`) and `best(e, e) = e`.
3. `⊥` is absorbing: `best(⊥, x) = best(x, ⊥) = ⊥` for all x, and `best` of anything else never produces `⊥`.

So for any bracketing and any partition of the candidates into blocks, warps, halves and parts, the reduction equals `⊥` if some `c_i = ⊥`, otherwise the ≻-maximum, i.e. **the smallest id among the maximal values**. This is a function of the multiset alone. The split path reduces the owner's columns with `score_parts` on global ids `0 + i`, the peer's with ids `64,640 + i` (`native/sample.cu:41–59`), and `finish_split` combines the two half winners with `best` (`:113–134`): the same function of the same multiset. Sampled rows compute the same `s` per column: the same kernel (`score_parts` now takes `cols, stride, offset`; the full call passes `vocab, vocab, 0`), the same Philox key (the global id and the row within the session's call), the same seed and temperature, so the same float operations on the same inputs.

The CPU model (`src/split_argmax.rs`, `mod model`) implements `best`, the shuffle tree with the lanes ≥ 32 reading themselves, `block_best`, `score_parts`, `finish_parts` and `finish_split`, and checks them against the specification "first index of the maximum, −1 if any non-finite".

## 4. Mechanism

### 4.1 Head (`Runtime::head_logits`, `src/runtime.rs:2386`)

`batch.rs` now calls `head_logits` at its three head sites (`src/batch.rs:484`, `:710`, `:1061`). With the flag on, a resident decode call on the tensor-parallel head (`head_split`, `:2397`: matrix uploaded, peer weight present, no full-weight copy (`WW_DECODE_FULL_DENSE`), mode 3/7, not a prompt chunk, not inside a decode-graph recording or cursor, 1–512 rows) runs `ParallelDense::project_split` → `ds_tp_project_split` (`native/parallel_dense.cu:129`, the head-parallel prefill function):

- the same input copy to the peer on the peer's transfer stream after the owner's `owner.done`;
- the same `ds_project(ctx, w, x, out, half, cols, batch, 1, mode, round_output, prefill, mx_tiles, rows)` on both sides, with the `prefill` flag (`!verification`) and `mx_tiles` (`dense_tiles`) that `linear_dev` computes;
- outputs into an owner buffer (`buffer`, arena-eligible) and a peer buffer (`buffer_on(peer)`, pooled);
- the owner's legacy stream waits the peer's `peer.done` (`:163`), as `ds_tp_project`'s `output_ready` did; this joins the peer's reads of `x` and of the shared `peer_input` staging.

No return copy and no `interleave`. Everything else (the first call, which uploads the weight; prompt chunks; ineligible shapes) takes `linear_dev` unchanged and counts `split_argmax_full_heads`.

`Target.logits` is now `Option<Logits>` (`src/model.rs:32`); `Logits` (`src/runtime.rs:255`) is `Full(Dev)` or `Split { halves: Rc<SplitHalves>, row, rows }`. A session's share is a row range of the shared halves (`slice_logits`, `:2449`; the full form keeps today's `slice` copy).

### 4.2 Selection (`Runtime::sample_logits`, `src/runtime.rs:2465` → `ds4_split_select`, `native/sample.cu:184`)

Per session, from `Session::scores` (`src/model.rs:457`):

| Stream | Work |
|---|---|
| owner legacy | record `start` |
| peer legacy | wait `start`; `score_parts` over its half (ids + 64,640) → persistent `peer_parts`; record `peer_done` |
| owner `copy` (non-blocking, created once) | wait `peer_done`; `cudaMemcpyPeerAsync` `peer_parts` → persistent `landing` (rows × 2,024 B); record `landed` |
| owner legacy | `score_parts` over its half → persistent `home_parts`; wait `landed`; `finish_split` → `ids` |

Then today's `token_ids` read-back. No new host sync: the only blocking call is the existing id read-back.

- **Write-after-read on the persistent buffers.** `start` is recorded on the owner's legacy stream after the previous call's `finish_split`, which waited the previous `landed`. So the peer's rewrite of `peer_parts` follows the previous copy, and this call's copy (after `peer_done`, after `start`) follows the previous merge's reads of `landing`. `home_parts` is owner-legacy only.
- **Buffers.** `ds4_split_new` (`:159`) allocates `home_parts` and `landing` on the owner and `peer_parts` on the peer with plain `cudaMalloc`, 512 rows × 253 × 8 B = 1.04 MB each, once per owner (`split_state`, `src/runtime.rs:2514`, reserved in the expert cache first). Never pooled, grown or freed while serving; freed in `Runtime` teardown.
- **Errors** drain both devices before returning (as `ds_tp_project`).

### 4.3 Sampled rows: the decision

`ds4_sample` needs no full distribution (Gumbel-max per column, §2), so **`WW_SPLIT_ARGMAX=1` splits greedy and sampled rows alike**. Since sampled serving outputs use a per-request entropy seed (`StdRng::from_entropy`, `src/model.rs:1028`), their identity cannot be checked by output hashes in a bracket; it is checked by the GPU test (§6) at three temperatures and seeds.

As a conservative alternative, `WW_SPLIT_ARGMAX=greedy` splits only greedy rows: a sampled session's selection gathers the full rows first (`ds4_split_gather`, `native/sample.cu:237`: the peer half copied by the peer's legacy stream, the stream that owns it, into a pooled owner landing after `start`; the owner waits and interleaves; bytes identical to `ds_tp_project`'s), then runs `sample` unchanged, counted in `split_argmax_fallback_sampled`. The decision is per session and per step (`split_argmax::path`), on the session's temperature. API clients that omit `temperature` get 1.0 (`src/api.rs:198`), so production traffic is largely sampled: `=1` is the mode that removes the wire for it; the benchmark tools all send `temperature: 0`.

### 4.4 The drafter head: not split

The drafter calls the same `head.weight` through `linear_dev` (`src/draft.rs:158`) and keeps the copy-back. Its consumer is not a per-column argmax: `markov_parts` (`native/sample.cu`, "rank-256 Markov bias") selects, for each of the k positions in sequence, `argmax_id(base[id] + emb[source] · head[id])` where `source` is the previous position's winner. Splitting it would need the 2 × 66 MB Markov tables on both GPUs and one cross-GPU candidate exchange **per position** (k = 9 dependent round trips of two event hops each), which costs more than the one 52 µs copy it would remove. The confidence and batched-select paths read the same full logits. So the drafter's 2.3 MB copy stays (C1 −0.05 ms of the lever's upper estimate is not claimed).

### 4.5 Flag, counters, boot line

- `WW_SPLIT_ARGMAX` = unset / empty / `0` (off), `1`, `greedy`; anything else is a startup error (`split_argmax::configured`, called in `Runtime::open`, `src/runtime.rs:1403`).
- Boot line: `split argmax: on (…)` / `split argmax: greedy (…)`.
- `/metrics` (flattened, only with the flag on, `src/api.rs:510`): `split_argmax_steps` (head passes kept split), `split_argmax_full_heads` (head passes gathered with the flag on: first call, prompt chunks), `split_argmax_selects` (per-session split selections), `split_argmax_fallback_sampled` (per-session gathers in `greedy` mode).
- Arena v2 allow-list: `("WW_SPLIT_ARGMAX", Audited::SplitArgmax, …)` (`src/decode_arena_v2.rs:189`), values `""`, `0`, `1`, `greedy`. Audit: the owner half is an owner arena-eligible buffer written by the owner's projection and read by the owner's `score_parts` / `split_interleave`, all on the owner's legacy stream; `x` is read by the peer's input copy and joined by `peer.done` before `ds_tp_project_split` returns (as today); the peer half is pooled on the peer (`buffer_on`), the candidate buffers are persistent, the fallback landing is pooled (`pooled_buffer`). No arena slice is read or written by the peer or a copy stream after the issuing call returns.
- `benchmarks/harness/gen_override.py` EXTRA has the bare key; `override.yml` regenerated by the script. `docs/engine.md` row.

### 4.6 Compatibility with hop fusion

The head return could later become an R4-9 stage (3b, "head return", 12.4 MiB landing). This change makes that unnecessary for the target head: the remaining exchange is ≤ 1 MB per call and a copy + event is enough. If the selection exchange is ever fused, the candidates (`Winner` = 8 B, ≤ 512 × 253 per call) fit a small landing; the producer would be the peer's `score_parts` and the poller would sit before `finish_split`.

## 5. Expected effect

- **C1:** T1 loses the 41–46 µs wire and the 2 µs `interleave`, and gains a cross-GPU event pair (`start` → peer, `peer_done` → copy → `landed`) of ~5–10 µs plus a ~2 µs 18 KB copy; the peer's `score_parts` (half width) overlaps the owner's. Expected **−0.03 to −0.04 ms per step**.
- **C6:** the 193 µs wire goes; each of the ~6 per-session selections pays the event pair (~6 × 5–10 µs) instead. Expected **−0.10 to −0.19 ms per step** (less than the lever's −0.19 because the selections stay per session; see doubt 2).

## 6. Tests

**CPU** (`CUDA_VISIBLE_DEVICES= cargo test --release --locked --features recipe-prefill,flashinfer-prefill`): **265 passed, 0 failed, 76 ignored** (+ 10 passed / 1 ignored in the second test binary). New:

- `split_argmax::tests::parse_accepts_off_on_and_greedy_only`;
- `…::path_is_decided_per_session_by_temperature`;
- `…::best_is_an_order_on_finite_scores_with_an_absorbing_invalid_id` (ties both orders, ±0, identity, absorption, associativity/commutativity on 20,000 random triples with many ties);
- `…::split_merge_equals_the_full_argmax_on_random_rows` (48 rows at the production half width 64,640 and odd widths: 1–6 bf16 levels, cross-half maximum ties, signed zeros, NaN / ±inf, values tying only after BF16 rounding; split merge = modelled `ds4_argmax` = specification);
- `…::split_merge_is_partition_invariant_on_small_rows` (400 rows × 4 split points);
- `…::wrong_tie_break_merge_differs_on_cross_half_ties` (negative control);
- the arena allow-list test covers `WW_SPLIT_ARGMAX` (`2`, `yes`, `sampled`, `Greedy` refuse v2; `""`, `0`, `1`, `greedy` keep it).

**Mock CUDA** (`env -u SHELLOPTS bash tests/run_moe_pressure.sh <target>/out/libds4.a`): all cases pass, including the new `split-argmax` case (`tests/moe_pressure.cu`, `split_argmax_ordering`): for temperature 0 and 0.7 the peer's kernel is on the peer's legacy stream after the owner's `start`; exactly one P2P copy, issued by the owner on a non-legacy stream after the peer's kernel; the merge on the owner's legacy stream after the copy; the capacity refusal issues nothing; the gather copies on the peer's legacy stream after `start` and the interleave follows; an injected record failure drains both GPUs. A deliberately inverted assertion in the new case aborted the harness (negative control).

**GPU, ignored** `runtime::tests::cuda_split_argmax_matches_full` (no server, no pack):

```bash
cd /tmp/ds4-split-argmax
CARGO_TARGET_DIR=/tmp/ds4-split-argmax-target CUDA_HOME=/usr/local/cuda \
WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff CUDA_DEVICE_ORDER=PCI_BUS_ID \
CUDA_VISIBLE_DEVICES=1,2 WW_TEST_DEVICE=1 WW_TEST_PEER=0 \
cargo test --release --locked --features recipe-prefill,flashinfer-prefill cuda_split_argmax_matches_full -- --ignored --nocapture
```

At 1, 9 and 54 rows of 129,280 columns (rows with cross-half and in-half maximum ties, signed zeros, a NaN, BF16-rounding ties): `ds4_argmax` equals the specification; `ds4_split_select` greedy equals `ds4_argmax`; sampled at (T, seed) = (0.7, 12345), (1.0, 99), (1.5, 0xdeadbeefcafe) equals `ds4_sample`; the fallback gather returns the full rows bit for bit. **Negative control:** with `wrong_tie=1` (larger id on equal half winners) every forced cross-half tie row must differ, and the set of differing rows must equal the one the host model of the wrong merge predicts (`model::split_with(.., wrong_tie)`; the random-level rows also tie across the halves, so they differ too).

## 7. A/B plan (2-sample cap)

r71 protocol, one session at 600 W, fresh prefix tier, every boot `WW_STEP_TIMING=1 WW_MOE_STATS=0`, the worktree's `production.env` (r71). Image built from this branch; with the flag unset it runs today's path, so C is production on the candidate image.

1. **Identity test** above (GPUs 1, 2), before any boot.
2. **Poison boot** `PS`: `WW_SPLIT_ARGMAX=1 WW_DECODE_ARENA_POISON=1`, cold 404k prime + one C6 wave. Gate: no `POISON CHECK FAILED`, survivors / foreign-thread 0, hashes 6/6 and 12/12.
3. **Bracket C / X / C** (one boot each, in this order; the second control is the C–C spread):
   - C = production r71; X = `WW_SPLIT_ARGMAX=1`;
   - per boot: prime (cold six-client 404k); C6 404k `tools/long_decode.py --clients 6 --output 768 --rounds 2` (2 measured waves); C1 404k `--clients 1 --rounds 2` (2 waves); 25k `tools/edit_scaling.py --clients 6 --waves 2 --vary 7` (1 wave).
   - Driver: r71's `session.sh` / `check.py` with `C="WT=/tmp/ds4-split-argmax,WW_IMAGE=<img>,WW_STEP_TIMING=1"` and arms `"C:abx,$C,$K"`, `"X:abx,$C,WW_SPLIT_ARGMAX=1,$K"`, `"C2:abx,$C,$K"`.
4. **nsys light gate** (one C1-only and one C6 capture of X, `WW_NVTX=1`), `nsys_c1_next.py tail` and `nsys_idle_ledger.py --pairs` against GX1C-c1 / GX1-c6.

**Gates:**

- **sha256 identity:** prime / C6 / C1 / 25k output hashes identical in C, X and C2 (all tools send `temperature: 0`); sampled identity rests on the GPU test.
- Boot line present in X; `/metrics` `split_argmax_steps` > 0 and equal to the decode head passes after warm-up; `split_argmax_fallback_sampled` 0; `split_argmax_full_heads` only from prompt chunks / the first call.
- Poison clean; no Xid, core or fatal line; fills ≤ 1.05×.
- **nsys: the head return wire is gone** — in T1 no `Memcpy PtoP` of ≥ 2 MB (C1) / ≥ 10 MB (C6) after the head `mx_project`, no `interleave` after it; instead one PtoP of rows × 2,024 B per session selection on the owner's split copy stream, a `score_parts` on each GPU and `finish_split` on the owner; T1 both-idle 56 µs → ≤ 20 µs at C1.
- **Speed:** C1 step −0.03 ms or better beyond the C–C2 spread (r71 spread 0.01 ms); C6 `forward_ms` + `finish_ms` flat or better (quote the ±8 % wave band for C6 tok/s); 25k flat.

**Promotion:** keep-gains rule (keep if it gains somewhere and is flat elsewhere). If the sampled-path question is open after the identity test, promote `greedy` instead of `1`. Then the usual flow (not part of this branch): `production.env`, `gen_override.py` (EXTRA → production key), `override.yml`, the profile, `engine.md`, the `~/llm` template and `sync` ×2.

## 8. REVIEW-CHECKLIST (self-audit)

- [x] Default path unchanged in behaviour: with the flag off `head_logits` is `linear_dev` (`src/runtime.rs:2386–2395`), `sample_logits` on `Full` is `sample`, `slice_logits` on `Full` is the old `slice`. The one shared change is `score_parts`' signature (`cols, stride, offset`); the full calls pass `(cols, cols, 0)` (`native/sample.cu:69`, `:78`), so every index, Philox key and score is the same value as before.
- [x] Same logits bits: `ds_tp_project_split` issues the same input copy and the same `ds_project` arguments as `ds_tp_project` (`native/parallel_dense.cu:129–170` vs `:451–516`); `prefill`/`mx_tiles` from `dense_tiles` as `linear_dev`; mode 3/7 never takes the BF16 wire (`packed` needs mode 4).
- [x] Same compare: fp32 `best`, global ids, finite check, identity unchanged; `finish_split` combines two `block_best` results with `best` (`native/sample.cu:113–134`).
- [x] Sources final before the reads: the peer half is written and read on the peer's legacy stream; the owner half on the owner's; the candidates' copy waits `peer_done` (after the peer's `score_parts`), the merge waits `landed`.
- [x] Write-after-read on persistent buffers ordered by `start` (§4.2); mock test checks the peer kernel follows `start`.
- [x] No copy on a legacy stream in the select path; the gather's copy is on the peer's legacy stream (the source's owner), deliberately, so the pooled peer half's free stays ordered behind it.
- [x] No new host sync; the existing id read-back is the only blocking call.
- [x] Persistent buffers are plain `cudaMalloc` (not pooled, not arena), created once per owner, reserved in the expert cache, freed in `Runtime` teardown after a stream sync.
- [x] Arena v2 audit entry and test; peer-side and copy-written buffers pooled.
- [x] Refusals: prompt chunks, captures / graph cursors, full-weight decode, > 512 rows, first call → gathered path, counted (`split_argmax_full_heads`).
- [x] Error drains both devices (`native/sample.cu`, `ds4_split_select` / `ds4_split_gather`); mock test injects a record failure.
- [x] Flag parse rejects unknown values at boot; boot line; `/metrics` fields only with the flag on.
- [x] Flag in `gen_override.py` EXTRA, `override.yml` regenerated by the script; `docs/engine.md` row.
- [x] `git diff --cached | grep -n 'sk-'`: no secrets.

## 9. Doubts

1. **`hop_fusion_tp_other_shapes`** no longer counts the target head with the flag on (the split path does not call `project`). Only a metrics difference; the drafter head still counts.
2. **Per-session selections at C6** (resolved by §10). Each session's `sample_logits` is its own event round trip (`start` → peer → copy → owner), sequential because each ends in today's synchronous read-back. Batching all sessions' peer reductions into one launch right after the head would need the per-session temperatures and seeds at head time (they live in `Session`); not done. If C6 shows the event pairs eating the gain, that is the follow-up.
3. **`start` couples the peer's reduction to the owner's legacy stream.** In practice the owner has already waited `peer.done` in `ds_tp_project_split`, so `start` completes when both head halves are done. A double-buffered candidate set would let the peer start without it; not worth the state now.
4. **Sampled identity** is proven only by the GPU test (three (T, seed) pairs, three row counts) and the shared-kernel argument; serving outputs at T > 0 are not reproducible across boots (entropy seeds). `greedy` is the fallback mode if anything about it is in doubt.
5. **The first call of a process** (weight upload) and every prompt-chunk head take the gathered path; the first token after a prompt is therefore selected as today. Intended.
6. **The drafter head copy** (2.3 MB, 52 µs at C1) stays (§4.4).
7. **Sampled identity assumes both GPUs run the same `score_parts<true>` SASS** (same compute capability; `logf` and the Philox draw are then bit-identical on owner and peer). True for the two RTX PRO 6000; a mixed-architecture pair would need the identity test again (review 2026-12-06).

## 10. Batched selection (r73 follow-up, branch `experiment/r73-followups`)

r73 measured the per-session form at C6: the head wire was gone, but each of the ~6 selections ran its own `start` → peer `score_parts` → candidate copy → `landed` → owner merge → synchronous id read-back, interleaved with that session's drafter `observe`, so each read-back also waited on the previous session's observe work. Batching removes the per-session round trips; the selection rule is unchanged.

### 10.1 Mechanism

- **Native** (`native/sample.cu`). `score_block<Sample>` (`:42`) is the body of the old `score_parts` (one block's 256 columns of one row, `row` = the Gumbel key's row). `score_parts` (`:66`) now calls it with `blockIdx.y`. The SASS of `score_parts<true/false>` has the same FP instructions (identical multiset, constants and rounding modes; only register and address code differ), so `ds4_argmax` / `ds4_sample` compute the same values. `score_rows` (`:213`) scores every row of several sessions in one launch. `SplitRows` (`:202`) is passed as a kernel parameter: up to 64 sessions × (first compact row, source row, temperature, seed), 1.3 KB, so there is no upload. Each block finds its session (block-uniform), then runs `score_block<true>` with that session's temperature, seed and row-within-session, or `score_block<false>` for temperature 0. The greedy/sampled choice is made per session, not per call.
- **`ds4_split_select_batch`** (`:235`) issues, for all sessions: `start` → ONE peer `score_rows` → `peer_done` → ONE `cudaMemcpyPeerAsync` of all rows' candidates on the copy stream → ONE `landed` → ONE owner `score_rows` → wait `landed` → ONE `finish_split` over all compact rows. The events, streams, persistent buffers and the write-after-read argument (§4.2) are unchanged. Validation (sessions 1–64, rows > 0, summed rows ≤ capacity, source row ≥ 0) runs before anything is issued. `ds4_split_select` (`:284`) is now the one-session call of the same function.
- **Rust.** `Runtime::select_split_batch` (`src/runtime.rs:2592`) checks that every member is a `Path::Split` session on the same `SplitHalves` (`Rc::ptr_eq`) on this device. It calls the native function once and reads all ids back with today's synchronous D2H (`to_host`). It then applies `ids_from_host` per session, so a non-finite row fails only its own session, as before.
- **Decode step.** `Model::preselect_split` (`src/model.rs:1727`, called at `:1689` before the per-session finish loop) groups the step's split sessions by head pass (`split_argmax::batch_groups`, `src/split_argmax.rs:98`; ≤ 64 sessions and ≤ 512 rows per call, otherwise a further call). For each session it draws the seed once, in session order, as `Session::scores` would. It stores the ids as `Logits::Selected` (`src/runtime.rs:277`), and `Session::scores` then draws no seed (`src/model.rs:459`). The following are not batched and keep the per-session path unchanged: full logits, `greedy`'s sampled gather, and sessions of different homes.
- **Counters.** `/metrics` gains `split_argmax_batches` (selection calls). `split_argmax_selects` still counts sessions.

### 10.2 Host syncs

The batched path's only blocking call is the id read-back: one synchronous `cudaMemcpy` D2H of 4 × rows bytes per step, against one per session before and one per session in the control's `sample`. It adds no `cudaEventSynchronize`, and the events are device-side only.

The r73 "+0.11 ms `cudaEventSynchronize` before the step" (GXC-c6) does not come from the selection. The selection path never calls `cudaEventSynchronize`; its read-back is a `cudaMemcpy`. The time came from GXC-c6's capture:
- The capture's first step has NVTX ranges for only 26 of its 40 layers. The NVTX trace starts 20 ms after that step's `gather_embed`; GC-c6 starts 24 ms before.
- That step's 14 unranged MoE route read-back waits (`cudaEventSynchronize` → `build_decode_descriptors_fast`, ~0.8–1 ms each) were therefore charged as "b4 host sync cudaEventSynchronize (no range)" at layer −1.
- Pre-step syncs outside any range followed by the expert pass come to 0.100 + 0.019 ms per step in GXC-c6 against none in GC-c6, i.e. ~11 ms over 91 steps.

The step-tail host rise (+0.30 ms) is real. In the r73 tail the per-session selection API calls and read-backs alternate with each session's drafter `observe`.

### 10.3 Tests

- **CPU.** `batched_selection_equals_per_session_on_multi_session_row_ranges` (`src/split_argmax.rs:479`) covers 60 cases of 1–7 sessions over disjoint row ranges in shuffled order, with gaps, ties, signed zeros and NaN:
  - the batched merge equals the per-session split and the specification row by row;
  - the kernel's session lookup (`model::session_of`) maps every compact row to its own session and row-within-session, i.e. the per-session Gumbel key.

  `batch_groups_keep_order_and_split_only_at_the_bounds` checks the grouping. The merge-rule, partition-invariance and negative-control tests are unchanged.
- **Mock** (`tests/moe_pressure.cu`, `split-argmax`). For 1, 3 and 6 sessions with mixed temperatures, each call issues exactly one peer kernel (peer legacy stream, after `start`), exactly one P2P copy (owner copy stream, after the peer kernel), one owner kernel and one merge (owner legacy, the merge after the copy), with 3 records and 3 waits. Over-capacity, empty, oversized, zero-row and negative-source tables issue nothing. Negative control: asserting 4 kernels aborts the harness.
- **GPU** (ignored `cuda_split_argmax_matches_full`, same command as §6). At 1, 9 and 54 rows, with 1, 3 and 6 sessions in reversed order with a gap and temperatures 0 / 0.7 / 1.0 / 1.5 / 0 / 0.3 with per-session seeds:
  - every session's ids must equal `ds4_argmax` / `ds4_sample` over its own full rows;
  - negative control: rotating the seeds across sessions must change the ids.

### 10.4 A/B (GPU owner; r71 protocol, 2-sample cap)

Identity test first (GPUs 1, 2, `WW_TEST_DEVICE=1 WW_TEST_PEER=0`). Then bracket **C / X / C** with C = production r73 and X = `WW_SPLIT_ARGMAX=1`, plus the poison boot `PS` as in §7.

Gates:
- `rows[*].sha256` identical in every arm and workload;
- C6 `forward_ms` not worse than the controls;
- nsys (C6 and C1 captures, `nsys_idle_ledger.py --pairs`): host on the path in the step tail (`b5` / layer 40) ≤ the control, and 1 `score_rows` per GPU, 1 candidate PtoP and 1 `finish_split` per step at C6 (was 5.8);
- `split_argmax_batches` = `split_argmax_steps` after warm-up.

Check that every capture's first step has all 40 layers' NVTX ranges (§10.2) before reading the host rows.

