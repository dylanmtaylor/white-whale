# r80: prefill round, three default-off levers on the GPUs (2026-12-08, 01:50–06:31 PST)

Candidate `candidate/r80` = `main` 2fc115c (production r79) + `experiment/prefill-copy-hiding`,
`experiment/prompt-arrival-order`, `experiment/prompt-lanes` (a1c36a1) + two r80 commits (0e3a006 GPU-test fixes,
aae8dda `long_decode.py` arrival waiver). Image `ds4-flash-rs:tp2-r80-cand-20261208` (revision 0e3a006; aae8dda only
touches a client tool). GPUs 1 and 2 only, production stopped during the GPU work and restored at the end.
Xid 519 → 519, no core, no fatal line, no hang, no `recovery=exhausted` in any boot.

**Verdicts: nothing promoted. Production stays `tp2-r79-20261208` with the same env (checked).**

| Lever | Identity / sanitizer | Measured | Verdict |
|---|---|---|---|
| `DS4_PREFILL_COPY_HIDE=1` | identical (tokens, KV + DSpark snapshots) | prime 203.8 s against controls 204.2 / 204.7 / 204.8 (−0.8 s); `SLICES=16` 207.7 s (+3 s); gate −10 s | **rejected**: exposed P2P time −32 ms per chunk, but the cold-expert H2D uploads become exposed (+41 ms across the two GPUs) |
| `DS4_PROMPT_ORDER=arrival` (+ `HEAD_PARALLEL_MIXED` on) | hashes identical everywhere, poison boot clean | mean first token 203.5 → 121.5 s (−40 %), first client 34.7 s; prime +2.0 % (208.0–209.2 s); a short request behind a cold 196k prompt: TTFT 2.5 → 12.6 s | **not promoted**: starves late short requests (the agent steady state), prime wall at the +2 % edge |
| `DS4_PROMPT_LANES=2` | identical (KV snapshots, first tokens, per-lane activation traces), slot table verified, memcheck clean, racecheck not feasible at model scale | pair / serial 0.89–0.98 on wall clock, 0.92 per pair step (same boot) | **go-on failed (gate ≤ 0.85)**, stopped before the cold A/B; stays default-off |

Also found: a pre-existing request-level OOM (HTTP 500 `split project layers.0.attn.wq_b.weight: allocated: out of
memory`) on the first chunk of a prompt after decode-phase VRAM pressure, hit by one control and one arrival arm
(section 7). Not a GPU fault; a TODO item.

## 1. Candidate checks (CPU, step 1)

- `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` (`CUDA_VISIBLE_DEVICES=`): **383 + 10
  passed, 0 failed** (100 + 1 ignored; the 378 of the lanes branch plus r79's tests). Warnings: 11 bin + 4 test, same
  set as before.
- `tests/run_moe_pressure.sh <libds4.a>`: exit 0 (copy-hide cases with and without stream tracking, prompt-lanes
  protocol incl. the three lane-tag negative controls).
- `python3 -m unittest discover -s tests`: 92 OK.
- `gen_override.py` reproduces `override.yml` byte for byte (161 production, 114 experimental).
- No merge fallout to fix.

## 2. GPU identity tests and sanitizers (step 2, production stopped)

| Test | Settings | Result |
|---|---|---|
| `copy_hide::tests::cuda_prefill_copy_hide_copies_match` (no weights) | `DS4_FREE_ALL_DEVICES=1` | ok |
| `model::batch::tests::cuda_prefill_copy_hide_matches` | production.env, `DS4_PREFIX_DIR` / `DS4_SWAP_DIR` unset | **ok**: off / on / off tokens, target + DSpark snapshots at 4 checkpoints identical; on arm: 120 x stages, 60 mirrors, 45 picks skipped, 10 hand-offs. First run failed on a **test bug**: `copy_hide::stats()` returns `None` while forced off, so the second off arm's counter delta wrapped ("an off arm counted hidden copies"); fixed with a test-only `raw_stats()` (0e3a006). The identity assertions had already passed in that run. |
| `runtime::lanes::tests::cuda_prompt_lanes_streams_ordering` (no weights) | | ok: fenced 7 / unfenced 0 (negative control), two 100 ms lane kernels overlap fully, legacy barrier ok |
| `model::prompt_lanes_forward::tests::cuda_prompt_lanes_matches_serial` | production.env, `DS4_PROMPT_LANES=2` | **ok**: 4 pairs, KV snapshots at every checkpoint and first tokens bitwise equal to the serial arms; the two serial arms agree |
| same, slot-table race check (reviewer) | `DS4_SLOT_TABLE_VERIFY=1`, no cold plan, `DS4_MOE_CACHE_GIB=24`, 4 decode tokens (`DS4_LANES_TEST_DECODE=4`, new), one discarded warm-up arm (`DS4_LANES_TEST_WARM=1`, new) | **ok**: `0 mismatched entries` on both devices in every arm, no `plan mismatch` line. Only 1 pair could be admitted at 24 GiB (the rest fell back to singles). Without the warm-up arm the two serial arms differ (cold-cache arm 57 s vs warm 28 s: other prompt kernel families, the known fresh/warm class), so the warm arm is needed for the comparison. |
| per-lane activation traces | `DS4_ACT_TRACE=1` | **identical**: lane a = session 0, lane b = session 1, 4 chunks each, 62 trace points per chunk (layers 0–19) equal to the serial arm's (`/tmp/r80/acttrace_cmp.py`) |
| `compute-sanitizer --tool memcheck`, lanes identity test on 2 × (256 + 77) | production.env | **clean**: identity ok under the tool (1 pair); 11 reports, all `cudaErrorPeerAccessAlreadyEnabled` API returns at boot (`ds_tp_new`, `ds_hop_init`, `peer_open`), 0 memory access errors |
| `compute-sanitizer --tool racecheck` | four attempts | **not feasible at model scale.** 4096- and 1024-row pairs ran > 20 min without finishing the first serial arm. The only report: ~90k hazards per launch in the adapted FlashInfer sparse-MLA (FlashMLA layout) `sparse_mla_prefill_mg_dual_kernel` (warp-specialised producer/consumer, named `bar.arrive` barriers + mbarrier bulk copies, which racecheck does not model), raised in the serial arm before any pair. Excluding it and the cuBLAS/CUTLASS GEMMs, the 256-row pair reached 181 GB anon + 61 GB shmem host RSS and was OOM-killed (global OOM, only the test process); without the pinned cold plan it reached 200+ GB and the memory guard stopped it at 27 GiB available. Racecheck only sees intra-block shared-memory hazards; lanes change streams, not kernels. The cross-stream evidence is memcheck, the bitwise identity, the identical traces, the slot-table verify and the nsys stream check (§4). |

## 3. Production-equivalence control CC (step 3)

Candidate image, all three flags unset, production.env + `DS4_STEP_TIMING=1`, full phase set on one cold boot.

| | CC | r79 production (cold A/B, r79 report) |
|---|---:|---:|
| prime (`six_streams` s) | 205.6 | 204.6 / 205.8 / 206.0 |
| prime hashes | 6/6 | 6/6 |
| C1 404k step | 18.65 ms (331.6 tok/s) | 18.76 / 18.66 / 18.80 |
| C6 `forward_ms` | 40.01 | 39.37 / 38.38 / 38.48 |
| 25k | 732.4 | 713.9 / 736.6 / 737.8 |
| hashes C6 / C1 / 25k | 18/18, 3/3, 2/2 | same |
| 100k needle | r68c 2/2 | r68c |
| single prompts 60k / 196k / 505k | 5.18 / 16.14 / 48.68; 5.10 / 16.82 / 47.37 | (r78) 5.16 / 15.83 / 48.28 |
| essays prime, waves | 212.7 s, 310.9 / 309.4 | (r78) 204.8, 306.8 / 317.4 |

Reproduces production; `candidate/r80` merged into `perf/prefill-round3`.

## 4. Lanes go-on measurement (step 4)

Two boots on the candidate image, `DS4_PREFILL_TIMING=1`: L1 (lanes unset) and L2 (`DS4_PROMPT_LANES=2`). Each:
warm-up, then two concurrent cold prompts (`six_cold.py --clients 2`) 2 × 60k, 2 × 196k, twice (new seeds).

| | 2 × 60k wall (s) | 2 × 196k wall (s) |
|---|---|---|
| L1 (serial, round robin) | 9.69 / 10.26 | 34.00 / 33.85 |
| L2 (lanes) | 9.46 / 9.48 | 30.35 / 31.11 |
| ratio | 0.98 / 0.92 | 0.89 / 0.92 |

- Per pair step (`prefill-timing lanes=2`): 14 pair steps vs 56 single-lane fallbacks. Against L2's own single chunks
  at the same positions (same boot) a pair costs **0.923** (0.869–0.958) of two singles; against L1's chunks 0.849,
  but L1's chunks ran ~9 % slower than L2's singles at equal positions (cross-boot).
- Pairs form only when both chunks skip their decoder tail: checkpoint chunks (128-row decoder tails) and the short
  last chunks run alone, and once one session runs a chunk alone the two drift out of phase. The 2 × 60k runs formed
  no pair at all.
- **nsys stream check** (L2N2, 2 × 196k, 4 s capture in the pairing window; L2N's 60k capture held no pair):
  lane streams 32 / 33 (GPU 0) and 34 / 35 (GPU 1); **0 legacy-stream kernels inside the three lane windows** (no
  lane kernel reached stream 0). Lane A and lane B kernels overlap little on the same GPU: both-busy 83–87 ms of
  ~1.3 s either-busy on GPU 0, 42 ms of ~1.0 s on GPU 1; GPU 0 utilization ~75 % against ~73 % single-lane (CN).
  The single engine thread blocks in each lane's router read-back, so the lanes mostly alternate (design doubt 4).
- `lane_b_bytes` 4.91 / 3.05 GiB (GPU 0 / 1), lane-tag violations 0, admission refusals 0, pair failures 0.

**Go-on failed** (gate: pair ≤ 0.85 × serial). Lanes stopped here; X3 dropped from the bracket.

## 5. Cold bracket (step 5)

All arms: candidate image, production.env + `DS4_STEP_TIMING=1 DS4_PREFILL_TIMING=1` (CC without the latter), fresh
boot, empty prefix tier, kind `full` = prime + C6 404k × 2 + C1 404k × 2 + 25k C6 × 2 + 100k needle + single cold
prompts (60k / 196k / 505k, two seeds) [+ essays]. Order C1 / X1 / X2a / X2b / X2 / C2a / X4 / C3, then XP (poison),
CN / XN (nsys), XS16. X2a and X2b were stopped by harness issues (§6, §7) after their prime / decode phases;
C2a after its decode phases.

| Arm | Flags | Prime s | TTFT mean / min / max s | Prime hashes | 100k needle | 60k / 196k / 505k TTFT s (a; b) | Essays prime s, TTFT mean | Essay waves tok/s | C1 step ms | C6 measured waves tok/s | 25k tok/s |
|---|---|---:|---|---|---|---|---|---|---:|---|---:|
| CC | none (no PREFILL_TIMING) | 205.6 | 204.6 / 203.5 / 204.8 | 6/6 | r68c 2/2 | 5.18 / 16.14 / 48.68; 5.10 / 16.82 / 47.37 | 212.7, 212.5 | 310.9/309.4 | 18.65 | 511/541 | 732.4 |
| C1 | none | 204.2 | 203.2 / 202.2 / 203.4 | 6/6 | r68c 2/2 | 4.79 / 15.89 / 46.36; 4.87 / 16.12 / 47.89 | 212.9, 212.7 | 295.4/305.7 | 18.66 | 511/540 | 742.1 |
| X1 | COPY_HIDE | 203.8 | 202.8 / 201.8 / 203.0 | 6/6 | r68c 2/2 | 4.80 / 15.67 / 46.62; 4.94 / 16.35 / 46.50 | - | - | 18.66 | 509/540 | 742.7 |
| X2a | arrival | 209.2 | 122.0 / 34.9 / 208.9 | 6/6 | - | - | - | - | - | - | - |
| X2b | arrival | 208.0 | 120.9 / 34.7 / 207.7 | 6/6 | 0.3 r68c; 0.95 HTTP 500 | - | - | - | 18.66 | 461/536 | 738.3 |
| X2 | arrival | 209.2 | 121.8 / 34.9 / 208.9 | 6/6 | r68c 2/2 | 5.01 / 16.45 / 47.94; 5.04 / 16.69 / 47.95 | 221.2, 129.0 | 279.7/298.2 | 18.66 | 463/538 | 736.1 |
| C2a | none | 204.7 | 203.7 / 202.7 / 203.9 | 6/6 | 0.3 r68c; 0.95 HTTP 500 | - | - | - | 18.66 | 508/539 | 745.9 |
| X4 | COPY_HIDE + arrival | 208.0 | 121.2 / 34.5 / 207.7 | 6/6 | r68c 2/2 | 4.75 / 15.98 / 47.19; 4.96 / 16.55 / 47.65 | 214.0, 124.8 | 279.7/293.7 | 18.64 | 465/537 | 737.2 |
| C3 | none | 204.8 | 203.7 / 202.8 / 203.9 | 6/6 | r68c 2/2 | 4.86 / 15.77 / 45.79; 4.86 / 16.77 / 46.66 | 215.2, 215.0 | 308.8/318.5 | 18.67 | 508/537 | 747.0 |
| XP | arrival + POISON | 209.3 | 122.0 / 34.8 / 209.0 | 6/6 | - | - | - | - | - | - | - |
| XS16 | COPY_HIDE, SLICES=16 | 207.7 | 206.7 / 205.7 / 206.9 | 6/6 | - | - | - | - | - | - | - |

C6 / C1 / 25k hashes: 18/18, 3/3, 2/2 in every arm that ran them; essay prime and wave outputs identical across
arms (prime `e3b0c4` / `f3fe99`). Controls: prime 204.2 / 204.7 / 204.8 s (spread 0.6 s).

### 5.1 Copy hiding (X1, X4, XS16, XN)

- Prime: X1 203.8 s (−0.8 against the control mean 204.6), X4 208.0 against arrival-alone 208.8 (−0.8), XS16 207.7
  (+3.1). Gate −10 s: **fail**. Hashes identical (prime 6/6, C6, C1, 25k, needle); decode phases unchanged.
- Counters at the prime: `x_stages` 5120, `mirrors` 4120, `picks_skipped` 3090 (= 15 × 206), `picks_copies` 618,
  `handoffs` 426, `handoff_sync` **0**: the path is fully engaged.
- Host split per full prime chunk (192 chunks, C1 → X1): MoE 733.5 → 709.9 ms, layer-20 move 15.9 → 0.2, but expand
  1.4 → 18.6 and shared expert 1.3 → 5.7; total 1007.8 → 1005.7 ms. The waits moved, they did not leave.
- nsys (CN / XN, one 8 s window 100 s into the prime, 7 full chunks each; `/tmp/r80/nsys`): copy-only time
  134.5 → **104.0 ms** per chunk, P2P 0→1 exposed 69.7 → **37.2 ms**, but H2D (cold-expert ring uploads) exposed
  14.6 → 38.0 ms (GPU 0) and 11.3 → 28.6 ms (GPU 1), H2D duration 85 → 115 / 99 ms, both-GPUs-busy 494.4 → 480.0 ms,
  wall 1022 → 1012 ms. Moving the x push behind the router read-back puts it on the PCIe engines at the same time as
  the cold-expert uploads (the design's doubt 1); 16 slices do not help. **Rejected.** A next attempt would have to
  schedule the push around the cold ring (or move the cold uploads), not just slice it.

### 5.2 Arrival order (X2a, X2b, X2, X4, XP, MR / MA)

- Prime wall: 209.2 / 208.0 / 209.2 (X2a / X2b / X2), X4 208.0, XP 209.3 (poison); mean of X2a/X2b/X2/X4 208.6 s =
  **+2.0 %** against the controls (204.6). Host split per full chunk +19.7 ms (attention +4.5, MoE +3.1, expand +6.3);
  52 mixed chunks per prime, each also issues the decode of the finished sessions.
- First tokens: mean **121.5 s** against 203.5 (−40 %), first client 34.5–34.9 s, last 207.7–208.9 (≈ the prime).
  Server side: `prompt_order.first_token_ms_sum / 6` = 120.0–121.1 s, `chunks` 204, `mixed_chunks` 52, `deferred`
  505, `guard_yields` 0.
- Essays: per-client TTFT mean 129.0 (X2) / 124.8 (X4) against 212.7 / 215.0, first client 36.0–36.8 s; essay prime
  221.2 / 214.0 s against 212.7–215.2. Waves finish in the same wall time (X2 21.5 / 19.3 s, X4 21.1 / 18.8, C1
  21.2 / 20.8, C3 20.1 / 18.8); the overlap-based aggregate is lower (279.7 / 293.7–298.2 against 295.4–318.5)
  because the clients start staggered.
- Hashes: prime 6/6 in all arrival boots, C6 18/18, C1 3/3, 25k 2/2, needle r68c 2/2 (X2, X4), essays identical.
- Decode (only waves with `six_target_passes` > 0, all measured waves: 118–122): C1 18.64–18.66 ms (identical);
  25k 736.1 / 737.2 / 738.3 against 742.1 / 745.9 / 747.0 (−1 %); C6 wave 2 536–538 against 537–540 (flat), wave 1
  461–465 against 508–511 (−9 %). Wave 1's first-token spread doubles (2.15 vs 1.1 s): under arrival the cold warm-up
  wave stores the six checkpoints ~35 s apart, so the early finishers' 404k checkpoints age out of the RAM prefix tier
  and wave 1 restores 3–4 of 6 sessions from disk (~0.5 s each, serial at admission) against 1 of 6 under rr. Wave 2
  restores from RAM and its first tokens are earlier than rr's (mean 0.53 vs 0.67 s). Sum of per-stream decode rates
  −3 % in both waves (early starters share steps with the later sessions' suffix chunks).
- Poison boot XP (six-stream prime, `DS4_DECODE_ARENA_POISON=1`): `mixed_chunks` 52, `poison_checked` 74,360,
  unchecked 0, survivors 0, no `POISON CHECK FAILED`, hashes 6/6; head-parallel stays on in mixed chunks (all 192 full
  chunks: 20 head-parallel layers); `uploads` per chunk 0 against 0 (finding 6: no change; `cold_hits` identical).
- **Starvation probe** (new `mixed_short.py`; a cold 196k prompt at t = 0, a cold 4.8k prompt at t = 4 s, two seeds,
  one boot per mode): short-request TTFT **2.51 / 2.51 s (rr) → 12.53 / 12.74 s (arrival)**; the long prompt's TTFT
  18.91 / 20.66 → 15.93 / 16.19 s.
- **Not promoted.** The fixtures measure simultaneous cold arrivals, where arrival wins 40 % of the mean first token
  for +2 % wall. The workload is six agents in steady state: a long cold prompt (new session, compaction, restart of
  one agent) while the others send short turns, and there arrival makes every later short request wait for the whole
  earlier prompt (5× here, minutes behind a 400k prompt). That fails the net-benefit rule. Next: `arrival:N` or a
  short-prompt bypass (shortest remaining first for prompts under a threshold) measured with `mixed_short.py` and the
  six-client prime together, plus a recency fix for the prefix tier (early finishers' checkpoints).

### 5.3 Lanes

Not in the bracket (go-on failed, §4).

## 6. Harness changes and fixes

- `tools/long_decode.py` (aae8dda): under `DS4_PROMPT_ORDER=arrival*` the cold warm-up wave no longer has to decode all
  six clients jointly (`overlap`, `six_target_passes` waived on wave 0 only, as `ext_wave` already does for vLLM). X2a
  stopped on it (overlap −39.7 s, all six hashes = A1).
- `r80-20261208/arm.sh`: kind `full` (abxn + single prompts + optional essays), `lanes` / `lanesns` (go-on),
  `mixed` (in `arm8.sh`); tools from the candidate worktree (`six_streams.py` / `long_ctx_decode.py` with the arrival
  fields); a needle `HTTP 500 ... out of memory` is recorded (`<label>-nhash-oom.jsonl`, meta `nhash_oom_500=1`) and
  retried once instead of stopping the session (§7). `needle_hash.py` records error bodies. `session.sh` restores via
  `model-cli stop` + `switch`; `NO_RESTORE=1` for chained sessions.
- Lanes identity test: `DS4_LANES_TEST_DECODE`, `DS4_LANES_TEST_WARM`, `DS4_LANES_TEST_CHUNK(S)` (0e3a006).

## 7. Finding: request-level OOM on the first chunk after decode pressure (pre-existing)

X2b (arrival) and **C2a (control)** returned HTTP 500 on the second 100k needle prompt; C2a's body (recorded after
X2b) is `split project layers.0.attn.wq_b.weight: allocated: out of memory`. No Xid, no CUDA fatal line, no
`recovery=exhausted`; the server keeps serving.

- Sequence: the first needle prompt's prefill (MoE allocation OOMs recovered with `recovery=retry`, e.g. peer staging
  1017 MB requested with 1281 MB physically free), the prompt-buffer release frees 7.44 GiB, its 400-token decode
  takes the memory back (GPU 2 at 204 MiB free when the next prompt starts), then the next prompt's layer-0
  head-parallel `wq_b` split projection regrows the dense cuBLASLt prefill scratch (`native/dense.cu` `Buffer::resize`,
  a plain `cudaMalloc`). `project_split` reserves `ds_dense_growth` bytes through `MoeCache::reserve` first, but a
  failed `cudaMalloc` there has no evict-and-retry path (unlike the MoE / TP-staging allocations), so fragmentation or
  an estimate short of the margin surfaces as a request error.
- Not flag-related: same memory floor in the rr arms (CC 142 MiB, r79's AX 274 MiB in the needle phase), boot VRAM
  identical to r79; 2 of 8 needle phases on this image, 0 of 3 in r79.
- Fix (TODO): give dense scratch growth the same recovery as `finish_f32_allocation` (evict, retry), and log request
  errors server-side (the error went only into the HTTP body).

## 8. Remaining on the prefill list

- Copy hiding needs a cold-ring-aware schedule (§5.1); the copy-only time it removes (~30 ms per chunk) is real.
- Lanes: the second lane does not fill the idle GPU time because the engine thread blocks per lane (router read-back,
  peer-index finish); only skip-decoder chunks pair. A stage 2 would need a host thread per lane or device-side routing
  on the prompt path, and pairing of checkpoint chunks. Not worth another round as designed.
- Arrival: `arrival:N` / short-prompt bypass with `mixed_short.py` as a gate; prefix-tier recency.
- Untouched from the r78 list: owner-work rebalance (−5 to −10 s), prompt indexer kernels (−5 to −8 s), async prefix
  stores (2.5 s), the Engram `wkv` TP return (2.4 s).

## Raw data

`benchmarks/results/agents/r80-20261208/` (per arm: `.meta`, `.env`, `.prime.jsonl`, C6 / C1 / 25k jsonl,
`-nhash.jsonl`, `-a/-b.jsonl` prompts, `-400k.*` essays, metrics snapshots, `.vram`, `server.log.gz`; `runner.log`;
`run1.sh`–`run8.sh`; `prefill_tbl.py`, `prime_chunks.py`, `nsys_lanes.py`, `mixed_short.py`). Identity / sanitizer
logs, nsys captures and sqlite exports in `/tmp/r80` (not committed; the exports embed the API key).
