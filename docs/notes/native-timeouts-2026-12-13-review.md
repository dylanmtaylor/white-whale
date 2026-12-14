<!-- status: record
conclusion: MERGE-with-fixes. Review of fix/native-timeouts (dfe597d7, base main fa75b57d), CPU only, merged with main 858f94e8 (R1 step checks). F2 and F3 are correct as written. F1's abort word is sound (epoch is a kernel argument, so no host-device ordering, stale word or PDL hazard; captures decline hop), but two defects: (1, medium) ds_hop_counters added the aborts to the timeout total, so with R1 a timeout caught by the early check plus the step's later aborted waits counted after it failed the NEXT healthy step too; (2, medium perf) every spin iteration of every poller and folded CTA paid a second LDG.STRONG.SYS + CCTL.IVALL on the hop critical path. Fixed on review/native-timeouts-fixes: aborts are reported apart (/metrics hop_fusion_aborts) and never fail a step; the abort word is read only after 100 us of spinning (SASS: the tight loop is the pre-F1 loop plus a uniform compare); the greedy floor also covers WW_THINKING_TEMPERATURE. Engine cargo test on the merge: 814 + 6 + 14 passed, 0 failed. GPU gates: the four new tests + R1's late-timeout test + racecheck, then a hop bracket (control = production image) and the spec-verify step-time check.
link: code-review-native-2026-12-13.md
-->
# Review: native review fixes F1–F3 (`fix/native-timeouts`), 2026-12-13

Independent CPU-only review of `origin/fix/native-timeouts` (`dfe597d7`, base `main` `fa75b57d`) for whoever merges
it or runs its GPU gates. The findings it fixes: [native code review §3](code-review-native-2026-12-13.md#3-medium-findings),
the author's status: [§6](code-review-native-2026-12-13.md#6-status-of-the-medium-findings-2026-12-13).

## 1. Verdict and branches

**MERGE-with-fixes.** F2 and F3 are correct as written. F1 had one correctness defect in combination with main's R1
step checks and one avoidable cost on the hop critical path; both are fixed on the fixes branch. The GPU gates (§6)
decide the merge; F1 changes kernels on the production decode path (`WW_DECODE_FUSE=hop`), so it also needs a hop
bracket.

| Branch | Content |
|---|---|
| `fix/native-timeouts` (`dfe597d7`) | reviewed |
| `review/native-timeouts-fixes` | the branch + `origin/main` merged (`beed8edf` with R1: one conflict in `ds_hop_wait`, `test_want` and the epoch argument both kept; then `858f94e8`: generated CONFIGURATION.md only) + the fixes below + this note |

Tests (engine `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` on the fixes branch):
see §7.

## 2. Findings

| # | Severity | Where | Finding | Action |
|---|---|---|---|---|
| 1 | medium, fixed | `ds_hop_counters` | Aborted waits were added to the timeout total that `hop::check_step` judges. With R1 (main), a timeout counted before the forward's last host wait fails its step at the **early** check, and then no late check runs. The step's later waits on that GPU abort and write their counts after the early check, so the next step's check sees the total grow and fails a **healthy** step (the R1 defect, back). Scenario: a lost signal in layer 10 → step N fails early; layers 11–39 abort → step N+1 (fusion already off) fails with "poller timeout". Before F1 those later waits saw their flags and counted nothing | `out[0]` = timeouts only. An abort only follows a timeout of the same step on the same GPU, which is counted first (status write, fence, then the abort store) and fails that step. Aborts get their own getter `ds_hop_aborts` and `/metrics` `hop_fusion_aborts`. CPU test `hop_fusion_aborts_never_fail_the_next_step` (fails with the branch's sum, passes with the fix); GPU test expectations now `timeouts 1 / aborts 9`, then `2 / 17` |
| 2 | medium (perf), fixed | `hop_poll_kernel`, `fuse_spin_cta` | The abort word was loaded on **every** spin iteration, before the timeout check: a second dependent `LDG.E.64.STRONG.SYS` + `CCTL.IVALL` per poll, in the 4 µs tight phase too, and in every CTA of a folded consumer (512 CTAs for the `wq_b` TP-input spin). Estimate in §4 | The word is read only after 100 µs of spinning (`WW_HOP_ABORT_AFTER_NS`). SASS of `hop_poll_kernel<false>`: the tight loop is the pre-F1 loop plus a uniform compare and branch (`UISETP.GE.U64 … 0x186a1`); no extra load before 100 µs. A failed step's later waits still stop after ~100 µs each instead of the 10 s bound |
| 3 | low, fixed | `WW_THINKING_TEMPERATURE` | The greedy floor covered the request fields only; the flag accepts `0.0000001` (digits and a dot) and reached the verifier as a tiny positive value. The kernels now survive it, but the wires and the flag disagreed | `thinking_temperature::parse` applies `request_temperature`; test arms `0.0000001` → 0, `0.000001` kept; CONFIGURATION.md and API.md say so |
| 4 | low, documented | F2 floor | A behaviour change, not bit-identical in general: between ~1e-37 and 1e-6 the old path sampled `s − t·noise` with \|noise\| ≤ 16.6, so logits less than ~3e-5 apart (exact ties included) could be picked against the argmax; greedy now takes the lower id. Below ~1e-37 the old output was the drafter's token (the bug) | API.md wording corrected (it said "the argmax anyway"). The CHANGELOG entry of the image that ships this branch must name it: "`temperature` / thinking temperature below 1e-6 is greedy (was sampled; differs only between near-tied logits)" |
| 5 | low, open | `Status::aborts`, `Status::timeouts` (folded spins) | Several CTAs `atomicAdd` and then store `old + 1` to the host page; a CTA with a smaller total can store last, so the page can under-report until the next abort. Same pattern as the folded timeouts (decode-fuse review F5). After fix 1 the abort count is a statistic only; the timeout total stays exact enough for the step check (it only has to grow) | none |
| 6 | nit | epoch wrap | `u32` epoch, +1 per `forward_layers` / prompt-lane pair: wraps after ~4·10⁹ calls (years). A stale word only matters if it holds the current epoch, and after any timeout fusion is off for the process | none |

## 3. F1: correctness of the abort word

| Question | Answer |
|---|---|
| Writer | The first wait on a GPU that times out: status writes, `__threadfence_system`, then `st.release.sys` of the epoch. Same GPU as every reader; release at system scope is more than enough |
| Readers | Pollers and folded spins on the same GPU, `ld.acquire.sys` (`LDG.E.64.STRONG.SYS` + `CCTL.IVALL`), no stale L1 copy |
| Epoch transport | A kernel argument (`hop_poll_kernel` parameter, `HopSpin::epoch`), taken from the host at enqueue. No device write of the epoch, so nothing to order across streams or GPUs; each GPU has its own word, and an abort never crosses GPUs (the peer's waits see their flags once the aborted side runs on) |
| PDL | Pollers spin after `ww_pdl_wait`; a folded consumer of step N+1 carries epoch N+1 and can never match a word step N wrote. No early-resident stale read can abort a wait wrongly |
| Graph capture | `hop::decide` returns the fallback while capturing (`ds_dg_capturing`), so no captured graph holds a hop wait or a frozen epoch |
| Flag arrives in the abort iteration | The flag is read first (end of the previous iteration); the abort wins only if the flag was not yet there at that read. The wait is then counted as aborted; the step fails anyway (its timeout) |
| Sequence numbers | Host bookkeeping (`seq`, `pending`) is done at enqueue and is untouched; flags are monotonic, so an aborted wait leaves nothing "half consumed": the next wait on the channel wants a higher number, which a late producer of the failed step cannot satisfy early |
| Count merge | After fix 1: `hop_fusion_timeouts` = timed-out waits (per CTA for folded spins), `hop_fusion_aborts` = aborted waits; disjoint (`ok` and `aborted` are exclusive), their sum is the waits that ended without their flag |
| Early / late check | The timeout is counted before the abort word is stored, so whichever check sees an abort's effects has already seen the timeout. R1's late check is ordered after every poller of the step, so the timeout fails its own step; aborts never fail another |
| Prompt lanes | `pair_layers` calls `clear_direct` (new epoch per pair); prompt lanes do not fuse, so they enqueue no hop waits. Single host thread for all hop calls (the `seq` / `pending` state is not thread-safe either) |

## 4. F1: cost on the production path (`WW_DECODE_FUSE=hop`)

- **Waits per step:** ~284 waits were folded into consumers per planning step (session AB), ~142 per GPU; session Z
  measured ~0.82 ms of hop waiting per step in total, ~3 µs per wait on average, so most waits spin at least once.
- **Branch as written:** each tight-phase iteration became two dependent system-scope loads (+ two L1 invalidations)
  instead of one: ~0.3 µs more per iteration, so a flag that lands is noticed ~0.15 µs later on average. Over ~142
  spinning waits per GPU on the critical path that is an estimated **+0.02 to +0.04 ms per step**, plus doubled L2
  traffic on the flag line from every spinning CTA. The ±0.05 ms gate could have passed it unnoticed.
- **Fixed:** no extra load before 100 µs; the tight loop costs one uniform compare more. Waits longer than 100 µs
  (prompt chunks mixed into a step) pay one load per backoff iteration, noise against their length.
- **Instructions (`tools/sass_diff.py --base dfe597d7`, CUDA 13.5, `sm_120f`):** only the spin kernels differ from
  the branch, +2 instructions each (`hop_poll_kernel` 106/108 → 108/110, `hop_interleave_split`, `scatter_peer_spin`,
  `prepare(FuseSpin)`, the six `mx_project(FuseRound, Spin)` variants); 441 other functions identical. The added code
  of F1 (timeout store, abort counting) is on the exit path only.

## 5. F2 and F3

- **Clamp:** `api::prepare` floors `temperature` and the thinking temperature (both spellings). `prepare` is shared
  by every wire: Chat Completions and the DeepSeek routes (`Wire::OpenAi`), Responses and Messages (`/v1/messages`,
  `/anthropic/...`). `top_p` / `top_k` are untouched (ignored anyway). Fix 3 adds the flag.
- **Normal path is bit-identical:** with finite normalisers `px`, `qx` are finite (`expf(x − m)/s`, s ≥ 1), so the
  new `isfinite` terms are true and `unusable` is false: the branch takes the old code. In `spec_verify_finish` every
  thread now folds the two norms with the same `spec_norm` code and order thread 0 used, so thread 0's values are
  unchanged; the fold ran on thread 0 at the same point before, so the latency is the same (16 broadcast loads and 14
  `max_sum` per thread, < 1 µs, once per verified row block per step).
- **Fallback:** `unusable` is block-uniform (a, b from `block_max_sum` / the same global fold), so the barriers in
  `spec_verify_fallback` are not divergent. The committed token is a draw from P (residual key): when only Q overflows,
  the committed distribution is still exactly P (lower acceptance, no bias).
- **Split vs single block:** both call the same fallback; the CPU tests check split = single block for finite input
  (`spec_verify_split` tests, prefetch 0 / 8 / 16 including production's 8) and the tp = 1e-40 GPU arms cover parts
  1 / 7 / 32 / 256 × prefetch 0 / 8 / 16.
- **F3:** the barrier is at top level of `build_decode_descriptors` before any divergent code or return; the kernel's
  later barriers are unchanged. Siblings rechecked: the fast builder and the resident-dispatch builder (`missing`,
  `cold_routes`, `dummy`) initialise before their first barrier; `last_arrival` and `cpuexp.cu`'s `ncodes` are correct.
  No further racy counter in `moe.cu`.

## 6. GPU gates, in order

1. Model-free tests, both inference GPUs ([`tools/test_gpu.sh`](../../tools/test_gpu.sh), "Native code review fixes"):
   `cuda_hop_timeout_aborts_the_step` (now `timeouts 1 / aborts 9`, then `2 / 17`, each batch < 15 s),
   `spec_sampling_kernels` and `spec_verify_split_kernel` (the tp = 1e-40 arms),
   `cuda_slow_builder_counts_every_missing_route` (`WW_FAST_BUILD` unset), then its `compute-sanitizer --tool
   racecheck` run (0 hazards in `build_decode_descriptors`).
2. R1 on the merge (checkpoint, production decode flags, `WW_HOP_FUSION_TIMEOUT_MS=200`):
   `cuda_hop_late_timeout_fails_its_own_step`; the request after the failed step must complete (finding 1).
3. Identity: `cuda_decode_fuse_identity` (production decode path), since every folded spin changed.
4. Hop bracket (warm, `HOLD=1`, A/B/A, two samples max): control = the production image at the time (2026-12-13:
   `white-whale:a6c6072`, session AC) against an image from this branch, same profile. Planning C1 T = 1 at seed
   bases 1000 and 20261210; identical texts and `spec_sampling` counters, greedy `2bb91304ddcd` with the harness pins.
   Gate: step time within ±0.05 ms of the control average (the fix buys correctness only, nothing to gain);
   `hop_fusion_timeouts == 0` and `hop_fusion_aborts == 0` at the end.
5. Spec-verify step-time check, in the same bracket: the `WW_STEP_TIMING=1` verification share of the T = 1 step equal
   to the control's within noise (expected ≤ 1 µs per step, §5).

## 7. Tests run (CPU)

| Run | Result |
|---|---|
| Engine `cargo test --release --locked --features recipe-prefill,flashinfer-prefill` (`tools/ww_build.sh`) on the fixes branch (main `858f94e8` merged) | 814 passed, 130 ignored (unit); `engine_top` 6 passed; `hop_fusion_stage0` 14 passed, 1 ignored; 0 failed |
| `python3 -m unittest discover -s tests` | 428 passed, 5 skipped |
| Docs checks (`check_links`, `check_names`, `gen_configuration --check`, `gen_notes_index --check`) | clean |
| New / changed CPU tests | `hop_fusion_aborts_never_fail_the_next_step` (new), `hop_fusion_abort_word_ends_a_failed_step_within_one_poll` (100 µs gate, a flag landing inside it is still seen), `hop_spin_and_publish_are_the_poller_and_push_protocols` (gate placement, one abort load, `ds_hop_counters` sums timeouts only), `parse_accepts_off_and_numbers_in_range_only` (flag floor) |
| `tools/sass_diff.py --base dfe597d7` | only the 14 spin kernels differ (+2 instructions each), 441 identical |

## 8. GPU gates run (appended 2026-12-13, [session AD](../../benchmarks/reports/session-ad-20261213.md))

On `white-whale:4c1fe9e` (origin/main `4c1fe9e6`, these fixes merged); Xid 519 throughout.

| Gate (§6) | Result |
|---|---|
| 1 `cuda_hop_timeout_aborts_the_step` | pass: `1 timed out, 9 aborted` in 10.0008 s, then `2 timed out, 17 aborted` in 10.0002 s |
| 1 tp = 1e-40 arms (`spec_sampling_kernels`, `spec_verify_split_kernel`) | pass (every draft rejected, the argmax committed; split = single block) |
| 1 `cuda_slow_builder_counts_every_missing_route` + racecheck | pass: 2,000 builds, counts equal; racecheck **0 hazards** |
| 2 `cuda_hop_late_timeout_fails_its_own_step` (`WW_HOP_FUSION_TIMEOUT_MS=200`) | pass: the stalled step failed alone, the next request completed |
| 3 `cuda_decode_fuse_identity` | pass (every arm equal; saved launches only in the armed groups) |
| 4 hop bracket (planning C1 T = 1, `a6c6072` boot against `4c1fe9e` boot) | seed 20261210 +0.007 ms (pass); seed 1000 −0.094 ms (outside ±0.05 in the favourable direction; its warm-up arm +0.082, so cross-boot spread); texts and `spec_sampling` equal; `hop_fusion_timeouts` 0, `hop_fusion_aborts` 0. No regression |
| 5 verification step time | not separable on C1 (`step_timing` covers multi-session steps only); verify rounds identical, step flat at seed 20261210 |
