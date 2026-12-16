# Experiment ledger

**Check this ledger before proposing an experiment.** When revisiting a rejected change, record what changed and why another test is warranted. “Kept” refers to the recommended TP2 profile at the time of the entry.

Early runs generally used two RTX PRO 6000 cards at 375 W, six measured code-edit waves (`tools/edit_scaling.py`, aggregate `upstream_tok_s`) and fresh-server TTFT after an approximately 11k-token warm-up. Later runs used other protocols, including 600 W per GPU in round 43. Each entry and its linked measurements identify the applicable workload, metric and settings where recorded.

Acceptance rule (from 2026-11-27): keep a change that gains on some metrics and is flat (inside the control spread) on the rest; reject only if it is net-flat or something regresses beyond noise. Always bracket a candidate with controls from the same session: this host drifted ~3.5% within one evening.

**Serving status (2026-12-16 14:14 PST, [session decode-matrix](reports/decode-matrix-20261216.md): unchanged settings and image: `white-whale:latest` = `white-whale:413f851` (`sha256:9687c3a088a4`), started by the workstation's rotation tool; down 12:10 – 13:43 and 13:45 – 14:14 for the decode matrix, restored by its driver, healthy, chat direct and through LiteLLM, environment equal to the pre-session record; no image built; the vLLM container is down.)** Before it: **Serving status (2026-12-16 01:18 PST, [session cmp-1214](reports/final-native-vs-vllm-20261215.md): unchanged settings and image: `white-whale:latest` = `white-whale:0f6b1b3` (`sha256:6b46d93e7946`), started by the workstation's rotation tool; down 2026-12-15 18:09 – 2026-12-16 01:16 for the session (pinned drafter experts bracket, then the vLLM comparison on the 1214 pack), restored by its driver, healthy, chat direct and through LiteLLM, every flag at its pre-session value; `white-whale:6e82f9a` built with `LATEST=0`, not rolled; the vLLM container is down.)** Before it: **Serving status (2026-12-15 17:05 PST, [session transient-headroom](reports/session-transient-headroom-20261215.md): unchanged settings and image: `white-whale:latest` = `white-whale:0f6b1b3` (`sha256:6b46d93e7946`), started by the workstation's rotation tool; down 12:00–17:03 for the session, restored by its driver, healthy, chat direct and through LiteLLM; `white-whale:753e73e` / `989e5c0` built with `LATEST=0`, not rolled.)** Before it: **Serving status (2026-12-15 10:58 PST, [session pack-1214-inv](reports/session-pack-1214-inv-20261215.md): unchanged settings and image: `white-whale:latest` = `white-whale:9a40c5e` (`sha256:8acd44271e6b`), started by the workstation's rotation tool ([workstation](../docs/workstation.md)); down 07:05–10:56 for the session, restored by its exit trap, healthy, chat direct and through LiteLLM; `white-whale:3e745e5` (the first-forward fix) built with `LATEST=0`, not rolled.)** Before it: **Serving status (2026-12-15 06:34 PST, [session pack-1214](reports/session-pack-1214-20261214.md): the 1214 pack, image `white-whale:9a40c5e` pinned in `~/llm/models/.env` (`tools/ww switch-image`; `latest` still `4c1fe9e`, not moved, no `promote`), started with `tools/ww up` from the session worktree `/tmp/ww-1214` (the production checkout's `compose.yml` still mounts the deleted 1017 path); settings = the seventeen flags with `WW_DRAFTER=released`, `WW_SPEC_K_SOLO=6` (was 9) and `WW_COLD_PLAN=/plans/cold-planning-1214.json` (was `cold-planning.json`); healthy (`/health` 200, chat direct and through LiteLLM); prefix tier started cold (epoch 2); the vLLM 1214 stack is stopped.)** Before it: **Serving status (2026-12-14, [session V](reports/final-native-vs-vllm-20261214.md): unchanged, `white-whale:4c1fe9e` (= `white-whale:latest`) with the seventeen flags; down 03:01–11:04 PST for the vLLM comparison and restored by the session's exit trap with `tools/ww up` (healthy, `/health` 200, every flag at its pre-session value).)** Before it: **Serving status (2026-12-13 23:20 PST, [session AD](reports/session-ad-20261213.md): image rolled to `white-whale:4c1fe9e` (origin/main `4c1fe9e6`, the 2026-12-13 review fixes) by `LATEST=1 deploy/build-image.sh promote` from the production checkout after the review loop closed (`white-whale:previous` = `a6c6072`); settings unchanged (seventeen flags), outputs unchanged: G-0 / G-1 pass, API and native gates pass, planning C1 T = 1 against `a6c6072` −0.094 / +0.007 ms with identical texts, the 400k restore fixture clean; `WW_RESIDENT_DISPATCH` rejected (+3.88 / +4.07 ms per planning step); the first boot missed the prefix tier once (prompt-path epoch); rollback `white-whale:a6c6072` (`tools/ww rollback`).)** Before it: **Serving status (2026-12-13, [session AC](reports/session-ac-20261213.md): image rolled to `white-whale:a6c6072` (origin/main `a6c60726`: `WW_DRAFT_BATCH_SELECT` runtime-switchable) with `WW_COLD_PLAN=/plans/cold-planning.json` (g1) and `WW_PREFIX_QUEUE_PIN=1` promoted (seventeen flags): planning C1 T = 1 expert misses per step −44.5 / −42.0 %, step −0.53 / −0.52 ms at seeds 1000 / 20261210, identical texts and prompt hashes; queue pin removes the essays' synchronous fallback, pass 2 flat; `WW_DRAFT_BATCH_SELECT=1` −0.009 ms (not promoted); resident dispatch not run; rollback `WW_PREFIX_QUEUE_PIN=` at runtime, `WW_COLD_PLAN=/plans/cold-local.json` + restart, or `white-whale:bccab1e8`.)** Before it: **Serving status (2026-12-13, [session AB](reports/session-ab-20261213.md): image rolled to `white-whale:bccab1e8` (origin/main `bccab1e8`: the decode-fuse groups and the restore-direct flags, default off) with `WW_DECODE_FUSE=hop` promoted (sixteen flags): planning C1 T = 1 step −0.24 / −0.17 ms at seeds 1000 / 20261210, identical texts, C6 / 25k flat; `prep` rejected, `entry` flat; `WW_PREFIX_RESTORE_DIRECT` killed (engine disk reads 0.22–58 s); rollback `WW_DECODE_FUSE=` at runtime or `white-whale:3e03ef8`.)** Before it: **Serving status (2026-12-13, [session AA](reports/session-aa-20261213.md): image rolled to `white-whale:3e03ef8` (origin/main `3e03ef82`) with `WW_SPEC_VERIFY_PREFETCH=8` promoted (fifteen flags): planning C1 T = 1 step −0.20 / −0.15 ms at seeds 1000 / 20261210, identical texts; `WW_SPEC_VERIFY_HOIST_Q` and `WW_PREFIX_PROTECT_LAST` measured, not promoted; g2 killed by the room probe.)** Before it: **Serving status (2026-12-13, [session Y](reports/session-y-20261213.md): image rolled to `white-whale:7e6a429` (origin/main `7e6a4290`: `feature/restore-offthread` + `review/tokenizer-fast-fixes`) with `WW_PREFIX_RESTORE_ASYNC=1` and `WW_TOKENIZER=fast` promoted (fourteen flags): the 400k essays' second pass 2.46 / 2.95 → 0.82 s (vLLM 1.45 s), every essay, C6 (r82 digests), prime, C1 and `plan1` hash unchanged; new snapshot files carry XXH3 checksums; `WW_AGENT_TEXT_CACHE_MIB=128` not promoted.)** Before it: **Serving status (2026-12-13, [session X](reports/session-x-20261213.md): image rolled to `white-whale:c7d35c8` (engine `perf/prefill-round3` = origin/main `c7d35c81`: `WW_PREFIX_EVICT=chain` and `WW_PREFIX_PROTECT_LAST` with review fixes incl. C1) with `WW_PREFIX_EVICT=chain` promoted (twelve flags): first warm C6 wave 511.4 → 542.9 tok/s mean, wave-1 restores 5/1 → 6/0 from RAM, r82 digests unchanged, the 400k essays' pass 2 no worse than `oldest`; `WW_PREFIX_PROTECT_LAST=1` not promoted (own-output images fall back to disk, essays 0/6 from RAM); FCFS + `chain` not promoted (first warm wave −1.9 % passes, closed-loop user-turn median +0.6 / +0.7 s); flags-off identity on the image (planning `c72046787758`, prime / coding `A1_TURN1` / C1 hashes); rollback `WW_PREFIX_EVICT=oldest` at runtime or `white-whale:f82531f`; before it [session W](reports/session-w-20261213.md): image rolled to `white-whale:f82531f` (engine `perf/prefill-round3` = origin/main `f82531fd`: burst order, burst-aware eviction, share extents and the masked-step window merged with review M1 and the clip-aware share simulation) with `WW_PREFIX_SHARE_EXTENT=step` promoted (eleven flags): six cold 25.6k edits 3.46 / 3.54 → 2.63 / 2.63 s, every hash = a cold `WW_PREFIX_SHARE=0` reference; arrival order + `WW_PREFIX_EVICT=burst` measured, not promoted (prime first / mean 30.9 / 107.0 s against rr 180.0 / 180.7, identical hashes, first warm C6 wave −3.9 %); flags-off identity on the image (planning `c72046787758`, prime / coding `A1_TURN1` / C1 hashes); rollback `WW_PREFIX_SHARE_EXTENT=chunk` at runtime or `white-whale:e2b992d`; before it [session U](reports/session-u-20261213.md): image rolled to `white-whale:e2b992d` (engine `perf/prefill-round3` = origin/main `e2b992d1`: PDL lean build merged default-off, `mix_update` early trigger, harness restore-always) with `WW_PDL=1` promoted (ten flags): planning C1 T = 1 step −0.30 ms, +1.87 / +1.91 % (seed 1000) and +1.83 / +1.87 % (seed 20261210) against the average of the neighbouring controls on identical text, `plan1` +1.6 to +2.0 %, C1 404k flat or better; flags-off identity on the image (planning `c72046787758`, prime / coding `A1_TURN1` / C1 hashes); before it [session T](reports/session-t-20261213.md): unchanged; `WW_PDL` lean build measured from `review/pdl-lean-rebased` `a9ff8c8f`: flag-off cost gone (merge gate passes), exact, planning T = 1 −0.36 / −0.20 ms per step (+2.24 / +1.27 %, gate ≥ +1.5 % against both controls fails on the closing side), not merged; before it [session S](reports/session-s-20261213.md): image rolled to `white-whale:34713c6` (engine `perf/prefill-round3` = origin/main `34713c6c`: own-output round 5) with `WW_IDLE_OWN_OUTPUT=1` promoted (round 4 defaults; matched user-turn median 1.04 / 1.20 → 0.24 / 0.25 s, restored = cold, Codex-like clients no replay / no wait, a drop-reasoning client beside an exact one never waits; multi-turn greedy texts change and cached conversations start cold once; flags-off identity on the image: planning `c72046787758`, prime / coding `A1_TURN1` / C1 hashes); rollback `white-whale:32cd104` or the flag at 0 at runtime; before it [session R](reports/session-r-20261213.md): image rolled to `white-whale:32cd104` (engine `perf/prefill-round3` = origin/main `32cd104d`: `/metrics` v3, the full paged dashboard, own-output round 4 behind `WW_IDLE_OWN_OUTPUT`) with settings unchanged (flags-off identity: planning `c72046787758`, prime / coding `A1_TURN1` / C1 hashes); `WW_IDLE_OWN_OUTPUT` round 4 not promoted (exact, matched user turns 0.21–0.27 s against ~1.0 s, six sessions flat, but a Codex-like and a mixed-client cost gate fail as written); `WW_PDL` measured from `review/pdl-decode-rebased`: exact, −0.36 to −0.51 ms per planning T = 1 step, but the build costs +1.2 to +1.5 % with the flag off (merge gate fails); rollback `white-whale:cc596d8`; before it [session Q](reports/session-q-20261212.md): image rolled to `white-whale:cc596d8` (engine `perf/prefill-round3` = origin/main `cc596d86`: the sampling diet, expert balance and decode-graph kit, all default off) with `WW_SPEC_VERIFY_SPLIT=64` promoted (bit-identical split verification; planning C1 T = 1 step −0.32 to −0.40 ms, +2.0 to +2.5 % tok/s at both seeds on identical text; greedy guards flat; image guard against `70dfce5` within ±0.3 %); `WW_SPEC_SAMPLING_DEVICE` not promoted (−0.04 / −0.02 ms); decode graphs at planning contexts killed (+1.5 ms per step); decode expert balance not promoted; rollback `white-whale:70dfce5` (or `WW_SPEC_VERIFY_SPLIT=` at runtime); before it [session P](reports/session-p-20261212.md): image rolled to `white-whale:70dfce5` (engine `perf/prefill-round3` = origin/main `70dfce51`: own-output round 3 behind `WW_IDLE_OWN_OUTPUT`, the paged `white-whale top`, the `WW_DEBUG_SYNC` fix) with settings unchanged (flags-off identity: planning `c72046787758`, prime / coding / C1 hashes; guards C1 +0.2 %, C6 +2.9 %); `WW_IDLE_OWN_OUTPUT` round 3 not promoted (cost gates pass, speed gate fails: exact-client user median ≤ 0.30 s on 1 of 8 runs); rollback `white-whale:a4421c3`; before it [session O](reports/session-o-20261212.md): unchanged (T = 1 step traced; lookup runtime arms, none promoted); before it [session N](reports/session-n-20261212.md): unchanged, own-output replay `WW_IDLE_OWN_OUTPUT` exact and effective for Claude Code / omp with a user think time but not promoted (loses for clients that do not re-send exactly); before it [session M](reports/session-m-20261212.md): unchanged, no promotion (O1 `WW_EXPERT_FLAT`, O2 `WW_FETCH_EARLY` / `WW_FETCH_LATE_ONE` rejected; turn-step decode guards flat); before it [session L](reports/session-l-20261211.md): image rolled to `white-whale:a4421c3` (engine `perf/prefill-round3` `a4421c33` = origin/main `24d4dad2` + the GPU identity test) with `WW_COLD_RESIDENT_FIRST=1` (bit-exact; narrow prompt steps 266 → 123 ms) and `WW_PREFIX_TURN_STEPS=1` (gap 1,024; planning tool turns 1.07 → 0.22 s median TTFT; multi-turn greedy texts change, planning digest `c72046787758`, harness pinned to 0) promoted; rollback the two flags to 0 (runtime, idle engine) or `white-whale:a56ac98`; before it unchanged by [session K](reports/session-k-20261211.md) (no promotion); [session J](reports/session-j-20261211.md): image rolled to `white-whale:a56ac98` (engine main `a56ac982`: the 59 runtime-switchable flags and `WW_PREFIX_TURN_STEPS`, default off) with settings unchanged, qualified by arm L = every production digest within ±0.5 % and the runtime-flag identity checks; rollback `white-whale:79e7cbe`; `WW_PREFIX_TURN_STEPS` rejected; before it [session G, shared-prefix dedup](reports/session-g-20261211.md), unchanged by the 2026-12-10 [vLLM planning reference](reports/vllm-planning-reference-20261211.md) run by [session H](reports/session-h-20261211.md) (`WW_CONFIDENCE_POLICY_SOLO=cap:5` rejected) and by [session I](reports/session-i-20261211.md) (equal-depth acceptance; `WW_SPEC_SAMPLING_DRAFT_TEMP` 0.7 not promoted); before it the think-style rollout, reverted to `none` on 2026-12-11 (entries "Think-style rollout" / "Think-style verification"), 2026-12-11 [head-parallel mixed](reports/head-parallel-mixed-20261211.md); engine from session F [adaptive draft, idle cap, interleave](reports/session-f-20261210.md)): production runs container `white-whale` on `white-whale:34713c6` (= `white-whale:latest` = `ds4-flash-rs:ww-env-latest`, since 2026-12-12 session S, with `WW_IDLE_OWN_OUTPUT=1` beside the eight flags below; before it `white-whale:32cd104` since session R, same settings as session Q; before it `white-whale:cc596d8` since session Q, with `WW_SPEC_VERIFY_SPLIT=64` beside the seven flags below; before it `white-whale:70dfce5` since 2026-12-11 session P; same settings and outputs as `white-whale:a4421c3`, since 2026-12-11 session L, with `WW_COLD_RESIDENT_FIRST=1` and `WW_PREFIX_TURN_STEPS=1`; before it `white-whale:a56ac98` since session J, same outputs and settings as `white-whale:79e7cbe`, which was main `c3a6c8e5` = `d791533e` plus `perf/shared-prefix-dedup`, production `WW_PREFIX_SHARE=1` (concurrent prompts with a common prefix compute it once; boot-only; rollback: drop the variable and restart, or `white-whale:e7f7602`) and `WW_THINK_STYLE=none`; `e7f7602f` = `28ff1bce` plus `WW_THINK_STYLE` (engine default `none`); `28ff1bce` is bit-identical to `aa5341d` with the adaptive draft `WW_SPEC_SAMPLING_ADAPTIVE_TAU` unset (measured, not promoted) and session E's policy flags at their defaults (`WW_SPEC_ACCEPT` exact, `WW_THINKING_TEMPERATURE` unset); rollbacks `white-whale:79e7cbe`, `white-whale:e7f7602`, `white-whale:28ff1bc`, `white-whale:aa5341d`, `white-whale:31c2377`, `white-whale:da0c298`, `white-whale:013676d`, `ds4-flash-rs:api-efaf4ca`, `ww-env-6c3a5e2`) with `WW_SPEC_SAMPLING=1` (exact speculative sampling for temperature > 0 requests; greedy outputs unchanged, [session C](reports/session-c-20261210.md)) and `WW_PREFIX_GRID=1` (prefix restores at chunk multiples, `g1-` snapshot namespace beside the legacy one in one LRU; rollback: drop the variable and restart), and `WW_HEAD_PARALLEL_MIXED=1` since 2026-12-11 (head-parallel prompt attention also in steps with active decoders: a request's greedy text no longer depends on concurrent decode, fresh C3 = solo per client 12/12; rollback: drop the variable and restart, [head-parallel mixed](reports/head-parallel-mixed-20261211.md), [identity](reports/identity-concurrency-20261211.md)), r82's engine code and settings with the `WW_*` environment names, the direct harness API, the White Whale names and the default-off spec probe / gate levers, bit-identical at temperature 0 to `tp2-r82-20261208` ([app baseline](reports/app-baseline-20261209.md)) ([env validation](reports/ww-env-validation-20261209.md), [direct-API validation](reports/direct-api-validation-20261209.md), [rename switch](reports/rename-switch-20261209.md)); prefix tier `~/.cache/white-whale/prefix`; `ds4-flash-rs:latest` still points at r82.** History in one sentence: production went from `tp2-peer-cache-fence-20261204` (Xid 31 not qualified) through `tp2-r68-lse-fix-20261205`, `tp2-r68b-20261205`, `tp2-r68c-20261205` and `tp2-r68d-20261206` to the `tp2-rNN-<date>` images of the promoted rounds up to `tp2-r82-20261208`; each round's entry below has its numbers and rollback image (the full former status paragraph is in `git show a390616:benchmarks/experiment-ledger.md`).

**Research history.** Rounds 44 and 45 retained the production expert placement and idle-prefill cap. Rounds 46–49 measured a cold shared-prefix gain and repaired CUDA lifetime gaps. Round 50 found a memory dip on initially successful scratch allocations. Round 51 protected large plain scratch allocations on both frozen Pi fixtures. Round 52 reproduced the cold-prefix benefit and captured pressure on smaller allocations during live edits. Rounds 53–54 found a substantial tool-return latency gain from earlier snapshots, but the live lookup changed greedy tool choices. Round 55 reproduced the change with an in-memory split and traced the tool decision to two shape-sensitive compressor projections on one exchange. Round 56 prevented the observed frozen-replay scratch OOMs and passed six live task grades, but the 2 GiB configuration missed one long-decode comparison. The 1.5 GiB follow-up passed both frozen memory workloads and missed reasoning parity on one response. Round 57 measured a reproducible streaming stall during simultaneous cold prefills on Round 43. Round 58 reduced this stall to about 1.31 seconds at both contention levels. Experiment queue: retired 2026-12-09 (`git show 57a1834:TODO.md`)

## Open items (2026-12-09)

Replaces the open list of the retired TODO (`git show 57a1834:TODO.md`, §c). None is required; one line each, with the source.

- **C6 decode plateau (added 2026-12-16, [session decode-matrix](reports/decode-matrix-20261216.md)).** On the distinct-module code edits the aggregate stops growing after C5 at ~25k–~400k (C6 −4.1 to +0.6 % of C5; per client −12 to −16 %). Not investigated: where the sixth sequence's step time goes (step timing per batch size on the matrix fixture would show it).
- **Re-measure arrival prompt order on the current prefix tier (added 2026-12-15, [session cmp-1214](reports/final-native-vs-vllm-20261215.md)).** On the six-client 404k prime the first client waits 180.0 s on White Whale (round robin) against 37.7 s on vLLM, with the last first token at 180.2 against 186.3 s: prompt order, not prefill speed. `WW_PROMPT_ORDER=arrival:short=32768` (runtime-switchable) gave 30.9 / 107.0 s first / mean with identical outputs but cost the first warm C6 wave 3.9 % ([session W](reports/session-w-20261213.md)) / 1.9 % and the closed-loop user-turn median +0.6 / +0.7 s ([session X](reports/session-x-20261213.md)). Eviction changed since (`chain`, queue pins): a runtime bracket rr / arrival on one primed 1214 engine (prime, first warm wave, closed-loop agent turns) decides it.

- **The 1214 pack: GPU-validated and in production 2026-12-15 ([session pack-1214](reports/session-pack-1214-20261214.md), branch `session/pack-1214-20261214`, not merged).** Gates pass; references re-recorded and confirmed; `WW_SPEC_K_SOLO=6` and `cold-planning-1214.json` promoted. Open: (1) VRAM floor in prompt phases 0.2–0.9 GiB free against the 1.4 GiB target (no failed allocation; bracket `WW_MOE_HEADROOM_MIB` / `WW_MOE_CACHE_GIB` if the target applies); (2) production runs from the worktree `/tmp/ww-1214` until the merge (then `tools/ww up` from the updated production checkout) and the model-cli template still names the 1017 path (pack note, workstation roll steps 2–5); (3) promote `white-whale:9a40c5e` and tag `v0.2.0` at the merge; (4) three GPU tests fail on 1214 (`cuda_mixed_requests_finish_around_an_invalid_kv_session`, `deferred_decoder_rebuilds_every_target_and_draft_checkpoint`, `peer_staging_boundary_preserves_expert_outputs`): run main's test binary on 1214 to separate code from weights; (5) the unfiltered `tools/test_gpu.sh` rewrites API fixtures; (6) `A1_TURN1` recorded on one boot only; (7) the confidence policy at width 6 and `WW_SPEC_K` at `K_SOLO=6` not measured; (8) no vLLM comparison on 1214. **(8) closed 2026-12-15 ([session cmp-1214](reports/final-native-vs-vllm-20261215.md)):** White Whale leads every decode row (C1 / C6 404k +12.5 / +35.8 %), vLLM now leads cold single-prompt prefill (+10 to +18 % for White Whale) at the 225 W CPU cap, planning (−1.5 to −20.2 %) and tool turns; quality equal. **2026-12-15 ([session pack-1214-inv](reports/session-pack-1214-inv-20261215.md)):** (4) resolved: not 1214 regressions (the `1017-pack` binary fails them identically); two stale tests and the mixed test's reference fixed, plus a pre-existing first-forward defect (`3e745e5a`; production unaffected through the boot warm-up); (6) resolved: `A1_TURN1` frozen; (1) measured: no `WW_MOE_HEADROOM_MIB` / `WW_MOE_CACHE_GIB` setting reaches 1.4 GiB in prompt phases (transient buffers recovered with a fixed 64 MiB margin); 1536 MiB lifts decode phases to 1.50–1.55 GiB at flat speed, 79 GiB costs +15–18 % misses; production unchanged. New: build `v0.2.0` from a commit with `3e745e5a`; decide whether the 1.4 GiB target covers prompt phases (then a configurable transient margin). **2026-12-15 ([session transient-headroom](reports/session-transient-headroom-20261215.md)):** the configurable floor exists (`WW_TRANSIENT_FLOOR_MIB`, off): 2048 keeps ≥ 1.5 GiB in every phase but one 714 MiB sample at +21.5 % cold-prime / +13.8 % coding-prime wall time, 1536 ≥ 1.0 GiB at +20.7 % / +9.1 %, 768 barely moves it; not promoted. Open: decide the target (decode only, met; or prompts too, at that cost); a cheaper wait (the short device's deferred frees only) or something evictable in prompt phases would be the next attempt. **(1) closed 2026-12-15 (operator's decision, [review A1](../docs/notes/review-transient-floor-and-draft-pinned-2026-12-15.md#a1-medium-the-records-do-not-state-the-decision-and-keep-it-open)):** the 1.4 GiB target applies to decode phases only (met by `WW_MOE_HEADROOM_MIB=1536`); prompt phases recover by design (no failed allocation on 1017 or 1214); the floor ships default 0, 768 (+2.4 % cold prime) is the cheap setting if other work ever shares the inference GPUs. The cheaper wait and a prompt-phase evictable set stay ideas ([note §6](../docs/notes/transient-headroom-2026-12-15.md#6-follow-ups-not-built)), not open items.

- **2026-12-13 review fixes: rolled 2026-12-13 23:20 PST ([session AD](reports/session-ad-20261213.md)).** `white-whale:4c1fe9e` (origin/main `4c1fe9e6`) passed G-0 / G-1, the API, native, hop / verify and restore gates and is production (promoted, not rebuilt; healthy at 70 s, 102 runtime flags served, chat through LiteLLM verified). Not run on a GPU: the taken-port and injected-sticky-fault liveness gates, the forced-refusal restart-and-restore check, the disk-touch check, the next-boot `tmp_files_removed` after a clean stop. The first production boot of the new image misses the prefix tier once (prompt-path epoch).

- **Runtime-switchable flags (merged 2026-12-11, `feature/runtime-flags` + fixes; [audit](../docs/notes/runtime-flags-2026-12-11.md), [review](../docs/notes/runtime-flags-2026-12-11-review.md), MERGE-with-fixes):** 15 more flags flip through `/admin/flags` (57 in total; 291 stay boot-only with reasons per group); harness `plan1` phase, per-arm phases, `warm_bracket.py flip`. Rule ([CONTRIBUTING](../CONTRIBUTING.md)): new flags are runtime-switchable by default. **GPU identity checks ([session J](reports/session-j-20261211.md#runtime-flag-identity-checks-runtime-flags-note-6)):** one boot at non-production values, all flipped together to production: planning greedy hash and decode steps (5,973 / 6,728) = a cold production boot, for `WW_CONFIDENCE_POLICY` none→prod, `_SOLO` cap:3→unset, `WW_ADAPTIVE_LOOKUP` 0→1, `WW_OUTPUT_LOOKUP` 0→repeated, `WW_C1_OUTPUT_CONSENSUS`, `WW_EXTEND_REPETITION`, `WW_CONFIDENCE_TRACE`, `WW_LOOKUP_K` 32→128 and `WW_PROMPT_LOOKUP` 1→0→1 on a lookup boot (0→1 on a lookup-off boot is refused by design); `WW_IDLE_TOOL_PREFILL_MAX_TOKENS` and the share window/floor only as output/steps (their paths do not run at C1 with a 40k history); `WW_PREFIX_TURN_STEPS` 0→1 = a cold flag-on boot (2/2) with 409 while busy. **Session K ([report](reports/session-k-20261211.md#runtime-flag-identity-head-parallel-and-share-flips-on-the-held-boot)):** `WW_HEAD_PARALLEL_PREFILL` / `_MIXED` 1 → 0 took effect (0 head-parallel layers on 14/14 chunks over 128 rows) and 0 → 1 reproduces the boot's text on a fresh C3 first pass wherever the prompt path is equal (5/5 requests, 20 head-parallel layers again); `WW_PREFIX_SHARE` flipped and read back, but inert on that fixture. **Open:** the share flip on the session G share fixture, the r82 digests after the flips, and the idle-cap and share-window flips on fixtures where they act. In production since session J (`white-whale:a56ac98`).
- **Full vLLM re-comparison (session V): done 2026-12-14 with two runs per engine** (user's decision; [report](reports/final-native-vs-vllm-20261214.md)). Open: (1) vLLM's prefill rows ran with its Engram tables mostly out of the page cache (2.4 % cached in V2); a vLLM prefill comparison at a stated warm cache, and what evicts the tables during a vLLM run, are not measured. (2) A third run per engine was not taken (N3 complete, outside the tables; V3 stopped).
- **Decode-priority prefill interleave (`WW_PREFILL_INTERLEAVE`, branch `perf/prefill-interleave` 916c417c, unmerged, parked; measured in session F):** layer-sliced prompt chunks interleaved with decode steps. Measured at ROWS 1024 on planning C3 (same text): per-client decode −0.5 %, the prefill-overlapped bin −0.5 %, TTFT of prefilling requests +12 %; 45–58 % of chunks fall back to whole-chunk. The GPU identity test passes (6 pauses, 4 checkpoints) but needs the production env and an unset `WW_PREFIX_DIR` (the plan's `test_gpu.sh` command fails as written); with the flag on 1 of 12 C3 task hashes differed from the flag-off arm (decode-side, unsliced request): fix the test runner and locate that difference before any reuse ([session F](reports/session-f-20261210.md#c-decode-priority-prefill-interleave-measurement-only)).
- **Prompt-path identity across concurrency: closed by `WW_HEAD_PARALLEL_MIXED=1` (2026-12-11).** Prompt chunks
  now take the head-parallel split whether or not another session decodes, so fresh planning C3 = solo per client
  (12/12) and fresh prompts during a 6-client wave = solo (12/12). Left open: the gathered path (used only when the
  split cannot run: one span over 128 rows, `head_parallel_ready`, no replay window) is still not bit-identical to the
  split; it still serves the chunks the split does not take (≤ 128 rows, several spans, a replay window), the same
  way solo and concurrent. A model-free GPU layer test at production flags (`WW_O_BF16`, split `wq_b`, grouped `wo_a`)
  would locate the difference.
  Session F's interleave hash difference is probably the same gate (untested)
  ([report](reports/head-parallel-mixed-20261211.md)).
- **Shared-prefix dedup: promoted 2026-12-11 ([session G](reports/session-g-20261211.md)).** Six concurrent cold 25.6k edits: slowest first token 12.4 → 3.4 s (vLLM 2.7 s). Left open: `dropped` / `forget_share_point` never ran on the GPU (both fixtures' shared extent was the leader's own checkpoint); the plan's follow-ups (window 500 ms with a slow leader, long shared prefix with distinct tails, arrival order with share).
- **Arrival-order v3a re-test with the r82 settings: done in [session W](reports/session-w-20261213.md)** (X1a / X1b: first warm C6 wave −9.2 %, 3 of 6 snapshots from disk); the larger `WW_PREFIX_RAM_MIB` arm was dropped in the burst-order round 2 line below (no host headroom) ([r82](reports/r82-prefill-kernels-20261208.md)).
- **Burst order round 2: measured in [session X](reports/session-x-20261213.md) (2026-12-13, [note §10](../docs/notes/burst-ttft-and-share-extents-2026-12-13.md#10-measured-2026-12-13-session-x)):** `WW_PREFIX_EVICT=chain` promoted (rr: first warm C6 wave +6.2 %, wave-1 6/0 from RAM, every `chain` boot keeps all six `last_prefix` as the replay predicts). Open: (1) **Protect hand-over: fixed, GPU re-test pending** (2026-12-13, branch `fix/chain-store-supersede`, [note §11](../docs/notes/burst-ttft-and-share-extents-2026-12-13.md#11-correction-why-protect-failed-and-the-fix-2026-12-13-cpu)). The cause was not chunk-multiple supersession (the engine keys and supersedes per 64-token block) but the replay's restore releasing the protection before the image is stored; the essays replay reproduces all 270 essay restore tiers of the nine boots with that model. Fix: a restore keeps the protection. Predicted for P: essays pass 2 3/3 from RAM (session X 0/6), C6 wave 1 6/0. Re-test arm: [plan §8.5](harness/plans/burst-order-bracket.md#85-re-test-rr--chain--protect-on-the-fixed-image-plan-2026-12-13); `WW_PREFIX_PROTECT_LAST` stays off until it passes. **Re-tested in [session AA](reports/session-aa-20261213.md) (2026-12-13, R1 P1): not promoted.** The fix works for the essays (pass 2 3/3 RAM/disk, 0.79 s; session X 0/6) and the C6 wave is flat (+0.5 %, 6/0), but the own-output check fails as before: image hits 4 vs 5, fallbacks from disk 11 vs 2, user turns +0.36 s mean (texts 28/28 equal); P keeps 37 own-output stores out of RAM (R 0). Six protected ~370k `last_prefix` entries leave no room for the next image. Reopen: protection that ends when the conversation's next image is stored, or a cap on protected bytes; own-output check first. (2) **Own-output images at six ~370k sessions:** only 5 of 15 next turns restore their image under `oldest` and `chain` (6 GiB tier); candidates: keep unconsumed images ahead of consumed `last_prefix` copies, or the context-restore note's E3. (3) **FCFS + `chain`:** first warm wave now −1.9 % (passes), prime 31.9 / 108.7 / 186.4 s; the agents-probe worst short turn is 1.06 × / 1.34 × rr and the closed-loop user-turn median rises 1.71 → 2.29 / 2.42 s while the greedy ~370k own-output fixture is faster (tool −1.5 s, user −0.6 to −0.8 s): needs a short-bypass limit above `burst=2` or the two-class priority hint (note §3), then block 3 again. (4) B1 with turn clips on the GPU (CPU simulation only).
- **Arrival-order v3a re-test with the r82 settings: done in [session W](reports/session-w-20261213.md)** (X1a / X1b: first warm C6 wave −9.2 %, 3 of 6 snapshots from disk); the larger `WW_PREFIX_RAM_MIB` arm is in the burst-order round 2 line below ([r82](reports/r82-prefill-kernels-20261208.md)).
- **Restoring six cached ~401k contexts: promoted in [session Y](reports/session-y-20261213.md) (2026-12-13; [note §8–9](../docs/notes/context-restore-400k-2026-12-13.md#9-session-y-measured-2026-12-13)).** Pass 2 2.46 / 2.95 → **0.82 s** with `WW_PREFIX_RESTORE_ASYNC=1` + `WW_TOKENIZER=fast` (vLLM 1.45 s; all-warm floor P3b 0.69–0.71 s). Left open:
  - **Queue-time RAM hits can be evicted before admission: built 2026-12-13 as `WW_PREFIX_QUEUE_PIN` (branch `feature/restore-direct`, CPU only, [note §10.2](../docs/notes/context-restore-400k-2026-12-13.md#102-ww_prefix_queue_pin)).** A1 had 2 synchronous fallbacks (`sync_reads` 2): prompts whose `last_prefix` was in RAM at queue time lost it to the images the async reads inserted. The pin holds the RAM hit (and its sidecar) from queue time to admission, ≤ 3/4 of the tier; a unit test at key block 64 reproduces A1's two fallbacks without it and none with it. GPU arm Q: [plan round 3](harness/plans/context-restore-bracket.md#round-3-o_direct-reads-and-queue-pins-featurerestore-direct-2026-12-13). **Measured in [session AB](reports/session-ab-20261213.md) (2026-12-13, [note §11](../docs/notes/context-restore-400k-2026-12-13.md#11-session-ab-round-3-measured-o_direct-reads-killed-2026-12-13)): exercised, not judged.** Control and D each had one synchronous fallback, Q none (`evictions_refused` 4, `held` 0), but Q ran with the direct reads (pass-2 last TTFT 58.6 s). Reopen as its own arm on the control boot. **Promoted in [session AC](reports/session-ac-20261213.md) (2026-12-13), alone on the control:** synchronous fallbacks 1 / 0 → 0 / 0, pass 2 0.77 / 0.83 s against 0.81 / 0.81 s, hashes and C6 unchanged.
  - **O_DIRECT disk restores: built 2026-12-13 as `WW_PREFIX_RESTORE_DIRECT` (same branch, [note §10.1](../docs/notes/context-restore-400k-2026-12-13.md#101-ww_prefix_restore_direct-ww_prefix_restore_chunk_mib-ww_prefix_restore_hash_threads)), measured on the CPU bench only.** Cold 721 MB XXH3 snapshot 197 → 53.5 ms (4 workers x 64 MiB), six at once 495 → 335 ms (drive-bound, ~13 GB/s); SHA-256 files 335 → 293 ms (hash-bound: the digest is sequential, so the "hash threads" are read workers). Estimate for pass 2: 0.82 → ~0.72–0.78 s. GPU arms D / Q in plan round 3. **Killed in [session AB](reports/session-ab-20261213.md) (2026-12-13, [note §11](../docs/notes/context-restore-400k-2026-12-13.md#11-session-ab-round-3-measured-o_direct-reads-killed-2026-12-13)):** in the engine the direct reads take 0.22–12.2 s (D), up to 58 s (Q) and 47 s (D with 2 hash threads) against the control's 0.15–0.17 s buffered reads; essays pass-2 last TTFT 0.83 / 58.6 / 47.6 s against 0.81 s; hashes, C6 and the fallback / failure counters fine. Reopen only with direct reads limited to non-resident files. `WW_BOOT_DIRECT` (audit lever E) reasoned, not built (note §10.3: large buffered reads give most of it, 7.5 vs 9.0 GB/s).
  - **Pinned asynchronous install (note rank 4):** `target_gpu_install_ms` 31 / 58 / 89 ms (min / median / max) per ~401k context, at the ≥ 25 ms threshold; the remaining 0.12 s above the P3b floor is the serial tail steps plus installs.
  - **E3** (prefix tier borrows unused live-tier RAM): design only (note §8.4); measure the M arm (`WW_PREFIX_RAM_MIB=16384`) before building.
  - **`WW_AGENT_TEXT_CACHE_MIB=128`:** not promoted (~10 ms per prompt over the fast tokenizer); reopen if `WW_TOKENIZER` goes back to `hf`.
  - **C6 in the async arms +4 to +8 % over the SHA-256 controls:** not isolated; possibly the persist threads' SHA-256 hashing beside the CPU-expert pools. A paired C6 run `WW_PREFIX_CHECKSUM=sha256` vs `xxh3` would settle it.
- **Native (`target-cpu`) build variant: allowed since 2026-12-13 when the host supports it and a side-by-side measurement shows a significant end-to-end gain** (user rule; supersedes the 2026-12-11 "no CPU-specific build"). Knob: `WW_TARGET_CPU` on `deploy/build-image.sh` / `deploy/Dockerfile.source`, image label `io.whitewhale.target-cpu`; the default and published images stay portable. Candidates: the disk-restore checksum (compile-time-feature hashes such as gxhash next to runtime-dispatch blake3 / xxh3; measured two-column on `feature/restore-offthread`); nothing on the decode path (launch/wait-bound, [round-2 note](../docs/notes/planning-gap-round2-2026-12-13.md)). Promote only on a measured gain outside the noise band on a user-visible metric, recorded with both columns.
- **Host algorithm swaps after the checksum (listed 2026-12-13, none built):** (1) **Prompt tokenisation: built, CPU-measured 2026-12-13 ([note](../docs/notes/tokenizer-fast-2026-12-13.md), branch `feature/tokenizer-fast`, not merged).** The listing's premises were wrong: HF runs the splits on Oniguruma, not `fancy-regex`, and the regex search is only 27–37 ms of a 270–407 ms encode per 1.4 MB (the rest is HF's offset bookkeeping); the 400k prompts are one segment each, so rayon over segments gains nothing (essay 378 vs 383 ms). Built `WW_TOKENIZER=hf|fast|parallel` (runtime, default `hf`): own scanners + a port of HF's BPE loop; essay prompt 337–407 → 7.8–9.1 ms (`fast`), 1.8–2.1 ms (`parallel`, 8 threads); ids identical on every fixture, 1,111,110 exhaustive edge strings and 200,000 random samples; kitoken exact but 108 ms, tiktoken-rs with one combined regex not exact. **Next:** engine `cargo test` (build gate), then the `prepare_ms` read-out in the [context-restore bracket](harness/plans/context-restore-bracket.md) (C2 / M2 flip; estimate 0.49–0.52 → ~0.09–0.18 s), then default `fast`. (2) **Live-KV swap images** (`src/swap.rs`): the same SHA-256 on write and read as the prefix tier had; switch to the `WW_PREFIX_CHECKSUM` algorithm (rarely hit: only when a live request's KV spills to disk). Not worth a swap: request JSON parsing (serde_json, ~10–20 ms per 2.4 MB body), std `HashMap` hashing (µs per step; the decode host time is launches and round trips, [round-2 note](../docs/notes/planning-gap-round2-2026-12-13.md)), snapshot compression (KV bytes compress poorly; the read already hides the hash).
- **PCIe / NVMe bandwidth audit (CPU 2026-12-13, [note](../docs/notes/pcie-nvme-bandwidth-audit-2026-12-13.md); micro-benchmarks run in session Z):** per copy the GPU links run at the Gen5 x16 practical rate (13.32 MB expert uploads 56.1–56.9 GB/s from pinned memory, multi-MB peer copies ~56 GB/s), but each link is busy only 3–6 % of a C1 decode window (latency-critical bursts; exposed miss fetch 0.63–0.78 ms per step); more copy streams, copy engines or NUMA pools cannot help. Under-used: disk restores 1.4–1.7 GB/s (~12 % of the Gen5 x4 drive; serial read + SHA-256), boot loads 2.8–3.1 GB/s, snapshot installs 11–26 GB/s pageable, drafter expert misses 30 GB/s (two synchronous pageable copies: `Layer::Draft` is not in the cold plan), cold ring ~66 % during narrow-step MoE, Engram faults at queue depth ≤ 24. **Micro-benchmarks run in [session Z](reports/session-z-20261213.md) (2026-12-13):** pinned H2D / D2H 57.5 GB/s (engine 56.6–56.8), pageable 31–43, peer 56.5 / 106.7 both ways, 2 copy engines, 2 streams no gain, both GPUs 114 GB/s; tier read today 458 ms per 722.8 MB (1.58 GB/s) vs O_DIRECT 14.3 GB/s + 8-thread chunk SHA-256 17.3 GB/s (**A supported**, ~50–90 ms); cold ring per-expert events −0.20 ms and copies over attention −1.18 ms at 18 experts (**B(a) survives, B(b) largest**); drafter miss pinned 232 vs 344–544 µs but 0.08 per planning step (**C small**, ~0.01–0.03 ms); pinned 64 MiB install ring 26 GB/s < sync pageable 29.7, `cudaHostRegister` 46 ms per install (**D killed**; only register-once of RAM-tier entries left, −12 ms per context); `/mnt/models` O_DIRECT 9 GB/s vs buffered 7.5 (**E holds**, boot is fault/pack-bound); Engram QD 24 → 64 285k → 535k IOPS (**F holds**). The cold-prompt nsys capture is still open. Original plan: run `benchmarks/micro/pcie-bandwidth-20261213.cu` and `nvme-tier-io-20261213.py` (≤ 10 min each) and one cold-prompt nsys capture through `nsys_memcpy.py`; then, ranked: restore-offthread + O_DIRECT reads (queued), drafter misses pinned (new, C1 +0.2–1 %), per-expert cold-ring events (new), pinned install (queued), O_DIRECT boot loads (−40 s per boot), Engram at drive queue depth, tier writes without page-cache residue.
- **Pinned drafter experts (audit lever C): built 2026-12-15, CPU only, GPU pending (branch `feature/pinned-draft-experts`, [note](../docs/notes/pinned-draft-experts-2026-12-15.md)).** An optional `draft` list in the cold plan pins drafter experts at boot; their slot uploads take the asynchronous pinned copy instead of two synchronous pageable copies (same bytes; absent list = no change). The recorded 1214 data does not separate drafter misses (expert statistics were backbone-only; `expert_cache.misses` mixes both, 2.9–4.4 per planning step in total). New: `WW_EXPERT_STATS` `draft_misses`, `/metrics` `decode_moe.draft_uploads_*`, `make_plan.py --base` (default 128 experts, 1.70 GB pinned). Open: stats boot, `plans/cold-planning-1214-draft.json`, `cuda_pinned_draft_experts_match_pageable`, then control vs draft plan boots ([note §5](../docs/notes/pinned-draft-experts-2026-12-15.md#5-gpu-plan-not-run)). **Closed 2026-12-15 ([session cmp-1214](reports/final-native-vs-vllm-20261215.md#part-1-pinned-drafter-experts)): measured flat, not promoted.** Drafter misses per step 0.04–0.10 (planning), 0.25 (C1 404k), 1.49 (C6 404k); the draft plan cut pageable drafter uploads ~95 % in planning and the coding guard (63–69 % in the C1 / C6 arm phases) with identical outputs and every step within 0.04 ms of the controls' mean. `cold-planning-1214-draft.json` stays bundled, unused; reopen trigger in the [note](../docs/notes/pinned-draft-experts-2026-12-15.md#6-measured-2026-12-15-session-cmp-1214).
- **Burst TTFT order and sub-chunk share extents (CPU design 2026-12-13, [note](../docs/notes/burst-ttft-and-share-extents-2026-12-13.md), [plan](harness/plans/burst-order-bracket.md); merged 2026-12-13 with review M1 and the clip-aware share simulation; GPU in [session W](reports/session-w-20261213.md): `WW_PREFIX_SHARE_EXTENT=step` promoted, arrival order + `burst` eviction not promoted; design text as it stood before the build, [note §7](../docs/notes/burst-ttft-and-share-extents-2026-12-13.md#7-built-2026-12-13-branch-featureburst-order)):** flags as built: runtime `WW_PROMPT_ORDER`, `WW_PREFIX_EVICT=oldest|burst` (+ `_BURST_S`), `WW_PREFIX_SHARE_EXTENT=chunk|step`, the masked-step share window (no flag). FCFS (`arrival:short=32768`, pins off) predicts 30.5 / 106.9 / 183.8 s for the prime against vLLM's 49.1 / 159.1 / 269.1 (rr 180.3 / 181.0 / 181.2). r81/r82's wave-1 loss is RAM-tier retention (staggered stores send the earliest prompts' `last_prefix` to disk: 3 predicted and measured), so `WW_PREFIX_EVICT=burst` (shallowest position first inside a burst) should hold wave 1 within ±3 %. Share extents at any common cold step end (`WW_PREFIX_SHARE_ENDS`; the six edits share `last_prefix` 25,600): 3.44 → ~2.5 s modelled. The share window must not age while arrival order masks the leader. Supersedes the v3a re-test line below once run.
- **Prompt indexer mode 8 vs 9:** a second sample (one run each, 185.9 against 187.5 s) ([r82](reports/r82-prefill-kernels-20261208.md)).
- **EP expert balance across GPUs:** ~1–2 s on the prime ([r82](reports/r82-prefill-kernels-20261208.md), [prefill profile](../docs/notes/prefill-profile-2026-12-08.md)).
- **Decode expert balance (planning-gap rank 4; CPU design and build 2026-12-12, `feature/expert-balance`, not merged; [note](../docs/notes/expert-balance-2026-12-12.md), [plan](harness/plans/expert-balance.md)):** session O planning C1: the GPUs' expert chains end 49 µs apart per layer pass (1.93 ms per traced step, the owner waiting 1.22 ms of it), 79 % of the job spread per step; the hot set is parity-partitioned, so nothing moves today. Static re-partition (−0.12 ms ideal) and owner swap (−0.09) are below the kill line and change prompt bits (peer pre-reduce). Built: `WW_BALANCE_PLAN` (boot-only replicas of hot experts on both GPUs, `tools/make_balance_plan.py`) + `WW_EXPERT_BALANCE` (runtime, idle-only; replicas placed on the lighter GPU per pass; exact by the rank-slot combine), counters `expert_jobs_dev0/1`, `expert_ms_dev0/1`, `hop_wait_ms`. Modelled −0.20 / −0.34 ms per traced step at a 10 / 20 % movable job share. GPU pending: `WW_EXPERT_STATS` (kill below a 10 % covered share at 1 GiB per GPU), `cuda_expert_balance_identity`, warm bracket. **Measured in [session Q](reports/session-q-20261212.md), not promoted:** exact (identity incl. fused collect and two sessions); 1 GiB plan route share 0.172, job share 0.111 / 0.131; planning C1 T = 1 B −0.13 / +0.03 ms, B2 −0.14 / −0.08 ms against the neighbouring controls (gate −0.15 at both seeds missed at seed 1000); C3 no verdict. Reopen with a larger share (2 GiB plan, M1 control with the plan boot's phases) or a trace showing the owner wait falls ([note §7](../docs/notes/expert-balance-2026-12-12.md#7-measured-session-q-2026-12-12)).
- **Engram `wkv` return issued a layer early:** ~1 s on the prime ([rebalance note §4.4](../docs/notes/prompt-owner-rebalance-2026-12-08.md)).
- **PDL on the decode chains (`WW_PDL`; **promoted** in [session U](reports/session-u-20261213.md): `WW_PDL=1` in production on `white-whale:e2b992d`; lean build merged default-off 2026-12-13 after session T; measured in [session R](reports/session-r-20261213.md) and [session T](reports/session-t-20261213.md)):** the attribute is honoured on the legacy decode stream, also while a blocking prompt-lane stream is busy (not across a lane kernel enqueued between two decode kernels); exact (identity test with a discarded first pass; every bracket hash); planning C1 T = 1 −0.513 / −0.361 ms (seed 1000) and −0.424 / −0.390 ms (seed 20261210) per step, +2.1 to +3.0 %; C1 404k −0.4 ms, `plan1` +2 %, mixed flat; ~2,485 attributed launches per step, `pdl_refused` 0. **Merge gate fails:** the image at `WW_PDL` off costs C1 404k +0.24 ms, `plan1` −1.5 % against `main` (review M1 estimated 10–30 µs). Next: compile the check mode only into test builds (review M1), step 2 again, the racecheck (recipe fixed), then the gated image at `WW_PDL=1` against `main`; stage 2 scope after that. Earlier model: −0.16 to −0.52 ms, dispatch-only ([C1 launch removal](../docs/notes/c1-launch-removal-2026-12-08.md)). **Lean build (`review/pdl-lean-rebased` `a9ff8c8f`, review `docs/notes/pdl-lean-2026-12-13-review.md` on `review/pdl-lean`) measured in [session T](reports/session-t-20261213.md):** flag-off cost gone (C1 404k +0.43 %, C6 −0.16 %, 25k +0.60 %, `plan1` −0.04 % against the production boots: inside their range ±0.3 %); identity passes on a `pdl-check` build (0 / 1 / check / 0); racecheck killed after 20 min of model load at `MemAvailable` 9 GiB (infeasible at full model size here); held bracket: `plan1` +1.4 to +1.7 %, C1 404k −0.1 to −0.3 ms, a `WW_EXPAND_PREPARE_V2` flip while armed clean; planning C1 T = 1 seed 1000 −0.356 / −0.201 ms, **+2.24 / +1.27 %**: the ≥ +1.5 % gate against both controls fails on the closing side (+1.76 % against their mean). **Merged default-off after session T** (plan L4), with review F2 option 2: `mix_update` triggers right after its wait (`EARLY_TRIGGER` annotation in the static check), PDL instantiation +355 → +2 instructions, plain instantiations still 106 / 106 SASS-identical to `main` ([note §9](../docs/notes/pdl-decode-2026-12-12.md#9-lean-flag-off-path-2026-12-12)). **Session U (promoted):** one held boot of `white-whale:e2b992d` at production settings, C P C P C per seed: planning C1 T = 1 +1.87 / +1.91 % (seed 1000: C 165.0 / 165.8 / 166.1, P 168.5 / 169.2 tok/s) and +1.83 / +1.87 % (seed 20261210: C 163.7 / 163.6 / 163.8, P 166.7 / 166.8) against the control average, step −0.30 ms; texts identical within each seed; 2,452 launches per step in P, 0 in C, `pdl_refused` 0. **Open:** the stage-2 scope (note §6: attention core, expert pass); a reduced-size racecheck.
- **Drafter retrain: absolute last resort (user decision 2026-12-10, revised the same day).** The shipped model files stay untouched; a reasoning-tuned head (new weight files beside the pack) is kept as the last option after every engine-side lever is exhausted: estimate 10–13 days, 26–43 h of production downtime, 2M-token pilot with a kill rule first ([plan](../docs/notes/reasoning-drafter-2026-12-10.md)). Done in session C: `WW_SPEC_SAMPLING` at T = 1 (promoted) and the released-vs-code head comparison (released head at most +0.01 accepted per step on planning: closed) ([session C](reports/session-c-20261210.md)). Done in session D: the prefix grid (promoted) and the multi-session ~50k measurement. Done in session F: the adaptive draft (not promoted: code +1.4 to +5.8 %, planning −1.1/−1.5 %) and lever 1 measured (prefill interleave, parked). Still to try: lever 2 (cross-home batched drafting).
- **Model-free racecheck harness:** racecheck on the full model is not feasible here (> 20 min per arm, 180–200 GB RSS) ([r80](reports/r80-prefill-round-20261208.md)).
- **Prefix grid follow-up:** `WW_PREFIX_GRID=1` is promoted (session D: 47/47 request hashes and 4/4 cold re-sends identical, crossing-turn TTFT 2.86 → 1.88/1.90 s). The idle-cap 65,536 arm is **rejected** (session F: hashes 47/47, but Σ TTFT 43.85 → 44.87 s and the other client's C2 TTFT p95 0.31 → 1.16 s; production keeps 32,768). Still open: a fixture that reaches the 61–98k crossing range. The C2 client 1 divergence between the 32,768 and 65,536 boots is explained by the head-parallel prompt gate, not the grid: grid off = grid on at fresh C3 12/12 ([identity](reports/identity-concurrency-20261211.md)) ([session D](reports/session-d-20261210.md), [session F](reports/session-f-20261210.md#b-prefix-grid-idle-cap-arm-ww_idle_tool_prefill_max_tokens-boot-only), [plan](harness/plans/prefix-grid-bracket.md)).
- **Agent-turn TTFT round 2 (CPU design 2026-12-11, [note](../docs/notes/turn-ttft-floor-and-own-output-2026-12-11.md), [plan](harness/plans/turn-ttft-round2.md); GPU pending):** the narrow-step floor is PCIe bytes: on 128–1,024-row steps MoE = −7.7 + 0.1806 ms per cold-plan expert read (135 steps, 74–76 GB/s over both GPUs), a ~512-row step = 294 ms = 242 MoE (1,410 cold reads, 18.8 GB) + 39 attention + 14 other. Wide groups stream every cold-plan expert through the ring even when an LFU slot holds it (`acquire_for_group` checks the plan first); ≤ 127-row steps use the slot copies, hence 109 ms at 64 rows vs 211 ms at 128. Next: **resident-first cold experts** (`WW_COLD_RESIDENT_FIRST`, expected bit-exact, same S8B kernel; the device-descriptor path already does it): ~512-row step 294 → 124–172 ms at an estimated 50–70 % residency, clip cost roughly halved; plus a VRAM-neutral LFU arm (`WW_COLD_RING=96 WW_MOE_CACHE_GIB=82`). Then re-bracket turn steps under a **session-level criterion** (paired chain Σ per session + one cold multi-turn start; turn steps would have scored −1.50 / −1.73 s per session, −15 / −24 %, i.e. pass, missing only the pathological 7-clip rule by 0.02 s on one half). Own output (user turns ~1.4–1.6 s re-prefill ~8k tokens the engine just generated): decode-written KV is not cold-identical (other kernel families), so reuse is a new output class (opt-in `WW_PREFIX_OWN_OUTPUT`, delta snapshot 6–20 MB per response, no GPU time; modelled all-class 0.20 s); the exact alternative replays `[B_k, E_k)` at idle with assistant-end clips (modelled 0.45 s at the fixture gaps, 0.25 s when the replay fits; session F p95 risk, `solo` mode). Recommended order: resident-first → turn steps re-bracket → exact end-clip replay → own-output snapshot as an opt-in arm with quality gates. **Resident-first built** on `feature/cold-resident-first` (CPU only, not merged; note §1.4): cause confirmed in the code (the pinned copy and a slot hold the same full-slot bytes and run the same `recipe_group` template; the cold-first order predates the static hot set and was never revisited); `WW_COLD_RESIDENT_FIRST=0|1|probe` (default 0, runtime-switchable idle-only, read per wide group); counters `cold_from_cache` / `cold_from_host` / `cold_host_resident` on `prefill-timing` and `/metrics` `expert_cache`. GPU gate 1 (bit-exact) and the phase 1 bracket pending.
- **Agent-turn TTFT below the grid (design 2026-12-11; `WW_COLD_RESIDENT_FIRST=1` and `WW_PREFIX_TURN_STEPS=1` **promoted** in [session L](reports/session-l-20261211.md) after session J's reject):** session L: narrow prompt steps 266 → 123 ms (bit-exact), planning tool turns 1.07 / 1.01 → 0.22 / 0.24 s median, sessions −2.4 to −5.3 s against production, every session-criterion rule passes. **Left open:** (1) `user` turns stay at 0.58–1.44 s median (vLLM 0.18–0.27); **(b) measured in [session N](reports/session-n-20261212.md), not promoted: see the own-output item below**; the round-2 note's option (b), the exact own-output replay with assistant-end clips (`WW_PREFIX_TURN_ENDS`, plan phase 2), then (a) the own-output snapshot as an opt-in arm; both **built** 2026-12-11 on `feature/own-output-prefix` (CPU only, not merged; [note §2.5](../docs/notes/turn-ttft-floor-and-own-output-2026-12-11.md#25-built-branch-featureown-output-prefix-2026-12-11-cpu-only-not-yet-on-a-gpu)): (b) as `WW_IDLE_OWN_OUTPUT=1|solo` (end clips with foreground stores there, idle replay of the rendered next prompt on its own cold stops, length stops included, no 32,768 cap or 512-token minimum, stores after each step), (a) as `WW_PREFIX_OWN_OUTPUT_KV=1` (delta decode-KV snapshot in its own key space, a new output class); GPU bracket = [plan phase 2](harness/plans/turn-ttft-round2.md#4-phase-2-separate-session-after-the-02-build); (2) closed in [session M](reports/session-m-20261212.md): turn-step references `A1_TURN1` (`warm_bracket.py`, used by `BOOT_ENV=WW_PREFIX_TURN_STEPS=1` boots), guards flat (prime −0.4 %, C1 +0.4 %, C6 −0.3 % per token, 25k −0.2 %); (3) the prompt-step attention floor (~45 ms of a 123 ms tail step) is now the next narrow-step cost. Session J: exact (restored = cold 4/4 + seeded, decode steps equal, quality 169 = 169 on multi-turn GSM8K) and complete (100 % of eligible tool turns restore at the previous `last_prefix`, tool tail median 497 / 508 rows, tool TTFT 1.24 → 0.59 s / 0.94 → 0.44 s mean, medians 0.35 s), but the paired chain gain is 0.278 / 0.341 s (bar 0.3 on both halves) and cold multi-turn prompts pay ~0.26 s per clip (K − KL +0.25–0.52 s; 7 clips +1.83 s solo). **Next lever: the per-step cold-expert floor** (every > 128-row prompt step reads ~1,300–1,700 cold experts from pinned host memory over PCIe, `src/moe.rs` `acquire_for_group`: ~0.23–0.31 s MoE regardless of rows; uploads / mallocs / `cap_*` ≈ 0, so no `WW_PROMPT_BUFFER_RELEASE` arm); with a cheaper narrow step, turn steps (and rank 2) are worth re-bracketing. Original design text: planning T = 1 turns cost 0.90–1.19 s mean (vLLM 0.21 s): 70 % recomputed tail (mean 7,518 rows: cold prefill runs `[last_compute, last_prefix)` as one step, so the previous request's stored `last_prefix` is never restorable), ~0.2 s wide-step floor (not the prompt-buffer release: review M2), restore ≤ 25 ms. Built: `WW_PREFIX_TURN_STEPS` (default off; cold steps also end at assistant starts in the last chunk, `WW_PREFIX_TURN_MIN_GAP` 1,024; clips in their own list, no new stores; DSpark sidecar read at a clip restore; idle tool replay on the same clips; turn-step key namespace; runtime-switchable on an idle engine) and per-step slot malloc / eviction counts in `WW_PREFILL_TIMING`. Modelled 1.03 → 0.58 s, tool turns 1.07 → 0.47 s (review numbers); the turn-end output replay re-modelled at ~0.37 s all-class (length stops excluded). Gates: flag off = `2bb91304ddcd`, restored = cold incl. a seeded T = 1 re-send, paired chain re-send for the TTFT bar ([note](../docs/notes/turn-ttft-sub-grid-2026-12-11.md), [review](../docs/notes/turn-ttft-sub-grid-2026-12-11-review.md), [plan](harness/plans/turn-ttft-bracket.md)).
- **Own-output reuse ((b) `WW_IDLE_OWN_OUTPUT=1` promoted 2026-12-12 in [session S](reports/session-s-20261213.md), round 5; [review](../docs/notes/own-output-2026-12-12-review.md); first measured in [session N](reports/session-n-20261212.md)):**
  - **(b) `WW_IDLE_OWN_OUTPUT` is exact** (restored = cold, decode steps equal).
  - **Real clients re-send exactly:** Claude Code 9/10, omp anthropic 11/12, every eligible turn hit.
  - **With a 2 s user think time:** user TTFT median 1.45–1.53 → 0.23–0.24 s, sessions −0.52 to −4.71 s.
  - **It loses for re-sends that do not match** (recorded chains +0.28 to +2.41 s per session; Codex never matches;
    omp's deepseek route re-sends an empty reasoning as `" "`) and gains little when the next turn comes at once.
  - **Next:**
    1. Queue a replay only after the conversation's previous rendering was matched (per-conversation confirm).
    2. Never hold an arrival for a replay step whose rendering its prompt does not extend; optionally an idle delay
       before replays.
    3. Treat `reasoning_content == " "` as empty.
    4. Re-bracket with the closed-loop user-delay protocol (`results/agents/session-n-20261212/p2/ud_app_build.py`)
       as the speed gate and the recorded chains as the cost gate.
  - **Round 3 built** (2026-12-11, branch `feature/own-output-r3`, CPU only, not merged;
    [note §10](../docs/notes/turn-ttft-floor-and-own-output-2026-12-11.md#10-round-3-built-branch-featureown-output-r3-2026-12-11-cpu-only)):
    items 1–3 above plus the RAM budget, behind the same flag. Per-conversation proof checked at admission by key
    (`unknown | matches | mismatches(n)`; `WW_IDLE_OWN_OUTPUT_FIRST`, default 0); replays whose largest cold step
    exceeds `WW_IDLE_OWN_OUTPUT_STEP_ROWS` (1,024) start only for a conversation still alone (cold steps are never
    split); `WW_IDLE_OWN_OUTPUT_RAM_WATERMARK` (50 %); whitespace-only reasoning renders empty; counters
    `skipped_by_reason`, `preempted` / `handoffs`, `waits`, `requests[].own_output_wait_ms`. Item 4 promoted into the
    harness (`turn_ttft.py closed-loop` / `closed-pair`, `turn_ttft.sh` steps `ud*`, `RESEND=`). GPU bracket:
    [plan phase 3](harness/plans/turn-ttft-round2.md#6-phase-3-round-3-separate-session-after-its-build).
  - **Round 3 measured in [session P](reports/session-p-20261212.md) (image `white-whale:70dfce5`), not promoted:**
    exact (KE restored = cold, GSM8K 169 / 190, guards flat); cost gates pass (Codex-like: 0 replays, 0 waits,
    ΔS −0.03 to +0.06 s; a drop-reasoning client beside an exact one: 0 waits; six sessions wall +1.1 %); speed gate
    fails (exact-client user median ≤ 0.30 s on 1 of 8 runs: E 0.24–1.22 s, W 0.57–1.55 s; 12 of 16 sessions −0.45 to
    −4.13 s, one +1.08 s from text divergence). Causes: a conversation's first re-send only proves it (half the
    fixture's user turns), and replays after 8,192-token length stops exceed `WW_IDLE_OWN_OUTPUT_MAX_ROWS` (16,384).
    `FIRST=1` = E (the alone exception needs proof). Next: `MAX_ROWS` 24,576, a fixture whose first turns end in
    tool calls, a request-matched session criterion; separately the turn after a length stop restores at 36,864 on
    both arms (~1 s).
  - **Round 4 built** (2026-12-11, branch `feature/own-output-r4`, CPU only, not merged;
    [note §12](../docs/notes/turn-ttft-floor-and-own-output-2026-12-11.md#12-round-4-built-branch-featureown-output-r4-2026-12-11-cpu-only)):
    `WW_IDLE_OWN_OUTPUT_MAX_ROWS` 24,576; the prompt proof (a conversation whose first finished prompt already shows a
    re-sent reasoning in a tool-call turn is credited before any re-send is checked; Codex never shows one; at most one
    wasted replay per linking conversation, and since review r4 F1 at most one unresolved hint engine-wide, so a
    client whose requests never link gets one; `/metrics` `own_output.prompt_proofs`); `app_build.py --tasks planning-tools`; the
    Codex-like client drops the frozen history's reasoning too; `turn_ttft.py closed-pair --matched` (per-request
    matched criterion). The restore at 36,864 after a length stop is the chunk grid (the next prompt crosses 49,152;
    its cold step [36,864, 49,152) has no end at the previous `last_prefix`), not a missing store; the replay covers it
    under the new cap. GPU bracket: [plan §7](harness/plans/turn-ttft-round2.md#7-round-4-separate-session-after-its-build).
  - **Round 4 measured in [session R](reports/session-r-20261213.md) (image `white-whale:32cd104`), not promoted:** exact (KE restored = cold, GSM8K 169 / 190, guards flat); review first check as predicted (`prompt_proofs` 2 per run, the turn-0 8,192-row replay, `replays_capped` 0; `HISTORY=0` and Codex-like steps 0); matched user-turn median on E 0.215–0.274 s against W 0.93–1.51 s in 9 of 10 exact-client runs (`udt1b` 0.63 s on two matched turns, its sessions pass the ΔS rule); six sessions −9.9 to +1.8 %, user median 2.49 → 1.75 s. Two cost gates fail as written: a Codex-like client was proven by one exact re-send of an empty-reasoning turn (`udx2`: 2 replays of ≤ 512 rows, no wait; `udx1` one session +16.8 % from text divergence), and the drop-reasoning client of `udm1` waited 161 ms once behind a 576-row replay admitted 10 ms after its request arrived. Next (round 5): proof only from re-sends whose prediction carried a non-empty reasoning; an arrival check before a replay step; re-run `udx*` / `udm1*` only ([note §13](../docs/notes/turn-ttft-floor-and-own-output-2026-12-11.md#13-measured-session-r-2026-12-12-round-4)).
  - **Round 5 built** (2026-12-12, branch `feature/own-output-r5`, CPU only, not merged;
    [note §14](../docs/notes/turn-ttft-floor-and-own-output-2026-12-11.md#14-round-5-built-branch-featureown-output-r5-2026-12-12-cpu-only)):
    an exact re-send proves a conversation only when the re-sent turn carried a non-empty reasoning (an empty-reasoning
    exact re-send is neutral, `own_output.resends_neutral`); no idle replay step starts while a generation request has
    arrived but is not queued yet (an arrival counter checked before every step, `own_output.yields`). GPU bracket:
    [plan §8](harness/plans/turn-ttft-round2.md#8-round-5-separate-session-after-its-build) (`ud1` first check, `udx1` /
    `udx2`, `udm1` / `udm1s`, KE identity; ~1.5 h).
  - **Round 5 measured in [session S](reports/session-s-20261213.md) (image `white-whale:34713c6`), promoted:** first
    check as session R (`prompt_proofs` 2, turn-0 replay 8,192 rows from 37,888, turn 1 restored at 46,080 in 0.236 s);
    Codex-like `udx1` / `udx2`: replays 0, waits 0, proofs 0, matched 0, `udx2`'s empty-reasoning turn now
    `resends_neutral` 1; mixed `udm1` / `udm1s`: client 1 never waits (so no wait whose step started after its arrival,
    review r5 F3); matched user median E 0.236 / 0.249 s against W 1.041 / 1.202 s; KE restored = cold (`f448429daaeb`).
    `yields` stayed 0 (the arrival rule was not exercised on the GPU). Production on `WW_IDLE_OWN_OUTPUT=1`; harness pins
    it to 0 for its references.
  - Still open: thinking-off conversations are never proven, so they get no reuse (review r5 F2; the planning fixture
    has none: 0 thinking-off conversations, 1 non-reasoned response of 108); fix: make a non-reasoned prediction
    eligible without proof. F4 / F5 of the r5 review (small). Watch production's `own_output.yields` / `waits`.
  - Also open: G-b3 disk writes +46 % from end-clip stores at six sessions (session P: +46 % again, 8.6 → 12.6 GB; session R: 8.70 → 12.68 GB); now in production.
  - **(a) `WW_PREFIX_OWN_OUTPUT_KV` not run:** blocked by review H1 (derived chains never re-enter the exact domain:
    a miss after k derived turns recomputes all k); fix (exact idle replay of the derived span, or a chain cap) and
    gate G-a1 first.
- **`/metrics` poller cost:** measured in session D: a 10 Hz poller costs nothing measurable (25k C6 +0.3 %, C1 404k +0.1 %); `WW_METRICS_GPU` stays on (its `=0` arm needs a boot: not run) ([session D](reports/session-d-20261210.md#2-metrics-poller-cost)).
- **Pinned-memory sampling for the async prefix-store slots:** not sampled in r82 ([r82](reports/r82-prefill-kernels-20261208.md)).
- **GPU clock locking:** untested on the current engine, needs sudo (R4-2 in [round 4](../docs/notes/vllm-gap-round4-2026-12-06.md)).
- **vLLM reference driver for third parties:** the 404k / prompt / essay comparison driver `final.sh` still lives only in [results/agents/final-vllm-20261209/](results/agents/final-vllm-20261209/final.sh); the app-fixture reference (planning / default sets, C1 / C3, six-edit cold wave) now has a harness driver, [`harness/vllm_reference.sh`](harness/vllm_reference.sh) ([report](reports/vllm-planning-reference-20261211.md)).
- **Solo verify cost per extra row (planning-prose gap vs vLLM): measured in [session H](reports/session-h-20261211.md), `cap:5` rejected.** A verified row costs 0.93 ms (greedy planning, fixed-chain fit, tracing off; 0.89 ms of it target forward) and 1.00–1.02 ms at T = 1; ~70 % expert GEMV, ~10 % dense `mx_project`, ~8 % TP hop push, ~2 % attention, drafter/host flat (nsys `cap:2` vs `cap:7`). `cap:5` loses at T = 1 (planning −4.7 / −4.6 %, default −18 %, C1 404k −14 %) because the code head accepts only 1.94–1.99 of 5 at T = 1 (vLLM 2.17–2.19): break-even 0.58–0.59 ms per row, so a row must get ~40 % cheaper, i.e. the expert pass at 4–8 verify rows is the next target (attention, drafter and host are not).
- **Cheaper verify rows + equal-depth acceptance (design 2026-12-11; Part A done in [session I](reports/session-i-20261211.md); Parts B–C done in [session M](reports/session-m-20261212.md): O1 and O2 rejected, the row-cost line for fixed chains stops (plan kill rule; row ~0.88–0.93 ms, above 0.75); [note](../docs/notes/verify-row-cost-2026-12-11.md), [plan](harness/plans/verify-row-kernel-bracket.md)).** **Session I (Part A):** at a fixed depth of 5 the released head with k = 5 (vLLM's configuration) accepts 1.99 / 2.06 per learned round at T = 1 (vLLM 2.18 / 2.18) and 2.505 at T = 0 on half A (vLLM 2.655 on the same tasks); the code head at width 5 accepts 1.93 / 2.00 = session H's width-9 cut (width costs nothing), so of the ~0.18–0.25 gap ~0.06 is the head and ~0.12–0.18 is engine-side at equal settings. Next for acceptance: a CPU diff of drafter q rows (Markov bias) against vLLM's DSpark drafter on a fixed prefix; the vLLM slope boots are not run (R5 < 2.12). `WW_SPEC_SAMPLING_DRAFT_TEMP` 0.7: closed (fails on seed 20261210 on both heads). Design text: The expert pass already batches rows per expert (one dequant per weight tile, `m16n8k16` over ≤ 16 rows), so a row costs bytes: +116 distinct experts per step, a 0.455 ms weight floor of the 0.78 ms traced row, with the expert family at 86 % of copy peak on those bytes. The exact levers (flat expert grid, fetch-miss path, pipelined collect, dense split-K fold, EP balance) total ~0.15–0.2 ms per row (→ ~0.75 ms untraced): not the 0.58 break-even, but ~+3–6 % at the production gate. First the acceptance check: `WW_DRAFTER=released WW_SPEC_K=5` and the code head at `WW_SPEC_K_SOLO=5`, both `cap:5`, with `WW_SPEC_SAMPLING_DRAFT_TEMP` 1 / 0.7 flips and two seeds. Session H's `cap:5` truncated a width-9 draft; vLLM counts accepted drafts without the bonus token, as we do. **Session K ([report](reports/session-k-20261211.md)): the engine-side attribution is closed.** On identical text (vLLM forced to White Whale's greedy half A) vLLM's drafter accepts 2.618 vs 2.617 (gated) and 2.547 vs 2.547 (all 11); the ~0.12–0.18 was the text. The C3 row costs 0.94 ms (D5), = the solo row: Parts B–C (O1, O2) are the next lever, with a C3 gate (A1/A4 controls + a D5 rerun, C3 H1 greedy step −0.4 ms or more). **Built 2026-12-11 on `feature/expert-row-cost` (not merged, not measured; [note §6](../docs/notes/verify-row-cost-2026-12-11.md)):** `WW_EXPERT_FLAT` (O1: flat `project` grid, balanced rounds instead of a near-empty last wave; stock kernels' SASS unchanged), `WW_FETCH_EARLY` (O2a: misses refilled in place copy after a layer-start mark; both devices acquire before building) and `WW_FETCH_LATE_ONE` (O2b: late passes ≤ 2 jobs as one cooperative launch over host-built descriptors), all runtime-switchable, default off. **Session M:** every GPU identity test bit-identical (O2 refill race and its negative control included), racecheck 0 hazards; O1 fails Part B (flat 11.0 / 11.5 µs per job against stock 9.5 / 9.6, bar 8.05); O2 is active (93 % early copies, 98 % one-launch late passes) but flat: planning T = 1 −0.02 ms against the closing control on both seeds (gate −0.1), slope 0.957 vs 0.884 ms per row. All three stay off. Neither the expert pass's launch shape nor the miss path closes the planning-decode gap. Reopen trigger: a GPU whose stock grid leaves DRAM idle in the last wave (re-run the microbench), or an nsys capture that puts the late-pass idle on the step's critical path.
- **Policy levers (measured, default is the user's choice):** `WW_THINKING_TEMPERATURE=0` (+14–17 % planning tok/s at T = 1, GSM8K unchanged; candidate), the terse thinking style for harness prompts (session E: wall per planning task −24 %, GSM8K −1, HumanEval +1.9, one draw; the speed and thinking-length gain did not reproduce in paired runs, "Think-style verification"), `WW_SPEC_ACCEPT=typical` (+40–52 %, but T5 blocked by a needle copy loop and agents that stop writing code; T9 needs a second default-set sample before any opt-in) ([session E](reports/session-e-20261210.md)). **Decision 2026-12-10: `WW_THINKING_TEMPERATURE` stays unset by default (reasoning samples at the request's temperature; users must not get a different sampling policy than they asked for); the per-request override remains. Terse style and lenient acceptance: decision pending (lenient recommended off).** **Decision 2026-12-10 (superseded 2026-12-11: `WW_THINK_STYLE=none` everywhere): the terse reasoning style is the production default** (`WW_THINK_STYLE=terse`, engine default `none`; the engine prepends `tools/think_styles/terse.txt` to the system prompt of thinking requests, per-request opt-out `think_style` / `thinking.style` `"none"`; API.md "Reasoning style"). Harness identity arms pin `none` (`lib.sh` `HARNESS_PINS`).
- **`model-cli switch` ignores an image change** on a running container: `model-cli stop` first to roll a new image ([rename plan](../docs/notes/rename-white-whale-2026-12-09.md)).
- **Prefix snapshot key excludes the engine binary and most prompt-path flags:** wipe the disk tier on an image or flag change ([operate, prefix tier](../docs/operate.md#prefix-tier-and-live-swap)).
- **r4-6b host-light head split:** −0.45 to −0.70 ms estimated, not started ([note](../docs/notes/r4-6b-host-light-headsplit-2026-12-07.md)).
- **R4-10 stage 0 (two session groups per layer):** NO-GO, parked with a re-open trigger (§5 of the [note](../docs/notes/r4-10-stage0-2026-12-06.md)).
- **Multi-session decode at ~50k:** measured in session D on the planning set: per client C2 70 %, C3 58–60 % of C1 (190.8 tok/s), 58.6–64.3 % with less prefill overlap; on identical text the C3 loss is 90 % step time (17.2 → 27.1 ms) and 10 % tokens per step (3.283 → 3.112); ~12.9 ms fixed + ~4.7 ms per added session; expert pass ~44–50 % of the growth (distinct experts 19 → 40 per layer), drafter ~20 %; prefill overlap costs ~1.2× its time share. Bar re-baselined to C3 ≥ 60 %; build lever 1 (decode-priority prefill interleave, +3–6 %) or lever 2 (cross-home batched drafting, +2–3.5 %); lever 4 (host per session) killed, lever 3 −1 to +2 % ([session D](reports/session-d-20261210.md#37-ranked-verdict-on-the-notes-levers), [note](../docs/notes/multi-session-50k-2026-12-10.md)).
- **C3 planning gap to vLLM (design 2026-12-11, runtime bracket not run; [note](../docs/notes/multi-session-c3-2026-12-11.md), [plan](harness/plans/c3-runtime-bracket.md)):** per client at C3, T = 1: 90.8 vs vLLM 114.8 tok/s. The log gap splits into: the C1 tokens-per-step gap, 69 % (session I's line); prefill overlap, 25 % (others prefill during 7.2 % of a client's decode vs 2.6 %; our turns compute ~7.2k tail rows, vLLM ~1.0k); the stricter multi gate, 10 % (2.70 → 2.65 tokens per round; vLLM flat at 3.19); the decode step, −5 % (ours 26.6 ms at ~10 rows, vLLM 26.9 ms at 18 rows; both +58–60 % over C1). Session D's lever 2 (cross-home batched drafting) is moot: production has one home, so the drafter is already one grouped call. The multi-side gate replay is flat (−0.4 to +1.3 %). Ranked: turn steps at C3 (+2.5 to +4 %), O1 + O2 row levers (+3 to +6 % at C3), EP balance, step-tail host. **Runtime bracket run in [session K](reports/session-k-20261211.md):** G4 (multi = solo side) rejected (+2.1 % / 0.0 % against its neighbours, control spread 2.5 %; model +0.3 %); D5 step 32.81 ms at ~17.8 rows (model 32.7–33.2, vLLM 27.75), row slope 0.94 ms = the solo row, so the multi gate stays and the C3 work is the row cost (O1 + O2); turn steps at C3: overlap −35 % / −24 %, per client +5.8 % / −0.5 %, no C3 gain (and the flag changes greedy text through clip chunking). Open: one G4-1 memory episode (device-1 forward 86–162 ms, then `expert-slot` OOMs and one failed request; engine recovered, not reproduced in 8 runs).
- **Probe boot during a real agent session:** largely answered by session B2's planning set: its prose requests at T = 1 draft at 1.26 accepted per step and 136 tok/s (live ~1.07, ~130) with the gate emptying only ~3 % of solo steps (2.4 % of time); a live boot would only confirm f ([planning set](reports/app-planning-20261210.md#regime-comparison)).
- **Short accepted chains in drafted rounds on planning prose:** the remaining loss of the live regime (T = 1 prose: 2.55 proposed, 1.26 accepted per drafted round; T = 1 costs −18 % against T = 0 on the planning set); levers on gate-emptied rounds cannot reach it; the T = 1 part: `WW_SPEC_SAMPLING=1` promoted in session C (planning T = 1 +3.4 to +6.7 %, thinking 1.45 → 1.79 accepted per step, about half of it spent on a +0.9 ms step; a gate retune for sampled chains is the follow-up; the adaptive draft does not reach it: planning thinking tokens/step 2.79 → 2.69 at τ = 0.9, [session C](reports/session-c-20261210.md), [session F](reports/session-f-20261210.md#a-adaptive-draft-ww_spec_sampling_adaptive_tau)); for T = 0, CPU screen first with `confidence_replay.py` on the B2 trace ([planning set](reports/app-planning-20261210.md#what-this-suggests-not-measured-here)); drafter-quality part: out of scope (no changes to the model files; drafter retrain is off the table). Longer fixed solo chains do not reach it either ([session H](reports/session-h-20261211.md)): measured row cost 0.93 ms (greedy) / 1.0 ms (T = 1), `cap:5` −4.7 / −4.6 % on planning T = 1; drafts 4–5 add 0.09 accepted per extra row, break-even 0.58 ms per row. Equal-depth check ([session I](reports/session-i-20261211.md)): the released head at k = 5 still accepts 0.12–0.18 per round less than vLLM with the same head, k and rule (head choice worth ~0.06, width 0), so the chain-length deficit is mostly engine-side drafting/verification, not drafter quality; `WW_SPEC_SAMPLING_DRAFT_TEMP` 0.7 does not help (closed). **Drafter-pipeline diff (2026-12-11, CPU, [note](../docs/notes/drafter-pipeline-diff-2026-12-11.md)): no structural difference or bug against vLLM 5555a2d8 / DeepSeek's reference (block, anchor, positions, features 37–39, window, Markov chain on the drawn token, q, exact rule, bonus, counting all match); session I compared different texts (T = 0: half-A gap is one task whose vLLM run never left the thinking, rust-async +0.02 for White Whale; T = 1: gap on two of four tasks); same prompt, first request: 2.08 vs 2.19 before the texts diverge. Teacher-forced replay done in [session K](reports/session-k-20261211.md) (K1): on identical text the two drafters accept the same (2.618 vs 2.617 gated, 2.547 vs 2.547 on all 11; per-position within 0.01). Closed on the engine side: what is left is the text and the head (released vs code, ~0.06), i.e. head / width choice for prose, or nothing.**
- **Retrieval drafter (REST-style datastore of the model's own output): NO-GO, CPU replay.** Planning thinking at T = 1, cross-prompt corpus (1.27M of 1.70M own-output tokens): a >= 4-token suffix match fires on 10 % of positions and lands 0.84–0.90; oracle combination with DSpark +1.2 % tokens per step, −0.5 % tok/s after a 0.3 ms lookup (bar +15 %); same-prompt corpora +2.0 to +6.0 %. Reopen only for a workload that repeats the same tasks or a >= ~20M-token own-output corpus ([note](../docs/notes/retrieval-drafter-2026-12-10.md)).
- **Planning-decode gap ledger (design 2026-12-12, [note](../docs/notes/planning-gap-ledger-2026-12-12.md), [plan](harness/plans/planning-gap-round.md); steps 1–2 measured in [session O](reports/session-o-20261212.md), steps 3–9 open):** planning C1 T = 1, vLLM 188.0 vs 161.8 tok/s (session H P): 43 % the T = 0 step cost at equal rows (~1.0 ms), 36 % the T = 1 sampling path (~0.9 ms), 7 % vLLM's own T = 1 step drop, 8 % head, 5 % rest; chain policy, lookup and text ~0. The ~50k solo step is host-bound (route read-back lead < 10 µs in 82 % of layers; replay: host and launch cost 1.75 ms of the 15.45 ms step at 3 rows). Ranked: sampling-path diet −0.3 to −0.6 ms, async copies −0.15, PDL −0.24 to −0.47, EP balance −0.2 to −0.4, decode graphs −0.31 to −0.60 (`SABTP` −1.51); modelled 183–189 tok/s with all. **Session O step 1 (T = 1 trace): the +0.9 ms sampling path held in total (+0.90 ms at equal rows), not in composition: `spec_verify_rows` (one block per row over the vocabulary) is 0.617 ms of it; Markov sampling + id read-back + gather 0.11 ms (modelled 0.3–0.5). Confirmed lever targets: `feature/sampling-diet` re-targeted to a split verification (−0.5 to −0.6 ms; device-resident ids ≤ 0.09 ms); `feature/decode-graphs-50k` confirmed and larger on the T = 1 capture (`A` −0.56 to −0.63, `SABTP` −1.62 to −1.89 ms); host and launch 2.13 ms (model 1.75), GPU chain 10.9 ms, drafter tail 1.75–1.85 ms, host lead < 10 µs in 71 % of layers, flag waits 0.82 ms on the path (rank 4 study goes ahead).** **Step 2 (lookup runtime arms): no promotion;** lookup off +1.7 to +3.4 % on planning but −3.4 % against the closing control on code (content scope only), output lookup off ±1 %, `WW_ADAPTIVE_LOOKUP=0` −14 %. Next: step 3 with the split verification, then steps 4–7. Head switch parked (≤ +2 %, 0.66 GiB). **Built 2026-12-12 on `feature/sampling-diet` (not merged, no GPU run; [note §10](../docs/notes/planning-gap-ledger-2026-12-12.md#10-built-the-split-verification-and-device-resident-draft-ids-2026-12-12)):** `WW_SPEC_VERIFY_SPLIT=<blocks per row>` runs `ds4_spec_verify` as three launches (normalisers as one-warp blocks in the single block's per-thread order, the residual / bonus draw over N blocks per row reduced with the order-free `best`, a per-row finish): bit-identical by construction (CPU models of both kernels equal bit for bit at N = 1–256), modelled −0.5 to −0.58 ms per sampled step; `WW_SPEC_SAMPLING_DEVICE=1` keeps the sampled draft ids on the GPU (≤ 0.09 ms). Both runtime flags, default off. Next: the GPU identity tests, then the plan's step 3 bracket. **Step 3 measured in [session Q](reports/session-q-20261212.md): `WW_SPEC_VERIFY_SPLIT=64` promoted** (−0.32 to −0.40 ms per T = 1 step, +2.0 to +2.5 % at both seeds, identical text; ~0.15–0.25 ms of the model missing, trace an S64 step; N > 64 untried); `WW_SPEC_SAMPLING_DEVICE` not promoted (−0.04 / −0.02 ms). Step 6 (expert balance) measured, not promoted; step 7 (decode graphs) killed (+1.5 ms). Planning C1 T = 1 now ~163–165 tok/s (vLLM 188). Next: steps 4 (async in-layer copies) and 5 (PDL), then a re-trace (program stop rule: < 170 tok/s after steps 3–6).
- **Planning-decode gap, round 2 (design 2026-12-13, [note](../docs/notes/planning-gap-round2-2026-12-13.md), [plan](harness/plans/planning-gap-round2.md); step 1 done in session Z):** after PDL and the split verify, planning C1 T = 1 is 168.8 / 166.7 tok/s at 15.77 / 16.35 ms and 2.66 / 2.73 tokens per step (session U) against vLLM 188 at 16.9 ms, 3.17 tokens, 6 rows: closing it at our tokens per step needs a 14.15 ms step (−1.6 ms). Replay of session H's N2 with PDL in force (upper bounds, ~1.4× high on PDL): host and launch floor −1.02 ms (route read-back reset −0.44), **expert-miss fetches −0.57** (5.6 misses per planning step, 11.5 % of layers fetch; not in round 1; vLLM computes misses on CPU experts), exact launch fusion of 1,203 launches per step only −0.21 (`markov_parts` fusion −0.002; a fused GEMV loses above 0.55 µs of serial sum per projection), all three −1.30. Next: step 1 traces (vLLM per kernel via `nsys-vllm.yml` + `vllm_nsys_arm.sh`, analysed by `nsys_vllm_step.py`; our post-PDL step), then the split-verify normaliser (−0.1 to −0.2, exact), a planning-aware cold plan (−0.1 to −0.3, exact decode), exact launch-fusion groups (−0.15 to −0.21). **Step 1 done in [session Z](reports/session-z-20261213.md) (2026-12-13):** vLLM's step 16.58 ms = target graph 14.96 (2.5–2.9 ms host waits inside: Engram NVMe gather, CPU-expert misses) + DSpark 1.07 (both cards) + 0.55; ours (traced 18.63, untraced 15.79) has a host floor of −2.4 to −3.0 ms (`freeP`, the note said −1.02), fetch on the path −0.40 to −0.42 (note −0.57; 3.4 uploads per step), fusion groups `PG` −0.48 to −0.90 (note −0.21), `PR` −0.31 to −0.48, drafter 1.79 (select 0.59 is the gap to vLLM's 1.07), verify 0.22. Re-ranked: step 2 (normaliser, merged `e107106a`) bracket, then step 4 (fusion), step 3 (cold plan, ≤ −0.4), step 9 (optimistic dispatch, `PGR` −1.4 to −1.7), step 8 (device gate), 7, 6, 5; D6 "miss on the holding card" killed (no peer expert reads: the ≥ 8 MiB "PtoP" copies are portable pinned host uploads).
  To do, in rank order (modelled ms per planning C1 T = 1 step; upper-bound-leaning; every lever needs the identity gate: `plan1` greedy hash and identical T = 1 text; note [§3 summary](../docs/notes/planning-gap-round2-2026-12-13.md#summary)):
  1. **Traces (f):** vLLM per kernel under `nsys-vllm.yml` + `vllm_nsys_arm.sh` (≤ 25 min), our post-PDL step re-captured (~15 min); `nsys_vllm_step.py` on both; settles what vLLM's DSpark and misses cost per step. One GPU session, before any lever.
  2. **Split-verify normaliser (e1 + e2):** q fold hoisted off the critical path, loads prefetched; −0.1 to −0.2 ms (T = 1 only); bit-exact; 1–2 d; runtime flag. **Built 2026-12-13 on `feature/verify-normaliser`, not measured ([note §6](../docs/notes/planning-gap-round2-2026-12-13.md#6-built-the-split-verify-normaliser-levers-e1--e2-2026-12-13), [plan](harness/plans/verify-normaliser.md)):** `WW_SPEC_VERIFY_HOIST_Q=1` and `WW_SPEC_VERIFY_PREFETCH=8|16`, runtime, default off; CPU models bit-identical, plain kernels' SASS unchanged. Next: the two GPU identity tests, then the held bracket (bar −0.08 ms per step at both seeds). **Measured in [session AA](reports/session-aa-20261213.md) (2026-12-13): `WW_SPEC_VERIFY_PREFETCH=8` promoted.** GPU identity tests pass (split kernel 0 / 6,720 rows differ; end to end every arm equals the control, `verify_hoist_declined` 0). Planning C1 T = 1 step against the control average, seed 1000 / 20261210: hoist −0.12 / −0.10, prefetch 8 −0.20 / −0.15, prefetch 16 −0.21 / −0.15, both −0.23 / −0.15 ms; identical texts and `spec_sampling` counters. The arms within 0.03 ms of the best tie, so the simplest (prefetch 8) is in production; the hoist stays off (reopen: a trace with the normaliser above 0.15 ms per step after the prefetch).
  3. **Planning-aware cold plan (g1):** plan the expert cache for the planning context (5.6 misses per step today); −0.1 to −0.3 ms; bit-exact decode, prompt hashes gated; 1–2 d. **Built 2026-12-13 on `feature/planning-cold-plan` (not merged, no GPU run; [note](../docs/notes/planning-gap-round2-2026-12-13.md#g1-and-g2-built-2026-12-13), [plan](harness/plans/planning-cold-plan.md)):** `tools/make_plan.py` takes several weighted stats files; `plans/cold-local.json` is reproduced exactly from the Nov 29 coding stats; provisional `plans/cold-planning.json` (coding × 1 + planning seed 1000 × 1, 4,900 cold) moves planning's cold routing share 20.5 → 2.9 % (coding 0.17 → 1.18 %). `tools/expert_cache_sim.py` (LFU model, independent rows, in-sample) predicts 24–41 % fewer planning misses, 35 % at the calibrated point: at or below the 40 % kill line; coding misses about double. First GPU step: the seed-20261210 stats boot, then the hold-out screen (skip g1 below 30 %). **Session AA (2026-12-13):** seed-20261210 stats recorded; hold-out screen **35.1 %** (seed-1000 plan scored on seed 20261210; in-sample 35.2 %), so g1 is not skipped. `plans/cold-planning.json` is now the two-seed plan (simulated −35.2 / −35.0 % planning misses, coding 0.38 → 0.64 per step). Boot B (measured misses, kill < 40 % at either seed) not run for time: next session. The simulation stays below the kill line; the bracket's controls measured 5.8–6.5 misses per step (sim 7.0–7.6). **Promoted in [session AC](reports/session-ac-20261213.md) (2026-12-13):** boot B measured −44.5 / −42.0 % expert misses per planning step (kill line 40 %), step −0.53 / −0.52 ms, identical texts and prompt hashes, C6 coding misses 98.4 → 70.5 per step; `WW_COLD_PLAN=/plans/cold-planning.json` in production. Open: the plan is in-sample for both planning seeds.
  4. **Exact launch-fusion groups (a):** `prepare` into `mx_project`, pollers into consumers, signals into producers (`WW_DECODE_FUSE=prep,hop,entry`); −0.15 to −0.21 ms; bit-exact; 4–6 d. Not the `markov_parts` chain or a serial-sum GEMV (dropped). **Built 2026-12-13 on `feature/decode-fuse`, not measured ([note §8](../docs/notes/planning-gap-round2-2026-12-13.md#8-built-the-exact-launch-fusion-groups-2026-12-13), [plan](harness/plans/decode-fuse.md)):** `WW_DECODE_FUSE=prep,hop,entry`, runtime, default off; 10 / 7 / 4 launches fewer per layer (layer sequence), 413 / 286 / 156 per step in session Z's NT2 trace; the hop pushes, the staging poller and `qkv_prep` stay separate. Replay of NT2 with the built groups: −0.25 to −0.47 / −0.21 to −0.39 / −0.14 to −0.24 ms, −0.40 to −0.79 together, −1.23 to −1.49 with `PR` (GPU work unchanged in the model). The 402 kernels of main keep byte-identical SASS; CPU models and source-identity tests in `src/decode_fuse_tests.rs`. Next: the GPU identity tests, then the held bracket (promote per group at −0.1 ms or better at both seeds). **Measured in [session AB](reports/session-ab-20261213.md) (2026-12-13, [note §11](../docs/notes/planning-gap-round2-2026-12-13.md#12-measured-the-launch-fusion-groups-2026-12-13-session-ab)): `WW_DECODE_FUSE=hop` promoted.** Every GPU identity test passes (kernels with the review's special inputs, both TP-wire modes, collect, end to end); the forward-progress stress passes (all three groups from boot, cold six 404k prime, ~7 min fused C6: 0 timeouts, 0 order violations, r82 digests, window p95 +2.9 %). Planning C1 T = 1 step against the control average, seed 1000 / 20261210: `prep` +0.893 / +0.936 (rejected), `hop` **−0.241 / −0.171**, `entry` −0.037 / +0.049 (flat, off), all three +0.846 / +0.972 ms; identical texts and `spec_sampling` counters; launches saved per step 414 / 284 / 155 as planned. `hop`: code-edit fixture 467.9 against 447.1 / 466.8 tok/s, C6 +0.25 % and 25k six-edit +1.0 % against the controls (review F3's polling cost is smaller than the launches saved). `prep` also costs C6 throughput (−4.6 % in the per-group probe); reopen with a projection that rounds the activation once per tile column. `entry` reopens with step 9.
  5. **Adaptive cache cap (g2):** grow the expert cache for planning contexts within the VRAM margin; −0.2 to −0.5 ms (what g1 leaves of the −0.57 miss ceiling); bit-exact; 3–5 d; medium risk. **Built 2026-12-13 on the same branch (default off):** `WW_MOE_CACHE_ADAPTIVE`, `WW_MOE_CACHE_MAX_GIB`, `WW_MOE_CACHE_ADAPTIVE_RESERVE_MIB` (runtime); full slots grow above `WW_MOE_CACHE_GIB` only into VRAM free beyond headroom + reserve and go back through the existing reserve / capacity paths; `/metrics expert_cache.above_budget`, `.capacity_free_mib`. Simulated: +4 GiB per GPU −59 % misses, +8 GiB −84 % (more than g1). Open: the room. Session U's planning arms had 1.0–1.4 GiB physically free per GPU; the plan's control arms read `capacity_free_mib` first and kill g2 below 1 GiB of room per GPU. **Killed in [session AA](reports/session-aa-20261213.md) (2026-12-13):** `capacity_free_mib` 1,039–1,215 MiB per GPU in 11 of 12 planning control halves (2,048 in one), room beyond headroom + reserve −1.0 to −2.0 GiB per GPU, `above_budget` 0; the G arms were not run. Reopen: a change that frees ≥ 4 GiB per GPU at planning contexts without lowering the reserve.
  6. **Shared expert on the idle card (d2):** −0.10 to −0.25 ms; bit-exact; 3–5 d.
  7. **Drafter dense split over both cards (b1):** the MTP projections N-split like `wq_b`/`wo_b`; −0.15 to −0.25 ms; bit-exact; 5–8 d; medium risk. **Stopped on the CPU, not built (2026-12-13, [note §11](../docs/notes/planning-gap-round2-2026-12-13.md#11-measured-the-drafter-forward-per-kernel-the-dense-split-b1-not-built-2026-12-13)):** session Z's NT2 per kernel (`nsys_drafter_forward.py`, 219 windows): forward 1.50 ms on the device clock, device B 1.34 ms busy: routed experts 0.30, head 0.24, attention core 0.16, `wq_b` + `wo_b` 0.13, unsplit dense 0.22 (`wo_a` 0.073, shared expert 0.110, `wq_a` 0.024, `wkv` 0.016). The large projections are already split: `WW_TP_DENSE=1` splits every dense matrix of ≥ 32M elements, the drafter's `wq_b`, `wo_b` and head included (session Z's "0.54 ms `mx_project` on device B" counts their halves). A split costs 14–25 µs of device-B time beyond its half (`wq_b` 44.8 µs block for a 20 µs half), more than any unsplit half saves (≤ 11 µs). Replay (`nsys_host_replay.py` scenario `W`): halving every unsplit projection for free −0.046 / −0.059 ms (GPU scale 0.825 / 0.92; the shared expert hides the route read-back), with the measured hop cost +0.16 ms. Reopen candidates in the note: head-parallel drafter attention (ceiling −0.065 / −0.072 before hops), drafter EP after the route read-back work, the shared expert on device A once the read-back is gone.
  8. **Device-side gate, one read-back (b4):** −0.05 to −0.10 ms; exact only if the sigmoid matches (exhaustive test first); 2–3 d. **Measured on the CPU, not built (2026-12-13, [note §10](../docs/notes/planning-gap-round2-2026-12-13.md#10-measured-the-drafters-select-phase-the-device-side-gate-not-built-2026-12-13)):** session Z's NT2 trace (`nsys_select_phase.py`, 219 windows): the 0.594 ms host-clock select is 0.311 ms of the drafter forward still running on device B plus a 0.279 ms device span: kernels 0.222 (`markov_parts` 0.144, position 1 42.7 µs against 12.4–13.1), round-trip idle 0.043 (copy 1 → 2 17.9 µs, copy 2 → draw 25.1 µs); 3 synchronous copies, not 6 (`nsys_drafter.py` counted nsys's duplicate rows; fixed). Ceiling ~−0.045 ms traced, of which −0.018 is already `WW_DRAFT_BATCH_SELECT=1`; an L read on the device costs ~20 empty draw launches or a one-kernel draw: net ~−0.02 (estimate), below the step's −0.03 kill line. Not built; design (f32 boundaries for fixed/depth/ramp, device shortest decimal for survival, host re-check of L on the one read-back) kept in the note. Correction to session Z: on the device clock the drafter forward is 1.50 ms and the select 0.28, so the gap to vLLM's 1.07 ms drafter is the forward: step 7 (b1) moves above step 8. Next: `WW_DRAFT_BATCH_SELECT=1` as an arm in the next held planning bracket. **Runtime-switchable since 2026-12-13** (branch `feature/drafter-split`; read once per draft call): one flip on a held engine, [plan](harness/plans/drafter-select.md) (bar −0.01 ms per step at both seeds, identical text). **`WW_DRAFT_BATCH_SELECT=1` measured in [session AC](reports/session-ac-20261213.md):** −0.0094 / −0.0087 ms per planning step (bar −0.01), identical texts; kept off, reopen only with b4.
  9. **Optimistic resident dispatch (c):** after g1/g2 (the misses must be down first; r68 `WW_RESIDENT_NOWAIT` lost +2.0 ms at 404k for that reason); −0.3 to −0.44 ms (−0.67 with 4, −1.30 with 4 + 3/5); bit-exact; 8–12 d; high risk. **Built 2026-12-13 on `feature/resident-dispatch`, not measured ([note](../docs/notes/resident-dispatch-2026-12-13.md), [plan](harness/plans/resident-dispatch.md)):** `WW_RESIDENT_DISPATCH=1` (runtime, idle-only, default off). The host never waits for a layer's routes: the builder decides residency on the device from the slot table and computes a missing expert from its pinned cold-plan copy over PCIe in the same pass (no spinning late pass), the peer rows are gathered in place over P2P, and the host does the LFU touches and starts a promotion per host-served expert later, from a mapped per-layer report. Blocking round trips per planning step ~52 → ~12. NT2 replay (`GPU_SCALE` 0.825 / 0.92): −0.31 / −0.48 ms alone and −0.70 / −0.83 on top of the fusion groups at zero device cost; −0.25 / −0.40 and −0.59 / −0.69 at 2 µs per expert projection (the upper-bound grid, a guess). Not modelled: misses read over PCIe, +0 to +95 µs per miss layer (estimate). CPU evidence: builder model = the waiting plan (4,500 cases), source identity with the fast builder, LFU bookkeeping identical when resident, all 438 existing kernels SASS-identical. Next: the GPU tests (the unified-addressing premise first, the padding cost, end-to-end with forced misses), then the held bracket (promote at −0.15 ms per step at both seeds, identical text; miss-heavy arm and C6 / C1 404k guards). **GPU-measured in [session AD](reports/session-ad-20261213.md) (2026-12-13): gates 1–4 pass, but every host-served route costs ~1.0–1.2 ms (in-pass PCIe read): planning C1 T = 1 +3.88 / +4.07 ms per step, C6 404k +34 ms, C1 404k +7.5 ms. **Rejected**, kept off; reopen only with a miss path that keeps experts off the in-pass PCIe read.**
  - After the trace: **miss on the holding card (g3)**, ≤ −0.33 ms, exact, 3–5 d. Optional: **L2 prefetch on the idle card (b3)**, −0.02 to −0.05 ms. Parked: TP decode (d5; new output class). Dropped: `markov_parts` fusion, fused GEMV with a serial sum, drafter graph.
  - Program arithmetic: items 2–4 → 173–177 tok/s; + 5–8 → 177–188; + 9 → 181–193 (vLLM 188). A cheaper step also lets the gate go deeper (not counted).
- **Decode graphs at planning contexts (design + kit 2026-12-12, [note](../docs/notes/decode-graph-50k-2026-12-12.md), [plan](harness/plans/decode-graph-50k.md), branch `feature/decode-graphs-50k`; GPU pending):** per solo planning step the host waits on the GPU at ~52 points (40 route read-backs decide the expert pass; the rest can be hoisted or made device-side). L2 (F9 `=2` on production wires) is modelled at −0.31 to −0.38 ms at ~50k (2.7× its 404k value); L3 needs the device-side expert decision (F2b +2.0 ms). Built: `WW_DECODE_GRAPH` runtime-switchable 0 ↔ boot mode, recapture on any flag change, host-sync guard + inventory test, per-step counters, LRU shape cache. Next: identity test, then the same-boot bracket; build L2 (10–12 days) only if it and a PDL-era replay both clear −0.25 ms, kill below −0.15 ms. **Killed in [session Q](reports/session-q-20261212.md):** bit-identical, but on the `=2` boot the graph arm is +1.49 / +1.54 ms per planning T = 1 step and +1.55 ms on `plan1` against runtime-eager (kill above −0.15 ms); L2 not built ([note §9](../docs/notes/decode-graph-50k-2026-12-12.md#9-measured-session-q-2026-12-12)). Reopen only with a replay cheaper than the launches it replaces (trace a replayed step first).
- **Lookup A/B on the app fixture:** control + four lookup arms, all boot-only today (~9–10 min per cold arm), CPU replay screen first ([plan](harness/plans/app-lookup-ab.md)). **Planning and code T = 1 measured with runtime arms in [session O](reports/session-o-20261212.md) (2026-12-12):** no arm promoted; `WW_ADAPTIVE_LOOKUP=0` −14 % on planning, all lookup off a planning-only candidate (+1.7 to +3.4 %, code −0.3 / −3.4 %). Open: a content-scoped policy (planning vs code) and a text-matched check of the L0 planning gain.

Concluded studies (verdicts, so the ledger records what the dated notes found):

- **CPU-specific build (`-C target-cpu=x86-64-v4` / `znver5`): not pursued (user decision 2026-12-11).** The engine's own code has no SIMD intrinsics or `target_feature`; it is built for generic x86-64. Its host work is launch/wait/scheduling, memcpy-type copies (Engram row gathers, prefix-tier snapshots; glibc's `memcpy` already selects an AVX path at run time) and small routing loops; the host tensor loops moved to the GPU (`WW_DECODE_DEVICE_PAIRS`, `WW_FAST_BUILD`). The idle ledger traces the GPU's critical-path idle to host issue latency, not CPU throughput, so a CPU-tuned build is expected inside the ±3 % noise band; the AVX-512 `cpuexp` runtime (`WW_CPU_EXPERTS=1`) is the one SIMD compute path and lost on measurement. A `v4` binary would also SIGILL on hosts without AVX-512, so it could only ship as an opt-in image variant. Reopen only if a host data loop appears on the critical path.
- **Draft blend (`WW_DRAFT_BLEND`):** NO-GO, not built; the best buildable blend gained +0.86 % on Pi transcripts but lost 1.10 % on 25k edits ([note](../docs/notes/draft-blend-2026-12-08.md)).
- **Cross-session prefill interleave:** the CPU simulation gave GO for two same-owner lanes (simulated prime 158–165 s); the built stage 1 (`WW_PROMPT_LANES=2`) failed its go-on gate in r80 and stays default-off ([note](../docs/notes/prefill-interleave-2026-12-08.md), [r80](reports/r80-prefill-round-20261208.md)).
- **Tree speculation:** not recommended by the [speculation study](../docs/notes/speculation-acceptance-study-2026-12-07.md); the [design](../docs/notes/tree-speculation-design.md) was never started.
- **Low-confidence tree speculation and gate levers (app fixture and planning set):** rejected on measurement; the gate empties 0.74 % of solo steps (0.53 % of decode time), modelled tree (2) +0.13 % (+0.10 % parity-limited) against a +15 % bar; lever replay M +0.02 %, S −0.38 %, B −0.34 %, all below the +3 % kill rule. `WW_TREE_LOWCONF` and the levers stay default-off ([app baseline](reports/app-baseline-20261209.md), [tree note](../docs/notes/tree-speculation-lowconf-2026-12-09.md)) On the planning set (session B2, the live low-acceptance regime) the gate empties 2.7–2.8 % of solo steps (2.1–2.2 % of time): tree (2) +0.23–0.36 % parity-limited at T = 0, +0.12–0.25 % at T = 1 (bar +8 % needs f ≥ 44–64 %); levers M +0.08 %, S −0.44 %, B −0.32 % ([planning set](reports/app-planning-20261210.md)).
- **Kernel plateau:** the [r73 roofline](../docs/notes/kernel-roofline-r73-2026-12-07.md) ranking was worked through in r75–r77, after which the plateau rule (next exact item < 0.3 ms C1, < 1 ms C6) was met ([r77 §8](reports/r77-warm-kernels-20261207.md)); what is left at C1 is launch/host cost, −0.35 to −0.75 ms in total ([C1 launch removal](../docs/notes/c1-launch-removal-2026-12-08.md)).
- **Idle attribution (method):** `benchmarks/harness/analysis/nsys_idle_ledger.py` replaces the partial `nsys_*` idle views with one exact per-cause ledger (closes to 0.01 ms per device); budget levers by **critical-path** idle, not per-GPU idle (C6: 29.9 of ~40 ms per GPU; C1: 7.9 ms, and C1 kernels alone already sum to 18.9 ms against vLLM's 18.4 ms step); its ranking put R4-1 and early staging (N1) first ([note](../docs/notes/idle-attribution-2026-12-06.md)).
- **Research after round 20d (2026-11-30):** indexer reuse closed (the architecture already shares it), FP8 expert staging not applicable (per-expert Hadamard input), peer push of sums and CPU cold experts not pursued, two-home decode built but −11–13 % at C4/C6 (one host thread issues both lanes); tree speculation (its item 3) was never started ([note](../docs/notes/research-next-levers-2026-11-30.md)).
- **Round 4 ranking:** most [round-4 design](../docs/notes/vllm-gap-round4-2026-12-06.md) items were measured in r69–r73 (promotions in their entries below); R4-6 (head split as built) and R4-10 closed, R4-2 (clock lock) untested.

## Round 67. Physical headroom before MoE kernel-scratch growth (2026-12-04 UTC)

A separate switch applies the existing 64 MiB threshold and 512 MiB reserve to MoE kernel scratch. On the matched 828.24 MiB allocation, the Round 67 preflight took 3.252 ms and included one drain. GPU 2 had 1,031.25 MiB free after allocation, compared with 439.25 MiB on Round 66. A fresh trace-off run completed 379 quality requests, including all five 400k retrievals, with minimum free memory of 421.25 / 491.25 MiB. GSM8K scored 197/200 and HumanEval scored 159/164. [Report](reports/kernel-scratch-round67.md) · [Measurements](results/agents/round67-kernel-scratch.json)

The warm candidate finished at 215.0 tok/s for long decode versus 207.1 and 214.7 in the deployed controls. Shared coding was 530.41 tok/s versus 518.32 and 522.08. All 60 outputs and all wave prefix-reuse counts matched both controls. The 68-request cold workload completed with sampled minima of 519.25 / 473.25 MiB on GPUs 1 / 2. Round 67 also completed the half- and full-window retrievals, six cold 403,994-token inputs in 201.72 s, and the real Pi edit with both held-out tests passing during a six-client run.

### Round 67 versus vLLM: attempt stopped by a peer fault (2026-12-04 UTC)

The same-session comparison began with the prescribed R67 arm at 600 W per GPU and 180 W CPU socket cap. Its first six-client warm-up wave failed before producing output. The native log reported `Could not retire peer work (700); terminating worker`; the kernel recorded a new Xid 31 virtual-read fault on GPU 2. During the workload, the resource sampler observed at least 10,697.25 MiB free on each GPU, so this run did not approach the VRAM guard. `WW_ASYNC_TRANSIENTS=0`; `WW_STAGE_STREAM`, `WW_EARLY_STAGE`, `WW_PEER_PAGES` and `WW_WIDE_STAGE` were enabled. This does not implicate any one flag, but the failure is separate from the Round 37/38 async-transient setting. No vLLM arm ran and no comparison rate is valid. The archived run is [here](results/agents/round67-vllm-attempt-20261204/).

The exact R67 container and image were restored with restart count zero and healthy status. Both direct and LiteLLM smoke requests returned `4`. The fault resembles the unresolved Round 47 peer-work failure, but Round 47 occurred near the memory floor; this one occurred with over 10 GiB free. The failing allocation or peer operation is still unknown. Pause six-client GPU stress until the peer lifetime/staging path is isolated. [Round 47 fault record](reports/prefix-wait-round47.md) · Investigation queue: retired 2026-12-09 (`git show 57a1834:TODO.md`)

**Allocator follow-up.** Source review found a concrete plain physical-free fence gap: with `WW_FREE_ALL_DEVICES=1`, delayed `cudaFree` waited for default-stream events but did not join registered staging, transfer and upload streams when `WW_ASYNC_TRANSIENTS=0`. The path now tracks those streams and retires the physical free behind their joined completion. The model-free pressure suite passed, and a two-GPU local/peer allocation-lifetime probe passed all 12 cases, including safe same-address reuse. A host-test mutation omitting peer side-stream waits fails as expected. This validates the free-fence change; it does not attribute the original Xid because the Rust cache may reuse a plain buffer without physically freeing it. The controlled R67 replay and full native/vLLM bracket subsequently passed without new Xids; the exact cause of the earlier fault remains unproven. See the [follow-up report](reports/peer-lifetime-round67-followup-20261204.md)

**Matched Round 67 versus vLLM bracket (2026-12-04).** After the physical-free fence change, the exact six-client reproducer and the full bracket passed without new Xids or container restarts. All five legs used `tools/edit_scaling.py --clients 6 --waves 7`, 600 W per inference GPU and a 180 W CPU socket cap; vLLM host prefill experts were disabled and its LMCache disk path was unique per leg. Median upstream / whole-wave tok/s: native A1 591.0 / 580.2; vLLM CPU experts on-A 497.0 / 482.4; off 473.7 / 459.0; on-B 512.0 / 500.1; native A2 590.6 / 578.1. Native bracket medians were 590.8 / 579.2, about 17.1% / 17.9% above the mean of the two vLLM-on legs. CPU decode experts improved vLLM 6.5% / 7.0% over off. All 36 responses per leg returned 1,500 tokens and included the requested function. Native hashes were stable; vLLM output hashes varied across repeated identical prompts at temperature zero, so only completion/marker validity is established cross-run. GPU 2 reached about 1,012 MiB free during native A1. No Xids or restarts occurred in post-fix test windows. The physical-free fix closed a concrete stream-fence gap, but the earlier Xid's actual allocation or operation remained unknown because Rust cache reuse can bypass physical free. At that time `ds4-flash-rs:tp2-peer-fence-20261204` became the production default. It was superseded by the cache-reuse lifetime follow-up below. Full bracket receipts and limits are in the [follow-up report](reports/peer-lifetime-round67-followup-20261204.md).

**Scratch-cache lifetime follow-up (2026-12-04).** A second gap remained after the physical-free fix: when async allocation was off, `Dev::Drop` returned scratch to the Rust pool at generation zero, so a checkout could reissue the pointer without waiting for registered peer readers. The cache now records a retirement generation whenever async allocation or native cross-device tracking is enabled, with matching parsing for `WW_FREE_ALL_DEVICES` values beginning with `1`. A two-GPU regression queues a blocked peer-side DMA copy before dropping the owning `Dev`; it passes on the fix and fails when `Dev::Drop` is mutated back to async-only retirement. Independent review found zero Major or Minor issues. The candidate’s six measured waves were 588.3 / 575.4 upstream / whole-wave tok/s (versus 590.8 / 579.2 prior native bracket medians), about 0.43% / 0.65% lower in unpaired runs; all 36 outputs had the requested function and 1,500 tokens. A fresh 315,717-token prompt completed in 28.94 s to first output (10.91k input tok/s), with zero prefix reuse. GPU power limits were 600 W, but this was not a paired power-control comparison. Across the candidate run window the container stayed healthy with zero restarts and kernel journal search found no new Xids. A repeat using the old 315,723-token seed produced first output in 0.88 s and finished in 1.17 s after reusing 315,712 prefix tokens; it is recorded separately as a cache hit, not a cold measurement. Manual VRAM spot checks were not persisted, so minima cannot be independently regraded. Exact cause of the original Xid remains unproven. Receipts and details: [report](reports/xid-scratch-cache-20261204.md) and [raw results](results/agents/xid-scratch-cache-20261204/).

**Full native vs vLLM metric suite (2026-12-04).** In an unbracketed sequential run on the same GPUs, Rust led unique cold prefill by 7–81% across ~60k / 196k / 505k prompts (12.6k / 12.3k / 10.7k tok/s versus 7.0k / 9.9k / 10.0k), and led warm short-code decode by 9–22% at one / four / six clients. Exact-repeat TTFT was 0.07 / 0.07 / 0.17 s on Rust versus 0.84 / 0.28 / 0.47 s on vLLM. Six-client 400k long-context decode favored vLLM (193.1 / 188.3 versus 174.6 / 166.0 tok/s); six-client 100k results were close and noisy. The 400k Rust needle gate reproduced Xid 31 `FAULT_PDE ACCESS_TYPE_VIRT_READ` on GPU 2 during `ds_free` retirement (CUDA 700) after expert-slot evictions; the worker restarted and quality validation stopped incomplete. This run used `WW_TP2_ASYNC_PEER=0`, so the Xid was not attributed to async peer prefill or scratch allocation. vLLM completed both six-client long-context runs with no request errors or new Xids. Subsequent stream-fenced candidate results and the unresolved long-context performance gap are recorded in the [lifetime follow-up](reports/full-native-vs-vllm-20261204.md#stream-fenced-slot-retirement-follow-up). [Original benchmark report](reports/full-native-vs-vllm-20261204.md) · [Raw receipts](results/agents/full-native-v-vllm-20261204/).

**Stream-fenced async expert-slot retirement follow-up (2026-12-04).** Source audit found that `WW_SLOT_ASYNC_ALLOC=1` freed expert slots on the owner's main stream even when tracked prompt-staging, peer-transfer and upload streams could still read them. Route tracked slot frees through the cross-device reader join; fail-stop on join/free errors; batch evicted pointers so one reader snapshot fences each batch. The two-GPU blocked-reader probe passed all local/peer and both-owner-direction reuse checks. The cold 400k needle workload passed 5/5 on the fenced image, and the batched image finished six concurrent 400k requests and both decode waves without Xids, restarts or request errors. `WW_ASYNC_TRANSIENTS=0` throughout; this is not a re-enable of async scratch. Verified same-image cold TTFT was 4.70 / 15.65 / 47.03 s (60k / 196k / 505k), exact-repeat TTFT 0.042 / 0.071 / 0.168 s, and C1/C4/C6 decode 295.7 / 504.0 / 493.5 aggregate tok/s. Six-client 400k prime was 210.1 s and decode 153.6 / 117.6 tok/s, well below vLLM's 189.6 s and 193.1 / 188.3. OOM retry messages for pooled scratch were recovered with >14 GiB physical free and no request failure. `cold_prefill.py --expect-cache-hit` now validates warm tests instead of flagging successful prefix reuse as a failed cold check; all three same-image cold/warm pairs passed with matching output hashes. Final phase profiling found 722 ms MoE / 226 ms attention per 12,288-row prompt chunk, 1.7 ms capacity query, almost no slot eviction, and repeated pooled-scratch allocation retries. This points the next performance study toward MoE/attention and allocator-pool behavior, not the reader join itself. **Do not promote yet:** long-context performance remains materially below vLLM. [Report](reports/full-native-vs-vllm-20261204.md) · [Measurements](results/agents/full-native-v-vllm-20261204/slot-batched/).

**Exact-`latest` minimal fence comparison (2026-12-04).** A detached build from the exact `latest` source (`dc75087`) applied only the tracked-slot-free fence, then a second candidate batched rank-slot frees in `MoeCache::drop_rank_slots()` so each bulk clear takes one reader snapshot. With async transients still disabled, the batched candidate passed the six-client 400k workload without errors or Xids and produced identical prompts and outputs to a fresh `latest` repeat. It measured 160.0 / 139.1 tok/s against 176.2 / 173.0 for the two decode waves (−9.2% / −19.6%). Six-client coding decode was 496.4 against 527.5 tok/s (−5.9%). Single fresh-boot comparison only; all differences favor `latest`, and the batch did not recover enough performance to qualify. `latest` remains unchanged; candidate image is `ds4-flash-rs:min-slot-batch-fence-20261204`. [Report and raw runs](reports/minimal-slot-fence-vs-latest-20261204.md).

**Allocation serialization follow-up (2026-12-04).** Expanded the detached per-device allocation gate from allocations ≥64 MiB to every nonzero tracked allocation. Independent review: zero Major/Minor findings; release and image builds passed. The six-client 400k harness passed both rounds, but unexpectedly reused 2.40M / 4.80M prefix tokens (warm cache): 577.4 / 831.7 aggregate decode tok/s. Seven follow-up six-stream decode rounds all passed quality/concurrency checks at 162.6, 161.4, 168.3, 118.5, 115.9, 115.4 and 116.1 tok/s. Small 3.5–5 MiB scratch allocations still hit OOM when physical free memory was only 5–10 MiB; pool recovery restored ~16 GiB and retries succeeded. No request failures or new Xids. This shows the gate does not remove genuine peak-headroom exhaustion, and the run was not a matched `latest` comparison. No promotion; async-slot virtual-read fault remains unresolved for production pending controlled lifetime stress and matched performance qualification. [Follow-up report and raw runs](reports/minimal-slot-fence-vs-latest-20261204.md).

**All-plain-scratch preflight follow-up (2026-12-04).** Detached v7 preflighted every nonzero plain scratch buffer while retaining the per-device allocation gate; async pooled scratch remained excluded. Independent review found zero Major/Minor issues; release and image builds passed. Two six-client 400k rounds and seven six-stream decode rounds passed quality and concurrency checks. The 400k runs were warm-cache (2.40M / 4.80M prefix tokens reused): 580.4 / 831.9 aggregate tok/s. Decode rates were 149.5, 268.3, 185.7, 258.6, 207.0, 177.3 and 242.1 tok/s. Unlike v5, v7 logged no OOM/retry or scratch-recovery events, request failures or Xids. A matched warm-cache run on exact `latest` also had none; its seven-round decode median was 284.5 tok/s versus v7's 207.0 (27.2% lower on v7). **Rejected for promotion:** no reliability advantage was demonstrated, and decode was slower. [Report and v7/latest warm raw runs](reports/minimal-slot-fence-vs-latest-20261204.md).

**Targeted 1 MiB scratch-preflight threshold (2026-12-04).** Detached v8 kept the reviewed per-device gate but preflighted only plain scratch growth ≥1 MiB, including the observed 3.5–5 MiB allocations. With separate empty prefix directories and the same seed, cold six-client 400k priming was 211.37 s on v8 / 214.81 s on exact `latest`; the warm repeat was 7.44 / 6.70 s. All requests passed, neither image logged OOM/recovery or Xids. After cold prefill, the seven-round decode medians were 116.7 / 268.6 tok/s (v8 / `latest`), a 56.6% v8 regression. **Rejected for promotion:** this run showed no safety advantage and a large decode slowdown. The exact 1 GiB burst and virtual-read fault still need targeted reproducers. Production `latest` remains unchanged. [Report and isolated v8/latest raw runs](reports/minimal-slot-fence-vs-latest-20261204.md).

**Slot-pool reuse dependencies; the fenced build reproduces the fault (2026-12-04, evening).** Source reading explained the fenced build's constant ~116 tok/s: the fence queues `cudaFreeAsync` on a retire stream that waits on both GPUs' legacy and registered streams, and the pool's default internal-dependency reuse makes the next `cudaMallocAsync` on the compute stream wait for that free, coupling the two GPUs on every rank-shard-to-full-slot replacement after a 400k prime. A candidate on `main` (`0615863`) added `WW_SLOT_POOL_INTERNAL_DEPS=0` (image `ds4-flash-rs:slot-pool-nodeps-20261204`, default unchanged). Isolated cold six-client 400k, seed 9061204: `latest` 215.12 s prime, decode rounds 250.4 / 273.5 / 284.5 / 277.3 / 279.0 / 285.1 / 281.2 (median 279.0); candidate 215.45 s, 167.1 / 273.1 / 262.0 / 203.4 / 119.4 / 119.2 / 118.1 (median 203.4), with GPU 2 free memory falling to ~600 MiB as the plateau began (pool growth to the headroom floor, then recovery syncs). All outputs hashed identically; no errors. The same image with the flag at its default faulted ~170 s into the cold prime with ≥894 MiB free: `stream-fence failure, error 700` and Xid 31 `FAULT_PDE ACCESS_TYPE_VIRT_READ` on GPU 2. **Rejected; the stream-wide slot fence is slow under either pool policy and does not prevent the fault.** `latest` unchanged. `main` has carried the unpromoted batched fence since `71ea4bd`; the committed lifetime test did not build against `main` and now does. All three 2026-12-04 faults occurred during prompt processing. [Report](reports/slot-pool-internal-deps-20261204.md) · [Raw runs](results/agents/slot-pool-internal-deps-20261204/)

**Release trace for the prompt-path Xid 31 (2026-12-04, night).** Added `native/release_trace.cuh` (pre-included into every native TU; `WW_RELEASE_TRACE=1`): a 65,536-entry ring of every native `cudaMalloc`/`cudaMallocAsync`/`cudaFree`/`cudaFreeAsync`/pool trim/pinned-host alloc and free plus the Rust-side allocation and raw-free sites, dumped with the live map and `/proc/self/maps` on any fatal CUDA error; `tools/match_release_trace.py` maps a kernel-log fault address to its history. Reproduction: repeated cold six-client 400k primes on `main` (`fa4dfac`) + trace. Attempt 2 of the first batch faulted at 21:15:09 PST (Xid 31 on GPU 2, `0x7d9f_cbc8c000`, `Could not retire peer work (700)`): **no traced device allocation ever covered the address** (25,674 entries, no ring wrap; not a slot, scratch, attention buffer, mirror or peer buffer; pool trims released nothing), and it lies 434 GiB above the highest device pointer, where the process map holds pinned host memory and the checkpoint `mmap`s. The fault is therefore not an evicted-slot or scratch read-after-free; the leading candidate is a kernel on the peer GPU reading an unmapped host address. The extended image then ran 16 primes (8 production, 4 at 512 MiB headroom, 4 with map snapshots) without a fault; today's rate on this protocol is 2 in 18. Trace committed to `main` (off by default); production unchanged. [Report](reports/release-trace-20261204.md) · [Raw runs and dumps](results/agents/release-trace-20261204/)

**Release trace loop paused without a second catch (2026-12-05).** Nine more cold six-client 400k primes on `release-trace-v2-20261204` (`v4-prod-1` to `v4-prod-9`, production settings, map snapshots) all completed in 214.5 to 215.3 s with no trace dump and no new Xid. The v2 image is now 0 faults in 25 primes, while the non-v2 runs on the same protocol faulted 2 times in 3 primes. At a 1-in-9 rate, 25 clean runs have a probability of about 5%. The leading explanation is therefore that the v2 image's Rust-side traced wrappers change allocation timing and hide the race, although this is not proven. The loop was stopped on request after `v4-prod-9`; the `v4-prod-10` container was removed during boot before any request was sent. No address was classified and no code changed; production is unchanged. Next time the GPUs are free, rerun on the v1-style native-only trace image (`release-trace-20261204`), keeping the process-map dump. [Report](reports/release-trace-20261204.md#v4-follow-up-25-fault-free-primes-on-the-v2-image-2026-12-0405) · [Raw runs](results/agents/release-trace-20261204/)

**Coding-prime catch: the Xid 31 address was never mapped (2026-12-05).** Production `latest` faulted about 40 s into a cold six-client 404k coding prime (`six_streams.py --seed 26611502719397 --input 404000 --output 128`, device 0, `0x7e56_8027a000`), so the trace loop moved to that workload. It ran on the native-only trace image `release-trace-native-20261205` (`15dbb10`: v2 header, Rust wrappers reverted), production settings, fresh prefix directory, map snapshots at 30 s and 165 s. Attempts 1 and 2 were clean (211.4 / 212.2 s). Attempt 3 faulted 115.5 s in: Xid 31 on `f1:00` (device 1, peer), `0x786f_95913000`, worker `stream-fence failure, error 700`, full dump (20,493 entries, no wrap). The matcher found no traced range, nothing live, and **no process mapping**: the address is 109.6 GiB above `ld.so` (the top of the `mmap` area) and 547 GiB above the device region, so it was never valid in the process. The process had released no pinned host memory (49 `host_alloc`, 0 `host_free`). The 2 s before the dump held only plain workspace regrowth, three 15→16 MiB peer-index mirror regrowths and empty pool trims, all in the device range. It matched checkpoint shard 25 in the previous attempt's process, but any fault address hits some other snapshot's checkpoint band about 1 time in 19, so this is not evidence. Conclusion: the prompt-path Xid is a bad pointer value (an out-of-range index or descriptor, or a stale loaded pointer), not a use-after-free, which is why no fence helped. It occurs on both owner and peer. Attribution to a kernel is still open, so no code changed and production is unchanged. Coding prime fault rate: 2 in 4 (essay: 1 in 9). Next: the same loop with lightweight GPU core dumps (`CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1`, `CUDA_ENABLE_LIGHTWEIGHT_COREDUMP=1`) to name the faulting kernel and PC. [Report](reports/release-trace-coding-20261205.md) · [Raw runs](results/agents/release-trace-coding-20261205/)

**GPU core-dump loop on the coding prime: eight clean primes, no core (2026-12-05).** Same image (`release-trace-native-20261205`), production settings and coding prime as the catch above, plus `CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1` and `CUDA_COREDUMP_GENERATION_FLAGS=skip_nonrelocated_elf_images,skip_global_memory,skip_shared_memory,skip_local_memory,skip_abort` writing to `/prefix` (driver 615.71.09 has no `CUDA_ENABLE_LIGHTWEIGHT_COREDUMP`; the generation flags replace it). All eight primes completed in 211.8 to 213.4 s with no Xid, trace dump or core, and identical response hashes across attempts and against the earlier clean coding primes. The coding-prime rate is now 2 faults in 12 primes, so 8 clean primes are about 23% likely at that rate: no evidence that coredump mode hides the fault, and the earlier ~50% estimate was too high. A deliberate out-of-range read (`base[0xF000_0000 * 64]` from a valid `cudaMalloc`) checked the pipeline: in the same container setup it wrote a 466 KB core that `cuda-gdb` (`target cudacore`) resolved to kernel, line, PC, SM/warp and registers (Xid 13 + 43 under the trap handler). Without the core-dump environment the same read gave exactly the production signature, `Xid 31 ... GPCCLIENT_T1_0 ... FAULT_PDE ACCESS_TYPE_VIRT_READ`. Trap: with `skip_abort` the application saw `no error` after the dump, so drop it next time. No kernel named, no code change; production unchanged. Next: the same setup without `skip_abort` for about 17 primes, or a per-stream launch ring dumped with the release trace. [Report](reports/release-trace-core-20261205.md) · [Raw runs](results/agents/release-trace-core-20261205/)

**Native vs vLLM on the 404k coding fixture: vLLM leads by 55% (2026-12-05).** TODO item 1 step 1. One session, arms in the order native A1, vLLM B, native A2, native D (released drafter), 600 W per GPU, fresh prefix tier per arm (vLLM on a fresh LMCache directory), native `latest` (`dc75087`) at production settings with GPU core dumps enabled (no `skip_abort`). Coding fixture (`long_decode.py`, six ~404k transcripts plus a coding turn, 768 tokens, six measured waves, identical token sequences on both engines, verified through vLLM `/tokenize`): median upstream / whole-wave **native 275.6 / 273.0 and 278.9 / 276.4, vLLM 430.4 / 406.5 (+55% / +48%)**. Tokens per step are about equal (native ~4.6 per sequence per pass, vLLM ~4.8), but a native target pass takes 99–102 ms against 64–71 ms per vLLM step. Native accepts more per step on code (4.12 learned tokens per round against DSpark 3.78), so the gap is step time, not drafting. Cold coding prime: native 213–215 s; vLLM 472.5 s, prefilling the six prompts one after another. vLLM had 0 preemptions, all reuse came from the device prefix cache, and its output hashes changed every wave; native hashes were identical across all 14 waves. Essays (`long_ctx.sh`, WAVES=3): native 176.9 / 171.4, vLLM 171.0 (first wave 113.0 while compiling), released drafter 182.9: parity this session. The released drafter changed acceptance by only 0.01–0.02 tokens per round (0.82 against 0.80–0.81), because the 0.4 confidence gate limits prose proposals to ~1.15 per round for either drafter; vLLM lands 1.32 of 5 per step on prose. No fault in 5 native boots (Xid count stayed at 11, no core); the coding prime now stands at 2 faults in 14. Tool fix: `long_decode.py --external` now enforces stream overlap on measured waves only, because vLLM's cold wave 0 serialises the prefills. Decision: native does not lead at 404k on the production workload. TODO items 3–4 are required; item 5 drops in priority; next, profile the native six-row 404k coding step. Production unchanged. [Report](reports/vllm-gap-coding-20261205.md) · [Raw runs](results/agents/vllm-gap-coding-20261205/)

**Profile of the native 404k coding decode step: host-bound, led by per-layer reclaim churn (2026-12-05).** TODO item 1 after step 1. Two boots of `latest` (`dc75087`) at production settings plus `WW_NVTX=1 WW_STEP_TIMING=1`, under `nsys launch` at 600 W per GPU. Boot 1 used `harness/nsys.yml` (backtraces). Boot 2 used CUDA + NVTX only, because backtraces inflated the 404k step from ~117 to 132 ms. Each boot ran a cold coding prime (213 s), `long_decode.py` on the gap report's histories with 6 s captures in waves 2 and 4, then `edit_scaling.py --clients 6` (25k) with two captures; boot 1 also ran a 404k essay wave. Outputs were hash-identical to the gap report's A1 in every wave, with no Xid and no request error. Light-trace step: **404k 116.9 ms** (untraced 98–107 ms per pass), **25k 89.4 ms** (~85 ms untraced with ~63 verify rows, so the step is not ~40 ms). At 404k both GPUs are idle for 56.3 ms per step (25k: 37.0), one GPU works alone for 42.7 (33.4) and both for 17.9 (19.0). Kernels total 78.4 GPU-ms against 71.4: expert `project` 38.1, dense 19.4, attention core 5.4, indexer 6.2 (scoring 0.6 → 3.4 ms, `score_mma_keys` 10–13 → 46–100 µs per launch, top-k +0.9). Context therefore adds only ~7 GPU-ms. The host adds the rest. Per-layer expert acquisition (`res_acquire`, after the route read-back, with both GPUs idle) takes 43.3 ms per step (25.1 at 25k). Inside it, **852 `cudaFree` per step (14.2 ms, all inside both-GPUs-idle windows; 25k: 485)** come from `capacity()` reclaiming pooled transients that the next layer's attention re-allocates (490 `cudaMalloc`, 11.0 ms), plus ~12.7 ms of per-free event bookkeeping and 12.0 ms of host code. The attention phase is owner-only: 27.4 ms of wall time per step. Expert fetches are 29.9 per step at 404k (0.75 per layer: 20.2 P2P into GPU 2, 9.7 host uploads) against 4.5 at 25k, mostly overlapped with other work. The drafter takes 7–9 ms of host time per step against 0.7 ms of kernels. Host CPU sampling was not permitted (`perf_event_paranoid=4`, nsys CPU sampling refused). Under CUPTI the driver disables GPU core dumps. Analysis fix: `nsys_gap_api.py` double-counted backtraced calls (outer plus `_v3020` rows), so earlier `p36`/`p38` allocator and sync gap times may be up to 2× high. Ranked levers (ms per 404k step): no decode reclaim/arena 15–22, overlap owner-only attention (two-home decode, stages B–C) 10–14, `res_acquire` host code 5–8, drafter host time 3–6, full-step graphs after those 5–10, fetch balance 2–4, indexer ≤3. TODO item 1 re-ranked: the arena comes first, then two-home decode, then graphs. The graph step now carries the review's correction (≈0% replay with step-level miss fallback, 4–8 weeks). Production unchanged. [Report](reports/profile-coding-404k-20261205.md) · [Raw runs](results/agents/profile-coding-404k-20261205/)

**Allocator flags on the 404k coding fixture: lazy capacity +7% (2026-12-05).** TODO item 1 step 3, first experiments. `latest` (`dc75087`) at production settings plus `WW_STEP_TIMING=1`, 600 W per GPU, GPU core dumps on (no `skip_abort`), fresh boot and empty prefix tier per arm. Each boot ran a cold coding prime (211.8–220.9 s), `long_decode.py` on the gap report's histories (six measured waves) and the 25k C6 check on the same boot. Order: `S0` trace, C1, RM64, RM256, C2, LAZY, PC1, C3, PC2, C4; then C5, LAZY, LAZY+PC2, C6, LAZY, LAZY+PC2, C7; then a trace boot under lazy. **Sizing** (`WW_ALLOC_TRACE=1`): 704 fresh transient allocations per 404k step (17.6 per layer; 25k: 181), ≤ 6.0 GiB per step by count × site maximum. About 85% are ≤ 10.5 MiB; the bytes sit in the indexer selection (46 MiB), step-level scheduler (41 MiB), drafter (21 MiB) and attention projection (10.5 MiB) buffers. The estimated arena is ~0.5–1.5 GiB per GPU; peak live bytes were not measured. **Results** (coding median upstream; controls 275.2–282.1, 25k 532.1–537.4): `WW_RECLAIM_MIN_MIB=64` 241.4 (−12 to −14%, 25k −12%) and `=256` 150.6 (−45%), because the kept transients evict experts and the drafter's step time doubles. `WW_POOL_CLASSES=1` 276.2 (flat, 25k −3.5 to −4.1%) and `=2` 275.4 (flat, 25k −2.3%). **`WW_LAZY_CAPACITY=1` 299.8 / 299.4 / 297.7 in three brackets over two sessions (+5.5 to +8.5% against both neighbours; 25k 558.5 / 561.1 / 564.5, +4.1 to +5.9%)**, with host forward time 80.5 → 74.2 ms per step and allocations 704 → 456 per step. `LAZY_CAPACITY=1 POOL_CLASSES=2` 296.8 / 299.6 (25k +2.4 to +3.9%). All outputs were hash-identical to the gap report's A1 (coding 42/42 per arm, 25k identical, primes byte-identical). The cost: in the 25k phase after the 404k waves, lazy arms reached 18–94 MiB free (controls 162–1,008; lazy+classes 134–446), with no extra OOM retry, error or Xid. No fault in 18 primes (Xid count 11 throughout), no core. **Lazy capacity is promotion material on throughput, pending the memory gates (400k needle, `mixed.sh`, Pi replay and cold burst, 400k essay A/B/A); lazy plus decode-only classes is the fallback.** Production unchanged. The arena is still worth building: 456 allocations per step remain, driven by the 0.75 misses per layer. [Report](reports/alloc-flags-coding-20261205.md) · [Raw runs](results/agents/alloc-flags-coding-20261205/)

**Decode arena A/B on the 404k coding fixture: not promoted (2026-12-05).** TODO item 1 step 3. Image `ds4-flash-rs:decode-arena-20261205` (branch `experiment/decode-arena` at `d5617b1`, cut from `main`, which carries the unpromoted batched slot fence). The two-GPU peer-side-stream arena regression passed before any boot. Same protocol as the allocator-flag run: production settings plus `WW_STEP_TIMING=1`, 600 W, a fresh boot and prefix tier per arm, GPU core dumps on, cold coding prime, `long_decode.py` (six measured waves), 25k C6 on the same boot, and `decode_arena` counters snapshotted per phase. Order: C (`WW_DECODE_ARENA=0`), B1 512 MiB, C, B2 1024 MiB, B3 512 MiB + `WW_LAZY_CAPACITY=1`, C, then `latest`. Results:

- Outputs were hash-identical everywhere (coding 42/42 against A1, 25k identical), with 0 fallbacks, no OOM failure and no Xid in measured arms.
- Controls: coding 214.0 / 206.7 / 224.6, 25k 516.2 / 525.8 / 520.1.
- B1: coding 232.9 (+8.8 / +12.7%) but 25k **454.4 (−12 to −14%)**, with 25k expert fills per token 3.2×.
- B2: coding 201.9 (−2 / −10%), 25k 481.6, coding fills 1.5–1.75×.
- B3: coding 228.4 (inside the noise), 25k **576.4 (+10%)**, which lazy alone explains.
- Every arena arm sits at its cap on both GPUs, growing and evicting ~45 buffers per 404k step (9 at 1 GiB) next to ~1,250 hits.
- `latest` in the same session: **278.2 / 535.2**. The fence base costs −23% on coding (host draft time 17–19 ms against 7.9 per step).
- Rejected as built; B4 not run; branch not pushed. Next: a fence-free rebuild, row-count-bucketed classes, and live-byte sizing.
- Fault: the first control attempt (arena code off) faulted in the cold prime and wrote the first GPU core of the prompt-path Xid (next paragraph).

[Report](reports/arena-ab-20261205.md) · [Raw](results/agents/arena-ab-20261205/)

**First GPU core of the prompt-path Xid: a 64-head LSE stride on a 32-head workspace (2026-12-05).** The arena session's first control boot faulted 130 s into the cold coding prime (`Xid 13` MMU fault on host GPU 1 under coredump mode; count 11 → 17).

- **Kernel and instruction:** `cuda-gdb` names `sparse_mla_prefill_mg_kernel<DSV4, BF16, 32, 64, 2>`, the head-parallel window attention from `native/flash_mla.cu`. The faulting instruction is the rope prefetch `LDG.E [entry + 0x1c0]` of a gathered window entry.
- **Operand:** the index row the warps were reading held FP32 values (5.74, 6.79, 0.98, …).
- **Cause:** `launch_heads<NUM_HEADS>` passes `stride_out_lse = 64` while `FlashWorkspace` sizes `lse` for 32 heads. The LSE of rows 128–255 therefore lands in the next slice, `swa_ids` rows 0–63, while those rows are still being read in the same launch. The workspace arithmetic in the core matches exactly.
- **Consistency with the history:** a float read as an index lands ~550–600 GiB past the buffer, which matches the never-mapped addresses of the earlier catches. It also explains the timing sensitivity, the prompt-only and both-GPU pattern, and why lifetime fences never helped.
- **Fix (not applied):** pass `NUM_HEADS` as the stride, then validate with a canary test and repeated cold coding primes.

[Analysis](reports/release-trace-core-20261205.md#catch-on-2026-12-05-0644-pst-sparse_mla_prefill_mg_kernel-read-window-indices-that-held-lse-floats)

**`WW_LAZY_CAPACITY=1` promotion gates on `latest`: all pass (2026-12-05).** Production image (`dc75087`), production settings, 600 W, fresh boots, core dumps on. Results:

- **Cold 400k needles:** 5/5.
- **`mixed.sh`:** lazy 100k 198.0 / 201.4 / 207.4 and 400k 185.8, against controls 198.2 / 186.1 / 183.6 and 173.6, and 203.3 / 192.4 / 193.2 and 178.0. Outputs were identical to the repeat control; one control differed in stream 0, so boots of the same workload are not always identical.
- **400k essay A/B/A:** 172.5 → **190.3** → 177.9 tok/s (mean over three waves, +7.0 to +10.3%; all waves identical to the second control). Round 35 found this flag flat on essays under an older image.
- **Essay → 6 × 100k check:** clean (prime 48.3 s, 203.2 tok/s).
- **Across eight boots:** no `out of memory`, `recovery=exhausted`, request error, core or Xid. The lowest free VRAM was 156 MiB (lazy essay) against 144 (control essay).
- **Recommendation (not applied):** promote on `tp2-peer-cache-fence-20261204` by adding `WW_LAZY_CAPACITY` (default 1) to `deploy/profiles/tp2-prefill.yml`, `"1"` to the model-cli template, and adding it to the harness `production.env`.

[Report](reports/lazy-capacity-gates-20261205.md) · [Raw](results/agents/lazy-gates-20261205/)

**Round 68a promoted (2026-12-05, ~08:00 PST): `WW_LAZY_CAPACITY=1` on the unchanged production image.** All promotion gates passed (needles 5/5, mixed sequence clean and faster, 400k essay A/B/A +7–10 % with identical outputs, essay→6×100k OOM check clean, no OOM/Xid). Applied to `deploy/profiles/tp2-prefill.yml` (default 1), the harness `production.env` (removed from the experimental list), the model-cli template and the live service (`model-cli switch dsv41-flash-rust`). Image stays `ds4-flash-rs:tp2-peer-cache-fence-20261204` (`dc75087`). Six-stream 404k coding goes from ~276–282 to ~298–300 tok/s, 25k C6 from ~532–537 to ~558–564. [Gates](reports/lazy-capacity-gates-20261205.md) · [A/B/A](reports/alloc-flags-coding-20261205.md)

**Prompt-path Xid 31 fixed and promoted (2026-12-05, 11:04 PST): `ds4-flash-rs:tp2-r68-lse-fix-20261205`.** The 32-head (head-parallel) FlashInfer prompt launch wrote its LSE with a row stride of 64 into a `rows × 32` slice, so rows 128–255 overwrote the window indices that the same launch reads. The fix (`191959e`) passes the head count as the stride and adds a launch guard.

- **Canary.** The model-free canary fails on the old code (index row 0 = FP32 LSE 7.20, expected 1) and passes on the fix.
- **Primes.** 17 of 17 cold six-client 404k coding primes on the fixed image were clean: Xid 17 → 17, no core, prime 212.3–213.7 s, all 102 responses equal to the reference.
- **Fixed vs `latest` in the same session.** Coding decode 299.0 / 298.4 vs 299.8 tok/s with all 42 responses per arm identical. 25k C6 528.1 vs 520.4 tok/s, identical 12/12. Cold 196k TTFT 16.22 vs 16.13 s, identical hashes.
- **Needles.** 400k 5/5. 100k 5/5 at 2,000 tokens; at 400 tokens it misses the known depth-0.3 case.

The pre-fix rate over all 42 recorded coding primes was 3 faults (about 1 in 14), so the clean primes are weak evidence on their own; the canary and the core are the proof.

**Applied:**

- `latest` retagged;
- the `deploy/profiles/tp2-prefill.yml` default image and the model-cli template switched;
- the live service switched;
- `prod/drop-slot-fence` and the fix merged into `main`, so the stream-wide slot fence is gone from `main`.

[Report](reports/lse-stride-fix-validation-20261205.md) · [Fix](../docs/notes/flash-mla-lse-stride-fix-2026-12-05.md) · [Raw](results/agents/lse-fix-validation-20261205/)

**Candidate r68 flags qualified; `WW_FREE_BATCH=1` and `WW_WARMUP_DECODE=1` promoted (2026-12-05, 14:33 PST): `ds4-flash-rs:tp2-r68b-20261205`.** TODO item 1, steps 3–6. Image `candidate-r68-20261205` (`candidate/r68` at `4ce7554`: the production line, the LSE fix and the five flag-gated features). All six pre-qualification GPU tests passed. The session ran A/B/A arms on the 404k coding fixture plus 25k C6 on the same boot, 600 W, `WW_STEP_TIMING=1 WW_MOE_STATS=1`, core dumps on. Control P was `WW_WARMUP_DECODE=0 WW_DECODE_ARENA=0`; six controls measured 300.0–302.2 tok/s on coding and 510.9–518.7 at 25k.

- **`WW_FREE_BATCH=1` (one all-stream fence per reclaim): promoted.** It won 3 of 3 brackets: 313.6 / 314.1 / 315.0 tok/s, +4.1 to +5.0 %. Host forward time fell 73.8 → 70.5–70.9 ms per step. 25k C6 +1.2 to +1.7 %. Expert fills ×1.00. 400k needles 5/5. 400k essays 186.6 → 198.4 (+6.3 %, identical outputs).
- **`WW_WARMUP_DECODE=1`: promoted.** Boot +4.9 s; hashes identical including wave 0; first-wave TTFT and decode unchanged within noise.
- **`WW_DRAFT_BATCH_SELECT=1`: flat.** +0.5 / 0.0 %, `draft_ms` −0.15 ms.
- **`WW_SLOT_TABLE_BATCH=1`: flat.** −0.1 / +0.1 %.
- **`WW_PIN_DRAFTS=owner`: rejected.** −3.6 / −3.4 %. The drafter's uploads went to 0, but target verify uploads rose +52 % and forward time +4.8 ms.
- **Union confirmation.** `FREE_BATCH=1 WARMUP_DECODE=1` gave 312.7 tok/s.
- **Faults.** All outputs were hash-identical to the references (prime, coding A1, 25k). There was no fault, core or Xid (17 → 17) in 18 boots, and no OOM beyond the controls' recovered retry lines.
- **Applied.**
  - `latest` retagged;
  - the profile and model-cli template defaults (image `tp2-r68b-20261205`, both flags `1`);
  - harness `production.env`;
  - the live service;
  - `candidate/r68` merged into `main`.
- **Gap to vLLM.** Coding is now ~313 tok/s against vLLM's 430.

[Report](reports/candidate-r68-flags-20261205.md) · [Raw](results/agents/candidate-r68-flags-20261205/)

**E0–E2: re-profile, env re-tests and a 404k coding hot set; nothing promoted (2026-12-05, 14:41–17:27 PST).** TODO item 1. Production `tp2-r68b-20261205` (Round 68b settings), 14 boots, 600 W, core dumps on except the nsys boot.

- **E0 (light nsys, CUDA + NVTX, 404k coding wave).**
  - The step fell from 116.9 to 90.8 ms traced (~80 ms untraced: draft 7.8 + forward 70.7 + finish 1.5).
  - Both-GPUs-idle time fell from 56.3 to 28.8 ms.
  - `res_acquire` fell from 43.3 to 15.8 ms. Its event bookkeeping went from 12.7 to 0.3 ms and its host code from 12.0 to 2.7 ms. `cudaFree` went from 852 calls (14.2 ms) to 604 (10.7 ms) per step.
  - Attention `cudaMalloc` went from 490 (11.0 ms) to 363 (8.6 ms).
  - Kernels are unchanged (79.7 GPU-ms), and so are fetches (30.8 per step).
  - The route read-back (`res_wait`) grew from 17.6 to 24.5 ms, but 24.1 ms of it is waiting for `route_topk_kernel` behind the owner-only attention. The API overhead is 0.16 ms per step (3 µs per call), so E6 is dropped (≤ 0.4 ms).
  - The largest remaining host block is `cudaFree` in both-idle windows (11.7 ms, the E3 target), then the owner-only attention phase (27.3 ms wall, the E4 target).
- **E1 (A/B/A on coding).**
  - `WW_RESIDENT_NOWAIT=1`: −0.8 / −0.9 %.
  - `WW_POOL_CLASSES=2`: −0.4 / −0.8 %.
  - Both had flat 25k results, identical outputs and unchanged host forward time. Both rejected.
- **E2 (hot set re-planned from `WW_EXPERT_STATS` on the coding fixture).** Production's `cold-local.json` leaves 19.5 % of 404k coding decode routings on cold experts (0.17 % on its Nov 29 source workload).
  - `cold-coding404k` (W = 50, 1,861 of 4,900 cold experts changed): coding +5.2 / +5.3 % (331.7 tok/s), coding fills ×0.58, forward −4.1 ms. But 25k C6 −4.3 / −5.0 % with 25k fills ×2.44. 400k essays −0.6 %.
  - A merged plan (404k + Nov 29 coding stats, 1,308 changed): coding +3.7 / +4.4 %, 25k −3.4 / −3.4 %, 25k fills ×1.80.
  - Both fail the 25k and fills gates and are not promoted. The fixed-size pinned set trades 404k coding against 25k edits. The plans are kept with the receipts.
- **Checks.** All outputs were identical (prime, coding A1, 25k, essays). Xid 17 → 17, no core, no fatal line.

[Report](reports/e0-e2-20261205.md) · [Raw](results/agents/e0-e2-20261205/)

**E3 and E4: decode arena v2 promoted, two-home threads rejected (2026-12-05, 17:40–22:40 PST).** TODO item 1. Each branch was merged with `main` and run as production code plus its own feature (images `arena-v2-20261205`, `two-home-threads-20261205`), from its own worktree's harness. 25 boots, 600 W, core dumps on except the nsys boot.

- **E3 (`WW_DECODE_ARENA=2`, per-step bump arena with fence-free same-stream reuse).**
  - The two-GPU canary and the v1 peer test passed.
  - Poison-mode lifetime boot: 1,159,329 checked returns, no overrun, no survivor, all hashes equal.
  - A/B/A (C1 A1 C2 A2 C3 M1 C4 M2 C5) with a 256 MiB (A) and a 128 MiB (M) cap: coding +10.4 to +11.8 % against every neighbour (347.1–349.5 against 311.7–314.3 tok/s), forward −8.6 ms per step (70.7 → 62.1), 25k C6 +6.1 to +6.6 %.
  - Fills: the 256 MiB cap gave coding fills ×1.08 / ×1.03; the 128 MiB cap gave ×0.99 / ×1.01 (25k ×0.93–0.95) at the same speed.
  - 128 MiB at 400k: essays +12.4 / +13.3 % in two pairs, needles 5/5.
  - Outputs identical everywhere (the 400k essays have a pre-existing second output class across boots, seen with the arena off too). VRAM floors and boot time as the controls.
  - **Promoted with the 128 MiB cap.**
- **E4 (`WW_HOMES=2 WW_HOMES_THREADS=1`).**
  - The threads ran 4,000+ passes with no failed, stopped or serial step and cut forward time 6.1 ms against serial two-home.
  - The two-home path stays far behind single home: coding 198.1 against 313.2 / 313.0 tok/s (−36.7 %), 25k wave 0 −13 %, coding fills ×5.1, coding VRAM floor 8 MiB.
  - The nsys window shares show both-busy 0.118 against 0.195 for single home, and both-idle 0.550 against 0.317.
  - Bitwise identity is untestable: serial two-home changes 4 of 6 coding outputs from boot to boot, `WW_HOMES=2` changes single-session 25k outputs, and every two-home boot failed the six-client 25k content check at wave 1. All of this is pre-existing on the serial path.
  - **Rejected.** The branch is pushed to origin, not merged.
- **Checks.** Xid 17 → 17, no core, no fatal line, no `recovery=exhausted`, no scratch recovery. All 20 cold 404k primes matched the references.
- **Applied:**
  - `main` merge `9163b2b`;
  - image `tp2-r68c-20261205` = `latest`;
  - profile and model-cli template defaults `WW_DECODE_ARENA=2`, `WW_DECODE_ARENA_MIB=128`;
  - harness `production.env`;
  - the live service.

[Report](reports/e3-e4-20261205.md) · [Raw](results/agents/e3-e4-20261205/)

**E0 on r68c and C1 404k native vs vLLM (2026-12-05, 22:43–23:33 PST).** TODO item 1, the re-profile after the E3 promotion. Production `tp2-r68c-20261205` with `WW_DECODE_ARENA=2 WW_DECODE_ARENA_MIB=128 WW_FREE_BATCH=1 WW_LAZY_CAPACITY=1 WW_WARMUP_DECODE=1`. One session, 600 W: NS (nsys light), N1 (native C1), V1 (vLLM), N2 (native C1), T1 (`WW_ALLOC_TRACE=1`). From 23:00 the user's budget capped samples at 2 waves; NS and N1 had already started with 6.

- **E0.**
  - Light-trace 404k coding step **80.0 ms** (was 90.8; w4 80.1). Both-idle 17.5 ms (was 28.8); both busy 17.9; one GPU alone 44.6.
  - `res_acquire` 6.3 ms (was 15.8): 56 `cudaFree` (1.8 ms, was 604 / 10.7). Attention `cudaMalloc` 26 per step (0.19 ms, was 363 / 8.6).
  - The host now waits **33.9 ms per step in `res_wait`** (was 24.5; API overhead 0.14 ms). The new `nsys_wait_split.py` shows what the owner GPU does in that wait: attention + indexer 15.7 ms, the previous layer's expert tail 3.8, residual 2.3, router and shared expert 2.0, and **9.8 ms idle waiting for the peer**. Of the idle time: peer experts and P2P fetches 3.4, the peer's TP-dense half plus wires 3.5, both idle 2.9.
  - The largest remaining allocator site is the **peer-collect destination in `forward_resident`** (pooled because the peer's copy engine writes it): 34.8 `cudaMalloc` (4.5 ms) + 5.5 × 720 µs `cudaFree` (3.8 ms) in `res_launch`, re-reclaimed by `capacity()` each layer. The `WW_ALLOC_TRACE` boot confirms it as the top pool-miss site.
  - Unchanged: expert fetches 31.9 per step (5.6 ms of both-idle with the copy engine busy) and the owner-only attention phase (26.8 ms wall).
  - Drafter window 7.65 ms (was 8.8). Arena v2: 0 fallbacks or grows in coding, high water 101 / 112 MiB.
- **C1 404k (`long_decode.py --clients 1`).**
  - Native 223.9 (N1, 6 waves, ±0.1 %) and 220.1 (N2, 2 waves) against **vLLM 271.8** (2 waves, 265.6 / 278.1): **vLLM +21 to +23 %**.
  - Native commits 5.85–5.96 tokens per step against vLLM's 4.95–5.07 (code drafter 4.86–4.90 per round against DSpark 3.95–4.07), but its step is 26.6–26.7 ms against 18.2–18.6.
  - Native first token 0.15 s against 0.42.
- **25k C1: native +40 %** (332.8–339.8 against 238.0, same prompt, 1 wave each).
- **C6 404k in-session.** vLLM 375.7 (358.9 / 392.5 right after its cold prime, 251.8 s) against native 336.5 (N2) and 350.8 (NS): +8 to +12 %, or +23 % against the earlier 6-wave vLLM 430. vLLM's waves climb within a session.
- **N1 note.** N1 ran C1 first, so its C6 wave 0 restored client 1 while clients 2–6 prefilled cold together: a second, stable output class for clients 2–6. This is the pre-existing cold-prefix class effect of TODO item 6. N2 (C6 first) matched A1 18/18.
- **Re-ranked levers** (replacing E1–E4; E5 parked, E6 dropped):
  1. F1, persistent peer-collect buffers (3–6 ms, low risk);
  2. F2, `WW_RESIDENT_NOWAIT=1` re-test (0–5 ms, env-only);
  3. F3, `cudaMemGetInfo` accounting (0.5–1 ms);
  4. F4, fetch placement and pin budget (2–4 ms, 25k trade);
  5. F5, `WW_TP_DENSE=0` at decode (measure);
  6. F6, GPU-routed drafter MoE;
  7. F7, indexer top-k kernels;
  8. F8, context-parallel decode attention;
  9. F9, full-step graphs.

  Overlapping the drafter of step N+1 with step N is impossible: it needs step N's verified hidden state.
- **Checks.** 5 boots, Xid 17 → 17, no core, no fatal line. All primes matched. Production restored on r68c.

[Report](reports/e0-r68c-c1-20261205.md) · [Raw](results/agents/e0-r68c-c1-20261205/)

**F2: `WW_RESIDENT_NOWAIT=1` on r68c (2026-12-05, 23:42–23:44 PST).** TODO item 1, lever F2. **Blocked, not measured.** One boot-only check (X0: production.env + `WW_RESIDENT_NOWAIT=1`, 600 W, fresh prefix tier, core dumps on) logged `decode arena v2: WW_DECODE_ARENA=2 refused … WW_RESIDENT_NOWAIT="1" is outside the audited decode path: the resident MoE skips its peer join`, and `/metrics` showed `decode_arena_v2.enabled: false`. A pure flag flip would have measured NOWAIT-without-arena against the arena, so the A/B/A was not run, and no code was changed.

- **Second finding.** `forward_resident` takes the NOWAIT branch only when `WW_MOE_STATS` is off (`!…metrics`, also `!gpu_dispatch_verify()` and no `WW_EXPERT_STATS`). E1's N1 arm (r68b) ran with `WW_MOE_STATS=1`, so it ran the waiting path: **E1's NOWAIT rejection is void.**
- **Unblocking F2 needs:**
  - an arena audit of `resident_nowait_layer`: the un-joined peer slices, the upper-bound kernels launched before the read-back, the fix-up's acquire/evict and transients, and the pooled peer collect;
  - poison, foreign-thread, identity and Xid evidence;
  - an allow-list change;
  - an A/B/A with `WW_MOE_STATS` unset in every arm.
- **Checks.** Xid 17 → 17, no core. Production restored on `tp2-r68c-20261205` (healthy, smoke OK, arena v2 enabled).

[Report](reports/f2-resident-nowait-20261205.md) · [Raw](results/agents/f2-20261205/)

**F2 measured: `WW_RESIDENT_NOWAIT=1` with decode arena v2 (2026-12-05 23:59 – 2026-12-06 00:40 PST). Rejected on the measured no-wait path.** Image `nowait-arena-20261205` (`experiment/nowait-arena` `ee1ab1a`: arena v2 allow-list accepts NOWAIT, boot line `decode MoE path: …`, `/metrics` `decode_moe`). All arms ran production.env + `WW_MOE_STATS=0`, at 600 W with core dumps on; each boot did a cold 404k coding prime, then coding with 2 measured waves, then 25k C6 with 2 waves.

- **P1 (poison lifetime, NOWAIT + `WW_DECODE_ARENA_POISON=1`): pass.**
  - Prime 6/6, coding 18/18 and 25k 2/2 matched the r68c references.
  - `poison_checked` 1,414,893, unchecked 0; survivors, foreign-thread and disabled-steps all 0; no `POISON CHECK FAILED`.
  - `decode_moe` reported path `resident-nowait`, 44,160 no-wait layers, 0 waiting layers and 38.5 % fix-up layers.
- **A/B/A, C1 / X1 / C2:**
  - Coding: 341.5 / **315.4** / 340.4 tok/s (X −7.3 to −7.6 %; the C spread is 0.3 %).
  - `forward_ms`: 66.4 / **71.7** / 66.7.
  - 25k C6: 524 / 511 / 525 (−2.6 %).
  - Coding expert fills: 16.8k / **26.9k** / 17.4k (×1.55–1.60); 25k fills ×1.09–1.10.
  - Outputs identical, VRAM minima fine.
  - The X arm ran no-wait on every resident layer (23,960 coding / 18,600 25k, waiting 0). 54.6 % of its coding layers needed the post-kernel fix-up.
- **Cause (read from the code and counters, not traced).** The no-wait layer reads routes back only on a miss, so resident hits never reach `acquire` and are never LFU-touched. LFU then evicts hot experts. Fills rise ×1.6, and the serial fix-up (score read-back, `capacity()`, `acquire`, upload, second kernel) costs more than the saved read-back.
- **Decision.**
  - NOWAIT is rejected, which settles E1's void result.
  - The branch is merged into `main` (`325b8ed`): it is diagnostics plus a safe allow-list entry, and the C arms on its image matched the r68c references at 340–342 tok/s.
  - Production is unchanged.
- **Checks.** 4 boots, Xid 17 → 17, no core, no fatal line. Production restored on `tp2-r68c-20261205` (healthy, smoke OK).

[Report](reports/f2-nowait-arena-20261205.md) · [Raw](results/agents/f2-nowait-20261205/)

**F1 and F3 measured: peer-collect ring (`WW_PEER_OUTPUT_RING`) and cached free-memory accounting (`WW_MEMINFO_CACHE`) (2026-12-06 00:56–01:39 PST). Neither promoted; branch merged default-off.**

- **Setup.** Image `peer-ring-20261206` (`experiment/peer-output-buffers` with main merged, `e93fd8a`). Every arm ran production.env + `WW_STEP_TIMING=1 WW_MOE_STATS=0` at 600 W, with core dumps on and a fresh prefix tier. Each boot did a cold 404k coding prime, coding with 2 measured waves, then 25k C6 with 2 waves.
- **Ordering test.** It failed twice as written, both times as test-harness artefacts:
  - lazy module loading blocked the gated `collect A` for the whole 5 s hold;
  - a side-stream `cudaMemcpyPeerAsync` is serialized behind a peer copy queued on the held legacy stream (probe: 3.0 s against 0.01 ms), so the negative control could not see the race.

  The fix warms the kernels before the gate and uses a same-device side writer and a gated legacy-stream combine. After it, the test passed 4/4: legacy read A with B pending, unjoined read B (race detected), joined read A with B pending.
- **V1 (meminfo verify + ring): F3 fails.**
  - Outputs and ring counters were clean.
  - The estimate would have been **442 MiB above the driver in-step** on device 0 (534 MiB across a step boundary), all at a coding-wave tail. The matching ~460 MiB underestimate within 0.5 s points to an untracked transient. Its source is not found; engine-kernel local memory is ≲ 20 MiB.
  - Only 46 % of coding checks would have been served from the estimate; 44 % are prompt-scope. M and RM were dropped per the doc's rule 0b.
- **A/B/A, A1 / R / A2:**
  - Coding: 343.4 / **346.8** / 343.3 tok/s (+1.0 %, inside the noise).
  - `forward_ms`: 65.9 / **64.6** / 66.2. Draft and finish rose +0.25 ms each, so the whole step fell 0.8–1.2 ms.
  - 25k: 526 / 532 / 526.
  - Coding fills: 16.6k / **18.9k** / 16.8k (×1.13; V1 ×1.04).
  - 25k free-VRAM minimum: 1,006 / **130** / 960 MiB on GPU 1.
  - The ring held 72 MiB after the prime and 76–90 MiB at the end, not the designed ~16. It grew 18–25 times at 25k after warm-up.
  - Outputs were identical in all arms.
- **Decision.**
  - F3 is rejected as built; finding the untracked ~450 MiB class comes first.
  - F1 is not promoted: a small gain inside the noise; the fills, VRAM-floor and grows gates fail. Untested follow-up: one slot with an ~8 MiB cap.
  - The branch is merged into `main` (`a4633f4`), since the default-off controls reproduce r68c (hashes, 343 tok/s, 25k 526). Production is unchanged.
- **Checks.** 4 boots, Xid 17 → 17, no core, no fatal line. Production restored on `tp2-r68c-20261205` (healthy, smoke "OK", env unchanged).

[Report](reports/f1-f3-peer-ring-meminfo-20261206.md) · [Raw](results/agents/f1-f3-20261206/)

**F3's "untracked" ~450 MiB identified by CPU investigation (2026-12-06 PST, no GPU work): a session free followed by the expert cache refilling, not a hidden buffer.** The overestimates at the coding-wave tail are a finished 404k session's attention storage on device 0 being freed when the session ends: three ratio-2 compressed sources × ~138 MiB plus 20 window rings, ≈ 420 MiB real, ≈ 460 MiB as charged in 2 MiB granules. The expert cache refills that space over the next ~2 s. Both the free and the refill are tracked; the discrepancy is a timing lag between the counters and `cudaMemGetInfo`. The overestimates (42.7–43.9 s UTC) follow the session frees at 42.7 / 43.2 s and match the ±~450 MiB swings within 0.5 s; `V1.vram` shows device 0 free memory moving 1,020 → 1,836 → 1,464 → 1,080 MiB. Production (F3 off) is unaffected. To be safe, F3 would have to stop serving estimates around session frees and admissions and around pool growth. Cheapest GPU confirmation if ever needed: an nsys capture with `--cuda-memory-usage=true` around a wave tail. [Report §B](reports/f1-f3-peer-ring-meminfo-20261206.md)

**F9 stage B/C measured: decode graphs for the attention + dense + router segment (`WW_DECODE_GRAPH=2`) (2026-12-06 01:51–02:57 PST). Correct, not promoted; branch merged default-off.** TODO item 1, lever F9. Image `graph-bc-20261206` (`experiment/decode-graph-stage-bc` with `main` merged, `8e37136`), production.env + `WW_MOE_STATS=0`, 600 W, fresh prefix tier, core dumps on (except nsys), hang watchdog beside every flag-on boot, 2-sample cap. 8 boots.

- **Gating (G0, flag off, light nsys, new `nsys_graph_gate.py`).**
  - C1 404k: 26.7 ms per step. Inside the segments `=2` replaces (attention, expand gap, MoE entry), both GPUs are idle **1.14 ms per step**; C6: 0.76 of 79.
  - The host waits 9.2 ms per C1 step in `res_wait`. In that wait the owner runs attention for 4.5 ms and idles 2.85 ms, 1.63 of it with the peer idle too.
  - C1 is not host-bound, so the low end of the 2–6 ms estimate applies.
- **Identity and smoke: all pass.**
  - The driver accepts the multi-device captures (head 19 nodes, tail 37).
  - I1 (`VERIFY=1 STRICT=1`): prime ok, C6 18/18, C1 3/3, 25k 2/2, 85,280 replays, 45,440 route read-backs verified, 0 mismatches. All failure counters are 0 and `disabled` is false.
  - B36 (`BUCKETS=31,36`, since `36` never pads below the 32-row tile switch): 907,760 padded rows for 407,440 real, hashes equal.
  - INJ: `capture_failed` = 1 (status 901 / CUDA error 906 at the boot warm-up), `disabled` false, hashes equal, replays continue.
  - POI (arena poison): 391,740 checks, clean.
- **A/B/A, A1 / G / A2:**
  - C1 404k: 220.2 / **223.3** / 220.6 tok/s; step 26.59 / **26.23** / 26.54 ms (−0.33 ms, +1.3 %). Every C1 step was fully replayed on all 40 layers (31,040 replays = 388 × 80).
  - C6 404k: 341.6 / 345.4 / 341.6; forward 66.45 / 67.11 / 66.62 ms.
  - 25k: 526.6 / 525.6 / 524.8.
  - Fills: C1 1,065 / **1,223** / 1,040 (×1.16), coding ×1.05.
  - C1 free-VRAM floor 1,216 / 804 against ~1,487 / ~1,011 MiB (20 MiB arena + graphs; 1,360 graphs held).
  - Hashes are identical everywhere.
- **Decision.**
  - Not promoted. The C1 gain sits inside the cross-boot range of flag-off boots (220.1–223.9), and the fills and C1 VRAM-floor gates fail.
  - Launch and host-issue overhead of this segment is hidden behind GPU work at C1. B2, fence trimming and the indexer/compressor capture options are dropped on this evidence; stage D stays unscheduled.
  - The remaining C1 idle is the owner waiting on the peer, which points at F5 and F8.
  - Merged into `main` default-off (`2be4da5`). The A controls reproduce r68c. Production is unchanged.
- **Checks.** Xid 17 → 17, no core, no fatal line, watchdog silent. Production was restored on `tp2-r68c-20261205`.

[Report](reports/f9-graph-stage-bc-20261206.md) · [Raw](results/agents/f9-graph-bc-20261206/)

## Quality gate on production r68c (2026-12-06 PST)

No regression on the 2026-12-05 production line. The fresh boot used `ds4-flash-rs:tp2-r68c-20261205` with harness `production.env`, whose `WW_` settings match the running production container. Results, against the round 43/67 baselines:

- GSM8K 197/200 (98.5 %).
- HumanEval 159/164 (97.0 %).
- Needles: 400k 5/5; 100k 4/5 at the 400-token limit, with the known empty answer at depth 0.3; 100k 5/5 with 2,000 tokens.

All 364 probe items have the same pass/fail result and the same output-token count as the 2026-12-04 `peer-cache-fence` native run. The 2026-12-05 promotions (lazy capacity, batched free, decode warm-up, arena v2, LSE-stride fix, slot-fence removal) therefore left the probe outputs unchanged. Xid stayed at 17. The run logged two recovered pooled-scratch retry lines during the first cold 100k needle and had a minimum free VRAM of 574 / 610 MiB. Production was restored and healthy.

[Report](reports/quality-r68c-20261206.md) · [Raw](results/agents/quality-r68c-20261206/)

**F8 stage 1a and F2b measured: context-parallel decode index (`WW_CP_INDEX=1`) and the no-wait path with LFU touches (`WW_RESIDENT_NOWAIT=1`) (2026-12-06 03:18–04:44 PST). Neither promoted; both branches merged default-off.** TODO item 1. Images `cp-index-20261206` (`experiment/context-parallel-attention` with `main` merged, `e6f43dc`; the merge needed `None` for the new batch argument at the F9 graph body's `apply_span` call) and `nowait-lfu-20261206` (`experiment/nowait-lfu-touch` with `main` merged, `cbee496`). production.env + `WW_MOE_STATS=0`, fresh prefix tier, core dumps on, watchdog beside flag-on boots, 2-sample cap, each harness from its own worktree. 8 boots.

- **F8.**
  - The model-free two-GPU exactness test (`cuda_cp_index_matches_the_unsharded_scan`) passes with and without `WW_PREFILL_SAMPLED_TOPK=1 WW_BATCH_TOPK=1`.
  - The poison boot P8 is clean (1.78M checks). Hashes are identical. The boot log shows `context-parallel decode index active`, with 4 exchanges per step, 0 unavailable or fallbacks.
  - One shard rebuild per source per request (each restore makes fresh rows): ~66.5 MB per 404k request.
  - A/B/A: C1 220.0 / **219.2** / 219.7 tok/s, step 26.61 / **26.72** / 26.65 ms. C6 340.2 / **340.8** / 347.3, `forward_ms` 67.64 / **67.04** / 66.57. 25k 522.5 / 524.0 / 525.4.
  - Fills ×1.02–1.03. The coding VRAM floor on GPU 1 is 220 against 514 / 556 MiB (the documented shard + link cost).
  - Not promoted: the estimated −1.5 to −2.7 ms at C6 did not appear. Next, if revisited: an nsys capture with the flag on (is the owner scan on the critical path?), then stages 1b and 1c.
- **F2b.**
  - The poison boot P2 is clean (1.78M checks), on the no-wait path (route reads = layers, 0 waiting layers, 0 plan mismatches).
  - Fills are fixed: ×0.98–1.04, against F2's ×1.6.
  - A/B/A: C1 220.4 / **204.7** / 220.2 tok/s (−7.1 %), step 26.56 / **28.60** / 26.59 ms (+2.0 ms) at a 5.9 % fix-up share. C6 342.3 / **327.3** / 340.9 (−4.2 %). 25k 524.2 / 511.5 / 526.5 (−2.6 %). Hashes are identical.
  - Rejected: the no-wait layer itself costs ~50 µs per layer at C1; fix-ups explain ≤ 0.6 ms of the 2 ms.
- **Merges.** Both diffs are default-inert, and the controls reproduce r68c. They are merged into `main` default-off; the merged build passes the CPU suite (214 passed). Production is unchanged on `tp2-r68c-20261205`.
- **Checks.** Xid 17 → 17, no core, no fatal line, watchdog silent. Production was restored after each session.

[Report](reports/f8-f2b-20261206.md) · [Raw](results/agents/f8-f2b-20261206/)

**R3-1 measured: speculation settings at C1 404k (`WW_SPEC_K`, `WW_CONFIDENCE_THRESHOLD`, `WW_ADAPTIVE_DRAFT_BUDGET`) on the production image (2026-12-06 04:52–06:38 PST). Nothing promoted.** TODO item 1, round 3. Hypothesis: at C1 the step is latency-bound, so extra verification rows are nearly free. Ten boots of `tp2-r68c-20261205` with the r68c env, controls bracketing each arm. Workload per boot: cold 404k prime, C6 404k, C1 404k, 25k C6 (2 samples each). The five controls are tight: C1 220.2–220.7 tok/s (step 26.53–26.59 ms, 5.86 tokens per step, learned 6.35 proposed / 4.90 accepted per round), C6 338.1–342.7, 25k 525.0–526.1.

- **`WW_SPEC_K=9`: C1 227.7 (+3.2 %, above the 220.1–223.9 band).** It lands 5.39 per round (6.35 tokens per step) at +1.27 ms per step. But 25k is −3.3 % (508.0), C1 fills ×1.08 and C6 −1.2 %. Not promoted.
- **K=11:** C1 flat (220.3, step +2.0 ms, 5.34 per round at 0.67 acceptance), C6 −4.1 %, 25k −5.1 %. Rejected.
- **`WW_CONFIDENCE_THRESHOLD=0.3`:** C1 −0.6 %. C6 +3.0 % (352.5 against 341.9 / 342.7; accepted per round 4.41 against 4.12), 25k −1.3 %. Fails the C1 gate; the C6 result is a one-sample lead.
- **`WW_ADAPTIVE_DRAFT_BUDGET=1`:** inert at C1 (it needs a grouped draft batch; proposals are identical to the controls), C6 −3.2 %, 25k −2.2 %, coding fills ×1.13. Rejected.
- **K9 + CT3:** C1 +1.0 % (inside the band), 25k −3.3 %, C1 fills ×1.14. Rejected.
- **Reading.** Extra positions are not free at C1: ~0.64 ms per drafted position, drafter plus verify. K9 wins only because positions 8–9 still land ~0.49 tokens per step. Every K9 loss comes from batched steps, so the remaining C1 lever is a session-count-specific width (9 at one decoding session, 7 otherwise). That is a code change, R3-4.
- **Checks.** Hashes are identical in all 10 boots (prime, C6 18/18, C1 3/3, 25k 2/2), as greedy speculation requires. Xid 17 → 17, no core, no fatal line, watchdog silent. Production was restored on `tp2-r68c-20261205` (healthy, smoke "OK", env unchanged).

[Report](reports/r3-speculation-c1-20261206.md) · [Raw](results/agents/r3-spec-20261206/)

**R3-2 and R3-4 measured: one-tile dense policy (`WW_VERIFY_MX_TILES_UPTO`) and multi-row indexer scorer (`WW_DECODE_INDEX_MMA=3`) (2026-12-06 06:46–09:45 PST). Nothing promoted; both branches merged default-off.** TODO item 1, round 3. Images `verify-tiles-20261206` (`experiment/owner-phase-kernels` with `main` merged, `21cdd01`; that commit regenerates `override.yml`, which did not yet forward the flag) and `multirow-scorer-20261206` (`experiment/multirow-index-scorer` with `main` merged, `680104e`). The ignored GPU identity tests pass bit for bit on both branches. production.env + `WW_MOE_STATS=0 WW_STEP_TIMING=1`, fresh prefix tier, core dumps on (except nsys), watchdog on every boot, 2-sample cap, abx workload (cold 404k prime, C6 404k, C1 404k, 25k C6). 17 boots, including light-nsys gates and Part C. Nine controls (seven with C1): C1 220.0–220.5 tok/s (step 26.55–26.61 ms), C6 336.4–349.0 (`forward_ms` 66.08–66.64), 25k 524.9–526.9.

- **R3-2 (A1 / X64 / X48 / A2): a kernel win that does not reach the step.** One tile at 33–40 rows halves `wq_b` (41.1 → 21.5 µs) and `wo_b` (38.1 → 21.5 µs), and `wo_a` drops 37.3 → 32.3 µs (at 41–42 rows `wo_a` is slower on one tile, 40.4 against 37.8). Owner `mx_project` per C6 step 5.19 → 3.72 ms, peer 3.04 → 1.67 ms. But C6 `forward_ms` 66.89 (X64) / 66.06 (X48) against 66.64 / 66.15, tok/s 340.8 / 344.9 inside the band, C1 and 25k flat. Each GPU stays idle ~40 ms of the ~79 ms C6 step, so the saved GPU time becomes idle time. The 25k histogram is 15–34 rows (mostly 19–25; 3 % of passes ≥ 32), not ~63, so neither arm touches 25k. C1 had only 2–8-row steps. The fallback arm (two tiles) was not run. Not promoted.
- **R3-4 (B1 / X3 / B2): exact, smaller than estimated, held back by one hang.** Per launch: 202k × 7 rows 114.6 → 70.1 µs, 404k × 5 rows 166.7 → 91.6 µs (estimate 35–55 µs at 7 rows). Scoring per C6 step 3.35 → 2.20 ms, per C1 step 0.66 → 0.42 ms. A/B/A: C6 `forward_ms` **65.29** (−0.95 ms, below all controls), C6 348.8 (+1.6 %, but inside the band since control P1 measured 349.0), C1 **222.2** (step −0.21 ms, +0.8 %), 25k flat, fills ×0.99–1.02. 400k essays 221.7 / 223.9 against 215.4 / 216.4 (one pair), needles 5/5. **Fault:** the first mode-3 nsys gate (GX3) stopped decoding right after its C1 capture stop (the stop took 38 s, 8 s in every other gate). The watchdog fired after 5 minutes. There was no Xid, no fatal line and no core (nsys boot), and the host stacks are unsymbolised. The 2.6 s capture before the stall was normal on both GPUs. The identical repeat (GX3b), the control gate (GB) and the X3, EX3 and NX3 boots were clean. Not promoted under the fault rule. To clear it: fix symbolisation in the gdb sidecar, then repeat the gates (mode 3 and mode 1) and 2–3 core-dump abx boots.
- **Part C, CT3 repeat (P1 / CT3 / P2, production image, C6 + 25k):** C6 342.5 against 349.0 / 342.6, `forward_ms` +6.1 ms, 25k −1.1 %. R3-1's +3.0 % does not repeat. Rejected.
- **Merges.** Both diffs are default-inert (`UPTO=0`; `WW_DECODE_INDEX_MMA=1` unchanged), and the controls reproduce r68c with identical hashes. Both are merged into `main` default-off. The merged build passes the CPU suite (219 passed). Production is unchanged on `tp2-r68c-20261205`.
- **Checks.** Hashes are identical in every boot (prime 6/6, C6 18/18, C1 3/3, 25k 2/2). Essays fall in the two known flag-off output classes. Xid 17 → 17, no core, no fatal line; the watchdog fired only on GX3. Production was restored after each session.

[Report](reports/r3-kernels-20261206.md) · [Raw](results/agents/r3-kernels-20261206/)

**R3-4a measured: session-aware drafter width (`WW_SPEC_K_SOLO=9`) (2026-12-06 09:57–10:29 PST). Promoted.** TODO item 1, round 3. Branch `experiment/spec-k-by-sessions` (`main` merged, `5b07ede`), image `tp2-r68d-spec-20261206` for both controls and X (default-off). A1 / X9 / A2, `abx`, production env + `WW_STEP_TIMING=1`, one boot each.

- **C1 404k: 227.5 against 220.2 / 220.5 (+3.2 %)**, 6.35 tokens per step (5.86), step 27.86 ms, learned 7.35 / 5.39 per round: R3-1's K9 exactly. All 360 C1 rounds solo, `spec_k_multi_steps` flat during C1.
- **C6 404k 343.5 against 335.2 / 337.4, 25k C6 528.4 against 526.0 / 525.8.** Multi-session `draft_width` unchanged (37.4 / 35.3), `forward_ms` within 0.2 ms; K9's 25k −3.3 % is gone. Solo-step share 16 % (C6) and 9 % (25k): wave tails; C6 `batch_steps` 630 against 637 / 636.
- **Fills:** C1 ×1.068 against the bracket mean (gate ≤ ×1.05; R3-1 K9 1,119 against X9 1,118, ×1.067 against 11 r68c controls 1,025–1,087), so the rise is real, not noise. Coding / 25k ×1.00. Accepted as a cost already inside the C1 throughput; C1 VRAM floors unchanged.
- **Checks.** Hashes identical in all boots (prime 6/6, C6 18/18, C1 3/3, 25k 2/2). Xid 17 → 17, no core, no fatal line, arena v2 clean, watchdog silent. CPU suite 229 passed.
- **Promotion.** Merged into `perf/prefill-round3` (`c7d1699`); `WW_SPEC_K_SOLO=9` in `tp2-prefill.yml`, `production.env` and the model-cli template; image `tp2-r68d-20261206` = `latest`. Live, smoke OK. Quality suites and 400k essays not rerun with the flag on.

[Report](reports/r3-spec-k-solo-20261206.md) · [Raw](results/agents/r3-spec-k-solo-20261206/)

**R4-1 measured: `WW_TP_DENSE=0` (F5) and its decode-only form `WW_DECODE_FULL_DENSE=1` (2026-12-06 10:40–12:21 PST). Not promoted; hop hypothesis confirmed.** TODO item 1, round 4 ([design](../docs/notes/vllm-gap-round4-2026-12-06.md)). Production image `tp2-r68d-20261206` for every arm, `abx`, production env + `WW_STEP_TIMING=1`, one boot each: A1 / X / XT / A2, then P / FD / A3.

- **The binary refuses `--chunk-size` > 512 without TP dense** (`model.rs`; already noted in round 21, missed by the design), so X (`WW_TP_DENSE=0`) and XT (+ `WW_VERIFY_MX_TILES_UPTO=48`) ran at `WW_PREFILL_CHUNK=512`. Prime 485 s against 214–217 (**+125 %**): fails the +3 % gate structurally.
- **X / XT against controls:** C1 244.3 / 244.4 against 227.6–227.7 (step 25.73 against 27.85 ms), C6 396.2 / 392.9 against 342.0–349.8 (`forward_ms` 60.25 / 59.82 against 66.15–67.07), 25k 614 / 622 against 527–529, with a new output class (`3b519e8d`) in C6 / C1 / 25k (prime identical) and fills ×0.73 on coding.
- **Attribution.** P (TP on, chunk 512) = the chunk alone: C1 step −0.34 ms, C6 forward −1.3 ms, coding fills ×0.71, floors +0.5–1.5 GiB, its own output class (`ce714d6d`). So the prompt path changes the outputs, and prompt-sized memory stays resident at chunk 12288 (suspect: TP staging, which only grows).
  - **X against P (TP off at equal chunk and memory): C1 step −1.78 ms (−6.5 %), C6 forward −4.95 ms (−7.6 %)**, against the design's −1.1 / −0.5 to −2.6. Head on one GPU: finish +0.65 ms.
- **FD (`WW_DECODE_FULL_DENSE=1`, production chunk): hashes identical in every phase**, proving TP-off decode is bit-exact (as the CPU check of `mx_splits(full_rows, cols)` predicted). C1 234.2 (+2.9 %), 25k 552.1 (+4.6 %, forward −2.5 ms), prime +1.3 %. But the 4.34 GiB of owner copies cost expert cache: fills C1 ×1.98, coding ×1.59, 25k ×1.17; C6 338.7 below all controls, `draft_ms` +1.8. Fails the fills and C6 gates.
- **Checks.** Controls hash-identical (6/6, 18/18, 3/3, 2/2). Xid 17 → 17, no core, no fatal line, `hang_watchdog.sh` silent, arena v2 clean in all 7 boots. No nsys gate (nothing promotes). Production unchanged on r68d (smoke OK), prefix tier deleted.
- **Next.**
  - R4-1b: decode-only TP-off that fits, i.e. `wq_b` / `wo_b` copies only, paid for by R4-1c.
  - R4-1c: release prompt-sized resident buffers after prompts (lossless; P's ×0.71 fills).
  - R4-6 reopens (C1 hop gain 1.78 ≥ 0.7 ms), and R4-9 is eligible.
  - R4-10 stays parked (its trigger, `WW_TP_DENSE=0` promoted, is not met).

[Report](reports/r4-1-tp-dense-20261206.md) · [Raw](results/agents/r4-1-tp-dense-20261206/)


**r69 measured and promoted: `WW_EARLY_STAGING=1` (N1) and `WW_FETCH_SPLIT=1` (R4-7) (2026-12-06 13:45–15:50 PST).** Round 4 ([design](../docs/notes/vllm-gap-round4-2026-12-06.md)). Integration branch `candidate/r69` (`9cc88cf`: early staging + fetch hiding + decode-TP exactness, default-off), image `tp2-r69-cand-20261206`, `abx` on production env + `WW_STEP_TIMING=1`, one boot each: poison PE / PF, then CA / X1 / X2 / X3 / CB, then nsys gates GC / GE / GF / GX.

- **Identity first.** CPU suite 237 passed, MoE pressure harness clean, `override.yml` reproduces. GPU: `cuda_fetch_split_matches_single_pass` bit-identical with `WW_FAST_BUILD=1` and `0`; its `FETCH_SPLIT_NO_JOIN=1` control shows `DIFFERENT` on all 6 fetched cases. `cuda_early_staging_copies_match_legacy` ok. Head-parallel (a) / (b) / (c) bit-identical (7.6 M / 1.67 M / 29.6 M outputs), also with `WW_FUSED_GEMV=1` and (c) with `WW_PREFILL_LT=1`.
- **Poison boots clean** (547 k checks each, 0 failures).
- **Bracket against CA / CB:**
  - **X1 (early staging):** C1 238.3 against 227.6 / 227.8 (+4.7 %, step 27.85 → 26.60 ms), C6 `forward_ms` 64.98 against 66.55 / 66.24, 25k +3.1 %.
  - **X2 (fetch split):** C6 forward 61.34 (−5.1 ms, 360.5 tok/s against 338.4 / 340.2), C1 +0.9 %, 25k +1.0 %.
  - **X3 (both):** C6 forward 60.30 (−6.1 ms, 360.2 tok/s), C1 241.6 (+6.1 %, step 26.24 ms), 25k 548.1 (+3.8 %).
  - Prime within +1.3 %, hashes identical everywhere, fills ≤ ×1.044, Xid 17 → 17, no core, fatal line or hang.
  - Fetch split: `joins == late_launches`, `skipped_no_fork` 0.
- **nsys** (traced C6 / C1 step: GC 80.19 / 28.34, GE 78.56 / 27.40, GF 74.71 / 28.10, GX 74.19 / 26.91):
  - Early staging: copies end 33 / 22 µs after the top-k (was 97 / 63). The owner build's implicit binding on them is gone (26 → 0 per C6 step). The shared expert is not delayed (end +0.5 µs, doubt 1 not confirmed). Peer `res_acquire` idle at C1 2.8 / 3.0 → 2.1 / 2.3 ms; at C6 only −0.1 / −0.5 (host-bound).
  - Fetch split: copy-engine-only idle on GPU 2 6.0 → 0.9 ms per C6 step, and the own-stream fetch cause is gone. Fetches on the critical path 6.4 → 1.5 ms.
- **Promoted** both flags (`tp2-prefill.yml`, `production.env`, template). Image `tp2-r69-20261206` = `latest`; `candidate/r69` merged into `perf/prefill-round3`. Live, smoke OK.
- **Open:**
  - The GPU 1 coding-phase VRAM floor is lower in every early-staging boot (58–180 MiB against 190–970 in the controls), with no OOM. Watch it.
  - Quality suites and 400k essays were not rerun (outputs bit-identical).
  - Next: R4-6 C1 screen.

[Report](reports/r69-early-staging-fetch-split-20261206.md) · [Raw](results/agents/r69-20261206/)

**r70 measured and promoted: `WW_HOP_FUSION=staging,tp` (R4-9), `WW_HC_SIDE_STREAM=1` (N2) and `WW_PROMPT_BUFFER_RELEASE=1` (R4-1c); R4-6 screen failed (2026-12-06 15:50–19:05 PST).** Integration branch `candidate/r70` (`f47e2b7`, default-off), image `tp2-r70-cand-20261206`, `abx` on r69 production env + `WW_STEP_TIMING=1`, one boot each: poison PH / PF, then CA / X1 / X2 / X3 / X4 / CB, nsys gates GC / G1 / G2 / G3 / G4 (+ C1 recaptures G1C / GSC), screen SA / XS / SB.

- **Checks.** CPU suite 257 + 10 passed, pressure harness clean, `override.yml` reproduces.
- **Stage 0: GO, mode `flag`.**
  - The NVRTC 13.5 PTX was rejected by the 13.4 driver (error 222); the test now loads a SASS cubin.
  - `store-flag-poller` −13.4 / −12.9 / −7.0 µs against copy + event at 40 / 160 / 512 KiB.
  - Stress 0 errors in all 8 positive modes; negative controls saw 307 k / 287 k stale words.
  - `store-signal-kernel` clean, so the direct TP return is used. `CAN_FLUSH_REMOTE_WRITES` 0. SM pushes lose at 3 MiB (+6–8 µs).
- **Identity:** staging, TP (push and direct), HC side stream and the prompt-release LT workspace tests all ok, negative controls enforced. Poison PH / PF clean (548 k / 547 k checks).
- **Bracket against CA / CB:**
  - **C1 404k step 26.45 / 26.27 →** X1 25.38, X2 26.02, X3 24.77, **X4 23.74 ms (267.1 tok/s)**.
  - **C6 `forward_ms` 61.06 / 61.04 →** 59.60 / 58.30 / 60.16 / **54.96 (404.9 tok/s)**.
  - **25k** flat except X4 571.5 (+4 %). Coding fills ×0.59 with prompt release.
  - Hashes identical everywhere, prime within +0.8 %, Xid 17 → 17. Hop fusion: 0 timeouts / violations / other fallbacks. Prompt release: 0 failures, ~7.7 GiB released per 404k turn.
- **nsys:**
  - Hop latency on the critical path C1 2.39 → 0.44 ms and C6 3.13 → 0.54 ms, TP wire copies off the path, flag wait ≈ 3.8 µs per fused hop.
  - The HC tail left the legacy stream (owner-expand tail on the path 0.66 / 1.40 → 0.09 ms), but the router GEMM is +1.0–1.7 µs and attention `mx_project` +2.4–3.8 µs at C6 (contention).
  - Prompt release halves host time on the C6 path (9.7 → 4.6 ms).
- **Promoted** all three. Image `tp2-r70-20261206` = `latest`; `candidate/r70` merged into `perf/prefill-round3`; live, smoke OK.
- **R4-6 screen (arena off in all arms):** XS `WW_DECODE_TP=1` C1 step 27.27 against 27.42 / 27.47 (−0.15 / −0.20, gate ≥ 0.7): **fail**.
  - Hashes identical (exactness fix confirmed).
  - C6 forward +8.4 ms, coding fills ×1.54 (gating is required).
  - nsys: kernels on the C1 path 18.9 → 13.7 ms, but host on the path 1.9 → 9.9 ms (attention host issue 3.8, allocator 2.0). The as-built path is host-bound.
  - Arena v2 is worth ~1.1 ms at C1 by itself. R4-6 is closed as built.
- **Open:**
  - The C1 gap to vLLM's 23.3 ms is 0.44 ms.
  - Quality suites and the 400k essay arm (prompt-release regrowth cost) were not rerun.
  - `WW_HOP_FUSION_ROWS` (25k row fallbacks 19–26 %), the X2b / X2c arms and stage 2 (collect) remain.

[Report](reports/r70-c1-levers-20261206.md) · [Raw](results/agents/r70-20261206/)

**r71 measured and promoted: `WW_HOP_FUSION=staging,tp,collect` (R4-9 stage 2, push); `WW_HOP_FUSION_COLLECT=direct` rejected; `WW_HOP_FUSION_ROWS=128` flat (2026-12-06 19:00–21:20 PST).** Branch `experiment/hop-fusion-collect` (`0858e70`, default-off), image `tp2-r71-cand-20261206`, `abx` on r70 production env + `WW_STEP_TIMING=1`, one boot each: poison PA / PC / PD, then C / X1 / X2 / X3 / X4 / D, nsys gates GC / GX1 (+ C1-only GX1C / GCC).

- **Checks.** CPU suite 259 + 10 passed, pressure harness clean (incl. `hop-collect`), `override.yml` reproduces. One doc merge fallout fixed (`engine.md`).
- **Identity:** `cuda_hop_fusion_collect_matches_copy` ok (push, direct, flag + event, 6 / 48 tokens; no-wait negative control scattered the poison); staging and TP-direct re-run ok.
- **Poison:** PA (all r70 production flags together, first time) 547,974 checks, PC (+ collect) 548,190, PD (+ collect direct) 548,960: 0 failures, hashes identical.
- **Bracket against C / D (23.75 / 23.74 ms, 54.97 / 54.89 ms: the control reproduces production):**
  - **X1 collect push: C1 404k step 23.03 ms (275.2 tok/s, below vLLM's 23.3 ms / 272), C6 `forward_ms` 53.76, 25k 581.9 (+3 %).**
  - X2 collect direct: C1 32.49 ms, C6 forward 91.5 ms (collect wait per layer 17 → 256 µs at C1, 49 → 903 µs at C6: the expert passes' remote stores stall). Exact, rejected.
  - X3 ROWS=128: flat (23.72 / 54.76 / 569.8) although 25k row fallbacks fall 19–26 % → 6–8 % and C6 coding to 0. X4 (X1 + ROWS=128) = X1.
  - Hashes identical everywhere, prime within 0.6 %, fills ≤ 1.03, Xid 17 → 17, 0 timeouts / violations / other fallbacks, `collect_fused` = `staging_fused`.
- **nsys:** hop latency on the C1 path 0.45 → 0.08 ms (design −0.38), collect wire copies off the path (C6 1.70 → 0.04 ms), `cudaMalloc` / `cudaFree` 5.9 / 7.5 → 1.3 / 1.8 per C6 step, 145–170 fewer event records and waits per step; collect pushes ≈ 13 µs (C1) / 54 µs (C6) each. Traced step C1 −0.67 ms (same-state C1-only boots), C6 −2.26 ms.
- **Baseline profile of r70 (GC):** C1 25.86 ms traced = kernels 19.87 (expert pass 6.39, attention 7.08, drafter/head 1.89, router/shared 1.70), copies 1.59, host 2.30, hops 0.45, back-to-back 1.65. C6 68.39 = kernels 57.13 (expert pass 22.0, attention 19.8), copies 3.22 (collect 1.70), host 4.50 (`res_acquire` 1.61, `cudaMemGetInfo` 0.63), hops 0.49, back-to-back 3.06.
- **Promoted** `collect` (push). Image `tp2-r71-20261206` = `latest`; branch merged into `perf/prefill-round3`; live, smoke OK.
- **Open:** quality suites not rerun; owner router/shared/staging on the C1 path rose 1.74 → 2.30 ms with collect (unexplained).

[Report](reports/r71-collect-rows-20261206.md) · [Raw](results/agents/r71-20261206/)

**r72 measured, not promoted: direct staging / direct TP input (R4-9 stage 1b / 3c, `WW_HOP_FUSION_STAGING=direct`, `WW_HOP_FUSION_TP_INPUT=direct`, cap `WW_HOP_FUSION_STAGING_X_ROWS`) (2026-12-06 21:05–22:50 PST).** Branch `experiment/hop-fusion-direct-staging` (`3a243b6`, default-off), image `tp2-r72-cand-20261206`, `abx` on r71 production env + `WW_STEP_TIMING=1`, one boot each: poison PF, then C / X1 / X2 / X3 / D, diagnostic nsys GC / GX2 (+ C1-only GX2C / GCC).

- **Checks.** CPU suite 262 + 10 passed, pressure harness clean (incl. `hop-staging-direct`), `override.yml` reproduces, no merge fallout.
- **Identity:** both direct tests ok, with the negative controls seeing the poison; staging and collect re-run ok.
- **Poison:** PF 547,112 checks, 0 failures; `staging_direct` = `staging_fused`, `x_push` 0.
- **Bracket against C / D** (C1 23.19 / 23.02 ms, C6 `forward_ms` 53.62 / 53.60; D reproduces r71 production):
  - X1 (staging direct): C1 23.06, C6 forward **54.53 (+0.9)**.
  - X2 (+ TP input direct): C1 23.02, C6 53.96 (+0.35), 25k +1.6 / +2.2 %.
  - X3 (X2 + 16-row `x` cap): C1 23.05, C6 53.52 (flat).
  - Hashes identical everywhere, prime within 0.5 %, fills ≤ 1.01, Xid 17 → 17, 0 timeouts / violations.
- **nsys:** pushes per step 167 → 88 (C1) and 192 → 113 (C6), as designed, but the same-state traced C1 step is flat (24.51 → 24.54): with collect live, those pushes were off the critical path. C6: `expand_prepare` 15 → 22 µs from the remote `x` store (design doubt 1), traced step +0.86 ms. No stall in `expand_prepare` / `route_topk` at C1; hop latency 0.08 ms unchanged.
- **Not promoted.** Branch merged into `perf/prefill-round3` (`c24d37f`) default-off; production stays `tp2-r71-20261206`, healthy, smoke OK. Stage 1b / 3c closed.

[Report](reports/r72-direct-staging-20261206.md) · [Raw](results/agents/r72-20261206/)

**r73 measured: `WW_MEMINFO_CACHE=2 WW_RES_ACQUIRE_LITE=1` (C6 host path) and `WW_UPLOAD_STREAM=attn,route` promoted; `WW_SPLIT_ARGMAX=1` exact but not promoted (2026-12-06 22:50 – 2026-12-07 02:10 PST).** Branch `candidate/r73` (`fea1148` = `23f55e7` + an upload-stream identity-test fix), image `tp2-r73-cand-20261207`, `abx` on r71 production env + `WW_STEP_TIMING=1`, one boot each: verify V, poison PB / PS, then C / XA / XB1 / XB2 / XC / XALL / D, confirming XAB, nsys gates GC / GXA / GXB1 / GXB2 / GXC / GXALL (+ C1-only GXB1C / GCC).

- **Checks.** CPU suite 279 + 10 passed, pressure harness clean (incl. `upload-stream`, `split-argmax`), `override.yml` reproduces, no merge fallout. Identity: `cuda_upload_stream_matches_legacy` ok after a test-only fix (its negative control sliced `rows × HIDDEN` inputs as `rows × HEADS × DIM`), negative control reads the poisoned ring; `cuda_split_argmax_matches_full` ok incl. `wrong_tie`.
- **Verify boot (mode 2 + `VERIFY`): pass.** In-step max overestimate 0 / 62.0 MiB (device 1, set in the boot warm-up; gate 64), would-be-served share 0.93–0.97 per phase, 0 alloc failures; no ~450 MiB wave-tail event.
- **Poison:** PB (`attn,route`) 496,074 checks, PS (split argmax) 544,333: 0 failures.
- **Bracket against C / D** (C1 23.02 / 23.09 ms, C6 `forward_ms` 53.86 / 53.83; reproduces r71 production):
  - XA (meminfo 2 + lite): C1 22.93, **C6 52.65**.
  - XB1 (`attn`): 22.85 / 53.30. **XB2 (`attn,route`): 22.63 / 53.21, 25k 586.6.**
  - XC (split argmax): 23.03 / 53.42 (`finish_ms` 1.91 → 1.77).
  - **XALL (XA + XB2 + XC): 22.47 / 52.21; XAB (XA + XB2): 22.48 ms (282.0 tok/s) / 52.16.**
  - Hashes identical everywhere, fills ≤ 1.01, Xid 17 → 17, 0 timeouts / violations / ring stalls.
- **nsys:** XA C6 host on the path 3.52 → 1.95 ms, `cudaMemGetInfo` 0.58 → 0.03, `res_acquire` 1.24 → 0.08, in-range meminfo calls 16.9 → 0.27 per step, traced step −1.73 ms. XB2: small-upload pairs 0.43 → ~0 and route read-back pairs 0.29 → 0 ms per C1 step, owner-attention back-to-back ~21 → ~13 µs per layer, host +0.1 / +0.3 ms, traced C1 −0.65 ms. XC: head wire and `interleave` gone, tail both-idle 50 → 17 µs (C1), but at C6 +0.30 ms step-tail host and +0.11 ms `cudaEventSynchronize` on the path (traced +0.39): not promoted.
- **Promoted** XA + XB2. Image `tp2-r73-20261207` = `latest`; branch merged into `perf/prefill-round3`; live, smoke OK.
- **Open:** verify margin 2 MiB (find the warm-up allocation), split argmax needs batched per-session reductions, the ledger cannot resolve `attn,route` steps.

[Report](reports/r73-host-upload-argmax-20261207.md) · [Raw](results/agents/r73-20261207/)

**r74 measured: confidence-trace replay GO (conditional), `WW_DECODE_INDEX_MMA=3` cleared and promoted, the meminfo 62 MiB allocation identified (2026-12-07 02:09–04:13 PST).** 13 boots on GPUs 1 and 2, all clean (Xid 17 → 17, no core, fatal line, OOM or hang).

- **Trace boot (Job 1).** Image `tp2-r73-conftrace-a8e638e` (`experiment/confidence-trace-replay` + main), production env + threshold 0 + trace. Hashes = production (prime 6/6, C6 18/18, C1 3/3, 25k 2/2), 5,051 attributed lines.
  - First-miss rate: C1 7.6 %, C6 9.7 %, 25k 19.0 %. P(miss | previous miss) is 22–28 %. Head re-tuning (3b2) is not supported (< 15 %).
  - Replay with the row cost calibrated against r73 (C1 1.24, C6 1.51, 25k 1.33 ms per row; upper bounds): best `survival:0.25/fixed:0.5` predicts **C1 +2.65 %**, C6 +0.27 %, 25k +0.01 %.
  - Under the study's 1.0 ms per row the best is +1.47 %, so the GO is conditional. Stage 1 = a solo survival / threshold flag; also an arm with `fixed+survival` on both sides (C6 +1.4 %, 25k +1.2 % predicted).
- **Multi-row scorer (Job 2).** All clean on the production image:
  - 5 light-nsys gates: mode 3 ×3, mode 1 ×2, capture stops 5–7 s.
  - 2 `abx` boots with cores, the user core pipe and the symbolising watchdog.
  - GX3's stall does not reproduce (1 in 11 mode-3 boots, 0 in 7 with capture armed).
- **Bracket C / X / C:**
  - C1 step 22.51 / 22.51 → **22.23 ms** (285.1 tok/s);
  - C6 `forward_ms` 53.40 / 53.04 → **51.68** (438.4 tok/s);
  - 25k 578.0 inside 586.1 / 578.8, fills ×0.99–1.03, hashes identical.
  - **Promoted** (env only, image `tp2-r73-20261207`); live, smoke OK.
- **62 MiB (Job 3).** The default **cuBLAS 13.1 workspace (64 MiB per handle), allocated by `cublasCreate`**:
  - Where: `ensure_hc_context` creates the `WW_HC_SIDE_STREAM` side dense context lazily in the first decode step of the boot warm-up. cuBLAS log: two `cublasCreate_v2` 1.7–19 ms before the `65011712` overestimate line, and no GEMM on those handles.
  - Proof: with `CUBLAS_WORKSPACE_CONFIG=:4096:2` the overestimate is 6 MiB.
  - Fix for the next CPU round: create the side contexts at init and/or give them a small tracked workspace via `cublasSetWorkspace` (saves ~56–64 MiB VRAM per GPU).
- **Merged:** `experiment/confidence-trace-replay` into `perf/prefill-round3`.

[Report](reports/r74-trace-scorer-alloc-20261207.md) · [Raw](results/agents/r74-20261207/)

**r75 measured: seven kernel levers of the r73 roofline plan + the one-tile re-screen, all promoted (2026-12-07 04:20–15:55 PST).** `candidate/r75` (`ff764ea` + test-only `6acdb66`), image `tp2-r75-cand-20261207` → `tp2-r75-20261207`. 36 harness boots (5 poison, 16 `abx`, 12 light-nsys gates, 3 C1-only recaptures) + 1 ncu boot, all `check.py` PASS, Xid 519 → 519, no core, fatal line, OOM, hop timeout or watchdog trigger.

- **Identity:** all 10 GPU tests bit-identical. The first runs of `cuda_fast_attn_v2_matches_v1` and `cuda_qkv_prep_fuse_matches` failed on test defects, both fixed in the test only:
  - attention: a 1-byte-misaligned cache base faulted v1's own `fast_keys_g` (Xid 13 ×501 on GPU 1 at 04:22, plus one Xid 43 from the compute-sanitizer diagnosis). Offset → 2 B.
  - q/kv prep: the ring slot map `7i + 2 mod 259` collides at 128 rows (259 = 7 × 37). Multiplier → 13.
- **ncu (production image, one-pass metrics only):** multi-pass replay cannot back up ~95 GiB per GPU plus the pinned host pools. It confirms latency-bound attention (`fast_qk_g` / `fast_pv_g` issue 8–9 %, 100+ MB L2 per launch), `expand_prepare` (SM active 1–13 %), router x re-reads (L2/DRAM ×26), `route_topk` local spills (42 / 566 KB), 2–16-CTA select kernels, the expert pass at 1.36 TB/s, and the C6 head re-reading its weight 3.6×.
- **Bracket** (controls C1 22.27–22.31 ms, C6 `forward_ms` 51.09–51.24):

  | Arm | C1 step | C6 forward |
  |---|---|---|
  | X1 `EXPAND_PREPARE_V2` | 21.57 | 50.49 |
  | X2 `STABLE_DOT_WS` + `ROUTE_TOPK_V2` | 21.86 | 49.82 |
  | X3 `FAST_ATTN_V2` | 21.45 | 48.05 |
  | X4a batch / X4b batch + radix | 22.23 / 22.01 | 49.70 / 48.96 |
  | X5 `EXPERT_GRID_FIT` | 22.24 | 49.95 |
  | X6 `QKV_PREP_FUSE` | 21.91 | 50.70 |
  | X7 `SPLIT_ARGMAX` (finish 1.90 → 1.46) | 22.25 | 51.11 |
  | `UPTO=40` / `48` | 22.27 / 22.29 | 50.32 / 50.24 |
  | **XALL** | **19.52 (324.6 tok/s)** | **41.29 (510 tok/s)** |

  25k: 727 against 587. Hashes identical everywhere.
- **nsys gates (C6 traced on-path family, GC → GX):**
  - `expand_prepare` 1.19 → 0.47 (6.3 µs per launch);
  - router `stable_dot` 1.45 → 0.44, `route_topk` 0.45 → 0.09 (3.3 µs);
  - attention core 5.57 → 2.24 (C1 1.66 → 0.82);
  - top-k select 2.86 → 0.69 (744 → 57 launches per step);
  - expert `project` 18.38 → 16.84;
  - q/kv prep 1.16 → 0.76 (240 → 120 launches);
  - owner attn `mx_project` 4.90 → 3.58.
  - X7: head wire gone, but step-tail host +0.10 ms at C6 (2/2). Kept under keep-gains.
  - Missed sub-gates: router + HC `stable_dot` 1.07 (≤ 0.6), attn flag wait under `UPTO=48` 2.50 (≤ 2.2).
- **Promoted** (env, profile, template, image `tp2-r75-20261207` = `latest`); live, smoke OK. `candidate/r75` merged into `perf/prefill-round3`.
- **Plateau:** C1 ~1.6 ms (untraced) of exact kernel headroom left, about equal to host on the path, so near the ~18 ms floor. C6 ~4.5 ms left, so ~37 ms. Next: attention head-group sharing, grouped owner dense launches, C6 head `TokenTiles = 8`.

[Report](reports/r75-kernel-levers-20261207.md) · [Raw](results/agents/r75-20261207/)

**r76 measured: confidence-gate policy, eager side contexts, tracked cuBLAS workspace, one select group per layer (2026-12-07 16:05–18:40 PST).** `candidate/r76` (`e97020d`), image `tp2-r76-cand-20261207` → `tp2-r76-20261207`. 15 harness boots (11 `abx` incl. V0 and the production-image controls P1 / P2, 3 light-nsys gates, 1 trace boot), all `check.py` PASS (hashes identical everywhere), Xid 519 → 519, no core, fatal line, OOM, hop timeout or watchdog trigger.

- **Eager HC side contexts + untracked hook (default-on in the image):**
  - V0 (`WW_MEMINFO_CACHE_VERIFY=1`): no in-step overestimate at all (r75: 62 MiB); `untracked` 0 in every phase; no lazy creation.
  - C vs P: C1 step 19.55 / 19.52 against 19.65 / 19.60, C6 `forward_ms` 40.97 / 41.12 against 41.36 / 41.18, fills ×1.00, boot time flat. The image is promoted.
- **Bracket** (C1 tok/s, step ms, tokens / rows per step; C6 `forward_ms`, ms per committed token; 25k):

  | Arm | C1 | C6 | 25k |
  |---|---|---|---|
  | C1 / C2 | 324.2 / 324.8, 19.55 / 19.52, 6.35 / 8.29 | 40.97 / 41.12, 2.238 / 2.246 | 729.3 / 729.0 |
  | X1 `survival:0.25/fixed:0.5` | 317.0, 18.76, 5.95 / 7.15 | 41.15, 2.256 | 728.2 |
  | **X2 `fixed:0.4+survival:0.2/fixed:0.5+survival:0.2`** | **328.0, 18.86, 6.19 / 7.43** | **40.73, 2.240** | **732.3** |
  | X3 `fixed:0.55` | 314.3, 18.48, 5.82 / 7.04 | 38.68, **2.173** | 720.5 |
  | X4 `WW_CUBLAS_WORKSPACE_MIB=8` | 323.6, 19.59 | 40.88 | 727.2 |
  | X5 `WW_INDEX_SELECT_BATCH_MIB=256` | 324.7, 19.52 | 41.39 (oversize 1,190) | 725.3 |
  | X5b X5 + arena / slice 256 MiB | 324.8, 19.52 | 41.05 (oversize 0) | 728.9 |

- **Replay check:** rows per step within 0.07 of the replay. Tokens per step miss by −0.13 (X1) and −0.18 (X3): cutting below the accepted length costs more than the replay assumes. The r75 step removes only 0.68–0.85 ms per verify row (calibrated 1.24), which halves the predicted gains. X2 trace boot: 0 policy-check mismatches in 5,147 learned rounds.
- **X4:** `cublasCreate` took 2 / 0 MiB instead of 66 / 64 (in-process `CUBLAS_WORKSPACE_CONFIG` works). −112 MiB untracked per GPU, hashes and prime identical (+0.3 %).
- **nsys:**
  - GX2 C1: every row-proportional family is down (expert `project` 4.66 → 3.94). Kernel-busy −0.6 / −0.8 ms, and the time moves to issue-bound gaps. Step-tail host flat (policy cost ~0). Traced C1 gain only +0.2 %.
  - GX5b: C6 select family 0.54 → 0.50 ms. The family is already ~0.5 ms after r75.
- **Promoted** (env, profile, template, image `tp2-r76-20261207` = `latest`): X2 policy + `WW_CUBLAS_WORKSPACE_MIB=8`. Live, smoke OK. `candidate/r76` merged into `perf/prefill-round3`.
- **Rejected:** X1, X3, X5, X5b.

[Report](reports/r76-gate-policy-contexts-20261207.md) · [Raw](results/agents/r76-20261207/)

**r77 measured: warm bracket mode, four kernel branches, combined gate policy (2026-12-07 18:45–21:45 PST).** `candidate/r77` (`0af8a86`), image `tp2-r77-cand-20261207` → `tp2-r77-20261207`. 10 cold boots (CC, poison PZ, 5 light-nsys gates, CP1 / XP / CP2) and 4 warm sessions (36 arms). All `check.py` PASS, hashes identical in every arm and boot. Xid 519 → 519, no core, fatal line, OOM, hop timeout, ring stall, poison failure or watchdog trigger.

- **Warm mode** (one boot + prime, flags via `POST /admin/flags`):
  - Arm cost 94–99 s (full phases) against a 9.8 min cold arm; 36 warm arms in 62.7 min against ~353 min cold.
  - Validation: warm controls agree with each other to 0.00 / 0.06 ms (C1 / C6). They agree with the cold arm CC on C1 (+0.03) and 25k.
  - X0 `WW_FAST_ATTN_V2=0` reproduces r75 (C6 +2.78, C1 +0.81 ms).
  - The warm C6 level sits 0.5 ms below CC like for like (cold prefill in CC's C6 phase: 10.4k against 7.2k fills), missing the ±0.3 gate by 0.2 ms. Interleaved deltas only.
  - Harness: `PHASES=pre,…` adds a hash-checked warm-up pass after each flip.
- **Identity:** all GPU tests of the four branches pass (v3 at 64 / 32 / 16 / 48 heads, TP entry with a peer). Poison boot: 15 flips (11 mid-C6), 911,504 poison checks, 0 failures.
- **Warm bracket** (2 samples each; C1 step ms, C6 draft / forward / finish, 25k):

  | Arm | C1 | C6 | 25k |
  |---|---|---|---|
  | controls (K1 / K3) | 18.85–18.92 | 5.72 / 37.87–37.96 / 1.42 | 732–736 |
  | **`INDEX_SCORE_EPILOGUE=2`** | **18.77** | 5.71 / **37.44** / 1.42 | 736 |
  | **`HEAD_TOKEN_TILES=8`** | 18.86 / 18.92 | **5.42** / 37.94 / 1.38 (d+f+f −0.26 / −0.22) | 737 / 739 |
  | **`STABLE_DOT_WS_R=8 _TB=4`** (best of a 9-pair sweep) | **18.74 / 18.81** | flat | flat |
  | **XA = the three** | **18.69 / 18.70** | 5.42 / **37.56 / 37.53** / 1.38 (d+f+f 44.36 / 44.32 against 45.05) | 737 |
  | `FAST_ATTN_V3=1` | **19.02 / 18.99** | 5.72 / **37.42 / 37.44** / 1.41 | **744 / 746** |
  | XB = XA + v3 | 18.77 | 5.41 / **37.08** / 1.38 | **750** |
  | `DENSE_GROUPED=1` | 18.85 | flat | flat |
  | `EXPERT_EPILOGUE_FUSE=1` | 19.19 | 5.73 / 39.28 / 1.46 | 712 |
  | `DRAFT_EXPERT_GROUP=1` | 18.95 | 5.90 / 37.98 / 1.42 | 735 |

- **nsys gates** (C6 traced on-path families, GC / GCC → GX):
  - indexer score 1.60 / 1.61 → 1.26; `score_mma_rows` 67.9 → 49.7 and 76.6 → 58.8 µs per launch.
  - Head + drafter `mx_project` 1.52 / 1.56 → 1.27; critical path 40.33 → 39.93.
  - Router + HC 0.94 / 0.93 → 0.87; C1 HC dots 0.47 → 0.38.
  - Missed sub-gates: scorer family −0.5 (target on r75's 2.29 baseline; −21 % achieved); WS router ≤ 12 µs per launch (17.4, wider grid, path flat).
- **XP `fixed:0.4+survival:0.2/fixed:0.55+survival:0.2`** (cold, on the r77 env):
  - C1 18.67 against 18.66 / 18.67;
  - C6 ms per committed token 2.118 against 2.205 / 2.194;
  - 25k 729.1 against 734.2 / 734.4 (**−0.7 %, gate −0.5**).
  - Not promoted.
- **Promoted** (env, profile, template, image `tp2-r77-20261207` = `latest`): the three kernel flags.
  - Cold CP1 / CP2 against CC: C1 18.89 → 18.66 / 18.67 ms (**331.4 tok/s**), C6 per committed token 2.233 → 2.205 / 2.194, 25k flat.
  - Live, smoke OK. `candidate/r77` merged into `perf/prefill-round3`.
- **Not adopted:** v3 (C1 +0.1), dense grouped, expert / drafter epilogue fusion, XP.
- **Plateau rule met for exact kernel levers:**
  - C6 ~1.9 ms traced left, largest item v3-by-rows ~0.5;
  - C1 ~0.3 ms left in ≤ 0.1 ms items against 2.2–2.6 ms host on the path.
  - Next: launch removal (graphs / device-side hops) and speculation policy.

[Report](reports/r77-warm-kernels-20261207.md) · [Raw](results/agents/r77-20261207/)

**r78 measured: quality suites on production r77 and a profile of the six-client cold prime (2026-12-07 22:27 – 2026-12-08 00:00 PST).** Image `tp2-r77-20261207`, harness `production.env`, no candidate code. 17 native boots (5 older images for a bisect) + 1 vLLM boot. Xid 519 → 519, no core, fatal line, hang or `recovery=exhausted`.

- **Quality gate passed:** GSM8K 197/200, HumanEval 159/164, all 364 probe rows identical to r68c (62,466 output tokens); needles 400k 5/5, 100k 4/5 (5/5 at 2k tokens); Pi edit task 3/3 correct and clean.
- **Output change found:** the 100k needle that runs out of its 400-token budget moved from depth 0.3 (r68c) to 0.95. Bisect with content / reasoning hashes: r68c = r71 = r74 = r75 ≠ r76 = r77. On r77, `WW_CUBLAS_WORKSPACE_MIB` unset or `=32` restores the r68c hashes; the r76 confidence policy has no effect. So r76's 8 MiB engine-owned cuBLAS workspace changes a GEMM algorithm on this path (not bit-exact; invisible to the prime / C1 / C6 / 25k hashes, the probe items and the cold prompts).
- **400k essays:** prime 204.8 s, decode 306.8 / 317.4 tok/s (215–221 before r69).
- **Cold prompts** (Dec 4 seeds, identical outputs): 60k 5.16 / 5.02 s, 196k 15.83 / 16.68, 505k 48.28 / 48.44 (Dec 4: 4.70–4.75 / 15.65–15.93 / 47.0–47.3; vLLM 8.61 / 19.86 / 50.61).
- **Prime profile** (`WW_PREFILL_TIMING` + a light nsys prime, three windows; new `analysis/prefill_timing.py`, `nsys_prefill.py`): strict round robin, one 12,288-row chunk per session per step, all six finish at ~203.5 s, first tokens 0.06 s later (the first finisher waits 6.1 s). Chunk = 876 ms + 0.69 ms per 1k positions (indexer); MoE flat. Prime: both GPUs ~95 s, owner alone ~50 s, peer alone ~26 s, neither ~34 s (28 s exposed copies: the unsliced 125.8 MB x broadcast per layer is 39 ms per chunk), checkpoint stores 2.5 s. Chunk 8192 against 12288 on six cold 401k prompts: 208.89 against 204.36 / 204.38 s.
- **vLLM:** same six cold ~401k prompts on a fresh vLLM boot: serial FCFS prefill, last first token 452.5 s (run 1, first after boot) / 238.1 s (run 2), mean TTFT 264.7 / 161.2 s, against native 204.4 s (mean 204.2). vLLM's steady-state prompt (~13.3k tok/s) is ~12 % faster than native's 11.8k; the "~190 s" vLLM prime is not reproducible cold.
- **Levers** (seconds on the ~204 s prime): hide exposed copies −12 to −17; cross-session chunk interleave −20 to −35 (bound −58); owner-work rebalance −5 to −10; indexer kernels −5 to −8; expert balance, chunk 16384, async stores, launch gaps ≤ 3 each; FCFS order 0 wall, mean TTFT −40 %.

[Report](reports/r78-quality-prefill-20261208.md) · [Profile](../docs/notes/prefill-profile-2026-12-08.md) · [Raw](results/agents/r78-20261208/)

**r79: bit-exactness restored (workspace 32), attention v3 above 16 rows, admin switch (2026-12-08 00:05–01:45 PST).** Candidate `candidate/r79` = `main` `66b49bd` + `experiment/admin-switch-v3-threshold` (`ff4364f`) + harness (`e69d84d`), image `tp2-r79-20261208` = `latest`. 3 cold A arms, 1 warm session (4 arms), 3 nsys gate boots, 1 admin-off boot. Xid 519 → 519, no core, fatal line, hang or `recovery=exhausted`.

- **(A) `WW_CUBLAS_WORKSPACE_MIB=32`** (cold `abxn` = abx + 100k needle on the same boot, production image; AC1 8 / AX 32 / AC2 8):
  - hashes identical everywhere; needle = r68c under 32 (0.3 `e3b0c44298fc` / `061524684184`, 0.95 `4a6fdf5d7a52` / `c7a81ed537b4`), r77 class under 8;
  - prime 204.6 / 205.8 / 206.0 s; C1 18.76 / **18.66** / 18.80 ms; C6 `forward_ms` 39.37 / **38.38** / 38.48; 25k 713.9 / 736.6 / 737.8 (AC1 perturbed by host CPU load from harness unit tests; against AC2 alone: C1 −0.14, C6 −0.10, 25k −0.2 %);
  - +24 MiB tracked per context (+48 per GPU), untracked unchanged (2.0 MiB).
  - **Promoted** (env, profile, override, engine.md, template). The 100k needle joins the identity gates (`tools/needle_hash.py`, warm phase `needle`, cold kind `abxn`, `check.py --needle-r77` for 8 MiB controls).
- **(B) `WW_FAST_ATTN_V3=1` + `WW_FAST_ATTN_V3_MIN_ROWS`** (warm, r79 image, workspace 32; `C / 16 / 32 / C`):
  - C1 18.69 / **18.66** / 18.74 / 18.75 ms; C6 `forward_ms` 37.71 / **37.28** / 37.48 / 37.69; 25k 738.6 / **747.1** / 745.2 / 737.7; control spread C1 0.32 %, C6 0.04 %, 25k 0.12 %;
  - v3 launches: C1 0 (both); C6 77 % at 16, 49 % at 32;
  - cold nsys gate GC / GX1 / GCC: attention family on the C6 path 1.75 / **1.46** / 1.72 ms (≤ 1.5 ✓), C6 `forward_ms` 38.62 / 38.14 / 38.63, 25k 735.6 / 738.4 / 730.1; the traced 6 s critical path is +0.35 / +0.80 in families v3 does not touch, and GX1's C1 wave 2 ran under a 9 s nsys stop (v3 launches 0).
  - **Promoted: n = 16.** n = 32 misses the C6 gate (−0.21 ms).
- **`WW_ADMIN_FLAGS=0`:** one boot, 404 on all three routes, `runtime_flags_enabled` false, chat served. Production keeps the default (on).
- `candidate/r79` merged into `perf/prefill-round3`; production `tp2-r79-20261208`, smoke OK.

[Report](reports/r79-exactness-v3-20261208.md) · [Raw](results/agents/r79-20261208/)

**r80: prefill round, three default-off levers measured, none promoted (2026-12-08 01:50–06:31 PST).** Candidate `candidate/r80` = `main` 2fc115c + copy hiding + arrival order + two prompt lanes (a1c36a1) + GPU-test fixes (0e3a006) + `long_decode.py` arrival waiver (aae8dda), image `tp2-r80-cand-20261208`. CPU suite 383 + 10, mock exit 0, 92 unit tests. 19 boots (CC, 2 lanes go-on + 2 lanes nsys, 8 bracket arms incl. 3 partial, poison, 2 copy-hide nsys, SLICES=16, 2 starvation-probe) + 13 GPU test runs (4 of them racecheck attempts). Xid 519 → 519, no core, fatal line, hang or `recovery=exhausted`.

- **CC** (candidate image, flags unset): prime 205.6 s, C1 18.65 ms, C6 forward 40.01, 25k 732.4, all hashes incl. 100k needle r68c, single prompts 5.18 / 16.14 / 48.68 s: reproduces r79; `candidate/r80` merged into `perf/prefill-round3`.
- **Identity:** copy hide (off / on / off tokens + target / DSpark snapshots), lanes (KV snapshots + first tokens bitwise, per-lane activation traces = serial, slot-table verify 0 mismatches with evictions and decode tokens) all identical; memcheck on a 2 × (256 + 77) pair clean; racecheck not feasible at model scale (> 20 min per arm, then 180–200 GB host RSS; only report: the adapted FlashInfer sparse-MLA (FlashMLA layout) prefill kernel, serial path).
- **`WW_PROMPT_LANES=2` go-on failed:** pair / serial wall 0.98 / 0.92 (2 × 60k), 0.89 / 0.92 (2 × 196k), per pair step 0.92 (same boot); 14 pairs vs 56 single fallbacks (checkpoint chunks do not pair); nsys: 0 legacy-stream kernels in lane windows, but lane A / B overlap only ~85 ms of ~1.3 s per window on GPU 0 (one host thread blocks per lane). Stopped before the A/B.
- **`WW_PREFILL_COPY_HIDE=1` rejected:** prime 203.8 s vs controls 204.2 / 204.7 / 204.8 (−0.8; gate −10), `SLICES=16` 207.7; nsys: exposed P2P 0→1 69.7 → 37.2 ms per chunk but cold-expert H2D exposure +41 ms (both GPUs), both-busy −14 ms. Counters fully engaged, `handoff_sync` 0, hashes identical.
- **`WW_PROMPT_ORDER=arrival` not promoted:** mean first token 203.5 → 121.5 s, first client 34.7 s, prime 208.6 s (+2.0 %), all hashes identical, poison boot clean (52 mixed chunks, 74,360 checks), C1 identical, 25k −1 %, C6 wave 2 flat / wave 1 −9 % (early finishers' checkpoints age out of the RAM prefix tier: 3–4 of 6 disk restores vs 1); essays TTFT 212.7 → 129.0 / 124.8 s, waves same wall. Starvation probe (cold 196k + cold 4.8k 4 s later): short TTFT 2.51 → 12.6 s. Fails the net-benefit rule for the steady-state agent mix.
- **Found:** request-level OOM on a prompt's first chunk after decode pressure (`split project layers.0.attn.wq_b.weight: allocated: out of memory`, HTTP 500, no Xid) in one control and one arrival arm: the dense cuBLASLt prefill scratch regrow (`Buffer::resize`, after the prompt-buffer release) has no evict-and-retry path. Pre-existing; fixed in r81 ([r81](reports/r81-oom-fix-arrival-v2-20261208.md)).
- Production unchanged (`tp2-r79-20261208`, env identical), smoke OK.

[Report](reports/r80-prefill-round-20261208.md) · [Raw](results/agents/r80-20261208/)

**r81: prefill scratch evict-and-retry promoted, prompt order v2 not promoted (2026-12-08 10:30–13:55 PST).** Candidate `candidate/r81` d62b439 = `main` 79580a7 + `fix/prefill-scratch-evict-retry` + `experiment/prompt-order-v2`, image `tp2-r81-cand-20261208`. CPU suite 405 + 10, mock exit 0, 99 unit tests. 20 boots (7 reproduction, 3 candidate OOM flows, 3 B full arms, 6 probe boots, poison, pins-off). Xid 519 → 519, no core, fatal line, hang, fault or `recovery=exhausted`.

- **Reproduction of r80's needle OOM: not reproduced** in 7 production-side boots (production image ×2, headroom 256, `WW_PREFILL_TIMING=1`, that + headroom 0, the r80 image, a VRAM hog leaving 202 MiB before the second needle): 52 cold 100k needles, all HTTP 200; lowest free VRAM before a prompt 270–350 MiB.
- **Candidate (A):** same flows, every needle 200 and hash-identical to production (seed 3901 = r68c); `scratch_recovery_failures` 0, `out_of_memory` 0; 23 / 194 / 6 recoveries logged and counted on the paths that already retried; no `dense-scratch` recovery (never needed: the dense retry is mock-verified only). 400 / 401 probes: one `request error … class=bad_request / unauthorized` line each, `request_errors` total 2.
- **Cold C / X / C (A):** prime 204.9 / 204.8 / 205.7 s, C1 18.68 / 18.66 / 18.67 ms, C6 forward 39.86 / 39.79 / 39.81, 25k 742.8 / 746.1 / 744.6, fills 0.97–1.01, hashes identical. **Promoted:** production `tp2-r81-20261208` = `latest`, env unchanged (= r79), smoke OK; `candidate/r81` merged into `perf/prefill-round3`.
- **`WW_PROMPT_ORDER=arrival:short=16384` (B) not promoted:** prime 206.4 vs 204.5 / 205.2 s, mean first token 203.9 → 120.1 s (−41 %), essays first client 36 s, hashes identical, poison clean (52 mixed chunks, 75,176 checks); starvation probe short TTFT 0.66–1.37 s vs rr 2.43–3.24; new agents probe: median short TTFT 2.7–4.4 vs 6.2–8.4 s, cold 401k 43.5–46.4 vs 56.5–60.6 s, but max 29.2 / 36.8 s vs ≤ 10.1 s (a restored turn with 18.8k tokens left is "long" at T = 16384 and waits behind the cold prompt). First C6 wave after the prime 417.4 vs 512.6 / 510.7 tok/s (−19 %: 6 of 12 restores from disk, 12 final pins capped, 0 consumed); pins off (XNP) 462.8 (−9 %). C1 / 25k flat.

[Report](reports/r81-oom-fix-arrival-v2-20261208.md) · [Raw](results/agents/r81-20261208/)

**r82: prompt indexer v2 + owner rebalance promoted, chunk 16384 and arrival v3 rejected (2026-12-08 13:58–20:45 PST).** Candidate `candidate/r82` 19c0529 = `main` 98de9d0 + `experiment/prompt-indexer-kernels` + `experiment/prompt-owner-rebalance`, image `tp2-r82-cand-20261208`. CPU suite 419 + 10, mock exit 0 (incl. prefix-store and engram-return cases), 99 unit tests, override reproduced. 24 boots, Xid 519 → 519, no fault / core / hang.

- **Identity (GPUs 1/2):** `cuda_prompt_index_v2_matches` (sampled 0 and 1, modes 8 and 9): 156,270,592 picks and 270,385,828 scores identical to mode 3; peer pack test passes with `=1` / `=2`; `cuda_prompt_rebalance_matches` C / X1 / X2 / X3 / all / C identical (tokens, KV + DSpark snapshots, RAM tier bytes and order).
- **CC** (flags unset): prime 205.1 s, C1 18.69 ms, C6 forward 39.81, 25k 743.6, all hashes incl. 100k needle: reproduces r81; merged into `perf/prefill-round3`.
- **Cold bracket** (controls 205.6 / 205.0 / 204.7 s): `WW_PROMPT_INDEX_V2=2` 187.5 s, `=1` 185.9 s (indexer 147 / 157 → 48 / 55 ms per chunk per GPU at ~210k, `ib_rfinish` max 14.9 µs: no rescan; 505k −4 to −5 s); `WW_PROMPT_PEER_WORK=1` 203.7 (nsys −8.6 ms neither-busy per chunk); `WW_PREFIX_STORE_ASYNC=1` 203.4 (store gaps 2.74 → 1.03 s, 42 stores landed, 0 failed; first C6 wave after the prime +6 %); `WW_ENGRAM_RETURN_SLICED=1` 203.5 (copy-only −9 ms per chunk); **all four 182.6 s (−11 %)**, essays 189.3 s, single prompts 4.56–4.66 / 14.89–15.14 / 39.51–41.61 s. Every hash identical, C1 18.62–18.71 ms, C6 forward 39.62–40.08. **Promoted** (mode 8): production `tp2-r82-20261208` = `latest`, smoke + live needle OK.
- **`WW_PREFILL_CHUNK=16384` rejected:** prime 208.6 s, C6 / C1 / needle outputs change, 25k phase two kernel-scratch OOMs (743 MiB on device 0); no Xid.
- **Arrival v3 (`short=32768`) not promoted:** pins off: prime +1.2 %, mean TTFT −41 %, starvation 0.69 / 0.83 s vs 2.42–3.31, agents seed 730011 worst short turn 9.9 s (rr 9.9–10.2; r81's 29–37 s tail fixed), but the first C6 wave after the prime 483.8 vs rr 507.3–511.4 tok/s (3 disk restores vs 1) and the essays' last client 221.4 vs 205.5–212.7 s; pins on: wave 425.6 (6 disk restores).

[Report](reports/r82-prefill-kernels-20261208.md) · [Raw](results/agents/r82-20261208/)

**Final White Whale vs vLLM comparison on production r82 (2026-12-08 20:48–23:38 PST).** No candidate. Three fresh boots
per engine, interleaved N1 V1 N2 V2 N3 V3, same scripts / prompts / seeds (`final.sh`). Native was booted by the harness
with a fresh prefix tier; vLLM used the `dsv41-flash-exl3` compose with a fresh LMCache disk dir. Medians, native vs vLLM:
- **Cold single prompts:** 60k / 196k / 505k 4.61 / 15.15 / 41.45 s against 6.07 / 19.60 / 53.47 s (1.29–1.32x).
- **Cold six-client 404k prime:** 181.2 s against 269.1 s (vLLM 266.5–404.6). vLLM's mean / first TTFT are earlier:
  159 / 49 s against 181 / 180 s.
- **Warm repeats:** 0.05 / 0.08 / 0.10 s against 0.19 / 0.28 / 0.43 s.
- **404k decode:** C1 331.2 against 278.5 tok/s (step 18.68 against 18.32 ms; 6.19 against 5.11 tokens per step);
  C6 525.9 against 392.1.
- **25k edits:** C6 733 against 447, C1 476 against 252. **Short decode** 1 / 4 / 6 clients: 431 / 764 / 778 against
  252 / 450 / 495.
- **400k essays:** 306 against 132 tok/s on the first pass, 326 against 194 on the second.
- **Needles:** 400k 5/5 everywhere.

vLLM wins:
- burst mean and first TTFT;
- six concurrent cold 25.6k prompts sharing a prefix: 2.7 s against 12.4 s (vLLM computes the shared prefix once);
- the cached 6 × 400k restore: 1.5 s against 2.6 s;
- its intermittent fast-prefill samples: up to 13.9k tok/s, against a median of 9.4–10.0k.

Hashes: native prime, C6, C1, 25k and the 100k needle equal the references in 3/3 runs. The native essays show two
classes across boots (N2 = r82 X6), not a gate fixture. vLLM's decode outputs differ from run to run.

Xid 519 → 519, no fault. Production r82 restored. The optimisation loop has plateaued.

[BENCHMARKS.md](../BENCHMARKS.md) · [Report](reports/final-native-vs-vllm-20261209.md) · [Raw](results/agents/final-vllm-20261209/)

**`WW_*` env rename and portability: GPU validation, production switch (2026-12-09 00:03–00:50 PST).** No speed change
intended. `main` 6c3a5e2 built two ways: `deploy/build-image.sh host` (`ds4-flash-rs:ww-env-6c3a5e2` = `ww-env-latest`,
78 s incremental) and `deploy/build-image.sh source` from a clean worktree (bundled CUDA 13.5, 320 s). Six boots on GPUs
1,2: WW env (C/C warm arms after a cold prime: prime, C6, C1, 25k, 100k needle = references; C1 18.57 / 18.52 ms,
C6 forward 37.10 / 37.28 ms, 25k 751–754 tok/s, cold prime 190 s), legacy `DS4_` env (171 variables, 171 deprecation
lines, no duplicate, `/admin/flags` in `WW_` names, hashes = WW boot), `WW_GPUS` as UUIDs (hashes equal), `WW_GPUS=0,1`
and `WW_GPUS=1` (refused in ~5 s with the `inference GPUs:` message, exit 1, GPU 0 untouched), and the source image
without a host CUDA mount (prime and 25k hashes equal). ~/llm `feature/model-cli-alias-of`, `chore/ww-env-prefix` and
`chore/portability` merged; production switched to the WW template on `ww-env-latest` (0 `DS4_` names, 0 deprecation
lines, 25k hashes = WW boot, LiteLLM answers; `switch white-whale` keeps it running). Xid 519 → 519.

[Report](reports/ww-env-validation-20261209.md) · [Raw](results/agents/ww-env-validation-20261209/)

**Direct-API merge: GPU validation, production switch (2026-12-09 02:33–03:15 PST).** No speed change intended.
`main` efaf4ca was built from a clean worktree with `deploy/build-image.sh host ds4-flash-rs:api-efaf4ca` (cargo 87 s).
Identity: `warm_bracket.sh C C` with a cold prime and the needle phase. Prime, C6, C1, 25k and the 100k needle matched the
references in both arms, with digests identical to the ww-env validation. Sanity numbers: C1 18.72 / 18.67 ms, C6 forward
37.52 / 37.78 ms, 25k 749 / 745 tok/s, cold prime 189 s. Three API boots (keyed, open, open + `WW_ADMIN_FLAGS=1`)
behaved as API.md says. Claude Code, Codex (namespace `multi_agent_v1` sent and accepted, function calls round-trip),
Pi, omp, opencode and the OpenAI SDK used DeepSeek-style all worked against the engine directly. `api_conformance.py`
live gave 7/9, with two false FAILs from the tool's eager scripted checks. Promoted: `ww-env-latest` (and
`white-whale:latest`) moved to `api-efaf4ca`. Through LiteLLM, the three routes answer, Claude Code WebSearch works, and a
469k-token `openai/` request without `max_tokens` gets `x-ds4-default-max-tokens: 65536`. Xid 519 → 519.

[Report](reports/direct-api-validation-20261209.md)

**White Whale rename stages 2/3: production switch (2026-12-09 03:16–04:05 PST).** No speed change intended. `main`
013676d was built from a clean worktree with `deploy/build-image.sh host white-whale:013676d` (cargo 85 s; binary
`/usr/local/bin/white-whale` plus the `ds4-flash-rs` symlink). The identity bracket ran `warm_bracket.sh C C` as
`white-whale-bench`, with a cold prime and the needle phase. Prime, C6, C1, 25k and the 100k needle digests all equal r82.
Sanity numbers: C1 18.75 / 18.69 ms, C6 forward 37.50 / 37.73 ms, 25k 742 / 748 tok/s, cold prime 187 s.
`tag-alias.sh` then pointed `white-whale:latest` and `ds4-flash-rs:ww-env-latest` at `eb3404a99dcb`. In one down
window, `model-cli stop` took 9 s, `~/.cache/ds4-flash-rs/prefix` moved to `~/.cache/white-whale/prefix` (503 snapshots,
65.5 GB), `WW_HOST_PREFIX_DIR` was added to `~/llm/models/.env`, and `switch white-whale` brought it back. The new
container `white-whale` booted in 81 s with `prefix tier: /prefix (503 snapshots ...)`. Smoke checks: `x-ww-*` = `x-ds4-*`
headers on a 480k-token window-capped request; conformance 7/9 (the known tool bug); Claude Code, Codex and Pi direct
`pong`; the LiteLLM `anthropic/` route with thinking; `switch dsv41-flash-rust` reports "already running" without a
restart. Xid 519 → 519. The checkout directory rename is pending.

[Report](reports/rename-switch-20261209.md)

**App-building baseline with the speculation probe; gate-lever replay (session B, 2026-12-09 04:10–05:40 PST).**
`main` da0c298 as `white-whale:da0c298`. Identity `warm_bracket.sh C C` (cold prime, needle): all r82 digests equal
(prime `50f2bb3e38a0`, C6 `998fc871fe10`, C1 `8dfdab7eb628`, 25k `83501200f849`, needle `bca8b3906203`); C1 18.78 /
18.70 ms, 25k 751 / 748 tok/s. App fixture v2, 3 tasks (threejs, fastapi, rust-cli), C1, `WW_SPEC_PROBE=1`: 239.0
tok/s decode (first pass 232.5), 4.27 tokens per step, 17.85 ms per step, thinking share 0.91 (mostly code drafted
inside the reasoning), pass-to-pass 0.04 %, hashes prime = repeat = trace. First-pass prefill share 11.4 %; all 27
restores at `predicted_restore`; 15 of 27 requests recompute 6–12k rows of the last turn (TTFT 1.0–1.4 s). **The gate
empties only 0.74 % of solo steps (0.53 % of decode time); p 0.333, q 0.233; modelled tree (2) +0.13 % parity-free,
+0.10 % parity-limited (bar +15 %, needs f >= 52–70 %): tree speculation rejected on the fixture.** Caveat: the
fixture's planning prose drafts at ~2.6 accepted per step against ~1.07 in the live omp session, so the live regime
needs its own probe boot. Gate-lever replay on a valid trace
boot (`--step-ms 17.85`): M +0.02 %, S −0.38 % (631 lost acceptances), B −0.34 %: all killed (< +3 %), bracket not
run. Effort low −6.6 % wall but GSM8K 96.5 % (193/200, baseline 197) and HumanEval 159/164: default effort kept.
C2 / C3 per-client 151–188 / 127–147 tok/s (C3 53–62 % of C1, aggregate 341 tok/s): next round targets
multi-session steps at ~50k. Harness fix: `WW_CONFIDENCE_TRACE` (and `WW_SPEC_PROBE`) added to `gen_override.py`
`EXTRA` (the probe boot first came up without the probe). Promoted `white-whale:da0c298` (= `latest`, alias),
production healthy, LiteLLM smoke ok, prefix tier kept (523 snapshots). Xid 519 → 519.

[Report](reports/app-baseline-20261209.md) · [Raw](results/agents/app-baseline-20261209/)

**Planning-heavy app set: the live speculation regime (session B2, 2026-12-09 05:53–06:42 PST host clock).**
`tools/app_build.py --tasks planning` (four design-reasoning tasks, one with a 1,776-token FastAPI module to review;
`--temperature`, per-segment probe rates, parity-limited tree model, report table) on `white-whale:da0c298` with
`WW_SPEC_PROBE=1`, C1. Greedy identity pass (pass 1 = pass 2 = trace boot, `2bb91304ddcd`). Planning T = 0: 197.2
tok/s, 3.28 tokens per step, 2.28 / 3.42 accepted / proposed per round, 16.64 ms step; T = 1: 160.9 tok/s (−18 %),
2.68, 1.69 / 2.99. Prose requests (< 15 % code in the reasoning) at T = 1: **1.26 accepted per step at 136 tok/s**,
the live session's regime (~1.07, ~130). **The gate empties only 2.72 % / 2.80 % of solo steps (2.10 % / 2.17 % of
time), p 0.311 / 0.219, q 0.206 / 0.165:** the loss is in drafted rounds with short accepted chains, not gated rounds.
Tree (2) parity-limited +0.32 / +0.23 % (T = 0), +0.18 / +0.12 % (T = 1) at 0.75 / 1.5 ms: below the +8 % bar, tree
bracket not run. Lever replay on a valid trace (`--step-ms 16.64`): M +0.08 %, M2 +0.03 %, S −0.44 %, B −0.32 %, all
killed. Default set at T = 1: 204.8 tok/s, 2.60 accepted per round (session-B tasks 208.7 against 239.0 greedy). Tool
fix: requests that stop inside the reasoning were counted as visible; session B's thinking segment is 3.22 (not 2.50)
drafted accepted per step. Nothing promoted; production `white-whale:da0c298` healthy, LiteLLM `pong`. Xid 519 → 519.

[Report](reports/app-planning-20261210.md) · [Raw](results/agents/app-planning-20261210/)

**Speculative sampling at T = 1 and the released drafter head (session C, 2026-12-09 12:12–16:45 PST host clock).**
`white-whale:31c2377` (engine source = main `8c26045c`). Kernel test: 0/500 verify rows differ, χ² 6.42. Greedy
identity (wb1 C/X/C, all phases; planning `2bb91304ddcd` with the flag on): all hashes equal, X timing flat. T = 1,
C1, `--seed-base 20261210`, one held boot, C/X/C: **planning 149.4 / 159.5 / 154.2 tok/s (+6.7 / +3.4 %)**, 2.50 →
2.81 tokens per step, thinking 1.45 → 1.79 accepted per step (+0.9 ms implied step); **default 196.6 / 217.9 / 203.5
(+10.8 / +7.1 %)**, content-confounded (X 102.6k vs 73.0k output tokens). Sampled acceptance 0.62 (planning) / 0.69
(default) per proposed against the controls' 0.55 / 0.60; `fallback_resamples` 0 everywhere. Gates: C2 +1.6 %
aggregate (per-session +9.4 %); C3 229.1 against controls 236.0 / 261.8 (the controls differ 11 %, the closing one in
a repeat regime, 68/90 restored; per-session decode 87.6 vs 88.1 / 96.4): flat in the spread; multi-step draft ms
flat or lower. Distribution: plan prompt p 1.0 / 1.0 / 0.36 (no power: 93 % one continuation); five-random-words
prompt, independent seeds, p 0.058 / 0.070 / 0.133 (token-1 reference 0.028): pass. GSM8K-200 T = 1 seeded: 97.5 vs
98.5 %. Below the plan's +10 % planning bar but gains on both sets with no clear regression: **promoted**
(`WW_SPEC_SAMPLING=1` in production.env, tp2-prefill.yml, the model-cli template; `31c2377` tagged `latest` + alias).
Released head (cold boots, `WW_DRAFTER=released`, widths 5 and 7/solo 9): planning accepted per step −0.09 / +0.01
(T = 0 / 1) at width 5, −0.48 / −0.33 at the code head's widths; default −0.28 at width 5; greedy hashes identical
across heads: per-segment drafter switch **closed**. Draft-temperature arms not triggered; poller A/B and prefix-grid
bracket deferred. Production `white-whale:31c2377` healthy, flag on in `/admin/flags`, LiteLLM `pong`. Xid 519 → 519.

[Report](reports/session-c-20261210.md) · [Raw](results/agents/session-c-20261210/)

**Prefix grid, `/metrics` poller cost, multi-session ~50k (session D, 2026-12-09 16:44–19:29 PST host clock).**
`white-whale:31c2377`. Prefix-grid bracket (cold boots, fresh tiers, app fixture v2 first pass): all 47 request hashes
equal across L1 G1 G2 L2 I1; cold re-sends of both crossing requests on a grid and a legacy boot equal (after fixing
`prefix_grid.py cold`, which counted the session history's assistant messages); crossing-turn TTFT **2.86 / 2.86 →
1.88 / 1.90 s** (−0.97 s, 12,288 rows saved each), other turns 0.89 s everywhere; guard (grid, cold 404k prime) hashes
ok, C1 331.4 tok/s, 25k 749.5. **Promoted** (`WW_PREFIX_GRID=1` in production.env, tp2-prefill.yml, the template;
production restarted, empty `g1-` namespace beside 523 legacy snapshots). Poller A/B (10 Hz `GET /metrics`, held boot,
A B A B): 25k 753.0 vs 755.4 tok/s, C1 404k 335.6 vs 336.1: no cost, `WW_METRICS_GPU` stays on. Multi-session
(planning set, greedy, `WW_STEP_TIMING=1`; identity: C1 `2bb91304ddcd`, client 0 = C1 at C2/C3; `WW_MOE_STATS=1`
boot same C3 hash): per client C1 190.8, C2 134.2/134.5, C3 114.9/109.9/110.3 (M3 boot with less prefill overlap
122.7/116.6/111.8); same-text tokens per step 3.283/3.115/3.112, step 17.2/23.2/27.1 ms; step-timing C2 22.08 ms
(draft 2.62, forward 18.85), C3 26.56 (3.54, 22.28); distinct experts per layer 16.3/27.7/38.6/49.3 at 3.5/6.8/10.4/14.1
verify rows, uploads 1.2 % of selections (145–330 MiB per step, +0.37 ms on the path); nsys C1/C3 step 18.06/25.79 ms,
kernel busy 14.2/21.1 ms per GPU, host on the critical path 4.94/1.50 ms. Verdict: bar re-baselined to C3 ≥ 60 %;
levers ranked 1 (prefill interleave), 2 (cross-home drafting), 3 (width/gate, −1 to +2 %); 4 killed. Production
healthy, LiteLLM `pong`. Xid 519 → 519.

[Report](reports/session-d-20261210.md) · [Raw](results/agents/session-d-20261210/), [prefix grid](results/agents/prefix-grid-20261209-164404/)

**Policy levers: thinking temperature, terse thinking style, lenient acceptance (session E, 2026-12-09 20:07 – 2026-12-10 00:13 PST host clock).**
`main` aa5341da as `white-whale:aa5341d`. Kernels: `spec_accept_kernel` 0/792 rows differ (both vocab sizes), own
token vs exact 0 differ, 284 lenient acceptances; `spec_sampling_kernels` 0/500, χ² 6.42. Identity `warm_bracket.sh C
C` (cold prime): all r82 digests (prime `50f2bb3e38a0`, C6 `998fc871fe10`, C1 `8dfdab7eb628`, 25k `83501200f849`,
needle `bca8b3906203`); greedy planning `2bb91304ddcd` with the flags off, `WW_SPEC_ACCEPT=exact`, and
`WW_THINKING_TEMPERATURE=0` at T = 0. Held boot, planning set C1 at T = 1 (`--seed-base 20261210`, controls
deterministic): **thinking temperature** unset 160.1 / 163.2 / 161.8 tok/s, 0.6 167.3, 0.3 175.3, **0 187.1 / 184.3**
(+14–17 %, wall per task 152 → 113 s), GSM8K-200 thinking T = 1 97.5 % both (0 flipped items), needles identical.
**Terse style** 182.1 tok/s (+12–14 %), thinking tokens per task 22.8k → 10.8k, wall per task −24 %, length stops
10 → 4 (one seeded draw; **not reproduced** in paired runs, see "Think-style verification"); GSM8K 96.5 % (−1), HumanEval 98.2 % (+1.9), needles 5/5; terse greedy reference `869175e80347`. **Typical
acceptance** T9 (0.09/0.3) 227.7 tok/s (+40 %), T5 (0.05/0.2) 245.3 (+50 %), G (exact, sampling off) 152.5, lenient
share ~16 %; tool-call errors / request errors / 5xx / DSML 0 everywhere; GSM8K T9 96.5 %, T5 97.5 %; HumanEval 96.3 →
95.7 / 95.1 %. But the default set (T = 1) wrote 146 KiB of files under exact, 47 KiB under T9 and 3 KiB under T5
(the agent probes with `echo` / `ls` instead of writing), and a greedy T5 100k needle (depth 0.05) answers nothing
even at 8,000 tokens: the reasoning finds the passphrase, then copies the prompt's code list to the cap. **No flag
promoted** (policy levers, user's choice): thinking temperature 0 and the terse style are recommended candidates,
typical stays off (T5 blocked, T9 warning). **Image promoted:** `white-whale:aa5341d` = `white-whale:latest` =
`ds4-flash-rs:ww-env-latest` (rollback `white-whale:31c2377`), `model-cli stop && switch`, healthy, LiteLLM `pong`,
`/admin/flags` shows the new flags at their defaults. Xid 519 → 519.

[Report](reports/session-e-20261210.md) · [Raw](results/agents/session-e-20261210/)

**Adaptive draft, prefix-grid idle cap, prefill interleave (session F, 2026-12-10 00:50–06:20 PST host clock).**
`main` 28ff1bce as `white-whale:28ff1bc`. Kernels: `spec_sampling_kernels` 0/500 rows, χ² 6.42, adaptive rows and
draws equal the reference, one-hot row χ² 13.16, full 129,280 vocabulary χ² 7.44 (acceptance 0.2506 vs P(x) 0.2525).
Identity `warm_bracket.sh C C` (cold prime): all r82 digests (= session E); greedy planning `2bb91304ddcd` with τ unset
and τ = 0.7. **Adaptive draft** (held boot, C1, T = 1, seeded): planning C 163.0 / 163.7, X0.9 161.2 (−1.1/−1.5 %,
thinking tokens/step 2.79 → 2.69), X0.7 162.0; default C 222.1 / 223.8, **X0.9 227.0** (+2.2/+1.4 %), X0.7 209.0
(−5.9/−6.6 %); second default seed C 188.0 / 191.4, **X0.9 198.9** (+5.8/+3.9 %, tokens/step +7.3 %); τ = 0.9 takes
41 % (planning) to 55–60 % (default) of positions; distribution gate passes (same seeds: no power, 975/1,000 pairs
identical; independent seeds p 0.83 / 0.16 / 0.038), `fallback_resamples` 0. **Not promoted**: the plan needs the
other set inside the control spread, planning is below both controls. **Idle cap 65,536** (two cold boots, grid on):
hashes 47/47 = session D, Σ TTFT 44.87 vs 43.85 s (32,768, same image), p95 1.97 vs 1.78 s, three turns +0.28 to
+0.46 s; C2 client 0 TTFT p95 0.31 → 1.16 s: **rejected**, production keeps 32,768. **Prefill interleave** (branch
916c417c, measurement only): same-text C3 pair per-client −0.5 %, prefill-overlapped bin −0.5 %, prefilling TTFT
+12 %; GPU identity test passes (after a runner workaround), one C3 task hash differs with the flag on: **stays parked**.
New C3 planning reference on production `28ff1bc`: `8fc8cd67219c` (session D's `6a67ed038993` not reproduced; open
item). **Image promoted:** `white-whale:28ff1bc` = `white-whale:latest` = `ds4-flash-rs:ww-env-latest` (rollback
`white-whale:aa5341d`), healthy, LiteLLM `pong`, flags unchanged (τ unset, idle cap 32,768). Xid 519 → 519.

[Report](reports/session-f-20261210.md) · [Raw](results/agents/session-f-20261210/)

**Multi-client greedy identity: session D's C3 reference vs production (2026-12-10 06:03–07:50 PST host clock).**
Seven cold boots, planning set greedy, fresh private tier each. **Not the grid, not a code change, not the harness:**
session D's sequence (C1, C2, C3 on one boot) on `28ff1bc` reproduces `2bb91304ddcd` / `8df3973839b3` /
`6a67ed038993` 24/24 task hashes. A fresh C3 gives `8fc8cd67219c` 12/12 with the grid off, the grid on (session F) and
on `31c2377`. Session D's boot already had the grid on; its C3 replayed clients 0/1 from prompts the C1/C2 passes had
stored (3–63 rows computed). **Root cause: head-parallel prompt attention (`WW_HEAD_PARALLEL_PREFILL=1`) is gated off
in steps with an active decoder (round 7), and the gathered path is not bit-identical to it.** C1 with the split off
writes exactly fresh C3's client 0 text (`e6ee3185ac4d`, 4/4). Fresh C3 with `WW_HEAD_PARALLEL_MIXED=1` writes
exactly C1's (4/4). `WW_Q_BF16=0` leaves C1 unchanged (not the cause). A request's greedy text therefore depends on
whether another session decoded during its prefill. That explains session F's C2 client 1 split: decoder present on one
boot, absent on the other. The decode side is batch-invariant. **Nothing demoted**: the grid passes. C1-only use is
unaffected (`2bb91304ddcd` on every boot with the split on). Fix options for the user:
- `WW_HEAD_PARALLEL_MIXED=1`: one run on different text, prefilling TTFT mean 1.83 vs 2.22–2.48 s. Needs a same-text
  A/B.
- Make the gathered path bit-exact: a model-free layer test of `WW_O_BF16`, split `wq_b` and grouped `wo_a`.

Production unchanged, healthy, LiteLLM `pong`. Xid 519 → 519.

[Report](reports/identity-concurrency-20261211.md) · [Raw](results/agents/identity-concurrency-20261211/)

**Head-parallel prompt attention in mixed steps, `WW_HEAD_PARALLEL_MIXED=1` (2026-12-10 08:01–10:29 PST host
clock): promoted.** Round 7's gate was a performance choice on one mixed-traffic sample (TTFT +5–7 %, decode in the
spread); no Xid, memory or correctness reason (Xid 31 was `WW_TP2_ASYNC_PEER`, which stays 0: verified in every boot
env; r80 had run the mixed path under arrival order with a poison boot, clean). Cold boots C / X / X-light / C on
`white-whale:28ff1bc`, fresh tiers:
- **Identity:** X C1 = `2bb91304ddcd`; X fresh C3 = `6f0b8546ab3a` = solo per client 12/12 (new solo references
  `--solo-client 1` `0be79b2cd3c5`, `--solo-client 2` `0869ebd52269`); the controls' fresh C3 = `8fc8cd67219c` twice,
  11/12 task hashes off solo. Fresh prompts during a 6-client wave: X = solo 12/12, C 11/12 (both boots). r82
  digests (prime, C6 18/18, C1 3/3, 25k 2/2, needle 2/2), the decoders' 36 hashes and `agent_tail.sh` identical in all
  arms.
- **Speed:** fresh prompts arriving during a 6-client decode wave: Σ TTFT 12.97 s vs 15.81 / 16.13 (−18 %; 8k
  1.00/1.00 vs 1.31–1.42 s, 12k 1.68/1.97 vs 2.20–2.43 s); the decoders' rate while a prompt prefills is not lower
  (they stall either way; the step runs the chunk first), reference decode 779.0 vs 769.5 / 786.1 tok/s. Planning
  TTFT of requests computing > 2k rows: C3 1.88 vs 2.30 s mean, C2 1.74 vs 2.39 / 2.37 s; per-client decode flat
  (C2 135.9/134.2 vs 134.3/134.6 and 135.5/135.8). Guards flat: C1 404k 18.68/18.67 vs 18.70–18.74 ms, C6 forward
  37.39/37.58 vs 37.23–37.77 ms, 25k 749.2/751.4 vs 749.3–751.3 tok/s, prime 186.9 vs 188.1 / 187.9 s.
- Xid 519 → 519, no fatal lines. Production: `WW_HEAD_PARALLEL_MIXED=1` in `production.env`, `tp2-prefill.yml` and the
  model-cli template; container `white-whale` restarted, healthy, LiteLLM `pong`.

[Report](reports/head-parallel-mixed-20261211.md) · [Raw](results/agents/head-parallel-mixed-20261211/)

**Think-style rollout, `WW_THINK_STYLE=terse` in production (2026-12-10 PST).** User decision
2026-12-10: engine default `none`, this installation `terse` (compose.yml, `tp2-prefill.yml`, `production.env`, the
model-cli template `${WW_THINK_STYLE:-terse}`). `feature/think-style` (`4c34435d`) merged into main as `e7f7602f`
beside `WW_HEAD_PARALLEL_MIXED=1` (conflicts: CONFIGURATION.md regenerated, profile both lines); cargo
`--features recipe-prefill,flashinfer-prefill` 585 + 14 passed, Python 265 OK (5 skipped), link / name / notes /
env-rename / configuration / override checks clean. Image `white-whale:e7f7602` (`sha256:02d7fa6ed520`, = `latest`,
rollback `white-whale:28ff1bc`); container env `WW_THINK_STYLE=terse`, `WW_HEAD_PARALLEL_MIXED=1`,
`WW_SPEC_SAMPLING=1`, `WW_PREFIX_GRID=1`, `WW_TP2_ASYNC_PEER=0`.
- **Per-route smoke through LiteLLM** (`/metrics` `requests[].think_style` of the request itself, matched by new id
  and `generated_tokens`; every answer thought and contained the requested function):

  | Route (client) | Opt-out sent | default / opt-out |
  |---|---|---|
  | `anthropic/` (`/v1/messages`) | `thinking.style: "none"` | `terse` / `none` |
  | `anthropic/` (`/v1/chat/completions`) | top-level `think_style: "none"` | `terse` / `none` |
  | `openai/` (Rust and exl3-named route) | top-level `think_style: "none"` | `terse` / `none` |
  | `deepseek/` (Rust and exl3-named route) | top-level `think_style: "none"` | `terse` / `none` |
  | Claude Code (`model-cli claude white-whale`, `-p`) | none possible | `terse` (`pong`) |
  | omp (`model-cli omp white-whale`, `-p`) | not sent | `terse` (`pong`) |

- **Speed sanity, planning set C1, T = 1, `--think-style terse`, production :8001, no other traffic during the runs
  (requests_started = the fixture's requests):** 163.2 and 176.9 tok/s, thinking tokens per task 19.4k and 23.7k,
  thinking share 0.93 / 0.89, wall per task 139 / 166 s, 8 / 10 length stops, tool errors 0. Session E's single terse
  sample (182.1 tok/s, 10.8k thinking tokens per task, share 0.62) is **not reproduced**: thinking is not shorter
  than session E's plain arms (22.8k). The env reached the engine (speculative log lines `think_style=terse`), and the
  fixture prepends the same text itself (no double injection), so these runs do not depend on the server flag: the
  gap is T = 1 sampling spread on four tasks (`plan-configurator-state` alone: 24.6k vs 30.8k between the two runs), not the rollout. Not reverted (user
  decision stands); a paired plain/terse sample set would be needed to restate session E's gain (done: "Think-style verification", below: not reproducible).
- Xid 519 → 519, no fatal or error lines; production healthy at the end.

**Think-style verification: session E's terse gain is a single-draw artefact (2026-12-10 PST).** Paired runs on
production (`white-whale:e7f7602`, `WW_THINK_STYLE=terse` server default, no restart), planning set C1, T = 1,
`app_build.py --think-style none|terse` (both name the style in the request; P sends `"none"`, T prepends the text
itself), order P T P T, no other traffic (`requests_started` delta = the fixture's requests in every run), Xid 519 →
519.
- **Prompt parity:** session E's `think_style_text` = `tools/think_styles/terse.txt` byte for byte; `app_build.py`
  since `aa5341da` changed only the explicit `think_style` request field and `--solo-client`; SYSTEM, tasks and
  history unchanged. No double injection, measured with `max_tokens: 1` on `/v1/chat/completions` (planning SYSTEM):
  plain + `"none"` 231 prompt tokens; plain + server default, client text + server default, client text + `"terse"`,
  plain + `"terse"` all 302 (instruction = 71 tokens, added once).
- **Seeded T = 1 is near-deterministic at C1:** T1 (`--seed-base 20261210`, session E's) reproduced session E's
  S-terse exactly (hash `252531322278`, 10,844 thinking tokens per task); P1 at the same seed matched session E's U1 on
  3 of 4 tasks (U1/U2/U3 were one draw: one hash). The rollout sanity runs sent no seed. A seed base is therefore one
  draw per arm, so the second pair uses seed base 1000.

  | Run | seed base | tok/s | wall / task s | thinking tokens / task | output tokens | thinking share | length stops | hash |
  |---|---:|---:|---:|---:|---:|---:|---:|---|
  | P1 none | 20261210 | 167.3 | 134.4 | 20,387 | 83,195 | 0.98 | 9 | `2390f4f737bd` |
  | T1 terse | 20261210 | 189.7 | 111.3 | 10,844 | 70,457 | 0.62 | 4 | `252531322278` |
  | P2 none | 1000 | 160.5 | 92.4 | 12,042 | 50,442 | 0.95 | 5 | `8f6f0ba9af67` |
  | T2 terse | 1000 | 166.1 | 123.1 | 18,092 | 74,027 | 0.98 | 8 | `1e71a0996e5e` |

  Thinking tokens per task, P / T: seed 20261210 configurator 24,576 / 12,797, fastapi 17,727 / 712, rust-async
  16,895 / 16,800, dashboard 22,351 / 13,069; seed 1000 configurator 9,950 / 17,817, fastapi 9,273 / 11,461,
  rust-async 10,834 / 16,872, dashboard 18,111 / 26,218. T lower in 4 of 8 pairs (one by 95 tokens), higher in 4;
  mean difference −1.7k per task with a pair SD of 9.7k (t ≈ −0.5); the plain arm alone spans 12.0k–20.4k between
  seed bases. All terse samples so far: 10.8k (seed 20261210), 18.1k (seed 1000), 19.4k / 23.7k (rollout, unseeded);
  plain: 20.4k, 12.0k (22.8k in session E). The format did not move either: bullet / heading lines are 0.19–0.24 of
  the new reasoning lines in all four runs.
- **Verdict (b): not reproducible.** Thinking tokens, thinking share and tok/s are equal within draw-to-draw noise;
  the tok/s gain follows the thinking share (T1's 0.62), and T2 shows the opposite draw. Session E's −52 % thinking
  tokens and +12–14 % tok/s came from one seeded draw. Session E's quality rows (GSM8K −1, HumanEval +1.9) are single
  runs too. Production and defaults unchanged (`terse` stays the user's decision); README / BENCHMARKS / API.md /
  CONFIGURATION / session E now state only the paired result.
- 2026-12-11 user decision: WW_THINK_STYLE=none everywhere.

[Raw](results/agents/think-style-verify-20261210/)

**Session G: shared-prefix dedup `WW_PREFIX_SHARE=1` promoted (2026-12-10 PST / 2026-12-11).** `perf/shared-prefix-dedup`
(`6e3ea829`) merged into main as `c3a6c8e5` beside `WW_HEAD_PARALLEL_MIXED=1` and the think-style flag (conflicts:
CONFIGURATION.md regenerated, `gen_override.py` EXTRA union, profile kept all lines, `scheduler.rs` think-style tag +
`share_restored`, ledger open items); the same commit sets `WW_THINK_STYLE=none` everywhere (user decision). cargo
`--features recipe-prefill,flashinfer-prefill` 603 + 14 passed, Python 265 OK (5 skipped), link / name / notes /
configuration / env-rename checks clean. Image `white-whale:79e7cbe` (`sha256:66baac80cce0`). Seven cold boots
(L1 S1 S2 L2, AS AL, guard-S), driver `benchmarks/harness/prefix_share.sh`.
- **Identity:** L1 = L2 14/14 (deterministic control with head-parallel mixed); S1, S2 = L1 14/14; app fixture C3
  145/145 requests; r82 digests with share on: prime, first C6 wave, 25k prime (share fired), C6 18/18, C1 3/3, 25k
  2/2, needle 2/2.
- **Six cold 25.6k edits, wave 0:** slowest first token 12.33 / 12.40 (L) → **3.47 / 3.42 s** (S); wave total 23.2 →
  14.2 s; whole-wave 387 → 632 tok/s; rows computed 153,900 → 31,020. Counters exactly as designed: leaders 1,
  followers 5, restores 5, chunks_shared 10, rows_saved 122,880, fallbacks 0.
- **Flat:** wave 1 (747–751 tok/s), C1 (429–431 / 476–478 tok/s), app C3 313.2 vs 315.1 tok/s (followers 0), planning
  C3 T = 1 239.4 vs 240.1 tok/s (sampled text differs between boots at C3, share inactive on both), guards against the
  head-parallel controls (prime 187.5 s, C6 step 42.55 ms, C1 18.71 ms, 25k 748.4 tok/s).
- **Shared 404k fan-out** (`six_streams.py --shared`, held guard engine): TTFT 36.6 s for all six (cold prime 180.9 s),
  457,920 rows computed, rows_saved 1,966,080, RAM tier 6.33 of 6.44 GB, fallbacks / dropped / pinned 0. Not
  exercised: `dropped` (the extent was the leader's own last-chunk checkpoint in every fixture).
- Xid 519 → 519, no fatal lines. Promoted per the net-benefit rule: `production.env`, `tp2-prefill.yml`
  (`${WW_PREFIX_SHARE:-1}`), model-cli template (`~/llm` `0f90c87`); production `model-cli switch white-whale` on
  `79e7cbe`, LiteLLM smoke ok.

[Report](reports/session-g-20261211.md) · [Raw](results/agents/session-g-20261211/)

**vLLM reference on the app fixture, planning and default sets (2026-12-10 13:32–14:30 PST).** One boot of the vLLM
recipe (model-cli's `dsv41-flash-exl3.yml`, image `sha256:3689a42b8a15`, released DSpark head k = 5, probabilistic
draft sampling, fresh LMCache disk dir), new driver `benchmarks/harness/vllm_reference.sh`, `app_build.py
--chat-template-kwargs '{"thinking": true, "reasoning_effort": "high"}'` (new option). Harness `ec2b8732`.
- **C1 tok/s, vLLM against White Whale:** planning T = 0 203.5 / 197.2; T = 1 188.2 / 160.7 (seed 1000) and 187.7 /
  167.3 (seed 20261210); default T = 0 238.5 / 217.8, T = 1 220.3 / 218.2. Planning C3 T = 1: aggregate 305.5 /
  239.4–240.1, per client 113–116 / 88–94 (61 % / 57 % of C1). Six cold 25.6k edits: slowest first token 3.12 /
  3.4 s.
- **Drafter against drafter:** vLLM accepts 2.51 (T = 0) and 2.17–2.19 (T = 1) of 5 on planning, per position 0.79 /
  0.56 / 0.39 / 0.26 / 0.18 at T = 1; White Whale's code head 2.23 of 3.25 and 1.70–1.82 of 2.79–2.92 per learned
  round. Cut at White Whale's proposal length, vLLM's curve gives ~1.7: equal per proposed position. vLLM's step is
  16.9–17.4 ms for 6 rows; White Whale's solo step 16.6–17.6 ms for ~4 rows, ~0.9 ms per extra row (B2 trace boot).
- **Reading:** the planning gap is chain length at equal step time (verify cost per row), not drafter quality.
  Estimated (not measured) break-even of a fixed 5-draft solo chain (`WW_CONFIDENCE_POLICY_SOLO=cap:5`) at T = 1:
  ~1.1 ms per extra row; screen with `confidence_replay.py` on the B2 trace first.
- Xid 519 → 519; production restored by the driver's EXIT trap (`white-whale:79e7cbe`, five flags, LiteLLM `pong`).

[Report](reports/vllm-planning-reference-20261211.md) · [Raw](results/agents/vllm-planning-20261211/)

**Session H: verify-row cost, fixed solo chain `cap:5` rejected (2026-12-10 14:39–17:45 PST).** Plan
[verify-row-cost-bracket.md](harness/plans/verify-row-cost-bracket.md), driver `benchmarks/harness/verify_rows.sh` (new,
cold boots: `WW_CONFIDENCE_POLICY_SOLO` is boot-only), image `white-whale:79e7cbe` = production, harness `ed5dbece`.
- **Row cost (greedy planning C1, identical text, tracing off):** fixed chains `cap:2/3/5/7` give 3.15 / 4.17 / 6.17 /
  8.14 rows per step at 15.47 / 16.97 / 18.40 / 20.31 ms: **0.93 ms per verified row** (forward p50 0.89, step −
  forward 0.07 per row). At T = 1 (P → `cap:5`): 1.00 / 1.02 ms. B2's ~0.9 ms upper bound was right.
- **Attribution (nsys `cap:2` vs `cap:7`):** +3.86 ms for +4.97 rows: expert GEMV +2.64 ms (68 %), dense `mx_project`
  +0.37, TP hop push +0.29, other MoE +0.10, attention +0.07, drafter/head 0; `hop_poll` spin +1.38 overlaps.
- **T = 1 bracket (P vs `cap:5`):** planning C1 160.9 → 153.3 (−4.7 %, seed 1000), 162.7 → 155.2 (−4.6 %, seed
  20261210); default C1 220.3 → 180.7 (−18.0 %); planning C3 aggregate 243.6 → 248.3 (+1.9 %, sampled text differs,
  inside the band). `cap:5` accepts 1.94–1.99 of 5 per learned round at T = 1 (vLLM 2.17–2.19), +0.09 per extra
  row: break-even **0.58–0.59 ms per row**. `cap:4` not run (each fixed row past the gate costs ~6 % of the step for
  ~3 % more tokens). At T = 0 every fixed chain loses to the gate (−5.6 to −18 %); P greedy 196.2 tok/s.
- **Identity:** greedy planning `2bb91304ddcd` in all seven greedy passes (2–7 drafts per round); guard-K5: r82
  digests (prime, C6 18/18, C1 3/3, 25k 2/2, needle 2/2). Guards: C1 404k 17.63 ms at 5.02 tokens/step (−14 % tok/s
  against 18.67–18.78 ms at 6.19), C6 forward 37.21 ms, 25k 747.4 tok/s, prime 187.4 s (flat).
- **Defect found and fixed in the new driver:** the first P boot inherited the previous arm's exported
  `WW_CONFIDENCE_POLICY_SOLO=cap:2` (kept as a second `cap:2` sample: 15.40 vs 15.53 ms); the driver now unsets arm
  variables and checks the policy boot line.
- Xid 519 → 519, no fatal lines; production restored by each run's EXIT trap (`79e7cbe`, five flags, policy
  unchanged, LiteLLM `pong`). Next target: the expert pass at 4–8 verify rows (a row must get ~40 % cheaper for a
  5-draft solo chain to pay with this head).

[Report](reports/session-h-20261211.md) · [Raw](results/agents/session-h-20261211/)

**Session I: equal-depth acceptance, released vs code head at k = 5 (2026-12-10 18:10–19:51 PST).** Plan
[verify-row-kernel-bracket.md](harness/plans/verify-row-kernel-bracket.md) Part A, two held boots of `white-whale:79e7cbe`
(`warm_bracket.sh C`, `PRIME=cold PHASES=needle HOLD=1`, both `WW_CONFIDENCE_POLICY_SOLO=cap:5`), engine main `71358382`.
- **R5** (`WW_DRAFTER=released WW_SPEC_K=5 WW_SPEC_K_SOLO=0`, vLLM's configuration): accepted per learned round T = 0
  half A 2.505 (vLLM same tasks 2.655), T = 1 halves A + B 1.993 / 2.060 (seeds 1000 / 20261210; vLLM 2.177 / 2.180).
- **C5** (code head, `WW_SPEC_K_SOLO=5`): 2.447 / 1.926 / 2.001 = session H K5 (width 9 cut to 5: 2.446 / 1.936 /
  1.992): width costs nothing. Head: R5 − C5 = +0.06 at T = 0 and both seeds.
- **Decision table:** R5 ≤ 2.05 at T = 1 (1.993 / 2.060, mean 2.03) selects an engine-side drafting / verification
  difference at equal settings; next: a CPU diff of drafter q rows (Markov bias) against vLLM's DSpark drafter on a
  fixed prefix. C5 ≥ K5 + 0.08 not met; R5 ≥ 2.12 not met (vLLM slope boots not run).
- **`WW_SPEC_SAMPLING_DRAFT_TEMP` 0.7** (runtime flip, same boots): R5 +0.072 / −0.013 per round, +6.8 % / +0.8 %
  tok/s; C5 +0.107 / +0.003, +4.6 % / −2.2 %. Fails the promotion condition on seed 20261210 on both: closed, flag
  stays unset. T = 1 text differs per arm (half-set acceptance swings ±0.19 with the text alone).
- **Speed at `cap:5`** (6 rows): step 18.9–19.7 ms, 149–163 tok/s, against the production gate's 161–163 (session H P).
- **Identity:** greedy half A `bd69ad3e1899` / `2c10e19dcca4` on both boots = production; prime hashes ok, needle 2/2.
  Plan fix: the flip body is `{"set": {...}}`.
- Xid 519 → 519, no fatal lines, no cores; production restored by each EXIT trap (`79e7cbe`, five flags, policy
  unchanged, LiteLLM `pong`); scratch tiers deleted.

[Report](reports/session-i-20261211.md) · [Raw](results/agents/session-i-20261211/)

**Session J: turn-boundary tail steps (`WW_PREFIX_TURN_STEPS`) bracket (2026-12-10 20:11–23:02 PST).** Plan
[turn-ttft-bracket.md](harness/plans/turn-ttft-bracket.md) with the [review](../docs/notes/turn-steps-2026-12-11-review.md)'s
additions, image `white-whale:a56ac98` (main `a56ac982`), 20 cold boots (`turn_ttft.sh`, one step per invocation).
- **Identity:**
  - Flag off = planning `2bb91304ddcd`, and the L guards keep every r82 digest: prime 187.2 s, C1 18.66 ms, C6
    42.46 / 37.19 ms, 25k 752.0 tok/s, all within ±0.5 % of session G.
  - Restored = cold, 4/4 picks: same sha and decode steps; seeded T = 1 `e9379ff524e1` on both. B-pair = B 25/25.
  - Runtime flip 0 → 1: 409 while a request streams; idle, it equals the B boot (2/2).
- **Quality co-gate:** multi-turn GSM8K (`quality_multiturn.py`, 7 clips per cold prompt), 169 = 169 correct,
  191/200 identical texts.
- **TTFT:**
  - `tool` mean 1.244 → 0.590 s (seed 20261210) and 0.937 → 0.438 s (seed 1000); medians 0.35 s; recomputed rows
    10,164 / 8,781 → 497 / 508; turn restores 100 % of eligible.
  - `user` turns unchanged (~12k-row tails).
  - Paired chain B − L: −0.278 s (half a), −0.341 s (half b).
- **Kill rule fails on three counts:**
  - the paired gain on half a is below 0.3 s;
  - tool prefill sits on the ~0.34 s step floor, not the 0.217 s branch;
  - K − KL is +0.52 s on one pick (+0.25–0.26 s on the others), and a 7-clip cold prompt costs +1.83 s solo.

  Rejected; B5, C3 / solo, B guards and the default set were cut.
- **Floor:** a 128–1,000-row step takes ~280–295 ms, MoE ~230–240 ms, with ~1,300–1,400 cold-expert reads from pinned
  host memory and uploads / mallocs ≈ 0. This is the next TTFT lever.
- **Runtime-flag identity checks** (boot R at non-production values, then one flip to production): planning hash and
  decode steps = a cold production boot (5,973 / 6,728). Still pending: head-parallel and share on/off.
- **Idle arm:** replay admitted at a clip 2× (`idle_restores_turn` 2); no request restored at a replay's `last`, so
  gate 6 is partial.
- **Harness fixes:**
  - GPU-lock race after a release: a B boot and a guard were refused; `wait_gpu_lock` added;
  - a guard with a non-zero exit now fails the step;
  - gate 2c compares decode steps;
  - new `manyclip` pick and `quality_multiturn.py`;
  - `end` deletes the guard tiers.
- **Production:** rolled to `white-whale:a56ac98` with the flag off. Same settings and same keys (prefix tier still
  valid); rollback `white-whale:79e7cbe`. LiteLLM `pong`.
- Xid 519 → 519, no fatal lines, no cores; scratch tiers deleted.

[Report](reports/session-j-20261211.md) · [Raw](results/agents/session-j-20261211/)

**Session K: drafter teacher-forced probe (K1) and C3 runtime bracket (K2) (2026-12-11 01:19–03:03 PST).** Plans
[drafter-diff-probe.md](harness/plans/drafter-diff-probe.md) and [c3-runtime-bracket.md](harness/plans/c3-runtime-bracket.md),
image `white-whale:a56ac98` (production), main `c494ec47`.
- **K1, forced replay** (White Whale: released head, k = 5, `cap:5`, lookup off at runtime, trace; vLLM: recipe image
  as served + `force_tokens.py`, 11 requests, 43.4k forced tokens):
  - White Whale's greedy half A = production hashes (`bd69ad3e1899` / `2c10e19dcca4`).
  - vLLM forced to those ids accepts **2.6179** per round against White Whale's **2.6166** on the 4 fully gated
    requests (9,056 rounds) and 2.5472 against 2.5467 on all 11 (prompt and length equal 11/11, digest 4/11).
  - Per position (all 11): 0.811 0.621 0.478 0.363 0.275 against vLLM 0.814 0.622 0.474 0.362 0.275.
  - **No engine-side drafting difference:** session I's gap was the text. V2 and step Q not run (bar 0.08). Lookup
    off lifts the learned average 2.505 → 2.547 on the same text.
  - Tooling fixes: `replay.py` pairs rows with the task's last assistant turns (the 40k history has its own) and
    saves vLLM's outputs on a digest failure; the W boot runs without the `C` arm.
- **K2, C3 H1 greedy, one held boot:**
  - Gates 1–2: P1 = solo hashes, every gate arm = P1.
  - Per client: C-1 113.5, C-2 110.7, C-3 113.0 (spread 2.5 %); G4-2 113.0 (+2.1 % / 0.0 % against its neighbours).
    **G4 rejected** (gate 3); Part B skipped. G4-1 was discarded, see the OOM item below.
  - **D5 (`cap:5` on the multi side): 32.81 ms at ~17.8 rows**, inside the model (32.7–33.2 at 18), +5.1 ms over
    vLLM (27.75). Row slope **0.94 ms** (G4 cross-check 0.95), = the solo row (0.93, session H). The multi gate stays;
    the C3 work is the row cost.
- **Part C (turn steps at C3, informational):**
  - Overlap 6.8 → 4.4 % and 8.5 → 6.5 %; computed rows per request 12.2k → 9.5k and 6.3k → 3.1k.
  - Per client +5.8 % (weak pair) and −0.5 % (clean pair). Gate 7 fails: no C3 gain.
  - Turn steps change greedy text at C3: a clip changes a cold prompt's chunking (client 1: 1,088 + 1,984 rows
    instead of 3,072), and turn-clip restores move the restore point.
- **Runtime-flag identity, head-parallel / share:**
  - `flip S:WW_HEAD_PARALLEL_PREFILL=0,WW_HEAD_PARALLEL_MIXED=0,WW_PREFIX_SHARE=0` took effect: 0 head-parallel
    layers on 14/14 chunks over 128 rows.
  - The reset back to production (T1) runs 20 head-parallel layers again, and every T1 request whose prompt path
    equals P1's has P1's sha (5/5, four of them 8,192-token outputs).
  - Not covered: share (inert on this fixture) and the r82 digests.
- **G4-1 memory episode:** forward 26.6 → 86.6 → 162.1 ms over ~1 min, meminfo-cache underestimates up to 2.5 GiB on
  device 1, then 7 `expert-slot` OOMs on device 1 (grouped DSpark proposal retried separately) and one request failed
  (`class=out_of_memory`). The engine recovered; no Xid, no fatal line, no foreign GPU process; not seen in the 8 later
  runs.
- **Production:** unchanged; restored after each session, LiteLLM `pong`. Xid 519 → 519, no cores; scratch tiers
  deleted.

[Report](reports/session-k-20261211.md) · [Raw](results/agents/session-k-20261211/)

**Session L: resident-first cold experts promoted, turn steps re-bracketed and promoted (2026-12-11 03:35–06:07 PST).**
Plan [turn-ttft-round2.md](harness/plans/turn-ttft-round2.md) phase 1 with the
[review](../docs/notes/cold-resident-first-2026-12-11-review.md)'s corrections, image `white-whale:a4421c3`
(`perf/prefill-round3` `a4421c33`), 16 boots (`turn_ttft.sh` + a session queue).
- **Identity (rank 1 bit-exact):**
  - GPU test `cold_resident_first_matches_ring`: 0 differing elements in 8 configurations (layers 3 / 20, 512 / 128
    rows, expert parallel off / on).
  - Fresh-boot gate 1: LA g1 = Lp g1 = `bd69ad3e1899` / `f2c88bd52bba`, decode 5,973 / 6,728; cold total 226 + 1,705
    = 1,931 = Lp's ring reads.
  - Chains: LA = Lp, BA = Bp = session J B-pair, 25/25 each; seed 1000 BA = session J B 35/35.
  - BA g1 / g2 = session J B (turn-step planning digest `c72046787758`).
  - KA1–4 restored 0, sha and decode steps = B (13, 2,383, 11, 483).
  - LA guards: prime 187.1 s, coding prime 12/12, C1 18.67 ms, 6.19 tokens/step.
  - Runtime flip 409 while busy.
- **Floor:**
  - ρ (resident share of a narrow step's cold set) 0.86–0.87 on turn-step tails, 0.50 on L's narrow steps, 0.36–0.38
    on 8–12k chunks.
  - 128–1,024-row steps 266 → 123 ms median (MoE 214 → 73); L 392 → 265; wide chunks 1,056 → 909 ms.
  - Cold prime flat (186.7 s).
- **TTFT** (production Lp → BA):

  | Class | Seed 20261210 | Seed 1000 |
  |---|---|---|
  | `tool` median | 1.07 → 0.22 s | 1.01 → 0.24 s |
  | `user` median | 1.70 → 1.44 s | 1.28 → 0.58 s |
  | all mean | 1.18 → 0.74 s | 1.10 → 0.49 s |

- **Session criterion** (note §3; per-session paired Σ + Δcold, p_cold = 1): all rules pass on both halves for LA vs
  Lp, BA vs Lp, BA vs LA and BA vs Bp.

  | Comparison | Mean ΔS, half a / b | Note |
  |---|---|---|
  | BA vs Lp | −2.41 / −2.80 s (−32 / −39 %) | worst session −2.24 s |
  | BA vs Lp, seed 1000 | −5.21 / −5.17 s | – |
  | LA vs Lp | −0.88 / −0.98 s | – |
  | BA vs LA | −1.53 / −1.82 s | Δcold KA − KLA +0.31 s; 7-clip cold prompt +0.96 s (+1.81 s without rank 1) |

- **Quality co-gate:** multi-turn GSM8K on BA 169 / 200, 200/200 texts = session J B.
- **Turn steps change multi-turn texts by design:** 5 of 6 coding-prime texts differ, each prompt with
  `prefix turn clips=1`. The needle prime (no clip) is unchanged. The harness now pins `WW_PREFIX_TURN_STEPS=0`
  (`lib.sh` `HARNESS_PINS`), so `A1` / C1 / C6 / planning `2bb91304ddcd` stay the harness references.
- **Rank 2** (`WW_COLD_RING=96 WW_MOE_CACHE_GIB=82`) rejected: +322 LFU slots, tool / user Δ +0.005 / −0.016 s,
  narrow steps already ~0.87 resident.
- **Production:**
  - `white-whale:a4421c3` with both flags (profile, `production.env`, ~/llm template); `pong`.
  - Cached conversations restart cold once (turn-step key namespace).
  - Rollback: flags to 0, or `white-whale:a56ac98`.
- Xid 519 → 519, no fatal lines; private tiers deleted.

[Report](reports/session-l-20261211.md) · [Raw](results/agents/session-l-20261211/)

**Session M: turn-step guards, `tools/ww up` restore, O1 / O2 verify-row levers rejected (2026-12-11 06:20–08:40 PST).**
Plans [verify-row-kernel-bracket.md](harness/plans/verify-row-kernel-bracket.md) Parts B and C with the
[review](../docs/notes/expert-row-cost-2026-12-11-review.md)'s test order and gates; images `white-whale:a4421c3`
(production) and `white-whale:88e507d` (main `88e507d3`); 4 boots + GPU tests.
- **Turn-step guards** (`a4421c3`, production flags, turn steps on; flag-off receipts from session J):

  | Guard | Turn steps on | Receipt | Δ |
  |---|---|---|---:|
  | Prime | 186.5 s | 187.2 s | −0.4 % |
  | C1 404k | 18.73 ms | 18.66 ms | +0.4 % |
  | C6 404k step, per token | 1.833 ms | 1.840 ms | −0.3 % |
  | 25k | 750.8 tok/s | 752.0 tok/s | −0.2 % |

  C6 step / forward are +2.9 / +3.3 % at +4.8 % rows per step (5 of 6 texts differ). New references: `A1_TURN1`
  `330a1176 a11f7946 8d7f5dee 1ac08116 3081156e a1b8808e`. The prime, 25k and needle are the same as flag off.
- **`tools/ww up` (first live use):** healthy, same image / flags / port / prefix tier / network / GPUs. It also sets
  `WW_DEBUG_SYNC=0`, which on images before `2519efec` runs the per-layer deferred-MoE flush. Measured cost: none
  (`88e507d` vs `a4421c3` at step 1's settings, every guard ≤ 0.3 %). Production was still put back through model-cli
  for exact parity.
- **GPU tests:** all five bit-identical. O2 refill race: pass 1 = A, pass 2 = B; the negative control differs.
  Racecheck: 0 hazards.
- **O1 (`WW_EXPERT_FLAT`) rejected in Part B:** flat 11.04 / 11.48 µs per job, 8.66 / 9.79 µs fixed (bar 8.05 / 7;
  stock 9.47 / 9.60 per job), slower at every verify-row size (+11 to +20 %), identical outputs.
- **O2 rejected in Part C** (warm bracket, `88e507d`; X2 early, X3 late-one, X23 both):
  - C1 / C6 / 25k inside the control spread (1.29 / 1.16 / 0.54 %); X3 worse than both controls.
  - Fills per step equal; early copies / misses 0.93; one-launch late share 0.98.
  - Planning T = 1 on identical text, against the closing control: X23 −0.02 ms (seed 20261210), +0.13 ms (seed 1000,
    position 2), X2 −0.02 ms. Gate: −0.1 ms on both seeds.
  - Fixed-chain slope (`plan1`, `cap:2` / `cap:7`): control 0.884, X23 0.957 ms per row.
  - Mixed prefill + decode: 3,624 cooperative late passes beside cold prompts, decode within the C–C band, no fault.
  - Trap: the first T = 1 pass of a text runs 0.2–0.5 ms per step slower than later passes (LFU adapts). Compare an arm
    with the control that follows it.
- **Identity:** every arm and phase hash-identical to the references (`plan1` `bd69ad3e1899` in all 11 arms).
- **Production:** unchanged (`a4421c3`, session-L flags; `latest` unchanged), healthy, `pong`. Xid 519 → 519, no
  fatal lines; private tiers deleted.

[Report](reports/session-m-20261212.md) · [Raw](results/agents/session-m-20261212/)

**Session N: own-output replay `WW_IDLE_OWN_OUTPUT` on the GPU, live clients, phase 2 (b) (2026-12-11 09:05–12:22 PST).**
Plans [turn-ttft-round2.md phase 2](harness/plans/turn-ttft-round2.md#4-phase-2-separate-session-after-the-02-build)
with the [review](../docs/notes/own-output-2026-12-12-review.md)'s G-0, G-b1, G-b3 and first GPU check; option (a)
not run (review H1). Image `white-whale:c47ad99` (`sha256:b8f6ed589cf9`); first check and G-b1 on
`white-whale:owndbg-82bd8b1` (+ an `own-output check` log line, local branch `debug/own-output-divergence`).

- **G-0 (flags off):** prime 186.6 s = `PRIME_REF`, coding prime = `A1_TURN1`, C1 3/3 18.63 ms, planning digest
  `c72046787758` with all four per-task hashes = session L BA; `own_output` absent.
- **Identity of (b):** restored at a replay's end block = cold re-send (KE1: sha `f448429daaeb`, decode steps 599 =
  599); the cold plan contains the replay's step `39,616 + 8,192`. First-check g1 counters: 14 queued, 12 completed,
  4 exact restores (42,048 rows saved); replay steps 135–195 ms (≤ 896 rows) to 1,243 ms (12,288 rows).
- **G-b1, live clients through LiteLLM** (re-send exact / eligible / hits):

  | Client | Exact | Eligible | Hits |
  |---|---|---|---|
  | Claude Code | 9/10 | 4 | 4 (user 2/2, tool 2/2) |
  | omp, anthropic route | 11/12 | 7 | 7 (user 1/1, tool 6/6) |
  | omp, deepseek route | 9/12 | 4 | 4 (tool) |
  | Codex | 3/18 | 0 | 0 |

  - User turns after 3.4–4.0k-token answers: 126 / 190 ms.
  - Misses:
    - Claude Code drops a Bash call's leading `cd <cwd> &&`.
    - A new `omp -p` process lists its MCP tools in another order.
    - omp's deepseek route re-sends an empty reasoning as `" "`.
    - Codex never returns the reasoning.
  - Thinking without tools: nothing queued. Compact JSON: the expected miss did not occur (2/2 exact).
- **Phase 2, recorded chains (cost side):**
  - E's texts differ from session J's recording (3/13, 2/12, 9/19, 6/16 against W 13/13, 12/12, 19/19, 16/16), so no
    re-sent prompt carries E's output.
  - E loses: sessions +0.28 to +2.41 s (one −0.20 s), user mean 1.068 → 1.530 s.
  - Cause: arrivals wait for replay steps they cannot use (one recomputed the replay's 12,288-row step).
- **Phase 2, closed loop with a 2 s user think time (gain side,** fresh `Eud` / `Wud` boots, g1, g2, t1a, t1b**):**
  - User median 1.529 → 0.236 s (greedy) and 1.450 → 0.232 s (T 1).
  - Every session −0.52 to −4.71 s; mean ΔS per half −2.04 / −2.73 / −3.19 / −2.05 s: the session criterion passes.
  - Without the think time (fixture gap ~3 ms): user median 1.15 s.
- **Other gates:**
  - Multi-turn GSM8K 169 = 169.
  - Chained GSM8K 190 = 190, no flips.
  - def2a other-client C2 p95 2.008 → 1.981 s. The Es run is invalid: the same workload repeated on one boot.
  - G-b3 (six sessions at a 100k history): 23 replays queued, 3 started, 20 dropped; disk writes +46 %.
  - Guards not run.
- **Verdict: not promoted.**
  - It gains where clients re-send exactly and the user takes seconds.
  - It loses for clients that do not re-send exactly, or that come back at once.
  - Next: queue replays only after a confirmed match per conversation, never hold an arrival for a replay it cannot
    use, and render the `" "` reasoning as empty.
- **Production:** unchanged (`a4421c3`, session-L flags; `latest` re-tagged back after the build), restored by
  `tools/ww up` and verified against session M's field list (image, flags, port, mounts, GPUs; `WW_DEBUG_SYNC=0` as
  recorded there); LiteLLM `pong`. Xid 519 → 519, no fatal lines; private tiers deleted.

[Report](reports/session-n-20261212.md) · [Raw](results/agents/session-n-20261212/)

**Session O: the production T = 1 step traced, lookup runtime arms (2026-12-11 12:30–14:57 PST).**
Plan [planning-gap-round.md](harness/plans/planning-gap-round.md) steps 1–2 on `white-whale:a4421c3` (production
image, no build); harness pins `WW_PREFIX_TURN_STEPS=0`, `WW_THINK_STYLE=none`.

- **Step 1 (one nsys boot, `trace.sh`):** `plan1` prime `bd69ad3e1899`, then 5 s captures 120 s into solo planning
  at T = 1 seed 1000 (NT, 270 steps, 18.84 ms traced, 3.44 rows) and greedy (NG, 283 steps, 17.87 ms, 3.49 rows).
  - T = 1 − greedy at equal rows: **+0.90 ms** traced (`tail_head` +0.637, drafter window +0.098, `res_wait` +0.083).
  - **`spec_verify_rows` 0.617 ms** per step (ledger: 20–40 µs). Markov sampling 0.048 ms of kernels at 2.39
    positions (+0.086 ms on the path with the id read-back); logits gather 0.019 ms.
  - Held: host lead < 10 µs 70.8 % (NG 73.1 %), `free` −1.31 ms, `freeSRP` −2.13 (NG −1.87; model 1.75), GPU chain
    10.9 ms, drafter window 1.75–1.85 ms, 3,552–3,570 launches per step, flag waits 0.82 ms on the path.
  - Graph scenarios on NT: `A` −0.56 to −0.63, `AB` −0.60 to −0.90, `SABTP` −1.62 to −1.89 ms (ledger −0.31 to
    −0.38, −0.32 to −0.60, −1.51).
- **Step 2 (held engine, runtime flips; `plan1` greedy `bd69ad3e1899` in every arm):**

| Arm | Planning T = 1 s1000 (vs opening / closing C) | s20261210 | Code T = 1 s20261210 | Verdict |
|---|---|---|---|---|
| L0 (`WW_PROMPT_LOOKUP=0,WW_OUTPUT_LOOKUP=0`) | +3.37 / +1.66 % | +2.07 / +2.20 % | −0.34 / −3.39 % | Not promoted (code not flat); content scope only |
| LO (`WW_OUTPUT_LOOKUP=0`) | +1.55 / −0.13 % | +0.71 / +0.84 % | +2.57 / −0.57 % | Closed: neutral |
| LA (`WW_ADAPTIVE_LOOKUP=0`) | −13.3 / −14.7 % | −13.9 / −13.8 % | not run | Closed: the adaptive rule is load-bearing |

  - Control spreads: planning +1.7 / −0.1 %, code +3.1 % (identical text; first pass of a new text on the boot).
  - The L0 planning gain is tokens per step on different sampled text (learned accepted per round 1.81 vs 1.74,
    1.93 vs 1.80); its step is not faster.
- Production: `tools/ww up` after each step, verified (image, seven flags, lookup flags, port, mounts, GPUs);
  LiteLLM `pong`. Xid 519 → 519, no fatal lines.

[Report](reports/session-o-20261212.md) · [Raw](results/agents/session-o-20261212/)

**Session P: own-output replay round 3 (`WW_IDLE_OWN_OUTPUT`) phase 3 bracket (2026-12-11 15:10–19:10 PST).**
Plan [turn-ttft-round2.md §6 + §6.1](harness/plans/turn-ttft-round2.md#61-session-p-amendments-2026-12-12-before-gpu-time)
with the [round 3 review](../docs/notes/own-output-r3-2026-12-12-review.md)'s M3 / M4 changes, on
`white-whale:70dfce5` (`perf/prefill-round3` = origin/main `70dfce51`); `ww-top` crate tests 35/35.

- **G-0 (flags off):** prime 187.6 s, coding `A1_TURN1`, C1 3/3 18.72 ms, planning `c72046787758`.
- **First check:** E boot line ok, `first` false; `ud1` E vs W user median 1.547 → 1.181 s; KE1 restored = cold
  (`f448429daaeb`, 599 = 599 decode steps); `ud1 RESEND=drop-reasoning` on E: 0 replays, 0 waits.
- **Bracket (W / E / EF, closed loop, 2 s think time unless stated):**

| Run | W user median s | E user median s | E ΔS per session s |
|---|---|---|---|
| greedy H1 / H2 | 1.547 / 1.542 | 1.181 / 1.194 | +0.39, −2.57 / +0.02, −3.49 |
| T 1 s20261210 H1 / H2 | 1.408 / 1.504 | 0.237 / 0.699 | −0.73, −4.13 / −1.53, −1.11 |
| T 1 s1000 H1 / H2 | 0.567 / 0.666 | 1.017 / 0.747 | −1.12, −0.45 / −1.77, +1.08 |
| no think time, T 1 s777 H1 / H2 | 1.515 / 1.127 | 0.678 / 1.221 | −1.36, −1.58 / +0.09, −0.56 |

  - EF (`FIRST=1`) = E within ±3.2 %: unproven long-step replays are skipped (`step_rows`).
  - Codex-like (`udx1` / `udx2`): 0 replays, 0 waits, ΔS −0.03 to +0.06 s (EF +0.03 to +0.06).
  - Mixed `--clients 2` (exact + drop-reasoning): drop-reasoning client 0 waits on E and EF, user mean +1.6 % /
    −2.9 % against W, sessions lower.
  - Six sessions at 100k: wall 254.9 → 257.8 s, user median 3.76 → 1.57 s, replays 1 started (skipped `unproven` 6,
    `busy` 11), disk writes 8.6 → 12.6 GB.
  - Waits on planning runs: 220–292 ms bounded; 496–971 ms without think time (one a new task's first request
    behind the previous task's long-step replay).
- **Identity / guards:** GSM8K 169 / 190 (= W); guard E C1 18.71 ms (+0.2 %), C6 43.68 / 38.38 ms (+2.9 / +3.2 %
  against session J L), hashes 3/3, 18/18.
- **Verdict:** `WW_IDLE_OWN_OUTPUT` not promoted (speed gate: exact-client user median ≤ 0.30 s on 1 of 8 runs);
  `FIRST=1` not promoted. Production rolled onto `white-whale:70dfce5` with the flag off (`latest` moved;
  `tools/ww up`, LiteLLM `pong`; image, seven flags, port, mounts, GPUs verified; prefix tier kept, flag-off prompt
  path bit-identical); rollback `white-whale:a4421c3`. Xid 519 → 519, no fatal lines.

[Report](reports/session-p-20261212.md) · [Raw](results/agents/session-p-20261212/)

**Session Q: split verification, decode-graph upper bound, expert balance (2026-12-11 19:23 – 2026-12-12 02:00 PST).**
Plans [planning-gap-round.md step 3](harness/plans/planning-gap-round.md), [decode-graph-50k.md](harness/plans/decode-graph-50k.md),
[expert-balance.md](harness/plans/expert-balance.md) with their reviews, on `white-whale:cc596d8`
(`perf/prefill-round3` = origin/main `cc596d86`).

- **G-0 (flags off):** prime `PRIME_REF`, coding `A1_TURN1`, planning `c72046787758`; image guard against `70dfce5`
  (two boots, same phases): C1 18.73 → 18.79 ms, C6 forward 38.38 → 38.41 ms, 25k 748 → 748 tok/s.
- **Split verification:** kernel test 0 / 1,120 rows, device-feed kernels, checkpoint test under `production.env`: pass.
  Planning C1 T = 1 on identical text (one held boot, turn steps on):

| Arm | Seed 1000 (half A) | Seed 1000 (A + B) | Seed 20261210 (A + B) |
|---|---|---|---|
| `WW_SPEC_VERIFY_SPLIT` 16 / 32 / 64 | −0.28 / −0.33 / −0.36 ms | | |
| 64 | | −0.40 / −0.32 ms, +2.47 / +1.99 % | −0.39 / −0.36 ms, +2.32 / +2.13 % |
| 64 + `WW_SPEC_SAMPLING_DEVICE=1` | | −0.042 ms over 64 | −0.020 ms over 64 |

  - Greedy guards flat (C1 404k, C6, 25k, `plan1`, needle; all hashes equal).
  - **Promoted `WW_SPEC_VERIFY_SPLIT=64`**; the device feed not (bar −0.03 ms at both seeds).
- **Decode graphs (`WW_DECODE_GRAPH=2` boot, runtime E/C arms):** bit-identical (identity test passes once its first
  pass is discarded; every bracket hash equal) but slower: +1.49 / +1.54 ms per planning T = 1 step (seed 1000),
  +1.55 ms on `plan1`, C1 404k +1.2 to +1.8 ms, C6 forward +1.6 to +2.7 ms. **Killed** (> −0.15 ms); L2 not built.
- **Expert balance (1 GiB plan, 160 replicas):** identity passes (synthetic plan, event and fused collect, two
  concurrent sessions); route share 0.172, job share 0.111 greedy / 0.131 T = 1. Planning C1 T = 1 seed 1000: B −0.130
  / +0.025 ms, B2 (bias 0) −0.138 / −0.079 ms against the neighbouring controls (control drift 0.21 ms). **Not
  promoted** (gate −0.15 ms at both seeds missed at seed 1000); C3 no verdict (spread 8.6 %); the no-plan control is
  confounded by phase layout.
- **Test fix:** `cuda_e2e_decode_graph_identity` and `cuda_expert_balance_identity` compared every arm with the cold
  first request after `Model::open`, which differs by itself under production flags; both now discard one pass
  first (`src/model.rs`), and `tools/test_gpu.sh` documents `production.env` for them (chunk 2,048 needs
  `WW_TP2_PREFILL=1`).
- Production rolled onto `white-whale:cc596d8` with `WW_SPEC_VERIFY_SPLIT=64` (`latest` moved; profile,
  `production.env`, rotation template; `tools/ww up`, LiteLLM `pong`; image, flags, port, mounts, GPUs verified; prefix
  tier kept); rollback `white-whale:70dfce5` or the flag unset at runtime. Xid 519 → 519, no fatal lines.

[Report](reports/session-q-20261212.md) · [Raw](results/agents/session-q-20261212/)

**Session R: own-output round 4, PDL on the decode chains, production roll (2026-12-12 02:20 – 08:40 PST).**
Plans [turn-ttft-round2.md §7](harness/plans/turn-ttft-round2.md#7-round-4-separate-session-after-its-build) with the
[round 4 review](../docs/notes/own-output-r4-2026-12-12-review.md), and the PDL plan and review (on
`review/pdl-decode-rebased` / `review/pdl-decode`), on `white-whale:32cd104` (`perf/prefill-round3` = origin/main
`32cd104d`) and `white-whale:pdl-e89de80`.

- **G-0 (flags off):** prime `PRIME_REF`, coding `A1_TURN1`, C1 404k 18.69 ms, planning `c72046787758`.
- **Own-output round 4 (W / E boots, plan §7 steps):** exact (KE `plan-fastapi-review/2.0` restored = cold, sha
  `f448429daaeb`; GSM8K 169 / 190; guards C1 18.68 ms, C6 forward 38.11 ms). Matched user-turn median on E 0.215–0.274
  s against 0.93–1.51 s on W in 9 of 10 exact-client runs; `prompt_proofs` 2 per exact run, 0 on `HISTORY=0` and
  Codex-like steps; `replays_capped` 0; six sessions −9.9 to +1.8 %. **Not promoted:** `udx2` (Codex-like) started two
  ≤ 512-row replays after an empty-reasoning turn matched exactly; `udm1`'s drop-reasoning client waited 161 ms once
  (a replay admitted 10 ms after its request arrived); `udx1` one session +16.8 % (text divergence, no replay).
- **PDL:** probe honoured on the legacy stream (idle and with a busy blocking stream; a probe warm-up pass was needed:
  lazy module loading serialized the first pair). Identity passes once the test discards its cold first pass. Warm
  bracket on the PDL image: planning C1 T = 1 −0.36 to −0.51 ms per step (+2.1 to +3.0 %) at both seeds on identical
  text; C1 404k −0.37 to −0.57 ms, C6 forward −0.33 to −0.58 ms, `plan1` +1.8 to +2.4 %, mixed flat. Flag-off guard
  against `32cd104` (A/B/A): C1 404k +0.24 ms, C6 forward +0.45 ms, 25k −1.2 %, `plan1` −1.5 %: **merge gate fails**;
  racecheck not run (recipe errors, fixed). Not merged, not in production.
- Production rolled onto `white-whale:32cd104` with the settings unchanged (`latest` moved; `tools/ww up`, LiteLLM
  `pong`; image, flags, port, mounts, GPUs verified; the paged `white-whale top` checked); rollback
  `white-whale:cc596d8`. Xid 519 → 519, no fatal lines; production down ~5 h 40 min in total.

[Report](reports/session-r-20261213.md) · [Raw](results/agents/session-r-20261213/)

**Session S: own-output round 5, promoted (2026-12-12 09:03 – 10:35 PST).**
Plan [turn-ttft-round2.md §8](harness/plans/turn-ttft-round2.md#8-round-5-separate-session-after-its-build) with the
[round 5 review](../docs/notes/own-output-r5-2026-12-13-review.md) (F3 wait classification), on `white-whale:34713c6`
(`perf/prefill-round3` = origin/main `34713c6c`).

- **G-0 (flags off):** prime `PRIME_REF`, coding `A1_TURN1`, C1 404k 18.68 ms, planning `c72046787758`.
- **First check (`ud1` on E):** `prompt_proofs` 2, `replays_capped` 0, turn-0 replay `from=37888 rows=8192`, turn 1
  restored at 46,080 in 0.236 s (session R 0.225 s).
- **Codex-like (`udx1` / `udx2` on E):** `replays_started` 0 / 0, waits 0 / 0, `prompt_proofs` 0 / 0,
  `resends_matched` 0 / 0, `resends_neutral` 0 / 1 (session R's `</think>`-first turn); `udx1` one session +16.5 % from
  text divergence (6 → 7 requests, no replay; session R +16.8 %): **pass**.
- **Mixed (`udm1` / `udm1s`, F3):** client 1 has no wait at all: **pass**. Its user median +15 % on `udm1` (n = 4) comes
  from longer computed tails at T = 1 (375 / 1,067 rows against 159 / 581); the one equal-prompt pair +1 %, `udm1s`
  +2.6 %. `yields` 0 in every step.
- **Regression / identity:** matched user median E 0.236 / 0.249 s against W 1.041 / 1.202 s (session R 0.227 /
  0.251); KE restored = cold (`f448429daaeb`); guard C1 3/3, 18.68 ms.
- **Promoted:** `WW_IDLE_OWN_OUTPUT=1` in the profile, `production.env` and the rotation template (`sync`, `go test`
  pass); new harness pin `WW_IDLE_OWN_OUTPUT=0` (`lib.sh`). Production rolled onto `white-whale:34713c6` (`latest` and
  the alias moved; `tools/ww up`; image, flags, port, mounts, GPUs verified; LiteLLM `pong`); rollback
  `white-whale:32cd104` or the flag at 0. Xid 519 → 519, no fatal lines; production down ~1 h 25 min.

[Report](reports/session-s-20261213.md) · [Raw](results/agents/session-s-20261213/)

**Session T: `WW_PDL` lean build, merge gate and confirm bracket (2026-12-12 10:40 – 13:00 PST).**
Plan `pdl-decode.md` "Lean build (session S)" with the lean review (`docs/notes/pdl-lean-2026-12-13-review.md`) (both on
`review/pdl-lean`), on `white-whale:pdl-a9ff8c8` (`review/pdl-lean-rebased` `a9ff8c8f`) against `white-whale:34713c6`.

- **CPU:** `cargo test` 704 + 6 + 14 passed with the production features and with `pdl-check`; Python 343 OK.
- **L1 (flag off, A/B/A cold boots):** C1 404k 19.49 / 19.38, **19.59 / 19.37**, 19.34 / 19.38 ms; C6 forward, 25k and
  `plan1` inside the production range too; every hash equal (`plan1` `d270793ab7a6`). Lean within the production
  range ±0.3 % on each measure (boot means): **pass** (session R's pre-lean build: +1.2 to +1.5 %).
- **L2:** `cuda_pdl_decode_identity` passes (211 / 343 steps per arm, 513,660 / 839,310 launches in On = Check, 0 in
  Off). Racecheck killed by the 40 GiB `MemAvailable` guard after 20 min of model load: not completed.
- **L3 (held, arms `C P1 C PV P2 C`, production settings):** `plan1` +1.4 to +1.7 %, C1 404k −0.08 to −0.32 ms; PV
  (`WW_EXPAND_PREPARE_V2=0` while armed) no hang, hashes equal. Planning C1 T = 1 seed 1000: C 163.83, **P 167.51**, C
  165.41 tok/s (step 16.246 / 15.890 / 16.091 ms) on identical text: −0.356 / −0.201 ms, +2.24 / **+1.27 %**: speed
  gate **fails** against the closing control. `pdl_refused` 0.
- **Not merged, production unchanged** (`white-whale:34713c6`, nine flags; verified; LiteLLM `pong`). Xid 519 → 519,
  no fatal lines; production down ~2 h 10 min.

[Report](reports/session-t-20261213.md) · [Raw](results/agents/session-t-20261213/)

**Session U: `WW_PDL=1` promoted (2026-12-12 13:10 – 16:00 PST).**
Plan `pdl-decode.md` (decision rule: ≥ +1.5 % against the average of the surrounding controls at both seeds, identical
text, `plan1` identity, C1 404k not worse than −0.3 %), on `white-whale:e2b992d` (origin/main `e2b992d1`, PDL merged
default-off with the `mix_update` early trigger).

- **G-0 (flags off, same boot):** prime 194.0 s = `PRIME_REF`, coding prime = `A1_TURN1`, C1 3/3 (19.72 ms), planning
  greedy `d270793ab7a6` / `0599cd31d267` / `458c6f3c5ae2` / `ff26ebf2dfeb` = `c72046787758`: **pass**.
- **Harness arms `C P C` (c1, `plan1`):** C1 404k 19.72 / **19.69** / 20.14 ms; `plan1` 187.32 / **190.99** / 187.95
  tok/s (+1.96 / +1.62 %); every hash equal.
- **Planning C1 T = 1, C P C P C per seed (halves A + B):** seed 1000 P +1.87 / +1.91 %, seed 20261210 P +1.83 / +1.87 %
  against the control average (step −0.296 / −0.301 / −0.299 / −0.305 ms); also ≥ +1.6 % against every single control.
  Texts identical in every arm of a seed (seed 1000 = session T's). 2,452 launches per step in P, 0 in C, `pdl_refused` 0.
- **Promoted:** `WW_PDL=1` in `deploy/profiles/tp2-prefill.yml`, `production.env` (+ `override.yml`), the rotation
  template; production rolled to `white-whale:e2b992d` with ten flags (verified; LiteLLM smoke ok). The harness pins
  `WW_IDLE_OWN_OUTPUT=0`, so the bracket ran the other nine production flags. Xid 519 → 519, no fatal lines,
  production down 13:29 – 15:32.

[Report](reports/session-u-20261213.md) · [Raw](results/agents/session-u-20261213/)

**Session W: `WW_PREFIX_SHARE_EXTENT=step` promoted; burst order measured, not promoted (2026-12-12 19:28 – 21:15 PST).**
Plan `burst-order-bracket.md` §7, on `white-whale:f82531f` (origin/main `f82531fd`: `review/burst-order-fixes` +
`origin/main` + the clip-aware share simulation, review A2).

- **G-0 (boot H, new flags at defaults):** prime 187.2 s = `PRIME_REF`, coding = `A1_TURN1`, C1 3/3 (19.44 ms),
  planning `c72046787758`: **pass**. Runtime flips `A` (`WW_PROMPT_ORDER=arrival:short=32768`) and `E`
  (`WW_PREFIX_EVICT=burst`, `WW_PREFIX_SHARE_EXTENT=step`) accepted; C1 / `plan1` hashes equal.
- **B1 (boot H, salted six-edit fan-outs, L1 S1 S2 L2):** slowest first token 3.46 / **2.63 / 2.63** / 3.54 s; every
  hash = the cold reference N (`WW_PREFIX_SHARE=0`, same preambles); 5 step-end restores per S arm, fallbacks 0;
  404k shared fan-out 37.2 / 37.0 s. **Promoted.**
- **A (six cold held boots C1 X1a X2a C2 X2b X1b):** prime first / mean / last rr 180.0 / 180.7 / 180.9, FCFS + `oldest`
  31.5 / 107.8 / 184.5, FCFS + `burst` 30.9 / 107.0 / 183.0 s (vLLM 49.1 / 159.1 / 269.1); first warm C6 wave rr
  514.1 / 492.2, FCFS + `oldest` 458.5 / 455.7 (−9.2 %), FCFS + `burst` 482.1 / 484.5 tok/s (**−3.9 %**, gate ±3 %);
  wave-1 disk restores 1, 2 / 3, 3 / 2, 2; prime and C6 hashes = the r82 digests in every boot; agents-probe worst
  short turn 1.34 × rr's. **Not promoted.** B2 (X2b): masked restarts 4, fallbacks 0.
- **Production:** rolled to `white-whale:f82531f` with eleven flags (verified; LiteLLM smoke ok). Xid 519 → 519, no fatal
  lines, production down 19:29 – 21:06.

[Report](reports/session-w-20261213.md) · [Raw](results/agents/session-w-20261213/)

**Session X: `WW_PREFIX_EVICT=chain` promoted; protect and FCFS + `chain` measured, not promoted (2026-12-12 22:12 – 2026-12-13 02:17 PST).**
Plan `burst-order-bracket.md` §8 (blocks 1–3) plus the coordinator's essays check, on `white-whale:c7d35c8` (origin/main
`c7d35c81`: `feature/burst-evict-r2` + review fixes incl. C1).

- **G-0 (boot H, new flags at defaults):** prime 186.1 s = `PRIME_REF`, coding = `A1_TURN1`, C1 3/3 (19.53 ms),
  planning `c72046787758`: **pass**. Runtime flips `R` (`chain`) and `P` (`chain` + protect): C1 / `plan1` hashes equal.
- **Block 1 (C1 R1 C2 R2, + R3 in block 3):** first warm C6 wave `oldest` 512.1 / 510.6, `chain` 542.1 / 551.8 / 534.8
  tok/s (**+6.2 %**); wave-1 restores 5/1, 5/1 → 6/0 on every `chain` boot; prime and C6 hashes = the r82 digests on
  all nine boots; the replay tool's tier state (all six `last_prefix` resident before wave 1) equals the measurement.
  Essays' pass 2: `chain` 3/3 (2.58–2.62 s), `oldest` 1/5 (3.73 s) and 3/3 (2.52 s). Own-output agent turns at six
  ~370k sessions (paired, identical texts): user −1.41 / −1.44 s, tool +0.05 / +0.40 s. **Promoted.**
- **Block 2 (P1 P2, `chain` + protect):** C6 wave 539.7 / 540.8 tok/s, 6/0; own-output: 4 of 15 next turns restore their
  image, the other 11 from disk (chain alone: 5, fallbacks 8 RAM / 2 disk), user turns +1.70 / +2.10 s against `chain`;
  essays 0/6 from RAM (3.93 / 3.92 s). Cause: supersession only at chunk multiples, and a restore releases protection
  before the replay image is stored. **Not promoted.**
  - *Correction (2026-12-13, CPU):* only the second half holds. Supersession already covered every 64-token block;
    the restore's release of the protection was the whole defect. Fixed on `fix/chain-store-supersede`
    ([note §11](../docs/notes/burst-ttft-and-share-extents-2026-12-13.md#11-correction-why-protect-failed-and-the-fix-2026-12-13-cpu)).
- **Block 3 (Y1 R3 Y2, FCFS + `chain`, pins off):** prime 32.9 / 110.7 / 190.1 and 30.9 / 106.7 / 182.7 s; first warm
  wave 532.0 / 533.6 tok/s (−1.9 % against `chain`, 6/0); hashes equal; agents-probe worst short turn 9.94 / 12.52 s
  (rr 8.92–9.52); closed-loop (T = 1, seed 1000, C6) user-turn median 1.71 → 2.29 / 2.42 s. **Not promoted.**
- **Production:** rolled to `white-whale:c7d35c8` with twelve flags (verified; LiteLLM smoke ok). Xid 519 → 519, no fatal
  lines, production down 22:13 – 00:04, 00:05 – 00:47, 00:48 – 02:11.

[Report](reports/session-x-20261213.md) · [Raw](results/agents/session-x-20261213/)

**Session Y: `WW_PREFIX_RESTORE_ASYNC=1` and `WW_TOKENIZER=fast` promoted; `WW_AGENT_TEXT_CACHE_MIB=128` measured, not promoted (2026-12-13 02:39 – 04:05 PST).**
Plan `context-restore-bracket.md` "Round 2" plus the tokenizer flip, on `white-whale:7e6a429` (origin/main `7e6a4290`).
Six held cold boots (C1 A1 T1 C2f A2f T2, emptied tiers), the essays' two passes + P3a/P3b + C6 each, then G-0.

- **Pass 2 last TTFT:** C (sync, SHA-256) 2.46 (hf, 3 disk) / 2.95 s (fast, 5 disk); A (async, XXH3) 1.64 (hf, 2 of 5
  disk reads synchronous) / **0.82 s** (fast); T (async + 128 MiB text cache, hf) 0.78 / 0.78 s. Disk reads 0.38–0.44 s
  sync (SHA-256) → 0.13–0.18 s async (XXH3), all started at queue time; preparation 0.48–0.59 s (hf) → 10–17 ms (fast)
  → 1–5 ms (cache hit). P3b all-warm floor 0.69–0.71 s on every arm.
- **Identity:** pass 2 = pass 1 in every boot; essay outputs and `prompt_tokens` equal across all six boots (`hf` and
  `fast`); C6 = the r82 digests on all six; G-0 (`C`, `P:WW_PREFIX_RESTORE_ASYNC=1,WW_TOKENIZER=fast`, `C`): prime,
  coding prime, C1 and `plan1` hashes ok.
- **Guards:** C6 median decode async 545.0–565.4 against 523.9 / 524.7 tok/s (no arm below); essays' waves within ±3 %
  except A2f pass-1 wave 1 (−3.7 %, boot variance; pass 2 flat). Xid 519 → 519, no fatal lines.
- **Production:** rolled to `white-whale:7e6a429` with fourteen flags (verified, chat smoke ok).

[Report](reports/session-y-20261213.md) · [Raw](results/agents/session-y-20261213/)

**Session Z: vLLM and White Whale planning T = 1 traces; PCIe / NVMe micro-benchmarks (2026-12-13 04:15 – 04:51 PST).**
Measurement only (plan `planning-gap-round2.md` step 1, PCIe audit §4); production `white-whale:7e6a429` unchanged.

- **vLLM (first per-node graph trace, `nsys-vllm.yml`):** traced step 16.58 ms (untraced 16.86), 3.13 tokens, 6 rows.
  Target graph 14.96 ms, of which 2.5–2.9 ms both GPUs wait on the host: Engram NVMe gather 1.35–1.75, CPU-expert
  misses 1.14–1.19. DSpark drafter graph 1.07 ms on both cards; eager + host 0.55. Both GPUs work 12.77 ms per step.
- **Ours (NT2, PDL + split):** traced 18.63 ms (untraced 15.79 at `GPU_SCALE` 0.825); both GPUs work 4.86 ms.
  Drafter 1.79 ms (forward 1.19, select 0.59); `spec_verify_*` 0.22 ms; expert uploads 3.4 per step, critical-path
  fetch 0.39 ms traced / −0.40 to −0.42 modelled (round-2 note 0.81 / −0.57). Replay against `P` (0.825 / 0.92):
  `freeP` −2.96 / −2.41, `PR` −0.31 / −0.48, `PX` −0.40 / −0.42, `PG` −0.90 / −0.48, `PGR` −1.72 / −1.36.
- **Decisions:** step 4 (fusion groups) and step 9 (optimistic dispatch) up; step 5 (adaptive cap) down; step 8
  (device gate) above step 7 (vLLM's drafter is 0.72 ms cheaper, but our forward only 0.12: the gap is our select);
  D6 "miss on the holding card" killed (the ≥ 8 MiB "PtoP" copies are host uploads from portable pinned memory).
- **Micro:** pinned H2D / D2H 57.5 GB/s, peer 56.5 (106.7 both ways), 2 copy engines, both GPUs 114 GB/s. O_DIRECT
  tier read 14.3 GB/s and 8-thread chunk SHA-256 17.3 (today 458 ms per 722.8 MB → ~50–90); cold ring: per-expert
  events −0.20 ms, copies over attention −1.18 ms (18 experts); pinned 64 MiB install ring 26 GB/s < today's pageable
  29.7 (lever D killed); drafter miss pinned 232 vs 344–544 µs (lever C ~0.01–0.03 ms per step); `/mnt/models`
  O_DIRECT 9 GB/s (lever E holds); Engram QD 24 → 64 285k → 535k IOPS (lever F holds).
- **Faults:** Xid 519 → 519, no fatal lines; production down 04:16:26 – 04:42:25, verified healthy after.

[Report](reports/session-z-20261213.md) · [Raw](results/agents/session-z-20261213/)

**Session AA: `WW_SPEC_VERIFY_PREFETCH=8` promoted; protect re-test fails the own-output gate; g2 killed by the room probe; g1 hold-out 35.1 % (2026-12-13 04:54 – 08:50 PST).**
Plans `verify-normaliser.md`, `burst-order-bracket.md` §8.5, `planning-cold-plan.md` steps 1–3, on `white-whale:3e03ef8` (origin/main `3e03ef82`).

- **G-0 on the image:** prime `PRIME_REF`, coding prime `A1_TURN1`, C1 3/3 (19.49 / 19.80 / 19.82 ms on C B C), planning
  `c72046787758` (turn steps on) and `2bb91304ddcd` (harness pins), r82 digests on both burst boots.
- **Normaliser (held bracket, planning C1 T = 1, Δ step ms vs the control average, seed 1000 / 20261210):** H −0.121 /
  −0.097, P8 −0.204 / −0.147, P16 −0.208 / −0.148, B −0.232 / −0.145; controls 15.914 / 15.731 and 16.339 / 16.328 ms.
  Texts and `spec_sampling` counters identical per seed; hoisted / prefetch rounds = split rounds on their arms;
  declined 0. GPU tests: split kernel 0 / 6,720 rows differ, end-to-end identity passed. **Promoted: prefetch 8.**
- **Protect re-test (R1 rr + `chain`, P1 + protect):** C6 wave 1 580.9 / 583.8 tok/s, 6/0 both; essays pass 2 3/3 both
  (0.88 / 0.79 s); own-output hits / disk fallbacks 5 / 2 vs 4 / 11, user +0.36 s mean; `kept_out` 0 vs 37. **Not
  promoted**; R2 / P2 dropped (one failing pair decides).
- **Expert misses:** seed-20261210 stats; hold-out 35.1 % (in-sample 35.2 %), two-seed `plans/cold-planning.json`
  committed; boot B not run (time). Room probe 1,039–1,215 MiB free per GPU, room −1.0 to −2.0 GiB: **g2 killed.**
- **Production:** rolled to `white-whale:3e03ef8` with fifteen flags (verified; chat request ok, `verify_prefetch_rounds`
  counting). Xid 519 → 519, no fatal lines; production down 04:59 – 08:21, roll at 08:23.

[Report](reports/session-aa-20261213.md) · [Raw](results/agents/session-aa-20261213/)

**Session AB: `WW_DECODE_FUSE=hop` promoted; `prep` rejected, `entry` flat; `WW_PREFIX_RESTORE_DIRECT` killed (2026-12-13 08:35 – 12:45 PST).**
Plans `decode-fuse.md` (with the review's gates) on `white-whale:6d2b492` (origin/main `6d2b4923`), `context-restore-bracket.md` round 3 on `white-whale:bccab1e8`.

- **Gates:** `cuda_decode_fuse_kernels` (special inputs), the TP-wire test (push and direct return), the collect test
  and `cuda_decode_fuse_identity` pass. Forward-progress stress (all three groups from boot, cold six 404k prime,
  ~7 min fused C6): 0 hop timeouts, 0 order violations, r82 digests, window p95 +2.9 % (C6 tok/s −3.5 %).
- **G-0:** prime `PRIME_REF`, coding `A1` / `A1_TURN1`, C1 3/3, `plan1`, planning `c72046787758` and `2bb91304ddcd`
  on `6d2b492`; prime, `A1`, C1, `plan1` on `bccab1e8`.
- **Held bracket (planning C1 T = 1, Δ step ms vs the control average, seed 1000 / 20261210):** prep +0.893 / +0.936,
  hop −0.241 / −0.171, entry −0.037 / +0.049, all +0.846 / +0.972; controls 15.979 / 15.594 and 16.404 / 16.197 ms.
  Texts and `spec_sampling` counters identical per seed (= session AA's texts); launches saved per step 414 / 284 /
  155. Code-edit fixture hop 467.9 vs 447.1 / 466.8 tok/s; confirmation C6 +0.25 %, 25k six-edit +1.0 %.
  **Promoted: hop.**
- **Round 3 (one sample each, second samples dropped):** C 0.81 s, D 0.83 s (waves 13.0 s), Q 58.6 s, D with 2 hash
  threads 47.6 s pass-2 last TTFT; direct reads 0.22–58 s against 0.15–0.17 s. **Direct reads killed**; the queue
  pin removed the one synchronous fallback (not judged).
- **Production:** rolled to `white-whale:bccab1e8` with sixteen flags (verified; chat request ok, `decode_fuse_mode`
  `hop`). Xid 519 → 519, no fatal lines; production down 08:39 – 12:43, roll at 12:43. Dropped: planning-cold-plan
  boot B (no budget).

[Report](reports/session-ab-20261213.md) · [Raw](results/agents/session-ab-20261213/)

**Session AC: planning-weighted cold plan (g1) and `WW_PREFIX_QUEUE_PIN` promoted; `WW_DRAFT_BATCH_SELECT` flat (2026-12-13 13:01 – 16:17 PST).**
Plans `drafter-select.md`, `context-restore-bracket.md` round 3 (queue pin alone), `planning-cold-plan.md` boot B, on `white-whale:a6c6072` (origin/main `a6c60726`).

- **G-0:** prime `PRIME_REF`, coding `A1_TURN1`, C1 3/3, `plan1` (harness arms `C S C`), planning `c72046787758`
  (turn steps on) and `2bb91304ddcd` (harness pins, on boot RP1).
- **Drafter batch select (planning C1 T = 1, W C S C per seed, Δ step ms vs the control average, seed 1000 /
  20261210):** −0.0094 / −0.0087 (bar −0.01; traced −0.018); controls 15.670 / 15.588 and 16.193 / 16.181 ms;
  texts and `spec_sampling` counters identical. **Not promoted.**
- **Queue pin alone (essays two-pass, two pairs):** pass-2 last TTFT C 0.81 / 0.81, P 0.77 / 0.83 s; synchronous
  fallbacks C 1 / 0, P 0 / 0 (2–3 evictions refused per boot); hashes = pass 1, C6 = r82 digests, C6 563.9 / 562.8
  vs 564.8 / 563.0 tok/s. **Promoted** (removes the fallback, flat elsewhere).
- **g1 boot B (`WW_COLD_PLAN=/plans/cold-planning.json`, turn steps on):** prime, coding prime, C1, `plan1` and
  planning greedy hashes unchanged. Planning C1 T = 1 against boot V's controls: misses per step 6.274 → 3.482
  (−44.5 %) and 6.438 → 3.734 (−42.0 %), step −0.531 / −0.524 ms, tok/s +3.5 / +3.4 %, texts identical. Coding guard
  (C6 404k after planning): misses per step 98.4 → 70.5, 490.3 → 539.2 tok/s. **Promoted** (kill line 40 % passed at
  both seeds; the simulation's 35 % and "coding misses double" were pessimistic).
- **Production:** rolled to `white-whale:a6c6072` with seventeen flags (verified; cold-plan boot line, `/admin/flags`,
  chat request). Xid 519 → 519, no fatal lines; production down 13:02 – 16:16. Skipped: resident dispatch (step 5,
  moved to the next session by the user before any of it ran).

[Report](reports/session-ac-20261213.md) · [Raw](results/agents/session-ac-20261213/)

**Session AD: the 2026-12-13 review fixes validated on `white-whale:4c1fe9e`; resident dispatch rejected (+3.88 / +4.07 ms per planning step) (2026-12-13 18:38 – 22:59 PST).**
GPU validation of origin/main `4c1fe9e6` (no roll inside the session; the image was promoted to production at 23:20 PST after the review loop closed, see the serving status).

- **Boot checks (production compose path, scratch tier):** `503 starting: loading` from 5.6 s, `warming` at 72 s,
  200 at 77 s; no `invalid environment` / `unknown WW_* names`; `/admin/flags` = `production.env`; the new `/metrics`
  blocks present; `ww down` exit 0 in 10 s, no `engine down`. G-1: `WW_HOT_PIN=true`, `WW_FAULT_EXIT_SECONDS=30s` fail
  in 0.5 s before the model opens.
- **G-0:** prime `PRIME_REF`, coding `A1_TURN1`, C1 3/3 (19.03 ms), `plan1` 1/1, planning `c72046787758` (turn steps
  on) and `2bb91304ddcd` (harness pins), C6 = r82 digests.
- **API:** live conformance 9/9; `stop: ["\n\n"]` per wire never streamed, reasoning returned; tool calls parse with
  `stop: [" ", "<"]`; a stalled reader closed by the 60 s write deadline (`closed_write_stalled` +1, phase
  `cancelled`); SIGKILL of the bench engine → harness restore, `production: up`.
- **Native GPU tests:** hop abort (1 / 9, then 2 / 17), tp = 1e-40 arms, slow builder + racecheck 0 hazards, late hop
  timeout (next request completes), decode-fuse identity: all pass.
- **Hop + verify re-measure (planning C1 T = 1, boot `a6c6072` vs boot `4c1fe9e`):** step −0.094 ms (seed 1000; its
  warm-up arm +0.082) and +0.007 ms (seed 20261210); texts and `spec_sampling` counters identical;
  `hop_fusion_timeouts` / `_aborts` 0 / 0. No regression.
- **Restore fixture (six cached ~401k):** pass-2 last TTFT 0.85 s (AC 0.77 / 0.83); `stale` / `panicked` /
  `persist_failed` / `deferred_dropped` 0; `persist_refused` 0 in production settings, 4 (all written through the retry)
  with `WW_PREFIX_PERSIST_MIB=1` + `_QUEUE=1`; pass 2 = pass 1; C6 = r82 digests.
- **Resident dispatch (item 9):** gates 1–4 pass (premise; padding −0.0 µs at 3 tokens parity 0; identity with forced misses incl. hop, with `WW_TEST_PDL_TOKENS=2400`; 12-minute C6 stress at `WW_MOE_CACHE_GIB=70` with two idle flips: unserved 0, no `missing LRU slot`, no growth past budget, r82 digests). Gate 5: `DH` (dispatch + production hop) **+3.88 / +4.07 ms** per planning C1 T = 1 step (−20.4 / −20.6 % tok/s) against the control average at seeds 1000 / 20261210, `D` (hop off) +3.75 / +4.19, texts and `spec_sampling` identical; harness guards C6 404k 41.1 → 75.4 ms, C1 404k 18.8 → 26.4 ms, `plan1` 194.8 → 150.9 tok/s. Cause: ~1.0–1.2 ms per host-served route in every regime (the expert pass reading a 12.7 MiB expert over PCIe; the note estimated +0 to +95 µs per miss layer). **Rejected**, kept off; reopen with a miss path that keeps experts off the in-pass PCIe read (target ≤ 0.05 ms per route). Miss-heavy arm dropped (time).
- Xid 519 → 519. Incidents: another agent's test suite started production on the GPUs during boot X's first attempt
  (OOM at load; fixed on main by ops passes 4–5); dropped: the miss-heavy arm.

[Report](reports/session-ad-20261213.md) · [Raw](results/agents/session-ad-20261213/)

**Session V: White Whale vs vLLM, final comparison, two runs per engine (2026-12-14 03:01 – 11:04 PST).**
`white-whale:4c1fe9e` with production's 182 `WW_*` values against the vLLM recipe (compose `047bd9b4…`, image
`3689a42b…`), fresh interleaved boots N1 V1 N2 V2; **two runs per engine by the user's decision at 10:00 PST** (planned
three; N3 complete but outside the tables, V3 stopped at 11:03). Means of the two runs, White Whale vs vLLM:

- **Prefill / TTFT:** cold 60k / 196k / 505k 4.75 / 14.95 / 39.47 against 10.11 / 32.86 / 86.13 s; six-client 404k
  prime 183.9 against 413.1 s (vLLM first client 69.6 s); exact repeats 0.077 / 0.091 / 0.119 against 0.192 / 0.281 /
  0.429 s; six cached ~401k restored 0.85 against 1.55 s; six cold 25.6k edits 2.64 against 3.07 s.
- **Decode:** C1 / C6 404k 332.4 / 591.2 against 282.3 / 396.4 tok/s; 25.6k C1 / C6 482.4 / 735.6 against 251.5 /
  454.2; essays pass 2 330.2 against 191.6.
- **App fixture:** planning T = 0 192.4 against 201.0; T = 1 179.5 / 175.3 against 190.1 / 191.8 (seeds 1000 /
  20261210); C3 aggregate 267.9 against 312.3; agent turns tool / user 0.238 / 0.215 against 0.189 / 0.253 s.
- **vLLM page cache:** its Engram tables were 2.4 % cached in V2 (IO stall 26.5 %), 98 % at V3's boot and 33 % after
  V3's prime; V3's cold prompts then took 5.90 / 19.32 / 52.57 s. The vLLM prefill rows ran cold; not controlled.
- **Identity:** N1 = N2 (= N3) on every hashed fixture; prime, C6 `A1_TURN1`, C1, 25k, 100k needle = references;
  400k needles 5/5 on both engines.
- Xid 0 → 0, no fatal lines, hangs or request errors; MoE OOM retries 245 / 263, all recovered; one prime-length
  client check per vLLM run (26 tokens per prompt shorter, timing unaffected).

[Report](reports/final-native-vs-vllm-20261214.md) · [Raw](results/agents/final-vllm-20261214/)

**Session pack-1214: White Whale on the 1214 pack validated, `WW_SPEC_K_SOLO=6` and `cold-planning-1214.json` promoted, production rolled to `white-whale:9a40c5e` (2026-12-14 21:59 – 2026-12-15 06:41 PST).**
GPU session on `origin/feature/pack-1214` `19d0c0fd` (image `white-whale:19d0c0f`); vLLM's 1214 stack stopped at the
start. CPU socket cap 225 W (user-reported). Xid 0 → 0.

- **Gates:** boot pack line, `/metrics` / `/v1/models` `model_pack`, API conformance 9/9, the five grounding goldens on
  four wires + `count_tokens` (prompt tokens = reference ids), prefix tier cold → RAM → disk after a restart (same
  text): pass. GPU suite 1,008 / 28: 24 need opt-in flags, 1 was the session's own unregistered name (fixed), 3 open;
  the production-flag checkpoint identity tests (decode fuse, PDL, split verify, late hop) pass.
- **References** (boot I1 records with the new `WW_REF_RECORD=1`, boot I2 checks; five more boots match): prime
  unchanged (copy task), `A1` `2aaec29c 5bf2caa0 ab034505 ec7ea5ec 5c853ab5 ec8bcaed`, needle `8cc7e58933b4 /
  435d90451b4e`, `4a6fdf5d7a52 / 99aebefcbe6c`, 25k (session file), planning greedy `61da3309f2d4` (turn steps
  `04b240a7b7a0`); `A1_TURN1` back to record mode (one boot: `5371c7ce …`).
- **Drafter width (boot arms; `WW_SPEC_K` / `_SOLO`):** 5 / 9 control 157.8 / 158.8 planning tok/s (seed bases 1000 /
  20261210), C1 404k 288.7; 6 / 12 146.7 / 141.4, 245.5; 4 / 7 176.1 / 175.8, 322.6 (C6 −3.8 %); **5 / 6 192.2 /
  179.9, 314.1, C6 flat: promoted**; 5 / 5 183.7 / 178.0, 298.9. Gate policy (runtime): looser `L` +3.3 / +1.1 % at
  width 9, +0.6 / −5.7 % at width 5; tighter `T` −8.8 / −10.6 % at 9; very loose `VL` −4.3 / −1.7 % at 5: policy kept.
- **Cold plan:** 1214 statistics (planning T = 1 both seeds, app default set, coding C6 404k; one boot, snapshots
  subtracted) → `cold-planning-1214.json` (g1 recipe); simulated best of four; P1 / P2 against I1 / I2: planning misses
  per step −5.4 / −3.5 %, coding guard −7.8 %, identical texts, tok/s flat to +0.5 %: **promoted**.
- **VRAM** (boot F, final settings, 1 s `memory.free`): C6 decode 1.01 GiB per GPU (the cache headroom), cold prefill
  0.46–0.89 GiB, planning greedy 0.23 / 0.32 GiB: **below the 1.4 GiB target**; recovered kernel-scratch retries only
  (as on 1017), no failure.
- **Production:** `white-whale:9a40c5e` (commit `9a40c5ef`) pinned and started with `tools/ww up` from the worktree;
  `/health` 200, chat direct + LiteLLM; `latest` untouched.

[Report](reports/session-pack-1214-20261214.md) · [Raw](results/agents/session-pack-1214-20261214/)

**Session pack-1214-inv: the three 1214 GPU-test failures resolved (a first-forward defect fixed), VRAM headroom bracketed, nothing promoted (2026-12-15 07:05–10:58 PST).**
Branch `session/pack-1214-inv-20261215` from `origin/main` `bacedfdb`; image `white-whale:3e745e5` (`LATEST=0`) for
every boot. Xid 0 → 0.

- **GPU tests, `origin/main` against the `1017-pack` tag's binary on the 1214 pack:** identical failures, so none is
  a 1214 regression. `deferred_decoder_rebuilds_every_target_and_draft_checkpoint`: stale since 2026-11-27 (store
  point 9,600 = the last 64-token block). `peer_staging_boundary_preserves_expert_outputs`: stale since 2026-11-29
  (`WW_WIDE_STAGE`, `WW_PEER_REDUCE`: 17 of 655,360 elements one bf16 step apart). Both fixed in the tests.
- **Mixed-requests test:** its solo reference depended on the test env's batch-size-dependent decode (KV after one
  step differs for 1 / 2 / 3 sessions; production's path is invariant) and on a first-forward defect. Reference now
  the same batch, all valid.
- **First-forward defect (b), fixed failing-test-first (`3e745e5a`):** the side-stream hyper-connection tail
  uploaded its projection weight on first use inside the non-blocking side-stream region (bisect:
  `WW_FUSE_RESIDUAL=1 WW_HC_SIDE_STREAM=1 WW_H_BF16=1`), so the first request after `Model::open` varied by process.
  New test `cuda_first_forward_matches_the_warm_forward`: fail 5/5 before, pass 6/6 after. The boot warm-up absorbs
  it in production.
- **End to end at production settings:** fresh planning C3 = solo 12/12 task hashes; short concurrent prompts = solo
  3/3 on two boots.
- **VRAM bracket** (A1 / B1 / A2 / C1; min `memory.free` per phase, 1 s): `WW_MOE_HEADROOM_MIB=1536` decode phases
  1,506–1,550 MiB (controls 1,038), prompt phases unchanged (prime 518 / 852, planning T = 1 16 / 414 MiB), speed
  −0.6 to +0.6 %; `WW_MOE_CACHE_GIB=79` planning greedy 528 / 376 MiB (controls 4–104 / 206–344), misses +15–18 %,
  rejected. Prompt dips are transient buffers (TP / peer staging, scratch) recovered with the fixed 64 MiB
  `TRANSIENT_MARGIN`: no cache setting reaches 1.4 GiB there; not promoted.
- **Identity on the fixed image:** prime, `A1_TURN1` (equal on all four turn-step boots: frozen), C1 / C6, planning
  greedy `04b240a7b7a0`, C3 client 0 = `61da3309f2d4`'s task hashes.

[Report](reports/session-pack-1214-inv-20261215.md) · [Raw](results/agents/session-pack-1214-inv-20261215/)

**Session transient-headroom: `WW_TRANSIENT_FLOOR_MIB` built and bracketed, nothing promoted (2026-12-15 12:00–17:05 PST).**
Branch `feature/transient-margin` from `origin/main` `0f6b1b3b`; images `white-whale:753e73e` (v1) and `989e5c0` (v2),
`LATEST=0`; boots with `WW_PREFIX_TURN_STEPS=1 WW_MOE_HEADROOM_MIB=1536`, cold prime, arm `c6,c1,25k`, then planning
and the coding guard; 1 s `memory.free`. Xid 0 → 0.

- **Mechanism:** in prompt phases the expert cache has almost nothing evictable (pinned hot set ~5,250 of ~6,450
  slots per GPU; the cache is not even full during the cold prime); the short memory is live and idle transients and
  in-flight deferred frees, which only a drain returns. `WW_MOE_HEADROOM_MIB` bounds only the cache's growth.
- **v1, floor F raises every transient reservation / recovery / preflight target to request + max(margin, F):**
  - 768: lowest 342 MiB, cold 404k prime +2.4 %, coding prime +1.7 %;
  - 1536: ≥ 1,018 MiB in every phase, +20.7 % / +9.1 %;
  - 2048: ≥ 1,530 MiB except one 714 MiB sample (planning greedy), +21.5 % / +13.8 %;
  - all: decode within −0.6 / +0.1 %, 25k TTFT flat, planning greedy misses +5–10 %, OOM retries 47–48 → 0 (≥ 1536),
    identity holds.
  - Cost: the raised preflight drains both GPUs (meminfo invalidations 1,047 → 10,895 after the prime).
- **v2, non-blocking LFU top-up to F after growth:** 92 % of prime-phase top-ups found no evictable slot; lowest
  42 MiB, 47,215 slots evicted, 25k −2.7 %: **rejected**, reverted (`ed93fca4`). Reopen if prompts get something to
  evict (smaller pinned set while a prompt runs).
- **Not promoted:** no arm keeps ≥ 1.4 GiB in every phase; the near misses cost a fifth of cold-prime throughput.
  The flag stays, default off, runtime-switchable.
  - Correction (2026-12-15, the operator's decision): the 1.4 GiB target applies to decode phases only (met by
    `WW_MOE_HEADROOM_MIB=1536`); prompt phases recover by design. The floor is an operator option (768: +2.4 % cold
    prime) for other work on the inference GPUs ([note §5](../docs/notes/transient-headroom-2026-12-15.md#5-conclusion)).
- **Harness drift fixed:** `production.env` had `WW_MOE_HEADROOM_MIB=1024` (production 1536); boot A1 ran it (decode
  floor 1.04 GiB).
- **Identity:** prime, `A1_TURN1` (C6 18/18, C1 3/3), `REF25` 2/2, planning greedy `04b240a7b7a0`, T = 1 task hashes
  equal on all seven completed boots.

[Report](reports/session-transient-headroom-20261215.md) · [Raw](results/agents/session-transient-headroom-20261215/) · [Note](../docs/notes/transient-headroom-2026-12-15.md)

**Session cmp-1214: pinned drafter experts flat (not promoted); White Whale against vLLM on the 1214 pack (2026-12-15 18:09 – 2026-12-16 01:18 PST).**
Branch `session/cmp-1214-20261215` from `origin/main` `6e82f9a4`; image `white-whale:6e82f9a` (`LATEST=0`) for every
boot; one driver held the GPU job lock throughout. CPU socket cap 225 W (user-reported). Xid 0 → 0.

- **Part 1, pinned drafter experts (audit lever C):** stats boot: drafter misses per step 0.04–0.10 (planning C1
  T = 1), 0.25 (C1 404k), 1.49 (C6 404k). `plans/cold-planning-1214-draft.json` (128 experts, 1.59 GiB pinned);
  `cuda_pinned_draft_experts_match_pageable` passes. Boots C1 / D1 / C2: pageable drafter uploads −95 % in planning
  and the coding guard, −63 / −69 % in the C6 / C1 arms; every step within 0.04 ms of the controls' mean; identity
  holds (prime, `A1_TURN1`, `REF25`, planning greedy `04b240a7b7a0`, T = 1 task hashes). **Not promoted**; the plan
  stays bundled, unused.
- **Part 2, two fresh-boot runs per engine (N1 V1 N2 V2), session V's `final.sh`:** White Whale with production's 182
  flags; vLLM = [deepseek-flash-v4.1-dual-rtx-6000](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000)
  `03ce658b`, compose unchanged (a fresh LMCache dir per run).
  - White Whale leads decode: C1 404k 317.4 against 282.1 tok/s (+12.5 %), C6 593.2 against 436.8 (+35.8 %), 25.6k
    +58 / +51 %, short +34 to +61 %, essays +55 % (pass 2); warm repeats −50 to −73 %; six cached ~401k contexts 0.82
    against 1.42 s; prime last first token 180.2 against 186.3 s.
  - vLLM leads cold prefill: 60k / 196k / 505k 3.88 / 12.89 / 36.06 against 4.57 / 14.71 / 39.59 s (2.2–2.6x faster
    than in session V at 180 W); planning T = 0 −4.6 %, T = 1 −1.5 / −10.3 %, C3 −20.2 %; tool turns 0.174 against
    0.191 s; burst first client 37.7 against 180.0 s.
  - Quality (once per engine, the vLLM stack's `run_quality.sh`, greedy, thinking off): GSM8K-200 99.0 / 98.5 %,
    HumanEval-164 98.2 / 97.6 %; needles 400k 5/5 both, 100k 4/5 both (the same depth).
  - Page cache: Engram tables ~100 % resident in the White Whale runs, 64–78 % in the vLLM runs after their primes; the
    pre-run shard read did not stay resident beside vLLM (1.5 / 3.7 %).
  - White Whale bit-exact across runs on every hashed fixture; no fault, no request error.

[Report](reports/final-native-vs-vllm-20261215.md) · [Raw](results/agents/session-cmp-1214-20261215/) · [Plan](harness/plans/cmp-1214.md) · [Note](../docs/notes/pinned-draft-experts-2026-12-15.md)

**Session decode-matrix: decode by concurrency and context, White Whale against vLLM (2026-12-16 12:10 – 14:14 PST).**
Branch `session/decode-matrix-20261216` from `origin/main` `413f8512`; production's image `white-whale:latest` =
`413f851` with production's 182 flags; vLLM = [deepseek-flash-v4.1-dual-rtx-6000](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000)
`03ce658b`, compose unchanged. CPU socket cap 225 W and stock GPU clocks (600 W), recorded before every run,
unchanged. Xid 0 → 0.

- **Fixture:** `tools/edit_scaling.py` with the new `--functions` / `--distinct` / `--max-tokens` (`decode.sh`
  `FUNCTIONS` / `DISTINCT` / `MAX_TOKENS` / `PRIME`): 4,095 / 25,629 / 32,807 / 131,129 / 399,929 prompt tokens per
  client, every client its own module, greedy, 1,500 tokens; C1–C6, one warm-up and two measured waves per cell,
  timed from the first token.
- **Result (mean of two fresh boots per engine):** White Whale leads all 30 cells, aggregate +25 to +118 % (C1 419–602
  against 261–278 tok/s; C6 682–896 against 507–702).
- **vLLM at C5** is below its own C4 in every context and run (331–426 against 460–606 tok/s); likely its CUDA graph
  sizes (30 rows pad to 32), untested.
- **White Whale C5 → C6:** aggregate flat (−4.1 to +0.6 % from ~25k up); per client −12 to −16 %.
- **Identity and spread:** White Whale N1 = N2 on all 315 rows; spread ≤ 2.3 % (vLLM ≤ 11.2 %, mean 3.9 %).
- **Page cache:** Engram tables 87–100 % resident in the White Whale runs, 6–39 % in the vLLM runs (the pre-run
  read did not stay, as in session cmp-1214).
- **Changed during the session:** the ~25k context added before the first measurement (user request); V1 replaced by
  V1b after one vLLM reply failed the fixture's requested-function check in the ~400k C6 warm-up (the check is
  record-only in `--distinct` mode since `d17c1578`).

[Report](reports/decode-matrix-20261216.md) · [Raw](results/agents/session-decode-matrix-20261216/) · [Plan](harness/plans/decode-matrix.md)

## Round 66. Physical headroom before large plain scratch allocations (2026-12-04 UTC)

At the production 1 GiB expert headroom, a 64 MiB threshold and 512 MiB pre-allocation reserve let all six Pi requests finish with matching outputs. In the cold six-client burst the Round 60 control stopped at 69.25 MiB free on GPU 2. The candidate completed all 68 requests with at least 283.25 MiB sampled free. Cold priming took 47.66 s on the candidate. The guarded control supplied no corresponding time. On matched warm prefixes, long-context decode was 214.2 / 213.3 / 213.5 tok/s and shared coding throughput was 526.09 / 523.57 / 522.57 tok/s in deployed / candidate / deployed order. All 60 outputs matched both controls. The candidate also passed half- and full-window receipt checks, six concurrent 403,994-token requests and both held-out Go tests on the live Pi edit. The release matched the 197/200 GSM8K and 159/164 HumanEval baselines but stopped on the second 100k retrieval at 255.25 MiB free on GPU 2. The remaining nine release stages did not run. Round 60 remains the production default. [Report](reports/plain-scratch-round66.md) · [Measurements](results/agents/round66-plain-scratch.json)

## Round 65. Allocating scratch on the fifth and sixth Pi requests (2026-12-04 UTC)

All four completed streams matched before the production-profile replay stopped on request five. Three successful plain GPU 2 attention allocations accounted for 895 MiB of a 900 MiB drop, ending at 153.25 MiB free. On a separate traced boot with 16 GiB of expert headroom, all six requests completed and all five available original responses matched. Request six prefilled 11,586 tokens with zero reuse. GPU 1 had up to 6,289.75 MiB in newly allocated large plain buffers live during that turn. The archived sixth-request GPU 1 reading still lacks a unique allocation attribution. [Report](reports/pi-memory-round65.md) · [Measurements](results/agents/round65-pi-memory.json)

## Round 64. Grouping short cold-prefill tails under the deployed scheduler (2026-12-04 UTC)

The five-peer development fixture measured a single coalesced turn. Cold first outputs arrived within 0.4 ms, versus 532–535 ms on the two production controls. The final cold response arrived 2.48–2.62% sooner than production, with the visible pause at 1.32 s. Against the two scheduler-disabled controls it was 3.0102% and 2.9352% slower to last completion. The opening comparison missed the 3% allowance by 1.40 ms. Keep Round 60 as the production checkpoint. [Report](reports/short-tails-round64.md) · [Measurements](results/agents/round64-short-tails.json)

## Round 62. Locating the remaining cold-prefix differences (2026-12-03)

Re-reading all 800 common layer 2 compressed pairs from Round 55 showed that matching the cold matrix shape moved the first differing value pair from 25 to 112. The padded producer still differed from cold in 417 value records and 418 index records. At position 1,792 both restore variants also differed from cold in 44 of the 127 saved layer 1 window rows, starting at input 1,670. These locations narrow the next GPU trace. [Method and measurements](reports/cold-prefix-rows-round62.md)

## Round 61. Checking native scratch lifetime on the host (2026-12-03)

Six CPU traces passed with either logical device owning the buffer. They exercised normal retirement, stream teardown after partial submission, and two cached generations. Removing a peer wait or a post-reuse expert wait from the recorded traces caused four expected failures. Production call-site coverage and GPU execution remain open. [Method and scope](reports/scratch-lifetime-round61.md) · [Results](results/agents/round61-scratch-lifetime.json)

## Round 60. Measuring pauses during a visible answer (2026-12-03)

The native SSE study completed all 18 fresh boots with cold arrivals at visible event 32. Median longest visible pauses through both last cold first output and completion were **3.874 / 1.314 / 3.884 s** with three peers and **6.446 / 1.317 / 6.447 s** with five, in off / on / off order. All windows had full coverage and all 108 streams matched. All three three-peer triplicates passed. All three five-peer triplicates missed the 3% allowance for last cold completion, with increases of 5.09–5.67% across the six control comparisons. Fixtures 3 and 6 also exceeded the 3% allowance for worst cold TTFT and for the time from the trigger to the last cold first output. The diagnostic rejected the five-peer timing cost. The operator’s production decision accepts that measured cost. Round 59’s separate one-peer pass stands. [Native report](reports/visible-answer-round60.md) · [Per-boot measurements](results/agents/round60-visible-answer.json)

The 32nd visible delta was output event 715 in each of the 12 stored native baseline waves. Across six graded Round 56 Pi coding sessions, all six final answers reached this trigger, with 138–292 visible deltas. All 44 intermediate turns ended in tool calls and emitted zero visible text. A CPU replay through the installed Pi 1.4.0 provider delivered visible event 32 on each final answer before the replay server sent event 33. [Pi fixture audit](reports/visible-answer-round60.md#choosing-an-arrival-point)

## Round 59. One-peer scheduler cost (2026-12-03)

The frozen one-cold-peer fixture completed 12 alternating triplicates on 36 fresh boots (18 disabled, 18 enabled). The enabled / disabled warm-stream rate ratio had geometric mean **0.997719** and one-sided 95% lower bound **0.976262** against the 0.970000 floor. The earlier and later pooled ratios were 1.000000 / 0.995349. Every prespecified gate passed. All 108 stream fingerprints matched. Both intervention counters stayed at zero. Round 58’s original 37 / 35 / 35 miss and inconclusive six-boot calibration remain historical results. Round 59 cleared the one-peer prerequisite for the separate release qualification. At that point the qualified default was Round 43. [Report](reports/one-peer-round59.md) · [Timing and output receipts](results/agents/round59-one-peer-paired.json)

## Round 58. Giving the active stream a decoding turn (2026-12-03)

Across six fresh disabled / enabled / disabled comparisons, limiting a mixed turn to one resident prefill reduced the median longest pause on a warm edit from 3.873 / 3.879 s to **1.306 s** with three cold peers and from 6.436 / 6.430 s to **1.310 s** with five. Median worst cold time to first output was 8.031 / 8.200 / 8.063 s and 13.308 / 13.654 / 13.318 s, respectively. All outputs matched both controls. A separate five-peer comparison failed its solo-prime timing checks during a measured RustDesk CUDA probe. All three arms were repeated. Eleven of twelve selected comparisons passed. A single-cold-prompt fixture delivered 37 / 35 / 35 warm-stream deltas in 2.968 s and missed the 3% rate floor against the opening control. All 153 selected stream observations matched. Qualification stopped before release throughput and quality testing. A later channel-level audit found that every loaded worst gap fell during reasoning. With five cold peers, the median first visible answer arrived in 17.080 / 17.066 / 17.084 s. Six additional boots on the same one-peer fixture yielded 35 / 35 / 37 and 35 / 35 / 35 warm-stream deltas in opposite flag orders. The predeclared follow-up was inconclusive. [Report](reports/mixed-prefill-round58.md) · [Timing and output receipts](results/agents/round58-mixed-prefill.json) · [Low-load calibration](results/agents/round58-low-load-calibration.json)

## Round 57. Measuring streaming stalls during concurrent cold prefill (2026-12-03)

Across 12 fresh Round 43 boots, one active warm edit reached a median maximum gap of **0.099 / 1.315 / 3.870 / 6.439 s** when zero / one / three / five independent 24,640-token cold prompts arrived. All nine loaded waves demonstrated the requested concurrency. The median whole-edit p95 stayed near 25 ms at every load. The slowest cold prompt's median first-output time reached 13.32 s at five clients. This baseline supports a bounded scheduling experiment. [Report](reports/stream-gaps-round57.md) · [Measured waves](results/agents/round57-stream-gaps.json)

## Round 56 follow-up. A 1.5 GiB expert reserve (2026-12-03)

With the same 64 MiB cutoff and image, both headroom profiles completed all 14 ordinary and 27 shared-reference requests on each of six fresh boots. All 14 ordinary responses matched across the 2 GiB / 1.5 GiB / 2 GiB bracket. On the shared-reference workload all 27 candidate tool calls and visible responses matched at least one fresh control. The complete fingerprint matched a fresh control on 26 of 27. Request 26 used the same tool and arguments but emitted a different reasoning sequence, reproducing the original 79-token live capture versus 84 tokens in both fresh controls. Across seven original and frozen records, request 26 restored the same 61,440-row prefix. The 79-token form occurred at both headrooms and tracked a different concurrency pattern. All six arms recorded zero first-allocation OOMs. Minimum sampled free memory on GPU 1 was 726 MiB for ordinary and 502 MiB for shared-reference at 1.5 GiB. The output gate stopped qualification before live grading or throughput. Round 43 remains the qualified release. [Report](reports/scratch-headroom-round56b.md) · [Measurements](results/agents/round56b-headroom.json)

## Round 56. Smaller scratch preflight with 2 GiB expert headroom (2026-12-03)

Lowering the plain-scratch preflight cutoff from 256 to 64 MiB eliminated observed first-allocation OOMs on the frozen ordinary and shared-reference workloads. All 14 ordinary responses matched both controls. The treatment matched all 27 opening shared-reference responses and all 22 on which both controls agreed. Six fresh live Pi tasks passed their workflows and held-out grades. The original ordinary session had stopped at 128 MiB free. This live ordinary run finished all 22 requests and sampled at least 706 MiB free on GPU 1.

| Six-client trace-off test | Round 43 before | 2 GiB with 64 MiB cutoff | Round 43 after |
|---|---:|---:|---:|
| Long-context decode (aggregate tok/s) | 224.8 | **219.4** | 226.4 |
| Warm editing (shared tok/s) | 535.38 | **531.55** | 530.31 |

All 68 essay, prime, decode and edit output receipts matched across the three runs. Long decode missed the 3% allowance against the closing control by 0.09 percentage points. Keep Round 43 as the default and test a 1.5 GiB reserve as a separate configuration. An earlier candidate attempt stopped on an unrelated GPU ownership observation and produced no complete decode wave. [Report](reports/scratch-threshold-round56.md) · [Frozen allocation and output receipts](results/agents/round56-scratch-threshold.json) · [Live grading and throughput](results/agents/round56-qualification.json)

## Round 55. Why a prefix split changed a greedy tool call (2026-12-03)

The single-client cold / memory split / restored split / cold replay generated **104 / 110 / 110 / 104 tokens**. Each pair of matching runs agreed on every full-vocabulary target score. The memory split restored zero tokens. The first changed token was number 75, where cold tied the two leading tokens and split gave its choice a 0.25 lead. In the first 128 input rows, two BF16 compressor projections in layer 2 produced different values at 1,600 and 1,792 rows. Two differences survived packing into the first 64 KV pairs. Forcing those two operations to use the recorded cold matrix dimensions recovered the direct file read and all 104 cold output tokens. All 104 score vectors still differed. This diagnostic requires knowing the length of the next request before it arrives. Keep foreground discovery off. [Report](reports/prefill-parity-round55.md) · [Numerical receipts](results/agents/round55-prefill-parity.json)

## Round 54 replay of earlier checkpoints on tool returns (2026-12-03)

| Fixed-arrival replay, discovery off / on / off | Median time to first output on returning turns | Reused input rows across all requests | Output agreement |
|---|---:|---:|---|
| Ordinary Pi edits (14 requests, 11 returns) | 1.277 / **0.716** / 1.229 s | 0 / **34,048** / 0 | The controls agreed on all 14. Discovery changed the tool calls on five. |
| Shared-reference Pi edits (27 requests, 24 returns) | 1.722 / **0.707** / 1.726 s | 1,363,968 / **1,538,944** / 1,363,968 | The controls agreed on 25. Discovery changed 23 of those responses, including ten with different tool calls. |

Every arm used the same experimental image, 4 GiB expert headroom and a fresh cache. All 36 unrelated cold probes missed and reproduced their outputs. The saved target and drafter at 1,600 tokens matched byte for byte across the ordinary boots. At the next common checkpoint both controls agreed, while the resumed and cold computations produced different numerical values for earlier input rows. An isolated single-client off / on / off replay reproduced the same direct-read to shell-command change and all corresponding payload hashes. Keep discovery off. Round 43 remains the qualified release. [Detailed results and isolation](reports/prefix-discovery-round54.md) · [Per-request receipts](results/agents/round54-prefix-discovery.json)

## Round 53 discovery of saved checkpoints on later Pi turns (2026-12-03)

The engine saves snapshots at a few positions selected from each prompt's length, including its last complete 64-token block. When a tool result extends the prompt, admission probes points derived from the new length. It can skip a snapshot from the previous turn even when the token prefix matches exactly. This also affects ordinary sequential tool use. [Checkpoint positions](../src/model.rs) · [Cache lookup](../src/prefix.rs)

| Round 52 live cohort, completed responses | Requests with a longer saved match | Rows actually prefilled | Additional rows covered by an existing checkpoint |
|---|---:|---:|---:|
| Ordinary edits | 8 / 11 | 34,378 | 21,056 (61.2%) |
| Shared-reference edits | 24 / 27 | 279,874 | 180,480 (64.5%) |

The offline screen rendered the actual request bodies with the engine tokenizer and matched their lengths to the worker's observed reuse. Each counted checkpoint came from a completed earlier turn of the same task, was beyond the actual restore point, and was absent from the new request's lookup positions. The exact target and drafter files both existed before dispatch. The audit verified their content-addressed keys, payload checksums, layout sizes and embedded positions. In one shared-reference turn the engine restored 49,152 of 54,968 input rows, although both files for 54,656 matching rows already existed. Across all 13 ordinary requests with a finished prefill, including two interrupted responses, the corresponding count was 28,544 of 43,759 rows. The fourteenth ordinary admission had no completed prefill measurement. [Per-turn measurements](results/agents/round53-prefix-discovery.json)

**Decision.** Test a lookup-only change on the existing cache contents. The percentages describe potentially avoidable prefill work under the recorded arrivals and outputs. Restoration cost, time to first output, greedy parity, memory pressure and end-to-end task impact require a live comparison. Round 43 remains the default. The private file inventory and digest receipts are under `~/.cache/ds4-flash-rs/profiles/round53-prefix-discovery-20261203/`.

## Round 52 cold-prefix qualification and expert headroom (2026-12-03)

| Experiment | Measurements | Decision |
|---|---|---|
| Replay 24 shared-reference Pi turns at 2 GiB expert headroom with prefix waiting off / on / off | The first three requests reached their first output in a median 23.62 / **8.22** / 23.66 s. They all finished by 30.61 / **10.67** / 30.70 s. All 24 enabled outputs matched the source. Both controls agreed with each other and matched 23 source outputs. The full fixed-arrival replay took 177.2 s in each arm. | Retain the 10 s wait as a measured benefit for simultaneous requests that share a cold prefix. |
| Run ordinary and shared-reference Pi coding tasks at 2 GiB with waiting and large scratch preflight enabled | The ordinary frozen fixture completed all 21 requests. Live ordinary edits tripped the watchdog at **128 MiB** on host GPU 1 with 11 of 14 admitted streams complete. All 14 bypassed waiting. The live shared-reference cohort completed 27/27 streams in 163.50 s and passed all three held-out tests. Across the two live cohorts, eight first allocations below the 256 MiB preflight cutoff failed and succeeded on retry. | The combined settings failed the live ordinary gate. Test preflight down to 64 MiB on the captured requests. The trace leaves additional concurrent memory use unattributed. |
| Compare fresh trace-off six-client runs on the deployed image and the 2, 3 and 4 GiB candidates | After two essays and a six-way ~101k prime, median long-context decode was **217.0 / 211.9 / 203.5 tok/s** at 2 / 3 / 4 GiB. The three round 43 control boots measured 223.3 / 224.5 / 223.7 tok/s. The 3 and 4 GiB candidates trailed their respective bracketing controls by 5.3–5.6% and 8.9–9.4%. All six boots matched on the two essay digests, 24 prime/decode outputs and 42 warm edits. | Keep round 43 as the default. The 2 GiB candidate hit the live memory guard and the larger reserves cost decode throughput. The full release gate was deferred. [Report](reports/checkpoint-qualification-round52.md) · [Measurements](results/agents/round52-checkpoint-qualification.json) |

## Round 51 physical preflight on large scratch misses (2026-12-02)

The experimental plain allocator checks physical free memory before a new buffer of at least 256 MiB. On the 21-request ordinary Pi fixture, the lowest host GPU 1 reading immediately after a large successful first allocation was 79.25 / **517.25** / 241.25 MiB through drain with preflight off / on / off. The last control tripped the 256 MiB watchdog and completed 15 of 18 admissions. On the independent 24-request shared-reference fixture, the corresponding minima were 109.25 / **513.25** / 89.25 MiB. All 45 enabled responses matched the completed first controls. All arms used 4 GiB expert headroom and a 512 MiB scratch recovery target.

Six-client varied coding decode measured 520.0 / 528.6 tok/s (first control / enabled), and six ~101k contexts after two essays primed in 46.79 / 46.47 s. The subsequent long-context wave measured 168.0 / 176.0 tok/s. All corresponding outputs matched. The stopped ordinary control has no cost results. Both live Pi cohorts then finished every model stream (28 ordinary, 27 shared), with zero GPU faults or guard stops. Each passed two of three held-out tasks. A round 43 probe produced a different first edit and reached 158 MiB free during the second turn. It returned to healthy native and proxy service. The new switch defaults to off. [Report](reports/scratch-preflight-round51.md) · [Fixed-replay and cost receipts](results/agents/round51-scratch-preflight.json)

## Round 50 physical scratch recovery on frozen Pi requests (2026-12-02)

| Experiment | Measurements | Decision |
|---|---|---|
| Capture late ordinary and shared-reference turns before dispatch | Ordinary capture reached the 256 MiB guard at 86 MiB free on GPU 1. Saved all 21 admitted bodies and 19 complete responses. Independent shared-reference capture saved 24/24 streams, with all three held-out tasks and workflows passing. | Keep both private fixtures, including the two requests still in flight at the ordinary stop. Each fixture starts on a fresh boot in every replay. |
| Ordinary replay, 64 / 512 / 64 MiB plain scratch recovery margin at fixed 4 GiB expert headroom | Minimum free MiB after synchronized retries 87.25 / 533.25 / 71.25. Successful first allocation minima 13.25 / 111.25 / 51.25. All 21 outputs agreed across the three arms. | The wider target improves the retry path. It still allows a new 896 MiB buffer to leave 111.25 MiB on an initially successful call. Retain the production allocator settings. [Report](reports/scratch-margin-round50.md) |
| Shared-reference replay with the same margin bracket | Minimum free MiB after synchronized retries 65.25 / 521.25 / 85.25. After first allocation attempts 81.25 / 17.25 / 67.25. Every arm matched all 24 original responses. Eight / zero / nine retried allocations left under 256 MiB. All six replay workers across both fixtures finished with zero restarts and Xids. | A retry-only change leaves an unprotected first attempt. Test a capacity check on large new scratch buffers. Round 43 remains latest. [Per-request receipts and paired physical measurements](results/agents/round50-scratch-recovery.json) |

## Round 49 native bounded cold-prefix admission (2026-12-02)

| Experiment | Measurements | Decision |
|---|---|---|
| Discover compatible cold prefixes on the server and wait through donor completion, 4 GiB expert headroom | Before / enabled / after three-client cold medians 16.145 / 8.293 / 16.246 s, first output 14.752 / 7.280 / 14.874 s. Partial restore 9.645 / 5.902 / 9.724 s. All 36 completed responses and all 114 cache payloads matched on every boot. | Native waiting saves about 49% of elapsed time when all three cold requests share the fixture prefix. Retain this as a first-turn result. The complete-session trial below stopped before the enabled shared cohort finished. |
| Ordinary, distinct, warm, long prose, unrelated decode and donor disconnect | Zero holds in all bypass cases. Warm first output 199 / 214 / 196 ms. Both actual followers of the cancelled donor were released and completed. A 1,536 MiB scratch allocation recovered once per boot (1,600 MiB physical recovery target), with zero Xids and zero worker restarts. | Keep the 10-second policy opt-in. Round 43 remains the qualified checkpoint. [Native comparison](reports/native-prefix-wait-round49.md) · [Raw receipts](results/agents/round49-native-prefix-wait.json) |
| Full concurrent Pi edits, ordinary | Before / enabled / after 158.27 / 121.32 / 156.66 s. All nine tasks passed their hidden tests and workflow checks. The enabled arm held zero requests and generated 17,140 tokens versus 26,931 / 26,973 on the controls. | Distinct tool trajectories and patches make the ordinary wall-time difference unsuitable as a gain from waiting. |
| Full concurrent Pi edits under memory pressure | The 1 GiB disabled control stopped during ordinary edits at 74 MiB free. The 4 GiB enabled arm stopped during its shared-reference cohort at 56 MiB free after six scratch retries. The two 4 GiB disabled shared cohorts finished in 162.92 / 190.12 s. All workers remained up with zero Xids. | No completed enabled shared-reference task cohort or production release qualification. Keep round 43. Measure physical free bytes and scratch recovery through late prefills. [Complete-session evidence](results/agents/round49-live-pi.json) |

## Round 48 peer memory lifetime and cold-prefix replay (2026-12-02)

| Experiment | Measurements | Decision |
|---|---|---|
| Fence recycled peer attention buffers and partial CUDA submissions, `7c2d170` | The old attention mirror failed a host test that gives its destination a later peer-stream user. The repaired mirror passed. Plain retirement, descriptor uploads and cold expert error paths passed injected failures. Two GPU checks passed. | Retain the repairs. The historical Xid has a GPU address but no allocation or faulting kernel identity. |
| Repeat the ten-wave completion comparison at 1,024 and 2,048 MiB expert headroom | At 1,024 MiB the three cold medians were 16.10 / 8.22 / 16.07 s. The last control stopped at 110 MiB free on its partial wave. At 2,048 MiB a control stopped at 100 MiB on the priming wave. Both stayed up, had zero Xids and matched the historical replies on all completed waves. | Preserve both incomplete trials. Expert-cache headroom did not guarantee physical free memory throughout prefill. [Guard receipts](results/agents/round48-prefix-guard-stops.json) |
| Complete the comparison at 4,096 MiB on three fresh boots | Cold shared median **16.31 / 8.33 / 16.13 s**. Partial **9.70 / 5.93 / 9.75 s**. All 28 responses and all 80 target/draft files matched across the three arms. Zero Xids or worker restarts. | Proceed to native admission with the same benchmark headroom. The coordinated client holds only known matches. [Report](reports/peer-lifetime-round48.md) · [Receipts](results/agents/round48-prefix-replay.json) |

## Round 47 timing cold prefix sharing (2026-12-02)

| Experiment on the round 43 release | Measurements | Decision |
|---|---|---|
| Hold two known followers until the first agent produces output | Three cold shared-attachment waves finished in a median 8.06 s versus 16.00/16.04 s with immediate arrival. Median first output, including the wait, was 6.93 s versus 14.73/14.79 s. The run restored 98,304 additional rows per wave. Partial-restore wave 5.86 s versus 9.65/9.59 s. | The end-to-end saving warrants investigating the restore path. Keep round 43 as the qualified checkpoint. |
| Check greedy outputs, warm descendants and cancellation | Both controls agreed on all 30 completed tool responses. Four of nine cold first turns changed tool calls with coordination, as did their four warm repeats and one partial-restore response. After an early donor disconnect both followers completed on each boot. | Preserve the parity failure in the release criteria. Ordinary and already-warm inputs bypassed the client intervention. Native matching overhead and complete agent task quality remain unmeasured. |
| Compare persisted target and draft state | All 90 keys matched across the boots. At 49,152 rows the snapshot bytes agreed. Eight later target snapshots and eight DSpark sidecars differed, with the first differing stored target window at layer 1 in every case. | Compare uninterrupted and restored suffix execution before implementing production admission changes. [Report](reports/prefix-wait-round47.md) · [Timing and diagnostic receipts](results/agents/round47-prefix-wait.json) |
| Release followers on leader completion | Median 8.26 s versus 16.19 s for three cold shared waves, partial 5.97 versus 9.71 s. The one complete immediate control matched all 28 responses and all 80 persisted snapshot payloads. An isolated 49,152-row restore also matched all 12 first-output control responses. | Continue the bounded prototype after investigating the GPU fault. Long-generating leaders and unrelated active decoders remain untested. |
| Stability of immediate-arrival controls | A follow-up control crossed the 256 MiB guard during cancellation and was excluded. In the ten-wave retry, the final immediate control matched the first 18 responses, then host GPU 2 reported Xid 31 on the third cold wave. The coordinated arm finished all ten waves. The original release passed native and LiteLLM smoke tests after restoration. | **Open stability issue on the round 43 image.** Completion-based timing has one complete comparison control. No new checkpoint. [Timings, fault and comparison coverage](reports/prefix-wait-round47.md) |

## Round 46 cold prefix overlap in concurrent Pi edits (2026-12-02)

| Workload | Observed | Decision |
|---|---|---|
| Three concurrent Pi coding tasks, ordinary inputs | 31 model requests, 188,596 rows requiring prefill, zero pending matches. All three agents passed the held-out tests. | Prioritize measuring streaming stalls during independent foreground prefills. |
| Same tasks, same long repository attachment | 24 requests, 1,093,632 rows already restored, 98,304 additional matching rows out of 330,796 requiring prefill (29.7%). All three agents passed. | Revisit sharing completed checkpoints for deployments that repeatedly launch this kind of burst. Realized latency and throughput gains remain unmeasured. |
| Six paired replay waves | Cold shared reference 98,304 matching rows, partial restore 49,152, warm repeat zero. Ordinary requests and distinct session IDs both gave zero. All 16 responses agreed across boots on content hashes, usage and finish. | Retain the default-off admission counter for benchmarks. Round 43 remains the latest release. |

Historical proxy timestamps show overlapping request lifetimes. There were no identifiable agent requests on the explicitly named Rust routes in the interval, and no agent request bodies were retained to establish common cold prefixes. The round used private caches and exclusive GPUs after a routine host reboot interrupted the initial control before its first wave completed. [Report and limitations](reports/prefix-overlap-round46.md) · [Per-request and live-agent results](results/agents/round46-prefix-overlap.json)

## Cold prefix overlap screen (2026-12-02)

The six published edit prompts request different rewrites of the same module. Tokenizing the user text of `tools/edit_scaling.py`'s `prompt(start)` for starts 50, 110, 170, 230, 290 and 350 with the pack's `tokenizer.json` and special-token insertion disabled gave **25,575 identical leading tokens out of 25,595** in each. The harness checks for 25,625 prompt tokens including chat formatting. If all six arrive before any reusable snapshot exists, computing the shared 24,576-token checkpoint once could avoid **122,880 prefill rows**, about 80% of the six inputs. This arithmetic excludes snapshot and restore costs. End-to-end latency and the frequency of comparable production bursts are unmeasured. [Edit workload](../tools/edit_scaling.py) · [Checkpoint boundaries and admission](../src/model.rs)

The first requests in the three round 45 clean-build Pi captures shared 53,028 leading tokens of *user text*. Their system messages differed after two system-text tokens because the harness prepends a distinct session ID. The earlier difference in the rendered prompt prevents reuse of that common user text. The six-context long-decode benchmark also uses independent random inputs. Keep both as controls when testing a shared-prefix workload. [Pi capture setup](../benchmarks/pi-edit/trial.py) · [Archived workload description](reports/idle-prefill-round45.md) · [Independent-context client](../tools/long_ctx_decode.py)

## Round 45 idle prefill during agent tool calls (2026-12-02)

| Experiment | Measurements | Decision |
|---|---|---|
| Measure natural tool delays beyond the 32,768-token cap | Nine graded Pi sessions completed 69 matched tool returns across three Go tasks. Of 18 long returns meeting the generation threshold, three exceeded the 200 ms grace period. An ordinary session left 23 ms after grace. Two deliberately long-context sessions with cold Go build caches left 4.10 and 4.06 s. | Replay those builds and the third clean build as a below-threshold control. The share of ordinary production traffic with similar gaps remains unmeasured. [Natural tool timings](results/agents/round45-tool-gaps.json) |
| Raise the idle-prefill cap to 65,536 on the round 43 image | The flag-parser tool return improved from 1.886/1.876 s to 0.676 s, restoring 61,440 tokens instead of 49,152. The changed file write differed by one comment and both versions passed the public and held-out tests. A later shell call also differed. Self-update still restored 49,152 after 10,368 idle rows. In three waves of six unrelated foreground requests, p95 was 717 ms versus 492/466 ms. The two production controls agreed on all 35 frozen model responses and all 18 probes. | Keep the 32,768 cap and round 43 checkpoint. [Results and checkpoint lookup analysis](reports/idle-prefill-round45.md) · [Frozen replay and write grading](results/agents/round45-cap-replay.json) |

## Round 44 expert placement (2026-12-02)

| Experiment | Six-client measurements on the round 43 release image | Decision |
|---|---|---|
| Frozen 2% essay weighting, 448 cold experts replaced at the same per-GPU budget | Cold 401k prime 202.38 s versus 199.73 and 199.55 s in the adjacent production boots. Six essay waves 175.57 s versus 184.82 and 179.53 s. Prime plus essays 377.95 s versus 384.55 and 379.09 s. Median short-edit throughput 541.75 versus 545.87 and 543.52 tok/s. The third production boot completed the long workload in 375.79 s. | Keep the production plan. The 1.14 s lead over the faster adjacent control was smaller than the spread between production boots. [Round 44 measurements and output checks](reports/expert-placement-round44.md) |
| Coding-only counts with the same normalization, 70 cold experts replaced | Prime plus six essay waves 378.81 s, between the adjacent production controls at 379.09 and 375.79 s. Short edits 544.91 tok/s versus 543.52 and 543.76 tok/s. All five boots completed the trials without a GPU fault or request failure. | Keep round 43 as the latest checkpoint. [Per-request receipts and per-device diagnostics](results/decode/round44-placement.json) |

Across the two GPUs, the diagnostic runs recorded 73,041 warm essay slot fills with production placement and 64,251 with the 2% plan. Cold priming required 147,219 and 171,089 staging submissions, respectively. The two diagnostic boots matched on 34 of 36 essay outputs. [Per-device comparison](reports/expert-placement-round44.md#expert-transfers)

## Re-evaluation after round 43 (2026-12-02)

| Experiment revisited | New evidence | Decision |
|---|---|---|
| Static expert placement for a mix of coding and essays | A 2% essay weighting replaces 448 of 4,900 cold experts with the same pinned-slot count per GPU. In replay, essay decode routes to cold experts fell from 25.29% to 6.92%. Short-coding routes rose from 0.17% to 0.24%. Historical 50% weighting lost 5.5% on six-client edits with all 18 measured outputs matching. | Selected for the round 44 GPU comparison above. [Re-evaluation](reports/revisit-round43.md) · [Counts, frozen plan and historical GPU runs](results/decode/expert-placement-replay-20261202.json) |
| Idle prefill after tool calls | Of 85 completed tool-producing turns followed by another request in the saved Pi trials, one crossed the 32,768-token cap. Its next stream was incomplete and the tool delay is unknown. | Selected for the round 45 natural tool-gap capture and controlled replay above. [Pi and allocator findings](reports/revisit-round43.md#tool-return-latency) |
| Async scratch after long prompts | The fixed modes both passed the round 43 gate. The checked phase switch saved 11.45 s in six warm 401k waves, added 13.98 s on the prime and faulted on the next edit. | Keep the production mode. A long, continuously warm workload can justify comparing the two fixed modes. [Decision and measurements](reports/revisit-round43.md#async-scratch) |

## Cold prefill, round 2 (2026-11-27)

Cold TTFT, fresh seeds. Controls per row are the runs immediately before/after. Raw: [`results/prefill/cold-round2-20261127/`](results/prefill/cold-round2-20261127/)

| Experiment | Setting | 16k | 60k (2 prompts) | 196k | Verdict |
|---|---|---|---|---|---|
| Direct peer copy of the layer-20 residual/mix (was a host bounce at 5 GB/s) | `WW_TP2_PEER_BOUNDARY=1` | 3.25 vs 4.11/3.54 s | 11.12, 10.45 vs 12.01, 12.14 / 11.80, 11.88 s | 39.82 vs 43.06/43.85 s | **Kept** (source of the `pb-*` runs). The copy is now completed before return, see the crash fix below |
| Async pinned upload of TP2 rank-group descriptors | `WW_RECIPE_ASYNC_META=1` (code default) | 3.10 vs 3.42/3.20 s | 11.70, 11.06 vs 11.06, 11.28 / 12.01, 10.66 s | 38.12 vs 39.21/39.42 s | **Kept**: gains at 16k/196k, flat at 60k |
| Overlap Engram gathers with GPU work in prefill | `WW_OVERLAP_PREFILL_ENGRAM=1` | 3.38 vs 3.33/3.17 s | 11.11, 11.33 vs 11.71, 13.48 / 10.62, 10.47 s | 39.76 vs 39.68/40.50 s | Flat; left off |
| 24 rayon threads for prompt routing/Engram (was 12) | `RAYON_NUM_THREADS=24` | 3.22 vs 3.31/3.47 s | 10.63, 10.94 vs 12.10, 11.08 / 10.56, 10.40 s | 37.12 vs 40.36/40.75 s | **Kept**. Routing 92 → 78 ms/chunk |
| Counting sort of routes by expert (was a serial comparison sort per layer) | code (`sort_by_expert`) | 4 prompts: median 3.08 vs 2.98/2.88 s (samples 2.80–3.64) | 10.40, 10.66 vs 10.63, 10.81 / 10.49, 10.26 s | 37.65 vs 37.98/38.74 s | **Kept**: identical output, routing 70 → 50 ms/chunk; 16k inconclusive (first-request noise) |
| Fill rank-shard staging slabs from 8 rayon tasks (was one thread) | `WW_TP2_PARALLEL_STAGE=1` (default) | 4 prompts: median 3.11 vs 2.96/3.03 s | 10.69, 10.45 vs 10.30, 10.59 / 10.04, 10.08 s | 37.54 vs 39.48/43.77 s | Kept (small, identical output). Did not shorten slot acquisition: the copy is bound by NVMe page faults, not memcpy |

Per-chunk host split after these (`WW_PREFILL_TIMING=1`, 8,192 rows): ~1.15–1.35 s total; router wait (GPU attention/dense on GPU 1) ~480 ms; rank groups 245–430 ms; collect ~110 ms; routing ~50 ms; Engram 50–80 ms. Inside rank groups, 150–500 shard uploads per chunk cost ~0.9–1.1 ms each to fill (page faults from NVMe) plus ~0.35–0.5 ms of `cudaMalloc` while the cache grows. The final <128-row tail chunk costs ~650 ms because it is the first small-batch MoE step and must upload full-format experts.

Page cache: expert shards (1–46) total ~239 GB and Engram (47–48) ~110 GB, against ~230 GB usable page cache. During this session Engram was ~96% resident and expert shards 42–89%.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Engram random-access hint, i.e. keep Engram on disk and leave page cache to experts | `WW_ENGRAM_RANDOM_READ=1` | From a dropped page cache, six cold 60k prompts each: converged 14.0 s vs 10.6 / 12.3 s controls; Engram resident 45 vs 102 / 101 GiB, experts 126 vs 124 / 126 GiB | **Rejected**: Engram gathers are synchronous; random NVMe reads cost more than readahead pollution |
| Pinned host expert tier (L2 for rank shards, LRU, direct DMA) | `WW_EXPERT_HOST_TIER_GIB=48` (prototype, code removed) | 60k 65.6 s / 16k 9.5 s vs 14.1 / 2.4 s (prefix off); **0 tier hits**: every shard upload in a fresh process is a first use, the GPU cache never fills during one prompt; fills into new pinned memory ~4 ms/shard | **Rejected**. Would only matter for re-misses in a long-running server; revisit with a long-running benchmark |
| Preload the encoder layers' rank shards at startup | `WW_TP2_PRELOAD_LAYERS=20` | 16k 7.48 vs 5.31 / 4.27 s; 60k 16.15, 14.63 vs 14.48, 13.09 / 11.60, 10.43 s; 196k 46.04 vs 46.59 / 40.18 s; startup +27 s (7,680 shards, 51 GB per GPU) | **Rejected**: reading 102 GB through page cache at startup evicts Engram pages |

Protocol notes: (1) page-cache state carries over between arms and dominates TTFT after anything that drops or floods it. Bracket with controls, and after such a run re-warm with a few prompts before measuring. (2) `tools/cold_prefill.py` seeds must differ per arm: the disk prefix tier survives restarts and a reused seed restores instead of prefilling. (3) The first 16k sample after start is noisy (±15%); use four samples for 16k decisions.

Profile that motivated these (60k cold, mid-prompt, 3.7 s window): neither GPU ran a kernel 55% of the time; GPU 2 was busy 16% (decoder pruning skips layers 21–39 on most chunks). Main-thread CPU with both GPUs idle 772 ms; per-layer router waits 1.24 s; host bounce of the layer-20 activation ~470 ms; TP dense peer traffic 25.9 GB / 479 ms; TP2 descriptor copies 6,350 sync calls / 708 ms.

## Prompt index selection (2026-11-28)

A late-window Nsight capture of a cold 196k prompt (round 7) put index score/select at 46–55% of GPU kernel time, dominated by cub `DeviceSegmentedRadixSortKernel` (~1.17 s of a 3.67 s window per GPU; scoring ~125 ms). Both candidates below already existed with fixture coverage but had never been qualified end to end. Fresh process per arm, random cold seeds, round-7 image. Cold columns are 16k / 60k / 60k / 196k TTFT in seconds.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Sampled-threshold exact top-512 | `WW_PREFILL_SAMPLED_TOPK=1` | Parity hashes identical (60k, 16k, prefix tiers off). Cold 2.97 / 8.86 / 7.91 / **27.87** vs controls 2.62 / 8.71 / 7.90 / 34.24 and 2.53 / 8.50 / 7.94 / 31.74. After a C6 run: 196k 32.17, 30.29 vs 36.72, 34.81. C6 556.3 vs 552.6–554.6; C4 536.2 vs 533.0–535.6. Repro (11k fresh) 6/6 clean | **Kept**, live 2026-11-28 |
| Batched 4-query MQA index scorer | `WW_PREFILL_BATCHED_MQA=1` | Alone: 196k 33.10 (inside control range). With sampled: 196k 26.59 / 29.21, 16k ×4 means 2.41 / 2.45 vs 2.54 / 2.46, C6 554.8. Parity identical, but it changes the prefix namespace (invalidates every stored snapshot on deploy) | Not deployed: gain over sampled alone is within noise; revisit with more 196k samples |

Finding, not caused by either flag: **cold prompts after a C6 edit run are slow**. 16k takes 7.5–9 s instead of ~2.5 s, 60k 14–17 s, and the 11k warm-up 14–54 s instead of ~9 s. Reproduced with control settings 2/2 and with the candidates 5/5. Cold A/Bs must not follow a C6 arm unless every arm does.

Cause: the page cache cannot hold the 322 GB pack in 246 GB of RAM. Measured with `fincore`: after cold prompts, Engram is 99–101 of its 104 GiB resident and experts ~125 GiB. After one C6 run, Engram drops to 23–27 GiB and ~70 GiB of the cache ends up free. The next prompts read Engram rows back as random NVMe reads. With free RAM at the start (87 GiB) a C6 run evicted nothing. The slowdown is the warm-server first-prompt slowdown below: production decodes between long prompts.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Re-charge cached pack pages to the live container's cgroup at startup (drop and re-read every resident run). After a restart, `system.slice` held 230 GiB of file pages charged to dead cgroups and 0 to the running container | `WW_PAGECACHE_ADOPT=1` (prototype, code removed) | Ownership moved (container 227–230 GiB, ~20 s at startup, synchronous). C6 still dropped Engram 101 → 27 GiB; 16k after C6 8.4 / 9.0 s, 60k 15.6 s. A background variant lost ~60 GiB while it ran | Rejected: the dead cgroup was not the cause |
| Lock the Engram tables (103 GiB) with `mlock` from a background thread | `WW_ENGRAM_MLOCK=1` + `ulimits: memlock: -1` | Engram stays at 103 GiB; C6 drops experts 120 → 81 GiB instead. After C6 (×4): 16k 5.2–6.4 s, 60k 12.2–12.9 s, 196k 30.3–31.7 s vs 7.5–9.0 / 15.3–16.3 / 30.9–34.7 s unlocked. Fresh state (after a cold run): 3.52 / 10.29 / 9.88 / 31.6 s vs ~2.5 / 8.5 / 7.9 / 28–31 s. First prompt after C6 is still 39–47 s either way. C6 553.6 / 552.4, repro 6/6 clean. Available RAM 233 → 128 GiB | Trade-off: helps after decode, costs ~1–2 s fresh; not deployed (decision pending) |

Next idea: prompt shards are streamed from the page cache even for experts resident in GPU slots, so the host keeps a second copy of the ~176 GiB in VRAM. Deriving prompt shards from GPU-resident full slots (shard-from-full, −2% when the page cache was warm) would let those pages go and the rest of the pack would fit.

## Prompt shards from GPU-resident experts (2026-11-29)

Residency census (`WW_RESIDENCY_CENSUS=1`, `fincore`): routed experts total 190.5 GiB; right after a C6 decode run the GPUs hold 12,168 of 15,360 experts as full slots (151 GiB, 108 GiB of it also in the page cache) while the 3,192 host-only experts (39.6 GiB) are 2.0 GiB cached and Engram 23–27 of 104 GiB. Prompt rank shards were staged from the host for every expert, including the 79% already in VRAM; both formats cannot coexist (full ≈ 95 GiB per GPU, rank ≈ 95 GiB per GPU), so each 8k chunk re-streams ~100 GB of shards per GPU. Measured peer bandwidth between the two cards: 54 GB/s one way, 105 GB/s both ways; a 6.9 MB peer push 129 µs; a 2.2 MB strided device cut 2.7 µs.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Cut rank shards from resident full slots: own GPU by device copies on the null stream; peer GPU via a builder stream (temp shard, one peer push, events both ways) with the layer's full slots protected from eviction while its rank threads run | `WW_TP2_SHARD_FROM_FULL=1` | Parity hashes identical; 0 byte mismatches over ~14k GPU-built shards (`WW_SHARD_VERIFY`); repro 6/6. Warm-server means of 3 pairs, off → on: 11k 13.3 → 12.9; **16k after decode 18.1 → 10.9 s (3/3)**; 60k 17.8 → 19.2, 11.6 → 11.1; 196k 30.2 → 30.5; sequence 77.7 → 71.7 s (−8%). First chunk after decode: ~9,100 of ~11,100 shards from VRAM, tp2_ranks 7.1–9.2 → 1.4–1.9 s, chunk 12.5–14.5 → 5.0–7.5 s; Engram (5 s, NVMe rows) now dominates it | **Kept**, default, live as `tp2-round9-20261129` |

## Prompt attention host time (2026-11-29)

NVTX sub-ranges inside prompt attention (round 13, steady 196k chunks, 4.05 s window): `attn_core` (index selection, FlashInfer attention, peer mirrors) is 6.6 ms of the 7.1 ms per layer with the GPUs 84% / 72% busy; `attn_out` 0.28 ms, `attn_kv` 0.02 ms. The attention host time is launch work over GPU-bound kernels, not a blocked host; the idle share is ~1 ms per layer spread over many launches. No single lever; closed. In the same capture the rank threads' `acquire` phase (host-staged shard misses, ~34 per chunk at ~2.5 ms each) ran with the GPUs 24% busy, so prefetching the next layer's missing shards on a side stream remains the largest prompt-side item (~8%).

## Decode: two interleaved micro-batches (2026-11-29)

C6 decode profile on round 12 (NVTX): GPUs 44% / 53% busy; the host spends 1.07 ms per layer waiting for the router logits and 0.28 ms routing, with ~30 rows per step. Design: [docs/notes/decode-pipelining.md](../docs/notes/decode-pipelining.md). Implemented as `forward_layers_lanes`: the decode batch is split into two lanes by session; per layer both lanes' attention is queued before either lane's MoE, so one lane's router read-back overlaps the other lane's kernels.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Two-lane decode | `WW_DECODE_PIPELINE=1` (code kept, default 0) | First run faulted (`error 719`): the peer expert staging buffer was freed after syncing only the peer stream while the other lane's collect copy on the primary stream could still read it (single-batch decode always had a step boundary in between). Fixed in `ds_moe_peer_stage` by draining both null streams before the free (kept). With the fix: no fault, **content hashes identical to the single batch (6/6 prompts)**, but **C6 479.6 tok/s vs 556** (waves 474–486 vs 550–560) | Rejected: two half batches double the per-layer fixed costs (expert groups, router syncs, peer begin/end, launches) and that outweighs the overlap at ~30 rows per step |

Reading: decode is bound by per-layer host work that scales with the number of batches, not rows. The lever is to take the host out of the per-layer loop (GPU-resident routing and expert dispatch with a host fallback only on cache misses), not to add batches.

## Prompt chunk size (2026-11-29)

Fresh-process arms on round 12 (`--chunk-size`), two per size. Larger chunks need ~1.5–2× the activation and S8B scratch memory, which comes out of the expert-shard cache: the 12k arms re-streamed ~1,000 halves on their first chunk.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| 12,288-row chunks | `WW_PREFILL_CHUNK=12288` | 16k 9.09 / 3.19 s, 60k 12.0 / 9.1 and 9.6 / 8.4, 196k 27.2 / 27.5 s vs 8k: 16k 2.46 / 6.00, 60k 8.1 / 8.8 and 7.5 / 7.8, 196k 24.1 / 24.8 s | Rejected |
| 16,384-row chunks | `WW_PREFILL_CHUNK=16384` | Second arm completed: 16k 4.22, 60k 10.5 / 8.5, 196k 26.3 s (no gain over 8k). First arm: 16k 2.62, 60k 9.05, then **`CUDA updating attention window failed with error 719`** with an Xid 31 (CE write fault, `FAULT_PDE`, GPU 1) on the second 60k prompt, event-ordered copies off. Same fault class as the round-6/11 peer-copy faults but on the attention window path, so that class is not unique to the TP2 copies; wide chunks have faulted before (ledger: 512-token direct-peer, staged wide batches) | Rejected: faults; 8,192 stays |

## Expert-cache capacity check: pool reclaim churn (2026-11-29)

NVTX-attributed Nsight profile of steady 196k chunks (round 11): GPUs 17% busy during the rank threads' acquire phase, 22–30% during collect, 0–7% during broadcast, and GPU 2 48% during the owner's router wait (dense work runs on the owner only). Sub-timers then split the per-chunk host cost of the expert pass: slot hits 5.7 ms, misses 84 ms (39 uploads), descriptors 2.8 ms, and **`capacity()` 238 ms**, of which `reclaim_rank_headroom` 234 ms (40 reclaims per chunk, ~6 ms each; the free-VRAM query itself 3 ms). Mechanism: the rank-shard cache grows into memory counted as reclaimable from the transient buffer pool, the pool re-allocates its buffers for the next layer, free VRAM dips under the 4 GiB headroom, and the next layer's check frees the pool buffers again (a device sync per layer).

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| No pool reclaim in the prompt rank-shard capacity check (shortfalls evict a shard instead; decode keeps the reclaim) | `WW_RANK_RECLAIM=0` (new default; 1 restores) | Parity hashes identical. Fresh-process pairs, on → off: 196k 27.17 / 27.11 → 24.87 / 23.74 s; 16k and 60k flat; steady chunk 1,045 → 957 ms (−8%), reclaim 214 → 0 ms, uploads 51 → 34 per chunk. Warm-server pair: 16k 4.40 → 4.74, 60k 13.2 / 10.5 → 12.0 / 9.7, 196k 29.3 → 27.8 s | **Kept**, default, round 12. Fresh-process 196k gate 3/3 clean |

## Static expert placement, phase 1 (2026-11-29) — [design](../docs/notes/static-expert-placement.md)

vLLM's cold set (5,296 experts, 65.7 GiB) is copied into pinned, portable host memory at startup (30–36 s with a warm page cache); wide prompt groups then read those experts from pinned memory over PCIe instead of uploading them into slots (`WW_COLD_PLAN`, `WW_COLD_PROMPT=1`, S8B kernels `WW_RECIPE_PREFILL=1`).

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Cold experts read over PCIe on the main stream (serialized behind the hot group) | `c46-cold1`, tails after a six-client wave; 32k–196k with the full-slot path for every length | Correct (needles found, no faults) but far slower: tails 1k / 2k / 4k / 8k / 12.7k / 16k = 1.96 / 2.54 / 4.10 / 6.68 / 8.18 / 9.02 s vs the same image with the pinned plan but uploads 1.58 / 1.84 / 3.03 / 4.69 / 5.31 / 5.64 (both worse than round 18c's ~0.6 / 0.8 / 1.3 / 2.5 / 3.4 / 4.2: pinning 70 GB shrinks the page cache the LFU churn still depends on); 32k / 64k / 128k / 196k 24.6 / 32.0 / 56.6 / 84.3 s. The S8B GEMM over PCIe-resident weights is latency-bound and must overlap with the hot group, as vLLM's SM-budgeted side stream does | Rejected as is |
| Same, cold experts' S8B kernels on a non-blocking side stream capped at 64 CTAs next to the hot group | `c46-cold2` | Tails 1.59 / 2.43 / 3.89 / 6.48 / 8.38 / 9.23 s vs 1.64 / 2.00 / 3.05 / 4.78 / 5.52 / 5.07 with the cold set uploaded instead: no overlap gain. An 8,192-row chunk showed 2,471 cold layer-experts (16 GB per GPU) taking ~3 s on the side stream — ~5 GB/s effective: GEMM tile loads over PCIe are latency-bound regardless of stream placement | Rejected; DMA staging ring next (the copy engine streams pinned memory at PCIe rate, the kernels then run from VRAM) |
| Phases 1–3 together: pinned static hot set (10,064 experts, 62.4 GiB per GPU, loaded in 36 s), cold experts DMA'd from pinned memory into a 256-slot VRAM ring on a copy stream and run with S8B from VRAM on the side stream, full-slot path for every prompt length, vLLM's 34% cold plan | `c46-cold4`, `WW_HOT_PIN=1 WW_COLD_PROMPT=1 WW_FULL_TAIL_ROWS=524288 WW_MOE_CACHE_GIB=82`, live server after a six-client wave | **Zero expert uploads** per chunk (2,420 cold layer-experts per 8k chunk staged through the ring); tails 1k–16k 0.59 / 0.89 / 1.48 / 2.57 / 3.44 / 4.04 s (= round 18c, now independent of the page cache); 32k 7.2 s (TP2 after decode 9.5–10.3) but 64k 12.9, 128k 25.0, 196k 37.7 (TP2 9.8–10.9 / 18.0 / 26–27): an 8k chunk is 1.54 s = attention 111 + router/dense wait 443 + routes 58 + Engram 99 + experts ~735 ms, the expert phase dominated by 16 GB per GPU of cold DMA; correct outputs, no faults, decode after 461 tok/s | Mechanism works; the 34% cold share is too large for us — local plan (18% cold) next |
| Local plan from our own counts (`tools/make_plan.py`, 4,300 coldest experts = 0.08% of decode and 0.27% of prompt routings; hot set 11,060 = 68.5 GiB per GPU, loaded in 45 s) | `plans/cold-local.json`, `c46-cold5` | Boot: a 2,760-expert plan left ~3 GiB of cache room and a wide draft group ran out of evictable slots ("no evictable expert slot") → eviction shortfalls made non-fatal, plan widened to 4,300. Live server after a six-client wave: tails 0.66 / 1.43 / 1.66 / 2.63 / 3.28 / 3.68 s; 32k 6.08 (TP2 after decode 9.5–10.3), 64k 10.75 (9.8–10.9), 128k 20.77 (18.0), 196k 32.19 (26–27); decode wave after 508 tok/s (455–470); zero uploads, ~470 cold layer-experts per 8k chunk through the ring. An 8k chunk: 1.25–1.38 s, expert phase ~550 ms vs TP2's ~300: the peer ships rows × H (~500 MB) back every layer | Better ≤64k and for decode after prompts; 128k–196k still behind |
| Peer pre-reduces its rows per token before the collect (batch × H crosses instead of rows × H; deterministic, K-sum order changes) | `WW_PEER_REDUCE=1`, `c46-cold6`, same plan | Tails 0.63 / 0.99 / 1.60 / 2.50 / 3.14 / **3.31** s; 32k **5.54**, 64k **9.53**, 128k 17.83, 196k 27.90 s (TP2 after decode: 9.5–10.3 / 9.8–10.9 / 18.0 / 26–27); decode wave after 502 tok/s; 8k chunk 1.10 s (expert phase ~500 ms); correct, no faults | Break-even at 196k after decode, better below |
| Same, fresh process (cold.sh, 2 pairs vs round 18c) | `c46-cold6` | 16k 2.6 / 6.1 vs 4.7 / 4.6 s; 60k 8.5, 8.3 / 11.7, 8.9 vs 9.4, 8.7 / 9.0, 8.0; 196k 27.6 / 27.6 vs 25.3 / 24.7. The slow second-arm 16k / 60k is Engram: the 147 GB hot-set load evicts the Engram tables from the page cache and the first prompts read them from NVMe (`engram_ms` 440–570 per chunk) → startup loads now drop their checkpoint pages (`c46-cold8`) | 196k fresh +10% |
| Nsight capture 45 s into a profiled 196k prompt on the static layout | `c46-cold8`, `WW_NVTX=1` | The 6 s window held no kernels, only 2,244 host-to-device copies (15 GB) and slot-table updates. Misread at first as draft-expert thrash; it was the **startup hot-set load** still running: under Nsight the uploads run at ~5 GB/s per GPU, `/health` answers before the model is loaded, so the capture started during the load and the "profiled prompt" (68–102 s) mostly waited for it. Drafter experts were pinned anyway (harmless) | Profiling protocol fixed: wait for `serving` in the log before the warm-up |
| Drafter experts pinned on both devices (5 GiB each), plan 4,900 cold (0.17% of decode, 0.54% of prompt routings), cache 80 GiB | `c46-cold9`, live server after a six-client wave | Tails 0.66 / 1.00 / 1.57 / 2.58 / 3.22 / 3.53 s; 32k 5.97, 64k 10.22, 128k 18.97, 196k 28.54 s; decode wave after 496 tok/s — same as `cold6` within noise (the thrash the profile saw was mostly induced by profiling); 8k chunk 1.13–1.19 s, expert phase ~515 ms vs TP2's ~300 | Still +5–8% at 196k |
| Nsight capture of steady 196k chunks on `c46-cold9`, production stopped, capture gated on `serving` (the three earlier captures ran next to the live production container and recorded its VRAM-starved hot-set load) | 5.8 s window ≈ 100 MoE layers | GPUs busy only 39% / 31% (kernels) + 14% / 13% (copies); per layer the host spends 17 ms in `ep_groups` with the GPUs half idle because the full-slot path runs **~95 S8B groups per device per layer** (`MAX_GROUP_ROWS`-sized groups, ~8 launches + a descriptor upload each) where TP2 runs ~12 groups of 2,048 rows; S8B `dof_gemm` 6.8 / 7.5 ms per layer per device, attention 2.3 ms, dense CUTLASS 2.0 / 1.1 ms; peer traffic 412 MB 0→1 and 237 MB 1→0 per layer at 51–54 GB/s (x + reduced sums + TP-dense, same as TP2's), cold ring DMA 137 MB per layer at 46 GB/s. The expert phase is launch-bound, not copy-bound | Next: one group per device per layer for the S8B path (grouping does not change its arithmetic) |
| One S8B group per device per layer on the static layout (`c46-cold10`) | live server after a six-client wave | Tails 1k–16k **0.33 / 0.41 / 0.73 / 1.29 / 1.76 / 2.32 s** (round 18c ~0.6 / 0.8 / 1.3 / 2.5 / 3.4 / 4.2); 32k **4.49**, 64k **8.44**, 128k **16.38**, 196k **24.95 s** (TP2 after decode 9.5–10.3 / 9.8–10.9 / 18.0 / 26–27); decode wave after 487 tok/s; 8k chunk ~1.05 s with the expert phase down to ~120–130 ms (router/dense wait 475, attention 110, Engram 55); correct, no faults, zero uploads | Beats the TP2 path at every length after decode |
| Same, fresh process (2 pairs vs round 18c) and C4 / C6 | `c46-cold10` | Fresh 16k 2.1 / 2.3 vs 4.4 / 4.3 s; 60k 7.5, 7.5 / 7.8, 7.6 vs 9.0, 7.9 / 8.9, 8.5; 196k 24.6 / 24.8 vs 25.0 / 23.9 — equal or better. **But decode C4 522 / C6 534 tok/s vs 605 / 574.** Bisect (C4, 4 waves each): pinned hot set + cold plan with TP2 prefixes and `WW_RECIPE_PREFILL=0` → 605 (pinning is free); `WW_RECIPE_PREFILL=1` alone with TP2 prefixes and no plan → 520; pool-slack accounting in `capacity()` and unmapped pinned memory changed nothing. The recipe flag is part of the prefix tier's cache key, so those runs restored the 25.6k prefixes from entries earlier full-path runs had stored: the C4 edit outputs differ from every TP2-based run (0 / 4 hashes), draft acceptance 0.82 vs 0.86 → fewer tokens per step. The full-slot prompt path's KV is numerically different enough to cost ~14% decode on this benchmark; whether that is drift (sum order, S8B width) or a defect is being checked with a same-prompt greedy comparison | Open — blocks deployment |
| Static layout numerics bisect (same 6.2k-token prompt, greedy 400 tokens, prefix tier cleared, each arm a fresh boot; `qcmp.py` vs the TP2 output) | `c46-cold14`–`c46-cold16` | Bit-identical to TP2: full-slot S8B prompt path without a plan (`project4`), with S8B at full width (`s8bnored4`), with peer pre-reduction (`s8bred4`), and **cold plan loaded without the hot pin** (`planOnlyPinnedUpload`: cold experts uploaded from the pinned copies during prompt and decode). Diverging after 127 identical characters (same point every time): the full static config (`qual-full-1`), small groups, whole groups, plan + hot pin with `WW_COLD_PROMPT=0` (`pinNoCold`), and hot pin with cold uploads forced from the checkpoint (`pinMmapUpload`). So the S8B width, the peer reduce, the ring and the pinned cold copies are exact; the hot-set preload (`load_hot_set`) is the sole source. Next: byte-verify the preloaded slots (`WW_HOT_VERIFY`) and preload without the pin flag (`WW_HOT_PIN=2`) | Open — blocks deployment |
| Static layout numerics, continued | `c46-cold16` | Preloaded slot bytes verified against fresh uploads: 1,046 of 10,460 checked, 0 mismatched. Preload without the pin flag (`WW_HOT_PIN=2`) diverges identically. All seven preload + full-path arms are byte-identical to each other; preload + TP2 prompt path and preload + host-side decode dispatch each give a third and fourth output. So the data is right and the result depends on what is resident when the request runs, not on the static layout code. A warm production-config server (one 7.3k-token request first) also differs from the fresh baseline (common prefix 158 chars). Fresh-boot bit-identity was the wrong yardstick; still open: why residency changes the arithmetic | Open — investigating |
| Residency matrix on the fixed build | `c46-cold19` | Four output classes for the same greedy request, each reproduced exactly across runs and configs: fresh boot (TP2 config, with or without zero-filled transients, full-slot S8B path, plan without preload) = class A; **warm production-config server** (one other request first) = preloaded hot set with the legacy `project` prompt kernels (`WW_RECIPE_PREFILL=0`) = class B; preloaded hot set with the S8B prompt kernels (the static layout, pinned or not, whole or small groups) = class C; static layout with host-side decode dispatch = class D (shares 799 chars with C). `WW_TP2_SHARD_FROM_FULL=0` changes nothing (a 6.2k-token prompt never builds rank shards: it runs the full-slot tail path). No `resident skip` in any run. So production itself answers as class B, not A; the static layout differs from warm production only by the prompt kernel family. Next: same-process test (fresh request, then the same request with the prompt KV restored from the prefix tier) to tell prompt-side from decode-side arithmetic | Open — investigating |
| Same-process prompt reuse | `c46-cold19` | Fresh boot, request → class A; the same request again on the now-warm server with the prompt KV restored from the prefix tier (6,208 of 6,210 tokens reused) → **class A again**, byte-identical. Decode arithmetic therefore does not depend on residency; the prompt-phase computation does (a fresh prompt that uploads ~60 GiB of experts while it runs takes ~30 s, a resident one ~2 s). Same kernels, same descriptors, same bytes, different result → a timing-dependent ordering somewhere in the prompt path (dense/attention peer transfers or expert kernels), not a numerics property of either layout. Next: `WW_DEBUG_SYNC=1 WW_GPU_DISPATCH_SYNC=1` on a fresh and a preloaded run — if both collapse to one class, the race is confirmed and the stage list localizes it | Open — investigating |
| **Residency question resolved** | `c46-cold19`–`c46-cold21` | Layer-boundary syncs and `CUDA_LAUNCH_BLOCKING=1` change neither class, so there is no race. Per-layer activation checksums: attention in layer 0 is identical in the fresh and the preloaded run; the layer-0 **MoE output already differs** (sums −6.0498e4 vs −6.0507e4). Per-group launch trace of layer 0: the fresh run launched only the decode groups (6 rows) through `run_group` — its prompt went through the **TP2 rank-shard path** because no expert was resident in full format yet (`tp2::eligible` prefers full slots only when they are there); the preloaded run ran 271 full-slot groups of 256 rows (legacy `project` kernels, 16-row jobs, split-K 8). Three kernel families, three legitimate fp results: TP2 shards (class A, fresh boot), full-slot `project` (class B, warm production), full-slot S8B (class C, static layout). None is a defect; a warm production server is already class B. Conclusion: the prompt-path kernel family, not residency per se, decides the arithmetic; the earlier decode comparison against KV from a fresh-boot TP2 baseline compared different arithmetic. Decode is now being re-measured warm-vs-warm (`dab.sh`, prefix tier cleared per arm, ABAB) | Closed (no defect) |
| Decode A/B, equal state (`dab.sh`: prefix tier cleared per arm, 7 waves C4 then C6, median of waves 2–7) | `c46-cold21`, `tp2-round18d` | Production config on the current source: C4 471 / 480 / 485, C6 461 / 486 / 465 (three rounds). Production image 18d, same protocol: 484 / 475. **Static layout: C4 503 / 503, C6 547 / 542** (two rounds). So with equal starting state the static layout decodes 4–5 % faster at C4 and 13–17 % faster at C6, and the current source is not slower than 18d. The historical 605 / 574 were measured with the shared `~/.cache/ds4-flash-rs/prefix` tier (1,707 entries, 64 GiB) already holding the benchmark prefixes; the earlier "522 vs 605" compared a static arm whose prefix namespace was empty against a baseline that restored stored prefixes. Open: why the stored prefixes decode ~25 % faster than freshly computed ones (`dab3.sh` reruns both arms against the persistent directory) | Static layout faster; investigating the 600 gap |
| The 600 gap explained; raw decode A/B | `tp2-round18d`, `c46-cold21` | 18d against the persistent prefix directory: 601 / 572 (the historical numbers); the static layout against it: 518 / 538 (its prefix namespace is separate, so it computes fresh KV). Per-row comparison of the 18d runs: with the stored prefixes the model writes 1,261 bytes of reasoning and 3,738 bytes of code per edit, with fresh prefixes 2,044 and 3,036 — the stored-prefix continuations are code-heavier and draft at far higher acceptance. The gap is output text under a different arithmetic class, not engine speed. **Raw decode without the drafter** (`WW_DRAFTER=none`, equal state): production config 328.4 / 359.7, static layout **337.5 / 391.8** (+3 % C4, +9 % C6). The static layout has no decode regression on any equal-state measurement | **Kept — proceed to the 196k gate** |
| **Round 19 gate and deployment** | `tp2-round19-20261129` (= `c46-cold21`, source `HEAD`) | Ten fresh-process cold ~196k requests: 10 / 10 clean (no Xid), all needle checks passed, first token 26.05–26.7 s (35.5 s on the first boot after the benchmark churn; round 18c measured 23.9–25.3 on a warm page cache). Deployed via `model-cli sync` + `switch`; hot set (10,460 experts, 64.7 / 65.0 GiB per GPU) and cold plan loaded, request through LiteLLM verified | **Deployed** |
| Full native vs vLLM set at GPU base state (600 W, no clock lock; CPU cap 180 → 225 W made no difference) | `tp2-round19`, vLLM recipe | Same session, same order. Decode: code edit 260 / 475 / 481 vs 253 / 497 / 547 (1/4/6 clients), 28k agentic 271 / 475 / 487 vs 269 / 484 / 546. TTFT: tails 0.28 / 0.42 / 0.67 / 1.26 / 1.82 / 2.43 vs 0.40 / 0.61 / 0.96 / 1.45 / 1.90 / 2.34 s; after decode 32k–196k 4.6 / 8.9 / 17.3 / 25.8 vs 3.7 / 6.6 / 12.0 / 16.5 s; fresh 16k / 60k / 196k / 505k 2.1 / 7.8 / 26.7 / 73.5 vs 1.3 / 4.7 / 14.9 / 38.6 s; six × 404k 335 vs 287 s. Control at the same state on the persistent tier: 18d 573 / 544, round 19 493 / 512 (stored-prefix output class, see report). Native leads only short agent-turn tails; vLLM leads long prompts 1.6–1.9x and C6 decode 12 %. Report: `reports/vllm-comparison-base-state-20261129.md` | Recorded; long-prompt path and C6 decode are the next targets |
| Long-prompt profile of the static layout (fresh 196k, `WW_PREFILL_TIMING=1` + nsys 4 s mid-prompt) | `tp2-round19` | Per 8k chunk ~1.0–1.1 s: host sees moe 700 ms (of which router_wait 616 — waiting for the GPU), attention 160, engram 40–170, routes 50. Kernels: dev0 busy 51 %, dev1 38 %; `dof_gemm` (S8B experts) only 15 % of the window, attention ~15 %. Copies: dev0 H2D 13.3 GB (cold-expert staging, ~1,000 slots of 13 MB per 4 s at 25 GB/s), P2P 26 + 36 GB (activations: 168 MB fp32 x to the peer and the reduced output back per layer, plus TP-dense wire), copy-only time 21 % / 20 %. Idle: dev0 28 %, dev1 42 %; both fully idle 11 % (host bubbles), dev1 idle while dev0 computes 20 % (the owner alone does router, shared, Engram, residual). Inter-chunk gaps 4.4 % (one 680 ms gap = synchronous prefix store: D2H + SHA-256 + file write) | Targets: host round trip per layer, peer copy volume, owner/peer balance, async prefix store |
| GPU router on the full-slot prompt path (`WW_GPU_ROUTER_FULL=1`) and Engram overlap (`WW_OVERLAP_PREFILL_ENGRAM=1`), fresh boots | `c46-cold22` | 60k / 196k: control 9.27 / 25.81 s; router 8.79 / 24.49; Engram overlap alone 8.98 / 25.64 (flat: the wait moves into router_wait); both 8.56 / 24.50. Needles found | **Kept — deployed as round 20** |
| Prefix tier: disk persist (SHA-256 + file write) on a background thread | `c46-cold23` | The store at each checkpoint idled both GPUs ~0.6 s (one 640–680 ms inter-chunk gap per request plus smaller ones; 4.4 % of a 196k prompt). Fresh 60k / 196k: 8.35 / 23.78 and 8.41 / 23.66 vs 8.56 / 24.50 | **Kept — deployed as round 20b** |
| Half-precision peer staging of the S8B prompt activation (`WW_HALF_STAGE=1`): the owner rounds x to half once (what `recipe_rows` did per group) and stages 84 MB instead of 168 MB per layer | `c46-cold24` | Fresh 60k / 196k: 8.15 / 23.68 and 8.12 / 22.87 vs 8.35 / 23.78 and 8.41 / 23.66. Output byte-identical to the GPU-router path (`halfQ` == `routerQ`). The GPU router itself (round 20) moved the full-slot prompt output class (diverges from the CPU-router static class after 333 characters: float intrinsics vs libm in the score), the same kind of difference as between the kernel families | **Kept — deployed as round 20c** |
| Whole-layer prompt group sliced at expert boundaries (`WW_PROMPT_GROUPS=N`): the GPU starts on slice 1 while the host builds the rest | `c46-cold25` | Fresh 60k / 196k: N=1 8.11 / 22.90; N=2 8.04 / 22.69; N=4 7.96 / 22.07 and 7.94 / 22.91; N=8 7.93 / 22.06. 196k varies ±0.5 s between runs; 60k gains ~2 % | **Kept (N=4) — round 20d** |
| Collect copy on a transfer stream for prompt layers (`WW_XFER_COLLECT`): the peer's reduced output crosses while the owner's expert kernels still run; the compact buffer is marked free on the null stream right after allocation | `c46-cold26` | Fresh 60k / 196k: on 7.82 / 21.89, off 7.90 / 22.20 (same image). No faults | **Kept — round 20d** |

## Rounds 21 to 24 decode grouping and prompt residuals

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Device-side token embedding gather (`WW_GPU_EMBED=1`): the BF16 table is pinned once at startup (1.23 GiB host RAM, 0.3–0.5 s) and each chunk gathers its rows on the GPU over PCIe; the host path converted 8192 × 5120 values and uploaded 160 MiB per chunk (37 ms host, both GPUs idle) | `tp2-round21` (= `embed2`) | New per-chunk host timers (`embed`, `engram_wait`, `engram_apply`, `move20`, `hc_attn`, `expand`, `tail`) attributed the ~88 ms per chunk previously unaccounted: embed 37 ms (pure CPU), engram_apply 22 ms and move20 23 ms (both sync points that drain the GPU queue, not real cost). Fresh 60k / 196k, same seed: control 7.78 / 21.68 s, gather 8.00 (pin inside the first prompt) / 20.82, gather with startup pin 7.49 / 20.95. 6.2k greedy output byte-identical to the `halfQ` class. Fresh profile (nsys+NVTX, 4 s at ~50k): both GPUs idle 4 % (was 32 % in the pre-round-20 profile), dev0-only busy 31 %, dev1-only 20 %, both 45 % | **Kept — deployed as round 21** |
| Fresh round-21 profile, what each GPU runs while the other idles (51 % of the 4 s window: dev0 alone 31 %, dev1 alone 20 %) | `tp2-round21` | dev0 alone 1261 ms: residual path 464 (expand 179, hc projection sgemm `Kernel2` 105, prepare 106, dense `finish` 74), TP-dense wire + x stage copies 231 (67 / 84 / 21 / 17 MB per layer), move20 50, dense GEMM path ~200. dev1 alone 814 ms: the 168 MB fp32 reduced expert output back to the owner 233 (one copy per layer at 54 GB/s, the owner waits), dense wire back 179 (67 / 42 MB), its own expert tail 98. P2P totals 24.5 GB (dev0) + 45.4 GB (dev1) per 4 s; cold-expert staging 17.7 GB H2D to dev0 plus 18.8 GB P2P to dev1 (13.3 MB slices, ~1,400 per device per 4 s). `WW_TP_DENSE=0` is not a valid comparison: the binary refuses prompt chunks over 512 without it | Guides E (residual fusion ≈ 9 % of the window on the critical path), the collect copy and the dense wire |
| Head-parallel prompt attention off (`WW_HEAD_PARALLEL_PREFILL=0`) on round 21, to test whether the TP-dense wire copies (≈230 ms per 4 s with the peer idle) cost more than the split saves | `tp2-round21` | Fresh 60k / 196k: 8.73 / 25.85 s vs 7.49 / 20.95 on. The split wins by 17–23 %; the wire is the price, not a lever | Rejected |
| Fused residual expand + next-branch prepare (`WW_FUSE_RESIDUAL=1`): one kernel per token block computes the four new streams in registers, writes them once and produces the next branch input (collapse with the old mix, RMS energies, norm) in prepare's exact order; the hc projection GEMM then feeds a 64-thread `mix_update`. Replaces expand (read h + y, write h) + sgemm (read h) + prepare (read h) — one pass over h fewer. Skipped across the Engram apply (layers 1, 14), the layer-20 move and the decoder skip | `fuse1` (= `tp2-round22`) | Fresh 60k / 196k, same seed, same image: on 7.44 / 20.59 s, off 7.52 / 20.86 s (−1.1 / −1.3 %); 196k chunk 859 → 843 ms, host `moe` 689 → 660 (less owner-only GPU work to drain at the router sync). The round-21 profile had expand + `Kernel2` + prepare at 390 ms of a 4 s window with the peer idle; the fused pass removes roughly a quarter of that. 6.2k greedy output: IDENTITY | **Kept — deployed as round 22** |
| Six-client decode profile re-read for single-GPU time (round 20d trace, 4 s) | `tp2-round20d` | Both GPUs busy 31 %, both idle 10 %, **one GPU alone 59 %** (dev0 27.7 %, dev1 30.9 %; 76k / 84k intervals of ~15 µs). What runs alone: dense GEMVs `mx_project` 225 / 234 ms, `stable_dot` 136 / 114, attention (`fast_qk` + `fast_pv` + `fast_keys` + softmax) ≈ 270 / 290, indexer `score_packed_keys` 64 / 140, expert `project` 40 / 66 (split imbalance), descriptor `prepare` 27 / 30. The owner-only attention + dense phase of every layer is kernel-bound at ~30 rows, so only running two sessions' attention on two GPUs at once shortens it; the two-lane pipeline failed because it also split the expert pass (doubling the expert weight reads that bound decode) | Sizes item A (session-homed attention + one merged expert pass per layer) at up to −30 % step time at C6; the plan is in `docs/notes/session-parallel-attention.md` |
| Session-homed attention, step 1: dense weight caches keyed `name@device` (a layer's matrices can live on both GPUs) | `home1` | No behaviour change under the layer-staged policy: fresh 60k / 196k 7.435 / 20.53 s (round 22: 7.44 / 20.59), 6.2k greedy identical to `halfQ`, 90 unit tests pass. Not deployed on its own (no effect); ships with step 2 | Kept in the tree |
| Session-homed attention, step 2: one home for all layers (`WW_HOME=0`): `Runtime::layer` binds every layer to the home, the layer-20 activation move is skipped on the same device, and the expert partition swaps roles on layers whose pinned owner share lives on the other GPU (`primary_has` / device parity codes), so the static hot set stays valid | `home2` | Fresh 60k / 196k 7.40 / 20.64 s vs 7.435 / 20.53 layer-staged (flat; host `moe` 660 → 534 ms per chunk, total unchanged). Deterministic (two greedy runs identical) but a sibling class on the prompt path: the peer's per-token reduced sum lands in one rank slot, so swapping which parity is reduced changes the K-way sum (diverges from `halfQ` after 628 characters). Decode collects per route into rank-ordered slots, so decode arithmetic does not depend on which device computes an expert. No cold-hit change (553 per chunk both ways) | Kept in the tree, default off; quality probe pending before any home moves off the stage owner |
| Quality probe of the single-home sibling class (`WW_HOME=0`, `quality_probe_sandboxed.py`, greedy, no thinking) | `home2` | GSM8K first 200: 197/200 = 98.5 %; HumanEval 164: 160/164 = 97.6 % — identical to the round-20d baseline (98.5 / 97.6). The swapped-parity prompt class is as good as production's | Class accepted for sessions homed off their stage owner |
| Single home (`WW_HOME=0`) decode, equal state, same session, alternating arms (`run.sh`, 7 waves, idle host) | `home2` | Layer-staged control C4 / C6 574.0 / 544.5 tok/s; single home 577.7 / 547.0. Flat: moving every owner-only phase onto one GPU neither helps nor hurts decode, as the design predicted (the alone time moves, it does not shrink). An earlier single-home run at 03:23 (525 / 542) and the 01:45 round-20d numbers (477 / 502) were depressed by host contention (quality-probe sandboxes, builds): decode is host-launch-sensitive — only back-to-back arms on an idle host count | Flat; kept default off until step 3 |
| Single home (`WW_HOME=0`) fresh 505k prompt with VRAM sampling | `home2` | 505,244 tokens in 70.8 s (layer-staged at base state: 73.5 s). Peak VRAM GPU 1 (the home: all KV, all 40 layers' dense weights) 86.1 GiB, GPU 2 78.5 GiB — 11.8 GiB margin on the home. VRAM is not the constraint for homing a 505k session on one GPU | VRAM gate passed |
| Six-client decode profile on round 22 with NVTX (nsys, 4 s, 507 tok/s under the profiler) | `tp2-round22` | 1,128 layers in 4.08 s = 3.6 ms per layer: one GPU alone 59 % (2.1 ms; dev0 27.1, dev1 31.6), both busy 31.6 % (1.14 ms), both idle 9.8 % (0.35 ms). Host: `moe` 2.48 ms per layer, of it `res_wait` 1.84 ms (the router read-back wait that absorbs the owner-only attention + dense queue), `attention` launch 0.69, `res_launch` 0.23, `res_acquire` 0.23. Alone-time kernels unchanged from round 20d: `mx_project` 221 / 237 ms, attention ≈ 250 / 280, `stable_dot` 129 / 117, indexer 60 / 146, `expand_prepare` 21 / 23 | Step-3 budget: halving the alone time is worth up to −29 % of the step at C6 |
| Session-homed attention, step 3a: per-session homes (`WW_HOMES=2`, alternating admission), every per-session GPU entry binds the home (`Runtime::set_home` also moves the current device), decode steps with two homes run one lane per home (home-major reordering of the items, `forward_layers_lanes` with per-lane homes), drafts per home. Lanes-only (one expert pass per lane, `WW_HOMES_MERGE=0`) | `homes1` | C4 / C6 465 / 463 tok/s vs 574 / 544 layer-staged control — the two expert passes cost what the two-lane pipeline cost (−19 %), as expected. Outputs identical to the control for all 24 + 36 requests (decode arithmetic is placement-independent; the 25.6k prefixes come from the tier). Three placement bugs found by the gate: sampling on the lane device, a single-item forward shortcut that skipped the home binding, plus a traced window check | Scaffolding correct; the merged pass (3b) is the gain |
| Session-homed attention, step 3b: merged two-home expert pass (`WW_HOMES_MERGE=1`): each side pulls the other's packed routes and activation (consumer pulls on its null stream, `native/homes.cu`), runs its parity's experts over all rows, and the foreign token blocks of the zero-initialised rank-slot buffers are exchanged and added (exact) | `homes1` | C4 / C6 497 / 484 tok/s vs 574 / 544 layer-staged control (−13 / −11 %), outputs identical for all 60 requests (the rank-slot design keeps decode in the production class). Profile (nsys, C6): still 60 % single-GPU time — the host issues lane A's ~100 kernels per layer, then lane B's, and each lane's GPU time ≈ its host issue time, so the two attention phases never overlap; the merged path adds a second router read-back wait and bookkeeping. Fixed on the way: cross-device event records (`invalid resource handle`), a synchronous D2D copy per side | Correct but slower; the enabler is host issue time (fusion / two host threads), see the per-layer launch census |
| Host-side budget of a production decode layer (round-22 C6 trace, CUPTI runtime records) | `tp2-round22` | Per 4.08 s window: cudaEventSynchronize (router read-back) 1,205 × = 2,090 ms; synchronous cudaMemcpy 4,077 × = 475 ms (≈30 per step: index-score read-backs in the host selection path, picks / rotary-frequency uploads, sampling reads); cudaFree 2,109 × = 437 ms and cudaMalloc 1,942 × = 117 ms (≈2 of each per layer: the transient pool is full of stale prompt-sized buffers, so decode transients are freed and re-allocated every layer; cudaFree also synchronises the device); cudaMemGetInfo 2,283 × = 76 ms; 143k kernel launches = 420 ms. Attention issue is ~100 launches per layer per GPU (dense GEMV trio `prepare`/`mx_project`/`mx_sum` ≈ 36, per-session `fast_*` ≈ 22, `transform_heads` 9) | Targets: pool reuse, pinned async uploads, GEMV-trio fusion, batched per-session attention |
| Transient pool size classes (`WW_POOL_CLASSES=1`: capacities in 2^(1/4) steps above 16k elements, same-class idle buffers reused) | `pool1` | C4 / C6 alternating: off 566.8 / 538.0, on 568.7 / 541.0, off 568.4 / 541.8, on 569.3 / 539.6 — flat; outputs identical. The pool was already full of non-reusable sizes, so classes alone did not stop the per-layer malloc/free churn | Flat; kept (harmless) — eviction variant next |
| Transient pool: largest-first eviction of idle buffers when a drop finds the pool full (same flag) | `pool2` | C4 / C6: on 569.5 / 537.4, off 571.4 / 541.6, on 566.2 / (C6 below) — flat, outputs identical. The per-layer cudaMalloc/cudaFree churn is not on the critical path at C4/C6: the host blocks in cudaFree while the GPUs are busy anyway | Flat; kept default on (less host churn for the host-bound two-home path) |
| Pinned ring for small host-to-device uploads (`WW_PINNED_H2D=1`: ≤256 KiB copies go host → pinned slot → `cudaMemcpyAsync`, 16 slots per device with completion events) | `pinned1` | C4 / C6: on 570.2 / 541.6, off 568.1 / 541.x — flat, outputs identical. The ~30 synchronous copies per step were not on the critical path either: at C4/C6 the GPUs are the limit during the owner-only phases (small kernels back to back), not the host | Flat; kept default on |
| Fused MXFP8 GEMV (`WW_FUSED_GEMV=1`): FP32 input rounded to BF16 inside `mx_project`, split partials summed in the same launch by the last-arriving CTA of each tile in `mx_sum`'s order (one launch per projection instead of `prepare` + `mx_project` + `mx_sum`; the same for `stable_dot`) | `gemv1` | C4 / C6: fused 543.8 / 516.8 and 54x / 5xx (second arm) vs unfused 568.2 / 542.7 — **4–5 % slower**; outputs identical (the ordered reduction is bit-exact). The last CTA's serial sum over ~26 splits is a longer tail than the parallel `mx_sum`, and the FP32 B operand doubles the L2 reads every row-tile CTA makes. Each `mx_project` launch takes ~45 µs for a 6.5 MB weight read (5–10× off the bandwidth roofline): the kernel is latency-bound (runtime-count tile loop, no prefetch), which is the real lever | Rejected (default off, code kept); next: tune `mx_project` itself on a standalone harness |
| Standalone cold-weight GEMV benchmark on the idle inference GPU (`/tmp/gemvbench/bench2.cu`: 40 rotating weight copies, production shapes, batch 8 / 32) | GPU 1, stock clocks | Three-launch production path: wq_a 7.6 / 9.8 µs, wkv 4.4 / 5.7, wq_b half 17.0 / 23.3, wo_a half 13.2 / 18.3, wo_b half 16.5 / 22.6 µs (0.9–1.3 TB/s on the big shapes). Prefetching variants (2- and 4-deep) ±3 %; 8 splits for wq_b −10 %; a cooperative-launch fused kernel (grid sync, parallel ordered sum) 10–25 % slower and refuses grids above co-residency. Inside the serving process the same launches take 33–49 µs (p50) at a steady 2.8 GHz SM clock, 318 W, 54 % utilisation — the 2× is environmental (L2 pollution by the expert stream, concurrent copies), not the kernel | GEMV kernel work closed: ≤ 10 % of a 0.3 ms-per-layer item |
| Grouped multi-session decode attention (`WW_GROUP_ATTN=1`): the sparse attention core runs as one launch per kernel (key gather, QK, softmax, PV) for all sessions of the step, driven by per-token descriptors (`FastTok`: session pointers + layout); each span's window update and output rotation follow the grouped launch. Replaces 4 launches × sessions per layer with 4 | `gattn1` (= `tp2-round23`) | C4 / C6 alternating, idle host: on 584.6 / 554.2, off 570.4 / 542.3, on 580.8 / 551.4 — **+1.8–2.5 %**, outputs identical for all 24 + 36 requests. Kernel test `cuda_grouped_sparse_fast_matches_per_session` (three sessions, widths 512 / 448 / 64, compressed cache) bit-identical. First attempt faulted (Xid 31): the compressed source was passed as its buffer handle instead of its device data — found by `compute-sanitizer` on the test | **Kept — deployed as round 23** |
| Grouped rotations (`WW_GROUP_ROT=1`, with grouped attention): query rotation, window packing and output rotation run once per layer for all spans (step-concatenated rotary table) instead of three launches per span | `grot1` | C4 / C6 alternating: on 587.4 / 555.4 and 582.6 / 558.4, off 583.3 / 554.2 and 582.9 / 554.1 — C6 +0.5 %, C4 flat; outputs identical (60/60). (The first on-arm overlapped a cargo build for ~2 min.) | Kept (small gain, no regression) |
| Grouped window-ring writes (`WW_GROUP_WIN=1`, on top of grouped rotations): one row-copy kernel from (ring slot, packed row) pairs replaces 1–2 `cudaMemcpyAsync` per span per layer | `grot2` (= `tp2-round24`) | C4 / C6 alternating: on 586.5 / 559.9 and 586.8 / 559.4, off 587.8 / 555.5 — C6 +0.7 %, C4 flat; outputs identical | **Kept — deployed with grouped rotations as round 24** (C6 555 → 560 vs round 23) |
| FP16 peer-sum collect on the full-slot prompt path (`WW_HALF_COLLECT=1`: the peer's per-token reduced sums cross as FP16, 84 instead of 168 MB per layer) | `hcol1` | Fresh 60k / 196k, same seed, alternating: on 18.43 (outlier) / 22.63 and 7.43 / 22.13, off 7.41 / 22.00 and 7.38 / 22.00 — no gain (the collect already overlaps the owner's experts on the transfer stream) | Rejected (default off, not quality-probed) |
| **Regression found:** transient pool size classes (`WW_POOL_CLASSES`, code default on since the round-23 image) on fresh prompts | `hcol1` image | Fresh 60k / 196k, same seed: classes off + pinned off 7.51 / 20.63 and 7.50 / 20.66; classes on 7.44 / 21.95 and 7.36 / 21.95; pinned on alone 7.49 / 20.63. Classes cost 196k **+6.4 %** (decode was flat); pinned uploads are neutral. Rounded-up prompt-sized buffers keep the cache from reclaiming pool slack | Classes default **off** in code and template (round 24 config fix) |

## Rounds 25 to 30 prompt storage and peer transfers

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Round-24 prompt profile (nsys + NVTX, 4 s of a fresh 62k prompt) | `tp2-round24` | Only layers 0–20 run all 8192 chunk rows (later layers 128 rows, ~3 ms); a full layer is 40 ms: both GPUs busy 15 ms, one GPU alone 22 ms, both idle 3 ms. Experts (S8B) take ~7 ms on both GPUs; the attention side ~17 ms. Alone time on the owner: residual path ≈ 5 ms (expand_prepare 2.1, hc sgemm `Kernel2` 1.1, finish 0.8, zero/scatter 0.6, interleave 0.2), x stage 84 MB 1.0 ms, shared expert ≈ 1.4 ms; on the peer: the 168 MB reduced-sum collect 2.6 ms, the `wo_b` input-halves exchange 1.2 ms (the two 67 MB halves crossed one after the other), its expert tail 1.0 ms. Layer-20 move of h is 671 MB (12.6 ms per chunk) | Targets below |
| Concurrent `wo_b` input-halves exchange (`WW_HALVES_CONCURRENT=1`): each side packs its half and pushes it on its own transfer stream with per-direction events; on the null streams the second 67 MB push waited for the first | `hconc1` | Fresh 60k / 196k, same seed: on 7.36 / 19.96 and 7.33 / 19.88, off 7.55 / 20.64 and 7.47 / 20.59 — **−2 % / −3.4 %**. Same kernels, same values (exact by construction) | Kept |
| Fused finish (`WW_FUSED_FINISH=1`): the peer's per-token sums enter `finish` directly via a per-slot code (own / peer sum / zero) instead of zero_slots + scatter_sum into the slot buffer; same values summed in the same order | `ffin1` | On top of the concurrent exchange: 7.18 / 19.58 and 7.18 / 19.52 vs 7.37 / 19.95 and 7.36 / 19.92 — **−2 %** | Kept |
| FP16 peer-sum collect, corrected (`WW_HALF_COLLECT=1`): the earlier row patched only the device-descriptor functions; production uses `ds_moe_peer_reduce` / `ds_moe_peer_collect_reduced` (now also the fused finish) | `ffin1` | With fused finish: 6.97 / 18.75 and 7.04 / 18.82 vs 7.18 / 19.58 and 7.18 / 19.52 — **−3.7 %** more. Changes rounding of the peer sum (FP16 before the BF16 output rounding): 6.2k greedy diverges after 122 characters; quality probe GSM8K-200 98.5 %, HumanEval-164 97.6 % (= baseline) | Kept (new output class) |
| Early x staging (`WW_EARLY_STAGE=1`): the half-precision activation crosses to the peer right after the link opens, into its own buffer, instead of after the router read-back and the shared expert | `early1` | On top of the three rows above: 6.92 / 18.66 and 6.92 / 18.59 vs 6.99 / 18.78 and 6.97 / 18.76 — −0.8 %. 6.2k greedy identical to `halfQ` (as are the concurrent exchange and fused finish together) | Kept |
| Round 25 gate: the four prompt changes together | `early1` (= `tp2-round25`) | 10/10 fresh 196k runs clean (no Xid); decode C4 / C6 583 / 556 (flat); fresh 60k / 196k 6.92 / 18.6 s vs round 24 7.50 / 20.63 (−8 % / −10 %) | **Deployed as round 25** |
| BF16 layer-20 hand-off of the residual streams (`WW_MOVE_BF16=1`): h is BF16-exact, so it crosses as BF16 (335 instead of 671 MB per chunk) | `mv16` | Fresh 60k / 196k on round 25: on 6.90 / 18.54 and 6.91 / 18.49, off 6.92 / 18.59 and 6.88 / 18.59 — −0.4 %; 6.2k greedy identical | Kept |
| Fused query/output rotation in the prompt flash path (`WW_FLASH_ROT=1`): the query rotation is done inside the fp32→BF16 cast before the flash kernel and the output inverse rotation + FP8 QDQ inside the BF16→fp32 cast after it, replacing two `transform_heads` passes over the 32-head tensors per GPU | `frot1` | On round 25 + BF16 move: on 6.69 / 17.79 and 6.68 / 17.79, off 6.91 / 18.47 and 6.93 / 18.49 — **−3.7 %**; 6.2k greedy identical | Kept |
| Unrounded split query projection written in place by the prompt GEMM (`WW_Q_DIRECT`, skips the rounding copy `scatter_result`) | `qdir1` | Fresh 196k 17.98 / 17.95 vs 17.80 / 17.87 — slower, and the 6.2k greedy output changed | Rejected (reverted) |
| Round 26 gate (round 25 + BF16 move + fused rotation) | `r26` (= `tp2-round26`) | 10/10 fresh 196k clean; decode C4 / C6 585 / 560 (flat); fresh 60k / 196k ≈ 6.68 / 17.8 s (round 24: 7.50 / 20.63, −14 %) | **Deployed as round 26** |
| Round-26 prompt profile | `tp2-round26` | Full layer 34.7 ms (round 24: 40): both busy 16.7, idle 2.8, owner alone 11.8 (fused residual pass 2.1, x stage 1.5, hc GEMM 1.1, shared expert ≈1.5, finish 0.6), peer alone 5.3 (FP16 collect 1.2, expert tail 1.0, wo_b output 0.8) | — |
| BF16 residual streams on prompts (`WW_H_BF16=1`): h stored as BF16 (exact values), all residual/Engram/capture/readout kernels templated on storage, hyper-connection projection by a custom FP32-accumulating kernel (4 ordered K splits) instead of the fp32 cuBLAS GEMM — new output class | `hb16` | Pool 4 GiB: 60k / 196k 6.58 / 18.67 and 6.59 / 18.66 vs 6.71 / 17.80 and 6.70 / 17.83 — slower at 196k: the changed buffer sizes tripled cudaMalloc/cudaFree churn in the 4 GiB transient pool (658 vs 249 frees per 4 s, both GPUs idle 4.7 vs 2.8 ms per layer). Kernels themselves: fused residual pass 2.1 → 1.3 ms, projection 1.08 → 0.87 ms per layer | See next row |
| Transient pool limit 8 / 12 GiB (`WW_TRANSIENT_POOL_MIB`) with and without BF16 streams | `hb16` | 8 GiB: BF16 6.23 / 17.10, fp32 6.48 / 17.65; 12 GiB: 6.25 / 17.07, 6.46 / 17.62 (vs 4 GiB fp32 6.70 / 17.82). The pool limit was the churn source; BF16 streams win −3 % at 196k and −4 % at 60k once it is lifted | 8 GiB + BF16 streams: quality probe, 505k VRAM and gates running |
| BF16 streams final kernel + gates | `hb16b` (= `r27`) | Projection kernel reworked (64 tokens per block, paired W loads; same per-element order): 196k 16.86 / 16.91 vs 17.07. Quality GSM8K 98.5 %, HumanEval 159/164 (one item flipped vs 160). 505k fresh 49.7 s, peak VRAM 86.6 GiB (11 GiB margin). 10/10 fresh 196k clean. Decode C4 / C6 510 / 550 vs 583–588 / 559 with fp32 streams: raw decode (no drafter, no lookup) identical 172.3 vs 172.5 — the class change rewrites the benchmark's four completions and they draft worse. Pool 8 GiB alone does not affect decode (588 / 559) | Held back (content-dependent decode loss on the benchmark, one HumanEval flip); code kept default off |
| Prompt chunk 12k / 16k on the production class (fp32 streams, pool 8–12 GiB) | `r27` | Fresh 60k / 196k: 8k 6.49 / 17.61 and 6.42 / 17.62; 12k 6.41 / 17.08, 6.40 / 17.11, 6.44 / 17.10 (**−3 %**); 16k 16.27 (outlier) / 17.79. 505k with 12k chunks: 50.4 s, peak 88.6 GiB (9 GiB margin). 10/10 fresh 196k clean | 12k: quality GSM8K 98.5 % / HumanEval 97.6 % (unchanged) — **deployed as round 27** with a 12 GiB pool |
| **Decode benchmark trap:** `edit_scaling.py` asks the same 4 / 6 prompts every wave, so any output-class change re-rolls a handful of completions and their draftability. Added `--vary N` (shift the requested functions per wave → 24 / 36 distinct completions) | `r27` | Varied (`--vary 11`), C4 / C6: production class 490 / 506 (waves 451–589); 12k chunks 487 / 523; BF16 streams 473 / 504. The fixed-prompt numbers (588 / 559 for production, 498 / 478 for 12k chunks, 510 / 550 for BF16 streams) were content draws. Raw decode (no drafting) is class-independent (172.3 vs 172.5) | Use `--vary` for any class change; production decode is ~490 / 506 on varied content |
| BF16 residual streams on 12k chunks (round 27 + `WW_H_BF16=1`) | `tp2-round28` | Fresh 60k / 196k 6.18 / 16.54 and 6.18 / 16.49 vs 6.42 / 17.10 (−3.3 %). Varied decode, 13 waves (48 / 72 distinct completions): C4 / C6 497 / 521 vs 484 / 515 — no decode cost. Quality GSM8K 98.5 %, HumanEval 159/164 (HumanEval/83 fails on both BF16-stream classes, passes on every fp32 one). 505k 48.7 s, 10 GiB margin; 10/10 fresh 196k clean. User preference: BF16 | **Deployed as round 28** |
| BF16 query halves (`WW_Q_BF16=1`): the head-parallel `wq_b` GEMM scatters its rounded output as BF16 and the fused flash cast reads BF16 | `qb16` | On round 28: 6.19 / 16.38 and 6.15 / 16.36 vs 6.15 / 16.54 and 6.20 / 16.62 — −1.3 % at 196k; 6.2k greedy identical | Kept |
| BF16 attention output halves (`WW_O_BF16=1`): the fused output cast stores BF16 (exact, the values are FP8-quantized) and `wo_a`'s MXFP8 quantizer reads BF16 | `ob16` | On round 28 + BF16 queries: 6.17 / 16.31 and 6.12 / 16.32 vs 6.14 / 16.35 and 6.14 / 16.32 — flat; identical | Kept (exact, less memory traffic) |
| Round 29 gate (round 28 + BF16 query/output halves) | `ob16` (= `tp2-round29`) | 8/8 fresh 196k clean (gate cut to 5 runs by the owner from now on); 505k 48.1 s; fresh 60k / 196k ≈ 6.14 / 16.3 s | **Deployed as round 29** |
| Owner-heavier expert split (`WW_OWNER_INVERT=1`: the owner keeps `expert % div != 0`, i.e. 2/3 at div 3, 3/4 at div 4; negative divisor passed to the device builders) | `oinv1` | Fresh 60k / 196k, same seed: div 3 inverted 6.17 / 16.49, div 4 inverted 6.50 / 17.30 vs parity 6.18 / 16.55; outputs identical. The peer's expert share is not the critical path | Rejected (left in, off) |
| Round-29 prompt profile at ~150k (12k chunk, 47 full layers) | `tp2-round29` | Full layer 43.3 ms profiled: both busy 22.3, owner alone 14.5, peer alone 7.2, idle 1.1. ~9.5 ms per layer are exposed PCIe copies at ~54 GB/s: peer sums → owner 126 MB 2.4 ms, flash pages + picks → peer 61 + 25 MB 1.7 ms (pages grow with context: all compressed rows are re-sent every chunk), `wo_b` halves 101 MB 1.95 ms, `wo_b` result 63 MB 1.2 ms, MoE x → peer 126 MB 2.3 ms. The x copy, queued on the peer's legacy null stream, also held the owner's null stream for its whole duration | — |
| Early x staging on its own non-blocking peer stream (`WW_STAGE_STREAM=1`), event-ordered against the owner's conversion, the buffer's previous readers and the peer's experts | `ss1` | Fresh 60k / 196k, same seed: on 6.14 / 16.36 and 6.18 / 16.40, off 6.20 / 16.55 and 6.20 / 16.48 (−0.8 % at 196k); identical | Kept |
| Fresh-prompt measurement on a warm server (one 16k prompt first, as in the vLLM comparison) | `ss1` | Fresh 60k 4.91 s (vLLM 4.7) and 196k 16.36 s, vs 6.14 s for 60k as the first request after boot: the first prompt chunk after a boot costs ~2.0 s instead of ~1.0 (attention 1.03 s vs 0.10). The "60k gap" in the gate numbers was mostly this one-time cost | — |
| Boot warm-up (`WW_WARMUP=1`): before serving, one synthetic 24.8k-token prompt (two 12k chunks + tail, 2 generated tokens) bypassing the prefix store | `warm1` | Boot +3.5 s. First request after boot: fresh 60k 4.95 / 4.97 s (was 6.14), 196k 16.30 / 16.36; identical outputs | Kept |
| Round-29 prompt profile deep in a 505k prompt (~420k) | `warm1` | Full layer 46.5 vs 45.0 ms at ~150k: the growth is almost all the flash-pages mirror (140–151 MB per layer per chunk, 2.7 ms, vs 58–61 MB) — every chunk re-sent all compressed rows. Attention core +0.26 ms, indexer not visible | — |
| Persistent peer flash pages (`WW_PEER_PAGES=1`): per compressed source, the peer keeps its copy of the compressed pages for the whole prompt (sized for the prompt's final row count, ~150 MB per layer at 505k, dropped after the last chunk) and each chunk sends only the pages with new rows; the peer's flash heads read compressed pages from that store | `pp1` | Warm server, same seeds: 60k / 196k 4.91 / 16.18 vs 4.93 / 16.33; 505k 46.18 vs 47.26 s (−2.3 %); identical at all three lengths | Kept |
| Collect in token slices (`WW_COLLECT_SLICES=n`, FP16 collect + fused finish): the peer reduces its per-token sums in n slices with an event each, the owner's transfer stream copies each slice once reduced, `finish_peer` runs per slice as it lands | `cs1` | Warm server, same seeds, with peer pages: n=4 4.82 / 15.94 and 4.81 / 15.92, n=2 4.85 / 15.98, n=1 4.92 / 16.28 (−2 % at 196k); identical | Kept (n=4) |
| Round 30 gate (round 29 + stage stream, boot warm-up, peer pages, 4-slice collect) | `tp2-round30` | 5/5 fresh-boot 196k clean, first request 15.89–15.96 s (round 29 ≈ 16.3); six × 404k cold 275 s, repeat 2 s, peak VRAM 96.8 / 94.2 GiB. **Varied decode C4 433 / C6 410 vs round 29 484 / —: regression** | Not deployed (production kept on round 29) |
| Decode regression bisect (C4, `--vary 11`, round-30 image) | `tp2-round30` | All four flags 421; all but the warm-up 472; none of them 471; warm-up with one generated token (no decode steps) still 406–415. Per-request decode rate 123 vs 140 tok/s, TTFT unchanged. Cause: the transient pool (12 GiB) fills with prompt-sized idle buffers after any fresh multi-chunk prompt (the benchmark's prompts are mostly prefix-restored, so it never saw one); with size classes off a released decode buffer that does not fit is freed, so every decode transient pays `cudaMalloc` + a device-synchronising `cudaFree`. Production decode after real fresh prompts had the same loss | — |
| Pool eviction on release (`WW_POOL_EVICT=1`: a full pool drops its largest idle buffers bigger than the released one) | `pe1` | Decode C4 after the boot warm-up: 429 vs 437 without — no effect, the pool churn was not the cause | Rejected (left in, off) |
| Trim the transient pools after the warm-up (`Runtime::trim_pools`, 8.2 GiB released; `WW_WARMUP_TRIM`, default on) | `wt1` | Decode C4 after warm-up 439 (vs 437 untrimmed, 472 without warm-up) — the expert cache is not the cause either. First request after boot with trim: 4.85 / 15.99 s (the warm-up benefit stays) | Kept with the warm-up (harmless) |
| `wo_b` halves exchange pipelined in token slices (`WW_WOB_SLICES=n`): per slice the input halves cross on each side's transfer stream, each side unpacks and runs its GEMM on the slice, the peer packs its result slice and the owner pulls it | `wob1` | Warm server, same seeds, round-30 flags: n=4 4.69 / 15.47 and 4.67 / 15.42, n=2 4.72 / 15.54, n=1 4.82 / 15.96 (−3 % at both lengths; 60k now under vLLM's 4.7); identical | Kept (n=4) |
| Deferred MoE finish interleaved with the fused residual (`WW_DEFER_FINISH=1`): the sliced collect leaves its finish slices pending and `expand_prepare` runs finish k + expand k per slice | `df1` | 4.82 / 15.99 and 4.82 / 15.96 vs 4.84 / 15.93 — flat; identical | Rejected (left in, off) |
| **Post-prompt decode slowdown (pre-existing):** decode right after one fresh 60k prompt, C4 `--vary 11` | `tp2-round29`, `wt1` | Round 29 (production) 420 vs 484 on a clean boot; round 30 428. Any fresh multi-chunk prompt leaves decode ~13 % slower for every later session; the boot warm-up only puts the server in that state at start (hence the "regression"). Not pool churn, not expert-cache memory (trim freed 8.2 GiB, no change). Root cause open — top item in TODO | Investigating |
| Round 30b gate (round 30 + `wo_b` slices 4, warm-up with pool trim) | `tp2-round30b` | 5/5 fresh-boot 196k clean, first request 15.37–15.77 s; 505k 44.13 s (round 29 48.1, vLLM 38.6). Decode equal to round 29 in the post-prompt state (428 vs 420) | **Deployed as round 30** |

## Rounds 31 to 32 production profiles and vLLM comparisons

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Post-prompt decode slowdown, diagnosis | `tp2-round30b` | Same outputs, same speculative acceptance (learned 2.40 / lookup 49.97 accepted per round), same per-layer kernel times. 15 s nsys windows: both GPUs idle 338 vs 209 ms, all extra stalls synchronous `cudaFree` / `cudaMalloc` / `cudaMemGetInfo` in `res_acquire`, `res_launch`, `attn_q`; layer throughput 660 vs 701 /s. Free VRAM during decode 4.1 GiB (flat at `WW_MOE_HEADROOM_MIB`) after a fresh 60k prompt vs 20–29 GiB clean: prompts fill free memory with TP2 rank shards and nothing reclaimed them, so every decode transient allocation evicted slots synchronously | Fix: `WW_RANK_DROP` |
| Drop prompt rank shards when no prompt is in progress (`WW_RANK_DROP=1`; first decode step after a prompt frees 84.5 GiB of rank shards over both GPUs) | `rd1` | C4 decode after a fresh 60k prompt 448 vs 416 (+7.7 %; clean boot ~470 — the prompt also displaced dynamic full slots, last waves 484 / 492 as they return). Warm-server prompts 4.76 / 15.47 vs 4.75 / 15.55, identical | Kept |
| **Harness correction:** the decode script (`run.sh` / `run2` / `run3`) passed only the round flags, and the test override defaulted to a non-production base (`WW_HOT_PIN=0`, `WW_COLD_PROMPT=0`, no cold plan, `WW_FULL_TAIL_ROWS=24576`, `WW_RECIPE_PREFILL=0`, 4 GiB pool). All gate decode numbers before this row are for that config; the post-prompt slowdown and `WW_RANK_DROP` (prompts on rank shards) belong to it. Production prompts run on full-format slots (no rank shards; `WW_RANK_DROP` is a no-op there) | — | Override base defaults now match production | — |
| Round 31 gate (round 30b + `WW_RANK_DROP`) | `tp2-round31` | 5/5 fresh-boot 196k clean, 15.34–15.54 s; six × 404k cold 203 s (round 30b also 203 s; round 30 275; vLLM 265–287), peak VRAM 93.2 GiB. **Production-config** varied decode (C4 / C6, `--vary 11`): clean boot 519 / 523, after a fresh 60k prompt 503 / 505, after the boot warm-up 505 / 506 (vLLM fixed-prompt 497 / 547) | **Deployed as round 31** |
| Head-to-head at stock GPUs (600 W, default clocks after LACT reset), CPU socket cap 225 W, same harness and seeds (`/tmp/c46/oc_bench.sh`): varied decode (`--vary 7`, 13 waves), fresh prompts, six × 404k | `tp2-round31` vs vLLM recipe | Decode C1 / C4 / C6: native 290 / 482 / 476, vLLM 257 / 488 / 547. Six × 404k cold: native 202 s, vLLM 254 s. Fresh 16k / 60k / 196k / 505k: native (after the decode waves) 1.90 / 5.55 / 16.17 / 44.04 s; vLLM 2.87 / 8.04 / 20.25 / 55.03 s, but measured right after a vLLM boot (its fresh step failed in the main run: `cold_prefill.py` needs `--no-metrics` for vLLM) — first-request compile costs included, not comparable to its earlier 4.7 / 14.9 / 38.6. The +450 core / +4000 memory LACT overclock locked a GPU in vLLM's CUDA-graph capture twice (Xid 109 / 8 / 154) | Recorded |
| Gap-filling head-to-head (stock GPUs, CPU cap 225 W, `/tmp/c46/gap_bench.sh`, same seeds, one session per engine): fresh prompts idle-warm, agent-turn tails on a 100k cached prefix (`tools/turn_tails.py`), decode again, fresh prompts after decode | `tp2-round31` vs vLLM recipe | Decode C1 / C4 / C6 native 293 / 488 / 484, vLLM 260 / 482 / 531. Fresh 16k / 60k / 196k / 505k idle-warm native 1.93 / 5.37 / 15.47 / 43.77, after decode 1.48 / 4.86 / 15.81 / 44.63; vLLM 2.88 / 9.15 / 29.82 / 78.21 and 2.57 / 9.22 / 30.55 / 80.03 (2× its Nov 29 numbers on this boot; GPUs ~300 W / 2.8 GHz / <50 °C, CPU 17 %, no disk reads — cause unknown). Tails 1k / 2k / 4k / 8k / 16k native 0.52 / 0.57 / 0.73 / 1.02 / 1.79 s, vLLM 0.58 / 0.61 / 0.97 / 1.45 / 2.67 s | Recorded; C6 decode and 505k prefill (vs vLLM's best) are the gaps |
| Production-config C6 decode profile (`pc6`, round 31) | `tp2-round31` | Per GPU busy 53 / 58 %; both busy 31 %, one only 58 %, both idle 10 %. Expert `project` ≈ 26 % of each GPU's time (standalone harness `/tmp/pbench`: 1.42 TB/s = 79 % of peak on the RTX PRO 6000, so the old "55 %" estimate was wrong; k-tile load-ahead U=2/8 bit-identical but flat; experts spread over 11 GB: flat; 3× padded empty jobs: +2–6 % of the kernel). One-GPU-only time is the owner's dense projections (~12 % of the window) and attention/indexer (~12 %). Host is 0.3–0.6 ms ahead (median launch→start); the inference thread blocks ~1 ms per layer in `res_wait` (router read-back) | — |
| `WW_RESIDENT_NOWAIT=1` re-tested on the production config (pinned hot set; the Nov 30 test ran on the non-production harness) | `tp2-round31` | C4 / C6 (`--vary 11`, two alternating pairs): on 496 / 505 and 513 / 520, off 520 / 523 and 522 / 521 | Rejected again |
| Two homes + merged expert pass (`WW_HOMES=2 WW_HOMES_MERGE=1`) re-tested on the production config | `tp2-round31` | C4 / C6 426 / 433 vs single home 521 / ~522 (−17 %); remaining arms stopped | Rejected again |
| Two-home decode profile (`ph6`, C6, production config) and pool classes + eviction with two homes | `tp2-round31` | Pool classes + eviction: C6 431 (vs 433) — the attention `cudaFree`s are not the serializer. Profile: both busy 31.9 % (single home 31.3 %), the two lanes' attention/dense overlap 25 % of the time; the host waits ~0.94 ms ~790×/s on the per-layer route read-back of both lanes (74 % of host time) plus ~460 small sync D2H reads/s. GPU time per token is ~30 % higher than single home (merged-pass exchanges), so even perfect overlap would barely beat a single home | Two homes dropped |
| Decode with a peer-heavier expert split (`WW_OWNER_DIV=3`: owner keeps 1/3 of each layer's experts) — the peer is idle during the owner's attention | `tp2-round31` | C4 / C6 (`--vary 11`): div 3 489 / 490 and 495 / 492 vs div 2 523 / 522 — the peer branch (stage → experts → collect) is on the decode critical path too | Rejected |
| Decode with an owner-heavier expert split (`WW_OWNER_INVERT=1 WW_OWNER_DIV=3`: owner keeps 2/3) | `tp2-round31` | C4 / C6: 497 / 502 and 493 / 500 vs parity 518 / 523 and 520 / 516 — both directions lose; the even split is the balance point | Rejected |
| Reuse the MXFP8-quantized input across consecutive prompt projections of the same activation (`WW_REUSE_QUANT=1`: `wkv` moved next to `wq_a`, shared-expert up after gate, compressor gate after wkv; the prefill workspace now places the quantized input first so its offset depends only on the input shape) | `rq2` | Warm 60k / 196k: on 4.62 / 15.31 and 4.59 / 15.21, off 4.63 / 15.28 and 4.63 / 15.29 (≈ −0.3 %); identical. First build (`rq1`) corrupted outputs in both arms: `unpack_weight` and the GEMM hard-coded offset 0 for the weights, which the reorder had given to the input — caught by the content hashes | Kept (exact, flat-positive) |
| Current prompt profile (`prof32p`, ~150k, all round-31 flags + reuse) | `rq2` | Full layer 39.6 ms profiled (43.3 at round 29): both busy 22.0, owner alone 13.3 (expand_prepare 2.0, MoE x stage 117 MB 1.28, owner GEMMs 1.28, 126 MB copy 0.96, hc projection 0.82), peer alone 6.3, idle 0.8 | — |
| BF16 MoE output for the fused residual (`WW_Y_BF16=1`: `finish_peer` writes the BF16-exact result to a BF16 buffer that `expand_prepare` reads; only when the fused expand consumes it) | `yb1` | Warm 60k / 196k with reuse on: 4.58 / 15.16 and 4.57 / 15.18 vs 4.59 / 15.19 and 4.59 / 15.19 (≈ −0.1 %); identical | Kept (exact) |
| Round 32 gate (round 31 + quantized-input reuse + BF16 MoE output) | `tp2-round32` | 5/5 fresh-boot 196k clean, first request 15.16–15.20 s (vLLM best 14.9); 505k 43.46 s; production-config decode C4 / C6 515 / 515 (warm-up on) | **Deployed as round 32** |
| `stable_dot` with 8 / 16 tokens per block at larger batches (`WW_DOT_TILE=1`; fewer router/hc weight re-reads, identical sums) | `dt1` | C4 / C6: 513 / 511 and 513 / 508 vs 516 / 519 and 516 / 523; 70/70 outputs identical — fewer blocks lose more parallelism than the re-reads cost | Rejected |

## Round 33 long-context decode and speculation

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Long-context C6 decode head-to-head (`tools/long_ctx_decode.py`: six distinct random-code contexts primed, then six concurrent ~800-token essays; production configs, stock GPUs) | `tp2-round32` vs vLLM recipe | ~100k tokens/session: native 185 / 186 tok/s aggregate (prime 46 s), vLLM 107 → 160 (warming; prime 87 s). ~400k: native 164 / 165 (prime 199 s), vLLM 199 / 204 (prime 343 s). Native loses 11 % from 100k to 400k; vLLM leads at 400k by ~22 % (outputs differ, so acceptance differs too) | Open: long-context decode |
| Long-context (~400k ×6) decode profile and pool fixes | `tp2-round32`, `pt1` | Profile: GPUs ~22 % busy, step rate unchanged vs 25k (~555 layer passes/s) but fewer rows per step (essays accept fewer drafts) — latency/host-bound; host shows 34k cudaMalloc + 34k cudaFree and 27k cudaMemGetInfo per 8 s. A/B (two waves each, same seeds): pool eviction 163.4 / 166.0, control 169.8 / 169.1, pool trim after large prompts (`WW_POOL_TRIM=1`, freed 9–10.5 GiB) 170.7 / 169.2, trim + eviction 168.4 / 169.3 — the allocation churn is not the limiter | Rejected (both left in, off) |
| `WW_RESIDENT_NOWAIT=1` at ~400k ×6 (latency-bound regime) | `dim1` | 163.6 / 161.0 vs 169.3 / 169.1 tok/s — worse here too. Essay acceptance (control): the learned drafter proposes 1.08 tokens per round and 0.77 are accepted (confidence gate 0.4 + 0.1 batch delta = 0.5 at C>1) | Rejected |
| Draft confidence gate at ~400k ×6 essays (`WW_CONFIDENCE_THRESHOLD` / `_BATCH_DELTA`; effective gate at C>1 = sum) | `dim1` | 0.4/0.1 (control): 168.9 / 167.7 tok/s, 0.77 accepted per round (1.08 proposed); 0.2/0.1: 154.6 / 156.3, 1.09 accepted (2.37 proposed); 0.1/0: 114.0 / 112.0, 1.25 accepted (6.3 proposed). More verify rows touch more experts: the step is expert-read-bound here too, and the shipped gate is right | Kept 0.4 / 0.1 |
| Decode experts tensor-parallel across both GPUs (rank shards on both devices) — analysis before building | `pc6` | Rank shards are the full layout restricted to 16-column tiles; `project` can run on them with the intermediate width as a template parameter; bit-exact needs the peer's 4 down K-split partials summed before `rotate_output` (~3.9 MB/layer, ~2.9 ms/step over PCIe). Measured per-layer expert time 525 / 533 µs per GPU, median imbalance 8 % (p90 23 %) → recoverable ~25–40 µs per ~1.8 ms layer (~2 %), cancelled by the partial transfer | Not built |
| Tensor-core decode indexer (`WW_DECODE_INDEX_MMA=1`, mode 2 as on prompts; new output class) | `dim1` | ~400k ×6 essays: 175.0 / 173.4 vs 169 / 169 tok/s (+2.9 %; acceptance 0.79 vs 0.77). 25k C4 / C6: on 521 / 528 and 534 / 534, off 509 / 511 and 525 / 518 (+2–3 %). Quality: GSM8K-200 98.5 %, HumanEval 159/164 (current class), needles 10/10 at ~100k and ~400k (`tools/needles.py`) | **Deployed as round 33** |
| Tree speculation, upside probe (`WW_TREE_PROBE=1`: the drafter's runner-up at the first position via `ds4_markov_tree`, compared with the target's token when the first draft is rejected) | `tp1` | Code edits (C1/C4, 3,500 rounds): first draft rejected in 17.9 % of rounds, the runner-up matches in 50 % of those (8.9 % of rounds); essays (~100k, C1, 1,000 rounds): 18.8 %, 48 % (9.1 %). At ~1–1.5 extra tokens per rescued round that is +4–5 % tokens per round at one session, less or negative at ≥2 sessions (extra verify rows cost expert reads, see the draft-gate row). Full design mapped (exact version needs per-row positions, ancestor-masked window/indexer, per-path CSA2 pairs, per-node Engram, commit compaction) | Not built (upside too small) |
| Attention on both GPUs for decode — cost model | hop microbench | Event-ordered cross-GPU hop (kernel + 256 KB copy) ≈ 15 µs. Simplest exact split: owner keeps indexer and wo_b, peer takes 32 heads (wq_b half, attention core, wo_a half) and returns its wo_a output: 2 hops per layer. From the C6 profile: saves ~2.4 % (attention core) + 1–2 % (projections), costs ~1.7 % (hops) → net ≈ +2–3 %, for a ~3.5 GB peer KV mirror at 6 × 400k and invasive KV/rollback/snapshot changes | Not built (upside too small) |

## Rounds 34 to 42 memory pressure and decode trials

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| **Production fault (2026-12-01 11:10):** round 33 production, six 100k decode waves then six 400k primes → `CUDA MoE error 700`, Xid 31 (MMU FAULT_PDE, GPC read) on GPU 1; engine restarted by Docker. Production rolled back to round 31 | `tp2-round33` | Reproducer `/tmp/c46/rep33.sh` (fresh container, 6 × 100k decode ×3 waves, then 6 × 400k prime): round 33 0/4 faults, round 31 0/4 faults — rare and not attributable. Long-context profile shows each layer freeing pooled transients (expert-cache reclaim, ~19k `cudaFree` per 6 s) that the next layer re-allocates — the class of free that raced peer-stream copies in rounds 16/18 | Open (watch) |
| `WW_FULL_RECLAIM=0` (decode full slots stop reclaiming pooled transients) at ~400k ×6 | `fr1` | 59.8 / 47.4 tok/s vs 166.2 / 170.7 — the pool then keeps the primes' prompt-sized buffers and the expert cache thrashes. Reclaiming is the lesser evil on its own | Rejected alone; testing with `WW_POOL_TRIM=1` |
| Pool trim after prompts at 6 × 400k (`WW_POOL_TRIM=1`, with and without full reclaim) | `fr1` | Both arms faulted (Xid 31 GPC FAULT_PDE on GPU 1) during the 400k primes (12:55, 12:58) — a pooled buffer was still read after being freed. Re-runs on `fa1`: 0/7 faults with the same settings — rare, timing-dependent | Rejected (trim) |
| Deferred frees ordered against both GPUs (`WW_FREE_ALL_DEVICES=1`: `ds_free` also records an event on the other GPU's null stream and frees only once both completed) | `fa1` | Hardening for the free-while-peer-reads class: 0 faults in 4 arms with it (0 in 4 without on these runs too — not provable either way). Cost: one extra event per free | Adopted as hardening (round 34) |
| 100k long-context decode, vLLM warm-up behaviour | `longdec2` | vLLM's waves at ~100k ×6: 107 → 167 → 214 tok/s (kernel compilation for new shapes); ~400k: 196 / 202 / 207. Native: 100k 181 / 179 / 184; 400k first attempt hit the 11:10 fault | — |
| Long-context decode profile (round 33, mid-wave at ~400k ×6) | `pld2` | GPUs only 34 / 43 % busy; per ~1.7 ms layer pass ~0.7 ms of host time is `cudaMalloc` (attention transients) + `cudaFree` (expert-cache reclaim of the pool) + `cudaMemGetInfo` — the reclaim/re-allocate ping-pong at the memory edge | Open: needs a fixed transient arena that the expert cache does not reclaim, sized for decode |
| Reclaim the largest idle transients first (`WW_RECLAIM_LARGE_FIRST=1`) | `rl1` | ~400k ×6: 167.7 / 168.5 vs 170.6 / 176.7; ~100k: 187.8 / 190.1 vs 186.4 / 190.4 — the churn is absorbed by the host lead | Rejected |
| Round 34 gate (round 33 + `WW_FREE_ALL_DEVICES` + reuse invalidation on scratch regrowth) | `tp2-round34` | 5/5 fresh-boot 196k clean (15.24–15.33 s); 505k 43.62 s; decode C4 / C6 515 / 523; the production failure sequence (6 × 100k decode ×3, then 6 × 400k prime) clean | **Deployed as round 34** |
| Reclaim floor (`WW_RECLAIM_MIN_MIB`: never reclaim idle transients below n MiB) at ~400k ×6 | `rm1` | 32 MiB: 174.9 / 166.7, control 171.8 / 168.0, 128 MiB: 137.6 / 125.7 (keeps prompt leftovers → expert thrash). Allocator behaviour ruled out from four directions (evict, trim, large-first, floor) | Rejected |
| Long-context decode critical path (profiles `pld2`, `pldnw`) | `tp2-round34` | At ~400k ×6 the host lead collapses (median 115–133 µs, 24–30 % of kernels start within 20 µs of launch): the step is host/latency-bound. Biggest block: the per-layer route read-back (`res_wait`, 2 syncs, 346 µs of a ~1.7 ms layer), then acquisition with ~0.4 expert misses per layer (essays leave the code-tuned pinned set; each miss uploads 12.7 MB). NOWAIT moves the wait instead of removing it (14.8 vs 11.7 event syncs per layer, MoE 848 vs 757 µs per layer). A miss must be resolved inside its layer, so removing the sync needs misses computed elsewhere (vLLM: CPU expert pools) or a miss-free cache | Open: CPU execution of missing experts |
| **OOM: essay decode, then 6 × 100k concurrent prompts** (production round 34 config, `tools/long_ctx_decode.py` after two short essays) | `cpuexp3/4` | 2/2 runs: four of six 100k primes failed `cudaMalloc(251658240 bytes): out of memory` on device 0 (39–223 MiB free after `reserve` evicted 11–24 slots); without the essays the same primes pass (181 tok/s). Essays fill the LFU with cold experts; their slots were freed with `cudaFreeAsync` into the default pool, which only returns whole free chunks, so evicting the computed amount freed almost nothing for `cudaMalloc`. Trimming on the OOM retry alone did not help | Fixed in round 35 (`reserve` syncs, trims and keeps evicting until the bytes are really free) |
| `reserve` evict-until-free fix (round 35) | `cpuexp5` | Same sequence: no OOM, prime 46.6 s (as without essays), decode 185.6 / 182.0 tok/s at ~100k ×6; one reserve evicted 99 slots to free 113 MB (pool fragmentation) | Superseded (see the next two rows) |
| Round 35 gate with the evict-until-free `reserve` (sync + `cudaMemPoolTrimTo` on every evicting reserve) | `tp2-round35` | Fresh-boot 196k: 4/5 clean (15.30 s), run 4 Xid 31 FAULT_PDE (virtual read) on a GPU. Trimming unmaps freed slot memory; before, an evicted slot stayed mapped in the pool, so a late reader (peer or side stream) read stale but valid memory. The trim made that read fault | Rejected |
| Round 35b: the forced release only after a transient `cudaMalloc` fails (waits for both devices, trims, evicts 8 slots at a time until the bytes fit), `reserve` unchanged from round 34 | `tp2-round35b` | Essays then 6 × 100k: no OOM, prime 46.6 s, decode 182.6 tok/s. Gate: 5/5 fresh-boot 196k clean (15.24–15.30 s), 505k 43.65 s, decode C4 / C6 517.7 / 522.1 (`--vary 11`, round 34 on the same harness 501.1 / 514.5), production failure sequence (6 × 100k decode, 6 × 400k prime) clean | **Deployed as round 35b** |
| Lazy capacity query (`WW_LAZY_CAPACITY=1`: decode layers whose experts are all resident skip `capacity()`, i.e. `cudaMemGetInfo` + idle-transient reclaim; the 6 × 400k profile had 29k `cudaMemGetInfo` / 20k `cudaMalloc` / 20k `cudaFree` per 6 s) | `tp2-round35b` | ~400k ×6 essays (after two short essays): 162.7 / 163.7 vs control 160.3 / 162.8 tok/s (+1 %, within noise) | Rejected (code kept, off) |
| `WW_FULL_RECLAIM=0 WW_POOL_TRIM=1` re-tested after the round-34 free-ordering fix | `tp2-round35b` | ~400k ×6: 143.6 / 148.0 vs 160.3 / 162.8 (−10 %), no faults | Rejected |
| Long-context decode profile, round 35b + lazy capacity (`plz`, 6 s during a 6 × 400k essay wave) | `tp2-round35b` | Some GPU running a kernel 54 % of the time, 61 % counting copies; each GPU alone 29 / 36 %. Per MoE layer pass: ~120 kernel launches, 5 fresh transient allocations, ~6 `cudaMemGetInfo`. The biggest GPU-idle transitions are `mx_sum → prepare` (host time between dense linears, 0.9–1.4 s per 6 s), `mx_sum → slot_table_set` (expert misses: eviction + upload bookkeeping, 0.5–0.8 s) and `mx_sum → build_decode_descriptors` (route read-back, 0.5–0.6 s). `WW_ALLOC_TRACE=1` (new diagnostic) shows the pool misses spread over attention, shared-expert and residual buffers whose sizes change every step | Analysis |
| Transient pool size classes at 400k (`WW_POOL_CLASSES=1`) | `trace1` | Pool misses drop ~5× (trace), but decode 159.6 / 167.4 vs control 160.3 / 162.8 tok/s (+1.5 %, noise). With lazy capacity and the reclaim variants, five ways of cutting allocator calls are now flat: the host time they free does not turn into GPU work | Rejected at 400k (still costs fresh 196k +6 %) |
| Host CPU profile of the 6 × 400k decode (`perf record --call-graph dwarf`, 6 s, round 35b) | `perf1` | The engine's main thread is 100 % busy: cuEventSynchronize 21 %, cuMemFree 12 %, cuMemGetInfo 12 %, launches 10 %, synchronous DtoH 6 %, cuMemAlloc 6 %, own Rust ~13–24 %. Nsight CUDA backtraces: per step ~36 synchronous DtoH copies (`ds_copy_f32`: the decode compressor pulls each session's kv / gate projections of layers 2, 8, 14 to the host for pair pooling) and ~42 route read-backs | Analysis |
| Device-side decode pair pooling (`WW_DECODE_DEVICE_PAIRS=1`: the unpaired row stays a row of the retained projection on the device; verification keeps the block's projections, rollback points the pending row at the right one; snapshots read it back) | `dpair1` | ~400k ×6: 166.3 / 168.3 vs 160.3 / 162.8 tok/s (+3 %); outputs coherent (values within 1e-5 of the host pooling, packed bytes as on prompts) | Candidate (quality probe pending) |
| Sync-free MoE decode (`WW_SYNC_FREE=1` + `WW_CPU_EXPERTS=1`: the GPU publishes slot-less routes to the CPU pool and keeps the combine list; peer rows collected at the upper bound with the count read over P2P; no route read-back) without promotion | `sf1` | ~400k ×6: 111.1 / 103.5: every cold route of the essays stays on the CPU (~5 experts per job, mean 990 µs) | Rejected (needs promotion) |
| Sync-free + promotion from a GPU-written miss log (sequence-tagged ring in mapped memory; the host promotes asynchronously) + device pair pooling | `sf2` | ~400k ×6: 166.1 / 166.4 tok/s — same as device pair pooling alone; CPU jobs ~0.4 per layer, mean 259 µs | See the next rows |
| Pinned experts out of the eviction order (host profile: every eviction scanned past ~5k pinned entries with a SipHash `pinned.contains` each, ~8 % of the main thread at 6 × 400k). Bit-identical: pinned slots were never evicted | `ev1` | ~400k ×6 essays: 170.7 / 175.5 vs 160.3 / 162.8 tok/s (+7 %) | **Adopt** (25k check running) |
| Eviction fix + device pair pooling | `ev1` | ~400k ×6: 172.0 / 180.6 | Candidate |
| Eviction fix + device pair pooling + sync-free MoE with CPU experts and promotion | `ev1` | ~400k ×6: 181.9 / 179.0 (vLLM ~207) | Candidate |
| Round 36 deployed on quick A/B numbers (user request, no 5-boot gate): eviction-order fix + `WW_DECODE_DEVICE_PAIRS=1` | `tp2-round36` | 25k C4 / C6 533.5 / 530.8 vs 517.7 / 522.1 (round 35b); ~400k ×6 172.0 / 180.6 vs 160.3 / 162.8 | **Deployed as round 36** |
| Sync-free publish on a side stream (job build + input copy beside the expert kernels) | `sf3` | 25k C6 (4 waves): 526.6 vs 535.1 device pairs alone (−1.6 %, was −4 %); ~400k ×6: 178.8 / 180.4 vs 172.0 / 180.6 (+2 %, noise) | Rejected (flat; code kept, off) |
| Decode-only pool size classes (`WW_POOL_CLASSES=2`) with sync-free | `ev2` | ~400k ×6: 180.7 / 185.9 vs 181.9 / 179.0 | Rejected (noise) |
| Fused GEMV (`WW_FUSED_GEMV=1`, one launch per MXFP8 projection) re-tested at 400k | `tp2-round36` | ~400k ×6: 174.8 / 176.3 vs 172.0 / 180.6 — launch count is not the limiter | Rejected again |
| Clean mid-decode profile (`p36`, capture 15 s into a 6 × 400k wave; earlier 400k captures overlapped the wave-start prefix restores) | `tp2-round36` | GPU idle 8.0 s (both GPUs, 6 s): cudaFree 1.78 s, cudaMalloc 1.05 s, cudaMemGetInfo 0.88 s on the critical path between kernels; 1.4 s waiting on cross-device dependencies, 0.9 s host code | Analysis |
| Stream-ordered transients (`WW_ASYNC_TRANSIENTS=1`: `ds_alloc_f32` uses cudaMallocAsync on the legacy stream from the default pool; `ds_free` frees with cudaFreeAsync on a side stream ordered after both devices' queued work) | `at1` | ~400k ×6: 181.8 / 182.7 vs 172.0 / 180.6 (+3 %), prime 198.8 s; 25k C6: 552.0 vs 535.1 (+3 %; vLLM 531) | **Deployed as round 37** (quick A/B) |
| Try the pool before making room (`WW_RESERVE_ON_FAIL=1`: with stream-ordered transients, `buffer()` allocates first and only runs `reserve` (cudaMemGetInfo + slot evictions) and the forced release when the pool cannot serve the bytes) | `rf1` | ~400k ×6: 198.0 / 195.0 vs 181.8 / 182.7 (+8 %; vLLM ~207), prime 198.6 s; 25k C6: 551.5 vs 552.0 | **Deployed as round 38** (quick A/B) |
| Round 38 mid-decode profile (`p38`, 6 × 400k) | `tp2-round38` | GPU idle 7.1 s (both GPUs, 6 s): allocator calls gone from the gaps; 2.66 s waiting on the other GPU, 1.6 s host code, 1.0 s launch latency, 0.45 s cudaMemGetInfo. The cross-GPU waits are producer waits, not copy time (copies 4–13 µs): per MoE layer ~2.5 dense-input handoffs (avg 131 µs) and the peer expert collect (114 µs) — owner/peer imbalance. Expert-miss uploads: 3,654 per 6 s at 232 µs | Analysis |
| CPU experts on round 38 (`WW_CPU_EXPERTS=1`, synchronous route path + async promotion) | `tp2-round38` | ~400k ×6: 190.4 / 205.2 vs 198.0 / 195.0 (flat) | Rejected |
| CPU experts + sync-free on round 38 | `tp2-round38` | ~400k ×6: 170.3 / 186.3 (worse) | Rejected |
| Regime check, round 38 vs the stored vLLM numbers | `tp2-round38` | C1 (`--vary 7`) 316 vs 260; C4 545 vs 482; 25k C6 552 vs 531; ~100k ×6 204.6 / 211.0 / 193.1 vs ~214 (warm); ~400k ×6 ~196 vs ~207. Only 400k still trails | Analysis |
| Owner-side full copies of the tensor-parallel dense weights for decode (`WW_DECODE_FULL_DENSE=1`; wq_b, wo_a, wo_b, head: 4.03 GiB over both GPUs) | `fd1` | Default cache limit: out of memory at boot (pinned hot set + copies). `WW_MOE_CACHE_GIB=77`: ~400k ×6 167.6 / 168.3 vs 198.0 / 195.0 (−15 %): less expert-cache room and all dense work back on one GPU | Rejected |
| Stream-ordered layer-20 decode handoff (`WW_DECODE_PEER_MOVE=1`: peer copy after an event wait instead of D2H + H2D through the host) | `pm1` | ~400k ×6: 177.4 / 181.7; 25k C6: 541.4 vs 552 | Rejected (noise to −2 %) |
| CUDA-graph groundwork: every launch, async copy, memset, event record/wait, cuBLAS and cub sort routed through `ds_stream()` (`native/stream.cuh`: the legacy stream unless a capture stream is set for the device) | `sh1` | 25k C6: 555.3 vs 552.0 (same session), output hashes identical | Kept (neutral) |
| Host CPU profile at round 38 (6 × 400k) | `perf2` | Main thread: 43 % in cudaEventSynchronize (waiting on the GPUs), own Rust 6.6 %. GPU or copy engine busy 78 %, each GPU 35–42 %; per GPU, expert `project` 37–41 % (~97 µs, near memory bandwidth), dense `mx_project` 22–24 %, attention ~8 %, `build_decode_descriptors` 4 % (20.7 µs single-block). Host-side cuts no longer pay | Analysis |
| Parallel decode descriptor builder (`WW_FAST_BUILD=1`: routes staged in shared memory, block-scan offsets instead of a serial loop) | `fb1` | 25k C6: 560.8 vs 552–555, output hashes identical; ~400k ×6: 197.8 / 193.6 vs 198 / 195 | **Round 39** (gate running) |
| Round 39 gate | `tp2-round39` | GSM8K-200 98.5 %, HumanEval 159/164, needles 5/5 at ~400k and 4/5 at ~100k (one empty answer, likely the 400-token budget), 5/5 fresh-boot 196k clean (15.25–15.36 s), 505k 43.6 s, essay → 6 × 100k OOM sequence clean (208.5 tok/s), no Xids. **But** 6 × 400k decode after three 6 × 100k waves: 116 (gate) / 152.5 (repeat) vs 170.5 on round 35b | Regression found |
| Bisection of that sequence (`rep33.sh`) | `tp2-round39` | Both allocator flags on (rounds 37–38): 152.5; both off: 175.1; `WW_ASYNC_TRANSIENTS=1` alone: **CUDA 700 illegal memory access** during the 100k decode. The stream-ordered transients are unsafe without try-first allocation and cost ~13 % once the pool holds earlier sessions' buffers | **Rolled back**: `WW_ASYNC_TRANSIENTS=0 WW_RESERVE_ON_FAIL=0` in production (rounds 36 and 39 changes kept) |
| Expert-cache cost of a 2.6 GB KV mirror (`WW_MOE_HEADROOM_MIB=6758`) | `tp2-round39` | ~400k ×6: 160.7 / 163.7 vs ~172 / 181 (round 36 config; the same-session control crashed, see next row) | Analysis: ≈ −7 to −10 % |
| Production config Xid 31 (FAULT_PDE, GPU f1:00) during 6 × 400k concurrent prime | `tp2-round39`, flags off | Hit at 00:40 (bisection C) and 01:07 (cost-test control); clean in the gate, bisection A/B and other runs. Intermittent; crash-rate bisection round 39 vs 35b queued | Open: crash-rate bisection, fresh boot + 6 × 400k prime ×3 each: round 39 0/3, round 35b 0/3 (prime 198.7–198.9 s). Too rare to attribute |
| Tensor-parallel decode attention (`WW_DECODE_TP=1`: heads 0-31 on the owner, 32-63 on the peer from mirrored window rings / compressed rows / picks; `wq_b` split; `wo_a` halves as standalone decode projections; `wo_b` halves) | `tp2` | 25k C6: 544.0 vs 538.9 control (+1 %, noise; outputs differ: wo_b split sum order). ~400k ×6: 141.5 / 138.9 vs ~172 / 181 (−20 %): the peer mirrors take expert-cache room, misses rise | Rejected (code kept, off) |
| Expert-cache headroom (`WW_MOE_HEADROOM_MIB`) at ~400k ×6, round 39 production flags, same session | `tp2-round39` | 4096 (default): 176.1 / 177.7; 2048: **Xid 31 / CUDA 700 during the prime** (GPU e1:00); 1024: 193.8 / 191.8 (+9 %), prime 198.9 s | Blocked by the fault: more cache room is a real gain. Hypothesis: evicted slots freed with `cudaFreeAsync` ordered only after their own device's legacy stream; the other GPU (peer copies, shard building) or a side stream still reads them, and under pressure the pool unmaps the memory. Fix candidate `WW_SLOT_FREE_ALL=1` (free on a side stream after both devices' work) under test |
| Xid 31 reproducer and root-cause narrowing (`WW_MOE_HEADROOM_MIB=2048`, 6 × 400k prime) | `sf4` | 2/2 faults within ~1 min of the prime (one with `WW_SLOT_FREE_ALL=1`: slot-free ordering is not it). `WW_DEBUG_SYNC=1` (device sync at every prompt chunk): no fault, prime 198.8 s. `WW_TP2_ASYNC_PEER=0`: 0/2 faults, prime 198.7 / 198.7 s. The fault is asynchronous TP2 peer prefill work running across a chunk boundary while memory pressure evicts slots | Fix: `WW_TP2_ASYNC_PEER=0` (no prime cost); validating with 1 GiB headroom |
| **Round 40** validation: `WW_TP2_ASYNC_PEER=0` + `WW_MOE_HEADROOM_MIB=1024` (round 39 image, allocator flags off) | `tp2-round39` | ~400k ×6 fresh: 196.4 / 194.9 and 193.5 / 199.4 (vs 176.1 / 177.7), primes 198.7 / 198.8 s, 0/2 Xids; mixed sequence (3 × 6 × 100k, then 6 × 400k): 100k 207.8 / 216.2 / 214.6, 400k 191.5 (vs 152.5 / 175.1), 0 Xids; 25k C6 542.2 (flat) | **Deployed as round 40** (quick validation, no 5-boot 196k gate) |
| Expert lookahead probe (`WW_LOOKAHEAD_PROBE=1`, router on the attention input), ~400k ×6, round 40 | `la1` | recall 58.7 % of routed experts (42.0 per layer, 44.7 predicted); 0.40 misses per layer, 41.9 % of them predicted (previous step's routes: 4.3 %) | Built `WW_PREFETCH` |
| Allocator flags (`WW_ASYNC_TRANSIENTS=1 WW_RESERVE_ON_FAIL=1`) re-tested with `WW_TP2_ASYNC_PEER=0`, 1 GiB headroom | `tp2-round39` | ~400k ×6 fresh: 197.7 / 209.5; mixed: 100k 219.7 / 219.3 / 224.5, 400k **209.0** vs same-session control 214.1 / 213.8 / 209.4 and 194.1; no Xids, no errors. The earlier regression and CUDA 700 were the async-peer race | **Deployed as round 41** |
| 512 MiB headroom | `tp2-round39` | ~400k fresh 197.5 but requests failed (`growing compressed GPU rows` error 2); mixed: 400k primes failed OOM | Rejected (1 GiB stays) |
| Harness correction | — | `rep33.sh` (mixed sequence) exported its own `WW_TP2_ASYNC_PEER=1` after the caller's settings, so every mixed run on 2026-12-02 (round 40 validation, allocator re-test, controls) ran with async peer prefill ON. Comparisons stay like-for-like; fixed (caller settings now override) | — |
| Hot set from code + prose stats (`plans/cold-mixed.json`: Nov 29 coding stats + 100k prose decode stats, equal weight; 1,455 of 4,900 cold experts changed) | `tp2-round39`, round 40 flags | ~400k ×6 fresh (prose): 204.5 / 203.0 (+4 %); 25k C6 coding: 524.8 vs 555.2 same session (−5.5 %); the mixed run hit the async-peer Xid (harness bug above) | Rejected: the production workload is coding agents |
| Expert prefetch during attention (`WW_PREFETCH=1`, max 2 per device and layer: lookahead router on the attention input, routes read back once attention is queued, copies ordered after a pre-attention event, in-flight experts landed with a stream wait at MoE time) | `pf1`, round 40 flags | ~400k ×6: 177.3 / 161.6 vs 194.9 / 191.7; 25k C6 508.8 vs 556.9 (outputs identical); mixed 100k 198.9 / 185.1 / 183.0, 400k 169.6 (first mixed run with async peer correctly off). The extra router, readback and host wait per layer cost more than the hidden uploads; speculative uploads evict useful slots | Rejected (code kept, off) |
| Round 41 gate (round 40 + `WW_ASYNC_TRANSIENTS=1 WW_RESERVE_ON_FAIL=1`), harness fixed | `tp2-round39` | GSM8K-200 98.5 %, HumanEval 159/164; 5/5 fresh-boot 196k clean (15.24–15.28 s); 505k 43.70 s; decode C1 / C4 / C6 (`--vary 7`) 323.3 / 556.2 / 571.3; essay → 6 × 100k 223.3. **But 2 Xid 31 (GPU e1:00) with async peer OFF**: one during the 100k needle test (single session), one in the mixed sequence's 400k prime (mixed 100k 222.5 / 228.1 / 237.6, then 400k failed) | **Round 41 rolled back**: stream-ordered transients are unsafe (frees ordered only after the legacy streams; a side-stream reader can still use the buffer) |
| Round 40 gate (rollback config, harness fixed) | `tp2-round39` | GSM8K-200 98.5 %, HumanEval 159/164; needles 100k 4/5 (the depth-0.3 miss answers correctly with 2,000 tokens: reasoning budget, not retrieval), 400k 5/5; 5/5 fresh-boot 196k (15.23–15.28 s); 505k 43.68 s; mixed 100k 216.9 / 200.4 / 205.9, 400k 202.8; decode C1 / C4 / C6 324.6 / 548.6 / 555.8; 0 Xids. **But essay → 6 × 100k: 4 OOM request errors** (`CUDA MoE error 2`), repeated 2/2 at 1 GiB headroom | 1 GiB too tight |
| 2 GiB headroom (async peer off) | `tp2-round39` | essay → 6 × 100k: 207.0 / 210.0, 0 errors (2/2); ~400k ×6 fresh 195.0 / 191.8 (same as 1 GiB) | **Round 42** = round 40 with 2 GiB headroom |
| Round 42 mixed check | `tp2-round39` | 100k 207.6 / 204.1 / 198.5, 400k 196.0, 0 Xids, 0 errors | **Deployed as round 42** (gate results of round 40 apply: only the headroom changed) |
| Mechanisms (summary) | — | Rounds 37–38 never ran out of memory: they faulted because async frees were ordered only after the two legacy streams while side streams still read the buffers (old `cudaFree` implicitly synced every stream), and the async pool's reserved memory is invisible to `cudaMemGetInfo`, which shrank the expert cache at 4 GiB headroom (the 152.5 mixed run). Round 40's OOM is separate: at 1 GiB headroom, MoE allocations without an evict-and-retry path (`CUDA MoE error 2`) exceed the free memory after essay decode | [Round 43 allocator results](results/decode/round43-allocator.json) |

## Round 43 allocator and release gates

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Round 43 control A, original round 42 image and settings (2026-12-02) | 2 GiB headroom, async transients and allocate-first both off, async peer off. Seed 4242 for 6 × 101k after two essays, then 4292 for 6 × 401k. Fresh prefix tier, 600 W per card. | 101k cold prime 46.54 s, decode 207.1 / 203.6 / 206.6 tok/s. 401k cold prime 199.10 s, decode 186.6 / 183.2 / 180.3 / 187.9 / 187.0 / 184.6 tok/s (median 185.6). Every request completed, zero new Xids. | Same-session control. [Measurements](results/decode/round43-allocator.json) |
| Round 43 first stream-ordered candidate | `e4310a7`, 2 GiB, async transients + allocate-first, same essays and seeds | Greedy essay hashes matched control A. Six MoE kernel scratch retries on the two cards requested 723–841 MiB. Five of six 101k prefills completed. One returned FlashInfer sparse MLA attention error 2. Zero Xids. | Rejected during the 100k prime. No decode throughput measurement. [Measurements](results/decode/round43-allocator.json) |
| Round 43 allocate-first with 1 GiB headroom | `503bcae`, async scratch off, allocate-first on. Same essays and seeds as control A. | 101k prime 46.6 s, decode 220.1 / 223.3 / 224.6 tok/s. 401k prime 199.3 s, decode 199.5 / 197.1 / 191.9 / 201.1 / 205.7 / 199.3 tok/s (median 199.4, +7.4% vs control A). Both essay hashes matched. All requests completed, zero Xids. | Passed the mixed and essay sequence. This comparison also changes headroom. [Measurements](results/decode/round43-allocator.json) |
| Round 43 stream-ordered candidate after the attention fix | `5998097`, 1 GiB, both allocator flags on, same essays and seeds | Direct lifetime test passed 12/12 across both GPUs, including pending reads and address reuse. Six GPU pressure/attention tests passed. Both essays matched. All six 101k requests failed allocating a 1,440 MiB transient on GPU 0 during the cold prime. Three native MoE kernel-scratch retries and four plain reservations completed. Zero Xids. | Rejected at 1 GiB. No decode measurement. [Measurements](results/decode/round43-allocator.json) |
| Round 43 allocate-first repeat after attention changes | `5998097`, 1 GiB, async scratch off, same essays and seeds | 101k cold prime 46.6 s and median 224.0 tok/s. 401k cold prime 199.9 s and median 201.25 tok/s. Both medians gained 8.4% over control A. All six clients completed every wave. Exact essay hashes and completion-token counts matched. Zero Xids. | Gain repeated. [Timings, waves and edit hashes](results/decode/round43-allocator.json) |
| Round 43 reuse of retired scratch under allocation pressure | `254d6ff`, async scratch and allocate-first on, 1 GiB, same seeds and essays | All six 101k cold prefills completed in 48.76 s. Across the run, the allocator recovered 7,455 times by reusing a returned buffer and attempted 51 idle-scratch trims before further pressure recovery (34 released memory and 17 found the cache empty). The first decode wave returned CUDA MoE error 2 for all six clients. The last allocation retry requested a 13,315,584-byte expert slot on GPU 0 and evicted zero slots. Zero Xids. | Rejected. No successful decode wave. [Measurements](results/decode/round43-allocator.json) |
| Round 43 control B, second boot of the original round 42 image | Same image ID, 2 GiB, both allocator flags off, same two essays and 101k seed as control A, fresh prefix directory | Both essays matched control A. During the 101k prime the kernel logged Xid 31 on GPU 2 (PCI F1:00), MMU read fault. Clients returned CUDA error 700. No completed prime or decode measurement. | Failed control. The baseline can fault with async scratch off. The fault report does not identify the allocation involved. [Kernel event and errors](results/decode/round43-allocator.json) |
| Round 43 stream-ordered scratch retry at 2 GiB | `254d6ff`, both allocator flags on, same essays and seeds | 5/6 cold 101k requests completed. One 240 MiB async allocation failed on GPU 0 with 247.2 MiB physically free and 5.39 GiB of unused pool reservations. Zero Xids. | Rejected. Pool slack and physical free bytes did not guarantee that the requested allocation could be served. [Measurements](results/decode/round43-allocator.json) |
| Round 43 fresh code-edit control, original round 42 | Maintained `decode.sh`, C1/C4/C6, five waves, `--vary 7`, four measured waves per client count | 320.7 / 541.5 / 545.9 aggregate tok/s. All 44 measured edits completed, zero Xids. | Fresh-server reference for the release gate. [All rates and output hashes](results/decode/round43-allocator.json) |
| Round 43 fenced slot reuse and pooled allocation growth margin | `f36f598`, both allocator flags on, 1 GiB and automatic pool-slack accounting. Same essays and seeds. | 101k cold prime 48.52 s and 193.9 / 199.5 / 204.0 tok/s. 401k cold prime 205.51 s and 169.7 / 205.5 / 223.7 / 225.4 / 226.0 / 222.8 tok/s (median 223.25, token-weighted harmonic mean 209.94). The next six-client edit wave returned a 12,669,440-byte parallel head-projection staging allocation OOM on GPU 0. Zero Xids. | Rejected under the mixed-to-edit workload. [Timings and error](results/decode/round43-allocator.json) |
| Round 43 physical-only expert budget | `1d4b676`, same 1 GiB async allocator settings as the preceding arm, plus `WW_POOL_SLACK_FREE=0` for expert-cache capacity | Six 101k prefills in 46.79 s. Decode 91.5 / 78.3 / 81.3 tok/s, versus 193.9 / 199.5 / 204.0 with automatic accounting. Zero Xids. | Stopped after three decode waves. Excluding reusable pool capacity hurt decode in this workload. No 401k measurement. [Measurements](results/decode/round43-allocator.json) |
| Round 43 repaired staging, async scratch on | `95667ea`, allocate-first, 1 GiB, automatic pool accounting, async peer off | 101k prime 48.66 s, decode 194.7 / 201.1 / 204.6. 401k prime 210.27 s, decode 154.0 / 206.7 / 224.5 / 229.0 / 227.9 / 226.8 (median 225.65). Post-401k edits C4/C6 541.7 / 542.7 tok/s, +5.5% / +7.9% over the async-off arm. All 60 measured edit content hashes and 6.2k / 60k / 196k answer and reasoning hashes matched. Zero Xids. | Passed the mixed sequence and subsequent edits with 1 GiB. The 101k-plus-401k clients took 481.3 s end to end, versus 467.1 s with async scratch off, including TTFT. [Timings and parity](results/decode/round43-allocator.json) |
| Round 43 release gate, allocate-first with async scratch off | `95667ea`, 1 GiB, 10 fresh containers, maintained `benchmarks/harness/gate.sh` | GSM8K 197/200 and HumanEval 159/164, no truncations or errors. Needles 4/5 at 100k with a 400-token answer budget and 5/5 at 2,000, plus 5/5 at 400k. Five cold 196k boots at 15.25–15.26 s, 505k at 43.67 s. Mixed 101k 217.9 / 223.4 / 225.9 tok/s followed by 401k 203.3. Essay → six 101k 218.9. Fresh C1/C4/C6 edits 323.1 / 548.7 / 554.9. All 44 measured edit answers and reasoning hashes matched the round 42 control. Zero Xids. | Passed the release gate. [Per-case results, timings and checks](results/decode/round43-release.json) |
| Round 43 release gate, always-async scratch | Same `95667ea` image and 1 GiB allocate-first settings as the plain run. Ten fresh containers, seed 4242. | GSM8K 197/200, HumanEval 159/164. Needles 4/5 at 101k with 400 answer tokens, 5/5 at 2,000, and 5/5 at 401k. Five fresh 196k runs at 15.315–15.410 s, 505k at 44.00 s. Fresh 101k decode 226.2 / 232.8 / 235.1 tok/s, then the first 401k wave 170.6. After two essays, 101k prime 48.35 s and first wave 194.7. Fresh edits C1/C4/C6 320.6 / 560.7 / 565.9, all 44 measured answer and reasoning hashes matched the round 42 control. Zero request errors or GPU faults. | Passed the release gate. Fresh 101k favored this configuration, while the essay-first burst and first 401k wave favored plain scratch. [Per-case results and timings](results/decode/round43-release.json) |
| Round 43 hybrid, phase-dependent slot budget | `692a6e1`, 1 GiB. Plain scratch on cold prompts and 101k, pooled for groups with ≥262,144 restored tokens and <8,192 new tokens. Mixed-origin two-GPU retirement checks passed 16/16. | After two essays, 101k prime 48.19 s and decode 188.1 / 86.5 / 180.9 tok/s. 401k prime 204.31 s and decode 210.5 / 210.5 / 217.9 / 221.2 / 218.1 / 214.9. Client wall times 157.93 s and 347.38 s, respectively. GPU 1 (E1:00) reported Xid 31, a virtual read fault, on the first subsequent 25k edit wave. | Rejected. All six 401k waves finished. The first edit wave failed before its client received usage. The kernel record identifies the device and access type, but does not identify the allocation. [Phase, stream and kernel records](results/decode/round43-hybrid.json) |
| Round 43 matched plain control for hybrid | Same `692a6e1` binary, `WW_ASYNC_TRANSIENTS=0`, 1 GiB, same essay and long-context seeds | 101k prime 46.73 s and 218.5 / 221.9 / 224.4 tok/s. 401k prime 199.26 s and 196.3 / 192.7 / 197.1 / 200.6 / 199.7 / 200.0. Client wall 113.65 s and 354.42 s. After 401k, edits C4/C6 517.0 / 514.6. A fresh 101k request submitted during restored 401k streaming and the restored request both completed. Zero GPU faults. | Passed all mixed phases. Before its fault the first hybrid matched both essays and every one of the 66 long-context client outputs, including reasoning and terminal status. It saved 7.03 s on the entire 401k workload and added 44.28 s at 101k. [Matched receipts](results/decode/round43-hybrid.json) |
| Round 43 hybrid with a checked phase transition | `47d73c9`, 1 GiB. Expert slots could use their pool capacity in either phase. Plain scratch could wait for a matching retired buffer. Each backing change drained both devices, retired incompatible idle buffers, and trimmed pool reservations on returning to plain. | Matched all 66 long client outputs. 101k prime 50.53 s, then 201.6 / 207.6 / 209.3 tok/s. 401k prime 213.24 s, then 190.2 / 209.0 / 220.7 / 223.6 / 224.9 / 220.3. The six 401k waves saved 11.45 s against plain. The cold prime cost 13.98 s extra. Total 401k client time was 356.95 s versus 354.42 s, and the two workloads together took 11.23 s longer. A checked transition retired 639,099,948 idle bytes before the short edit. About seven seconds later host GPU 2 (F1:00) reported Xid 31 on a virtual read. | Rejected. The completed transition bounds when the fault surfaced. Its source allocation is unknown. A later exact-size slot replacement experiment (`91e6593`) passed host tests and received source review only. [Matched timings, output digests and faults](results/decode/round43-hybrid.json) |
| Round 43 production selection | Qualified `95667ea` runtime, allocate-first on, plain scratch, 1 GiB per GPU and async peer off | Six 101k requests after essays completed, the 505k prompt and quality checks passed, and the ten-boot release gate recorded zero GPU faults. The same-session mixed comparison against round 42 moved median 101k decode from 206.6 to 224.0 and 401k from 185.6 to 201.25 tok/s on the preceding plain arm. The fresh edit release check measured 323.1 / 548.7 / 554.9 tok/s at C1/C4/C6. | Selected as the checkpoint. Explicit always-async mode retains the qualified lifetime fixes. The phase-switching experiments stay in the history at their measured revisions. [Release gate](results/decode/round43-release.json), [mixed controls](results/decode/round43-allocator.json) |

## Earlier CPU expert and scheduling trials

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| CPU experts for decode misses (`WW_CPU_EXPERTS=1`: the recipe's `libcpuexp_rt.so` dlopened, our own publish/combine kernels + stream memops; cold-plan routes without a slot go to a 20-core AVX-512 pool, hi/lo int8) without promotion | `cpuexp1` | ~100k ×6 essays: 135.5 / 134.8 vs ~185 tok/s. Every cold route stays on the CPU (~4 experts per job, mean 776 µs); the LFU had been caching them (0.4 misses per layer). Outputs coherent, 0 rescues / errors | Rejected (needs promotion) |
| CPU experts + asynchronous promotion (`WW_CPU_PROMOTE=4`: the CPU serves the miss while a side stream copies the expert into a slot after the layer's queued work; landed slots enter the LFU next layer) | `cpuexp5/6` | ~100k ×6: 178.4 / 173.6 and 180.5 / 176.5 vs 185.6 / 182.0 off; 10-core pool (`12-16,18-22`) 178.0 / 179.8. ~0.28 CPU jobs per layer, mean 186–294 µs: the owner stream waits for the pool about as long as the synchronous upload took, and the per-layer route read-back stays | Rejected for the synchronous path (code kept, off). Only pays off if the host read-back goes too (device-side publish, sync-free decode) |
| Two homes + merged expert pass re-run with grouped attention (`WW_HOMES=2 WW_HOMES_MERGE=1 WW_GROUP_ATTN=1`), C6 only | `gattn1` | C6 494.8 tok/s vs 554 / 551 on the single path with grouped attention (control 542) — still −11 %. Outputs identical. Grouping cut each lane's attention issue from ~4 × sessions to 4 launches and moved the two-home path from 484 to 495, so issue count was part of its cost but not the whole: the second router wait, the exchange copies and the remaining ~80 per-layer launches per lane keep the lanes from overlapping | Rejected for now (default off); the two-home design stays on the shelf until the per-layer launch count is far lower |
| Owner/peer expert split by divisor (`WW_OWNER_DIV`: the owner keeps `expert % div == 0`; hot pin, prompt and decode partitions and the device builder all follow it) — the round-20d profile showed the peer idle 20 % of the window while the owner computed | `c46-cold27` | Fresh 60k / 196k: div 2 (even/odd) 7.81 / 21.92; div 3 8.14 / 22.93; div 4 8.49 / 23.88 and 8.46 / 23.89. Monotonically worse: the peer branch (stage → experts → reduce → collect) is already the per-layer critical path, so moving experts to it lengthens the layer; the owner's extra kernels run alongside it. Per-chunk host split at div 2: total 883 ms, moe 672 (router_wait 470), attention 113 | Rejected (code kept, default 2) |
| Six-client decode profile on round 20d (nsys, 4 s during a C6 wave, 498 tok/s in that run) | `tp2-round20d` | Kernels 66 % / 67 % busy per GPU, copies 7 %, both idle 4 %; **one GPU idle while the other computes 20 % + 22 %**: per layer the owner runs attention + dense (~3.5 ms at ~30 rows) while the peer waits, then both run their experts. `project` (decode expert GEMMs) 26 % per GPU at 460 µs per launch, `mx_project` (dense GEMV) 8 %, attention ~12 %, `build_decode_descriptors` 1.4 %. P2P 15 GB per GPU per 4 s (3.4 MB average copy). The two-lane pipeline (rejected earlier: fixed costs at 30 rows) is the structural answer to the alternation; TP for the decode dense GEMVs would recover at most ~4 % | Recorded; trying speculative width first (more rows per step amortize the per-layer fixed costs) |
| Speculative width (`WW_SPEC_K`) on round 20d, equal state (empty prefix tier, GPU base state) | `tp2-round20d` | C4 / C6: K=7 480 / 502 (repeat 474 / 505); K=10 469 / 499; K=5 459 / 503. The default 7 stays | Rejected (no gain) |
| Two-lane decode pipeline re-tested on round 20d (`WW_DECODE_PIPELINE=1`, equal state) — the C6 profile's 42 % single-GPU idle is the owner-only attention/dense phase per layer | `tp2-round20d` | C4 396 / C6 432 vs 480 / 502 single-batch. Confirms the earlier rejection: the per-layer fixed costs of two half batches outweigh the overlap at ~30 rows per step | Rejected again |
| Prompt chunk size on round 20d (`WW_PREFILL_CHUNK`; cold experts are re-staged every chunk, so larger chunks amortize that traffic) | `tp2-round20d` | Fresh 60k / 196k: 8192 (deployed) 7.91 / 21.97; 12288 8.22 / 23.19; 16384 8.35 / 22.76. Larger chunks lose (bigger transients, longer per-layer chain); 16384 would also eat the ~4 GiB VRAM margin at 505k | Rejected |
| Cold ring size and CTA cap on round 20d | `tp2-round20d` | Fresh 60k / 196k: control 7.91 / 21.95; `WW_COLD_RING=512` 7.79 / 21.87 (within run-to-run noise, +3.2 GiB VRAM per GPU for the extra slots); `WW_COLD_CTAS=128` 7.89 / 22.14 | Rejected (no clear gain; ring 512 costs VRAM margin) |
| **Two-chunk prompt pipelining** (`WW_PIPELINE_PREFILL=1`): a prompt step carries two 8192-row chunks; per layer A's attention, A's router launched (`moe::prelaunch_router`, reused by `forward`), B's attention, then A's experts and B's experts, so the host's route wait and the peer's expert work of A overlap the owner's attention of B | `c46-cold31`–`c46-cold33` | Same-seed fresh 60k / 196k: single 7.85 / 21.86 and 7.90 / 21.92; pipelined 7.94 / 22.32, 7.93 / 22.28, with the prelaunch 7.90 / 22.28 and 7.91 / 22.29 (8,700 vs 8,855 tok/s). Host router waits halved (6.4 vs 13.2 s over the run) but the GPU time did not: the owner's stream is the critical path and its work did not shrink. Outputs: needles found, final answers identical, but the reasoning text changed; per-lane activation traces are identical for the non-paired chunks and for layers 0–2 of the first paired chunk, then lane A's layer-3 attention differs (sums −2.10e4 vs −2.24e4) — interleaving another chunk's earlier layers perturbs this chunk's later attention through state shared in the attention cache (not located) | Rejected for now (code kept, default off); the numerics question stays open |
| No-wait resident decode (`WW_RESIDENT_NOWAIT=1`): device-built descriptors with missing experts left out, expert kernels launched before any route read-back, counts mirrored to pinned memory right after the builders, misses fixed up after the kernels (upload + a small host-descriptor group, destinations appended), device-destination collect | `c46-cold34` | Bit-identical to production on the 6.2k prompt (decode path). Equal-state C4 / C6: on 478.5 / 502.0 and 476.8 / 502.1, off 477.0 / 507.7. The per-layer host wait was not on the critical path at these batch sizes (expert weight reads and the owner/peer alternation are) | Rejected for now (code kept, default off) |
| **Device-built prompt descriptors** (`WW_GPU_PROMPT_DESC=1`): three kernels turn the GPU router's packed routes and the layer's slot table into expert-major token-ascending rows, 128-row jobs, the cold rows for the ring path and the peer's reduce metadata (offsets/ids, destination slot, zero slots); the host reads back counts and cold rows (pinned mirrors) only | `c46-cold28`–`c46-cold30` | Byte-identical to the production class on the 6.2k prompt in all three variants. (a) cold rows read back behind the hot kernels: 8.55 / 24.21 s (60k / 196k; serialized the cold work); (b) pinned mirror + wait for counts before launching: 7.96 / 22.33 vs host path 7.82 / 22.70 — a wash (the host's ~200 ms of per-chunk descriptor work was already overlapped by the 4 slices; the GPU chain router → experts is the critical path); (c) launch the hot groups at upper bounds (rows and jobs padded with dummies) before the counts: 9.36 / 26.40 — the per-row kernels (quantize, activation, down-out) over 2× rows cost more than the wait saved. Also found and fixed: the peer's copy of the packed routes was ordered only after the link's begin event (recorded before the router kernel) — now ordered after the router | Code kept, default off; a first group at a ~50 % lower bound plus a remainder group after the counts would avoid the padding cost (estimated ≤ 2 %) |
| **Crash: Xid 31 after a 7.3k-token prompt** (production image 18c, latest builds, any config) | `tp2-round18c`, `c46-cold16/17/18` | A 7,335-token prompt (AGENTS.md summary, `warm.json`) completed its prefill and then faulted deterministically at speculative round 71 ("MMU Fault … FAULT_PDE" at the same virtual address in every process, "Out Of Range Address" warp exceptions on GPU 2). `WW_GPU_DISPATCH_SYNC=1` localized it to `resident: peer expert kernels on device 1`; slot tables and descriptors verified clean, no eviction pressure (≤4k slots per device). Cause: `forward_resident` launches both devices' expert kernels unconditionally, but a side whose route partition is empty for a layer (all six experts of the token have the other parity) builds no descriptors, so its kernels run the persistent descriptor storage as left by the previous layer — or, right after that storage grew for a new largest batch, uninitialized memory with garbage slot pointers. Fix: skip the launch (and collect) for an empty side (`300290c`). Repro on the fix: both requests complete (`fixRepro`), no Xid. Shipped to production as `tp2-round18d-20261129` = round-18c source (`14428a2`) + this fix | **Fixed; deployed** |

## Adopting what vLLM's prefill does (2026-11-29)

The same-script comparison (report `vllm-comparison-20261129.md`) put the native engine 21% behind vLLM on a fresh 196k prompt (23.4 vs 18.6 s) and 42% behind after decode (32 s). vLLM keeps every expert in one resident TP2 layout (plus a planned host set), routes on the GPU without per-layer host syncs, and prefers 16k-token chunks.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| 16,384-token prompt chunks, retried after the free fixes (the earlier CE fault was this race) | `WW_PREFILL_CHUNK=16384` on round 18b, fresh-process, 2 pairs | No faults, but slower: 16k 4.9 / 4.7 vs 4.3 / 4.4 s; 60k 9.4 / 9.3 vs 8.3 / 8.1 and 8.2 / 8.3 vs 7.7 / 8.7; 196k 27.0 / 26.4 vs 25.1 / 25.3 | Rejected; 8,192 stays |
| GPU router for prompt chunks (route on the GPU, read back only the compact routes) | `WW_GPU_ROUTER=1`, fresh-process, 2 pairs | 16k 4.2 / 4.0 vs 4.3 / 3.9 s; 60k 8.0 / 7.7 and 8.0 / 8.5 vs 8.5 / 8.6 and 8.4 / 8.6 (−5%); 196k 25.5 / 24.4 vs 24.7 / 24.4 (flat). Deterministic, not bit-exact with the CPU router (rare near-ties), like decode since round 14 | **Kept**, default, round 18c (restricted to TP2 chunks: with the router also on the full-slot tail path the tails looked 10–15% slower; third cold pair 4.4 / 7.7, 8.0 / 25.1 vs 4.1 / 8.4, 7.7 / 24.7; tails on vs off 0.81–0.88 / 0.79–0.93 / 1.38–1.45 / 2.57–2.64 / 3.35–3.63 / 4.29–4.50 vs 0.69–0.71 / 0.76–0.82 / 1.20–1.45 / 2.45–2.54 / 3.32–3.44 / 4.11–4.28 — within run-order noise; C4 / C6 605 / 574, outputs identical to the CPU router on all 10 prompts; fresh-process 196k gate 5/5 clean, first-request median 37.6 s in the day's late page-cache state) |
| Full-slot prompt path for every prompt length (vLLM-style single layout for prompts after decode) | `WW_FULL_TAIL_ROWS=524288` vs 24576, after a six-client wave, 2 pairs | 32k 9.9 / 10.0 vs 9.5 s (flat); 64k 15.3 / 15.6 vs 10.9; 128k 24.6 / 24.1 vs 18.0; 196k 36.2 / 36.0 vs 26.2 — the full path costs ~1.9 s per 8k chunk (NVMe-bound slot misses plus 16-row `project` jobs) against ~1.0 s for TP2 once its shards are warm, so TP2 wins above ~32k even in the decode-hot state; decode right after the prompt is better with the full path (505–512 vs 435 tok/s) | Rejected; 24,576 stays |

The remaining warm-server gap at 64k–196k (ft24: 10.9 / 18.0 / 26.2 s after decode vs fresh 8.3 / — / 24.3) is the first chunks' shard re-staging, which only a cheaper full-slot chunk (S8B on full slots without the intermittent fault, fewer misses) or resident shards could remove.

## Stream-ordered device frees (2026-11-29)

The vLLM comparison run on round 17 (C1/C4/C6 × 7 waves, the 28k warm-prefix decode bench, then cold 16k / 60k / 196k) faulted on the 196k prompt after ~26 s: Xid 31 "MMU Fault: ENGINE CE5" on the second Blackwell again, surfacing as `cudaMemcpy … unspecified launch failure`. Same class as round 16, a different buffer: after long decode the transient pool is full, every large prompt transient is `cudaMalloc`ed and `cudaFree`d per layer, and `cudaFree` does not wait for a peer device's copy engine that is still reading or writing the buffer under an event-ordered copy (head-parallel attention mirrors, peer staging, shard pushes all cross devices).

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| All device frees via `cudaFreeAsync` on the device's null stream | round 18 (pulled after ~15 min live) | Gate and C4/C6 clean, but the vLLM comparison rerun died on the 60k prompt with `cudaMalloc(640 MB): out of memory` and device 0 at 97.2 of 97.9 GiB: `cudaFreeAsync` returns `cudaMalloc` memory to the device's default mempool, whose release threshold the slot allocator sets to the maximum, so transient bytes leaked into the pool and `cudaMalloc` could not get them back. Production reverted to round 17 | Rejected |
| Deferred frees: `ds_free` records an event on the device's null stream and `cudaFree`s the buffer once that event has completed (checked on every later free and allocation; an allocation failure waits for all pending frees and retries) | round 18b (`tp2-round18b-20261129`) | The full vLLM comparison sequence (C1/C4/C6 × 7, 28k decode bench, cold 16k / 60k / 196k / 505k, six × 404k) ran clean with VRAM flat at 93.2 GiB per GPU; fresh-process 196k gate 10/10, first-request median 36.5 (n=10, 34.3–41.4) s; C4 / C6 604 / 569 tok/s, hashes identical to round 14 | **Kept**, default, round 18b | Short reproducer (fresh, 11k, three six-client waves, cold 196k + 60k) did not trigger the fault on round 17 either (3 of 3 clean on both images); 196k cold 28.5–29.6 s vs 29.7–30.7 on round 17 (flat). Fresh-process 196k gate 10/10 clean, first-request median 36.1 (n=10, 34.1–40.9) s; C4 / C6 605 / 571 tok/s, hashes identical to round 14 | **Kept**, default, round 18 |

## Round-17 soak (2026-11-29)

Mixed workload on the live image (`tp2-round17-20261129`, shipped settings): 11k warm-up, then three rounds of two six-client waves + eight random 0.3k–8k tails + 12.6k / 16.4k / 60k prompts, then a 196k prompt and three six-client waves — 69 requests, 0 API errors, 0 Xids. The 196k prompt after the mix took 27.9 s; the six-client waves right after it ran 439 tok/s (the TP2 prompt displaced full slots with rank shards; decode reloads them over the following minute — see the shard-share experiment below).

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Lower prompt-shard displacement so a solo long prompt evicts fewer full slots | `WW_PREFILL_SHARD_SHARE=0.4` vs 0.7 (2 pairs: warm-up, two six-client waves, 196k prompt, four six-client waves) | 196k 40.5 / 37.3 s vs 30.6 / 30.7; decode waves after it 288–290 / 456–457 / 478–488 / 492–494 vs 229–240 / 437–452 / 452–477 / 453–464 tok/s. The prompt pays 7–10 s for a 5–8% faster decode recovery; the displaced slots are the cost of a fast solo prompt | Rejected; 0.7 stays |

## Benchmark trap: transient pool size in the override (2026-11-29)

The benchmark Compose override (`/tmp/c46/override.yml`) pinned `WW_TRANSIENT_POOL_MIB` to 256 MiB while the shipped Compose, profile and model-cli template run 4,096 MiB. Every arm of today's A/Bs used the override, so the comparisons (rounds 14–17) are fair, but the absolute tail-TTFT and decode-after-prompt numbers in the rows above are pessimistic for production: with a 256 MiB pool the ~1 GB `weighted` buffer of an 8,192-row chunk is `cudaMalloc`ed and freed every layer, `capacity()` sees the dip in free VRAM and evicts experts, and the next layers upload them again. Measured on the same image (tails after a six-client wave, 2 pairs, 256 → 4,096 MiB): 1k 0.67 → 0.56–0.58 s, 2k 0.87 → 0.55–0.57, 4k 1.53 → 0.92–1.01, 8k 2.91 → 2.00–2.12, 12.7k 3.45 → 2.92–3.07, 16k 3.77 → 3.55–3.72; the six-client wave after the tails 438 → 505–510 tok/s with 16.8 → 13.0 expert uploads per decode step. The override now defaults to 4,096 MiB. Round 17 at the shipped pool size: 1k 0.54–0.56, 2k 0.56–0.58, 4k 0.93–1.08, 8k 2.04–2.20, 12.7k 2.96–3.04, 16k 3.51–3.61 s; six-client wave after the tails 502–504 tok/s, 12.7–12.8 uploads per decode step. Skipping the pool reclaim in `capacity()` for wide full-slot groups (as `WW_RANK_RECLAIM=0` does for rank shards) was flat at this pool size (0.44–0.67 / 0.51–0.65 / 0.95–1.00 / 1.99–2.09 / 2.92–3.20 / 3.57–3.71) and was not kept. An 8,192 MiB pool vs 4,096 (2 pairs, round 17): 0.56 / 0.49 vs 0.53 / 0.54; 0.58 / 0.58 vs 0.53 / 0.52; 0.96 / 0.97 vs 0.91 / 0.91; 1.99 / 2.03 vs 1.95 / 2.04; 2.98 / 3.23 vs 3.01 / 3.04; 3.52 / 3.73 vs 3.63 / 3.53 s; post-tail wave 520 / 507 vs 507 / 488 tok/s — flat, 4,096 stays.

## Full-slot prompt path: per-device host threads (2026-11-29)

Phase timing of the full-slot tails after two six-client waves (`WW_PREFILL_TIMING=1`, `WW_MOE_STATS=1`): a 2,112-row chunk took 1,176 ms, 933 of it in the MoE phase with 436 full-slot uploads (5.8 GB, synchronous `cudaMemcpy` from the page cache); 4,160 rows 1,788 / 1,470 ms / 606 uploads; 8,192 rows 3,259 / 2,644 ms / 1,012 uploads. The two devices' placements ran back to back on one host thread, so each GPU idled while the other's misses uploaded.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Peer and primary placements on separate scoped threads (as the TP2 rank threads do), one `Dispatch` shared by pointer | `WW_PROMPT_THREADS=1` | Tails after a six-client wave, off → on (2 alternating pairs): 1k 0.79 / 0.72 → 0.56 / 0.61 s; 2k 0.90 / 0.85 → 0.74 / 0.79; 4k 1.65 / 1.58 → 1.44 / 1.46; 8k 2.89 / 3.16 → 2.88 / 2.86; 12.7k 4.18 / 4.19 → 3.54 / 3.52; 16k 4.35 / 4.37 → 3.86 / 3.82; the six-client wave after the tails 441 / 460 → 467 / 474 tok/s; no faults | **Kept**, default, round 17 |

| Pinned double buffer for the full-slot uploads (eight rayon tasks fill, one `cudaMemcpyAsync`), per device | `WW_STAGE_FULL=1` | Tails after a six-client wave, off → on (2 pairs): 1k 0.58 / 0.70 → 0.63 / 0.66 s; 2k 0.82 / 0.82 → 0.83 / 0.79; 4k 1.51 / 1.46 → 1.58 / 1.54; 8k 2.80 / 2.82 → 2.81 / 2.75; 12.7k 3.46 / 3.73 → 3.67 / 3.59; 16k 3.85 / 4.12 → 3.97 / 4.09 — flat. The 400–1,000 uploads per tail are not what bounds it | Rejected; flag kept off |
| Parallel pread warming before each full-slot upload | `WW_FULL_PREAD=1` | off → on (2 pairs): 1k 0.62 / 0.56 → 0.76 / 0.65 s; 2k 0.82 / 0.74 → 0.84 / 0.73; 4k 1.61 / 1.53 → 1.60 / 1.52; 8k 2.86 / 2.90 → 2.75 / 2.79; 12.7k 3.47 / 3.54 → 3.69 / 3.57; 16k 4.01 / 3.90 → 4.09 / 3.92 — flat | Rejected; flag kept off |
| S8B recipe kernels for the full-slot prompt path (the pre-TP2 `WW_RECIPE_PREFILL` switch, `recipe_group<intermediate>` on full slots) | `WW_RECIPE_PREFILL=1` | First run faulted (Xid 31, intermittent: 1 of 2 with the device threads, 0 of 2 without, clean under `WW_DEBUG_SYNC=1`); when it ran, tails were no faster than the 16-row `project` path: with threads 0.80 / 0.92 / 1.61 / 2.86 / 3.48 / 3.66 s vs 0.56–0.61 / 0.74–0.79 / 1.44–1.46 / 2.86–2.88 / 3.52–3.54 / 3.82–3.86; without threads 0.91–0.96 / 0.97–1.01 / 1.70 / 3.03–3.19 / 3.82–4.34 / 3.91–4.37. The kernels are not the tail's limiter; the host-to-device uploads are (NVMe-bound at ~9 GB/s: pinned staging and parallel preads were both flat) | Rejected; off (retested on round 18c after the free fixes: 3 of 3 tail runs clean, tails flat — usable as the kernel for the static-placement prompt path) |

Nsight capture of a 4,143-token tail after a six-client wave on round 17 (2.4 s window): device 0 kernels 504 ms (21%) and memcpys 995 ms (41%: 1,332 host-to-device copies, 8.0 GB at 8.7 GB/s — the full-slot uploads, 2.3x more on device 0 than on device 1, whose cache holds more of its experts); device 1 kernels 479 ms, memcpys 490 ms. The kernels are the decode `project` path with 16-row jobs (3.6–3.9k launches per device at ~63 µs: ~100 per layer), not the S8B recipe kernels, so the trellis decode is amortized over 16 rows instead of 128. Next: make the S8B path work on full slots (above), and look at why device 0 misses so many more experts.

## TP2 collect: peer-side push raced with the owner's free (2026-11-29)

Found by the new agent-turn benchmark (`/tmp/c46/tailq.sh`: fresh server, 11k warm-up, one six-client wave, then fresh prompts 1k–16k): TP2 prompts of 12.6k / 16.4k tokens right after a decode wave faulted in 4 of 5 runs on rounds 13, 14 and 15 alike (Xid 31 "MMU Fault: ENGINE CE5" on the second Blackwell, surfacing as `CUDA Engram unpack failed (719)`), while every fresh-process 196k gate and the warm-server protocol (two waves, then 15.8k / 60k / 196k) had passed. Reproducer `/tmp/c46/rep16.sh` (warm-up, one wave, 12.6k then 16.4k).

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Bisect | round 13 / 14 / 15 images; `WW_TP2_SHARD_FROM_FULL=0`; `WW_TRANSIENT_POOL_MIB=4096` | All fault (4/5, 1/1, 1/1; 2/2; 2/3) | Not these |
| Serialize | `WW_DEBUG_SYNC=1`; `WW_TP2_ASYNC_PEER=0` | 2/2 and 3/3 clean | A race in the event-ordered peer copies |
| Same pull on an owner-side non-blocking copy stream (to overlap the copy with compute) | `cudaStreamNonBlocking` + events | Faulted again (reproducer 2 of 3 runs, Xid 31); `cudaFree` only synchronizes with the legacy null stream, so a transient freed by the host can still be under a non-blocking stream's copy. The null-stream placement of the pull is load-bearing, and the fresh-process cold controls showed no cost for it | Rejected |
| Collect as a pull on the owner's stream: the peer records `reduced`, the owner waits, copies `reduced → shared` with its own copy engine and records `pulled`, which the peer's next `expand_input` waits on before reusing its io region | round 16 (`ds_recipe_collect_async`) | Reproducer 5/5 clean; the destination (`shared`, an owner transient that the host may `cudaFree` once the pool is full after decode) is no longer written by the peer's engine, so a host free can no longer unmap it under a peer copy. Same data, same order: bit-exact by construction. Fresh-process 196k gate 10/10 clean, first-request median 37.7 (n=10, 36.0–44.6) s (round 14 measured 34.0 earlier in the day, but same-session fresh-process controls were equally slower by then: round 15 vs 16 cold 16k / 60k / 60k / 196k = 5.75 / 10.29 / 9.63 / 29.82 and 4.81 / 9.75 / 9.99 / 29.33 s vs 5.08 / 9.85 / 9.24 / 29.69 and 5.06 / 9.83 / 9.16 / 28.47 s — flat; the host page cache held 60% of the experts after hours of decode waves and reproducers, vs 65–75% in the morning when fresh 196k ran 23.5 s); C4 / C6 607 / 572 tok/s, hashes identical to round 14 | **Kept**, default, round 16 |

Lesson: a peer-pushed copy into another device's *transient* buffer is only safe while that buffer lives in a pool; the first time the pool is full (after a decode wave) the host frees it with `cudaFree`, which unmaps it from the peer without waiting for the peer's in-flight copy engine. Pull remote data onto the consumer's own stream, or push only into persistent buffers.

## Prompt tails on full-format expert slots (2026-11-29)

Agents mostly prefill short tails after decode (a few hundred to a few thousand new tokens on a cached prefix). Every chunk of ≥128 rows took the TP2 rank-shard path, and after decode that path re-stages ~10k shards per chunk (first chunk after a C6 wave 2.5 s: 8.3k shards cut from VRAM full slots, 2.5k staged from the host at ~0.65 ms each), so a 1k-token tail cost 1.6–2.2 s. The full-format (decode) slots already hold ~79% of the experts after decode; the pre-TP2 wide prompt path (`recipe_group<intermediate>`, S8B on full slots, expert-parallel by parity) was still in the code but unreachable and, when reached, faulted: its direct peer reads/writes (`wide_prefill`) raced (CUDA 700/719, Xid 31, masked by `WW_DEBUG_SYNC=1`). Staging the activation and the peer's compact outputs through the existing peer copies fixed it.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| TP2 only above a row threshold (screen) | `WW_TP2_MIN_ROWS=4096` / `8192`, direct peer access | First wide full-slot chunk (2.9k rows) faulted: illegal memory access at the residual expand, Xid 31; clean under `WW_DEBUG_SYNC=1` (a race) | Diagnosed |
| Same with staged peer copies | + `WW_WIDE_STAGE=1` | TTFT after a C6 wave, 1k / 2k / 4k / 8k / 12.6k / 16k tokens: `MIN_ROWS=8192` 0.79 / 0.68 / 1.13 / 3.65 / 4.25 / 7.07 s, `4096` 0.71 / 0.96 / 2.76 / 4.26 / 4.81 / 5.63, TP2 control 2.25 / 2.22 / 3.17 / 4.52 / 4.58 / — ; no faults on the full path. Global staging also moved the draft layers' wide batches to the staged path, which faulted once (719, Xid 31) in the control arm | Rule refined below |
| Threshold: three chunks instead of one (`WW_FULL_TAIL_ROWS=24576`), same protocol, 3 arms vs 2 × 8192 and 2 × TP2-only | after a C6 wave | 8k 2.33 / 2.41 / 2.71 s vs 3.09 / 3.04 (8192) vs 3.34 / 3.17 (TP2); 12.7k 3.32 / 3.60 / 3.58 vs 4.34 / 4.30 vs 4.00 / 4.18; 16k 3.96 / 4.08 / 3.82 vs 5.48 / 5.35 vs 6.18; 1k–4k unchanged (0.45–0.69 / 0.55–0.64 / 1.02–1.15). A six-client wave right after the tails ran 509–522 tok/s with the full path vs 452–476 with TP2 or 8192 (decode after prompts is slower than steady 574 in every arm). Break-even against warm TP2 chunks is ≈ 32k tokens | **Kept**, default 24576, round 15 |
| Per-prompt rule: prompts shorter than one chunk use full slots, multi-chunk prompts keep TP2 throughout; staging for backbone layers only | `WW_FULL_TAIL_ROWS=8192` (+ `WW_WIDE_STAGE=1`), 2 alternating pairs | 1k 1.70 / 1.95 → 0.77 / 0.74 s; 2k 1.79 / 2.15 → 0.82 / 0.63; 4k 2.55 / 2.79 → 1.59 / 1.09; 8k 3.39 / 4.11 → 4.34 / 3.60 (TP2 in both arms; the full-path arms had cut fewer shards before); 12.6k 3.91 / 4.28 → 4.86 / 4.18; 16k 6.21 / 6.57 → 6.39 / 5.69. Stress: 30 random 0.3k–6.4k tails around C6 waves, 0 errors, 0 Xid, median TTFT 0.8 s (max 2.0 s at 6.2k); 196k afterwards 29.5 s | **Kept**, default, round 15 |

## Decode profile on round 14 (2026-11-29)

NVTX capture of a C6 wave on round 14 (4.07 s window, 3,058 MoE layers, ~19 steps/s, ~30 rows per step). Per layer the host spends 1.18 ms (MoE 0.94 of which the compact-route wait `res_wait` 0.72, `res_acquire` 0.09, `res_launch` 0.045; attention 0.24). Counting kernels and memcpys, at least one GPU is busy 92% of the MoE phase and 90% of the attention phase; the both-idle total is ~100 µs per layer (45 in the route wait, 26 in the acquire loop, 23 in attention), ~8% of the 1.33 ms layer. Per device the kernels run only 48% / 57% of the time: the two GPUs mostly work alternately (attention/dense/router on GPU 1 with head-parallel pieces on GPU 2, then the expert-parallel phase), which is the structural limit. Device time per layer: fused `project` expert kernels 357 + 403 µs (2 launches per device; ~13 experts per device per layer, ~320 GB/s effective against 1.7 TB/s, so latency- not bandwidth-bound at these row counts), `mx_project` dense 118 + 127 µs (5.5 launches per device), attention kernels (`fast_qk`/`fast_pv`/`fast_keys`/`stable_dot`/`score_packed_keys`) ~150 µs, descriptor build 25 µs per device, 83 kernels per layer in total; memcpys 11 per layer (7.4 peer) but the per-layer activation copies are cheap — the 140 µs/layer of peer-copy time is rare multi-MB transfers. Next decode levers, in order of expected value: the `project` kernel's efficiency at 1–16 rows per job (half the device time), fewer kernels per layer (attention prologue fusion / per-layer graphs), and removing the per-layer route wait (async miss flag with step replay). Host-side waits are no longer the bottleneck.

## Prompt layers: resident expert groups first (2026-11-29)

The round-13 NVTX capture showed the TP2 rank threads' `acquire` phase (host-staged shard misses, ~34 per chunk at ~2.5 ms) running with the GPUs 24% busy. Reordering each layer's expert groups so the resident shards launch first (a deep GPU queue) and the misses are staged afterwards is bit-exact (rows keep their output slots).

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Hits-first expert group order in TP2 prompt layers | `WW_TP2_HITS_FIRST=1` | Fresh-process, 5 alternating pairs, off → on: 196k 23.58 / 23.36 / 23.95 / 23.35 / 24.16 → 23.56 / 23.67 / 23.73 / 23.35 / 24.07 s (flat); 60k flat (7.4–8.3 both); 16k 2.58 / 2.40 / 2.40 / 2.93 / 2.53 → 2.73 / 3.26 / 2.75 / 2.71 / 2.94 (+0.3 s, 4 of 5 pairs). The acquire phase is not a GPU-starvation problem that a deeper queue fixes; the misses' cost sits on the device side (stream-ordered slot allocation and the upload copies on the null stream) | Rejected; flag kept off |

## Decode: GPU-resident routing and expert dispatch (2026-11-29) — [design and outcome](../docs/notes/decode-gpu-routing.md)

C6 decode profile (round 12): GPUs 44% / 53% busy, the host blocked ~1.07 ms per layer on the router logits read-back plus ~0.28 ms of CPU top-k and descriptor work, and two-lane pipelining had shown that the per-layer host cost is the lever. Decode layers now run the router top-k, the expert grouping and the descriptor build on the GPU (`route_topk_kernel`, `build_decode_descriptors`, `ds_moe_run_resident`); the host reads back only the compact (expert, weight) pairs for LFU touches and misses and launches the fused kernels over device descriptors padded to the batch × K upper bound. The peer gets the packed routes by a peer copy and builds its own parity. Steps 1–2 (device slot table, device build verified byte for byte against the host build) preceded it.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| GPU-resident decode dispatch, A/B on round 13 (3 alternating pairs, 7 waves) | `WW_GPU_DISPATCH=1` + `WW_GPU_SLOT_TABLE=1` | C4 532.8 / 532.9 / 535.4 → 605.4 / 599.9 / 602.8 tok/s (+13%); C6 551.6 / 553.0 / 556.1 → 572.9 / 572.6 / 578.3 (+4%); waves within ±5; draft acceptance 0.80 on both; outputs deterministic run to run (4/4, 6/6 prompts) but not identical to the host path (0/4, 0/6: CUDA libm scores flip rare near-tie picks, accepted); fresh-process 196k gate 10/10 clean, first-request 196k median 34.0 (n=9, 32.8–37.5; run 1 after the decode A/B 52.2) s vs 34.6 (round 13, n=20) | **Kept**, default, round 14 |
| Padded zero-row jobs | before the `count == 0` early return in `project` | C6 241 tok/s (−57%): ~25 real jobs padded to 180 and every padded job still streamed the dummy expert's tiles | Fixed; part of the kept change |
| Pooled transient buffers for device descriptors | `rt.buffer` / `rt.buffer_on(peer)` | Intermittent CUDA 700 at C6 (peer null-stream kernels vs recycled pool memory on other streams); replaced by persistent per-device descriptor storage, grown rarely with both devices drained | Fixed; part of the kept change |
| Two-lane decode on top of the resident dispatch (screen) | `WW_DECODE_PIPELINE=1` + `WW_GPU_DISPATCH=1` | CUDA 719 (unspecified launch failure) in the first C4 wave: the lane path and the resident descriptors/peer staging are not compatible; the lane path stays a rejected reference and was not adapted | Not pursued |
| Multi-row decode steps without verification | host-path fallback (`resident skip` log) | 0 fallbacks in the C6 smoke and A/B runs: with speculative decoding every multi-row step verifies | Nothing to gain |
| Measurement trap | stale image tag in the smoke script | A diagnostic build "showed" none of its own log lines because the script still pointed at the first step-3 image; always `docker inspect` the tag's creation time against the binary | — |

## Layer pipeline: event-ordered peer copies (2026-11-29)

Nsight capture of steady 196k-prompt chunks on round 10 (4.1 s window): GPU 1 ran kernels 55% of the time, GPU 2 40%; both fully idle 20% (0.83 s in 23k gaps). Per 8k chunk the GPU compute is small (expert GEMMs ~105 ms per GPU, attention ~60 ms, dense ~55 ms) against a 1,055 ms chunk. Host structure per layer: `peer_copy` drained both GPUs (host `cudaStreamSynchronize`) for the input broadcast and again for the collect (80 drains per chunk); CPU routing 50 ms per chunk; ~100 kernel launches plus 20 descriptor copies per layer per GPU in 2,048-row groups. Between chunks: median 0 ms, with 100–200 ms pauses when the KV buffers grow by 1.5× (positions 32k/64k/128k; ~0.4 s per 196k prompt, open item: pre-size for the known prompt length).

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| Event-ordered broadcast/collect, round-13 A/B on round 12 (`WW_RANK_RECLAIM=0`) | `WW_TP2_ASYNC_PEER=1` | Warm-server 3 pairs, off → on: steady chunk 965 / 940 / 943 → 894 / 943 / 895 ms (mean −4%); collect+broadcast host time 140 → 1 ms; 196k 29.1 / 25.5 / 27.1 → 26.3 / 26.9 / 25.4 s; 16k and 60k flat. Warm-server arms vary 180–680 shard uploads per chunk, so the first-request gate series is the steadier reference: 196k 34.6 s median (n=20, 33.0–35.6) vs 35.8 / 36.7 / 36.9 off. Bit-exact | **Kept**, default, round 13 |
| Rows per S8B expert group 4,096 / 8,192 (default 2,048) | `WW_TP2_GROUP_ROWS` | Fresh-process, two arms each: 196k 25.8 / 26.5 and 26.3 / 26.9 vs 26.8 / 25.4 s; 16k 2.42 / 3.14 and 3.84 / 3.66 vs 2.81 / 2.63 s; steady chunk 1,001–1,048 ms for all; launch time per chunk 300 → 250 → 200 ms with no chunk-time change | Rejected: launch rate is not on the critical path; 8,192 costs ~1 s at 16k |
| GPU router for prompt chunks: one warp per token computes the checkpoint's scores and top-6 with the CPU path's tie order; only the compact routes (393 KB) are read back instead of 12.6 MB of logits | `WW_GPU_ROUTER=1` (code kept, default 0) | Routes agree with the CPU router on all but 4 of 6.9M token-layer decisions (near-ties under CUDA libm), max weight difference 2.4e-7; 16k parity hash identical, the 60k prompt's final answer identical but its reasoning hash differs (not bit-exact). Routing 50 → 6.5 ms per chunk, steady chunk 1,043 → 1,025 ms. Fresh-process pairs: 196k 26.72 / 27.05 → 26.39 / 25.75 s; 16k and 60k mixed. Warm-server pair: 196k 29.7 → 29.3, 16k 4.64 → 4.59, 60k 13.6 / 10.8 → 11.9 / 11.3 | Not adopted as default: ~3% on 196k only, and it costs reproducible hashes for every future A/B. Available for a deliberate numerics trade |
| Event-ordered broadcast and collect: pushes from the source stream with three events (`sent` after pack, `saved` after `save_owner` has read `shared`, `reduced` after the push); consumers wait on their null stream | `WW_TP2_ASYNC_PEER=1` (code kept, default 0) | Parity hashes identical; reproducer 12/12 clean; three warm-server arms clean. Warm-server 3 pairs, off → on: steady chunk 1,088 → 1,056 ms; collect+broadcast host time 146 → 1 ms; 196k 30.2 → 28.8 s; 60k 11.4 → 10.5. **Then Xid 31 (CE5 write fault, `FAULT_PDE`, GPU 2) during a fresh-process 196k prompt** in the first group-rows sweep arm (`g2a`, 2026-11-28 23:12) | Rejected at round 11 as unsafe. **Re-gated on round 12** (no per-layer pool reclaim, the only mid-prompt `cudaFree`): fresh-process 196k 6/6, 4/4 with `WW_DEBUG_SYNC=1`, then **20/20** clean, no Xid. The round-11 fault is attributed to `reclaim_rank_headroom` freeing a pooled buffer under an in-flight peer copy. Round-13 A/B below |

## Host page policy and shard share under shard-from-full (2026-11-29)

Warm-server arms on round 9 (`WW_TP2_SHARD_FROM_FULL=1`). **Measurement trap:** these arms ran with `WW_RESIDENCY_CENSUS=1`, which scans ~46M pages with `mincore` at layer 0 of every prompt chunk, ~0.5 s per chunk (~12 s over a 196k prompt, ~3.5 s over 60k). The 60k/196k figures below carry that cost; round 9's own arms did not. The clean keep-vs-cold A/B (census off) follows.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| `MADV_PAGEOUT` + `FADV_DONTNEED` of an expert's host pages when it gets a full GPU slot | `WW_HOST_PAGE_POLICY=drop` | 16k after decode 7.4 / 7.5 s (round 9: 10.9); 60k 20.7 / 21.3, 16.8 / 18.4; 196k 45.8 / 45.9 (census on). Experts in RAM 50 GiB after the run, Engram 101–103 GiB | Rejected: harsher than `cold`, no advantage |
| `MADV_COLD` of those pages | `WW_HOST_PAGE_POLICY=cold` | Census on: 16k after decode 5.5 / 7.1 s, 196k 41.4 / 44.7 (~12 s of census). **Census off, means of 3 pairs vs `keep`:** 11k 14.2 vs 12.3; 16k after decode **4.9 vs 12.3** (4.8 / 4.9 / 4.9 vs 11.9 / 11.7 / 13.3); 60k 12.9 vs 19.4 and 10.2 vs 14.2; 196k 28.6 vs 30.6; sequence **56.6 vs 76.5 s (−26%)**. First chunk after decode 2.5 vs 7.3 s, Engram 0.07 vs 4.1 s. Engram 102 GiB resident after each run | **Kept**, default, round 10 |
| Prompt shard share 0.3 and 0 under `cold` | `WW_PREFILL_SHARD_SHARE=0.3` / `0` | Share 0.3: 16k 6.6, 60k 20.1 / 18.3, 196k 55.4 s; the 196k prompt streamed 84,841 shards over its 24 chunks vs 8,778 at share 0.7 (rank capacity too small, every chunk re-streams); share 0: 196k 59.4 s | Rejected: 0.7 stays |

## Cold expert reads after decode (2026-11-29)

Warm-server protocol (C6 waves, then cold 16k / 60k / 60k / 196k in the same process), round-7 image plus sampled top-k. The first 8k chunk after decode spent 21.5 s, mostly `stage_fill` (35.5 s summed): the copy threads page-faulted cold experts through the mapping in 128 KiB readahead windows, and the disk delivered ~2 GB/s. The model drive was also on a Gen4 link; it now runs Gen5 x4 (single-thread direct sequential read 10 GB/s). All arms below follow one discarded arm that re-warmed the page cache after a reboot.

| Experiment | Config | Result | Verdict |
|---|---|---|---|
| `madvise(WILLNEED)` the layer's routed experts (1) or also all of the next layer (2) before staging | `WW_PREFETCH_EXPERTS=1/2` (code removed) | Mode 1 16k 33.8 vs controls 38.5 / 18.6 s; mode 2 196k 44.1 vs 33.8 / 35.9 s (reads layers that decoder pruning skips) | Rejected: mode 1 inside noise, mode 2 worse |
| Parallel 2 MiB `pread` of any expert not fully resident (`mincore`) before staging | `WW_EXPERT_PREAD=1` | Means of three pairs, off → on: 11k first prompt 13.3 → 17.2 s; 16k 13.1 → 13.2; 60k 28.6 → 21.1 and 19.5 → 14.1; 196k 32.8 → 32.6. Cold sequence after decode 94.0 → 81.0 s (−14%). Copy time 46–65 s → 41–51 s. Peak disk read 3.6–5.8 GB/s either way. Repro 6/6 clean | **Kept**, live as `tp2-round8-20261129` |

| Read-ahead: while layer L runs, a dedicated 16-thread pool reads layer L+1's experts that neither GPU holds as rank shards (pruned layers excluded) | `WW_EXPERT_READAHEAD=1` (code removed) | First arm: 16k 22.6 vs 13.3 s; disk read 808 GB in one arm (2.5× the pack): reading ahead evicts pages the current layer still needs | Rejected (stopped after one arm) |
| Dedicated 16-thread I/O pool, 8 MiB reads, one read per cold expert (the second rank skips and faults through the mapping) | code removed | Means of 3 pairs vs round 8: 11k 13.2 vs 17.0, 16k 12.1 vs 17.4, 60k **24.3 vs 15.9** (worse in all three), 16.6 vs 14.1, 196k 29.9 vs 31.1; sequence 82.9 vs 78.5 s | Rejected |
| Same, but the second rank waits for the first read | code removed | Means of 3 pairs vs round 8: 11k 17.0 vs 15.3, 16k 15.6 vs 15.0, 60k 21.9 vs 22.9, 14.8 vs 14.4, 196k 34.8 vs 32.1; sequence 87.1 vs 84.4 s | Rejected: wash |

Still open: the engine reads at 4–6 GB/s against 10+ GB/s available, but the three attempts above show the after-decode prompts are not read-bound in a way more parallel reads fix. Single warm-server arms vary 5–10 s on the same prompt (round 8's first 60k: 15.0–27.2 s across six runs), so smaller effects need more pairs. The first prompt after a restart regressed ~4 s with pread on.

## Head-parallel prompt attention (2026-11-28)

`WW_HEAD_PARALLEL_PREFILL=1`. For prompt chunks over 128 rows of a single request, `wq_b` keeps its tensor-parallel output halves where they were computed (no q gather), so heads 32–63 attend on the peer GPU. The owner builds the FlashInfer window/compressed pages once and copies them and the selected indices into a persistent peer workspace; both GPUs launch a 32-head FlashInfer kernel. `wo_a` runs groups 0–3 on the owner (group-range GEMM on the full matrix) and 4–7 on the peer (upper rows uploaded once); `wo_b` assembles its input halves over a bf16 wire (exact: `wo_a` outputs are bf16-rounded). **Bit-exact**: fixed 60k/16k prompts with prefix tiers off give identical reasoning and content hashes to the gathered path. Raw: `results/prefill/head-parallel-20261128/`.

| Step | Result | Verdict |
|---|---|---|
| First version (mirror after local heads, fp32 `wo_b` exchange) | Exact, engaged on 20 layers per chunk, but router wait unchanged (~440 ms per 8k chunk): the fp32 halves exchange (134 MB each way, serialized) cost what the q gather saved, and the peer started its heads only after the local ones | Revised |
| Peer mirror and heads queued before the local heads; bf16 `wo_b` exchange and gather | Router wait 478.7 → 311.6 ms per chunk, chunk 1,418 → 1,128 ms; one 60k prompt 11.38 → 9.24 s | — |
| Fresh-process cold 16k / 60k ×2 / 196k | **2.76 / 8.81, 8.30 / 33.84** vs 3.17 / 10.97, 10.62 / 41.91 and 2.85 / 9.86, 9.74 / 35.37 s; 6/6 clean Xid reproducer runs | **Kept** |
| Warm-server cold | 13.6 / 27.0, 18.6 / 41.4 vs 48.1 / 21.0, 19.5 / 55.1 and 38.3 / 22.3, 12.9 / 44.8 s | Better or within spread |
| Steady C4 / C6 | 532.6 / 554.6 vs 534.0 / 554.2; hashes identical | Neutral (prompt-only change) |
| Mixed traffic | Decode 246.1 vs 260.7 / 244.2; cold TTFT 7.81 vs 7.44 / 7.31 s | TTFT +5–7%: the peer is busy with decoders' layers. Gated off when a request decodes in the same step (see next row) |
| Gate: only in scheduler steps without a decoding request | Mixed run with the gate: 0 of 8 full chunks head-parallel (identical code path to control); idle-server cold: 8 of 9 chunks head-parallel. Mixed A/B 185.3 vs 238.1 / 212.0 tok/s is run noise | **Kept** (Compose default) |

## Warm-server cold prefill (2026-11-28)

New protocol (`WARMSERVER=1`): fresh server, ~11k warm-up, **two C6 edit waves**, then cold 16k / 60k ×2 / 196k with fresh seeds. This is the production state (decode-hot cache) and is much slower than fresh-process numbers: round 5 measured 40.9 / 25.1, 18.4 / 55.4 s. Cause: after decode the cache is full of decode-hot full slots with high LFU counts; a prompt's rank shards for decode-cold experts arrive with low counts and plain LFU makes them evict each other, so every 8k chunk re-uploaded 4,400–11,400 shards (vs 150–500 on a fresh process). 16k values in this mode vary 11–41 s between controls (first prompt after decode).

| Experiment | Setting | Warm-server cold 16k / 60k ×2 / 196k | Mixed workload decode, TTFT | Verdict |
|---|---|---|---|---|
| Prompt shards may displace full slots until shards hold 70% of resident bytes, always | `WW_PREFILL_SHARD_SHARE=0.7` (unconditional build) | 21.0 / 27.7, 20.4 / 42.5 vs 11.1 / 28.0, 23.4 / 58.3 and 28.6 / 24.7, 18.6 / 51.7 s; shard uploads per chunk 4,400–6,000 → 150–700 | 108.7 vs 169.0 / 194.7 tok/s; 12.4 vs 10.0 / 10.7 s | Rejected: decode and prompt formats thrash under interleaved traffic |
| Same, only if no decode/draft acquire in the last 3 s | `WW_PREFILL_SHARD_QUIET_MS=3000` (code removed) | 19.1 / 26.2, 22.1 / 44.5 vs 15.1 / 28.3, 27.1 / 64.7 and 11.5 / 29.4, 22.4 / 61.8 s | 168.3 vs 218.6 / 217.6; 11.2 vs 9.8 / 10.3 s | Rejected: slow chunks exceed the window while decoders are active |
| Same, only in scheduler steps with no decoding request (explicit flag from `step_batch`) | `WW_PREFILL_SHARD_SHARE=0.7` | **11.9** / 28.6, 19.0 / **47.7** vs 18.2 / 25.5, 19.3 / 53.4 and 26.6 / 25.3, 18.9 / 57.3 s | **238.9** vs 197.9 / 186.2 tok/s; **8.2** vs 10.6 / 11.8 s | **Kept** (profile default) |

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Event-ordered TP2 broadcast/collect peer copies instead of host syncs (both streams wait on each other's events) | `WW_TP2_ASYNC_PEER=1` (code removed) | **Xid 31 in 1 of 6** fresh-process runs (same CE write fault) | **Rejected: unsafe.** Some buffer in the broadcast/collect path is still reused or freed under an in-flight copy; keep the host-synchronized copies |
| Prompt-shard displacement only while ≥16k prompt tokens remain | `WW_PREFILL_SHARD_MIN_REMAINING=16384` (default) | Warm server 16k / 60k ×2 / 196k: 10.0 / 31.8, 21.8 / 46.0 s vs no minimum 49.0 / 20.7, 13.6 / 41.8 s vs share off 12.4 / 29.3, 19.5 / 52.7 and 52.5 / 25.8, 17.4 / 51.4 s. The first prompt after decode varies 11–52 s with any policy (all warm-server 16k controls: median ~15 s; without the minimum: median ~21 s over 5 runs) | **Kept** for short-prompt (agent) traffic: short prompts behave like control; long prompts keep part of the gain. Whichever prompt displaces first pays the cache conversion (re-streaming ~11k encoder shards) |
| Build missing rank shards from a resident full-format slot of the same expert (same or peer GPU) by device copy, in a pre-pass before the rank threads | `WW_TP2_SHARD_FROM_FULL=1` (code removed) | Byte-identical (16,384+ shards verified). Warm-server cold sequence (38 full chunks): host uploads 34,622 → 29,849, 15,244 shards copied, host fill 39.3 → 29.5 s summed, **total chunk time 78.8 → 77.0 s (−2%)**. Mixed decode 205.8 / 195.7 vs 233.8, 245.4 / 239.4, 199.7 tok/s; TTFT 9.1 / 10.3 vs 7.1–9.5 s | **Rejected**: pre-built shards are often evicted again before their group runs, and keeping both formats raises memory pressure |
| Stream-ordered expert-slot allocator (`cudaMallocAsync`/`cudaFreeAsync`, pool keeps ≤256 MiB) | `WW_SLOT_ASYNC_ALLOC=1` | Warm-server cold flat (16k 15.4 vs 15.4/37.4; 60k 28.5, 17.0 vs 27.1, 22.2 / 25.7, 16.8; 196k 42.4 vs 45.5/40.7 s). Mixed decode **246.1** vs 202.7/213.8 tok/s, TTFT **7.8** vs 9.8/11.4 s. Steady C4 541.6 vs 539.1/543.8; **C6 564.0 vs 542.4/541.4**; hashes identical; 6/6 clean Xid reproducer runs | **Kept** (Compose default). Format-changing evictions no longer synchronize the device mid-step |

### Round-7 validation (2026-11-28)

`ds4-flash-rs:tp2-round7-20261128` (round 6 + head-parallel prompt attention, gated off while requests decode), profile defaults only, bracketed by round 6: steady C4 534.4 vs 534.5, C6 554.4 vs 553.3, hashes identical; fresh-process cold 16k / 60k ×2 / 196k **3.09 / 10.04, 8.12 / 31.60** vs 7.88 / 16.08, 11.70 / 38.12 (first arm after the steady runs) and 3.21 / 9.90, 9.54 / 35.78 s; crash reproducer 6/6 clean.

### Round-6 validation (2026-11-28)

`ds4-flash-rs:tp2-round6-20261128` (round 5 + prompt-shard share with the no-decoder and ≥16k-remaining conditions + stream-ordered slot allocator), profile defaults only, bracketed by round 5: steady C4 543.3 vs 540.9/541.2, **C6 563.8 vs 539.0/542.6** (repeat on the final image: 542.7 / 562.9), output hashes identical, crash reproducer 12/12 clean. Warm-server cold 60k ×2 / 196k 21.1, 14.0 / 41.1 s vs 21.9, 17.2 / 53.6 and 34.1, 25.4 / 60.0 s (no-minimum build). Raw: `results/decode/validation-round6-*`, `results/prefill/warm-server-20261128/`.

### Round-5 validation (2026-11-28)

Clean `ds4-flash-rs:tp2-round5-20261128`, profile defaults only, bracketed by `tp2-round4-20261127` in its own configuration (peer boundary off, 12 threads). Raw: `results/decode/validation-round5-*`, `results/prefill/cold-round2-20261127/validation-*`.

| Check | Round 4 | **Round 5** | Round 4 |
|---|---|---|---|
| C4 steady | 505.2 | **535.5** | 532.8 |
| C6 steady | 525.0 | **530.7** | 525.2 |
| Output hashes | — | identical to session baseline | — |
| Cold 16k / 60k / 196k | 9.21 / 20.39, 14.60 / 44.96 s | **3.78 / 10.48, 10.17 / 38.46 s** | Xid 31 on first request (pre-existing bug) |
| Fresh-process crash reproducer | ~44% faults | **0/6** (30/30 since the fix) | — |

## Stability: Xid 31 copy-engine fault (2026-11-27)

| Step | Result |
|---|---|
| Symptom | ~44% of fresh processes faulted (Xid 31, CE write `FAULT_PDE` on GPU 2) during the first cold request; request fails with `unspecified launch failure` |
| Pre-existing? | Yes: the original image `tp2-peer-index-prefix64-20261127` faulted too |
| Not the cause | `WW_EVICT_RANK_FIRST` (faulted with 0), `WW_TP2_STAGE_WEIGHTS=0` (3/6), `WW_TP2_PEER_DMA=0` (2/6), `WW_TP2_INDEX=0` (1/5) |
| Avoided by | Prefix tiers off (0/6, changes chunk shapes), or a device sync right after the staged MoE peer collect (0/8; syncs after peer groups 3/8, primary groups 2/8, uploads 2/8 did not help) |
| Cause | The small-batch staged MoE path queues a peer→primary copy into a pooled `compact` buffer, then drops it. After a long prefill the pool is full, so the buffer is freed at once; GPU 2's copy engine then writes freed memory |
| Fix | Keep `compact` until that device's next router read (`retired_collect` in `src/moe.rs`); also complete `ds_copy_peer_f32` before returning. 24/24 clean fresh-process runs after the fix (12 with the peer boundary on) |

Diagnostic left in place: `WW_DEBUG_SYNC=1` synchronizes both GPUs after each prefill stage and logs the stage that faulted. Bisect log: [`xid-bisect.log`](results/prefill/cold-round2-20261127/xid-bisect.log).

## Decode recovery after long prompts (2026-11-27) — [report](reports/expert-shard-eviction-20261127.md)

| Experiment | Result | Verdict |
|---|---|---|
| Decode misses evict TP2 rank shards first (`WW_EVICT_RANK_FIRST=1`) | C6 after a 189k prompt: 179, 327, 331, 319 → 273, 525, 529, 532; mixed decode 128 → 189–191; steady unchanged | **Kept** |
| Prompt batches also evict shards first | Mixed decode 220 and best TTFT there, but isolated 189k TTFT 96 → 138 s | Rejected |
| …only once shards hold ≥ 50% of resident bytes | No TTFT cost, no reliable gain over decode-only | Rejected (simpler rule kept) |

## C4/C6 round 3 (2026-11-27) — [report](reports/c46-round3-20261127.md)

| Experiment | C4 | C6 | Verdict |
|---|---|---|---|
| Inline MoE descriptors up to 256 rows (`WW_MOE_INLINE_WIDE=1`) | 501.1 vs 499.2/498.7 | 508.9 vs 500.5/505.3 | **Kept** |
| Pinned-ring async small H2D uploads (attention, `to_device`) | 503.9 | 506.9 (below both controls) | Rejected, code removed |
| Expert cache 88 GiB + 4 GiB VRAM reserve (`WW_MOE_CACHE_GIB=88`, `WW_MOE_HEADROOM_MIB=4096`) | 535.0 vs 499.0/500.5 | 533.3 vs 511.3/507.5 | **Kept** |
| Same with a 6 GiB reserve | 503.8 | 523.9 | Rejected: C4 working set needs ~78 GiB cache (cliff) |

## C4/C6 round 3: cold prefill and memory check (2026-11-27) — [report](reports/c46-round3-20261127.md)

Two warm C6 waves, then cold 189k and 473k needle prompts (fresh seeds), then C6 again. Single samples. [Raw rows](results/context/cold-after-decode-cache-88-vs-68-20261127.jsonl)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| 88 GiB cache / 4 GiB reserve vs 68 GiB / 512 MiB, long cold prompts | `WW_MOE_CACHE_GIB=88`, `WW_MOE_HEADROOM_MIB=4096` | TTFT 189k 102.5 vs 95.9 s, 473k 152.1 vs 149.6 s; needles found; lowest free VRAM GPU 1/2 602/2,512 vs 2,660/4,704 MiB; no allocation failures | Kept (non-reserving prefill allocations still dip 3.5 GiB below the reserve) |
| C6 decode right after the long prompts | both profiles | 141, 249, 277, 290 (68 GiB) and 127, 256 (88 GiB) tok/s vs >500 steady | Pre-existing slow recovery; fixed by `WW_EVICT_RANK_FIRST=1` (section above) |
| Profile of a warm C6 wave (Nsight, 2.78 s) | — | Both GPUs idle 34%; 1.02 s in router `cudaEventSynchronize`; 8,498 sync `cudaMemcpy` in `ds_moe_run_dev` = 333 ms; 637–952 expert uploads = 265–335 ms; `WW_STEP_TIMING=1`: target forward ~90% of step | Finding (motivated rows above) |

## Earlier reports, migrated

Verdicts are as stated in each report at the time. Later rounds changed the profile (for example 64-token prefill chunks were replaced by 8,192-token physical prefill with 64-token prefix checkpoints), so "kept" here means "selected by that round". Unless noted: 375 W per GPU, 225 W CPU socket, fresh process per arm, one warm-up plus six measured waves, controls listed as before/after. "Edits" is the 25,625-token Python edit with 1,500 output tokens; "404k" is six (or one) independent 404,151–404,170-token coding histories.

## Cost-aware adaptive draft budget (2026-11-27) — [report](reports/adaptive-draft-budget-2026-11-27.md)

Metric: `whole_wave_tok_s` median. Controls: `c4/c6-shared-budget-restart-control-20261127.jsonl`.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Shared draft budget maximizing expected tokens / measured draft+target step cost | `WW_ADAPTIVE_DRAFT_BUDGET=1` | C4 460.5 vs 490.7 (−6.2%); C6 499.5 vs 495.6 (+0.8%, within noise); hashes match | Opt-in, off by default |
| First adaptive runs | curve collection also printed every confidence vector | Throughput distorted; raw files labelled `verbose-log-contaminated` | Discarded; vectors now print only with `WW_CONFIDENCE_TRACE=1`, lookup batches excluded from cost learning |

## vLLM and Hyperflare mechanisms (2026-11-27) — [report](reports/vllm-hyperflare-followup-2026-11-27.md)

Metric: `whole_wave_tok_s` median; control C4 490.7, C6 495.6.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| CPU host-expert overlap ported to the TP2 sharded cache | CPU path on | C4 457.8 (−6.7%), C6 499.7 (+0.8%); `upstream_tok_s` 464.9 / 504.6 | Rejected; disabled |
| Hyperflare-style per-depth confidence calibration (EWMA of predicted vs observed survival) | CPU path off | C4 468.0 (−4.6%), C6 483.9 (−2.4%) | Rejected; code removed |
| CUDA graph around each routed MoE FFN group (router reads and dispatch stay eager) | `WW_MOE_CUDA_GRAPH=1` (`WW_MOE_CUDA_GRAPH_TRACE=1` for logs) | C4 488.8 (−0.4%), C6 498.3 (+0.5%); hashes match | Within noise; opt-in only. Full-step capture blocked by host router sync |

## Fixed shared draft budget (2026-11-27) — [report](reports/vllm-c46-decode-path-20261127.md)

Fresh-restart controls: C4 498.8, C6 504.1 tok/s.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Rank draft positions by cumulative survival across requests, fixed budget 4 tokens/request | `WW_BATCH_DRAFT_BUDGET_PER_REQUEST` (4) | C4 481.3 (−3.5%), C6 488.6 (−3.1%) | Rejected; off by default |
| Same, 6 tokens/request | `WW_BATCH_DRAFT_BUDGET_PER_REQUEST` (6) | C4 459.2 (−7.9%), C6 462.9 (−8.2%) | Rejected |
| Finding: local vLLM recipe | — | Full decode-only CUDA graphs, DSpark k=5, adaptive verification **not** enabled; CPU experts are its measured advantage (485 off vs 537–561 on) | Reference |

## Batch-aware confidence threshold (2026-11-27) — [report](reports/batch-adaptive-confidence.md)

Edits at C1/C4/C6, same server process across client counts. Control: threshold 0.4 for every request (C1 408.5, C4 495.0, C6 499.1).

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Threshold 0.4 for one decoder, +0.1 (0.5) when several decode together | batch delta 0.1 | C1 410.0 (+0.37%), C4 497.8 (+0.56%), C6 503.8 (+0.93%); hashes match | **Kept** (default) |
| Batch delta 0.2 | — | C6 504.1 | Tied with 0.1; not selected |
| Global threshold 0.3 | — | C6 479.2 | Rejected |
| Global threshold 0.5 | — | C6 505.1 but C1 398.3 | Rejected (hurts C1) |
| Speculative width 8 (vs 7) | — | C6 496.4 | Rejected |
| Speculative width 9 | — | C6 487.0 | Rejected |

## Recommended-default headline and prefix-checkpoint fix (2026-11-27) — [report](reports/default-profile-headline-20261127.md), [report](reports/prefix-fix-benchmark-20261127.md)

Metric: `upstream_tok_s` (published convention).

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Recommended TP2 defaults, prefix snapshots tied to the 8,192-token prefill chunk | image `tp2-peer-index-20261127` | C1 343.1, C4 312.0, C6 261.2 (prior release 383/584/583); first output 1.71 / 6.43 / 9.69 s | Regression: repeated prompt restored only 24,576 of 25,625 tokens |
| 64-token prefix checkpoints, 8,192-token physical prefill | image `tp2-peer-index-prefix64-20261127` | C4 491.4, C6 497.8 (+57.5%, +90.6%); first output 0.219 / 0.312 s | **Kept** |
| MoE cache 92 GiB with 64-token chunks | — | C4 533.8, C6 541.8; ~1.1 GiB free on one GPU | Rejected: unsafe for full context (later 88 GiB + 4 GiB reserve kept) |
| 92 GiB cache, TP dense projection disabled | — | Stopped at 66 MiB free after 3 waves | Inconclusive: too short and memory-bound |
| Physical prefill 16,384 tokens | `WW_PREFILL_CHUNK=16384` | 60k TTFT 22.93 s vs 27.77 / 20.60 s (8k); 902 MiB free on GPU 2 | Rejected: headroom too small |
| Physical prefill 12,288 tokens | `WW_PREFILL_CHUNK=12288` | CUDA launch error | Rejected |
| DSpark sidecar restore error handling | — | Intermittent CUDA `unspecified launch failure` on restore, previously swallowed as a cache miss | Fixed: request fails and engine is marked unavailable (not reproduced) |
| Reference: cold prefill on defaults | timing-only, single samples | 15.8k 19.30 s, 60k 29.17 s, 196k 63.24 s, 505k 164.40 s; six cold 404k sessions 882.0 s (median TTFT 854.1 s), min free VRAM 1,200 / 2,604 MiB | Reference |

## Wide TP2 prefill and the pack's S8B kernel (2026-11-26/27) — [report](reports/local-vllm-prefill.md)

Single cold samples after an 11k warm-up; zero prefix reuse; host page cache warm.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Reference: installed vLLM vs native 64-token chunks with deferred decoder | same rendered tokens | 16k 2.91 vs 11.78 s; 60k 8.07 vs 38.91 s; 196k 20.62 vs 159.69 s; 505k 52.92 vs 438.09 s | Reference (native 4.1–8.3× slower) |
| Pack S8B expert kernel (`xmoe_do_i8`) at 128-token chunks | `--features recipe-prefill`, control `WW_RECIPE_PREFILL=0` | 16k 14.26 vs 21.11 / 12.85 s; 60k 50.64 vs 76.21 / 50.45 s | Inconclusive: within control spread (later used for wide TP2 prompts) |
| Two-rank EXL3 expert shards (rank-local gate/up/down) | `check_recipe_tp2.py` | Bit-exact vs vLLM extension in 4/4 cases | Correctness only |
| TP2 physical step 8,192 vs 16,384 (rank shards, sharded dense, MXFP8, BF16 index) | `WW_PREFILL_CHUNK` | 16k 8.68 vs 12.74 s; 60k 32.12 vs 29.73 s; 68k review during generation 51.89 vs 51.91 s; longest peer stall 13.24 vs 17.94 s | 8,192 kept (one run each) |
| FP8 index + BF16 peer transfers vs BF16 index (16k step) | `WW_PREFILL_INDEX_FP8`, `WW_TP_DENSE_BF16_WIRE` (=0 for the BF16 arm) | 16k 4.44 vs 3.77 s; 60k 13.96 vs 14.61 s; 196k 84.84 vs 93.32 s; FP8 at 8k step: 3.77 / 13.99 / 78.86 s | FP8 on in the TP2 overlay (single samples; arms also differ by indexed LFU) |
| Repeat 8,192 vs 16,384, FP8 build | `WW_PREFILL_CHUNK` | 16k 3.70 vs 9.64 s; 60k 11.85 vs 21.38 s; review 45.23 vs 41.50 s; peer stall 12.84 vs 14.89 s | 8,192 stays default |
| 505k prompt at 16k step, BF16 index | — | 356.32 s; 66 MiB free per card at minimum | Memory limit: no headroom at 16k step |
| Profile, 170k prompt at 98k tokens (BF16 build) | — | Radix sort 688 ms, candidate scoring 194 ms, peer copies 45.03 GB, layer-boundary residual via host 302 ms D2H | Finding (later fixed by `WW_TP2_PEER_BOUNDARY=1`) |

## Cold prefill: deferred decoder work (2026-11-26) — [report](reports/cold-prefill-optimization.md)

64-token chunks, single samples per arm. [Data](results/upstream/cold-prefill-optimization.json)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Skip expiring hidden-state work in layers 21–39 on chunks far from a snapshot or output | `WW_PREFILL_DECODER_PRUNE=1` | 16k 15.51 vs 18.82 / 15.64 s; 60k 43.61 vs 60.83 / 63.99 s; checkpoints byte-identical | **Kept** |
| Pass larger expert routing tables as CUDA launch parameters | — | 16k 15.04 vs 16.98 / 17.05 s; 60k 57.79 vs 59.96 / 60.58 s | Inconclusive: no verdict in report (gain 3–12%) |
| 128-token chunks | — | 16k 14.21, 13.67 s | Exploratory only |
| 512-token chunks on the direct-peer path | — | 16k 35.58 s, then Xid 31 on the second request | Rejected: copy-engine fault. Possibly the same class as the staged-collect bug fixed 2026-11-27 (see Xid 31 section), but this was the direct-peer path; not re-tested |

## Headline replay on the coding release (2026-11-26) — [report](reports/headline-reference.md)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Upstream edit, C1/C4/C6 (median of six second passes) | 64-token chunks, K=7 + source lookup | 382.5 / 457.5 / 502.5 vs published vLLM 282 / 518 / 557 | Reference |
| Upstream cold prefill | same | 16k 23.14 s, 60k 60.9 s, 196k 204.77 s, 505k 601.78 s (12–16× vLLM) | Reference |
| Six cold ~404k prompts (`six400.py`) | same | Stopped at 2,511 s (2,211,520 tokens processed) | Inconclusive: run interrupted |

## Concurrent output repetition (2026-11-26) — [report](reports/concurrent-repetition.md)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Repeated-output proposals for every client while peers decode, plus numeric extrapolation | `WW_OUTPUT_LOOKUP=repeated` (control `single`) | C4 590.2 vs 463.7 / 462.5; C6 582.9 vs 505.2 / 505.2; first output unchanged (0.181 / 0.265 s); six-way passes 1,494 → 905; hashes match | **Kept** (concurrent-coding release) |
| Upstream headline on that release | same | C1 383, C4 584, C6 583 | Reference |

## Coding-agent follow-ups (2026-11-26) — [report](reports/agent-followups.md)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Cache tokenized ordinary-text spans (64 entries, 32 MiB, ≥ 512 bytes) | — | First output on changing 404k history 0.482 vs 0.847 / 0.930 s; count endpoint 1.9 vs 445.1 / 466.2 ms | **Kept** |
| Interleave two independent DSpark Markov dot products per warp | tag `checkpoint-2026-11-26-agent3-02-markov` | Pi decode 178.4 vs 178.0 / 178.4; 404k decode 256.8 vs 256.0 / 256.2 tok/s | Rejected: within noise |
| Bulk SHA-256 prefix keys (terminal digest only) | tag `checkpoint-2026-11-26-agent3-03-prefix` | First output 135.0 vs 136.6 / 139.6 ms; target lookup 0.81 vs 1.53 / 1.55 ms | Rejected: end-to-end flat |
| Selected release, six 404k sessions | — | Decode 304.5 vs 299.5 / 304.7; whole-wave 299.7 vs 282.9 / 286.4 tok/s | Reference |

## Tool-return latency (2026-11-26) — [report](reports/tool-return.md)

Real Pi edit plus tool result; first-event latency, median of two full-exchange replays.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Prefill the finished turn on idle GPUs while the tool runs (≥ 512 generated tokens, after 200 ms) | `WW_IDLE_TOOL_PREFILL_MAX_TOKENS=32768` (0 = off) | Immediate 4.177 vs 4.165 / 4.167 s; 2 s tool 2.669 vs 4.168 / 4.223 s; 6 s tool 0.097 vs 4.166 / 4.169 s | **Kept** |
| Reuse generated KV directly instead of canonical prefill | tag `checkpoint-2026-11-26-pi-decode-kv` | 0.34 vs 4.60 / 4.28 s, but reply changed (59 vs 62 tokens, different shell call) | Rejected: output drift |
| 128-token prefill chunks | — | 3.603 vs 4.064 / 4.080 s; regenerated exchange made a different edit | Not selected (output changed) |
| Overlap Engram gathers | `WW_OVERLAP_PREFILL_ENGRAM=1` | 4.054 vs 4.066 / 4.054 s | Flat; off |
| Router upper bound to skip experts that cannot reach the top six | tag `checkpoint-2026-11-26-pi-router-bound` | 4.079 vs 4.079 / 4.080 s | Rejected (< 3%) |

## Pi coding session (2026-11-26) — [report](reports/pi-coding.md)

One Go parser bug, three session IDs per profile, 240 s deadline.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Deployed engine vs previous engine, Pi `xhigh` | — | Clean finishes 1/3 vs 1/3 and 2/3; walls 220.3 / 240.0 / 155.0 s vs 180.0 / 240.1 / 196.8 and 240.0 / 173.6 / 97.6 s | Inconclusive: three sessions, tool output varies |
| Decode on the captured 2,786-token tool-result turn | — | 178.0 vs 178.3 / 178.7 tok/s; first event 45.4 vs 46.7 / 43.6 ms | Flat |
| Pi effort `high` instead of `xhigh` | deployed engine | 2/3 correct clean finishes (141.4, 128.5 s), third timed out | Inconclusive: supports trying `high`, needs more tasks |

## Decode round 2, single client (2026-11-26) — [report](reports/decode-round-2.md)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Longer repetition proposals (up to two periods, ≤ 96 tokens, ≥ 12-token suffix, three periods) | tag `checkpoint-2026-11-26-c2-01-repetition` | C1 edit 385.8 vs 366.2 / 364.8 (+5.5%); C1 404k after edits 252.9 vs 255.7 / 256.4 (−1.2%, −1.96% on repeat); fresh long-only 259.23 / 260.26 / 259.07 | **Kept** (404k ordering effect unexplained) |
| DSpark Markov shortlist (rescore top two logits per 32-token group) | tag `checkpoint-2026-11-26-c2-02-markov` | Microbench 96.6 → 28.5 µs; C1 edit 366.6 vs 383.9 / 383.5 (−4.5%); 404k 242.2 vs 253.1 / 252.4 (−4.2%); more verification rounds | Rejected |
| Vocabulary-head row tiling (two or four 8-row tiles) | tag `checkpoint-2026-11-26-c2-03-head` | C1 edit 386.8 vs 384.0 / 383.4 (+0.8%); C1 404k −0.3%; C6 edits 506.4 vs 498.8 / 500.7; C6 404k 282.7 vs 276.5 / 272.2; 48 rows 1.26 vs 2.63–2.67 ms | **Kept** |

## Single-client decode (2026-11-26) — [report](reports/single-client-decode.md)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Wide attention ranking (recursive top 512 per 4,096-entry tile) | tag `checkpoint-2026-11-26-c1-01-wide` | Edit 294.0 vs 293.8 / 293.8; 404k 237.1 vs 237.1 / 236.9; selector faster at 8 rows, slower at 5 rows × 404k | Rejected: no gain |
| Warp-shared expert weights (neighbour-lane word reuse) | tag `checkpoint-2026-11-26-c1-02-expert` | Edit 293.8 vs 293.9 / 293.4; 404k 237.1 vs 235.9 / 236.5; repeat 239.65 vs 239.64 / 239.31 | Rejected |
| Verified output repetition for a lone decoder (copy agreeing fields, extrapolate one decimal token) | tag `checkpoint-2026-11-26-c1-03-consensus` | Edit 366.5 vs 293.5 / 293.9 (+24.8%), repeat 365.4; 404k 256.9 vs 236.0 / 237.1 (+8.6%), repeat 256.3; C6 edits +0.4%, C6 404k −0.2% | **Kept** |

## Decode round 1, six clients (2026-11-26) — [report](reports/decode-round-1.md), [top-k](reports/attention-topk.md), [drafter inputs](reports/drafter-inputs.md), [paired index](reports/paired-index.md)

404k rows: 768 output tokens, earliest first to latest last token.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Tiled batched attention top-k (4,096-key tiles, union ranked per row) | `WW_BATCH_TOPK=1` | C6 edits 504.4 vs 461.7 / 466.1 (+8.7%); C6 404k 333.4 vs 318.7 / 320.0 (+4.4%); C1 404k 240.2 vs 234.8; full window 286.7 vs 275.5 / 276.5; selector 180.8 → 29.7 µs | **Kept** |
| Borrow drafter logits/hidden/mixture ranges instead of copying | `WW_DRAFT_VIEWS=1` | C6 edits 503.5 vs 504.3 / 502.9; C6 404k 328.5 vs 327.3 / 333.1 | Rejected (experiment tag) |
| Reuse dequantized index-key registers for two query rows | `WW_PAIRED_INDEX=1` | C6 404k 335.9 vs 333.4 / 335.0 (+0.5%); reversed order 336.7 / 333.1 / 331.5; C1 241.6 vs 239.7; kernel 698.0 vs 732 µs | Rejected: gain not resolvable (edits never enter the dispatch) |
| Pack two queries into one FP32 pair (alternative layout) | microbench | 1,109.9 vs 729.6 / 732.1 µs at 202,112 × 8 | Rejected |

## Selective CPU experts at 404k (2026-11-26) — [report](reports/cpu-experts.md)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Up to four uncached target experts per step on a 10-thread host pool (`cepf_*`, int16 activations) | `WW_CPU_EXPERTS=1` | Six 404k, 512 out: 266.4 vs 297.2 / 298.8; 768 out: 289.4 vs 320.9 / 324.9; 0–4 of 36 outputs identical to GPU; rel. L2 0.0009–0.0010 | Rejected; experiment branch |

## Six concurrent edits vs vLLM (2026-11-26) — [report](reports/concurrent-edits.md)

Metric: published aggregate (completion tokens / longest first-token-to-end).

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| vLLM CPU experts on / off / on (same host) | `EXL3_CPU_EXPERTS` | 561.03 / 484.98 / 537.20; native 461.57 / 462.80; vLLM used 22.7 vs 3.1 cores | Reference: CPU experts give vLLM +10.8–15.7% |
| Native draft maximum 5 (vs 7) | `WW_SPEC_K=5` | 421.2 vs 460.3 / 461.4 (−8.5 to −8.7%); 3.99 vs 4.81 accepted/round | Rejected |
| Fused gate/up expert kernel with 2 or 8 warps (vs 4) | microbench | 30 jobs 282.2 / 278.8 / 287.4 µs; 32 jobs 313.2 / 303.6 / 306.7; 8 warps 0.7% faster only at 34 jobs | Rejected: < 2% screening bar |
| Warm expert uploads on this workload | counters | 2 and 0 uploads per warm wave | Finding: little for CPU experts to take over once warm |
| Profile of a warm C6 wave (Nsight, 1.87 s) | — | Both GPUs busy 15.9%, neither 17.0%; radix sort alone 12.2% of wall | Finding (led to `WW_BATCH_TOPK`) |

## Shared packed KV rows on prefix restore (2026-11-26) — [report](reports/shared-prefix.md)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Immutable views of the serialized prefix image instead of copying into new vectors | — | Six 404k, 512 out: 296.6 vs 278.2 / 278.8; 768 out: 313.2 vs 300.1 / 302.7; six 524k: 287.7 vs 202.7 / 204.4; C1 404k 234.2 vs 234.2 / 233.8; deserialization 136.61 → 0.23 ms; wall-to-ready 849 → 275 ms; anon memory 5.64 vs 8.71 / 8.57 GiB | **Kept** |

## LFU expert eviction (2026-11-26) — [report](reports/expert-cache.md)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| LFU with lifetime per-device counts vs LRU | `expert-cache-lfu.yml` | Six 404k, 512 out: 278.1 vs 263.8 / 258.6; 768 out: 300.0 vs 285.0 / 292.1, repeat 297.0 vs 287.1 / 285.7; C1 234.7 vs 233.8 / 233.2; uploads 2,676 → 1,191 per wave (−55.5%, −18.4 GiB) | **Kept** (opt-in at first, default from the shared-prefix round) |
| Task switch from coding to six full-window retrievals | LFU vs LRU | First wave 103.8 vs 84.2 / 109.8; next six 208.1 vs 208.5 / 213.7 | Neutral |
| Replay: segmented LRU, 25 / 50 / 75% protected | trace replay | 2,667 / 2,621.5 / 2,402 uploads per wave | Rejected (replay) |
| Replay: LFU with dynamic aging | trace replay | 1,557 uploads | Rejected (lifetime counts better) |
| Replay: farthest next use (oracle) | trace replay | 771 uploads | Lower bound |

## Expert transfers and drafter settings at 404k (2026-11-26) — [report](reports/expert-transfers.md)

Six 404k clients, 512 output tokens. Aggregate visible tok/s.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Maximum five learned proposals | — | 257.8 vs 261.4 / 260.2 (−0.9 to −1.4%) | Rejected |
| Confidence threshold 0.65 (vs 0.40) | — | 260.6 vs 260.2 / 264.2; acceptance 74% → 88%; resident 325.2 vs 317.4 / 320.9 | Rejected: delivered rate between controls, whole-wave lower |
| Profile: expert uploads during six-way decode | counters + Nsight | 2.78–2.82 GiB/s; 137 ms (9.0%) of a 1.52 s trace with neither GPU busy | Finding (led to LFU) |
| Native host run vs Docker image | — | Host-only run changed one client's output | Open: profile only in-image, output-matched |

## Long-context decode at 375 W (2026-11-25/26) — [report](reports/long-context.md)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| Packed index scorer with 8 or 16 lanes per dot-product group | — | 404k C1 232.9 vs 212.2 / 211.8, C4 238.4 vs 221.1 / 224.4, C6 252.1 vs 231.1 / 227.8; retrieval C1 524k 371.7 vs 321.1 / 322.3, C6 524k 118.3 vs 111.1 / 111.8; kernel −17 to −45% | **Kept** |
| Host prefix RAM tier 6 GiB (vs 2 GiB) | prefix RAM budget | Six 404k: 284.6 vs 249.4 / 248.3 (+14–15%); first-response spread 1.56 vs 3.86 / 4.03 s; six full windows 214.0 vs 129.0 / 117.4 | **Kept** |
| Share the drafter's dense projections across sessions | branch `experiment/long-context-joint-draft` | C6 228.2 vs 230.9 / 231.1 | Rejected |
| Reference: client scaling at 404k, 512 out | — | C1 233.3, C4 287.6, C6 255.8 aggregate | Reference (C4 highest) |

## Published comparison and power cap (2026-11-25/26) — [report](reports/vllm-comparison.md)

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| GPU cap 600 / 375 / 600 W, same process | power limit | Upstream edit C1 277 / 275 / 278, C4 417 / 414 / 419, C6 453 / 448 / 454 (600 W +0.9–1.2%); 524k receipts 314.4 / 314.8 / 302.6 | 375 W kept: ≤ 1.2% gain |
| Generated-output lookup under all loads (600 W) | — | C1/C4/C6 278 / 388 / 406 vs 278 / 423 / 459 | Rejected then (lone-decoder only); later superseded by `WW_OUTPUT_LOOKUP=repeated` |
| Draft maximum 5 at C1 (600 W, function-50 edit) | — | 262.1 vs 277.7 tok/s | Rejected |
| All source lookup disabled (C1) | — | 267.9 vs 277.7 tok/s | Rejected |
| Four-tile packed projections + parallel router selection (prefill) | `WW_PREFILL_MX_TILES=4`, `WW_VERIFY_MX_TILES=4`, `WW_PARALLEL_PREFILL_ROUTER=1` | ~15.8k prompts, warm cache: 1,040 → 1,176 input tok/s (+13.0%); 128-token chunks 1,319 | **Kept** (64-token chunks retained then) |
| 512-row prefill with staged expert transfers | — | Copy-engine fault twice; direct peer above 128 rows passed, 478 input tok/s | Rejected: Xid fault; production kept 64-row chunks |
| Reference: six cold independent 404k requests (64-token chunks) | 375 W | 3,714.61 s vs vLLM 187 s | Reference |

## Single-client context sweep and LiteLLM overhead (2026-11-25) — [report](reports/single-client-context.md)

128-token receipt retrieval, reasoning off, six pairs per size.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| LiteLLM proxy vs direct, OpenAI and Anthropic wire (375 W) | — | Largest route difference 0.43%; proxy adds 6–17 ms to first text | Finding: proxy overhead negligible |
| Tuned build vs control build at 600 W | 64-token chunks, `WW_OUTPUT_LOOKUP=single`, MX tiles 4, `WW_PARALLEL_PREFILL_ROUTER=1`, `WW_OVERLAP_PREFILL_ENGRAM=0` | 4k 504.4 vs 357.2; 65k 447.6 vs 308.4; 524k 322.9 vs 237.8 tok/s | **Kept** (receipt workload repeats codes and benefits from output lookup) |
| Decode after a cold prompt (prefix tiers off) | `WW_PREFIX_RAM_MIB=0 WW_PREFIX_DISK_MIB=0` | 65k still 307.9 tok/s after ~66 s ingestion | Reference |

## Bring-up, two-card tuning and ceilings (2026-11-25) — [report](reports/workstation-history.md), [roofline](reports/roofline.md), [development history](../docs/notes/development-history.md)

Mostly short new-code prompts (1,024 tokens) and Tetris/Go-edit screening runs, some at 600 W.

| Experiment | Setting | Result | Verdict |
|---|---|---|---|
| sm_120-compatible numerics | — | 26.11 vs 25.48 tok/s | Kept for numeric compatibility (within noise) |
| Device-resident target, then GPU sampler + packed dense kernels | no drafter | 25.75 → 44.50 tok/s; 256-token Tetris to 86 tok/s | **Kept** |
| Learned drafters, released vs code-tuned DSpark | lookup off | Early 123 vs 130 tok/s; later 269.8 vs 300.6 (target-only 84.4); both match undrafted output | **Kept** code-tuned |
| Packed MXFP8 target and GPU head | K=7 | K=7 preferred for the code overlay | **Kept** |
| Split all dense projections across both GPUs (decode) | — | Slowed the short coding control | Rejected (dense TP later used for wide prompts only) |
| Direct remote expert reads | — | Slowed the short coding control | Rejected; explicit staging instead |
| Staged target expert split across cards | — | 287.97 vs 260.14 / 259.64 tok/s (768 Tetris tokens) | **Kept** |
| Learned confidence cutoff 0.4 | — | Verification rows 929 → 824, same 634 accepted; 260 → 270 tok/s | **Kept** |
| Source lookup | — | Full Go edit 470.5 tok/s, final combined profile 846.6 | **Kept** |
| Fixed 128-token source lookup on a 25,598-token rewrite | — | 211 / 1,954 proposals accepted; 166.2 tok/s vs 308.1 for the contiguous-match hybrid | Rejected; hybrid kept |
| Fixed 16-position probe / learned-only / per-request width feedback | same rewrite | 302.7 / 331.2 / 244.0 tok/s | Width feedback rejected; hybrid scheduler selected |
| Joint six-client target with sequence-local attention and drafting | — | 336 tok/s (two screening waves) | **Kept** |
| Joint attention projections and learned draft projections | — | 399 tok/s, six coding clients, bytes match serial | **Kept** |
| Packed FP32 index scorer | — | Six full windows 242.6 → 288.9 tok/s | **Kept** |
| Radix sort dispatch by row count and index width | — | 288.9 → 361.1 tok/s; 262k × 8 selection 3.71 → 2.08 ms | **Kept** |
| Reference: decode ceiling | measured VRAM 1,702 GB/s at 375 W and 600 W | 11.03 GB/token → 6.48 ms floor = 154 tok/s target-only (95.6 with BF16-expanded dense); ideal two-card split ~309 tok/s | Reference: power cap does not change bandwidth |

## Outcomes of earlier proposals

The November list included work later tested under different names. These entries connect the original proposals to their outcomes. The previous queue is preserved at `git show f22deaa:TODO.md`. The December 3 investigation list lived in TODO.md until it was retired on 2026-12-09 (`git show 57a1834:TODO.md`).

| Earlier proposal | Recorded outcome |
|---|---|
| Split cold-prompt attention across both GPUs or move encoder layers | Head-parallel prompt attention shipped in round 7. Disabling it in round 21 made prompts 17–23% slower. Moving encoder layers to the peer is a separate proposal. [Head-parallel prompt attention](#head-parallel-prompt-attention-2026-11-28) |
| Pool new expert slots, overlap the peer collect and avoid cold tail uploads | Stream-ordered expert slots shipped. The collect moved to a transfer stream and round 30 used four slices. Full-slot prompt tails were measured and selected for short prompts. A custom slot arena and eliminating the specific ~650 ms tail seen on the early rank-shard path have no isolated result here. [Slot allocator in round 6](#round-6-validation-2026-11-28) · [Prompt tails](#prompt-tails-on-full-format-expert-slots-2026-11-29) · [Collect measurements](#rounds-25-to-30-prompt-storage-and-peer-transfers) |
| Measure cold prefill on a used server and reuse resident experts for prompts | The warm-server protocol ran after decode. Round 9 built prompt shards from resident full slots. Full-format prompt tails and the round 19 static layout later exercised full experts directly. [Warm-server measurements](#warm-server-cold-prefill-2026-11-28) · [Shard reuse](#prompt-shards-from-gpu-resident-experts-2026-11-29) · [Placement history](../docs/notes/static-expert-placement.md) |
| Pipeline two six-client decode micro-batches, move routing to the GPU and group per-session attention | Two-lane decode regressed. Round 14 shipped GPU dispatch with compact host route readback. Removing that wait was flat or slower. Grouped attention shipped in round 23, grouped rotations and window writes in round 24, and the parallel descriptor builder was retained from round 39. [Pipeline](../docs/notes/decode-pipelining.md) · [Routing](../docs/notes/decode-gpu-routing.md) · [Grouping](#rounds-21-to-24-decode-grouping-and-prompt-residuals) · [Descriptor results](#rounds-34-to-42-memory-pressure-and-decode-trials) |
| Capture a complete decode step and allocate draft rows on the GPU | Small MoE-group graphs showed no repeatable gain. Round 38 added capture-stream plumbing. Attention-segment and full-step replay remain unmeasured. CPU cost-aware, fixed-budget and calibrated draft selectors regressed. A device-side causal-prefix allocator remains untested. [Graph and selector experiments](reports/vllm-hyperflare-followup-2026-11-27.md) · [Fixed-budget results](reports/vllm-c46-decode-path-20261127.md) |
| Overlap known decode expert misses, overlap indexer/query projections, and sweep gate/up output tile width | Prompt DMA staging, speculative prefetch and CPU promotion each have results under different conditions. The proposed overlap of confirmed misses with resident GPU work still lacks its own comparison. The indexer/query overlap and output-width sweep also remain open. Warp count, expert load-ahead and standalone bandwidth already have measurements. [Transfers](reports/expert-transfers.md) · [Flare and warp-count comparisons](reports/concurrent-edits.md) · [Expert bandwidth](#rounds-31-to-32-production-profiles-and-vllm-comparisons) |
| Compare vLLM on mixed traffic, post-prompt recovery, quality and a 20-minute soak | Same-session runs covered coding, prompt lengths, cached tails and long contexts. The five-decoders-plus-one-cold-prompt comparison and four-wave recovery after a 189k prompt remain open as matched runs on the current engines. Round 43 has native quality results. Round 17 has a native soak. A matched current-release quality, interference and 20-minute soak comparison remains open. [Same-session results](#rounds-31-to-32-production-profiles-and-vllm-comparisons) · [Recovery workload](reports/expert-shard-eviction-20261127.md) · [Round 17 soak](#round-17-soak-2026-11-29) · [Release gates](#round-43-allocator-and-release-gates) |
| Qualify C1, six full windows and live KV rotation | The early shared-prefix build served six 524,288-position sessions and rotated eight full-window clients through RAM and disk. Round 43 gated C1, a single 505k prompt and six 401k clients. Six full windows and forced live rotation are outstanding on round 43. [Earlier full-window evidence](reports/shared-prefix.md#full-window-rotation-and-reproduction) · [Round 43 receipts](results/decode/round43-release.json) |
| Compare Pi reasoning effort across repositories | The one-fixture `high` versus `xhigh` comparison was inconclusive. Round 45 measured tool timing across three tasks. The wider matched effort comparison remains open. [Pi effort results](reports/pi-coding.md#pi-reasoning-effort) · [Round 45 workload](reports/idle-prefill-round45.md) |
