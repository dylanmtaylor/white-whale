# Changelog

Production images, newest first, for operators who pick, upgrade or roll back an image: one entry per image with its
tag, date, change and record. Back to the [README](README.md).

- **Workstation tags:** `white-whale:<short sha>` tags are this workstation's per-commit promotions ([workstation](docs/workstation.md)).
- **Published versions:** tagged versions are published by the release workflow as `ghcr.io/theogravity/white-whale:<version>` ([pull a published image](docs/setup.md#pull-a-published-image)).
- **Release notes:** the workflow also creates the GitHub Release for the tag with the notes taken from this file's section for that version (`## vX.Y.Z`: add one above the table before tagging; none exists yet).

Each image is the previous engine plus the listed change; outputs at temperature 0 are bit-identical across all of them, except multi-turn prompts from `white-whale:a4421c3` on (turn-boundary steps give a prompt with an assistant start in its last chunk a new cold schedule, deterministic and equal whether restored or cold) and again from `white-whale:34713c6` on (own-output end clips, same property). Any older tag is a rollback ([procedure](docs/operate.md#upgrade-and-rollback)).

**Next image (unreleased, `feature/restore-offthread`):**

- New prefix snapshot files carry an XXH3-128 checksum instead of SHA-256 (`WW_PREFIX_CHECKSUM` default `xxh3`; the
  file magic names the algorithm). The hash takes 15.5 ms instead of 320.8 ms per 723 MB snapshot
  ([note §8.3](docs/notes/context-restore-400k-2026-12-13.md#83-snapshot-checksum-ww_prefix_checksum)).
- Spilled live-KV swap images (`WW_SWAP_*`, anonymous files) use the same algorithm; their digest stays in memory.
- Existing SHA-256 files keep verifying, and outputs are unchanged.
- **Rollback:** an older image does not know the new magic, so it discards the files written by this one (one cold
  prefill each).
- Off by default: `WW_PREFIX_RESTORE_ASYNC` (disk restores off the scheduler thread) and `WW_AGENT_TEXT_CACHE_MIB`
  (default 32).

| Image | Since | Change | Record |
|---|---|---|---|
| `white-whale:f82531f` (= `latest`) | 2026-12-13 | `WW_PREFIX_SHARE_EXTENT=step`: a shared-prefix follower may restore its leader at a common cold step end above the last full chunk (`last_prefix` or a turn clip both cold schedules have), not only at a chunk multiple. Six concurrent cold 25.6k edits: slowest first token **3.46 / 3.54 → 2.63 / 2.63 s** (followers restore 25,600 and prefill 25 rows instead of 1,049; vLLM 2.7–3.1 s); every leader and follower hash equals a cold `WW_PREFIX_SHARE=0` reference; fallbacks 0; 404k shared fan-out flat (37.2 vs 37.0 s). Also brings, default off and runtime-switchable: `WW_PROMPT_ORDER` at runtime, `WW_PREFIX_EVICT=oldest\|burst` (+ `WW_PREFIX_EVICT_BURST_S`) and the masked-step share window (measured in session W: arrival order + `burst` eviction cut the six-client 404k prime's first / mean TTFT 180 / 181 → 31 / 107 s with identical texts, but the first warm C6 wave stayed −4.0 % below round robin; not promoted). Flags-off identity on the image (prime, coding `A1_TURN1`, C1, planning `c72046787758`) | [session W](benchmarks/reports/session-w-20261213.md) |
| `white-whale:e2b992d` | 2026-12-12 | `WW_PDL=1`: programmatic dependent launch on the decode step's same-stream kernel chains. A launch-time choice: each converted kernel is compiled twice, and every launch picks the PDL instantiation (launched with the programmatic-serialization attribute, waits before its first global access) or the plain one, whose SASS is byte-identical to the pre-PDL kernel, so the flag-off path is unchanged (session T: flag-off guards within ±0.3 %). Outputs are bit-identical (same T = 1 texts, `plan1` and C1 hashes in every arm). Planning C1 T = 1 step ~−0.30 ms, **+1.83 to +1.91 % tok/s** against the average of the neighbouring controls at seed bases 1000 and 20261210 (168.8 / 166.7 against 165.7 / 163.7 tok/s; vLLM 188); greedy `plan1` +1.6 to +2.0 %; C1 404k 19.69 ms against 19.72 / 20.14. ~2,450 attributed launches per decode step, none refused. Also brings the `mix_update` early trigger (review F2) and the harness restore-always fix. Flags-off identity on the image (planning `c72046787758`, prime, coding `A1_TURN1`, C1 hashes) | [session U](benchmarks/reports/session-u-20261213.md) |
| `white-whale:34713c6` | 2026-12-12 | `WW_IDLE_OWN_OUTPUT=1` (own-output reuse, round 5): when a response finishes, the engine prefills the next agent turn as the client will re-send it (prompt + its own output) at idle, on the cold step rule, so the next user turn restores past the previous output (restored = cold). Matched user-turn TTFT median 1.04 / 1.20 → 0.24 / 0.25 s on the planning fixture (vLLM ~0.2 s). **Proof semantics:** a conversation is replayed only after an exact re-send of a turn that carried a non-empty reasoning proves its client re-sends what the engine renders, or after the first prompt already shows a re-sent reasoning in a tool-call turn; an exact re-send of an empty-reasoning turn is neutral. Clients that drop the reasoning (Codex-like) get no replay and never wait; no replay step starts while a request is arriving. Thinking-off conversations are never proven, so they get no reuse. **Outputs:** end clips change multi-turn greedy texts (restored = cold holds) and re-key turn-step snapshots, so cached conversations start cold once. Flags-off identity on the image (planning `c72046787758`, prime, coding `A1_TURN1`, C1 18.68 ms) | [session S](benchmarks/reports/session-s-20261213.md) |
| `white-whale:32cd104` | 2026-12-12 | Same settings and outputs (flags-off identity: planning `c72046787758`, prime, coding `A1_TURN1` and C1 hashes; C1 404k 18.69 ms). Brings `/metrics` v3 (`requests[].decode_ms`, `restore_kind`, the `spec` split and `health` blocks, `runtime_flags.boot`) and the full paged `white-whale top`, and the own-output round 4 code behind `WW_IDLE_OWN_OUTPUT` (off; measured: exact, matched user turns 0.21–0.27 s against ~1.0 s, not promoted because a Codex-like and a mixed-client cost gate fail) | [session R](benchmarks/reports/session-r-20261213.md) |
| `white-whale:cc596d8` | 2026-12-12 | `WW_SPEC_VERIFY_SPLIT=64`: the sampled (T > 0) verification runs over 64 GPU blocks per verify row instead of one, bit-identical (same T = 1 texts at both seeds); planning C1 T = 1 step −0.32 to −0.40 ms, +2.0 to +2.5 % tok/s. Flags-off identity on the image (planning `c72046787758`, prime, coding and C1 hashes); greedy guards within ±0.3 % of `70dfce5` on the same day. Also brings, default off: the device-resident draft ids `WW_SPEC_SAMPLING_DEVICE` (measured, not promoted), the decode expert balance `WW_BALANCE_PLAN` / `WW_EXPERT_BALANCE` and the decode-graph measurement kit (`WW_DECODE_GRAPH` runtime-switchable on graph boots) | [session Q](benchmarks/reports/session-q-20261212.md) |
| `white-whale:70dfce5` | 2026-12-11 | Same settings and outputs (flags-off identity: planning `c72046787758`, prime, coding and C1 hashes; C1 / C6 within ±3 %). Brings the paged `white-whale top` (8 pages), the own-output round 3 code behind `WW_IDLE_OWN_OUTPUT` (off: measured, not promoted) and the `WW_DEBUG_SYNC` fix (production's `WW_DEBUG_SYNC=0` no longer runs the per-layer deferred-MoE flush; only `1` does) | [session P](benchmarks/reports/session-p-20261212.md) |
| `white-whale:a4421c3` | 2026-12-11 | `WW_COLD_RESIDENT_FIRST=1`: wide prompt steps run cold experts from their VRAM slot when cached (bit-exact; 128–1,024-row steps 266 → 123 ms); `WW_PREFIX_TURN_STEPS=1`: a multi-turn prompt recomputes only its new turn (planning tool turns 1.07 → 0.22 s median TTFT, sessions −2.4 to −5.3 s). Multi-turn greedy texts change (planning `2bb91304ddcd` → `c72046787758`), and cached conversations restart cold once (new snapshot key) | [session L](benchmarks/reports/session-l-20261211.md) |
| `white-whale:a56ac98` | 2026-12-11 | 59 runtime-switchable flags; `WW_PREFIX_TURN_STEPS` built, off | [session J](benchmarks/reports/session-j-20261211.md) |
| `white-whale:79e7cbe` | 2026-12-11 | `WW_PREFIX_SHARE=1`: concurrent prompts with a common prefix compute it once (six cold 25.6k edits 12.4 → 3.4 s); `WW_HEAD_PARALLEL_MIXED=1`: greedy text independent of concurrent decode, fresh prompts during decode ~18 % sooner | [session G](benchmarks/reports/session-g-20261211.md), [head-parallel mixed](benchmarks/reports/head-parallel-mixed-20261211.md) |
| `white-whale:e7f7602` | 2026-12-11 | `WW_THINK_STYLE` flag (terse on 2026-12-10 to 11, then `none`: paired runs showed no effect) | [ledger](benchmarks/experiment-ledger.md) "Think-style verification" |
| `white-whale:28ff1bc` | 2026-12-10 | `WW_SPEC_SAMPLING_ADAPTIVE_TAU`, unset | [session F](benchmarks/reports/session-f-20261210.md) |
| `white-whale:aa5341d` | 2026-12-10 | opt-in `WW_THINKING_TEMPERATURE`, `WW_SPEC_ACCEPT=typical`, both off | [session E](benchmarks/reports/session-e-20261210.md) |
| `white-whale:31c2377` | 2026-12-10 | `WW_SPEC_SAMPLING=1` (exact speculative sampling at T > 0); `WW_PREFIX_GRID=1` (restores at chunk multiples, crossing turns ~1 s sooner) | [session C](benchmarks/reports/session-c-20261210.md), [session D](benchmarks/reports/session-d-20261210.md) |
| `white-whale:da0c298` | 2026-12-09 | default-off spec probe, gate levers, prefix grid code | [app baseline](benchmarks/reports/app-baseline-20261209.md) |
| `ds4-flash-rs:ww-env-6c3a5e2`, `ds4-flash-rs:api-efaf4ca` | 2026-12-09 | r82 engine with `WW_*` names, direct harness API ([API.md](API.md)), rename stage 2/3 | [env validation](benchmarks/reports/ww-env-validation-20261209.md), [direct-API validation](benchmarks/reports/direct-api-validation-20261209.md), [rename switch](benchmarks/reports/rename-switch-20261209.md) |

`ds4-flash-rs:ww-env-latest` is a deprecated alias of `white-whale:latest`, kept for one release cycle ([names](docs/names.md)).

## Earlier images (`ds4-flash-rs:tp2-*`, 2026-12-05 – 2026-12-08)

Pre-rename production images, newest first, as recorded in the
[experiment ledger](benchmarks/experiment-ledger.md) (each round's promotion entry). These images read only the pre-rename
the pre-rename variable prefix names; the table gives each flag its current `WW_*` name. Each round's identity checks are in its record.

| Image | Since | Change | Record |
|---|---|---|---|
| `ds4-flash-rs:tp2-r82-20261208` | 2026-12-08 | Prompt indexer v2 (`WW_PROMPT_INDEX_V2`, mode 8), owner rebalance (`WW_PROMPT_PEER_WORK`), `WW_ENGRAM_RETURN_SLICED`, `WW_PREFIX_STORE_ASYNC` | [r82](benchmarks/reports/r82-prefill-kernels-20261208.md) |
| `ds4-flash-rs:tp2-r81-20261208` | 2026-12-08 | Prefill scratch evict-and-retry; env unchanged | [r81](benchmarks/reports/r81-oom-fix-arrival-v2-20261208.md) |
| `ds4-flash-rs:tp2-r79-20261208` | 2026-12-08 | `WW_FAST_ATTN_V3` with `WW_FAST_ATTN_V3_MIN_ROWS`, admin switch | [r79](benchmarks/reports/r79-exactness-v3-20261208.md) |
| `ds4-flash-rs:tp2-r77-20261207` | 2026-12-07 | Three kernel flags: `WW_INDEX_SCORE_EPILOGUE`, `WW_HEAD_TOKEN_TILES`, `WW_STABLE_DOT_WS_R` | [r77](benchmarks/reports/r77-warm-kernels-20261207.md) |
| `ds4-flash-rs:tp2-r76-20261207` | 2026-12-07 | Confidence-gate policy X2 (`WW_CONFIDENCE_POLICY`), `WW_CUBLAS_WORKSPACE_MIB=8` | [r76](benchmarks/reports/r76-gate-policy-contexts-20261207.md) |
| `ds4-flash-rs:tp2-r75-20261207` | 2026-12-07 | Seven kernel levers of the r73 roofline plan plus the one-tile re-screen | [r75](benchmarks/reports/r75-kernel-levers-20261207.md) |
| `ds4-flash-rs:tp2-r73-20261207` | 2026-12-07 | `WW_MEMINFO_CACHE=2` + `WW_RES_ACQUIRE_LITE=1`, `WW_UPLOAD_STREAM=attn,route`; r74 then promoted `WW_DECODE_INDEX_MMA=3` on the same image (env only) | [r73](benchmarks/reports/r73-host-upload-argmax-20261207.md), [r74](benchmarks/reports/r74-trace-scorer-alloc-20261207.md) |
| `ds4-flash-rs:tp2-r71-20261206` | 2026-12-06 | `WW_HOP_FUSION=staging,tp,collect` | [r71](benchmarks/reports/r71-collect-rows-20261206.md) |
| `ds4-flash-rs:tp2-r70-20261206` | 2026-12-06 | `WW_HOP_FUSION=staging,tp`, `WW_HC_SIDE_STREAM=1`, `WW_PROMPT_BUFFER_RELEASE=1` | [r70](benchmarks/reports/r70-c1-levers-20261206.md) |
| `ds4-flash-rs:tp2-r69-20261206` | 2026-12-06 | `WW_EARLY_STAGING=1`, `WW_FETCH_SPLIT=1` | [r69](benchmarks/reports/r69-early-staging-fetch-split-20261206.md) |
| `ds4-flash-rs:tp2-r68d-20261206` | 2026-12-06 | `WW_SPEC_K_SOLO=9` | [spec-k solo](benchmarks/reports/r3-spec-k-solo-20261206.md) |
| `ds4-flash-rs:tp2-r68c-20261205` | 2026-12-05 | Decode arena v2 (`WW_DECODE_ARENA=2`) | [E3/E4](benchmarks/reports/e3-e4-20261205.md) |
| `ds4-flash-rs:tp2-r68b-20261205` | 2026-12-05 | `WW_FREE_BATCH=1`, `WW_WARMUP_DECODE=1` | [candidate r68](benchmarks/reports/candidate-r68-flags-20261205.md) |
| `ds4-flash-rs:tp2-r68-lse-fix-20261205` | 2026-12-05 | Prompt-path Xid 31 fix (head-parallel FlashInfer LSE row stride) | [validation](benchmarks/reports/lse-stride-fix-validation-20261205.md) |
