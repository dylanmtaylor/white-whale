# Docs index

Long-lived references: [engine.md](engine.md) (generation and drafters), [serving.md](serving.md) (running the engine),
[testing.md](testing.md) (test suites), [dashboard.md](dashboard.md) (`ww-top` live dashboard), [development-history.md](development-history.md) (bring-up log). Promoted flags and
rejected experiments: the [experiment ledger](../benchmarks/experiment-ledger.md) (the TODO.md queue was retired on
2026-12-09; its final status snapshot is `git show 57a1834:TODO.md`). Every other file here is a dated design or analysis note; its
top lines say whether it was measured, and where.

## Decode and prefill round, 2026-12-06 to 2026-12-08 (r68c → r82)

Decode analysis and design:

- [idle-attribution-2026-12-06.md](idle-attribution-2026-12-06.md): one exact per-cause, per-layer-phase ledger of each GPU's idle time (`nsys_idle_ledger.py`); re-sizes the round-4 levers.
- [vllm-gap-round4-2026-12-06.md](vllm-gap-round4-2026-12-06.md): round 4 design, ranking and per-item gates (remove idle time, not kernel time).
- [kernel-roofline-r73-2026-12-07.md](kernel-roofline-r73-2026-12-07.md): roofline of the r73 critical path and the kernel plan resolved in r75 (hardware ceilings: [benchmarks/reports/roofline.md](../benchmarks/reports/roofline.md)).
- [r4-6-c1-headsplit-2026-12-06.md](r4-6-c1-headsplit-2026-12-06.md): C1-gated head-split decode attention, CPU study (screen measured in r70: failed, closed as built).
- [r4-6b-host-light-headsplit-2026-12-07.md](r4-6b-host-light-headsplit-2026-12-07.md): host-light redesign of the head split; −0.45 to −0.70 ms expected for ~8.5 days, not started.
- [r4-9-hop-fusion-2026-12-06.md](r4-9-hop-fusion-2026-12-06.md): P2P stores + flag waits instead of copy + cross-device event (stages 1–3 promoted in r70/r71; direct stores rejected in r71/r72).
- [c1-levers-2026-12-06.md](c1-levers-2026-12-06.md): shared expert on the peer (rejected: off the path after early staging) and the HC side stream (promoted in r70).
- [c1-next-levers-2026-12-06.md](c1-next-levers-2026-12-06.md): after r71, owner-attention gaps, the step tail and the collect "router/shared" rise.
- [c1-launch-removal-2026-12-08.md](c1-launch-removal-2026-12-08.md): C1 host-time ledger and replay model; graphs not cost-effective, PDL (−0.16 to −0.52 ms modelled) the only open launch lever.
- [speculation-acceptance-study-2026-12-07.md](speculation-acceptance-study-2026-12-07.md): what limits tokens per step; led to the r76 gate policy; tree speculation and a drafter retrain not recommended.
- [draft-blend-2026-12-08.md](draft-blend-2026-12-08.md): CPU replay of blended lookup + learned proposals; no-go, `WW_DRAFT_BLEND` not built (corpus is local only).
- [runtime-flags-2026-12-07.md](runtime-flags-2026-12-07.md): runtime-switchable dispatch flags (`/admin/flags`, default on; `WW_ADMIN_FLAGS=0` removes it), the basis of warm bracket mode.

Prefill (six-client cold prime):

- [prefill-profile-2026-12-08.md](prefill-profile-2026-12-08.md): r78 profile of the cold prime and the ranked prefill levers.
- [prefill-copy-hiding-2026-12-08.md](prefill-copy-hiding-2026-12-08.md): lever 1, hiding the exposed prompt copies (`WW_PREFILL_COPY_HIDE`); rejected in r80.
- [prefill-interleave-2026-12-08.md](prefill-interleave-2026-12-08.md): lever 2, cross-session chunk interleave, design and CPU simulation.
- [prompt-lanes-2026-12-08.md](prompt-lanes-2026-12-08.md): two prompt lanes stage 1 (`WW_PROMPT_LANES`); default-off code, rejected in r80.
- [prompt-arrival-order-2026-12-08.md](prompt-arrival-order-2026-12-08.md): arrival order v1 (`WW_PROMPT_ORDER`); not promoted in r80.
- [prompt-order-v2-2026-12-08.md](prompt-order-v2-2026-12-08.md): v2 short-prompt bypass and pending prefix pins; not promoted in r81 (v3 rejected in r82).
- [prompt-indexer-v2-2026-12-08.md](prompt-indexer-v2-2026-12-08.md): prompt indexer kernels (`WW_PROMPT_INDEX_V2`, mode 8 live since r82).
- [prompt-owner-rebalance-2026-12-08.md](prompt-owner-rebalance-2026-12-08.md): owner-only work, async prefix stores, sliced Engram return (all live since r82); §4.4 is the open Engram early-issue design.
- [prefill-scratch-recovery-2026-12-08.md](prefill-scratch-recovery-2026-12-08.md): dense prefill scratch evict-and-retry (live since r81).

Other dated notes (attention core v2/v3, expand-prepare v2, expert grid fit, scorer epilogue, split argmax, decode arena,
NOWAIT, graph stages, context-parallel attention, and so on) are listed under [Dated notes](#dated-notes) below.

## Setup, naming and records (2026-12-09)

- [portability-2026-12-09.md](portability-2026-12-09.md): machine setup as configuration (`WW_GPUS`, `WW_MODEL_DIR`, bundled CUDA image, ...); GPU-validated 2026-12-09.
- [rename-white-whale-2026-12-09.md](rename-white-whale-2026-12-09.md): staged White Whale rename; stages 1/1b (branding, the `DS4_` → `WW_` environment prefix) merged and validated, image/crate renames still planned.
- [attributions-audit-2026-12-09.md](attributions-audit-2026-12-09.md): third-party code and license audit behind `THIRD_PARTY_NOTICES.md`.
- [benchmark-history.md](benchmark-history.md): earlier benchmark tables (pre-r82 images, Dec 4 comparison) and fixed faults.

## Dated notes

Each note's top lines give its status when written; the [experiment ledger](../benchmarks/experiment-ledger.md) has the
measured outcome. "Live" = set in the current `benchmarks/harness/production.env`.

- [acquire-host-time-2026-12-05.md](acquire-host-time-2026-12-05.md): host time inside `res_acquire` (lever 3 of the 404k coding profile); the lite acquire went live in r73 (see c6-host-path).
- [attention-core-v2-2026-12-07.md](attention-core-v2-2026-12-07.md): attention core stage A, `WW_FAST_ATTN_V2` (live).
- [attention-core-v3-2026-12-07.md](attention-core-v3-2026-12-07.md): attention core stage B-lite, head-group sharing, `WW_FAST_ATTN_V3` (live since r79, min rows 16).
- [c6-host-path-2026-12-06.md](c6-host-path-2026-12-06.md): `cudaMemGetInfo` and `res_acquire` on the C6 critical path; `WW_MEMINFO_CACHE=2` + `WW_RES_ACQUIRE_LITE=1` promoted in r73.
- [candidate-r68-2026-12-05.md](candidate-r68-2026-12-05.md): the r68 production candidate (four feature branches + the LSE-stride fix).
- [confidence-gate-policy-2026-12-07.md](confidence-gate-policy-2026-12-07.md): confidence-gate policies as engine flags (`WW_CONFIDENCE_POLICY`; the r76 policy is live).
- [context-parallel-attention-2026-12-05.md](context-parallel-attention-2026-12-05.md): context-parallel decode indexing (F8, `WW_CP_INDEX`); exact, not promoted.
- [context-parallel-attention.md](context-parallel-attention.md): 2026-11-30 design for context-parallel attention and TP dense; superseded for decode by the note above.
- [decode-arena-2026-12-05.md](decode-arena-2026-12-05.md): decode scratch arena v1 (`WW_DECODE_ARENA=1`); superseded by v2.
- [decode-arena-v2-2026-12-05.md](decode-arena-v2-2026-12-05.md): per-step bump arena (`WW_DECODE_ARENA=2`, E3); live.
- [decode-gpu-routing.md](decode-gpu-routing.md): GPU-resident routing and expert dispatch for decode; default since round 14.
- [decode-graph-stage-bc-2026-12-06.md](decode-graph-stage-bc-2026-12-06.md): decode graphs stage B/C (`WW_DECODE_GRAPH=2`, lever F9); not live.
- [decode-pipelining.md](decode-pipelining.md): two-micro-batch decode pipelining (`WW_DECODE_PIPELINE`); rejected 2026-11-29.
- [decode-step-graphs-2026-12-05.md](decode-step-graphs-2026-12-05.md): decode-step CUDA graphs bucketed by row count (`WW_DECODE_GRAPH=1`); prototype, not live.
- [decode-warmup-2026-12-05.md](decode-warmup-2026-12-05.md): decode warm-up at boot (`WW_WARMUP_DECODE`); live.
- [dense-grouped-launches-2026-12-07.md](dense-grouped-launches-2026-12-07.md): grouped owner dense launches, C6 head token tiles, WS tile knobs (`WW_HEAD_TOKEN_TILES=8` live; `WW_DENSE_GROUPED` not).
- [drafter-host-time-2026-12-05.md](drafter-host-time-2026-12-05.md): drafter host time per decode step; batch select flat, `WW_PIN_DRAFTS=owner` rejected.
- [eager-side-contexts-2026-12-07.md](eager-side-contexts-2026-12-07.md): side contexts created at boot and a tracked cuBLAS workspace (live since r76).
- [early-staging-2026-12-06.md](early-staging-2026-12-06.md): early route/x staging (`WW_EARLY_STAGING`, N1); promoted in r69.
- [expand-prepare-v2-2026-12-07.md](expand-prepare-v2-2026-12-07.md): `expand_prepare` load hoisting (`WW_EXPAND_PREPARE_V2`); live.
- [expert-epilogue-2026-12-07.md](expert-epilogue-2026-12-07.md): expert epilogue fusion and drafter expert grouping (`WW_EXPERT_EPILOGUE_FUSE`, `WW_DRAFT_EXPERT_GROUP`); not live.
- [expert-grid-fit-2026-12-07.md](expert-grid-fit-2026-12-07.md): expert grid fit (`WW_EXPERT_GRID_FIT`); live.
- [fetch-hiding-2026-12-06.md](fetch-hiding-2026-12-06.md): lossless fetch hiding (`WW_FETCH_SPLIT`, R4-7); promoted in r69.
- [flash-mla-lse-stride-fix-2026-12-05.md](flash-mla-lse-stride-fix-2026-12-05.md): root cause and fix of the prompt-path Xid 31 (FlashInfer LSE stride); applied.
- [index-select-batch-2026-12-07.md](index-select-batch-2026-12-07.md): batched decode index top-k selection (`WW_INDEX_SELECT_BATCH`, `WW_INDEX_SELECT_RADIX`); live.
- [multirow-index-scorer-2026-12-06.md](multirow-index-scorer-2026-12-06.md): multi-row decode indexer scorer (`WW_DECODE_INDEX_MMA=3`, R3-4); live.
- [nowait-arena-audit-2026-12-05.md](nowait-arena-audit-2026-12-05.md): audit of `WW_RESIDENT_NOWAIT=1` under arena v2 (F2); not live.
- [nowait-lfu-touch-2026-12-06.md](nowait-lfu-touch-2026-12-06.md): LFU touches on the no-wait path (F2b); rejected.
- [owner-phase-kernels-2026-12-06.md](owner-phase-kernels-2026-12-06.md): owner-phase attention/indexer kernel profile and candidates (R3-2); candidate B became the multi-row scorer.
- [peer-output-buffers-2026-12-05.md](peer-output-buffers-2026-12-05.md): persistent peer-collect buffers (F1) and cached free-memory accounting (F3); neither promoted then (meminfo caching later live via c6-host-path).
- [prompt-buffer-release-2026-12-06.md](prompt-buffer-release-2026-12-06.md): prompt buffer release (`WW_PROMPT_BUFFER_RELEASE`, R4-1c); live since r70.
- [qkv-prep-fuse-2026-12-07.md](qkv-prep-fuse-2026-12-07.md): q/kv preparation fusion (`WW_QKV_PREP_FUSE`); live.
- [r4-10-stage0-2026-12-06.md](r4-10-stage0-2026-12-06.md): two session groups per layer, CPU go/no-go; NO-GO, parked with a re-open trigger.
- [research-next-levers-2026-11-30.md](research-next-levers-2026-11-30.md): desk research on what to try after round 20d.
- [research-vllm-gap-2026-12-05.md](research-vllm-gap-2026-12-05.md): desk research on closing the remaining vLLM gaps.
- [scorer-epilogue-2026-12-07.md](scorer-epilogue-2026-12-07.md): quad-relay epilogue for the multi-row scorer (`WW_INDEX_SCORE_EPILOGUE=2`); live since r77.
- [session-parallel-attention.md](session-parallel-attention.md): 2026-11-30 design, session-homed attention with one merged expert pass.
- [spec-k-by-sessions-2026-12-06.md](spec-k-by-sessions-2026-12-06.md): session-count-dependent drafter width (`WW_SPEC_K_SOLO`, R3-4a); live (9).
- [split-argmax-2026-12-07.md](split-argmax-2026-12-07.md): split argmax over per-half candidates (`WW_SPLIT_ARGMAX`); not promoted in r73; live since r75 (with the batched follow-up, part of the r75 set).
- [stable-dot-ws-2026-12-07.md](stable-dot-ws-2026-12-07.md): weight-stationary `stable_dot` and register-state `route_topk` (`WW_STABLE_DOT_WS`); live since r77.
- [static-expert-placement.md](static-expert-placement.md): static expert placement with pinned host experts; deployed in round 19.
- [tree-speculation-design.md](tree-speculation-design.md): tree speculation for the DSpark drafter; not started, not recommended by the speculation study.
- [upload-stream-2026-12-07.md](upload-stream-2026-12-07.md): attention uploads and the router read-back on a copy stream (`WW_UPLOAD_STREAM=attn,route`); promoted in r73.
- [vllm-gap-experiments-2026-12-05.md](vllm-gap-experiments-2026-12-05.md): the E0–E4 experiment plan for the six-stream 404k gap.

## Harness

- [benchmarks/README.md](../benchmarks/README.md): benchmark commands and the long-history coding replay.
- [benchmarks/harness/README.md](../benchmarks/harness/README.md): the GPU harness (configuration, drivers,
  `production.env`), with sections on
  [warm bracket mode](../benchmarks/harness/README.md#warm-bracket-mode-warm_bracketsh) (`warm_bracket.sh` /
  `warm_bracket.py`: one boot, flags flipped through `/admin/flags`; dispatch-only flags only),
  [comparing with vLLM](../benchmarks/harness/README.md#comparing-with-vllm),
  [analysis scripts](../benchmarks/harness/README.md#analysis-analysis) (`analysis/nsys_*.py`, `nsys_idle_ledger.py`,
  `nsys_host_replay.py`, `draft_blend_replay.py`, `confidence_replay.py`),
  [hang and fault capture](../benchmarks/harness/README.md#hang-and-fault-capture-hang) (`hang/`, `clear_mode3_hang.sh`)
  and [pitfalls](../benchmarks/harness/README.md#pitfalls-we-hit).
