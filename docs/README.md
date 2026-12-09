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

Other dated notes of the round (attention core v2/v3, expand-prepare v2, expert grid fit, scorer epilogue, split argmax,
decode arena, NOWAIT, graph stages, context-parallel attention, and so on) are linked from the TODO status section and
the ledger entry that measured them.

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
