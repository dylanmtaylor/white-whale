# Multi-client greedy identity: session D's C3 reference vs production (2026-12-10 06:03–07:50 PST host clock)

Closes session F's two identity open items ([session F](session-f-20261210.md#identity)): session D's planning
`--clients 3` reference `6a67ed038993` not reproduced by production `28ff1bc` (`8fc8cd67219c`), and the default set's C2
client 1 diverging between two boots.

**Follow-up (2026-12-11):** fix option 1 measured and promoted: with `WW_HEAD_PARALLEL_MIXED=1` fresh C3 = solo per
client 12/12, fresh-prompt TTFT during decode −18 %, decode flat ([head-parallel mixed](head-parallel-mixed-20261211.md)).

**Verdict:**

- **Not the prefix grid, not a code change, not the harness.** Session D's sequence on today's image reproduces
  `6a67ed038993` 12/12. A fresh C3 gives `8fc8cd67219c` 12/12 with the grid off, with the grid on and on session D's
  image `31c2377`.
- **The two references come from two regimes.** Session D ran C3 after C1 and C2 on one boot. Clients 0 and 1 then
  restored almost their whole prompts from the earlier passes, for example 37,888 of 37,944 tokens. Their C3 outputs
  replayed C1's and C2's. Every 8fc8 run computed those prompts afresh while other sessions were decoding.
- **Root cause: the prompt attention path depends on concurrency.** `WW_HEAD_PARALLEL_PREFILL=1` (production) splits
  prompt attention heads across both GPUs only in scheduler steps without an active decoder
  (`src/attention.rs:3580`; round 7 gate, `WW_HEAD_PARALLEL_MIXED` unset). A chunk that runs beside a decoder takes
  the gathered path. **The two paths are not bit-identical.**
  - A single client with the head-parallel split off (M1) writes exactly fresh C3's client 0 text (4/4 tasks).
  - A fresh C3 with the split kept on in mixed steps (H1) writes exactly C1's text for client 0 (4/4 tasks).
- **The greedy output of a request therefore depends on whether another session was decoding while its prompt was
  prefilled.** That timing is mostly stable for a fixed workload (fresh C3 reproduced in 4 boots and 2 images), but it
  is not guaranteed. This explains session F's C2 client 1 divergence (default set, 32,768 vs 65,536 idle-cap boots).
  Its first differing requests restored 36,864 and computed 7,596 / 2,454 / 11,176 rows. For `fastapi-todo` request 3
  and `pandas-pipeline` request 7, client 0 was prefilling (no decoder) on the 32,768 boot and decoding on the 65,536
  boot. For `nextjs-dashboard` request 1, client 0 decoded during part of the prefill on both boots.
- **`WW_Q_BF16` is not the difference.** M2 (`WW_Q_BF16=0`) leaves C1 at `2bb91304ddcd`. The remaining candidates
  inside the head-parallel path are:
  - the split `wq_b` halves;
  - the grouped `wo_a` (owner groups 0–3, peer 4–7);
  - `WW_O_BF16`.
- **Nothing demoted; production unchanged.** The grid passes in every regime tested here. C1-only use (the gated
  bracket) never takes the mixed path, so it was never affected: C1 `2bb91304ddcd` holds on every boot with the split
  on.
- **Xid 519 → 519.**

## Arms

Image `white-whale:28ff1bc` unless noted. production.env + `WW_STEP_TIMING=1`, cold boot, fresh private tier each.
Planning set greedy (`app_build.py --tasks planning --clients N`, v2 defaults, history seed 20261209: the same settings
block as sessions D and F). Cells show per-task hash prefixes in the order configurator, fastapi-review, rust-async,
dashboard-spec. Raw: [results/agents/identity-concurrency-20261211/](../results/agents/identity-concurrency-20261211/).

| Run | Session sha | Client 0 | Client 1 | Client 2 |
|---|---|---|---|---|
| Session D C1 (`31c2377`, grid on) | `2bb91304ddcd` | bd69ad f2c88b 2c10e1 276dd8 | – | – |
| Session D C2 (same boot) | `8df3973839b3` | bd69ad f2c88b 2c10e1 276dd8 | e52465 0d7e75 3c75fa 139dd6 | – |
| Session D C3 (same boot) = ref | `6a67ed038993` | bd69ad f2c88b 2c10e1 276dd8 | e52465 0d7e75 3c75fa 139dd6 | 0e0f7a e2d3b3 2f6a60 5156d9 |
| Session F live production C3 | `8fc8cd67219c` | 7ccaf9 7acbe6 fc6f30 ab8f60 | 48bd8e 8f699a 3c75fa 139dd6 | 0e0f7a e2d3b3 2f6a60 5156d9 |
| **B1** grid on, C1 | `2bb91304ddcd` | = D C1 | – | – |
| **B1** C2 (same boot) | `8df3973839b3` | = D | = D | – |
| **B1** C3 (same boot) | **`6a67ed038993`** | = D | = D | = D |
| **A1** grid **off**, fresh C3 | **`8fc8cd67219c`** | 7ccaf9 7acbe6 fc6f30 ab8f60 | 48bd8e 8f699a 3c75fa 139dd6 | 0e0f7a e2d3b3 2f6a60 5156d9 |
| **C1** `31c2377` grid on, fresh C3 | **`8fc8cd67219c`** | = A1 | = A1 | = A1 |
| **H1** grid on, `WW_HEAD_PARALLEL_MIXED=1`, fresh C3 | `6f0b8546ab3a` | **bd69ad f2c88b 2c10e1 276dd8 (= C1)** | 7623a9 dfb200 d087c3 2be273 | 0e0f7a 8f64b9 18df8b 4ca57e |
| **M1** `WW_HEAD_PARALLEL_PREFILL=0`, C1 | `e6ee3185ac4d` | **7ccaf9 7acbe6 fc6f30 ab8f60 (= fresh C3)** | – | – |
| **M2** `WW_Q_BF16=0`, C1 | `2bb91304ddcd` | = C1 | – | – |

Times: B1 C1/C2/C3 507/699/824 s; A1, C1 and H1 C3 ~15 min each; M1 and M2 ~8 min each. Seven boots, all `rc=0`, Xid
519 throughout, production restored after each boot by the EXIT trap.

## Evidence by suspect

| Suspect | Test | Result |
|---|---|---|
| (d) harness | `git diff 5263bd3a HEAD -- tools/app_build.py tools/app_history.py` | Only `--think-style` (default `none`: `think_styles.apply` returns the system prompt unchanged, record fields unchanged) and the `tool_call_errors` gate. Settings blocks identical (history 40,000, seed 20261209, max_tokens 8,192, 4 requests per turn, tool delay 0.5, idle cap 32,768, canned results, T 0, rotation per client). B1 reproduces D 24/24 task hashes: **excluded** |
| (c) code 31c2377 → 28ff1bc | B1 (D's sequence on 28ff1bc), C1 (fresh C3 on 31c2377) | Both regimes give the same hashes on both images: **excluded**, no bisect needed |
| (a) prefix grid | A1 (grid off) vs session F (grid on), both fresh C3 | 12/12 identical, even where the restore point differs (grid off restores turn 2 at 24,576, grid on at 36,864): **excluded** |
| Premise "D ran grid off" | D's `hold/session.env` and boot log | Session D's boot already had `WW_PREFIX_GRID=1` (`prefix grid: on`); its C3 was a repeat regime (48 of 79 requests restored beyond the in-process prediction) |
| (b) concurrency | H1, M1, M2 | Explained by the head-parallel gate (below) |

## Where fresh C3 leaves C1 (client 0, first differing request)

| Task | First differing request | Computed rows (restored) | Another session decoding during its prefill |
|---|---|---|---|
| fastapi-review | turn 0, request 0 | 2,755 (36,864) | yes (clients 1, 2) |
| configurator | turn 1, request 1 | 9,357 (36,864) | yes |
| rust-async | turn 1, request 1 | 9,319 (36,864) | yes |
| dashboard-spec | turn 2, request 2 | 17,520 (36,864; grid off 29,808 from 24,576) | yes (client 1) |

- The first requests before these are identical to C1:
  - configurator's cold 37,944-token request 0, prefilled mostly beside the other two clients' cold prefills;
  - rust-async's and dashboard-spec's ~1k-row requests 0;
  - dashboard-spec's request 1.
  A gathered-path chunk does not flip every greedy continuation. It changes the KV slightly, and some continuations
  survive that.
- In session D's C2 and C3, client 0's prompts were restored almost whole, with 3–63 rows computed. Its decode beside
  one or two other decoders then produced C1's 8,192-token outputs. **The decode side is batch-invariant here**: the
  difference is entirely in prompt chunks.

## Consequences

- **The greedy identity gate holds per regime, not across concurrency.**
  - The gates that hold: C1, the r82 C6 / C1 404k digests (fixed schedules) and same-sequence repeats such as B1 = D.
  - What is not guaranteed: the same request may write different greedy text at C1 and at C2+ when its prompt
    overlaps another session's decode, and it can change between boots when that overlap shifts.
  - This is the regime dependence of round 55 (row-count-sensitive projections). Here the switch is the path choice,
    not a row split.
- **Session F's interleave observation** (one C3 task differs with `WW_PREFILL_INTERLEAVE=1`, its first diverging
  request unsliced) is probably the same gate: slicing changes which chunks share a step with decoders. Not tested.
- **Fix options** (none applied; the user decides):
  1. **`WW_HEAD_PARALLEL_MIXED=1`.** Restores C1 = C3 for client 0 (H1). One indicative run on different text: TTFT
     of requests computing > 2k rows was mean 1.83 s against 2.22–2.48 s and median 1.34 against 1.75 s. Aggregate
     282.7 against 265.8–271.1 tok/s. Round 7 had measured TTFT +5–7 % in one mixed run on a much older engine. This
     needs a same-text A/B, but the text itself changes with the flag, so a fixture is needed whose outputs agree
     (C1-only text, or prompts measured by TTFT only).
  2. **Make the gathered path bit-identical to the head-parallel one.** A model-free GPU test comparing one attention
     layer on both paths at the production flags (`WW_O_BF16`, split `wq_b`, grouped `wo_a`) would locate the
     differing step. Round 7's bit-exact claim predates `WW_O_BF16` and the later GEMM and tile changes.
- **New references:** planning fresh C3 on production = `8fc8cd67219c` (fresh boot or live tier without earlier
  passes). Session D's sequence (C1, C2, C3 on one boot) = `6a67ed038993`. Both are valid in their own regime.

## Production

Unchanged: `white-whale:28ff1bc` = `white-whale:latest`, `WW_SPEC_SAMPLING=1`, `WW_PREFIX_GRID=1`,
`WW_HEAD_PARALLEL_PREFILL=1` (mixed gate unset). After the last boot: container `white-whale` healthy, LiteLLM
`DeepSeek V4.1 Flash (Rust TP2)` answered `pong`, no `white-whale-bench` left, scratch tiers deleted, `/home` 271G free.
Xid 519 → 519.
