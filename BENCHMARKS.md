# White Whale vs vLLM — DeepSeek V4.1 Flash on two RTX PRO 6000

The current comparison of White Whale against the local vLLM recipe for the same checkpoint, on the same two GPUs,
with the same client scripts, prompts and seeds.

| | |
|---|---|
| Measured | 2026-12-08, 20:48–23:38 PST |
| White Whale image | `ds4-flash-rs:tp2-r82-20261208` (production at the time) |
| Boots | three fresh boots per engine, interleaved N1, V1, N2, V2, N3, V3 |
| Statistic | median of the three runs [min–max], unless a row says otherwise |
| Pooled rows | cold single prompts: 6 samples (2 seed sets × 3 runs); 400k-essay decode: 6 waves (2 per run); 400k needle: 15 requests (5 per run); [min–max] over the pool |
| Drafters | on for both engines, as served (White Whale production settings; vLLM DSpark k=5) |
| Production since | later images change only the rows their entries name: [CHANGELOG.md](CHANGELOG.md). Outputs at temperature 0 are bit-identical across them ([validation](benchmarks/reports/ww-env-validation-20261209.md)), except multi-turn prompts since `white-whale:a4421c3` (turn steps: a new cold schedule, [session L](benchmarks/reports/session-l-20261211.md)) |
| Records | [session record](benchmarks/reports/final-native-vs-vllm-20261209.md) · [raw data](benchmarks/results/agents/final-vllm-20261209/) · [older numbers](docs/notes/benchmark-history.md) |

Rows that changed since:
- the six-edit cold wave (12.4 → 3.4 s with `WW_PREFIX_SHARE=1`, [session G](benchmarks/reports/session-g-20261211.md); 3.5 → 2.6 s with `WW_PREFIX_SHARE_EXTENT=step`, [session W](benchmarks/reports/session-w-20261213.md));
- the C6 decode rows' first warm wave after a cold prime (+6.2 %, 511 → 543 tok/s, means of two and three boots, all six snapshots restored from RAM since `WW_PREFIX_EVICT=chain`, [session X](benchmarks/reports/session-x-20261213.md); not measured back to back with vLLM);
- the essays' second pass, six cached ~401k contexts restored (2.5–2.9 → 0.82 s with `WW_PREFIX_RESTORE_ASYNC=1` and `WW_TOKENIZER=fast`, [session Y](benchmarks/reports/session-y-20261213.md); not measured back to back with vLLM);
- the planning-set section below (measured 2026-12-10);
- its agent-turn TTFT ([session L](benchmarks/reports/session-l-20261211.md), 2026-12-11).

**Summary.** White Whale is faster on every wall-clock measure of this suite (cold or long-running agent workloads; the 2026-12-10 app-fixture reference at ~40–55k context is the exception, see the last vLLM-wins bullet):

- single cold prompts: 1.29–1.32x;
- the six-client 404k prime, to the last first token: 1.49x;
- exact-repeat TTFT: 3.5–4.2x;
- decode at 404k: C1 1.19x, C6 1.34x;
- 25k coding edits: 1.6–1.9x;
- short coding decode: 1.6–1.7x;
- 400k essays: 1.7x (vLLM's second pass) and 2.3x (its first pass).

vLLM still wins on these:

- mean and first-client TTFT of a six-prompt burst, because it serves prompts one at a time;
- restoring six cached 400k prompts;
- the first wave of six concurrent prompts that share a 25k prefix in this comparison (2.67 s against 12.36 s; since 2026-12-13 White Whale takes 2.63 s, below vLLM's 2.66–3.17 s, measured on another day: §2 below);
- its own best per-prompt prefill samples;
- a slightly shorter C1 step and more tokens per C6 step;
- the slowest client's first token in the first decode wave of the 400k essays (4.0–4.5 s against 5.4–6.0 s);
- the 100k needle at a 400-token budget (2/2 in two of three runs against 1/2).
- app-fixture decode at ~40–55k context, planning text above all (T = 1 +12–17 %, C3 aggregate +27 %;
  [planning set vs vLLM](#planning-set-white-whale-vs-vllm-same-drafter), measured 2026-12-10).

Both engines retrieved 5/5 needles at ~401k tokens in every run. White Whale's gated outputs were bit-identical across
runs and matched the A1/e0–e2/r68c reference classes. Neither engine faulted: Xid count 519 before and after, six boots.

## Results

Rates are aggregate tokens/s. "Native" means White Whale.

### Prefill

| Metric | White Whale | vLLM | Ratio | Winner |
|---|---:|---:|---:|---|
| Cold TTFT, 60k prompt (s; 2 seeds × 3 runs) | **4.61** [4.55–4.91] | 6.07 [4.40–8.42] | 1.32x | White Whale |
| Cold prefill rate, 60k (tok/s) | **13,034** [12,259–13,187] | 9,890 [7,132–13,678] | 1.32x | White Whale |
| Cold TTFT, 196k prompt (s) | **15.15** [14.60–15.68] | 19.60 [14.08–20.01] | 1.29x | White Whale |
| Cold prefill rate, 196k (tok/s) | **12,921** [12,480–13,407] | 9,987 [9,782–13,898] | 1.29x | White Whale |
| Cold TTFT, 505k prompt (s) | **41.45** [39.29–42.54] | 53.47 [37.72–54.45] | 1.29x | White Whale |
| Cold prefill rate, 505k (tok/s) | **12,192** [11,878–12,851] | 9,447 [9,274–13,396] | 1.29x | White Whale |
| Six-client 404k cold prime: last first token (s) | **181.2** [181.0–183.6] | 269.1 [266.5–404.6] | 1.49x | White Whale |
| Prime aggregate prefill rate (tok/s, 6 × 404k) | **13,378** [13,204–13,392] | 9,007 [5,990–9,096] | 1.49x | White Whale |
| Second cold 6 × 404k prefill on the same boot (C6 warm-up wave, last first token, s) | **181.0** [180.3–189.5] | 270.6 [267.1–414.5] | 1.50x | White Whale |
| 400k essays, cold prime of six ~401k contexts (s) | **180.6** [180.2–180.7] | 252.7 [170.6–255.0] | 1.40x | White Whale |
| 400k needle request (~401k cold prompt + answer, s per request) | **31.5** [30.6–34.1] | 43.3 [29.2–44.1] | 1.37x | White Whale |

### Time to first token

| Metric | White Whale | vLLM | Ratio | Winner |
|---|---:|---:|---:|---|
| Warm exact-repeat TTFT, 60k (s) | **0.052** [0.052–0.052] | 0.186 [0.185–0.189] | 3.6x | White Whale |
| Warm exact-repeat TTFT, 196k (s) | **0.079** [0.077–0.081] | 0.275 [0.263–0.298] | 3.5x | White Whale |
| Warm exact-repeat TTFT, 505k (s) | **0.103** [0.102–0.104] | 0.431 [0.400–0.521] | 4.2x | White Whale |
| Prime burst (6 × 404k): mean per-client TTFT (s) | 181.0 [180.9–183.4] | **159.1** [157.2–235.3] | 0.88x | vLLM |
| Prime burst: first client's TTFT (s) | 180.3 [180.2–182.8] | **49.1** [48.7–67.5] | 0.27x | vLLM |
| First decode wave after the prime: C6 404k first token, slowest client (s) | **1.20** [1.18–1.62] | 1.85 [1.84–2.13] | 1.5x | White Whale |
| C1 404k first token (s) | **0.13** [0.13–0.14] | 0.43 [0.42–0.43] | 3.2x | White Whale |
| Short coding edit C1 first token (s) | **0.06** [0.06–0.07] | 0.21 [0.21–0.22] | 3.2x | White Whale |
| Six concurrent cold 25.6k edits sharing a prefix: slowest first token (s) | 12.36 [12.35–12.39] | **2.67** [2.66–3.17] | 0.22x | vLLM |
| 400k essays second pass: restore six cached ~401k contexts (s) | 2.6 [2.5–3.0] | **1.5** [1.4–1.5] | 0.56x | vLLM |

### Decode

| Metric | White Whale | vLLM | Ratio | Winner |
|---|---:|---:|---:|---|
| C1, one 404k coding session (tok/s, mean of waves 1–2) | **331.2** [330.8–331.8] | 278.5 [263.4–280.5] | 1.19x | White Whale |
| C1 404k step (ms) | 18.68 [18.64–18.70] | **18.32** [18.15–19.16] | 0.98x | vLLM |
| C1 404k tokens per step | **6.19** [6.19–6.19] | 5.11 [5.05–5.12] | 1.21x | White Whale |
| C6, six 404k coding sessions (tok/s, mean of waves 1–2) | **525.9** [520.7–532.2] | 392.1 [387.8–400.1] | 1.34x | White Whale |
| C6 404k step, from client spans (ms) | **52.8** [52.1–53.3] | 73.4 [71.8–73.6] | 1.39x | White Whale |
| C6 404k tokens per step per sequence | 4.62 [4.62–4.63] | **4.79** [4.75–4.82] | 0.96x | vLLM |
| C6 404k White Whale forward time per step (ms, step timer) | 40.39 [40.01–41.99] | n/a | | |
| 25.6k coding edits, C6 (tok/s, measured wave) | **733.4** [726.6–746.1] | 447.2 [439.2–457.8] | 1.64x | White Whale |
| 25.6k coding edits, C1 (tok/s, measured wave) | **476.0** [470.3–476.4] | 252.3 [251.3–269.2] | 1.89x | White Whale |
| Warm short coding decode, 1 client (tok/s, median of 6 waves) | **430.5** [429.5–434.4] | 252.0 [251.3–258.0] | 1.71x | White Whale |
| Warm short coding decode, 4 clients | **763.7** [757.7–767.8] | 450.4 [449.3–459.3] | 1.70x | White Whale |
| Warm short coding decode, 6 clients | **777.7** [768.2–779.1] | 495.4 [482.5–504.4] | 1.57x | White Whale |
| 400k essays, six clients, first pass (tok/s, both waves) | **306.2** [284.2–318.0] | 132.1 [101.6–166.1] | 2.32x | White Whale |
| 400k essays, six clients, second pass (tok/s, both waves) | **325.6** [320.9–328.3] | 193.7 [186.0–204.2] | 1.68x | White Whale |
| Boot to serving (s) | **94** [79–99] | 323 [319–334] | 3.4x | White Whale |

**How to read the ratios:**

- Higher-is-better rows: White Whale ÷ vLLM.
- Time rows: vLLM ÷ White Whale, so a value above 1 means White Whale is faster.
- The "first pass" essay row includes vLLM's first-use kernel compilation for the new shapes. The harness README says to
  run vLLM's long-context fixture twice and compare the later pass, so the second-pass row is the fair decode
  comparison. White Whale's two passes differ by 6 %.

### Throughput by content class

Speculative decoding makes tokens per step, and so tok/s, depend on what the model writes. The headline C1 and C6
rows above decode **code**: a fresh coding ask on top of frozen 404k histories (`tools/long_decode.py`; the C1 prompt
shares nothing with the reply, so the learned drafter does all the drafting). Reasoning and prose draft far worse.

| Content | Proposed / accepted drafts per step | Source |
|---|---|---|
| C1 404k coding | 7.35 / 5.39 per round (learned), 6.35 tokens per batch step | [speculation study](docs/notes/speculation-acceptance-study-2026-12-07.md) §1.1, r71 |
| C6 404k coding | 5.12 / 4.13 (learned) | same |
| 25k C6 code edits | learned 3.39 / 2.39; lookup 48.2 / 39.1 per lookup round | same |
| 400k C6 essays (prose) | 1.14 / 0.81 (learned); vLLM's DSpark k=5 lands 1.32 of 5 per draft on the same fixture | same; [vLLM gap report](benchmarks/reports/vllm-gap-coding-20261205.md) |

- In the decode table, six-client essays run at 306.2–325.6 tok/s against 525.9 for six-client coding (the essay
  fixture differs in prompts, context and output length, so the ratio is not the drafter alone).
- Loosening the gate does not fix prose: at ~400k ×6 essays, gate 0.2/0.1 and 0.1/0 lost 8 % and 33 % against 0.4/0.1
  ([ledger](benchmarks/experiment-ledger.md), "Draft confidence gate at ~400k ×6 essays"). The released drafter head is
  no better on prose (+0.01–0.02 tokens). The drafter attends to a 128-position window of target features (study §2).

- From 2026-12-10 to 2026-12-11 production injected the terse reasoning style (`WW_THINK_STYLE=terse`, [API.md](API.md#reasoning-style); `none` again since 2026-12-11, user decision).
  Paired planning-set runs at T = 1 (two seed bases, P T P T) show no effect on thinking tokens or tok/s beyond
  draw-to-draw noise ([ledger](benchmarks/experiment-ledger.md), "Think-style verification"):
  - thinking tokens per task: plain 20.4k / 12.0k, terse 10.8k / 18.1k;
  - tok/s: 167.3 / 160.5 against 189.7 / 166.1;
  - Session E's 22.8k → 10.8k and 182 tok/s were one seeded draw; its quality rows (GSM8K 96.5 % (−1),
    HumanEval 98.2 % (+1.9), needles 5/5) are single runs ([session E](benchmarks/reports/session-e-20261210.md));
  - the tables here and the harness identity runs are style-off.

**Live probes, 2026-12-09 (observations, not a benchmark).** Engine-log `speculative source=learned rounds proposed
accepted` lines from production during a live omp session (LiteLLM deepseek route, thinking auto), plus 400-token
probe requests sent concurrently with that session. One sample each; the log lines were not archived:

| Probe | Accepted drafts per step |
|---|---:|
| Tight code file | 5.7 |
| Planning text, thinking on | 1.33 |
| Planning text, thinking off | 1.71 |
| Prose essay | 0.57 |
| Long thinking request in the omp session (~50k context) | ~1.07, at ~130 tok/s C1 with a ~15 ms step |

- The step time was normal at ~50k context; the low rate came from the drafts.
- Temperature is not the cause: the same code request at T=0 and T=1 accepted 169 of 189 and 170 of 181 proposed drafts.
- The next optimisation round targets app-building agent sessions (planning, thinking and code): the
  [app-building fixture](benchmarks/harness/README.md#app-phase-app-building-agent-fixture) as the baseline, a
  [lookup A/B](benchmarks/harness/plans/app-lookup-ab.md) and a
  [low-confidence tree speculation plan](docs/notes/tree-speculation-lowconf-2026-12-09.md).

### Planning set: White Whale vs vLLM (same drafter)

The app fixture (`tools/app_build.py`, v2 defaults: ~40k history, 8,192 tokens and 4 tool round trips per turn) on
both engines, C1 unless noted.

- **Sources:** [report](benchmarks/reports/vllm-planning-reference-20261211.md), 2026-12-10, one vLLM
  boot via [`vllm_reference.sh`](benchmarks/harness/vllm_reference.sh); White Whale numbers from the
  [planning set](benchmarks/reports/app-planning-20261210.md), [session C](benchmarks/reports/session-c-20261210.md),
  [session G](benchmarks/reports/session-g-20261211.md) and the ledger's "Think-style verification".
- **vLLM:** DSpark k = 5 with the checkpoint's **released** head; it always proposes 5.
- **White Whale production:** the **code** head (Diffbot's fine-tune of the released head) behind its confidence gate
  (width 9 solo, 7 multi).

| Arm | White Whale tok/s | vLLM tok/s | Accepted drafts per step: White Whale (proposed) / vLLM (of 5) |
|---|---:|---:|---|
| Planning, T = 0 | 197.2 | 203.5 | 2.23 (3.25) / 2.51 |
| Planning, T = 1 (seed bases 1000, 20261210) | 160.7 / 167.3 | 188.2 / 187.7 | 1.70 (2.79), 1.82 (2.92) / 2.17, 2.19 |
| Default (code) set, T = 0 | 217.8 | 238.5 | 2.98 (4.14) / 3.16 |
| Default set, T = 1 (seed base 20261210) | 218.2 | 220.3 | 2.90 (4.22) / 2.82 |
| Planning C3, T = 1, aggregate (per client) | 239.4–240.1 (88–94) | 305.5 (113–116) | 1.61 (2.43) / 2.19 |
| Six cold 25.6k edits: slowest first token s | 3.4 | 3.1 | — |

- **Agent-turn TTFT** (T = 1, seed bases 20261210 / 1000, production since [session L](benchmarks/reports/session-l-20261211.md):
  the recorded planning chains re-sent in order):

  | Requests | White Whale | vLLM |
  |---|---|---|
  | All, mean | 0.74 / 0.49 s (session J's production: 1.18 / 1.10 s) | 0.219 / 0.205 s (its own texts) |
  | `tool` turns, median | **0.22 / 0.24 s** | – |
  | `user` turns, median | 1.44 / 0.58 s | 0.18–0.27 s |

  vLLM reuses the KV blocks its decode wrote, so its user turns recompute only the new message. White Whale restores
  only snapshots that equal a cold prefill, so in this table a user turn still recomputes the previous output.
- **Since 2026-12-12 ([session S](benchmarks/reports/session-s-20261213.md)): user turns 0.24 / 0.25 s median.**
  `WW_IDLE_OWN_OUTPUT=1` prefills the next turn (prompt + the engine's own output) at idle on the cold step rule, so the
  user turn restores past the previous output (restored = cold).
  - Closed-loop planning halves, greedy, 2 s user think time, client re-sends the reasoning: matched user-turn median
    1.041 / 1.202 s → **0.236 / 0.249 s** (vLLM 0.18–0.27 s).
  - Session R measured the same replay at T = 1: 0.21–0.27 s in 9 of 10 runs.
  - Clients that drop the reasoning (Codex-like) keep the old numbers: no replay, no wait.
- **Since 2026-12-12 ([session Q](benchmarks/reports/session-q-20261212.md)):** `WW_SPEC_VERIFY_SPLIT=64` makes the
  T = 1 step 0.32–0.40 ms shorter on identical text: planning T = 1 +2.0 to +2.5 % (seed bases 1000 / 20261210: 160.9 →
  164.5 and 159.4 → 163.0 tok/s on one boot with turn steps on). The table above predates it.
- **Since 2026-12-12 ([session U](benchmarks/reports/session-u-20261213.md)):** `WW_PDL=1` (programmatic dependent
  launch on the decode chains) makes the planning T = 1 step a further ~0.30 ms shorter on identical text: +1.83 to
  +1.91 % against the average of the neighbouring controls, C P C P C on one boot.
  - Seed base 1000: controls 165.0–166.1, PDL 168.5 / 169.2 tok/s.
  - Seed base 20261210: controls 163.6–163.8, PDL 166.7 / 166.8 tok/s.
  - vLLM: 188.2 / 187.7 tok/s (table above), so vLLM is now ~11–13 % faster at planning T = 1 (12–17 % before).
- vLLM's per-position acceptance on planning at T = 1 is 0.79 / 0.56 / 0.39 / 0.26 / 0.18. Cut at White Whale's
  ~2.9 proposed, that is ~1.7 accepted, what White Whale gets: the drafters are equal per proposed position.
- The gap is chain length at equal step time: vLLM verifies 6 rows in 16.9–17.4 ms, White Whale's solo step is
  16.6–17.6 ms with ~4 rows, and longer chains cost it ~0.9 ms per extra row (B2 trace boot).
- Texts, sampler, rng and thinking enablement differ (vLLM: `chat_template_kwargs` thinking + `high`); greedy texts
  differ too, so this is a speed comparison, not same-text.

### Per-run values

| Metric | N1 | N2 | N3 | V1 | V2 | V3 |
|---|---:|---:|---:|---:|---:|---:|
| Prime, last first token (s) | 181.0 | 183.6 | 181.2 | 269.1 | 404.6 | 266.5 |
| Prime, mean TTFT (s) | 180.9 | 183.4 | 181.0 | 159.1 | 235.3 | 157.2 |
| C6 404k waves 0 / 1 / 2 (tok/s) | 496 / 512 / 540 | 487 / 490 / 552 | 462 / 511 / 554 | 20 / 374 / 402 | 13 / 375 / 425 | 20 / 376 / 408 |
| C6 first token, wave 1 (s) | 1.20 | 1.62 | 1.18 | 2.13 | 1.85 | 1.84 |
| C6 step / forward (ms) | 52.8 / 40.0 | 53.3 / 40.4 | 52.1 / 42.0 | 73.4 | 71.9 | 73.6 |
| C1 404k waves 0 / 1 / 2 (tok/s) | 330 / 330 / 331 | 324 / 331 / 332 | 319 / 331 / 332 | 268 / 274 / 283 | 258 / 276 / 250 | 273 / 275 / 286 |
| C1 step (ms) | 18.70 | 18.64 | 18.68 | 18.32 | 19.16 | 18.15 |
| 25k C6 / C1, measured wave (tok/s) | 746 / 476 | 733 / 476 | 727 / 470 | 458 / 251 | 439 / 252 | 447 / 269 |
| Short decode C1 / C4 / C6, median (tok/s) | 430 / 764 / 778 | 434 / 768 / 779 | 430 / 758 / 768 | 258 / 449 / 495 | 251 / 459 / 504 | 252 / 450 / 483 |
| Cold 60k / 196k / 505k, seed set a (s) | 4.61 / 14.85 / 40.03 | 4.56 / 14.60 / 39.29 | 4.55 / 14.86 / 41.90 | 6.11 / 20.01 / 54.45 | 8.42 / 19.54 / 43.76 | 6.03 / 19.62 / 53.49 |
| Cold 60k / 196k / 505k, seed set b (s) | 4.88 / 15.44 / 42.54 | 4.62 / 15.67 / 41.42 | 4.91 / 15.68 / 41.47 | 6.35 / 19.89 / 54.22 | 4.40 / 14.08 / 37.72 | 5.98 / 19.58 / 53.45 |
| Warm repeat 60k / 196k / 505k (s) | 0.052 / 0.077 / 0.103 | 0.052 / 0.081 / 0.104 | 0.052 / 0.079 / 0.102 | 0.186 / 0.275 / 0.400 | 0.189 / 0.298 / 0.521 | 0.185 / 0.263 / 0.431 |
| Essays pass 1: prime (s); waves (tok/s) | 180.2; 292 / 318 | 180.6; 303 / 318 | 180.7; 284 / 309 | 255.0; 106 / 159 | 170.6; 106 / 166 | 252.7; 102 / 158 |
| Essays pass 2: prime (s); waves (tok/s) | 2.5; 325 / 328 | 3.0; 324 / 327 | 2.6; 321 / 328 | 1.4; 199 / 191 | 1.5; 204 / 196 | 1.5; 186 / 189 |
| 400k needles: hits; s per request | 5/5; 30.6–34.1 | 5/5; 31.3–31.7 | 5/5; 30.8–32.1 | 5/5; 43.1–44.0 | 5/5; 29.2–29.8 | 5/5; 43.2–44.1 |
| Boot to serving (s) | 79 | 99 | 94 | 323 | 319 | 334 |

### Run-to-run spread

Spread here is (max − min) ÷ median over the three runs.

**White Whale** varies by at most a few percent:

| Measure | Spread |
|---|---:|
| Prime | 1.4 % |
| C1 tok/s and step time | 0.3 % |
| C6 tok/s | 2.2 % |
| C6 forward time | 5 % (N3 42.0 ms against 40.0–40.4) |
| 25k C6 | 2.7 % |
| Short decode | 1–1.4 % |
| Single cold prompts (two seed sets) | 7–8 % |

**vLLM** is stable on decode but bimodal on prefill:

| Measure | Spread |
|---|---:|
| C6 | 3 % |
| C1 | 6 % |
| 25k C6 | 4 % |
| Short decode C6 | 4 % |

Prefill is bimodal: per-prompt rates were either ~9.3–10.0k tok/s or ~11.5–13.9k tok/s, with one sample between them
(V2 60k seed set a: 7,132 tok/s, 8.42 s).

- Runs V1 and V3 stayed in the slow mode throughout.
- V2 had the slowest prime (404.6 s; 67 s per prompt) but the fastest single prompts (seed set b: 4.40 / 14.08 / 37.72 s)
  and needles (29.4 s against 43.3 s).
- Resulting spreads: single prompts 30–66 % (60k: (8.42 − 4.40) ÷ 6.07) and the prime 51 %.
- These rows had no prefix-cache hits; the vLLM counters were unchanged across them.
- The cause was not isolated. Candidates are the NVMe Engram gather and page-cache state, and the CPU-expert pools.

The medians use every sample, so the fast mode does not move them.

## Correctness

- **400k needles** (`needle_hash.py --seed 4102 --words 127000`, five depths, ~401k tokens each, 400-token answers):
  **5/5 in every run on both engines**, with identical answers.
- **White Whale bit-exactness.** Every gated fixture was identical across N1–N3 and equal to its frozen reference:
  - prime outputs: 6/6 = reference, in all three runs;
  - C6 404k: 18/18 rows = the A1 hashes;
  - C1 404k: 3/3 = A1;
  - 25k C6: 2/2 waves = the e0-e2 reference;
  - 100k needle: the r68c class, depth 0.3 empty at the 400-token limit and depth 0.95 found;
  - single cold prompts and warm repeats: identical across runs, each warm repeat identical to its cold answer;
  - short decode at C1/C4/C6, 25k C1, the 400k needles.

  The **400k essays** were not bit-stable across boots. Within a boot, pass 1 and pass 2 were identical. Across boots
  there were two output classes, both seen in earlier rounds:
  - N1 = N3;
  - N2 differs in clients 3 and 4 of wave 0 and client 3 of wave 1, and equals r82's X6 class (`f2a1, 2e08 | 1263`).

  The essay contexts are six concurrent cold 401k prompts. Their prefilled KV evidently depends on boot-to-boot timing,
  as the cold-prefix class effect does (item 6 of the retired TODO, "Trace the first numerical difference in cold-prefix
  reuse"; `git show 57a1834:TODO.md`). The essays are not a gate fixture, and retrieval was unaffected.
- **vLLM output stability.** These outputs were identical across V1–V3:
  - the prime outputs (128 tokens);
  - the 400k needle answers;
  - four of the six single cold prompts.

  These differed:
  - every decode fixture (C6, C1, 25k, short decode, essays), from run to run and from wave to wave;
  - some warm repeats, from their cold answer.

  The recipe runs an FP8 all-reduce and probabilistic draft sampling; which of these, or batch-dependent kernels,
  causes the drift was not isolated. vLLM returns reasoning in `reasoning`, which `needle_hash.py` does not read,
  so vLLM's needle rows hash content only.
- **100k needles at a 400-token budget:**
  - vLLM answered both depths (2/2) in V1 and V2; in V3 it spent the whole budget reasoning at depth 0.95
    (`ok=false`, `finish=length`, 1/2);
  - White Whale spends the whole budget reasoning at depth 0.3 (`finish=length`, 1/2). This is the unchanged r68c
    behaviour; it answers at 2,000 tokens (r78).

## Where vLLM still wins

1. **Burst TTFT.**
   - vLLM finishes the six prime prompts one at a time: the first client gets a token at 49 s against 180 s, and the
     mean is 159 s against 181 s.
   - White Whale's round-robin prefill finishes all six together and reaches the last first token 88 s sooner.
   - FCFS ordering was measured in r81/r82 (arrival v2/v3): it cut mean TTFT by ~41 % but cost the first decode wave
     5–16 %, so it was not promoted.
   - [Session W](benchmarks/reports/session-w-20261213.md) (2026-12-13) measured FCFS with burst-aware eviction
     (`WW_PROMPT_ORDER=arrival:short=32768`, `WW_PREFIX_EVICT=burst`): first / mean / last client 30.9 / 107.0 / 183.0 s
     against rr's 180.0 / 180.7 / 180.9 s and vLLM's 49.1 / 159.1 / 269.1 s, identical outputs. The first warm decode
     wave still lost 3.9 % (plain FCFS 9.2 %), so it is not promoted; production stays round robin.
   - [Session X](benchmarks/reports/session-x-20261213.md) (2026-12-13) measured FCFS with `WW_PREFIX_EVICT=chain`
     (production since then): first / mean / last client 31.9 / 108.7 / 186.4 s (two boots), identical outputs, and the
     first warm wave within 1.9 % of round robin (all six snapshots restored from RAM). Still not promoted: on a
     six-client closed-loop agent run the median user turn rose from 1.71 to 2.29 / 2.42 s, and the worst short turn
     behind a long prompt reached 1.34 × round robin's.
2. **Concurrent prompts with a shared prefix.**
   - Six simultaneous cold 25.6k edits of the same file reach their first tokens in 2.7 s on vLLM against 12.4 s on
     White Whale. vLLM's counters show 332,800 of 358,750 prompt tokens served from its prefix cache in that phase:
     it computes the shared prefix once.
   - White Whale prefilled each of the six copies; its prefix tier only helped the later waves.
   - Since 2026-12-11 (`WW_PREFIX_SHARE=1`, [session G](benchmarks/reports/session-g-20261211.md)) it computes the
     shared prefix once too: 3.47 / 3.42 s against 12.33 / 12.40 s, 31,020 instead of 153,900 rows, outputs
     unchanged. vLLM's 2.7 s is still ahead.
   - Since 2026-12-13 (`WW_PREFIX_SHARE_EXTENT=step`, [session W](benchmarks/reports/session-w-20261213.md)) the
     followers restore at the prompts' common `last_prefix` (25,600) instead of the last full chunk (24,576): 2.63 /
     2.63 s against 3.46 / 3.54 s on the same boot, outputs equal to cold prefill. That is below vLLM's 2.66–3.17 s in
     this comparison; the two were not measured back to back.
3. **Restoring cached long contexts.** The essays' second pass brought back six ~401k contexts in 1.5 s on vLLM
   (GPU prefix cache) against 2.6 s on White Whale (RAM prefix tier).
   - [Session X](benchmarks/reports/session-x-20261213.md) measured 2.5–2.6 s with three of the six snapshots in RAM
     and 3.7 s with one; each disk restore takes 0.39–0.57 s on the scheduler thread, a RAM restore ~1 ms.
   - Since 2026-12-13 (`WW_PREFIX_RESTORE_ASYNC=1`, `WW_TOKENIZER=fast`, XXH3 snapshot checksums,
     [session Y](benchmarks/reports/session-y-20261213.md)) the disk reads run in parallel from queue time (0.13–0.18 s
     each) and preparation takes ~15 ms: **0.82 s**, below vLLM's 1.5 s in this comparison; the two were not measured
     back to back.
4. **Peak per-prompt prefill rate.**
   - vLLM's fast-mode samples (13.4–13.9k tok/s; 505k in 37.7 s) beat White Whale's best single prompts (12.9–13.4k
     tok/s; 505k in 39.3 s).
   - The fast mode is intermittent; the median vLLM rate is 9.4–10.0k tok/s.
5. **Per-step numbers.**
   - At C1, vLLM's step is 2 % shorter (18.32 against 18.68 ms). White Whale still decodes 19 % faster because it
     commits 6.19 tokens per step against 5.11.
   - At C6, vLLM commits slightly more tokens per step (4.79 against 4.62), but its step is 39 % longer.
6. **First tokens of the 400k essay decode waves.** In pass 1, wave 0 (the first decode wave after the cold prime), the
   slowest client got its first token after 4.0–4.5 s on vLLM against 5.4–6.0 s on White Whale; wave 1 was closer
   (3.95–4.15 against 4.32–4.34 s).
7. **100k needle at 400 tokens:** vLLM 2/2, 2/2, 1/2 against White Whale's 1/2 in every run; see Correctness.
8. **App-fixture decode at ~40–55k (planning and default sets, 2026-12-10;
   [planning set vs vLLM](#planning-set-white-whale-vs-vllm-same-drafter)).**
   - vLLM decodes planning text 3 % faster at T = 0, 12–17 % faster at T = 1 and 27 % faster in aggregate at C3.
   - It decodes the default set 9.5 % faster at T = 0 (flat at T = 1).
   - Drafter quality per proposed position is the same. vLLM verifies all 5 drafts per step at White Whale's step
     time, while White Whale's gate cuts chains at ~3 because extra rows cost it ~0.9 ms each.
   - The six-edit cold wave is now 3.1 s on vLLM against 3.4 s (this run; 2.7 s in the final comparison).

## Method

**White Whale:**

- Image `ds4-flash-rs:tp2-r82-20261208` (`sha256:715d3ba388518043ca0c9e583dd16b45fd441cc234ab93676606bb8748cd05aa`,
  revision `19c0529`), the production image (`latest`) at the time.
- The later production images are listed in [CHANGELOG.md](CHANGELOG.md). They are bit-identical to it at temperature 0
  with `WW_THINK_STYLE=none` (production runs `none` since 2026-12-11)
  ([app baseline](benchmarks/reports/app-baseline-20261209.md), [validation](benchmarks/reports/ww-env-validation-20261209.md),
  [direct-API validation](benchmarks/reports/direct-api-validation-20261209.md), [rename switch](benchmarks/reports/rename-switch-20261209.md)).
- Booted by the harness (`benchmarks/harness/lib.sh` `server_up`) with `benchmarks/harness/production.env` at harness
  checkout `627e0f7`.
  - The r82 image predates the `WW_*` rename and reads the names with the legacy `DS4_` prefix, so that file (and
    the run) used them. The current image reads the `WW_*` equivalents, which are the names used below.
  - The file holds the same settings as the live production container (then `dsv41-flash-rust`, now `white-whale`).
  - The benchmark container adds the engine defaults `WW_ADAPTIVE_DRAFT_BUDGET=0`, `WW_MOE_CUDA_GRAPH=0` and
    `WW_PEER_REDUCE=1`.
- Two observability flags were added, as in every r77–r82 bracket, as run: `DS4_STEP_TIMING=1` (host clock only; now `WW_STEP_TIMING`) and `DS4_MOE_STATS=0` (now `WW_MOE_STATS`). <!-- ww-env: legacy -->
- A fresh, empty prefix tier per boot.
- GPU core dumps and the hang watchdog were armed.
- Harness checkout `627e0f7`.

**vLLM:**

- The `dsv41-flash-exl3` production compose file (`~/llm/models/dsv41-flash-exl3.yml`, sha256 `047bd9b4fa55b758…`,
  generated by the workstation's rotation tool, [workstation](docs/workstation.md)).
- Image `dsv41-flash-1017-exl3-3bpw-sm120-lmcache`
  (`sha256:3689a42b8a151bf85d72d03b733ec6f353dba5936ff2558b577687c4f5908aa0`), built on vLLM nightly `5555a2d8` with the
  recipe's patch series, the vllm-exl3 plugin, sm_120 kernels and LMCache 0.5.7.
- Recipe pack `diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000` at HF commit `6110453` (recipe revision b98e,
  2026-11-14); weights at `451f7dc`.
- Serving configuration:
  - TP2, 512k context, `--max-num-seqs 6`, chunk 8192;
  - fp8 KV, 11 GiB per GPU;
  - DSpark k=5;
  - CPU decode experts, NVMe Engram;
  - LMCache with a 48 GiB RAM tier and a 128 GiB disk tier.
- Each boot got a fresh, empty LMCache disk directory (`DSV41_LMCACHE_DIR=/root/.cache/lmcache-final-<run>`), deleted
  after the run (19 GiB each).
- The on-disk TileLang/Triton JIT caches persisted, as they do in production.

**Same for both:**

- GPUs 1 and 2 (RTX PRO 6000 Blackwell, 600 W limit, no clock lock). GPU 0 (RTX 5080) was not used by either engine; it
  ran the Winnow decision model (~9.9 GiB) and desktop processes. LiteLLM, SearXNG and other unrelated containers were up
  (`<run>.ambient`).
- Port 8001 with the same API key.
- One short warm-up chat request after boot. White Whale additionally runs its own boot-time warm-up (`WW_WARMUP=1`,
  `WW_WARMUP_DECODE=1`; included in its boot time); vLLM compiles remaining kernels on first use.
- The production service was stopped for the whole session and restored after it.

**Ambient state**, recorded before each boot (`<run>.ambient`) and every 5 s during the run (`<run>.smi.csv`):

- power limit 600 W on both GPUs;
- idle temperature 27–36 °C;
- peak 49–55 °C during the runs;
- peak power 438–558 W, never at the limit;
- median SM clock under load 2,737–2,760 MHz for White Whale and 2,812–2,827 MHz for vLLM (busy samples above 200 W).

**Interleaving:** N1 20:48, V1 21:10, N2 21:44, V2 22:06, N3 22:42, V3 23:04 (PST, 2026-12-08). Each run was a full
boot through teardown: ~21 min for White Whale, ~35 min for vLLM.

**Run sequence.** Every run executed `benchmarks/results/agents/final-vllm-20261209/final.sh <run> <engine>`.

| # | Phase | Command and notes |
|---|---|---|
| 1 | Warm-up | `POST /v1/chat/completions`, 64 tokens. |
| 2 | Prime | `tools/six_streams.py --seed 26611502719397 --input 404000 --output 128 --rounds 1`: six cold 404k coding prompts. vLLM adds `--baseline`, client timing only. |
| 3 | C6 404k | `tools/long_decode.py --histories benchmarks/results/agents/vllm-gap-coding-20261205/histories.json --clients 6 --output 768 --rounds 2`. Wave 0 is a second cold 6 × 404k prefill; waves 1–2 are measured. vLLM adds `--external`. |
| 4 | C1 404k | The same command with `--clients 1`. |
| 5 | 25k edits | `benchmarks/harness/decode.sh` with `SERVER=external CLIENTS="6 1" WAVES=2 VARY=7`: `tools/edit_scaling.py`, 25,625-token prompts, wave 0 warm-up. |
| 6 | 100k needles | `needle_hash.py --seed 3901 --words 32000 --depths 0.3,0.95`. |
| 7 | Single prompts | `tools/cold_prefill.py --timing-only`, one request each: warm-up `5000,602047`; seed set a `19000,602041 62000,602042 160000,602043` cold; set a again as exact repeats (White Whale adds `--expect-cache-hit`); set b `19000,5817 62000,5818 160000,5819` cold. vLLM adds `--no-metrics`. |
| 8 | Short decode | `decode.sh` with `SERVER=external CLIENTS="1 4 6" WAVES=7 VARY=7`, the Dec 4 short decode: first wave warm-up, six measured. |
| 9 | 400k essays | `benchmarks/harness/long_ctx.sh` with `SERVER=external WORDS=127000 WAVES=2`, run twice (`-400k`, `-400k2`; same seed, so the second pass restores the contexts from cache). |
| 10 | 400k needles | `needle_hash.py --seed 4102 --words 127000`. |

**Metric definitions:**

- Prefill rate is prompt tokens ÷ TTFT.
- C1 step time is the decode span ÷ engine steps per wave. White Whale's steps come from `/metrics` `batch_steps`. For
  vLLM they are DSpark drafts per sequence (`vllm:spec_decode_num_drafts_total` ÷ clients ÷ waves).
- C6 step time uses the same span method; White Whale's denominator is `multi_decode_steps`.
- White Whale's `forward_ms` comes from its step timer.
- vLLM tokenizes the six prime prompts to 403,974 tokens against White Whale's 404,000: its chat template renders 26
  fewer tokens. This made the prime client's exact-length check fail once per vLLM run without affecting the timing.
  The single-prompt token counts were identical on both engines.

## Faults

None.

| Check | Result |
|---|---|
| Kernel Xid count | 519 before and after (six boots) |
| GPU cores | none |
| Fatal log lines | none |
| Hangs | none |
| Request errors | none |
| vLLM preemptions (C6, C1) | 0 |
| White Whale MoE allocation OOM | 34 / 27 / 29 lines, all `recovery=retry`, none `exhausted`, during cold prefill (known since r70) |
| Requests through LiteLLM during the session | none logged |

## How the engine got here

White Whale went from about 220 tok/s (C1, measured on the r68c image on 2026-12-05/06; the ledger's first C1 404k
measurements) and 276–303 tok/s (C6) to the numbers above in rounds r68c–r82. Each change was A/B-gated with bit-identical outputs. The main changes:

- decode arena v2, lazy capacity and batched reclaim;
- session-aware drafter width, early staging and fetch hiding;
- hop fusion and the hyper-connection side stream;
- prompt-buffer release;
- the round-75 bit-exact kernel set, attention core v3 and the r77 scorer epilogue;
- on the prompt path: indexer v2, owner rebalance, async prefix stores and sliced Engram return.

Records:

- **Per-round record:** [benchmarks/experiment-ledger.md](benchmarks/experiment-ledger.md) (the experiment ledger is the record).
  The open and closed items were tracked in TODO.md until 2026-12-09 (final snapshot: `git show 57a1834:TODO.md`).
- **Critical-path method:** [docs/notes/idle-attribution-2026-12-06.md](docs/notes/idle-attribution-2026-12-06.md).
- **Image names:** the images measured here carry their pre-rename `ds4-flash-rs:*` tags; since the rename's stages 2
  and 3 the crate, binary and image are `white-whale`.
