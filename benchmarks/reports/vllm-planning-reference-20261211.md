# vLLM reference on the app fixture: planning and default sets, same checkpoint (2026-12-10 PST)

vLLM reference numbers for the White Whale app-fixture measurements
([planning set](app-planning-20261210.md), [session C](session-c-20261210.md), [session G](session-g-20261211.md),
ledger "Think-style verification"). Same checkpoint, same client (`tools/app_build.py`, v2 defaults), same task sets,
seeds and GPUs (host 1 and 2). One boot of the vLLM recipe, C1 arms in sequence, then C3, then the six-edit cold wave.

- **Engine:** `~/llm/models/dsv41-flash-exl3.yml` (model-cli's generated production file for `dsv41-flash-exl3`),
  image `dsv41-flash-1017-exl3-3bpw-sm120-lmcache` (`sha256:3689a42b8a15`), vLLM `0.31.1rc1.dev376+g5555a2d8f`, TP2,
  512k window, `--max-num-seqs 6`, chunk 8192, fp8 KV, LMCache RAM + disk tier on a fresh, empty disk dir (deleted
  after the run: 306 MB).
- **Drafter:** `--speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic"}'`
  with no `model` key: vLLM loads the **released DSpark head** from the main checkpoint (`speculative_config=...
  model='/mnt/models/dsv41-flash-exl3', num_spec_tokens=5`). White Whale production uses the **code head**
  (`WW_DRAFTER=code`, Diffbot's KL fine-tune of the released head, width 7, solo 9) behind a confidence gate. The
  released head on White Whale was measured in session C (`rel5`: `WW_DRAFTER=released WW_SPEC_K=5`), so both heads
  are in the tables. `probabilistic` is vLLM's speculative-sampling rule, the same rule as `WW_SPEC_SAMPLING=1`.
- **Driver:** [`benchmarks/harness/vllm_reference.sh`](../harness/vllm_reference.sh) (new, reusable). Raw files,
  `summarize.py` (arm table + counter deltas) and `per_task.py` (per-task acceptance from vLLM's 10 s
  `SpecDecoding metrics` log lines) are in [results/agents/vllm-planning-20261211/](../results/agents/vllm-planning-20261211/). The run used the driver before its compose calls got an explicit `-p models` (the default project of that file, so the same containers).
- **Window:** boot 13:32:38, serving 13:38:02 (5.4 min), arms 13:38–14:28, production restored 14:28:33, healthy
  14:30:13. Harness `ec2b8732`. Xid **519 → 519**. No request errors, no fatal lines.

## Arms

| Arm | vLLM tok/s (C1 decode) | White Whale tok/s | vLLM tokens/step | vLLM step ms | Thinking tokens / task (vLLM / WW) | Thinking share | TTFT mean / median s (vLLM) | Length stops | Session sha (vLLM) |
|---|---:|---|---:|---:|---|---:|---|---:|---|
| Planning T 0 | **203.5** | 197.2 (B2 pass 2), 192.0–194.4 (session C); released 5: 189.2 | 3.513 | 17.26 | 23.6k / 22.4k | 0.989 | 0.43 / 0.25 | 10 | `9de9e11991df` |
| Planning T 1, seed 1000 | **188.2** | 160.7 (P2) | 3.173 | 16.86 | 17.5k / 12.0k | 0.863 | 0.22 / 0.21 | 7 | `5d2af07fe6d4` |
| Planning T 1, seed 20261210 | **187.7** | 167.3 (P1), 159.5 (session C X); released 5, sampling off: 152.4 | 3.193 | 17.01 | 15.0k / 20.4k | 0.835 | 0.24 / 0.22 | 6 | `760695d5f720` |
| Default T 0 | **238.5** | 217.8 (session C `d-G`); released 5: 212.5 | 4.158 | 17.43 | 15.2k / 15.5k | 0.845 | 0.22 / 0.21 | 9 | `1da037cf3eb7` |
| Default T 1, seed 20261210 | **220.3** | 218.2 (session C X) | 3.815 | 17.32 | 14.7k / 10.5k | 0.788 | 0.21 / 0.20 | 7 | `5ccef25f2dec` |
| Planning C3 T 1, seed 1000 | aggregate **305.5**, per client 116.1 / 115.5 / 112.9 | aggregate 239.4 / 240.1, per client 88.4–93.9 (session G) | 3.186 | 27.73 (per client) | 18.7k / 16.1–16.6k | 0.973 | 0.41 / 0.28 (max 7.25) | 23 | `d0506355fbe9` |

- tok/s = output tokens over decode seconds (first to last token per request), as `app_build.py` computes it for both
  engines. vLLM tokens/step = 1 + accepted / drafts from the `vllm:spec_decode_*` counters; step ms = tokens/step over
  decode tok/s. White Whale's C1 planning step is 16.6–16.9 ms (2.70–3.28 tokens/step).
- C3 per client is **61 % of C1** on vLLM (115 of 188) and 57 % on White Whale (92 of 160). vLLM keeps 3.19 tokens
  per step at C3 (C1: 3.17); White Whale drops to 1.61 / 2.43 accepted / proposed per learned round (C1: 1.70 / 2.79),
  because the multi-session gate is stricter (`fixed:0.5`) and the width is 7, not 9.
- TTFT: vLLM restores the prefix to the 64-token block; White Whale's T = 1 arms show 0.90–1.35 s mean because it
  restores at grid points and recomputes the tail (B2's 0.07 s was an exact repeat pass). The first vLLM request
  (cold 38k history) took 4.21 s.
- Seeded T = 1 on vLLM is a different sample from White Whale's at the same seed (different rng). The two seed bases
  agree within 0.3 % on vLLM (188.2 / 187.7 tok/s, 2.17 / 2.19 accepted per step), so one draw per seed is enough here.

## Drafter against drafter: accepted drafts per step

| Content | T | vLLM, released head, k = 5 (accepted / proposed, per position 1–5) | White Whale, code head (learned, accepted / proposed per round) | White Whale, released head k = 5 (session C) |
|---|---:|---|---|---|
| Planning set, all (97–99 % thinking) | 0 | **2.51** / 5 (0.81 0.62 0.47 0.35 0.27) | 2.23 / 3.25; thinking 2.31 / 3.47 (probe) | 2.19 / 3.20 |
| Planning set, all | 1 | **2.17–2.19** / 5 (0.79 0.56 0.39 0.26 0.18) | 1.70 / 2.79 (P2), 1.82 / 2.92 (P1), 1.80 / 2.90 (session C X) | 1.51 / 2.65 (spec sampling off) |
| Planning prose bucket (< 15 % code) | 1 | not separable (no transcripts) | **1.26** / 2.55 (B2, sampling off) | — |
| Planning per task, thinking segment | 0 / 1 | 2.18–2.61 / 2.05–2.40 | 1.95–2.80 / 1.39–1.88 (B2 probe) | — |
| Default (code) set, all | 0 | **3.16** / 5 (0.87 0.73 0.61 0.51 0.44) | 2.98 / 4.14 | 2.70 / 3.60 |
| Default set, all | 1 | 2.82 / 5 (0.85 0.68 0.53 0.42 0.34) | 2.90 / 4.22 (session C X) | — |
| Default per task, thinking segment | 0 / 1 | 3.04–3.49 / 2.25–3.17 | — | — |
| Six cold 25.6k code edits (C6) | 0 | 3.78 / 5 (0.90 0.82 0.74 0.68 0.64) | 2.39 / 3.39 (BENCHMARKS, learned) | — |
| Live probes: tight code / planning prose | 0–1 | — | 5.7 / 1.07–1.43 | — |

- Per position = accepted at that position over drafts (`spec_decode_num_accepted_tokens_per_pos`). vLLM always
  proposes 5; White Whale's gate truncates the chain (solo `fixed:0.4+survival:0.2`), so its rounds propose 2.8–3.5.
- **Same drafter quality per proposed position.** Truncating vLLM's per-position curve at White Whale's mean proposal
  length gives about the same accepted count: at T = 1, 0.79 + 0.56 + ~0.85 × 0.39 ≈ 1.68 at 2.85 proposed
  (White Whale: 1.70–1.82); at T = 0, 0.81 + 0.62 + 0.47 + ~0.25 × 0.35 ≈ 1.99 at 3.25 (White Whale: 2.23). White
  Whale's gate picks rounds well, and the code head is not worse than the released head on planning text (session C).
- **The difference is chain length at equal step time.** vLLM verifies 6 rows per step in 16.9–17.4 ms; White Whale's
  solo drafted step is ~16.7–17.6 ms with ~4 rows (gated step 12.9–13.0 ms, B2). With the gate off White Whale
  proposed 9.1 per round and accepted 2.66, but its step rose to 22.1 ms and tok/s fell 13 % (B2 trace boot). vLLM
  turns the same drafter's positions 4–5 (+0.44 accepted at T = 1, +0.62 at T = 0) into tokens per step at no visible
  step cost.

## Six-edit cold fan-out (`edit_scaling.py --clients 6 --waves 1`)

| Engine | Slowest / median first token s | Wave total s | Whole-wave tok/s |
|---|---|---:|---:|
| vLLM (this run, after the app arms; the prompts were new to the server) | **3.12 / 3.12** | 33.9 | 265.3 |
| vLLM, 2026-12-09 final comparison (old driver, `decode.sh`) | 2.7 | — | — |
| White Whale `WW_PREFIX_SHARE=1` (session G S1 / S2) | 3.47 / 3.42 | 14.26 / 14.20 | 631.3 / 633.8 |

- `edit_scaling.py` sends no thinking field; vLLM's encoder thought anyway (515–566 reasoning tokens per request), so
  vLLM's default is thinking on, as White Whale's.

## Caveats

- **Different drafter weights** (released vs code head), different chain policy (fixed 5 vs gated up to 9 / 7),
  different sampler and rng: T = 1 texts differ, and greedy texts differ too (numerics), so per-arm thinking tokens
  differ (15.0–23.6k vs 12.0–22.4k per task). Tokens per step depends on what is written; the per-task rows overlap.
- **Thinking enablement:** vLLM got `chat_template_kwargs: {"thinking": true, "reasoning_effort": "high"}` (model-cli
  pi's default for this model; vLLM ignores the `thinking` object White Whale reads). White Whale's default effort is a
  budget of 75 in a `Reasoning Effort:` system line; vLLM's encoder renders `high` its own way.
- **vLLM as served:** YaRN window 512k, fp8 KV, chunk 8192, LMCache tiers, `FULL_DECODE_ONLY` graphs, released head,
  k = 5. No per-request prose/code split on vLLM (no transcripts were saved; `per_task.py` uses 10 s log windows).
- White Whale numbers come from earlier sessions on production-equivalent images (spec sampling on for T = 1 since
  session C; the planning T = 0 hash `2bb91304ddcd` is unchanged through `79e7cbe`), not from a same-session bracket.
  One vLLM sample per arm (two seed bases for planning T = 1).

## What this says

The drafter is not the ceiling. On the same planning prose the released DSpark head accepts 0.79 / 0.56 / 0.39 /
0.26 / 0.18 at positions 1–5 (T = 1), and White Whale's gated chains accept at least as much per proposed position.
vLLM's lead on planning (+3 % at T = 0, +12–17 % at T = 1, +27 % aggregate at C3) and on the default set at T = 0
(+9.5 %) comes from verifying the full 5-token chain every step at a step time White Whale pays for ~4 rows. Its
code-set T = 1 lead is +1 % (White Whale's lookup and wider code chains catch up there). The remaining planning-prose
gap is White Whale's marginal cost per verified row: ~0.9 ms per extra proposed row in the B2 trace boot (22.07
against 16.98 ms for 9.13 against 3.42 proposed; tracing on, so an upper bound), which is why its gate cuts chains at
~3 drafts. Estimate (not measured): at T = 1 a fixed 5-draft solo chain (`WW_CONFIDENCE_POLICY_SOLO=cap:5`) breaks
even at ~1.1 ms per extra row and matches vLLM only near zero marginal cost. So the lever is a cheaper extra verify
row, then a longer solo chain; `confidence_replay.py` on the B2 trace can screen `cap:5` at T = 0 on CPU first. A
reasoning-tuned drafter head would not close this gap, on this evidence.
