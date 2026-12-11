# Drafter-diff probe: DSpark acceptance of both engines on identical text (plan, 2026-12-11)

**Status: run 2026-12-11 ([session K](../../reports/session-k-20261211.md), K1): no engine-side drafting difference.** On White Whale's greedy half-A text vLLM's drafter accepts 2.618 vs 2.617 per round (4 gated requests) and 2.547 vs 2.547 on all 11; V2 and step Q not triggered. Fixes found on the GPU: `replay.py` pairs rows with the task's last assistant turns (the 40k history has its own); the W boot runs without the `C` arm (`PRIME=none` takes none). Design and evidence: [drafter pipeline diff](../../../docs/notes/drafter-pipeline-diff-2026-12-11.md).

**Question.** On the same text, with the same released head and k = 5, does vLLM's DSpark drafter accept more drafts
per round than White Whale's? [Session I](../../reports/session-i-20261211.md) compared the two engines on different
texts; the note found no structural difference in the code.

**Method: teacher-forced replay.**

1. White Whale runs greedy half A with the released head at k = 5, `cap:5`, lookup off and `WW_CONFIDENCE_TRACE=1`.
   The trace records every round's accepted count and committed ids, so the exact output token ids are recovered.
2. vLLM replays the same requests: the same chat bodies (prompt tokens gated equal), with the target forced to White
   Whale's output ids by a logits processor.
3. At T = 0, a vLLM draft is accepted iff it equals the forced token. vLLM's `spec_decode` counters per request then
   measure its drafter on White Whale's text, which is the quantity the trace measures for White Whale's drafter.

**Constraints.**

- One GPU job at a time (`WW_GPU_LOCK`). Never run beside a CPU build.
- `env -u SHELLOPTS bash` for every script.
- No White Whale build.
- The recipe and `~/llm/models/*.yml` stay untouched. vLLM runs from a scratch copy made by
  `drafter_diff/make_compose.py`.
- **Every command finishes in < 10 min.**

## Tooling (in this branch, CPU-checked only)

| File | What |
|---|---|
| `benchmarks/harness/drafter_diff/force_tokens.py` | vLLM Model Runner V2 logits processor. Per request, `vllm_xargs.force_ids` = output ids from index 0, negative = free. Forced rows get −inf except the forced id. Never run yet: step V0 is its dry run |
| `benchmarks/harness/drafter_diff/make_compose.py` | Scratch copy of the generated vLLM compose file: adds `--logits-processors force_tokens:ForceTokens`, the read-only mount of `drafter_diff/` at `/opt/drafter_diff`, `PYTHONPATH`, and optional env overrides. Anchors are checked; tested on the current `~/llm/models/dsv41-flash-exl3.yml` |
| `benchmarks/harness/drafter_diff/replay.py` | Reads White Whale's run directory (JSONL, `transcripts/`, the trace log), sends app_build's own chat body per request with `force_ids` = `[-1] + committed…`, and diffs `/metrics` per request. Writes one JSON line per request and a summary. The trace parser was checked on the B2 trace log |
| `benchmarks/harness/vllm_reference.sh` | Now also takes `VLLM_PROJECT_DIR` (the `.env` directory for a scratch compose copy, default `~/llm/models`) and arms of the form `name\|!command` |

## Steps

### W: the White Whale run (one boot, ~15 min of GPU)

**Boot.** Production image, released head, k = 5, every learned round kept at 5, with the trace on:

```
STOP_PRODUCTION=1 HOLD=1 PRIME=none \
  BOOT_ENV="WW_DRAFTER=released WW_SPEC_K=5 WW_SPEC_K_SOLO=0 WW_CONFIDENCE_POLICY_SOLO=cap:5 WW_CONFIDENCE_TRACE=1" \
  env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh
```

The boot takes ~80 s.

**Lookup off.** These are runtime flags, effective from the next admitted request:

```
curl -s -X POST -H "Authorization: Bearer $KEY" -d '{"set":{"WW_PROMPT_LOOKUP":"0","WW_OUTPUT_LOOKUP":"0"}}' $B/admin/flags
```

Read `/admin/flags` back. If a lookup flag refuses to flip on this image, keep lookup on. The replay counts learned
rounds only, and lookup spans then become free (unforced-by-comparison) text for vLLM. Note it in the report.

**Run** (~4.5 min):

```
python3 tools/app_build.py --tasks plan-configurator-state,plan-rust-async --transcripts <W>/transcripts \
  --log-cmd "docker logs -t white-whale-bench --since {since}" > <W>/greedy-A.jsonl
```

**Save the log** before `touch <out>/RELEASE`:

```
docker logs -t white-whale-bench > <W>/server.log 2>&1
```

**Identity gate:** per-task sha `bd69ad3e1899` / `2c10e19dcca4`, the production greedy hashes. Lookup, the trace and
the policy do not change greedy text. A different hash stops the probe; report it as a finding.

**Read:**

- learned accepted per round per task (expected near session I's 2.267 / 2.710; without lookup slightly higher, D7);
- the per-position curve from the trace (`replay.py` prints it).

### V: the vLLM replay (two boots, ~12 min each)

`make_compose.py` writes the scratch copy for each arm:

```
python3 benchmarks/harness/drafter_diff/make_compose.py ~/llm/models/dsv41-flash-exl3.yml <V1>/vllm-force.yml
python3 benchmarks/harness/drafter_diff/make_compose.py ~/llm/models/dsv41-flash-exl3.yml <V2>/vllm-force.yml DS41_FP8_LMHEAD=0 DS41_FP8AR=0
```

**Arm V1, vLLM as served.** The `ARMS` value has two lines:

- `v0|!python3 benchmarks/harness/drafter_diff/replay.py --ww-run <W> --vllm-base $BASE --out $O/v0.jsonl --dry-run`
- `replay|!python3 benchmarks/harness/drafter_diff/replay.py --ww-run <W> --vllm-base $BASE --out $O/replay.jsonl`

```
VLLM_COMPOSE=<V1>/vllm-force.yml ARMS="<the two lines above>" \
  env -u SHELLOPTS bash benchmarks/harness/vllm_reference.sh <V1>
```

- The boot takes 5.4 min; the warm-up request comes first.
- `v0` is the dry run: the first request only (configurator request 1, 8,192 tokens, ~45 s).
- `replay` covers all half-A requests: ~43.4k forced tokens at ~200 tok/s plus prefills, **~5 min** (< 10 min;
  run as `--tasks plan-configurator-state` and `--tasks plan-rust-async` if it gets close).
- **Restore:** the script's EXIT trap restores production (`RESTORE=1` default). For arm V2 right after, set
  `RESTORE=0` on V1.
- **Arm V2, FP8 head and FP8 all-reduce off:** the same command with `<V2>/vllm-force.yml` and the `replay` line
  only. ~12 min. Only after V1 is read: skip it if V1 matches White Whale within 0.04.

**Gates per request** (`replay.py`; a failed request is listed and left out of the totals):

1. **Prompt:** vLLM's `prompt_tokens` = White Whale's. The rendering parity session I's token counts suggest.
2. **Text:** `app_build.output_digest` of vLLM's forced output = White Whale's row sha. Forcing reproduced the text,
   including the free index 0.
3. **Length:** completion tokens = len(forced).

**Dry run (V0) must pass all three before `replay` counts.** Failures and their fixes:

| Failure | Meaning | Fix |
|---|---|---|
| Digest fails at index 0 | The prompts' first sampled token differs | Force from index 1 only: already the case. A digest failure at index 0 means a different first token; report it |
| Length fails | `ignore_eos` or a stop condition ended the request | Check the vLLM error log |
| vLLM refuses `vllm_xargs` | Its frontend rejected the field | Pass `force_ids` as a JSON list (`_parse` accepts both) |

## What to record

- `replay.jsonl`: per request, White Whale learned rounds, accepted and per-position counts (from the trace), and
  vLLM drafts, accepted and per-position counts (`/metrics` deltas). Then the summary.
- Both arms' `meta`, `env`, `server.log.gz`, and the Xid count before and after (the harness does this).
- White Whale: the flags read back and the boot env (the harness does this).

## Decision

| Result on identical text (V1, all gated requests) | Verdict | Next |
|---|---|---|
| \|vLLM − White Whale\| ≤ 0.04 accepted per round | **No engine-side drafting difference.** Session I's 0.12–0.18 was text. Close the "engine-side" attribution in the ledger | The planning gap is verify-row cost (Parts B–C of [verify-row-kernel-bracket](verify-row-kernel-bracket.md)) |
| vLLM ≥ White Whale + 0.08 | **Engine-side difference confirmed.** Read the per-position profile: a gap mostly at position 1 points at the features / context path; one growing with position points at the in-block / Markov path | Step Q |
| In between | Within ~2–4 SE of a real effect | Add half B to the replay (one more White Whale run + replay, ~20 min) before deciding |
| V2 − V1 | The FP8 head / FP8 all-reduce effect on vLLM's drafting | Informs only. A gain from FP8 would make `WW_DRAFT_HEAD_FP8` (note §5) worth a design |

**Statistics.** Half A has ~12k learned rounds per engine on the same text, so the paired standard error of the
difference is ≈ 0.02.

## Step Q (only if V1 shows ≥ 0.08): q-row diff at fixed positions

- **Positions:** 20 rounds chosen from `replay.jsonl` where the engines disagree (vLLM accepted more), plus 20 where
  they agree.
- **vLLM:** a scratch module, mounted beside `force_tokens.py` and imported by it, wraps
  `DSparkSpeculator._sample_sequential`. For the request with `vllm_xargs.dump=1` it logs, per draft position, the
  top-16 of `base_logits` and of `base + bias` with ids. It needs a replay of one request at C1; ~10 min with a boot.
- **White Whale:** needs `WW_DRAFT_DUMP` (not built). It logs the same top-16 for chosen (session, round) pairs from
  `forward_logits`' row and `markov_row`. ~60 lines, one image build in the build slot, then one boot and one request
  (~10 min).
- **Compare** per position: the top-1 id and the logit differences.
  - |Δ| ≲ 0.05 everywhere: numerics; the gap is elsewhere (verification).
  - A consistent offset or reordering at position 1: the features / context path.
  - Only at positions ≥ 2: the Markov / in-block path.

## Cost

| Step | GPU time | Production downtime |
|---|---:|---:|
| W | ~15 min (boot 80 s, run 4.5 min, log, restore) | ~15 min |
| V1 | ~12 min | ~12 min |
| V2 (optional) | ~12 min | ~12 min |
| Restores | ~5 min | — |
| **Total** | **~35–45 min** | **~45 min max** |

Step Q, only if triggered, adds one build plus ~25 min of GPU time.
