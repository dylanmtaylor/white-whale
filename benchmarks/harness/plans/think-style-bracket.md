# Terse reasoning style vs plain: warm bracket (plan, 2026-12-09)

For `tools/app_build.py --think-style terse` on branch `feature/lenient-accept`. Nothing here has run on a GPU.
Question: does asking the model to *think* in bullets, headings and code fragments (instead of flowing prose) make
planning text more predictable for the code-tuned DSpark drafter, and what does it cost in quality and thinking
length? Context: planning/thinking text decodes at ~160 tok/s (T = 1) against ~440 on code at ~50k, because the
drafter lands ~1.8 of ~2.8 proposed tokens per step on prose vs ~5.7 of 6 on code
(`benchmarks/reports/app-planning-20261210.md`, session C).

The style is a prompt change only: no engine flag, no restart. Both arms run on one warm production-config server
(production image, `WW_SPEC_SAMPLING=1` as promoted).

## The instruction (tools/think_styles.py, the one place it lives)

> Reasoning style: when you think, write short bullet points, headings and code fragments, not flowing prose. Keep the
> plan compact: name the decisions, the files and the steps; do not restate the task, do not narrate, and skip
> explanations that the code itself makes obvious. Use the same style for any plan you show the user.

It is prepended to the fixture's one system message, once per conversation (before the frozen history), so the
history prefix is still shared across a client's tasks. `none` sends byte-identical prompts to the plain fixture
(`tests/test_app_build.py` `ThinkStyleTests`, frozen prompt hash). The summary records `settings.think_style` and
`think_style_text`; task hash keys become `<task>~terse`, so a terse greedy run is a **new reference**, never compared
with the plain hashes (a terse hash change against plain is expected, not a defect).

## 1. Arms (one pass each, same seeds)

| Arm | Fixture flag | Notes |
|---|---|---|
| **P** | `--think-style none` | control |
| **T** | `--think-style terse` | the style |

Order P, T at T = 1 (seeded), then once greedy P, T. One pass each (user policy: two samples max; this is a prompt
A/B whose effect is expected to be large or nothing).

```bash
KEY=...   # LiteLLM master key from ~/llm/lite-llm/.env; never paste it into the plan or a commit
metrics() { curl -s localhost:8001/metrics -H "Authorization: Bearer $KEY" | jq -c '{spec_sampling, generated_tokens}'; }
run() {  # $1 = label, $2 = style, $3 = temperature
  metrics > "$OUT/$1.before.json"
  python3 tools/app_build.py --tasks planning --think-style "$2" --temperature "$3" \
      $( [ "$3" != 0 ] && echo --seed-base 1000 ) --transcripts "$OUT/$1" \
      --log-cmd 'docker logs -t white-whale --since {since}' > "$OUT/$1.json"
  metrics > "$OUT/$1.after.json"
}
run P-t1 none 1;  run T-t1 terse 1     # the measurement (same seeds request for request)
run P-g  none 0;  run T-g  terse 0     # greedy once: T-g's hashes become the terse reference
```

## 2. Metrics (per arm, per task and overall; from app_build's records and stderr table)

- accepted drafts per step and proposed per step (`accepted_per_step`, `proposed_per_step`; thinking segment
  separately: `segments.thinking_drafted_accepted_per_step`), **tokens per step**, **decode tok/s** (thinking and
  visible segment rates too);
- **thinking tokens per task** (`reasoning_tokens`) and thinking share: a style that drafts faster but thinks 2x
  longer loses on wall time;
- **wall per task** (`wall_s`): the user-facing number (fewer thinking tokens x faster tokens).

## 3. Quality (same server, `SERVER=external`)

GSM8K-200 with thinking ON at T = 1 under both styles (same per-item seeds), plus needles 100k / 400k:

```bash
for style in none terse; do
  SERVER=external THINKING=1 TEMP=1 SEED=1000 SKIP_HE=1 QUALITY_THINK_STYLE=$style \
    env -u SHELLOPTS bash benchmarks/harness/quality.sh style-$style
done
```

`QUALITY_THINK_STYLE` routes the sandboxed probe through `benchmarks/harness/quality_system.py` (adds the style's
system message to every request; the probe itself has no system option) and passes `--think-style` to `needles.py`
(style `none` = the plain probe, unchanged). Record GSM8K accuracy, truncations (`finish=length`: the terse style
should not raise them) and needle hits for both styles. Spot-read two terse planning transcripts (`$OUT/T-t1/*.json`):
is the plan still complete (files, order, trade-offs), or did "compact" drop content?

## 4. Verdict rule

Report the numbers: tokens/step, tok/s, thinking tokens and wall per task (P vs T), GSM8K and needles under both
styles, and the transcript read. No automatic promotion: a style instruction is user-visible (it changes how the
model writes its plans), so adopting it in a harness system prompt is the user's policy call. Worth raising only if
wall per planning task drops (not just tok/s) and GSM8K stays within ±5 points.

## 5. Estimated time

Planning set per arm ~4-6 min x 4 runs ≈ 20-25 min; quality per style ≈ 15 min GSM8K (thinking on) + needles ≈ 10 min:
≈ 75 min total.
