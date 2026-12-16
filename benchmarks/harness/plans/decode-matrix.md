# Plan: session decode-matrix (2026-12-16)

Decode throughput of White Whale and the author's vLLM stack at concurrency C1–C6 and four context sizes, for the
README's first table. One GPU session, the GPU job lock held throughout. Branch `session/decode-matrix-20261216` from
`origin/main` `413f8512` (worktree `/tmp/ww-dm`). Driver:
[`session.sh`](../../results/agents/session-decode-matrix-20261216/session.sh), one run per fresh boot through
[`matrix.sh`](../../results/agents/session-decode-matrix-20261216/matrix.sh).

## Engines

| Engine | Configuration |
|---|---|
| White Whale | `white-whale:latest` = `413f851` (production's image); production's own `WW_*` values read from the running container (key, setup names, build revision excluded), session cmp-1214's pins (`WW_PREFIX_TURN_STEPS=1 WW_IDLE_OWN_OUTPUT=1 WW_DEFAULT_MAX_TOKENS=65536`, observability `WW_MOE_STATS=0 WW_STEP_TIMING=1`); fresh prefix tier |
| vLLM | [deepseek-flash-v4.1-dual-rtx-6000](https://github.com/theogravity/deepseek-flash-v4.1-dual-rtx-6000) `03ce658b`, its compose file unchanged plus a fresh per-run LMCache dir (session cmp-1214's override) |

## Fixture

`tools/edit_scaling.py` (the 25.6k code-edit fixture) with three new options, driven by `decode.sh`:

| Option | Matrix value |
|---|---|
| `--functions` (module size = context) | 112 / 700 / 894 / 3,360 / 10,080 functions ≈ 4.1k / 25.6k / 32.8k / 131k / 400k tokens (tokenizer count, thinking-off template; the engines' counts are recorded). 700 = the published 25.6k fixture's size (added at the user's request before the first measurement) |
| `--distinct` | every client its own module (first line and argument names differ): no shared prefix |
| `--max-tokens` | 1,500 (the published fixture's), every request must stop on length |

- Greedy, the server's default thinking (as the 25.6k fixture), `VARY=7` (distinct completions per wave).
- Per context: `decode.sh SERVER=external CLIENTS="1 2 3 4 5 6" WAVES=3 PRIME=1 DISTINCT=1`: one untimed cold wave
  of the six prompts, then per client count one warm-up wave and two measured waves on warm prefixes.
- Aggregate tok/s = edit_scaling's `shared_tok_s`: (generated tokens − one per client) ÷ (last byte − first client's
  first token). Per-client tok/s = (tokens − 1) ÷ that client's first token → last byte. Mean of the two measured
  waves per run; mean of the two runs per engine; Δ % on the means.
- Contexts in the order 4k, 25k, 32k, 128k, 400k within a run.

## Sequence and gates

| Step | Gate |
|---|---|
| Start | host settings recorded (CPU cap 225 W, LACT: no clock offsets / V-F curve, 600 W both cards), Xid count, `/home` ≥ 80 GiB; production idle, then stopped with the workstation's rotation tool |
| Runs `N1 V1 N2 V2` | before each: Xid, host settings and `/home` unchanged; during: fatal log line, hang watchdog (native), dead container, Xid → stop the session |
| Page cache | both shards `cat` once after serving (session cmp-1214's procedure, both engines); `fincore` at serving, after the read, after each context |
| End | production restored with the rotation tool, health 200, chat through LiteLLM; host settings recorded; vLLM down, caches kept |

Time: boots ~1.5 / 5.5 min, primes ~5 min, matrix ~20–25 min per run: ~2–2.5 h for four runs (limit 6 h; 32k would be dropped first).
