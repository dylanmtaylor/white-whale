#!/bin/bash
# r81 (B): prompt order v2 (DS4_PROMPT_ORDER=arrival:short=16384, DS4_PREFIX_PENDING_PIN default on under short=). Candidate
# image tp2-r81-cand-20261208, cold arms C1 / X1 / C2 (C = DS4_PROMPT_ORDER=rr so the prompt_order counters report). Each:
# kind full (prime, C6 404k x2, C1 x2, 25k x2, 100k needle, single cold prompts 60k / 196k / 505k x2, essays WAVES=2), then a
# probe boot (kind mixed + AGENTS=1: r80 starvation probe x2, agents-pattern probe x2). Then XP: poison prime under X1's
# order. DS4_STEP_TIMING=1 DS4_PREFILL_TIMING=1. Production restored at the end unless NO_RESTORE=1.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r81-20261208
I="WT=/tmp/ds4-r81,DS4_IMAGE=ds4-flash-rs:tp2-r81-cand-20261208,DS4_STEP_TIMING=1,DS4_PREFILL_TIMING=1"
K="CHECK=--off,CHECK=--arena2,CHECK=--scratch"
R="DS4_PROMPT_ORDER=rr"; A="DS4_PROMPT_ORDER=arrival:short=16384"
echo "$(date -Is) B session start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
NO_RESTORE=${NO_RESTORE:-0} env -u SHELLOPTS bash $O/session.sh \
  "BC1:full,$I,$R,ESSAY=1,$K" \
  "BC1M:mixed,$I,$R,AGENTS=1,CHECK=--off" \
  "BX1:full,$I,$A,ESSAY=1,$K" \
  "BX1M:mixed,$I,$A,AGENTS=1,CHECK=--off" \
  "BC2:full,$I,$R,ESSAY=1,$K" \
  "BC2M:mixed,$I,$R,AGENTS=1,CHECK=--off" \
  "BXP:primet,$I,$A,DS4_DECODE_ARENA_POISON=1,$K"
mv $O/SESSION-DONE $O/B-DONE 2>/dev/null
