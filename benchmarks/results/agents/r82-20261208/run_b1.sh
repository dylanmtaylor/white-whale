#!/bin/bash
# r82 (B1), after session A (C2 is the left control). Same image, DS4_STEP_TIMING=1 DS4_PREFILL_TIMING=1, kind full:
#   X1b DS4_PROMPT_INDEX_V2=1 (mode 8: mode 9 passed identity and won X1)
#   X5  DS4_PREFILL_CHUNK=16384 (compose --chunk-size; SOFT=1: an output-class change is recorded, the session continues;
#       cores + hang watchdog armed as every non-nsys arm)
#   V3a DS4_PROMPT_ORDER=arrival:short=32768 DS4_PREFIX_PENDING_PIN=0, + essays, + V3aM probe boot (starvation x2, agents x2)
#   V3b DS4_PROMPT_ORDER=arrival:short=32768 (pins on, the default under short=), + essays, + V3bM probe boot
# Not restored (session B2 follows).
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r82-20261208
I="WT=/tmp/ds4-r82,DS4_IMAGE=ds4-flash-rs:tp2-r82-cand-20261208,DS4_STEP_TIMING=1,DS4_PREFILL_TIMING=1"
B="$I,DS4_PROMPT_ORDER=rr"
K="CHECK=--off,CHECK=--arena2,CHECK=--scratch"
A3="$I,DS4_PROMPT_ORDER=arrival:short=32768"
echo "$(date -Is) B1 session start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
NO_RESTORE=${NO_RESTORE:-1} env -u SHELLOPTS bash $O/session.sh \
  "X1b:full,$B,DS4_PROMPT_INDEX_V2=1,$K" \
  "X5:full,$B,DS4_PREFILL_CHUNK=16384,SOFT=1,$K" \
  "V3a:full,$A3,DS4_PREFIX_PENDING_PIN=0,ESSAY=1,$K" \
  "V3aM:mixed,$A3,DS4_PREFIX_PENDING_PIN=0,AGENTS=1,CHECK=--off" \
  "V3b:full,$A3,ESSAY=1,$K" \
  "V3bM:mixed,$A3,AGENTS=1,CHECK=--off"
mv $O/SESSION-DONE $O/B1-DONE 2>/dev/null
