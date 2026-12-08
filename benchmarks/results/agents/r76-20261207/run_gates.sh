#!/bin/bash
# r76 step 4: light-nsys gates (kind gate: DS4_NVTX=1, nsys-light.yml, 6 s C6 + 2.5 s C1 + 3 s 25k captures to /tmp/r76/nsys)
# on a candidate control and X2 (the only arm that beat both controls at C1 and C6), plus X5b (informational: select family
# with one group per layer served from the arena), then the optional X2 trace boot (kind trace, DS4_CONFIDENCE_TRACE=1) for
# confidence_replay.py's policy check.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r76-20261207
C="WT=/tmp/ds4-r76,DS4_IMAGE=ds4-flash-rs:tp2-r76-cand-20261207,DS4_STEP_TIMING=1"
K="CHECK=--off,CHECK=--arena2"
echo "$(date -Is) gate session start xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
env -u SHELLOPTS bash $O/session.sh \
  "GC:gate,$C,$K" \
  "GX2:gate,$C,DS4_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.5+survival:0.2,$K" \
  "GX5b:gate,$C,DS4_INDEX_SELECT_BATCH_MIB=256,DS4_DECODE_ARENA_MIB=256,DS4_DECODE_ARENA_MAX_SLICE_MIB=256,$K" \
  "TX2:trace,$C,DS4_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.5+survival:0.2,$K"
mv $O/SESSION-DONE $O/GATES-DONE
