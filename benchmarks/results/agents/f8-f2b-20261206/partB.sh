#!/bin/bash
# partB.sh: F2b GPU validation on ds4-flash-rs:nowait-lfu-20261206 (harness /tmp/ds4-nowait-lfu). Poison boot P2
# (DS4_RESIDENT_NOWAIT=1 DS4_DECODE_ARENA_POISON=1, id workload), then the A/B/A B1 / X2 / B2. Every arm runs
# DS4_MOE_STATS=0 (arm.sh adds it; =1 would veto the no-wait path). Restores production at the end.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/f8-f2b-20261206
W=/tmp/ds4-nowait-lfu; IMG=ds4-flash-rs:nowait-lfu-20261206
rm -f $O/PARTB-DONE
echo "$(date -Is) partB start xid=$(journalctl -k -b | grep -ci xid)" >> $O/runner.log
env -u SHELLOPTS bash $O/session.sh \
  "P2:id,WT=$W,DS4_IMAGE=$IMG,DS4_RESIDENT_NOWAIT=1,DS4_DECODE_ARENA_POISON=1,CHECK=--nowait,CHECK=--arena2" \
  "B1:abx,WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1,CHECK=--wait,CHECK=--arena2" \
  "X2:abx,WT=$W,DS4_IMAGE=$IMG,DS4_RESIDENT_NOWAIT=1,DS4_STEP_TIMING=1,CHECK=--nowait,CHECK=--arena2" \
  "B2:abx,WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1,CHECK=--wait,CHECK=--arena2"
echo "$(date -Is) partB done; $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/PARTB-DONE
