#!/bin/bash
# chain2.sh: after the first session (RUN-DONE), the combined arm KC (DS4_SPEC_K=9 + DS4_CONFIDENCE_THRESHOLD=0.3; K9 won
# at C1) and a closing control A5. Skipped if the first session stopped on a fault.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r3-spec-20261206
W=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine; IMG=ds4-flash-rs:tp2-r68c-20261205
until [ -e $O/RUN-DONE ]; do sleep 30; done
mv $O/RUN-DONE $O/RUN1-DONE
[ -e $O/SESSION-STOPPED ] && { echo "$(date -Is) chain2 skipped: session 1 stopped" >> $O/runner.log; touch $O/RUN-DONE; exit 0; }
C="WT=$W,DS4_IMAGE=$IMG,DS4_STEP_TIMING=1"; K="CHECK=--off,CHECK=--arena2"
ARMS="KC:abx,$C,DS4_SPEC_K=9,DS4_CONFIDENCE_THRESHOLD=0.3,$K A5:abx,$C,$K" env -u SHELLOPTS bash $O/run.sh
