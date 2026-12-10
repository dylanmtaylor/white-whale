#!/bin/bash
# C / X / X-light / C, one GPU job at a time; stops after any non-zero arm (production restored by each arm's trap).
S=/home/theo/llm/white-whale/benchmarks/results/agents/head-parallel-mixed-20261211/scripts
log=$S/../chain.log
run() { echo "$(date -Is) begin $*" >> $log; env -u SHELLOPTS bash "$@"; local rc=$?; echo "$(date -Is) end rc=$rc $*" >> $log; sleep 30; return $rc; }
run $S/full.sh Ca "" || exit 1
run $S/full.sh X "WW_HEAD_PARALLEL_MIXED=1" || exit 1
run $S/light.sh XL WW_HEAD_PARALLEL_MIXED=1 || exit 1
run $S/full.sh Cb "" || exit 1
echo "$(date -Is) chain done" >> $log
