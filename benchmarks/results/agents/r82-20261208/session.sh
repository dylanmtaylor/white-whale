#!/bin/bash
# r82: a SOFT=1 token logs a check failure without stopping the session (faults still stop it).
# session.sh <label:kind,WT=..,DS4_IMAGE=img[,ENV=VAL...][,CHECK=opt[:arg]...]>...  (R3-1 2026-12-06, from f8-f2b) runs arms in order; after each arm
# runs check.py (identity gates; CHECK= tokens become its options, ':' -> ' '); stops on any fault, failure or check
# failure; restores production (model-cli switch dsv41-flash-rust) at the end either way.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r82-20261208
export DS4_BENCH_OUT=$O
export DS4_RESTORE_CMD="bash $O/restore.sh"  # r80: model-cli stop, then switch
[ "${NO_RESTORE:-0}" = 1 ] && export DS4_RESTORE_CMD=true  # r80: chained sessions (the last one restores)
source /home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/harness/lib.sh
rm -f $O/SESSION-DONE $O/SESSION-STOPPED
for spec in "$@"; do
    label=${spec%%:*}; rest=${spec#*:}
    args=(); chk=(); soft=0
    for tok in ${rest//,/ }; do case $tok in CHECK=*) v=${tok#CHECK=}; chk+=(${v//:/ });; SOFT=1) soft=1;; *) args+=("$tok");; esac; done
    echo "$(date -Is) begin $label ${args[*]} check=${chk[*]}" >> $O/runner.log
    env -u SHELLOPTS bash $O/arm.sh "$label" "${args[@]}"
    rc=$(cat $O/DONE-$label)
    [ -e $O/FAULT-$label ] && rc=fault
    c=$(python3 -I $O/check.py $O $label "${chk[@]}") || { [ $soft = 1 ] && c="$c (SOFT: check failure does not stop the session)" || rc=${rc/#0/check}; }
    echo "$(date -Is) end $label rc=$rc $(grep -o 'prime_wall_s=[0-9.]*' $O/$label.meta) | $c" >> $O/runner.log
    [ "$rc" = 0 ] || { echo "$(date -Is) stop after $label" >> $O/runner.log; touch $O/SESSION-STOPPED; break; }
done
echo "$(date -Is) restoring production" >> $O/runner.log
restore_production
echo "$(date -Is) session done; $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/SESSION-DONE
