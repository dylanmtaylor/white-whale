#!/bin/bash
# session.sh <label:kind[,ENV=VAL...]>...  runs arms in order (kind vllm -> vllm.sh); stops on any fault or failure;
# restores production (model-cli switch dsv41-flash-rust) at the end either way.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/e0-r68c-c1-20261205
source /home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/harness/lib.sh
rm -f $O/SESSION-DONE $O/SESSION-STOPPED
for spec in "$@"; do
    label=${spec%%:*}; rest=${spec#*:}; kind=${rest%%,*}
    echo "$(date -Is) begin $label $rest" >> $O/runner.log
    if [ "$kind" = vllm ]; then env -u SHELLOPTS bash $O/vllm.sh "$label"
    else env -u SHELLOPTS bash $O/arm.sh "$label" ${rest//,/ }; fi
    rc=$(cat $O/DONE-$label)
    [ -e $O/FAULT-$label ] && rc=fault
    echo "$(date -Is) end $label rc=$rc $(grep -o 'prime_wall_s=[0-9.]*' $O/$label.meta)" >> $O/runner.log
    [ "$rc" = 0 ] || { echo "$(date -Is) stop after $label" >> $O/runner.log; touch $O/SESSION-STOPPED; break; }
done
echo "$(date -Is) restoring production" >> $O/runner.log
restore_production
echo "$(date -Is) session done; $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/SESSION-DONE
