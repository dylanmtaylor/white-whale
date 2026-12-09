#!/bin/bash
# session.sh <label:engine>...  runs final.sh per spec in order (interleaved N1 V1 N2 V2 N3 V3), stops on a fault
# (Xid change, fatal log line, hang, dead container), then restores production: model-cli stop + switch dsv41-flash-rust.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/final-vllm-20261209
rm -f $O/SESSION-DONE $O/SESSION-STOPPED
echo "$(date -Is) session start: $*; xid=$(journalctl -k -b | grep -ci xid)" >> $O/runner.log
env -u SHELLOPTS model-cli stop >> $O/runner.log 2>&1
for spec in "$@"; do
    label=${spec%%:*}; engine=${spec#*:}
    apps=$(nvidia-smi --query-compute-apps=gpu_bus_id,pid --format=csv,noheader -i 1,2)
    echo "$(date -Is) begin $label $engine; gpu1/2 apps: [${apps}]" >> $O/runner.log
    env -u SHELLOPTS bash $O/final.sh "$label" "$engine"
    rc=$(cat $O/DONE-$label 2>/dev/null)
    echo "$(date -Is) end $label rc=$rc fault=$([ -e $O/FAULT-$label ] && echo 1 || echo 0) $(grep -E 'prime_wall_s|client_failures|xid_after' $O/$label.meta | tr '\n' ' ')" >> $O/runner.log
    [ -e $O/FAULT-$label ] && { echo "$(date -Is) stop after $label (fault)" >> $O/runner.log; touch $O/SESSION-STOPPED; break; }
done
echo "$(date -Is) restoring production" >> $O/runner.log
env -u SHELLOPTS model-cli stop >> $O/runner.log 2>&1
env -u SHELLOPTS model-cli switch dsv41-flash-rust >> $O/runner.log 2>&1
echo "$(date -Is) session done; $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/SESSION-DONE
