#!/bin/bash
# session.sh <label:kind,WT=..,DS4_IMAGE=img[,ENV=VAL...][,CHECK=opt[:arg]...]>...  (r72: lazy spec may print SKIP; r71: '@file' lazy specs; r70 2026-12-06, from r69/R4-1/R3-4a; P* arms stop on a check failure) runs arms in order; after each arm
# runs check.py (identity gates; CHECK= tokens become its options, ':' -> ' '); stops on any fault, failure or check
# failure; restores production (model-cli switch dsv41-flash-rust) at the end either way.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r72-20261206
export DS4_BENCH_OUT=$O
source /home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/harness/lib.sh
rm -f $O/SESSION-DONE $O/SESSION-STOPPED
for spec in "$@"; do
    # r71: a spec '@<file>' is read when the arm is reached (its file is written by pick-x4.py from earlier arms).
    # r72: pick-x3.py prints the X3 spec or SKIP (no C6 forward regression in X1/X2).
    case $spec in @*) f=${spec#@}; python3 -I $O/pick-x3.py $O > $f 2>> $O/runner.log; spec=$(cat $f); echo "$(date -Is) lazy spec $spec" >> $O/runner.log;; esac
    [ "$spec" = SKIP ] && { echo "$(date -Is) skip lazy arm" >> $O/runner.log; continue; }
    label=${spec%%:*}; rest=${spec#*:}
    args=(); chk=()
    for tok in ${rest//,/ }; do case $tok in CHECK=*) v=${tok#CHECK=}; chk+=(${v//:/ });; *) args+=("$tok");; esac; done
    echo "$(date -Is) begin $label ${args[*]} check=${chk[*]}" >> $O/runner.log
    env -u SHELLOPTS bash $O/arm.sh "$label" "${args[@]}"
    rc=$(cat $O/DONE-$label)
    [ -e $O/FAULT-$label ] && rc=fault
    # R4-1: a hash/counter check failure is recorded but does not stop the session (the TP-off prompt path may
    # legitimately change outputs; decode is exact); faults and arm failures still stop it.
    cs=ok; c=$(python3 -I $O/check.py $O $label "${chk[@]}") || cs=FAIL
    echo "$(date -Is) end $label rc=$rc check=$cs $(grep -o 'prime_wall_s=[0-9.]*' $O/$label.meta) | $c" >> $O/runner.log
    # r69: a poison arm (label P*) also stops the session on a check failure (poison report, poison_checked=0, hashes).
    case $label in P*) [ $cs = ok ] || rc=check;; esac
    [ "$rc" = 0 ] || { echo "$(date -Is) stop after $label" >> $O/runner.log; touch $O/SESSION-STOPPED; break; }
done
echo "$(date -Is) restoring production" >> $O/runner.log
restore_production
echo "$(date -Is) session done; $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $O/runner.log
touch $O/SESSION-DONE
