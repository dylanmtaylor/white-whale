#!/bin/bash
# gate.sh <arm-spec>...: r73 adds --pairs to the ledger; r72 adds kstats.py (hop / producer kernel counts and durations per step); r70 (from r69) nsys light-trace gate boots (kind gate: DS4_NVTX=1, cold 404k prime, C6 --rounds 2 with a 6 s
# capture 3 s into wave 1, C1 --rounds 2 with a 2.5 s capture 0.4 s into wave 1). Then exports each capture to /tmp/r73-nsys
# (SQLite, never committed: captures embed the container env), moves the .nsys-rep there too, and runs nsys_idle_ledger.py.
# Example: gate.sh "GC:gate,$C" "GE:gate,$C,DS4_EARLY_STAGING=1"
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r73-20261207
N=/tmp/r73-nsys; mkdir -p $N
NS=/opt/nvidia/nsight-systems/2026.5.2/bin/nsys
L=/tmp/ds4-r73/benchmarks/harness/analysis/nsys_idle_ledger.py
rm -f $O/GATE-DONE
env -u SHELLOPTS bash $O/session.sh "$@"
for spec in "$@"; do
  label=${spec%%:*}
  for c in c6 c1; do
    f=$O/$label-$c.nsys-rep; [ -e $f ] || continue
    mv $f $N/
    $NS export --type sqlite --force-overwrite true -o $N/$label-$c.sqlite $N/$label-$c.nsys-rep > $N/$label-$c.export.log 2>&1
    python3 $L $N/$label-$c.sqlite --layers --pairs --top 16 --json $O/$label-$c.idle-ledger.json > $O/$label-$c.idle-ledger.txt 2>&1
    python3 -I $O/kstats.py $N/$label-$c.sqlite > $O/$label-$c.kstats.json 2>&1
  done
done
touch $O/GATE-DONE
