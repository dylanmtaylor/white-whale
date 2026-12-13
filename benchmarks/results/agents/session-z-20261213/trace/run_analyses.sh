set -u
A=../../../../harness/analysis
for spec in "idle_ledger|nsys_idle_ledger.py NT2.sqlite --pairs" "launch|nsys_launch_ledger.py NT2.sqlite" "drafter|nsys_drafter.py NT2.sqlite" "overlap|nsys_overlap.py NT2.sqlite" "memcpy|nsys_memcpy.py NT2.sqlite" "memcpy-V1|nsys_memcpy.py V1.sqlite" "replay-untraced|nsys_host_replay.py NT2.sqlite --scenario untraced"; do
  n=${spec%%|*}; c=${spec#*|}; f=NT2.$n.txt; [ $n = memcpy-V1 ] && f=V1.memcpy.txt
  echo "$(date -Is) $n start" >> analyses.log
  timeout 900 nice -n 10 python3 -I $A/$c > $f 2>&1; echo "$(date -Is) $n rc=$?" >> analyses.log
done
echo ALLDONE >> analyses.log
