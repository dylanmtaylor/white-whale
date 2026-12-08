#!/bin/bash
# cmp_gate.sh <control> <arm>: family ms per step side by side (C6, C1) + critical path / kernels / host on the path.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r77-20261207
for p in c6 c1; do echo "== $p  $1 vs $2"
  if grep -q 'sum' $O/$2-$p.gate.txt 2>/dev/null; then paste <(sed -n 3,22p $O/$1-$p.gate.txt) <(sed -n 3,22p $O/$2-$p.gate.txt | awk '{print $1}') | awk -F'\t' '{split($1,a," "); printf "%s\t%s\t%+.2f\n",$1,$2,$2-a[1]}'
  else echo "   $2-$p: capture empty"; fi
  grep -hE 'critical path per step|kernels on the path|host on the path' $O/$1-$p.ledger.txt $O/$2-$p.ledger.txt 2>/dev/null | grep -v Traceback
done
