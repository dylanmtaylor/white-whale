#!/bin/bash
# Session F A: on the held engine: greedy identity (tau unset / 0.7), then T=1 arms C X0.9 X0.7 C on planning then default.
R=/home/theo/llm/white-whale/benchmarks/results/agents/session-f-20261210
until [ -e $R/wb1/HOLDING ]; do [ -e $R/step0/DONE ] && { echo "no hold" >> $R/a1.log; exit 2; }; sleep 20; done
A=/tmp/sessf/app_arm.sh
export ARMDIR=$R/ident
$A g-off '{}' planning 0
$A g-x07 '{"WW_SPEC_SAMPLING_ADAPTIVE_TAU":"0.7"}' planning 0
for L in g-off g-x07; do
  h=$(python3 -c "import json;print([json.loads(l) for l in open('$R/ident/$L.jsonl') if l.strip() and json.loads(l).get('summary')][-1]['sha256'][:12])")
  echo "$L $h" >> $ARMDIR/arms.log
  [ "$h" = 2bb91304ddcd ] || { echo "IDENTITY FAIL $L" >> $ARMDIR/arms.log; exit 3; }
done
echo "IDENTITY OK" >> $ARMDIR/arms.log; echo DONE >> $ARMDIR/arms.log
grep -q "test result: ok" $R/step0/test-sampling.log && ! grep -q "FAILED\|panicked" $R/step0/test-sampling.log || { echo "KERNEL TEST NOT PASSED: adaptive arms skipped" >> $R/a1.log; exit 4; }
export ARMDIR=$R/arms SEEDBASE=20261210
for S in planning default; do
  s=${S:0:4}
  $A C1-$s '{}' $S 1
  $A X09-$s '{"WW_SPEC_SAMPLING_ADAPTIVE_TAU":"0.9"}' $S 1
  $A X07-$s '{"WW_SPEC_SAMPLING_ADAPTIVE_TAU":"0.7"}' $S 1
  $A C2-$s '{}' $S 1
done
echo DONE >> $ARMDIR/arms.log
