#!/bin/bash
# waits for identity arms, aborts on mismatch, then thinking temperature + think style + lenient app arms
R=/home/theo/llm/white-whale/benchmarks/results/agents/session-e-20261210
until grep -q DONE $R/ident/arms.log; do sleep 20; done
for L in g-off g-exact g-tt0; do
  h=$(python3 -c "import json;print([json.loads(l) for l in open('$R/ident/$L.jsonl') if l.strip() and json.loads(l).get('summary')][-1]['sha256'][:12])")
  echo "$L $h" >> $R/ident/arms.log
  [ "$h" = 2bb91304ddcd ] || { echo "IDENTITY FAIL $L" >> $R/ident/arms.log; exit 3; }
done
echo "IDENTITY OK" >> $R/ident/arms.log
A=/tmp/sesse/app_arm.sh
export ARMDIR=$R/ttemp
$A U1 '{}' planning 1
$A T6 '{"WW_THINKING_TEMPERATURE":"0.6"}' planning 1
$A T3 '{"WW_THINKING_TEMPERATURE":"0.3"}' planning 1
$A T0 '{"WW_THINKING_TEMPERATURE":"0"}' planning 1
$A U2 '{}' planning 1
echo DONE >> $ARMDIR/arms.log
export ARMDIR=$R/style
$A S-terse '{}' planning 1 --think-style terse
$A S-terse-g '{}' planning 0 --think-style terse
echo DONE >> $ARMDIR/arms.log
export ARMDIR=$R/lenient
$A G '{"WW_SPEC_ACCEPT":"exact","WW_SPEC_SAMPLING":""}' planning 1
$A T9 '{"WW_SPEC_ACCEPT":"typical","WW_SPEC_ACCEPT_EPS":"0.09","WW_SPEC_ACCEPT_DELTA":"0.3"}' planning 1
$A T5 '{"WW_SPEC_ACCEPT":"typical","WW_SPEC_ACCEPT_EPS":"0.05","WW_SPEC_ACCEPT_DELTA":"0.2"}' planning 1
$A E2 '{"WW_SPEC_ACCEPT":"exact"}' planning 1
$A T9-g '{"WW_SPEC_ACCEPT":"typical","WW_SPEC_ACCEPT_EPS":"0.09","WW_SPEC_ACCEPT_DELTA":"0.3"}' planning 0
$A E-def1 '{"WW_SPEC_ACCEPT":"exact"}' default 1
$A T9-def '{"WW_SPEC_ACCEPT":"typical","WW_SPEC_ACCEPT_EPS":"0.09","WW_SPEC_ACCEPT_DELTA":"0.3"}' default 1
$A T5-def '{"WW_SPEC_ACCEPT":"typical","WW_SPEC_ACCEPT_EPS":"0.05","WW_SPEC_ACCEPT_DELTA":"0.2"}' default 1
$A E-def2 '{"WW_SPEC_ACCEPT":"exact"}' default 1
echo DONE >> $ARMDIR/arms.log
