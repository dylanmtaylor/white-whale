#!/bin/bash
R=/home/theo/llm/white-whale/benchmarks/results/agents/session-e-20261210
until grep -q DONE $R/lenient/arms.log 2>/dev/null; do sleep 30; done
export QDIR=$R/quality
tok() { python3 -c "import json;print([json.loads(l) for l in open('$1') if l.strip() and json.loads(l).get('summary')][-1]['decode_tok_s'])"; }
T9='{"WW_SPEC_ACCEPT":"typical","WW_SPEC_ACCEPT_EPS":"0.09","WW_SPEC_ACCEPT_DELTA":"0.3"}'
T5='{"WW_SPEC_ACCEPT":"typical","WW_SPEC_ACCEPT_EPS":"0.05","WW_SPEC_ACCEPT_DELTA":"0.2"}'
/tmp/sesse/gsm.sh ctrl '{}' none 1
/tmp/sesse/gsm.sh tt0 '{"WW_THINKING_TEMPERATURE":"0"}' none 0
/tmp/sesse/gsm.sh terse '{}' terse 1
/tmp/sesse/gsm.sh typ9 "$T9" none 1
a=$(tok $R/lenient/T9.jsonl); b=$(tok $R/lenient/T5.jsonl); echo "typical pick: T9 $a T5 $b" >> $QDIR/q.log
if python3 -c "import sys; sys.exit(0 if $b > $a else 1)"; then /tmp/sesse/gsm.sh typ5 "$T5" none 1; fi
/tmp/sesse/needles.sh ctrl '{}' none
/tmp/sesse/needles.sh tt0 '{"WW_THINKING_TEMPERATURE":"0"}' none
/tmp/sesse/needles.sh tt3 '{"WW_THINKING_TEMPERATURE":"0.3"}' none
/tmp/sesse/needles.sh terse '{}' terse
/tmp/sesse/needles.sh typ9 "$T9" none
if python3 -c "import sys; sys.exit(0 if $b > $a else 1)"; then /tmp/sesse/needles.sh typ5 "$T5" none; fi
# thinking temperature: second pass of the fastest arm
best=$(for L in T6 T3 T0; do echo "$(tok $R/ttemp/$L.jsonl) $L"; done | sort -rn | head -1 | awk '{print $2}')
case $best in T6) v=0.6;; T3) v=0.3;; T0) v=0;; esac
echo "ttemp best $best" >> $QDIR/q.log
ARMDIR=$R/ttemp /tmp/sesse/app_arm.sh ${best}b "{\"WW_THINKING_TEMPERATURE\":\"$v\"}" planning 1
ARMDIR=$R/ttemp /tmp/sesse/app_arm.sh U3 '{}' planning 1
echo DONE >> $QDIR/q.log
