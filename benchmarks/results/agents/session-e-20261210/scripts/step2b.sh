#!/bin/bash
export ARMDIR=/home/theo/llm/white-whale/benchmarks/results/agents/session-e-20261210/ident
A=/tmp/sesse/app_arm.sh
$A g-off '{}' planning 0
$A g-exact '{"WW_SPEC_ACCEPT":"exact"}' planning 0
$A g-tt0 '{"WW_THINKING_TEMPERATURE":"0"}' planning 0
echo DONE >> $ARMDIR/arms.log
