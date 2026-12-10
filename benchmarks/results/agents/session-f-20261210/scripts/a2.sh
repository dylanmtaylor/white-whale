#!/bin/bash
# Session F A part 2 (held engine): distribution gate C vs X0.9 (high-entropy prompt, same seeds 100000.. both arms),
# then a second default-set pass C3 / X09b / C4 with a second seed base (20261211).
R=/home/theo/llm/white-whale/benchmarks/results/agents/session-f-20261210
until grep -q DONE $R/arms/arms.log; do sleep 20; done
G=$R/gates; mkdir -p $G; W=/home/theo/llm/white-whale
P="Write five random, unrelated English words separated by commas. No other text."
python3 $W/tools/spec_dist_gate.py collect --label c --set '{"WW_SPEC_SAMPLING": "1"}' --prompt "$P" --seed0 100000 --out $G/dist-c.jsonl >> $G/dist.log 2>&1
python3 $W/tools/spec_dist_gate.py collect --label x09 --set '{"WW_SPEC_SAMPLING": "1", "WW_SPEC_SAMPLING_ADAPTIVE_TAU": "0.9"}' --prompt "$P" --seed0 100000 --out $G/dist-x09.jsonl >> $G/dist.log 2>&1
python3 /tmp/sessf/ww.py metrics $G/dist.m1.json
(cd $W && uv run --with tokenizers==0.22.2 python3 tools/spec_dist_gate.py test $G/dist-c.jsonl $G/dist-x09.jsonl > $G/dist-test.json 2> $G/dist-test.err); echo "test rc=$?" >> $G/dist.log
A=/tmp/sessf/app_arm.sh
export ARMDIR=$R/arms2 SEEDBASE=20261211
$A C3-defa '{}' default 1
$A X09b-defa '{"WW_SPEC_SAMPLING_ADAPTIVE_TAU":"0.9"}' default 1
$A C4-defa '{}' default 1
echo DONE >> $ARMDIR/arms.log
