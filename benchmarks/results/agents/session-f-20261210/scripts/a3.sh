#!/bin/bash
# Session F: after the second pass, an independent-seed distribution arm (X0.9 seeds 200000..) tested against dist-c,
# then release the hold; when production is restored, start B.
R=/home/theo/llm/white-whale/benchmarks/results/agents/session-f-20261210
until grep -q DONE $R/arms2/arms.log 2>/dev/null; do sleep 20; done
G=$R/gates; W=/home/theo/llm/white-whale
P="Write five random, unrelated English words separated by commas. No other text."
python3 $W/tools/spec_dist_gate.py collect --label x09i --set '{"WW_SPEC_SAMPLING": "1", "WW_SPEC_SAMPLING_ADAPTIVE_TAU": "0.9"}' --prompt "$P" --seed0 200000 --out $G/dist-x09i.jsonl >> $G/dist.log 2>&1
(cd $W && uv run --with tokenizers==0.22.2 python3 tools/spec_dist_gate.py test $G/dist-c.jsonl $G/dist-x09i.jsonl > $G/dist2-test.json 2> $G/dist2-test.err); echo "test2 rc=$?" >> $G/dist.log
touch $R/wb1/RELEASE
until [ -e $R/step0/DONE ]; do sleep 10; done
echo "$(date +%T) A done, starting B" >> $R/a3.log
env -u SHELLOPTS bash /tmp/sessf/b.sh > /tmp/sessf/b.out 2>&1
echo "$(date +%T) B rc=$?" >> $R/a3.log
