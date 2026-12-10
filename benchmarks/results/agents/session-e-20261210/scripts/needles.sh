#!/bin/bash
# needles.sh LABEL SETJSON STYLE: needles 100k + 400k (+100k 2k budget) as quality.sh
L=$1; S=$2; STYLE=$3; G=${QDIR:?}; mkdir -p $G; R=/home/theo/llm/white-whale
python3 /tmp/sesse/ww.py flags "$S" > $G/n-$L.flags.json || exit 4
st=(); [ "$STYLE" != none ] && st=(--think-style $STYLE)
python3 $R/tools/needles.py --base http://127.0.0.1:8001 --seed 3901 --words 32000 "${st[@]}" > $G/n-$L-100k.jsonl 2>&1
python3 $R/tools/needles.py --base http://127.0.0.1:8001 --seed 4102 --words 127000 "${st[@]}" > $G/n-$L-400k.jsonl 2>&1
python3 $R/tools/needles.py --base http://127.0.0.1:8001 --seed 3901 --words 32000 --max-tokens 2000 "${st[@]}" > $G/n-$L-100k-2k.jsonl 2>&1
for f in 100k 400k 100k-2k; do echo "$(date +%T) $L needles $f: $(grep summary $G/n-$L-$f.jsonl)" >> $G/q.log; done
