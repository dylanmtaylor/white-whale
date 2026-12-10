#!/bin/bash
# gsm.sh LABEL SETJSON: GSM8K-200, T=1, seeds 20261210+i, thinking off, OpenAI route on the held engine
L=$1; S=$2; G=/home/theo/llm/white-whale/benchmarks/results/agents/session-c-20261210/gates
python3 /tmp/sessd/ww.py flags "$S" > $G/gsm-$L.flags.json || exit 4
python3 /tmp/sessd/ww.py metrics $G/gsm-$L.m0.json
K=$(grep -E '^(WW_API_KEY|LITELLM_MASTER_KEY)=' ~/llm/models/.env | head -1 | cut -d= -f2-)
EVALDATA=/home/theo/dsv41-evaldata API_KEY=$K PORT=8001 SERVED_MODEL=deepseek-flash TEMP=1 SEED=20261210 SKIP_HE=1 N_GSM=200 CONC=4 OUT=$G/gsm-$L.jsonl \
  python3 /home/theo/llm/patches/dsv41-bench/quality_probe_sandboxed.py > $G/gsm-$L.log 2>&1
echo "rc=$?" >> $G/gsm-$L.log
python3 /tmp/sessd/ww.py metrics $G/gsm-$L.m1.json
