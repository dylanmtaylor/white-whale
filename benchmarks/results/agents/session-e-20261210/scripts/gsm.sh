#!/bin/bash
# gsm.sh LABEL SETJSON STYLE(none|terse) HE(0|1): GSM8K-200 (+HumanEval-164 if HE=1), thinking ON, T=1, SEED=20261210+i
L=$1; S=$2; STYLE=$3; HE=$4; G=${QDIR:?}; mkdir -p $G
python3 /tmp/sesse/ww.py flags "$S" > $G/q-$L.flags.json || exit 4
python3 /tmp/sesse/ww.py metrics $G/q-$L.m0.json
K=$(grep -E '^(WW_API_KEY|LITELLM_MASTER_KEY)=' ~/llm/models/.env | head -1 | cut -d= -f2-)
wrap=(); [ "$STYLE" != none ] && wrap=(/home/theo/llm/white-whale/benchmarks/harness/quality_system.py)
skip=1; [ "$HE" = 1 ] && skip=0
echo "$(date +%T) $L start" >> $G/q.log
QUALITY_THINK_STYLE=$STYLE EVALDATA=/home/theo/dsv41-evaldata SANDBOX_IMAGE=dsv41-flash-1017-exl3-3bpw-sm120-lmcache:latest \
  API_KEY=$K PORT=8001 SERVED_MODEL=deepseek-flash TEMP=1 SEED=20261210 THINKING=1 MAX_TOKENS=8192 SKIP_HE=$([ $skip = 1 ] && echo 1 || echo 0) \
  N_GSM=200 CONC=4 OUT=$G/q-$L.jsonl python3 "${wrap[@]}" /home/theo/llm/patches/dsv41-bench/quality_probe_sandboxed.py > $G/q-$L.log 2>&1
echo "rc=$?" >> $G/q-$L.log
python3 /tmp/sesse/ww.py metrics $G/q-$L.m1.json
echo "$(date +%T) $L end $(grep -E 'GSM8K|HumanEval' $G/q-$L.log | tr '\n' ' ') xid=$(journalctl -k --no-pager | grep -c 'NVRM: Xid')" >> $G/q.log
