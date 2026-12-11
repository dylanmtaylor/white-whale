#!/bin/bash
# K1 step V1: vLLM as served + forcing processor; v0 dry run, manual hold (GO/ABORT), full replay. Holds the GPU lock.
set -u
R=/home/theo/llm/white-whale
K=$R/benchmarks/results/agents/session-k-20261211/K1
V=$K/V1; W=$K/W
mkdir -p $V
cd $R
python3 benchmarks/harness/drafter_diff/make_compose.py ~/llm/models/dsv41-flash-exl3.yml $V/vllm-force.yml || exit 2
RP="python3 $R/benchmarks/harness/drafter_diff/replay.py --ww-run $W --vllm-base \$BASE"
ARMS="v0|!$RP --out \$O/v0.jsonl --dry-run
hold|!while [ ! -e \$O/GO ] && [ ! -e \$O/ABORT ]; do sleep 5; done
replay|![ -e \$O/GO ] && $RP --out \$O/replay.jsonl"
for i in $(seq 1 60); do flock -n /tmp/ds4-gpu-job.lock true && break; sleep 2; done
VLLM_COMPOSE=$V/vllm-force.yml ARMS="$ARMS" RESTORE=${RESTORE:-1} \
  flock -n /tmp/ds4-gpu-job.lock env -u SHELLOPTS bash benchmarks/harness/vllm_reference.sh $V
echo "vllm_reference rc=$?"
