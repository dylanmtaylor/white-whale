#!/bin/bash
# r82 (N): nsys light prime captures (kind primens: DS4_NVTX=1, nsys-light.yml -> /tmp/r82/nsys, windows CAPS from six
# prefilling: 20:8 100:8 188:14 for C; the flag arms the same, X1 / X6 scaled to their shorter prime) with
# DS4_PREFILL_TIMING=1 (nsys_prefill.py chunk windows) and DS4_PROMPT_ORDER=rr. NC = control, NX1 = index v2 ($IDX),
# NX2 = PEER_WORK, NX3 = STORE_ASYNC, NX4 = ENGRAM_SLICED. Production restored at the end. usage: IDX=1|2 run_n.sh
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r82-20261208
: "${IDX:?IDX=1|2}"
B="WT=/tmp/ds4-r82,DS4_IMAGE=ds4-flash-rs:tp2-r82-cand-20261208,DS4_PREFILL_TIMING=1,DS4_PROMPT_ORDER=rr"
echo "$(date -Is) N session start IDX=$IDX xid=$(journalctl -k -b 2>/dev/null | grep -ci xid)" >> $O/runner.log
CAPS="20:8 100:8 188:14" NO_RESTORE=1 env -u SHELLOPTS bash $O/session.sh "NC:primens,$B,CHECK=--off" "NX2:primens,$B,DS4_PROMPT_PEER_WORK=1,CHECK=--off" \
  "NX3:primens,$B,DS4_PREFIX_STORE_ASYNC=1,CHECK=--off" "NX4:primens,$B,DS4_ENGRAM_RETURN_SLICED=1,CHECK=--off"
[ -e $O/SESSION-STOPPED ] && exit 1
CAPS="18:8 91:8 171:14" NO_RESTORE=${NO_RESTORE:-0} env -u SHELLOPTS bash $O/session.sh "NX1:primens,$B,DS4_PROMPT_INDEX_V2=$IDX,CHECK=--off"
mv $O/SESSION-DONE $O/N-DONE 2>/dev/null
