#!/bin/bash
cd /home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/e3-e4-20261205
until [ -e DONE-C4 ]; do sleep 30; done
echo "$(date -Is) end C4 rc=$(cat DONE-C4) $([ -e FAULT-C4 ] && echo FAULT) | $(python3 -I check.py . C4)" >> runner.log
[ -e FAULT-C4 ] && { source /home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/harness/lib.sh; restore_production; touch SESSION-DONE; exit 1; }
env -u SHELLOPTS bash session.sh  "M2:coding,WT=arena,DS4_IMAGE=ds4-flash-rs:arena-v2-20261205,DS4_DECODE_ARENA=2,DS4_DECODE_ARENA_MIB=128,CHECK=--arena2"  "C5:coding,WT=arena,DS4_IMAGE=ds4-flash-rs:arena-v2-20261205,DS4_DECODE_ARENA=0"  "EC:essay,WT=arena,DS4_IMAGE=ds4-flash-rs:arena-v2-20261205,DS4_DECODE_ARENA=0"  "EM:essay,WT=arena,DS4_IMAGE=ds4-flash-rs:arena-v2-20261205,DS4_DECODE_ARENA=2,DS4_DECODE_ARENA_MIB=128,CHECK=--arena2"  "NM:needle,WT=arena,DS4_IMAGE=ds4-flash-rs:arena-v2-20261205,DS4_DECODE_ARENA=2,DS4_DECODE_ARENA_MIB=128,CHECK=--arena2"
