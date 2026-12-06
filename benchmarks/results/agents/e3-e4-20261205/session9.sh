#!/bin/bash
cd /home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/e3-e4-20261205
until [ -e SESSION-DONE ]; do sleep 30; done
rm -f SESSION-DONE
env -u SHELLOPTS bash session.sh  "S1:coding,WT=twohome,DS4_IMAGE=ds4-flash-rs:two-home-threads-20261205"  "T2:coding,WT=twohome,DS4_IMAGE=ds4-flash-rs:two-home-threads-20261205,DS4_HOMES=2,CHECK=--noA1"  "T2T1:coding,WT=twohome,DS4_IMAGE=ds4-flash-rs:two-home-threads-20261205,DS4_HOMES=2,DS4_HOMES_THREADS=1,CHECK=--noA1:--homes-threads"  "S2:coding,WT=twohome,DS4_IMAGE=ds4-flash-rs:two-home-threads-20261205"  "NT:nsys,WT=twohome,DS4_IMAGE=ds4-flash-rs:two-home-threads-20261205,DS4_HOMES=2,DS4_HOMES_THREADS=1,CHECK=--noA1:--homes-threads"
