#!/bin/bash
cd /home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/e3-e4-20261205
until [ -e DONE-IT2 ]; do sleep 30; done
L=IT2.server.log.gz
other=$(zcat $L | grep -c -E 'error 700|terminating worker|illegal memory|Could not retire|LSE writes|Warp MMU|engine marked unavailable|held by the other two-home thread|two-home helper thread exited')
ok=1; [ "$other" = 0 ] && grep -q 'xid_after=17' IT2.meta && grep -q 'cores_copied=0' IT2.meta && grep -q 'client_rc=0' IT2.meta && grep -q '^rc=0' IT2.meta || ok=0
echo "$(date -Is) end IT2 rc=$(cat DONE-IT2) other_fatal=$other ok=$ok | $(python3 -I check.py . IT2 --noA1)" >> runner.log
if [ $ok = 1 ]; then rm -f FAULT-IT2; else source /home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/harness/lib.sh; restore_production; touch SESSION-DONE; exit 1; fi
env -u SHELLOPTS bash session.sh  "IT2T:ident,WT=twohome,DS4_IMAGE=ds4-flash-rs:two-home-threads-20261205,DS4_HOMES=2,DS4_HOMES_THREADS=1,CHECK=--noA1:--ref:IT2:--homes-threads"  "IS:ident,WT=twohome,DS4_IMAGE=ds4-flash-rs:two-home-threads-20261205,CHECK=--noA1"  "S1:coding,WT=twohome,DS4_IMAGE=ds4-flash-rs:two-home-threads-20261205"  "T2:coding,WT=twohome,DS4_IMAGE=ds4-flash-rs:two-home-threads-20261205,DS4_HOMES=2,CHECK=--noA1:--ref:IT2"  "T2T1:coding,WT=twohome,DS4_IMAGE=ds4-flash-rs:two-home-threads-20261205,DS4_HOMES=2,DS4_HOMES_THREADS=1,CHECK=--noA1:--ref:T2:--homes-threads"  "S2:coding,WT=twohome,DS4_IMAGE=ds4-flash-rs:two-home-threads-20261205"  "T2T2:coding,WT=twohome,DS4_IMAGE=ds4-flash-rs:two-home-threads-20261205,DS4_HOMES=2,DS4_HOMES_THREADS=1,CHECK=--noA1:--ref:T2:--homes-threads"  "S3:coding,WT=twohome,DS4_IMAGE=ds4-flash-rs:two-home-threads-20261205"
