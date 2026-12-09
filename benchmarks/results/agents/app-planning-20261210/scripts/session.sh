#!/bin/bash
# Session B2 GPU steps 4 (planning set, probe boot) and 5 (trace boot). Run from /tmp/ww-planning (perf/app-planning).
# As run on 2026-12-10 (outputs in /tmp/ww-plan/app, copied to ../app).
cd /tmp/ww-planning || exit 1
export WW_IMAGE=white-whale:da0c298 WW_BENCH_OUT=/tmp/ww-plan/app
source benchmarks/harness/lib.sh
O=$WW_BENCH_OUT
LOG="docker logs -t --since {since} white-whale-bench"
ts() { echo "$1 $(date +%s) $(date +%H:%M:%S)" | tee -a $O/times.txt; }
cleanup() { ts cleanup; save_log final; server_down; restore_production; ts restored; }
trap cleanup EXIT
trap 'exit 130' INT TERM
xid_count > $O/xid-before.txt
ts boot1
server_up WW_SPEC_PROBE=1 || { echo BOOT-FAIL; exit 2; }
ts serving1
python3 tools/app_build.py --require-probe --tasks rust-cli --history 0 --max-tokens 16 --requests-per-turn 1 \
  --tool-delay 0 > $O/precheck.jsonl 2> $O/precheck.err || { echo "engine has no spec_probe counters"; exit 1; }
for i in 1 2; do ts plan-t0-$i
  python3 tools/app_build.py --require-probe --tasks planning --log-cmd "$LOG" --transcripts $O/tr-t0-$i \
    > $O/plan-t0-$i.jsonl 2> $O/plan-t0-$i.err; done
ts plan-t1
python3 tools/app_build.py --require-probe --tasks planning --temperature 1 --log-cmd "$LOG" --transcripts $O/tr-t1 \
  > $O/plan-t1.jsonl 2> $O/plan-t1.err
ts default-t1
python3 tools/app_build.py --require-probe --tasks default --temperature 1 --log-cmd "$LOG" > $O/default-t1.jsonl 2> $O/default-t1.err
ts probe-end
save_log probe-boot
xid_count > $O/xid-mid.txt
ts boot2
server_up WW_SPEC_PROBE=1 WW_CONFIDENCE_POLICY=none/none WW_CONFIDENCE_THRESHOLD=0 WW_CONFIDENCE_TRACE=1 || { echo BOOT2-FAIL; exit 2; }
ts serving2
python3 tools/app_build.py --tasks planning --log-cmd "$LOG" --transcripts $O/trace-tr > $O/trace.jsonl 2> $O/trace.err
docker logs -t $SERVICE > $O/trace.server.log 2>&1
ts trace-end
xid_count > $O/xid-after.txt
