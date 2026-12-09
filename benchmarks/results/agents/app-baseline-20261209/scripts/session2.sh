#!/bin/bash
# Session B steps 2 (app baseline, probe boot) and 3 (trace boot). Run from /tmp/ww-main-b.
# As run on 2026-12-09 (paths are the session's /tmp paths; the outputs are copied to ../app).
cd /tmp/ww-main-b || exit 1
export WW_IMAGE=white-whale:da0c298 WW_BENCH_OUT=/tmp/ww-b/app
source benchmarks/harness/lib.sh
O=$WW_BENCH_OUT
T=threejs-configurator,fastapi-todo,rust-cli
LOG="docker logs -t --since {since} white-whale-bench"
ts() { echo "$1 $(date +%s)" | tee -a $O/times.txt; }
cleanup() { ts cleanup; save_log final; server_down; restore_production; ts restored; }
trap cleanup EXIT
trap 'exit 130' INT TERM
journalctl -k --no-pager | grep -c Xid > $O/xid-before.txt
ts boot1
server_up WW_SPEC_PROBE=1 || { echo BOOT-FAIL; exit 2; }
ts serving1
python3 tools/app_build.py --require-probe --tasks rust-cli --history 0 --max-tokens 16 --requests-per-turn 1 \
  --tool-delay 0 > $O/precheck.jsonl 2> $O/precheck.err || { echo "engine has no spec_probe counters"; exit 1; }
curl -s -H "Authorization: Bearer $API_KEY" $BASE/metrics > $O/metrics-precheck.json
ts prime
python3 tools/app_build.py --require-probe --tasks $T --log-cmd "$LOG" --transcripts $O/tr0 > $O/prime.jsonl 2> $O/prime.err
for i in 1 2; do ts c1-$i
  python3 tools/app_build.py --require-probe --tasks $T --log-cmd "$LOG" --transcripts $O/tr$i > $O/c1-$i.jsonl 2> $O/c1-$i.err; done
for e in low max; do ts effort-$e
  python3 tools/app_build.py --require-probe --tasks $T --effort $e --log-cmd "$LOG" > $O/effort-$e.jsonl 2> $O/effort-$e.err; done
for c in 2 3; do ts c$c
  python3 tools/app_build.py --tasks $T --clients $c --log-cmd "$LOG" > $O/c$c.jsonl 2> $O/c$c.err; done
ts quality
EFFORT=low SERVER=external env -u SHELLOPTS bash benchmarks/harness/quality.sh effort-low > $O/quality.out 2>&1
ts quality-end
save_log probe-boot
journalctl -k --no-pager | grep -c Xid > $O/xid-mid.txt
ts boot2
server_up WW_SPEC_PROBE=1 WW_CONFIDENCE_POLICY=none/none WW_CONFIDENCE_THRESHOLD=0 WW_CONFIDENCE_TRACE=1 || { echo BOOT2-FAIL; exit 2; }
ts serving2
python3 tools/app_build.py --tasks $T --log-cmd "$LOG" --transcripts $O/trace-tr > $O/trace.jsonl 2> $O/trace.err
docker logs -t $SERVICE > $O/trace.server.log 2>&1
ts trace-end
journalctl -k --no-pager | grep -c Xid > $O/xid-after.txt
