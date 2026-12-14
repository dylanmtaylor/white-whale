#!/bin/bash
# Session F C follow-up: identity attribution. One cold boot of the ilv image (interleave off at boot), planning C3 on the
# default history seed with the flag off (control, vs session D's 6a67ed038993), then X1024 flipped on, same prompts.
R=/home/theo/llm/white-whale/benchmarks/results/agents/session-f-20261210
export WW_IMAGE=white-whale:ilv-916c417 WW_BENCH_OUT=$R/ilv2
cd /home/theo/llm/white-whale
source benchmarks/harness/lib.sh
D=$OUT; H=/tmp/sessf/ww.py; W=/tmp/ww-ilv-f
note() { echo "$(date -Is) $*" | tee -a "$D/runner.log"; }
xid() { journalctl -k --no-pager | grep -c 'NVRM: Xid'; }
on_exit() { local rc=$?; trap - EXIT
  docker ps -aq -f "name=^$SERVICE\$" | grep -q . && { docker logs -t "$SERVICE" 2>&1 | gzip > $D/server.log.gz; server_down; }
  rm -rf "$D/prefix-scratch"; note "restoring production"; restore_production; production_running || note "RESTORE FAILED"
  note "end rc=$rc xid=$(xid) disk=$(df -h /home | awk 'NR==2{print $4}')"; echo $rc > $D/DONE; }
trap on_exit EXIT
exec 9>>/tmp/ds4-gpu-job.lock; flock -w 60 9 || { note "GPU lock held"; exit 2; }
avail=$(df -BG /home | awk 'NR==2{gsub("G","",$4); print $4}'); [ "$avail" -ge 80 ] || { note "ABORT disk ${avail}G"; exit 5; }
note "start xid=$(xid)"
server_up || { note "boot failed"; exit 3; }
arm() { local L=$1 S=$2
  python3 $H flags "$S" > $D/$L.flags.json || { note "$L flag error"; return 4; }
  python3 $H metrics $D/$L.m0.json; local since=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  python3 $W/tools/app_build.py --tasks planning --clients 3 --transcripts $D/$L-tr \
    --log-cmd 'docker logs -t --since {since} white-whale-bench' > $D/$L.jsonl 2> $D/$L.err
  note "$L rc=$? xid=$(xid)"; python3 $H metrics $D/$L.m1.json
  docker logs -t --since $since white-whale-bench 2>&1 | gzip > $D/$L.engine.log.gz; }
arm C-id '{}'
arm X1024-id2 '{"WW_PREFILL_INTERLEAVE":"1","WW_PREFILL_INTERLEAVE_ROWS":"1024"}'
exit 0
