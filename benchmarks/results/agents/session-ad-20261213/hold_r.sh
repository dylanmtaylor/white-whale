#!/bin/bash
# Session AD step 5, restore fixture round on white-whale:4c1fe9e (held cold boot, emptied private tier, PRIME=none,
# production.env = WW_PREFIX_QUEUE_PIN=1 + async restores, harness pins, WW_TIMING_RESTORES=1). Session AC's
# hold_arm.sh steps (essays pass 1 / pass 2 / P3a / P3b, C6 guard = r82 digests A1), then:
#   B1  six-agent cold burst: six new cold ~401k contexts (SEED 5151) + one wave (each agent's next turn restores)
#   B2  WW_PREFIX_PERSIST_MIB=1 + WW_PREFIX_PERSIST_QUEUE=1 via /admin/flags, a second cold burst (SEED 6161): writes
#       must still complete through the retry (persist counters after an idle wait); flags reset
#   graceful stop: docker stop -t 240 of the engine (SIGTERM, as tools/ww down): exit code, stop time, no
#       `engine down` line; then RELEASE.
D=$1; ARM=$2
. "$(dirname "$0")/common.sh"
O=$D/runs; mkdir -p "$O"
E=$O/essays; mkdir -p "$E"
essay() { run "$1" env -u SHELLOPTS SERVER=external WORDS=127000 WAVES="$2" SEED="${3:-4242}" WW_BENCH_OUT="$E" WW_SESSION_DIR="$E" \
    timeout 590 bash "$ROOT/benchmarks/harness/long_ctx.sh" "$ARM-$1"; }
pd() { metrics | python3 -I -c 'import json,sys; m=json.load(sys.stdin); d=m.get("prefix_disk_io") or {}; a=m.get("prefix_restore_async") or {}; t=m.get("prefix_tier") or {}; print("disk_io", {k: d.get(k) for k in ("persist_accepted","persist_finished","persist_refused","persist_panicked","persist_failed","persist_given_up","persist_overflow","persist_deferred_written","persist_deferred_dropped","peak_persist_pending_bytes","persist_pending_bytes")}, "async", {k: a.get(k) for k in ("started","landed","failed","consumed","unused","stale","panicked","sync_reads")}, "tier", {k: t.get(k) for k in ("ram_entries","disk_entries","ram_bytes","disk_bytes","tmp_files_removed")})'; }
wait_hold; xid_check "at hold start"
log "holding $ARM; /home free $(df -h --output=avail /home | tail -1)"
acurl -m 30 "$B/admin/flags" > "$O/flags-boot.json"
metrics > "$O/metrics-boot.json"
python3 -I - "$B" > "$O/warmup.json" 2>&1 <<'PY'
import json, sys, urllib.request, os
sys.path.insert(0, "/home/theo/llm/white-whale/tools"); import ww_env
b = sys.argv[1].rstrip("/")
body = {"model": ww_env.model_id(), "max_tokens": 64, "temperature": 0, "messages": [{"role": "user", "content": "Say hello in five words."}]}
r = urllib.request.Request(b + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", **ww_env.auth_headers(os.environ["API_KEY"])})
print(json.dumps(json.load(urllib.request.urlopen(r, timeout=300)).get("usage")))
PY
log "warm-up rc=$?"
essay 400k 2
log "after p1: $(pd)"
essay 400k2 2
log "after p2: $(pd)"
essay p3a 0
essay p3b 0
cd "$ROOT/tools" || exit 9
run c6 timeout 590 uv run -q --with tokenizers==0.22.2 python long_decode.py --histories ../benchmarks/results/agents/vllm-gap-coding-20261205/histories.json --clients 6 --output 768 --rounds 2 --base "$B"
log "after c6: $(pd)"
docker logs -t white-whale-bench 2>&1 | grep -E 'prefix tier=|prefix grid restore=|"event":"kv_restore"|prefill tokens=4|prefix async|discarding' > "$O/restores.log"
metrics > "$O/metrics-fixture-end.json"
essay b1 1 5151
log "after B1 burst: $(pd)"
sleep 30; log "B1 +30 s: $(pd)"
metrics > "$O/metrics-b1-end.json"
flip b2 "B2:WW_PREFIX_PERSIST_MIB=1,WW_PREFIX_PERSIST_QUEUE=1"
essay b2 1 6161
log "after B2 burst: $(pd)"
for i in 1 2 3 4; do sleep 30; log "B2 +$((30 * i)) s: $(pd)"; done
metrics > "$O/metrics-b2-end.json"
flip b2end C
docker logs -t white-whale-bench 2>&1 | grep -E 'prefix tier=|prefix grid restore=|"event":"kv_restore"|prefill tokens=4|prefix async|discarding|persist' > "$O/restores-all.log"
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout|engine down' | head -20 > "$O/fatal-grep.txt"
log "fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
# Graceful stop (SIGTERM, 240 s grace as tools/ww down / compose stop_grace_period).
docker logs white-whale-bench 2>&1 | gzip > "$O/server-before-stop.log.gz"
t0=$(date +%s)
docker stop -t 240 white-whale-bench > /dev/null 2>&1
log "graceful stop: $(( $(date +%s) - t0 )) s, exit code $(docker inspect -f '{{.State.ExitCode}}' white-whale-bench 2>&1), OOMKilled $(docker inspect -f '{{.State.OOMKilled}}' white-whale-bench 2>&1)"
docker logs -t white-whale-bench 2>&1 | tail -25 > "$O/stop-tail.log"
log "stop tail: 'engine down' $(grep -c 'engine down' "$O/stop-tail.log"); $(tail -6 "$O/stop-tail.log" | cut -c1-200 | tr '\n' '|')"
docker logs white-whale-bench 2>&1 | gzip > "$O/server.log.gz"
touch "$O/ALL-DONE"
release "all runs done" 0
