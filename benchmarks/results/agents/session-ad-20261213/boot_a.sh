#!/bin/bash
# Session AD step 1, boot A: white-whale:4c1fe9e through the production compose path (tools/ww up, compose.yml +
# deploy/profiles/tp2-prefill.yml, production flags) with a SCRATCH prefix tier (shell env overrides the env files).
# Checks: the bind-first starting timeline (ww status every 5 s), no `invalid environment` / `unknown WW_* names`
# line, /admin/flags = production values, the new /metrics blocks, one chat request, then a graceful `tools/ww down`
# (exit 0, no `engine down` line, the prefix flush line). Then the negative boots (G-1): WW_HOT_PIN=true and
# WW_FAULT_EXIT_SECONDS=30s must fail before the model opens (seconds, exit non-zero, port released).
# Leaves production DOWN for the GPU tests that follow (the session driver restores it).
. "$(dirname "$0")/common.sh"
D=$S/A; O=$S/A; mkdir -p "$O"
cd "$ROOT" || exit 2
IMG=white-whale:4c1fe9e
P=$O/prefix-scratch; mkdir -p "$P"
log "boot A: Xid $(xid); production: $(docker ps --format '{{.Names}} {{.Image}}' | grep '^white-whale ' || echo none)"
python3 tools/ww down > "$O/prod-down.txt" 2>&1; log "production ww down rc=$?"
t0=$(date +%s.%N)
WW_TP2_IMAGE=$IMG WW_HOST_PREFIX_DIR=$P python3 tools/ww up --no-wait > "$O/up.txt" 2>&1; log "ww up --no-wait rc=$? ($(tail -1 "$O/up.txt"))"
: > "$O/timeline.txt"
for i in $(seq 1 240); do
    t=$(python3 -c "import time; print(f'{time.time()-$t0:.1f}')")
    h=$(curl -s -m 3 -w ' %{http_code}' http://127.0.0.1:8001/health 2>&1 | tr '\n' ' ')
    st=$(python3 tools/ww status 2>&1 | grep -E '^/health' | tr '\n' ' ')
    echo "$t health=[$h] status=[$st]" >> "$O/timeline.txt"
    case $h in *' 200') break ;; esac
    sleep 5
done
log "healthy after $(tail -1 "$O/timeline.txt" | cut -d' ' -f1) s; phases seen: $(grep -o '"phase":"[a-z]*"' "$O/timeline.txt" | sort | uniq -c | tr '\n' ' ')"
python3 tools/ww status > "$O/status-healthy.txt" 2>&1
docker logs -t white-whale > "$O/boot.log" 2>&1
grep -n -E 'invalid environment|unknown WW_' "$O/boot.log" > "$O/env-grep.txt"; log "env-grep lines: $(wc -l < "$O/env-grep.txt")"
grep -n -m3 -E '^[^ ]+ (http:|listening on)|Opened checkpoint' "$O/boot.log" > "$O/order.txt"; log "order: $(cut -c1-160 "$O/order.txt" | tr '\n' '|')"
acurl -m 30 "$B/admin/flags" > "$O/flags.json"
acurl -m 30 "$B/metrics" > "$O/metrics-boot.json"
python3 -I - "$O/flags.json" "$ROOT/benchmarks/harness/production.env" "$O/metrics-boot.json" > "$O/checks.txt" 2>&1 <<'PY'
import json, sys
flags = json.load(open(sys.argv[1]))["flags"]
prod = dict(l.strip().split("=", 1) for l in open(sys.argv[2]) if "=" in l and not l.startswith("#"))
skip = {"CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "RAYON_NUM_THREADS", "WW_PREFIX_DIR", "WW_SWAP_DIR"}
bad = {k: (v, flags.get(k)) for k, v in prod.items() if k not in skip and k in flags and str(flags.get(k)) != v}
missing = [k for k in prod if k not in skip and k not in flags]
print("flags compared:", sum(1 for k in prod if k in flags and k not in skip), "differ:", bad, "not reported:", len(missing))
m = json.load(open(sys.argv[3]))
for k in ("http", "prefix_disk_io", "prefix_restore_async", "step_hang_s", "hop_fusion_aborts", "last_step_age_s", "step_stall_s"):
    print(k, "present" if k in m else "MISSING", json.dumps(m.get(k))[:300])
print("decode_fuse keys:", sorted(k for k in m if k.startswith("decode_fuse")))
print("health:", json.dumps(m.get("health"))[:200])
PY
log "checks: $(tr '\n' '|' < "$O/checks.txt" | cut -c1-900)"
python3 -I - "$B" > "$O/chat.json" 2>&1 <<'PY'
import json, sys, urllib.request, os
sys.path.insert(0, "/home/theo/llm/white-whale/tools"); import ww_env
b = sys.argv[1].rstrip("/")
body = {"model": ww_env.model_id(), "max_tokens": 64, "temperature": 0, "messages": [{"role": "user", "content": "Say hello in five words."}]}
r = urllib.request.Request(b + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", **ww_env.auth_headers(os.environ["API_KEY"])})
d = json.load(urllib.request.urlopen(r, timeout=300)); print(json.dumps({"usage": d.get("usage"), "text": d["choices"][0]["message"].get("content")}))
PY
log "chat: $(cat "$O/chat.json")"
# Graceful down of this engine: follow the log through the stop (compose down removes the container).
docker logs -f -t --since 1s white-whale > "$O/down.log" 2>&1 &
lp=$!
td=$(date +%s)
python3 tools/ww down > "$O/down.txt" 2>&1; rc=$?
sleep 2; kill $lp 2>/dev/null
log "ww down rc=$rc in $(( $(date +%s) - td )) s; 'engine down' lines: $(grep -c 'engine down' "$O/down.log"); flush line: $(grep -c 'inference thread ended (prefix tier flushed)' "$O/down.log"); tail: $(tail -3 "$O/down.log" | cut -c1-200 | tr '\n' '|')"
log "Xid after boot A: $(xid)"
# G-1 negative boots: production env + one bad value, plain docker run (no restart policy), same mounts.
neg() {
    local tag=$1 kv=$2 envf=$O/neg-$1.env
    grep -E '^(WW_|RAYON|CUDA_DEVICE_ORDER)' "$ROOT/benchmarks/harness/production.env" | grep -v "^${kv%%=*}=" > "$envf"
    echo "$kv" >> "$envf"; echo "CUDA_VISIBLE_DEVICES=0,1" >> "$envf"; echo "NVIDIA_VISIBLE_DEVICES=1,2" >> "$envf"
    echo "LD_LIBRARY_PATH=/usr/local/cuda/lib64" >> "$envf"
    local t1; t1=$(date +%s.%N)
    timeout 300 docker run --rm --name ww-neg-$tag --runtime nvidia --network host --user 1000:1000 --env-file "$envf" \
        -v "$P:/prefix" -v "$ROOT/plans:/plans:ro" -v /usr/local/cuda:/usr/local/cuda:ro \
        -v /mnt/models/dsv41-flash-exl3:/mnt/models/dsv41-flash-exl3:ro \
        $IMG serve --host 0.0.0.0 --port 8001 --max-context 524288 --chunk-size 8192 > "$O/neg-$tag.log" 2>&1
    local rc=$?
    docker rm -f ww-neg-$tag > /dev/null 2>&1
    local dt; dt=$(python3 -c "import time; print(f'{time.time()-$t1:.1f}')")
    local port; port=$(ss -ltnH 'sport = :8001' | wc -l)
    log "G-1 $tag ($kv): exit $rc after $dt s; listeners on :8001 now $port; opened checkpoint: $(grep -c 'Opened checkpoint' "$O/neg-$tag.log"); line: $(grep -m2 -E 'invalid environment|WW_' "$O/neg-$tag.log" | cut -c1-220 | tr '\n' '|')"
}
neg hotpin WW_HOT_PIN=true
neg faultexit WW_FAULT_EXIT_SECONDS=30s
log "Xid after G-1: $(xid)"
docker run --rm -v "$O:/d" alpine rm -rf /d/prefix-scratch > /dev/null 2>&1 || rm -rf "$P"
log "boot A done"
