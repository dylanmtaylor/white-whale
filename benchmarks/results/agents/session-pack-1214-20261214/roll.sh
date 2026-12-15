#!/bin/bash
# Step 9: leave production on the 1214 image. usage: roll.sh IMAGE
# tools/ww switch-image IMAGE (pin file: the bridged ~/llm/models/.env), tools/ww down (if anything runs), tools/ww up
# from this worktree (compose.yml + the TP2 profile; WW_PROD_REPO=/tmp/ww-1214), then health, the boot lines, the
# effective settings, one chat request direct and one through LiteLLM. Keys are never printed.
. "$(dirname "$0")/common.sh"
O=$S/roll; mkdir -p "$O"
IMG=$1
cd "$ROOT" || exit 2
log "roll: Xid $(xid); bench running: $(docker ps -q -f name='^white-whale-bench$' | wc -l)"
python3 tools/ww switch-image "$IMG" > "$O/switch-image.txt" 2>&1; log "switch-image rc=$?: $(tail -1 "$O/switch-image.txt" | sed -E 's/sk-[A-Za-z0-9]+/<key>/g' | cut -c1-200)"
docker ps --format '{{.Names}}' | grep -qx white-whale && { python3 tools/ww down > "$O/down.txt" 2>&1; log "ww down rc=$?"; }
t0=$(date +%s)
python3 tools/ww up > "$O/up.txt" 2>&1; rc=$?
log "ww up rc=$rc in $(( $(date +%s) - t0 )) s: $(tail -1 "$O/up.txt" | cut -c1-160)"
for _ in $(seq 1 60); do [ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' "$B/health")" = 200 ] && break; sleep 5; done
log "health: $(curl -s -m 3 -o /dev/null -w '%{http_code}' "$B/health")"
python3 tools/ww status > "$O/status.txt" 2>&1; log "ww status rc=$?: $(sed -E 's/sk-[A-Za-z0-9]+/<key>/g' "$O/status.txt" | tr '\n' '|' | cut -c1-400)"
python3 tools/ww env > "$O/env.txt" 2>&1
sed -i -E 's/sk-[A-Za-z0-9]+/<key>/g' "$O/env.txt"
docker logs -t white-whale > "$O/boot.log" 2>&1
log "boot lines: $(grep -m4 -E 'model pack:|speculation width|cold plan:|serving ' "$O/boot.log" | cut -c32-230 | tr '\n' '|')"
docker inspect -f '{{.Config.Image}} {{.Image}}' white-whale > "$O/image.txt"; log "container image: $(cat "$O/image.txt")"
docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' white-whale | grep -E '^(WW_|RAYON|CUDA_)' | grep -v -E '^WW_API_KEY=' | sort > "$O/container-env.txt"
log "container WW_* lines: $(wc -l < "$O/container-env.txt"); WW_SPEC_K_SOLO=$(grep '^WW_SPEC_K_SOLO=' "$O/container-env.txt" | cut -d= -f2) WW_COLD_PLAN=$(grep '^WW_COLD_PLAN=' "$O/container-env.txt" | cut -d= -f2) WW_DRAFTER=$(grep '^WW_DRAFTER=' "$O/container-env.txt" | cut -d= -f2)"
acurl -m 30 "$B/admin/flags" > "$O/flags.json"; metrics > "$O/metrics.json"
python3 -I - "$B" > "$O/chat.json" 2>&1 <<'PY'
import json, os, sys, urllib.request
sys.path.insert(0, "/tmp/ww-1214/tools"); import ww_env
def post(url, body, hdr):
    r = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **hdr})
    return json.load(urllib.request.urlopen(r, timeout=300))
h = ww_env.auth_headers(os.environ["API_KEY"])
d = post(sys.argv[1].rstrip("/") + "/v1/chat/completions", {"model": ww_env.model_id(), "max_tokens": 200, "temperature": 0,
         "messages": [{"role": "user", "content": "Say hello in five words."}]}, h)
print(json.dumps({"direct": {"usage": d.get("usage"), "content": d["choices"][0]["message"].get("content"), "finish": d["choices"][0].get("finish_reason")}}))
d = post("http://127.0.0.1:4000/v1/chat/completions", {"model": "DeepSeek V4.1 Flash (Rust TP2)", "max_tokens": 200, "temperature": 0,
         "messages": [{"role": "user", "content": "Say hello in five words."}]}, h)
print(json.dumps({"litellm": {"usage": d.get("usage"), "content": d["choices"][0]["message"].get("content"), "finish": d["choices"][0].get("finish_reason")}}))
PY
log "chat: $(sed -E 's/sk-[A-Za-z0-9]+/<key>/g' "$O/chat.json" | tr '\n' '|' | cut -c1-600)"
log "roll done: Xid $(xid)"
