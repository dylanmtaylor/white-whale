# Session AA helpers (copied from session X) (sourced). D = the held run's output dir.
ROOT=/home/theo/llm/white-whale
S=$ROOT/benchmarks/results/agents/session-aa-20261213
B=${WW_BASE:-http://127.0.0.1:8001}
X0=519
KEY=$(cd "$ROOT/tools" && python3 -c 'import ww_env; print(ww_env.api_key() or "")')
H=(-H "Authorization: Bearer $KEY"); export API_KEY="$KEY"
log() { echo "$(date -Is) $*" | tee -a "$O/runs.log"; }
metrics() { curl -s -m 20 "${H[@]}" "$B/metrics"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
release() { log "release: $1"; touch "$D/RELEASE"; exit "${2:-0}"; }
wait_hold() {
    for _ in $(seq 1 900); do [ -e "$D/HOLDING" ] && return 0; [ -e "$D/DONE" ] && { log "boot ended before hold"; exit 3; }; sleep 10; done
    log "no HOLDING"; exit 3
}
xid_check() { local x; x=$(xid); [ "$x" = "$X0" ] || release "new Xid ($X0 -> $x) $1" 5; }
alive() { docker ps -q -f name='^white-whale-bench$' | grep -q . || release "container gone $1" 4; }
flip() {
    python3 -I "$ROOT/benchmarks/harness/warm_bracket.py" flip --base "$B" "$2" > "$O/flip-$1.json" 2>&1 || release "flip $1 failed: $(tail -2 "$O/flip-$1.json")" 8
    curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-$1.json"
    log "flip $1: $(python3 -I -c 'import json,sys; f=json.load(open(sys.argv[1]))["flags"]; print({k: f.get(k) for k in ("WW_PROMPT_ORDER","WW_PREFIX_EVICT","WW_PREFIX_SHARE_EXTENT","WW_PREFIX_SHARE","WW_PREFIX_PENDING_PIN","WW_PREFIX_TURN_STEPS","WW_PREFIX_PROTECT_LAST","WW_IDLE_OWN_OUTPUT")})' "$O/flags-$1.json" 2>&1)"
}
# run TAG CMD...: metrics before/after, Xid + container checks, stop on failure.
run() {
    local tag=$1; shift
    alive "before $tag"
    metrics > "$O/metrics-$tag-before.json"
    log "start $tag"
    "$@" > "$O/$tag.jsonl" 2> "$O/$tag.err"; local rc=$?
    metrics > "$O/metrics-$tag-after.json"
    log "end $tag rc=$rc"
    xid_check "after $tag"
    [ $rc = 0 ] || release "$tag failed rc=$rc: $(tail -3 "$O/$tag.err" | tr '\n' ' ')" 6
}
warmup() {
    python3 -I - "$B" > "$O/warmup.json" 2>&1 <<'PY'
import json, sys, urllib.request, os
sys.path.insert(0, "/home/theo/llm/white-whale/tools"); import ww_env
b = sys.argv[1].rstrip("/")
body = {"model": ww_env.model_id(), "max_tokens": 64, "temperature": 0, "messages": [{"role": "user", "content": "Say hello in five words."}]}
r = urllib.request.Request(b + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", **ww_env.auth_headers(os.environ["API_KEY"])})
print(json.dumps(json.load(urllib.request.urlopen(r, timeout=300)).get("usage")))
PY
    log "warm-up rc=$? $(cat "$O/warmup.json")"
}
