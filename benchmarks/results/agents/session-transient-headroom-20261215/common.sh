# Session transient-headroom helpers (from session pack-1214-inv) (sourced; from session AD's common.sh). The key never goes on a command line: curl reads it
# from a private header file (tools/ww_env.sh auth_header_file), Python clients from API_KEY in the environment.
ROOT=/tmp/ww-hr
S=$ROOT/benchmarks/results/agents/session-transient-headroom-20261215
B=${WW_BASE:-http://127.0.0.1:8001}
X0=$(cat "$S/X0")
. "$ROOT/tools/ww_env.sh"
API_KEY=$(python3 -I -c 'import sys; sys.path.insert(0, "/tmp/ww-hr/tools"); import ww_env; print(ww_env.api_key() or "")'); export API_KEY
[ -n "$API_KEY" ] || { echo "no API key resolved" >&2; exit 9; }
auth_header_file   # exports AUTH_HDR (mode 0600, private dir)
trap auth_cleanup EXIT
O=${O:-$S}
log() { echo "$(date -Is) $*" | tee -a "$O/runs.log" >> "$S/run.log"; }
acurl() { curl -s -H @"$AUTH_HDR" "$@"; }
metrics() { acurl -m 20 "$B/metrics"; }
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
    acurl -m 30 "$B/admin/flags" > "$O/flags-$1.json"
    log "flip $1: $(python3 -I -c 'import json,sys; f=json.load(open(sys.argv[1]))["flags"]; print({k: f.get(k) for k in ("WW_CONFIDENCE_POLICY","WW_CONFIDENCE_POLICY_SOLO","WW_PREFIX_TURN_STEPS","WW_SPEC_K","WW_SPEC_K_SOLO")})' "$O/flags-$1.json" 2>&1)"
}
flip_soft() {  # idle-only flags answer 409 while a session is resident: retry, never release
    local n
    for n in 1 2 3 4 5 6; do
        python3 -I "$ROOT/benchmarks/harness/warm_bracket.py" flip --base "$B" "$2" > "$O/flip-$1.json" 2>&1 && {
            acurl -m 30 "$B/admin/flags" > "$O/flags-$1.json"; log "flip $1 ok (try $n)"; return 0; }
        sleep 20
    done
    log "flip $1 FAILED after 6 tries: $(tail -2 "$O/flip-$1.json" | tr '\n' ' ')"; return 1
}
# run TAG CMD...: timed window (tools/ww_measure.py), metrics before/after, Xid + container checks, stop on failure.
run() {
    local tag=$1; shift
    alive "before $tag"
    metrics > "$O/metrics-$tag-before.json"
    log "start $tag"
    python3 "$ROOT/tools/ww_measure.py" run "pk-$tag" -- "$@" > "$O/$tag.jsonl" 2> "$O/$tag.err"; local rc=$?
    metrics > "$O/metrics-$tag-after.json"
    log "end $tag rc=$rc"
    xid_check "after $tag"
    [ $rc = 0 ] || release "$tag failed rc=$rc: $(tail -3 "$O/$tag.err" | tr '\n' ' ')" 6
}
