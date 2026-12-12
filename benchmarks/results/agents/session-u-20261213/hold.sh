#!/bin/bash
# Session U on the held white-whale:e2b992d engine (production settings, arms C P C done by the harness).
# 1. G-0 planning greedy g1 + g2 with WW_PDL off (digest c72046787758).
# 2. Planning C1 T = 1 per seed (1000, then 20261210): W (discarded first pass, control), then C P C P C, halves A + B
#    each; P = WW_PDL=1 by runtime flip. Text must be identical across C and P within a seed.
# Stops (RELEASE) on a new Xid, a dead container, a failed flip or run, a T = 1 identity mismatch.
ROOT=/home/theo/llm/white-whale
B=${WW_BASE:-http://127.0.0.1:8001}
D=$1; O=$D/runs; mkdir -p "$O"
log() { echo "$(date -Is) $*" | tee -a "$O/runs.log"; }
KEY=$(cd "$ROOT/tools" && python3 -c 'import ww_env; print(ww_env.api_key() or "")')
H=(-H "Authorization: Bearer $KEY"); export API_KEY="$KEY"
metrics() { curl -s -m 20 "${H[@]}" "$B/metrics"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
release() { log "release: $1"; touch "$D/RELEASE"; exit "${2:-0}"; }
HALF_A=plan-configurator-state,plan-rust-async
HALF_B=plan-fastapi-review,plan-dashboard-spec
APP=(timeout 590 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
declare -A SPEC=([C]=C [W]=C [P]='P:WW_PDL=1')
for _ in $(seq 1 900); do [ -e "$D/HOLDING" ] && break; [ -e "$D/DONE" ] && { log "boot ended before hold"; exit 3; }; sleep 10; done
[ -e "$D/HOLDING" ] || { log "no HOLDING"; exit 3; }
X0=519; x=$(xid); [ "$x" = "$X0" ] || release "Xid $x != baseline $X0 at start" 5
log "holding; xid=$x; /home free $(df -h --output=avail /home | tail -1)"
pdlm() { python3 -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print({k: m.get(k) for k in ("pdl_mode","pdl_steps","pdl_launches","pdl_launches_last_step","pdl_refused")})' "$1" 2>/dev/null; }
flip() {
    python3 -I "$ROOT/benchmarks/harness/warm_bracket.py" flip --base "$B" "$2" > "$O/flip-$1.json" 2>&1 || release "flip $1 failed" 8
    curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-$1.json"
    log "flip $1: $(python3 -I -c 'import json,sys; f=json.load(open(sys.argv[1]))["flags"]; print({k: f.get(k) for k in ("WW_PDL","WW_PREFIX_TURN_STEPS","WW_IDLE_OWN_OUTPUT","WW_SPEC_VERIFY_SPLIT")})' "$O/flags-$1.json" 2>&1)"
}
run() {
    local tag=$1; shift
    docker ps -q -f name='^white-whale-bench$' | grep -q . || release "container gone before $tag" 4
    metrics > "$O/metrics-$tag-before.json"
    log "start $tag"
    "$@" > "$O/$tag.jsonl" 2> "$O/$tag.err"; local rc=$?
    metrics > "$O/metrics-$tag-after.json"
    log "end $tag rc=$rc $(tail -1 "$O/$tag.jsonl" | python3 -I -c 'import json,sys; s=json.load(sys.stdin); print("tok/s", s.get("decode_tok_s"), "tps", s.get("tokens_per_step"), "hashes", {k: v[:12] for k, v in (s.get("hashes") or {}).items()})' 2>/dev/null) pdl $(pdlm "$O/metrics-$tag-after.json")"
    local x; x=$(xid); [ "$x" = "$X0" ] || release "new Xid ($X0 -> $x) after $tag" 5
    [ $rc = 0 ] || release "$tag failed rc=$rc" 6
}
hashes() { tail -1 "$O/$1.jsonl" | python3 -I -c 'import json,sys; s=json.load(sys.stdin); print(" ".join(f"{k}={v[:12]}" for k, v in sorted((s.get("hashes") or {}).items())))'; }
same() { local ref; ref=$(hashes "$1"); shift; for t in "$@"; do [ "$(hashes "$t")" = "$ref" ] || { log "T1 IDENTITY MISMATCH $t: $(hashes "$t") vs $ref"; return 1; }; done; log "identity ok: $ref"; }
# 1. G-0 planning greedy, flag off
flip g0 C
for h in g1:plan-configurator-state,plan-fastapi-review g2:plan-rust-async,plan-dashboard-spec; do
    n=${h%%:*}; t=${h#*:}
    run "g0-$n" "${APP[@]}" --tasks "$t" --history 40000 --transcripts "$O/transcripts-g0-$n"
done
# 2. T = 1 brackets
for s in 1000 20261210; do
    grp=s$s
    flip $grp-W C
    run t1-A-$grp-0-W "${APP[@]}" --tasks $HALF_A --temperature 1 --seed-base $s
    run t1-B-$grp-0-W "${APP[@]}" --tasks $HALF_B --temperature 1 --seed-base $s
    i=0; tags=()
    for arm in C P C P C; do
        i=$((i + 1)); tag="$grp-$i-$arm"; tags+=("$tag")
        flip "$tag" "${SPEC[$arm]}"
        run "t1-A-$tag" "${APP[@]}" --tasks $HALF_A --temperature 1 --seed-base $s
        run "t1-B-$tag" "${APP[@]}" --tasks $HALF_B --temperature 1 --seed-base $s
    done
    for h in A B; do same $(printf "t1-$h-%s " "${tags[@]}") || release "$grp identity" 7; done
done
flip end C
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout' | head -20 > "$O/fatal-grep.txt"
log "fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
touch "$O/ALL-DONE"
release "all runs done" 0
