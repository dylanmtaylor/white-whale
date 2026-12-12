#!/bin/bash
# Session Q step 3 (benchmarks/harness/plans/decode-graph-50k.md step 1, T = 1 part): on the held
# WW_DECODE_GRAPH=2 boot of white-whale:cc596d8. Per seed (1000, 20261210): W (E, discarded first pass of
# halves A + B), then E C E with halves A + B; one discarded plan1 after each flip to C; T = 1 identity per
# half across E C E. Then plan1 greedy E C E. Stops (RELEASE) on a new Xid, dead container, failed flip/run,
# identity mismatch. Usage: s3_hold.sh HOLD_DIR
ROOT=/home/theo/llm/white-whale
B=${WW_BASE:-http://127.0.0.1:8001}
D=$1; O=$D/runs; mkdir -p "$O"; HERE=$(cd "$(dirname "$0")" && pwd)
log() { echo "$(date -Is) $*" | tee -a "$O/runs.log"; }
KEY=$(cd "$ROOT/tools" && python3 -c 'import ww_env; print(ww_env.api_key() or "")')
H=(-H "Authorization: Bearer $KEY")
metrics() { curl -s -m 20 "${H[@]}" "$B/metrics"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
release() { log "release: $1"; touch "$D/RELEASE"; exit "${2:-0}"; }
HALF_A=plan-configurator-state,plan-rust-async
HALF_B=plan-fastapi-review,plan-dashboard-spec
APP=(timeout 900 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
declare -A SPEC=([C]=C [E]='E:WW_DECODE_GRAPH=0' [W]='E:WW_DECODE_GRAPH=0')
for _ in $(seq 1 540); do [ -e "$D/HOLDING" ] && break; [ -e "$D/DONE" ] && { log "boot ended before hold"; exit 3; }; sleep 10; done
[ -e "$D/HOLDING" ] || { log "no HOLDING after 1.5 h"; exit 3; }
X0=519; x=$(xid); [ "$x" = "$X0" ] || release "Xid $x != baseline $X0 at start" 5
log "holding; xid=$x"
flip() { # flip TAG SPEC
    python3 -I "$ROOT/benchmarks/harness/warm_bracket.py" flip --base "$B" "$2" > "$O/flip-$1.json" 2>&1 || release "flip $1 failed" 8
    curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-$1.json"
    log "flip $1: $(python3 -I -c 'import json,sys; f=json.load(open(sys.argv[1]))["flags"]; print({k: f.get(k) for k in ("WW_DECODE_GRAPH","WW_SPEC_SAMPLING","WW_PREFIX_TURN_STEPS")})' "$O/flags-$1.json" 2>&1)"
}
run() { # run TAG CMD...
    local tag=$1; shift
    docker ps -q -f name='^white-whale-bench$' | grep -q . || release "container gone before $tag" 4
    metrics > "$O/metrics-$tag-before.json"
    log "start $tag"
    "$@" > "$O/$tag.jsonl" 2> "$O/$tag.err"; local rc=$?
    metrics > "$O/metrics-$tag-after.json"
    log "end $tag rc=$rc $(tail -1 "$O/$tag.jsonl" | python3 -I -c 'import json,sys; s=json.load(sys.stdin); print("tok/s", s.get("decode_tok_s"), "tps", s.get("tokens_per_step"), "hashes", {k: v[:12] for k, v in (s.get("hashes") or {}).items()})' 2>/dev/null)"
    local x; x=$(xid); [ "$x" = "$X0" ] || release "new Xid ($X0 -> $x) after $tag" 5
    [ $rc = 0 ] || release "$tag failed rc=$rc" 6
}
hashes() { tail -1 "$O/$1.jsonl" | python3 -I -c 'import json,sys; s=json.load(sys.stdin); print(" ".join(f"{k}={v[:12]}" for k, v in sorted((s.get("hashes") or {}).items())))'; }
# identity within a group: every listed run's hashes equal the first's
same() { local ref; ref=$(hashes "$1"); shift; for t in "$@"; do [ "$(hashes "$t")" = "$ref" ] || { log "T1 IDENTITY MISMATCH $t: $(hashes "$t") vs $ref"; return 1; }; done; log "identity ok: $ref"; }


# after each flip to C: one discarded plan1 request (graphs re-record after every flip; review M1)
flipc() { flip "$1" C; run "disc-$1" "${APP[@]}" --tasks plan-configurator-state; }
for s in 1000 20261210; do
    grp=$([ $s = 1000 ] && echo g1 || echo g2)
    flip $grp-W "${SPEC[W]}"
    run t1-A-$grp-s$s-0-W "${APP[@]}" --tasks $HALF_A --temperature 1 --seed-base $s
    run t1-B-$grp-s$s-0-W "${APP[@]}" --tasks $HALF_B --temperature 1 --seed-base $s
    i=0
    for arm in E C E; do
        i=$((i + 1)); tag="$grp-s$s-$i-$arm"
        if [ $arm = C ]; then flipc "$tag"; else flip "$tag" "${SPEC[$arm]}"; fi
        run "t1-A-$tag" "${APP[@]}" --tasks $HALF_A --temperature 1 --seed-base $s
        run "t1-B-$tag" "${APP[@]}" --tasks $HALF_B --temperature 1 --seed-base $s
    done
    for h in A B; do
        same t1-$h-$grp-s$s-1-E t1-$h-$grp-s$s-2-C t1-$h-$grp-s$s-3-E || release "$grp identity" 7
    done
done
# plan1 greedy E C E (identity + step ms on identical text)
for arm in E C E; do
    i=$((i + 1)); tag="p1-$i-$arm"
    if [ $arm = C ]; then flipc "$tag"; else flip "$tag" "${SPEC[$arm]}"; fi
    run "g-$tag" "${APP[@]}" --tasks plan-configurator-state
done
flip end C
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU' | head -20 > "$O/fatal-grep.txt"
log "fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
touch "$O/ALL-DONE"
release "all runs done" 0
