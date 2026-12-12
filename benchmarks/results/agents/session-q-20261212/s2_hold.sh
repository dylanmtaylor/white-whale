#!/bin/bash
# Session Q step 2 (planning-gap-round.md step 3 as built): on the held white-whale:cc596d8 engine
# (warm_bracket.sh HOLD=1, production settings + WW_PREFIX_TURN_STEPS=1 boot = G-0 flags off).
#   G-0: planning greedy full set as two runs (g1 = configurator-state + fastapi-review, g2 = rust-async +
#        dashboard-spec), per-task hashes against session P / L (d270793ab7a6 0599cd31d267 458c6f3c5ae2 ff26ebf2dfeb).
#   Group 1: seed 1000 half A: W (discarded first pass), C S16 S32 S64 C.
#   Group 2: seed 1000 halves A + B: W (half B first pass, discarded), C S SF C   (S = best N of group 1 by step ms)
#   Group 3: seed 20261210 halves A + B: W (both halves, discarded), C S SF C
# Stops (RELEASE) on a new Xid, a dead container, a failed flip, a failed run, a G-0 or T = 1 identity mismatch.
# Usage: s2_hold.sh HOLD_DIR   (S_OVERRIDE=<N> skips the choice)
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
declare -A SPEC=([C]=C [W]=C [S16]='S16:WW_SPEC_VERIFY_SPLIT=16' [S32]='S32:WW_SPEC_VERIFY_SPLIT=32' [S64]='S64:WW_SPEC_VERIFY_SPLIT=64')
for _ in $(seq 1 540); do [ -e "$D/HOLDING" ] && break; [ -e "$D/DONE" ] && { log "boot ended before hold"; exit 3; }; sleep 10; done
[ -e "$D/HOLDING" ] || { log "no HOLDING after 1.5 h"; exit 3; }
X0=519; x=$(xid); [ "$x" = "$X0" ] || release "Xid $x != baseline $X0 at start" 5
log "holding; xid=$x"
flip() { # flip TAG SPEC
    python3 -I "$ROOT/benchmarks/harness/warm_bracket.py" flip --base "$B" "$2" > "$O/flip-$1.json" 2>&1 || release "flip $1 failed" 8
    curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-$1.json"
    log "flip $1: $(python3 -I -c 'import json,sys; f=json.load(open(sys.argv[1]))["flags"]; print({k: f.get(k) for k in ("WW_SPEC_VERIFY_SPLIT","WW_SPEC_SAMPLING_DEVICE","WW_SPEC_SAMPLING","WW_PREFIX_TURN_STEPS")})' "$O/flags-$1.json" 2>&1)"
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

if [ ! -e "$O/G0-DONE" ]; then
    flip g0 C
    run g0-g1 "${APP[@]}" --tasks plan-configurator-state,plan-fastapi-review
    run g0-g2 "${APP[@]}" --tasks plan-rust-async,plan-dashboard-spec
    got="$(hashes g0-g1) $(hashes g0-g2)"
    want="plan-configurator-state=d270793ab7a6 plan-fastapi-review=0599cd31d267 plan-dashboard-spec=ff26ebf2dfeb plan-rust-async=458c6f3c5ae2"
    g=$(echo $got | tr ' ' '\n' | sort | paste -sd' '); w=$(echo $want | tr ' ' '\n' | sort | paste -sd' ')
    [ "$g" = "$w" ] && log "G-0 planning identity ok ($g)" || release "G-0 PLANNING MISMATCH: $g vs $w" 7
    touch "$O/G0-DONE"
fi
s=1000
# group 1: N sweep, half A, seed 1000
flip s1000-0-W C; run t1-A-s1000-0-W "${APP[@]}" --tasks $HALF_A --temperature 1 --seed-base $s
i=0
for arm in C S16 S32 S64 C; do
    i=$((i + 1)); tag="g1-s$s-$i-$arm"
    flip "$tag" "${SPEC[$arm]}"
    run "t1-A-$tag" "${APP[@]}" --tasks $HALF_A --temperature 1 --seed-base $s
done
same t1-A-g1-s1000-1-C t1-A-g1-s1000-2-S16 t1-A-g1-s1000-3-S32 t1-A-g1-s1000-4-S64 t1-A-g1-s1000-5-C || release "group 1 identity" 7
N=${S_OVERRIDE:-$(python3 -I "$HERE/s2_table.py" "$O" --choose)} || release "choose failed" 9
case $N in 16|32|64) ;; *) release "bad choice '$N'" 9 ;; esac
log "chosen S = $N"; echo "$N" > "$O/chosen-N"
SPEC[S]="S:WW_SPEC_VERIFY_SPLIT=$N"; SPEC[SF]="SF:WW_SPEC_VERIFY_SPLIT=$N,WW_SPEC_SAMPLING_DEVICE=1"
# groups 2 and 3
for s in 1000 20261210; do
    if [ $s = 1000 ]; then flip s$s-W-B C; run t1-B-g2-s$s-0-W "${APP[@]}" --tasks $HALF_B --temperature 1 --seed-base $s
    else flip s$s-W C
        run t1-A-g3-s$s-0-W "${APP[@]}" --tasks $HALF_A --temperature 1 --seed-base $s
        run t1-B-g3-s$s-0-W "${APP[@]}" --tasks $HALF_B --temperature 1 --seed-base $s
    fi
    grp=$([ $s = 1000 ] && echo g2 || echo g3); i=0
    for arm in C S SF C; do
        i=$((i + 1)); tag="$grp-s$s-$i-$arm"
        flip "$tag" "${SPEC[$arm]}"
        run "t1-A-$tag" "${APP[@]}" --tasks $HALF_A --temperature 1 --seed-base $s
        run "t1-B-$tag" "${APP[@]}" --tasks $HALF_B --temperature 1 --seed-base $s
    done
    for h in A B; do
        same t1-$h-$grp-s$s-1-C t1-$h-$grp-s$s-2-S t1-$h-$grp-s$s-3-SF t1-$h-$grp-s$s-4-C || release "$grp identity" 7
    done
done
flip end C
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU' | head -20 > "$O/fatal-grep.txt"
log "fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
touch "$O/ALL-DONE"
release "all runs done" 0
