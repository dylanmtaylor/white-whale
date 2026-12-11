#!/bin/bash
# Session M Part C hold: planning T=1 (halves A+B) at seeds 1000 and 20261210 in C / X23 / C brackets, then the
# mixed prefill + decode guard (tools/mixed_prefill_decode.py, fresh seeds) C / X23 / C. Releases the held engine.
# Stops (RELEASE) on a new Xid, a dead container, a failed flip or a failed run.
ROOT=/home/theo/llm/white-whale
B=${WW_BASE:-http://127.0.0.1:8001}
D=$1; O=$D/runs; mkdir -p "$O"
log() { echo "$(date -Is) $*" | tee -a "$O/runs.log"; }
KEY=$(cd "$ROOT/tools" && python3 -c 'import ww_env; print(ww_env.api_key() or "")')
H=(-H "Authorization: Bearer $KEY")
metrics() { curl -s -m 20 "${H[@]}" "$B/metrics"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
release() { log "release: $1"; touch "$D/RELEASE"; exit "${2:-0}"; }
HALF_A=plan-configurator-state,plan-rust-async
HALF_B=plan-fastapi-review,plan-dashboard-spec
APP=(python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
X23='X23:WW_FETCH_EARLY=1,WW_FETCH_LATE_ONE=1'
for _ in $(seq 1 720); do [ -e "$D/HOLDING" ] && break; [ -e "$D/DONE" ] && { log "boot ended before hold"; exit 3; }; sleep 10; done
[ -e "$D/HOLDING" ] || { log "no HOLDING after 2 h"; exit 3; }
X0=$(xid); log "holding; xid=$X0"
flip() { # flip TAG SPEC
    python3 -I "$ROOT/benchmarks/harness/warm_bracket.py" flip --base "$B" "$2" > "$O/flip-$1.json" 2>&1 || release "flip $1 failed" 8
    log "flip $1: $(tr -d '\n' < "$O/flip-$1.json" | cut -c1-200)"
}
run() { # run TAG CMD...
    local tag=$1; shift
    docker ps -q -f name='^white-whale-bench$' | grep -q . || release "container gone before $tag" 4
    metrics > "$O/metrics-$tag-before.json"
    log "start $tag"
    "$@" > "$O/$tag.jsonl" 2> "$O/$tag.err"; local rc=$?
    metrics > "$O/metrics-$tag-after.json"
    log "end $tag rc=$rc"
    local x; x=$(xid); [ "$x" = "$X0" ] || release "new Xid ($X0 -> $x) after $tag" 5
    [ $rc = 0 ] || release "$tag failed rc=$rc" 6
}
X2='X2:WW_FETCH_EARLY=1'
i=0
for s in 1000 20261210; do
    arms="C X23 C"; [ $s = 1000 ] && arms="C X23 X2 C"   # X2 at seed 1000 splits O2a from O2b (review, Part C additions)
    for arm in $arms; do
        i=$((i + 1)); tag="s$s-$i-${arm}"
        case $arm in C) flip "$tag" C ;; X23) flip "$tag" "$X23" ;; X2) flip "$tag" "$X2" ;; esac
        run "t1-A-$tag" "${APP[@]}" --tasks $HALF_A --temperature 1 --seed-base $s
        run "t1-B-$tag" "${APP[@]}" --tasks $HALF_B --temperature 1 --seed-base $s
    done
done
m=0
export API_KEY="$KEY"   # mixed_prefill_decode.py reads the key from the environment
for arm in C X23 C; do
    m=$((m + 1)); tag="mixed-$m-$arm"
    if [ $arm = C ]; then flip "$tag" C; else flip "$tag" "$X23"; fi
    run "$tag" python3 "$ROOT/tools/mixed_prefill_decode.py" --base "$B" --waves 3 --seed $((830100 + m))
done
flip end C
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU' | head -20 > "$O/fatal-grep.txt"
log "fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
release "all runs done" 0
