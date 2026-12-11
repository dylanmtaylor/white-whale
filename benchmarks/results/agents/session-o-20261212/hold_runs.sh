#!/bin/bash
# Session O step 2 (plans/planning-gap-round.md step 2): lookup runtime arms on one held engine (warm_bracket.sh
# HOLD=1, white-whale:a4421c3, production settings + harness pins). Usage: hold_runs.sh HOLD_DIR PART
#   PART=plan: plan1 greedy identity per arm (plan-configurator-state must stay bd69ad3e1899), then planning T=1
#              halves A+B at seeds 1000 and 20261210 in C L0 LO LA C order.
#   PART=code: default (code) set T=1 seed 20261210, arms from CODE_ARMS (default "C L0 LO C"); then RELEASE.
# Stops (RELEASE) on a new Xid, a dead container, a failed flip, a failed run or an identity mismatch.
ROOT=/home/theo/llm/white-whale
B=${WW_BASE:-http://127.0.0.1:8001}
D=$1; PART=$2; O=$D/runs; mkdir -p "$O"
log() { echo "$(date -Is) $*" | tee -a "$O/runs.log"; }
KEY=$(cd "$ROOT/tools" && python3 -c 'import ww_env; print(ww_env.api_key() or "")')
H=(-H "Authorization: Bearer $KEY")
metrics() { curl -s -m 20 "${H[@]}" "$B/metrics"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
release() { log "release: $1"; touch "$D/RELEASE"; exit "${2:-0}"; }
HALF_A=plan-configurator-state,plan-rust-async
HALF_B=plan-fastapi-review,plan-dashboard-spec
APP=(python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
declare -A SPEC=([C]=C [L0]='L0:WW_PROMPT_LOOKUP=0,WW_OUTPUT_LOOKUP=0' [LO]='LO:WW_OUTPUT_LOOKUP=0' [LA]='LA:WW_ADAPTIVE_LOOKUP=0')
for _ in $(seq 1 360); do [ -e "$D/HOLDING" ] && break; [ -e "$D/DONE" ] && { log "boot ended before hold"; exit 3; }; sleep 10; done
[ -e "$D/HOLDING" ] || { log "no HOLDING after 1 h"; exit 3; }
X0=519; x=$(xid); [ "$x" = "$X0" ] || release "Xid $x != baseline $X0 at start" 5
log "holding; part=$PART xid=$x"
flip() { # flip TAG ARM
    python3 -I "$ROOT/benchmarks/harness/warm_bracket.py" flip --base "$B" "${SPEC[$2]}" > "$O/flip-$1.json" 2>&1 || release "flip $1 failed" 8
    curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-$1.json"
    log "flip $1: $(python3 -I -c 'import json,sys; f=json.load(open(sys.argv[1]))["flags"]; print({k: f.get(k) for k in ("WW_PROMPT_LOOKUP","WW_OUTPUT_LOOKUP","WW_ADAPTIVE_LOOKUP","WW_SPEC_SAMPLING","WW_PREFIX_TURN_STEPS")})' "$O/flags-$1.json" 2>&1)"
}
run() { # run TAG CMD...
    local tag=$1; shift
    docker ps -q -f name='^white-whale-bench$' | grep -q . || release "container gone before $tag" 4
    metrics > "$O/metrics-$tag-before.json"
    log "start $tag"
    "$@" > "$O/$tag.jsonl" 2> "$O/$tag.err"; local rc=$?
    metrics > "$O/metrics-$tag-after.json"
    log "end $tag rc=$rc $(tail -1 "$O/$tag.jsonl" | python3 -I -c 'import json,sys; s=json.load(sys.stdin); print("tok/s", s.get("decode_tok_s"), "tps", s.get("tokens_per_step"), "sha", (s.get("sha256") or "")[:12])' 2>/dev/null)"
    local x; x=$(xid); [ "$x" = "$X0" ] || release "new Xid ($X0 -> $x) after $tag" 5
    [ $rc = 0 ] || release "$tag failed rc=$rc" 6
}
if [ "$PART" = plan ]; then
    for arm in C L0 LO LA; do
        flip "id-$arm" $arm
        run "g-plan1-$arm" "${APP[@]}" --tasks plan-configurator-state
        python3 -I - "$O/g-plan1-$arm.jsonl" <<'PY' >> "$O/runs.log" || release "IDENTITY MISMATCH ($arm)" 7
import json, sys
L = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
got = [x for x in L if x.get("summary")][-1]["hashes"].get("plan-configurator-state", "")[:12]
print("identity", sys.argv[1].rsplit("/", 1)[-1], got, "ok" if got == "bd69ad3e1899" else "MISMATCH")
sys.exit(0 if got == "bd69ad3e1899" else 1)
PY
    done
    i=0
    for s in 1000 20261210; do
        for arm in C L0 LO LA C; do
            i=$((i + 1)); tag="s$s-$i-$arm"
            flip "$tag" $arm
            run "t1-A-$tag" "${APP[@]}" --tasks $HALF_A --temperature 1 --seed-base $s
            run "t1-B-$tag" "${APP[@]}" --tasks $HALF_B --temperature 1 --seed-base $s
        done
    done
    flip plan-end C
    log "part plan done (engine still held)"
    touch "$O/PLAN-DONE"
elif [ "$PART" = code ]; then
    i=0
    for arm in ${CODE_ARMS:-C L0 LO C}; do
        i=$((i + 1)); tag="code-$i-$arm"
        flip "$tag" $arm
        run "d1-$tag" "${APP[@]}" --tasks default --temperature 1 --seed-base 20261210
    done
    flip end C
    docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU' | head -20 > "$O/fatal-grep.txt"
    log "fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
    release "all runs done" 0
fi
