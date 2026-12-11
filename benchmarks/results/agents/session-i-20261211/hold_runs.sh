#!/bin/bash
# hold_runs.sh BOOTDIR ARM: session I Part A runs against a held white-whale-bench engine.
# Waits for BOOTDIR/HOLDING, runs greedy half A (identity gate), T=1 halves A+B at seeds 1000/20261210 with
# DRAFT_TEMP 1, flips WW_SPEC_SAMPLING_DRAFT_TEMP=0.7, repeats, then touches BOOTDIR/RELEASE.
# Stops early (RELEASE) on an identity mismatch, a new Xid, a dead container or a failed flip.
ROOT=/home/theo/llm/white-whale
B=${WW_BASE:-http://127.0.0.1:8001}
D=$1; ARM=$2; O=$D/runs; mkdir -p "$O"
log() { echo "$(date -Is) $ARM $*" | tee -a "$O/runs.log"; }
KEY=$(cd "$ROOT/tools" && python3 -c 'import ww_env; print(ww_env.api_key() or "")')
H=(-H "Authorization: Bearer $KEY")
metrics() { curl -s -m 20 "${H[@]}" "$B/metrics"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
release() { log "release: $*"; touch "$D/RELEASE"; exit "${2:-0}"; }
HALF_A=plan-configurator-state,plan-rust-async
HALF_B=plan-fastapi-review,plan-dashboard-spec
APP=(python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
for _ in $(seq 1 120); do [ -e "$D/HOLDING" ] && break; [ -e "$D/DONE" ] && { log "boot ended before hold"; exit 3; }; sleep 10; done
[ -e "$D/HOLDING" ] || { log "no HOLDING after 20 min"; touch "$D/RELEASE"; exit 3; }
X0=$(xid); log "holding; xid=$X0"
run() { # run TAG ARGS...
    local tag=$1; shift
    docker ps -q -f name='^white-whale-bench$' | grep -q . || release "container gone before $tag" 4
    metrics > "$O/metrics-$tag-before.json"
    log "start $tag"
    "${APP[@]}" "$@" > "$O/$tag.jsonl" 2> "$O/$tag.err"; local rc=$?
    metrics > "$O/metrics-$tag-after.json"
    log "end $tag rc=$rc"
    local x; x=$(xid); [ "$x" = "$X0" ] || release "new Xid ($X0 -> $x) after $tag" 5
    [ $rc = 0 ] || release "$tag failed rc=$rc" 6
}
flags() { curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-$1.json"; }
flags boot
run greedy-A --tasks $HALF_A
python3 -I - "$O/greedy-A.jsonl" <<'PY' >> "$O/runs.log" || release "IDENTITY MISMATCH (greedy half A)" 7
import json, sys
L = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
h = [x for x in L if x.get("summary")][-1]["hashes"]
ref = {"plan-configurator-state": "bd69ad3e1899", "plan-rust-async": "2c10e19dcca4"}
got = {k: h.get(k, "")[:12] for k in ref}
print("identity", got, "ref", ref, "ok" if got == ref else "MISMATCH")
sys.exit(0 if got == ref else 1)
PY
for dt in 1 07; do
    if [ $dt = 07 ]; then
        r=$(curl -s -m 60 -X POST "${H[@]}" -H 'Content-Type: application/json' \
            -d '{"set":{"WW_SPEC_SAMPLING_DRAFT_TEMP":"0.7"}}' "$B/admin/flags"); echo "$r" > "$O/flip-dt07.json"
        flags dt07
        python3 -I -c 'import json,sys; f=json.load(open(sys.argv[1]))["flags"]; v=f.get("WW_SPEC_SAMPLING_DRAFT_TEMP"); print("readback", v); sys.exit(0 if str(v) in ("0.7","0.70") else 1)' \
            "$O/flags-dt07.json" >> "$O/runs.log" || release "flip readback failed" 8
    fi
    for s in 1000 20261210; do
        run t1-A-s$s-dt$dt --tasks $HALF_A --temperature 1 --seed-base $s
        run t1-B-s$s-dt$dt --tasks $HALF_B --temperature 1 --seed-base $s
    done
done
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|xid|illegal|CUDA error' | head -20 > "$O/fatal-grep.txt"
log "fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
release "all runs done" 0
