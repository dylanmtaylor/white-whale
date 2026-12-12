#!/bin/bash
# Session Q step 4 (benchmarks/harness/plans/expert-balance.md step 3, review section 6): on the held plan boot of
# white-whale:cc596d8 (WW_BALANCE_PLAN=/plans/balance-planning.json, production flags + harness pins).
#   K: job-share kill check: plan1 greedy under C and B (hash equal), movable / all jobs from /metrics decode_moe;
#      below 0.10 -> release (lever stopped).
#   M: two concurrent sessions (planning greedy --clients 2, half A) under C and B: per-client hashes equal.
#   T: planning T = 1 C1, per seed (1000, 20261210): W (discarded first pass of halves A + B), C B C B2 C.
#   C3: planning T = 1 half A, 3 clients, seed 1000: C B C.
# Stops (RELEASE) on a new Xid, dead container, failed flip/run, identity mismatch. Usage: s4_hold.sh HOLD_DIR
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
APP=(timeout 1500 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
declare -A SPEC=([C]=C [W]=C [B]='B:WW_EXPERT_BALANCE=1' [B2]='B2:WW_EXPERT_BALANCE=1,WW_EXPERT_BALANCE_BIAS=0')
for _ in $(seq 1 540); do [ -e "$D/HOLDING" ] && break; [ -e "$D/DONE" ] && { log "boot ended before hold"; exit 3; }; sleep 10; done
[ -e "$D/HOLDING" ] || { log "no HOLDING after 1.5 h"; exit 3; }
X0=519; x=$(xid); [ "$x" = "$X0" ] || release "Xid $x != baseline $X0 at start" 5
log "holding; xid=$x"
flip() {
    python3 -I "$ROOT/benchmarks/harness/warm_bracket.py" flip --base "$B" "$2" > "$O/flip-$1.json" 2>&1 || release "flip $1 failed" 8
    curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-$1.json"
    log "flip $1: $(python3 -I -c 'import json,sys; f=json.load(open(sys.argv[1]))["flags"]; print({k: f.get(k) for k in ("WW_EXPERT_BALANCE","WW_EXPERT_BALANCE_BIAS","WW_BALANCE_PLAN","WW_SPEC_SAMPLING")})' "$O/flags-$1.json" 2>&1)"
}
run() {
    local tag=$1; shift
    docker ps -q -f name='^white-whale-bench$' | grep -q . || release "container gone before $tag" 4
    metrics > "$O/metrics-$tag-before.json"
    log "start $tag"
    "$@" > "$O/$tag.jsonl" 2> "$O/$tag.err"; local rc=$?
    metrics > "$O/metrics-$tag-after.json"
    log "end $tag rc=$rc $(tail -1 "$O/$tag.jsonl" | python3 -I -c 'import json,sys; s=json.load(sys.stdin); print("tok/s", s.get("decode_tok_s"), "agg", s.get("aggregate_tok_s"), "hashes", {k: v[:12] for k, v in (s.get("hashes") or {}).items()})' 2>/dev/null)"
    local x; x=$(xid); [ "$x" = "$X0" ] || release "new Xid ($X0 -> $x) after $tag" 5
    [ $rc = 0 ] || release "$tag failed rc=$rc" 6
}
hashes() { tail -1 "$O/$1.jsonl" | python3 -I -c 'import json,sys; s=json.load(sys.stdin); print(" ".join(f"{k}={v[:12]}" for k, v in sorted((s.get("hashes") or {}).items())))'; }
same() { local ref; ref=$(hashes "$1"); shift; for t in "$@"; do [ "$(hashes "$t")" = "$ref" ] || { log "IDENTITY MISMATCH $t: $(hashes "$t") vs $ref"; return 1; }; done; log "identity ok: $ref"; }
share() { python3 -I - "$O/metrics-$1-before.json" "$O/metrics-$1-after.json" <<'PY'
import json, sys
a, b = (json.load(open(p)).get("decode_moe") or {} for p in sys.argv[1:3])
d = {k: b.get(k, 0) - a.get(k, 0) for k in b if isinstance(b.get(k), (int, float))}
jobs = d.get("expert_jobs_dev0", 0) + d.get("expert_jobs_dev1", 0)
mov = d.get("expert_balance_movable_jobs", 0)
print(f"{mov / jobs if jobs else 0:.4f} movable={mov} moved={d.get('expert_balance_moved_jobs', 0)} jobs={jobs} "
      f"dev0={d.get('expert_jobs_dev0', 0)} dev1={d.get('expert_jobs_dev1', 0)} passes={d.get('expert_balance_passes', 0)}")
PY
}
# K: kill check
flip k-C C; run k-plan1-C "${APP[@]}" --tasks plan-configurator-state
flip k-B "${SPEC[B]}"; run k-plan1-B "${APP[@]}" --tasks plan-configurator-state
same k-plan1-C k-plan1-B || release "plan1 identity (B)" 7
s=$(share k-plan1-B); log "job share (B, plan1 greedy): $s"
echo "$s" > "$O/job-share.txt"
awk -v v="${s%% *}" 'BEGIN { exit !(v >= 0.10) }' || { touch "$O/KILLED"; release "job share ${s%% *} < 0.10: lever stopped" 0; }
# M: two concurrent sessions
flip m-C C; run m-c2-C "${APP[@]}" --tasks $HALF_A --clients 2
flip m-B "${SPEC[B]}"; run m-c2-B "${APP[@]}" --tasks $HALF_A --clients 2
same m-c2-C m-c2-B || release "two-session identity (B)" 7
# T: planning T = 1 C1
for s in 1000 20261210; do
    grp=$([ $s = 1000 ] && echo g1 || echo g2)
    flip $grp-W C
    run t1-A-$grp-s$s-0-W "${APP[@]}" --tasks $HALF_A --temperature 1 --seed-base $s
    run t1-B-$grp-s$s-0-W "${APP[@]}" --tasks $HALF_B --temperature 1 --seed-base $s
    i=0
    for arm in C B C B2 C; do
        i=$((i + 1)); tag="$grp-s$s-$i-$arm"
        flip "$tag" "${SPEC[$arm]}"
        run "t1-A-$tag" "${APP[@]}" --tasks $HALF_A --temperature 1 --seed-base $s
        run "t1-B-$tag" "${APP[@]}" --tasks $HALF_B --temperature 1 --seed-base $s
    done
    for h in A B; do
        same t1-$h-$grp-s$s-1-C t1-$h-$grp-s$s-2-B t1-$h-$grp-s$s-3-C t1-$h-$grp-s$s-4-B2 t1-$h-$grp-s$s-5-C || release "$grp T1 identity" 7
    done
done
# C3
i=0
for arm in C B C; do
    i=$((i + 1)); tag="c3-s1000-$i-$arm"
    flip "$tag" "${SPEC[$arm]}"
    run "c3-A-$tag" "${APP[@]}" --tasks $HALF_A --clients 3 --temperature 1 --seed-base 1000
done
flip end C
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU' | head -20 > "$O/fatal-grep.txt"
log "fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
touch "$O/ALL-DONE"
release "all runs done" 0
