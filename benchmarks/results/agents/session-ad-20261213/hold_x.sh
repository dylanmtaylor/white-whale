#!/bin/bash
# Session AD boot X (white-whale:4c1fe9e, production.env + harness pins, BOOT_ENV WW_PREFIX_TURN_STEPS=1, PRIME=cold,
# harness arm C with phases c1, plan1 = G-0 prime / coding prime A1_TURN1 / C1 3/3 / plan1). Held:
# 1. hold_t1.sh (step 4: planning C1 T = 1, W + seed 1000 + seed 20261210).
# 2. G-0 planning greedy, 4 tasks, turn steps on: c72046787758 = d270793ab7a6 / 0599cd31d267 / 458c6f3c5ae2 / ff26ebf2dfeb.
# 3. Flip WW_PREFIX_TURN_STEPS=0 (idle-only; own key namespace): 2bb91304ddcd = bd69ad3e1899 / f2c88bd52bba /
#    2c10e19dcca4 / 276dd8351570; flip back.
# 4. Step 2 API checks: api_conformance.py live, api_checks.py stop / tools / slow.
# 5. docker kill --signal KILL white-whale-bench: the hold ends (container gone), the harness restore path
#    (RESTORE_IF_EXPIRED=1) brings production back; X.out must end with `production: up`.
D=$1
. "$(dirname "$0")/common.sh"
O=$D/runs; mkdir -p "$O"
env -u SHELLOPTS bash "$S/hold_t1.sh" "$D" X keep || exit $?
[ -e "$O/T1-DONE" ] || release "T1 not done" 7
APP=(timeout 900 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
summ() { python3 -I "$S/summ.py" "$O" "$1"; }
hashes() { tail -1 "$O/$1.jsonl" | python3 -I -c 'import json,sys; s=json.load(sys.stdin); print(" ".join(v[:12] for k, v in sorted((s.get("hashes") or {}).items())))'; }
greedy() {  # greedy PREFIX: the four planning tasks greedy, two runs; prints the hashes in task-name order
    for h in g1:plan-configurator-state,plan-fastapi-review g2:plan-rust-async,plan-dashboard-spec; do
        n=${h%%:*}; t=${h#*:}
        run "$1-$n" "${APP[@]}" --tasks "$t" --history 40000 --transcripts "$O/transcripts-$1-$n"
        log "$1-$n $(summ "$1-$n") :: $(hashes "$1-$n")"
    done
}
greedy g0
log "G-0 planning turn steps on: $(hashes g0-g1) $(hashes g0-g2) (ref c72046787758 = d270793ab7a6 0599cd31d267 458c6f3c5ae2 ff26ebf2dfeb in some order)"
if flip_soft z "Z:WW_PREFIX_TURN_STEPS=0"; then
    greedy gz
    log "G-0 planning harness pins: $(hashes gz-g1) $(hashes gz-g2) (ref 2bb91304ddcd = bd69ad3e1899 f2c88bd52bba 2c10e19dcca4 276dd8351570)"
    flip_soft back C
fi
# Step 2: API checks
metrics > "$O/metrics-api-before.json"
log "start conformance"
(cd "$ROOT" && timeout 600 uv run -q --no-project --with openai --with anthropic python tools/api_conformance.py --base "$B") > "$O/conformance.txt" 2>&1
log "conformance rc=$?: $(tail -3 "$O/conformance.txt" | tr '\n' '|' | cut -c1-400)"
for m in stop tools slow; do
    log "start api $m"
    timeout 700 python3 -I "$S/api_checks.py" "$B" "$O" $m > "$O/api-$m.txt" 2>&1
    log "api $m rc=$?: $(cut -c1-1200 "$O/api-$m.txt")"
    xid_check "after api $m"; alive "after api $m"
done
metrics > "$O/metrics-api-after.json"
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout|order violation|disabled for|engine down' | head -40 > "$O/fatal-grep.txt"
log "X fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
docker logs -t white-whale-bench 2>&1 | gzip > "$O/server.log.gz"
touch "$O/ALL-DONE"
log "SIGKILL white-whale-bench (harness restore path test)"
docker kill --signal KILL white-whale-bench >> "$O/runs.log" 2>&1
for _ in $(seq 1 120); do [ -e "$D/DONE" ] && break; sleep 10; done
log "after kill: DONE=$(cat "$D/DONE" 2>/dev/null) HOLD-EXPIRED=$([ -e "$D/HOLD-EXPIRED" ] && echo yes) last line of X.out: $(tail -1 "$S/X.out")"
log "restore.log: $(tail -3 "$D/restore.log" 2>/dev/null | tr '\n' '|')"
python3 "$ROOT/tools/ww" status > "$O/status-after-kill.txt" 2>&1; log "ww status: $(tr '\n' '|' < "$O/status-after-kill.txt" | cut -c1-300)"
exit 0
