#!/bin/bash
# Identity / control hold (boots I1, I2 and the plan boots): production.env + harness pins (WW_PREFIX_TURN_STEPS=0),
# PRIME=cold, harness arm C with phases c6,c1,25k,plan1[,needle] done before the hold. Here:
# 1. planning greedy, the four tasks in one run (--tasks planning): the flag-off digest (1017: 2bb91304ddcd);
# 2. flip WW_PREFIX_TURN_STEPS=1 (production's schedule): planning greedy again (1017: c72046787758); flip back (C);
# 3. GROUNDING=1: the grounding goldens on all four wires against this engine;
# 4. planning C1 T = 1, halves A + B: W (seed 1000, discarded), seed 1000, seed 20261210 (control texts / misses);
# 5. coding guard: C6 404k long_decode --rounds 4 (misses per step after planning).
# usage: hold_i.sh DIR NAME
D=$1; NAME=$2
. "$(dirname "$0")/common.sh"
O=$D/runs; mkdir -p "$O"
APP=(timeout 900 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
APPG=(timeout 2400 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
HIST=$ROOT/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
LD=(timeout 1200 uv run -q --with tokenizers==0.22.2 python "$ROOT/tools/long_decode.py" --histories "$HIST" --clients 6 --output 768 --base "$B")
HALF_A=plan-configurator-state,plan-rust-async
HALF_B=plan-fastapi-review,plan-dashboard-spec
summ() { python3 -I "$S/summ.py" "$O" "$1"; }
digest() { tail -1 "$O/$1.jsonl" | python3 -I -c 'import json,sys; s=json.load(sys.stdin); print(s["sha256"][:12], " ".join(k + "=" + v[:12] for k, v in sorted((s.get("hashes") or {}).items())))'; }
wait_hold; xid_check "at hold start"
log "$NAME holding; /home free $(df -h --output=avail /home | tail -1)"
acurl -m 30 "$B/admin/flags" > "$O/flags-boot.json"
metrics > "$O/metrics-hold-start.json"
if [ "${SKIP_GREEDY:-0}" != 1 ]; then
    run g0 "${APPG[@]}" --tasks planning --transcripts "$O/transcripts-g0"
    log "$NAME planning greedy flag-off: $(digest g0) :: $(summ g0)"
    if flip_soft turn1 "T:WW_PREFIX_TURN_STEPS=1"; then
        run gt "${APPG[@]}" --tasks planning --transcripts "$O/transcripts-gt"
        log "$NAME planning greedy turn steps on: $(digest gt) :: $(summ gt)"
        flip_soft back C
    fi
fi
if [ "${GROUNDING:-0}" = 1 ]; then
    timeout 900 python3 -I "$S/grounding_live.py" "$B" "$O/grounding.json" > "$O/grounding.txt" 2>&1
    log "$NAME grounding rc=$?: $(tail -1 "$O/grounding.txt")"
fi
i=0
for sa in 1000:W 1000:M 20261210:M; do
    s=${sa%%:*}; a=${sa#*:}; tag="s$s-$i-$a"; i=$((i + 1))
    for h in A B; do
        [ $h = A ] && t=$HALF_A || t=$HALF_B
        run "t1-$h-$tag" "${APP[@]}" --tasks $t --temperature 1 --seed-base $s
        log "$NAME t1-$h-$tag $(summ "t1-$h-$tag")"
    done
done
run cg "${LD[@]}" --rounds 4
log "$NAME cg $(summ cg)"
metrics > "$O/metrics-end.json"
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout|order violation|disabled for|engine down|out of memory' | head -40 > "$O/fatal-grep.txt"
docker logs -t white-whale-bench 2>&1 | gzip > "$O/server.log.gz"
log "$NAME fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
touch "$O/ALL-DONE"
[ "${KEEP_HOLD:-0}" = 1 ] && exit 0
release "all runs done" 0
