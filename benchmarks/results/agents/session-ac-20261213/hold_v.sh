#!/bin/bash
# Session AC, boot V (held; production settings + harness pins, BOOT_ENV WW_PREFIX_TURN_STEPS=1, PRIME=cold).
# The harness arms (C S C; phases c1, plan1; S = WW_DRAFT_BATCH_SELECT=1) ran first: G-0 prime / coding prime
# (A1_TURN1) / C1, and G1 of plans/drafter-select.md (plan1 greedy identity of S). Here:
# 1. G-0 planning greedy, 4 tasks (turn steps on: c72046787758 = d270793ab7a6 / 0599cd31d267 / 458c6f3c5ae2 / ff26ebf2dfeb).
# 2. Drafter-select bracket (plans/drafter-select.md, "alone"): planning C1 T = 1, halves A + B per arm, W C S C at
#    seed 1000 and at seed 20261210 (C S C reversed is itself). T = 1 texts identical across the arms of a seed.
#    The control arms' expert_cache misses per step are also the control-plan numbers for boot B
#    (plans/planning-cold-plan.md step 3).
# 3. Coding guard reference (control plan, right after planning): C6 404k long_decode --rounds 4, misses per step.
# 4. G-0 planning greedy with the harness pin (flip WW_PREFIX_TURN_STEPS=0; its own key namespace, so a cold start):
#    2bb91304ddcd = bd69ad3e1899 / f2c88bd52bba / 2c10e19dcca4 / 276dd8351570.
# Stops (RELEASE) on a new Xid, a dead container, a failed flip or run, a T = 1 identity mismatch.
D=$1; O=$D/runs; mkdir -p "$O"
. "$(dirname "$0")/common.sh"
APP=(timeout 900 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
HIST=$ROOT/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
LD=(timeout 1200 uv run -q --with tokenizers==0.22.2 python "$ROOT/tools/long_decode.py" --histories "$HIST" --clients 6 --output 768 --base "$B")
HALF_A=plan-configurator-state,plan-rust-async
HALF_B=plan-fastapi-review,plan-dashboard-spec
declare -A SPEC=([C]=C [W]=C [S]='S:WW_DRAFT_BATCH_SELECT=1' [Z]='Z:WW_PREFIX_TURN_STEPS=0')
vflip() {
    python3 -I "$ROOT/benchmarks/harness/warm_bracket.py" flip --base "$B" "$2" > "$O/flip-$1.json" 2>&1 || release "flip $1 failed: $(tail -2 "$O/flip-$1.json")" 8
    curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-$1.json"
    log "flip $1: $(python3 -I -c 'import json,sys; f=json.load(open(sys.argv[1]))["flags"]; print({k: f.get(k) for k in ("WW_DRAFT_BATCH_SELECT","WW_DECODE_FUSE","WW_SPEC_VERIFY_PREFETCH","WW_PREFIX_TURN_STEPS","WW_PREFIX_QUEUE_PIN")})' "$O/flags-$1.json" 2>&1)"
}
vflip_soft() {  # idle-only flags (WW_PREFIX_TURN_STEPS answers 409 while a session is resident): retry, never release
    local n
    for n in 1 2 3 4 5 6; do
        python3 -I "$ROOT/benchmarks/harness/warm_bracket.py" flip --base "$B" "$2" > "$O/flip-$1.json" 2>&1 && {
            curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-$1.json"; log "flip $1 ok (try $n)"; return 0; }
        sleep 20
    done
    log "flip $1 FAILED after 6 tries: $(tail -2 "$O/flip-$1.json" | tr '\n' ' ')"; return 1
}
summ() { python3 -I "$S/summ.py" "$O" "$1"; }
hashes() { tail -1 "$O/$1.jsonl" | python3 -I -c 'import json,sys; s=json.load(sys.stdin); print(" ".join(f"{k}={v[:12]}" for k, v in sorted((s.get("hashes") or {}).items())))'; }
same() { local ref; ref=$(hashes "$1"); shift; for t in "$@"; do [ "$(hashes "$t")" = "$ref" ] || { log "T1 IDENTITY MISMATCH $t: $(hashes "$t") vs $ref"; return 1; }; done; log "identity ok: $ref"; }
greedy() {  # greedy PREFIX: the four planning tasks greedy, two runs
    for h in g1:plan-configurator-state,plan-fastapi-review g2:plan-rust-async,plan-dashboard-spec; do
        n=${h%%:*}; t=${h#*:}
        run "$1-$n" "${APP[@]}" --tasks "$t" --history 40000 --transcripts "$O/transcripts-$1-$n"
        log "$1-$n $(summ "$1-$n")"
    done
}
wait_hold; xid_check "at hold start"
log "holding; /home free $(df -h --output=avail /home | tail -1)"
curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-boot.json"
vflip g0 C
greedy g0
for s in 1000 20261210; do
    i=0; tags=()
    for arm in W C S C; do
        tag="s$s-$i-$arm"; tags+=("$tag"); i=$((i + 1))
        vflip "$tag" "${SPEC[$arm]}"
        for h in A B; do
            [ $h = A ] && t=$HALF_A || t=$HALF_B
            run "t1-$h-$tag" "${APP[@]}" --tasks $t --temperature 1 --seed-base $s
            log "t1-$h-$tag $(summ "t1-$h-$tag")"
        done
    done
    for h in A B; do same $(printf "t1-$h-%s " "${tags[@]}") || release "s$s identity" 7; done
done
touch "$O/BRACKET-DONE"
vflip cg C
run cg-C "${LD[@]}" --rounds 4
log "cg-C $(summ cg-C) $(tail -1 "$O/cg-C.jsonl" | cut -c1-200)"
if vflip_soft z Z; then greedy gz; vflip_soft end C; fi
metrics > "$O/metrics-end.json"
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout|order violation|disabled for' | head -40 > "$O/fatal-grep.txt"
log "fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
touch "$O/ALL-DONE"
release "all runs done" 0
