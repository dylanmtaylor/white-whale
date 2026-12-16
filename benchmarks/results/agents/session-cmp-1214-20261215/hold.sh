#!/bin/bash
# Bracket hold (stage.sh; from session transient-headroom's hold.sh): planning greedy (four tasks, turn steps on at boot), planning C1 T = 1 halves A + B
# (seed 1000 discarded warm pass W, then seed bases 1000 and 20261210), coding guard C6 404k --rounds 4.
# usage: hold_v.sh DIR NAME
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
run gf "${APPG[@]}" --tasks planning --transcripts "$O/transcripts-gf"
log "$NAME planning greedy, turn steps on at boot: $(digest gf) :: $(summ gf)"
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
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout|order violation|disabled for|engine down|out of memory|OOM|recovery' | head -400 > "$O/fatal-grep.txt"
docker logs -t white-whale-bench 2>&1 | gzip > "$O/server.log.gz"
cnt() { zcat "$O/server.log.gz" | grep -c -E "$1"; }
log "$NAME fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); full log: OOM retries $(cnt 'MoE allocation OOM.*recovery=retry') (kernel-scratch $(cnt 'MoE allocation OOM resource=kernel-scratch')), exhausted $(cnt 'recovery=exhausted'), floor passes $(cnt 'MoE allocation floor'), scratch recoveries $(cnt '^\S+ scratch recovery: '); xid=$(xid)"
touch "$O/ALL-DONE"
release "all runs done" 0
