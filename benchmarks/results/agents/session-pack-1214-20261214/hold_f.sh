#!/bin/bash
# Final-settings boot F (step 8 + turn-step references): the production profile (BOOT_ENV WW_PREFIX_TURN_STEPS=1 on top
# of the harness pins), PRIME=cold. warm_bracket.sh primes six cold ~404k contexts, the coding prime (C6 404k; A1_TURN1
# record mode), 25k, plan1, then arm C (c6, c1, 25k, plan1). Here, held: planning greedy (production's turn-step
# schedule set at boot), then the coding guard C6 404k --rounds 4. The VRAM sampler runs from boot to release.
D=$1
. "$(dirname "$0")/common.sh"
O=$D/runs; mkdir -p "$O"
APPG=(timeout 2400 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
HIST=$ROOT/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
LD=(timeout 1200 uv run -q --with tokenizers==0.22.2 python "$ROOT/tools/long_decode.py" --histories "$HIST" --clients 6 --output 768 --base "$B")
summ() { python3 -I "$S/summ.py" "$O" "$1"; }
digest() { tail -1 "$O/$1.jsonl" | python3 -I -c 'import json,sys; s=json.load(sys.stdin); print(s["sha256"][:12], " ".join(k + "=" + v[:12] for k, v in sorted((s.get("hashes") or {}).items())))'; }
wait_hold; xid_check "at hold start"
log "F holding; /home free $(df -h --output=avail /home | tail -1)"
acurl -m 30 "$B/admin/flags" > "$O/flags-boot.json"
run gf "${APPG[@]}" --tasks planning --transcripts "$O/transcripts-gf"
log "F planning greedy, turn steps on at boot: $(digest gf) :: $(summ gf)"
run cg "${LD[@]}" --rounds 4
log "F cg $(summ cg)"
metrics > "$O/metrics-end.json"
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout|order violation|disabled for|engine down|out of memory|OOM|recovery' | head -40 > "$O/fatal-grep.txt"
docker logs -t white-whale-bench 2>&1 | gzip > "$O/server.log.gz"
log "F fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
touch "$O/ALL-DONE"
release "all runs done" 0
