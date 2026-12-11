#!/bin/bash
# K1 step W: held White Whale boot (released head k=5, cap:5, trace), lookup off at runtime, greedy half A.
set -u
R=/home/theo/llm/white-whale
K=$R/benchmarks/results/agents/session-k-20261211/K1
W=$K/W
cd $R
log() { echo "$(date -Is) $*" | tee -a $K/w.log; }
[ -z "$(pgrep -x cargo)" ] || { log "cargo running: abort"; exit 2; }
for i in $(seq 1 60); do flock -n /tmp/ds4-gpu-job.lock true && break; sleep 2; done
df -h /home | tail -1 | tee -a $K/w.log
log "boot"
WW_IMAGE=white-whale:a56ac98 STOP_PRODUCTION=1 HOLD=1 PRIME=none NO_RESTORE=1 RESTORE_IF_EXPIRED=1 HOLD_MAX_S=3600 \
  BOOT_ENV="WW_DRAFTER=released WW_SPEC_K=5 WW_SPEC_K_SOLO=0 WW_CONFIDENCE_POLICY_SOLO=cap:5 WW_CONFIDENCE_TRACE=1" \
  WW_BENCH_OUT=$W/hold setsid nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh > $K/w-hold.out 2>&1 < /dev/null &
for i in $(seq 1 96); do [ -e $W/hold/HOLDING ] && break; [ -e $W/hold/DONE ] && break; sleep 5; done
[ -e $W/hold/HOLDING ] || { log "boot failed"; tail -5 $K/w-hold.out | tee -a $K/w.log; exit 1; }
log "holding"
python3 -I benchmarks/harness/warm_bracket.py flip "S:WW_PROMPT_LOOKUP=0,WW_OUTPUT_LOOKUP=0,WW_C1_OUTPUT_CONSENSUS=0" > $W/flip.json 2>&1
log "flip: $(cat $W/flip.json | cut -c1-400)"
KEY=$(grep '^LITELLM_MASTER_KEY=' ~/llm/models/.env | cut -d= -f2-)
curl -s -H "Authorization: Bearer $KEY" localhost:8001/admin/flags > $W/flags-after-flip.json
docker exec white-whale-bench env | grep -E '^WW_(DRAFTER|SPEC_K|CONFIDENCE|THINK)' | sort > $W/boot-env.txt
log "run greedy-A"
timeout 560 python3 tools/app_build.py --tasks plan-configurator-state,plan-rust-async --transcripts $W/transcripts \
  --log-cmd "docker logs -t white-whale-bench --since {since}" > $W/greedy-A.jsonl 2> $W/greedy-A.err
log "app_build rc=$?"
docker logs -t white-whale-bench > $W/server.log 2>&1
log "log saved ($(grep -c draft-confidence $W/server.log) trace lines)"
