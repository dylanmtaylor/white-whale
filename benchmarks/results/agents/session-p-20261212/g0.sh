#!/bin/bash
# G-0: flags off (production schedule, own-output off) on white-whale:70dfce5: prime (six cold 404k) + coding prime
# (A1_TURN1) + C1, held; then planning g1 + g2 greedy (digest c72046787758); release (production restored after).
cd /home/theo/llm/white-whale || exit 2
O=$PWD/benchmarks/results/agents/session-p-20261212/G0
mkdir -p "$O"
export WW_IMAGE=white-whale:70dfce5
BOOT_ENV=WW_PREFIX_TURN_STEPS=1 PRIME=cold PHASES=c1 HOLD=1 HOLD_MAX_S=3000 NO_RESTORE=1 STOP_PRODUCTION=1 WW_BENCH_OUT=$O \
    setsid nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C > "$O.out" 2>&1 < /dev/null &
for i in $(seq 1 180); do [ -e "$O/HOLDING" ] && break; [ -e "$O/DONE" ] && { echo "DONE before HOLDING"; exit 1; }; sleep 5; done
[ -e "$O/HOLDING" ] || { echo "no HOLDING after 15 min"; exit 1; }
for h in g1:plan-configurator-state,plan-fastapi-review g2:plan-rust-async,plan-dashboard-spec; do
    n=${h%%:*}; t=${h#*:}
    timeout 590 python3 -I tools/app_build.py --base http://127.0.0.1:8001 --tasks "$t" --history 40000 \
        --transcripts "$O/transcripts-$n" > "$O/$n.jsonl" 2> "$O/$n.err"; echo "$n rc=$?" >> "$O/plan.done"
done
curl -s -m 20 -H "Authorization: Bearer $(grep -m1 '^LITELLM_MASTER_KEY=' ~/llm/lite-llm/.env | cut -d= -f2-)" http://127.0.0.1:8001/metrics > "$O/metrics-after-plan.json"
touch "$O/RELEASE"
for i in $(seq 1 120); do [ -e "$O/DONE" ] && break; sleep 5; done
echo "G0 finished $(date -Is)"
