#!/bin/bash
# Session R G-0: flags off (production schedule, own-output off) on white-whale:32cd104: prime (six cold 404k) +
# coding prime (A1_TURN1) + C1, held; then planning g1 + g2 greedy (digest c72046787758); release with NO_RESTORE
# (the own-output E boot follows). Waits for an idle production first.
cd /home/theo/llm/white-whale || exit 2
S=$PWD/benchmarks/results/agents/session-r-20261213; O=$S/G0
mkdir -p "$O"
for i in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/g0.idle.log" 2>&1 && break; sleep 30; done
python3 -I "$S/idle_check.py" > /dev/null 2>&1 || { echo "production busy for 30 min: giving up"; exit 3; }
export WW_IMAGE=white-whale:32cd104
BOOT_ENV=WW_PREFIX_TURN_STEPS=1 PRIME=cold PHASES=c1 HOLD=1 HOLD_MAX_S=3000 NO_RESTORE=${NO_RESTORE:-1} STOP_PRODUCTION=1 WW_BENCH_OUT=$O \
    setsid nohup env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C > "$O.out" 2>&1 < /dev/null &
for i in $(seq 1 240); do [ -e "$O/HOLDING" ] && break; [ -e "$O/DONE" ] && { echo "DONE before HOLDING"; exit 1; }; sleep 5; done
[ -e "$O/HOLDING" ] || { echo "no HOLDING after 20 min"; exit 1; }
for h in g1:plan-configurator-state,plan-fastapi-review g2:plan-rust-async,plan-dashboard-spec; do
    n=${h%%:*}; t=${h#*:}
    timeout 590 python3 -I tools/app_build.py --base http://127.0.0.1:8001 --tasks "$t" --history 40000 \
        --transcripts "$O/transcripts-$n" > "$O/$n.jsonl" 2> "$O/$n.err"; echo "$n rc=$?" >> "$O/plan.done"
done
KEY=$(cd tools && python3 -c 'import ww_env; print(ww_env.api_key() or "")')
curl -s -m 20 -H "Authorization: Bearer $KEY" http://127.0.0.1:8001/metrics > "$O/metrics-after-plan.json"
touch "$O/RELEASE"
for i in $(seq 1 120); do [ -e "$O/DONE" ] && break; sleep 5; done
echo "G0 finished $(date -Is)"
