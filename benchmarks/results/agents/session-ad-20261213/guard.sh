#!/bin/bash
# Session AD guard: while the harness engine (white-whale-bench) runs, a production container that appears (another
# agent's test suite ran the real `tools/ww up` on this host at 19:35:02 and OOMed boot X) is stopped at once, so two
# engines never load onto GPUs 1 and 2 together. Logs every action to guard.log. Ends when STOP-GUARD exists.
S=/home/theo/llm/white-whale/benchmarks/results/agents/session-ad-20261213
while [ ! -e "$S/STOP-GUARD" ]; do
    if docker ps -q -f name='^white-whale-bench$' | grep -q . && docker ps -q -f name='^white-whale$' | grep -q .; then
        echo "$(date -Is) production container started while the bench engine runs: docker stop white-whale ($(docker inspect -f '{{.State.StartedAt}} {{.Config.Image}}' white-whale))" >> "$S/guard.log"
        docker stop -t 30 white-whale >> "$S/guard.log" 2>&1
        ps -eo pid,etime,cmd | grep -E 'ww up|turn_ttft|unittest' | grep -v grep | cut -c1-200 >> "$S/guard.log"
    fi
    sleep 2
done
