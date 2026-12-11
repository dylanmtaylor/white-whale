#!/bin/bash
# waitq.sh <queue-log-name> [max_s]: poll every 30 s while the queue runs (stops early at its end); print the tail
log=/home/theo/llm/white-whale/benchmarks/results/agents/session-j-20261211/steps/$1.log; pid=$(cat "$log.pid")
end=$(( $(date +%s) + ${2:-580} ))
while kill -0 "$pid" 2>/dev/null && [ "$(date +%s)" -lt "$end" ]; do sleep 30; done
kill -0 "$pid" 2>/dev/null && echo "STILL RUNNING" || echo "EXITED"
tail -n 4 "$log"
