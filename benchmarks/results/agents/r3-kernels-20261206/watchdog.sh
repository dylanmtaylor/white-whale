#!/bin/bash
# watchdog.sh <out-dir> <label>: hang watchdog for flag-on arms (stage A §6, adapted). Polls /metrics every 30 s; when
# requests are active and processed_tokens has not moved for 10 polls (5 min), dumps host stacks with gdb from a sidecar
# (ds4-gdb:local, --pid=container:, no sudo needed), records HANG-<label>, and stops the container.
O=$1; label=$2; SVC=dsv41-flash-exl3
KEY=$(grep -E '^(LITELLM_MASTER_KEY|DSV41_API_KEY)=' ~/llm/models/.env | head -1 | cut -d= -f2-)
last=-1; still=0
while sleep 30; do
  m=$(curl -s -m 10 -H "Authorization: Bearer $KEY" http://127.0.0.1:8001/metrics) || continue
  read -r tok active < <(echo "$m" | python3 -c 'import json,sys; m=json.load(sys.stdin); print(m["processed_tokens"], m["active"])' 2>/dev/null) || continue
  if [ "${active:-0}" -gt 0 ] && [ "$tok" = "$last" ]; then still=$((still+1)); else still=0; fi
  last=$tok
  if [ $still -ge 10 ]; then
    echo "$(date -Is) stall: processed_tokens=$tok active=$active for 5 min" >> "$O/HANG-$label"
    docker run --rm --pid=container:$SVC --cap-add SYS_PTRACE --security-opt seccomp=unconfined ds4-gdb:local \
      sh -c 'for d in /proc/[0-9]*; do tr "\\0" " " < $d/cmdline 2>/dev/null | grep -q "^/usr/local/bin/ds4-flash-rs" && p=${d#/proc/}; done; gdb -p $p -batch -ex "thread apply all bt"' > "$O/$label.hang-$(date +%s).stacks" 2>&1
    docker logs -t $SVC > "$O/$label.hang.server.log" 2>&1
    docker stop -t 30 $SVC; break
  fi
done
