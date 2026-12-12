#!/bin/bash
# Session Q: run step4.sh noplan once the plan boot (S4plan) has finished and production is back.
S=/home/theo/llm/white-whale/benchmarks/results/agents/session-q-20261212
for i in $(seq 1 1440); do [ -e "$S/S4plan/DONE" ] && break; sleep 15; done
[ -e "$S/S4plan/DONE" ] || exit 3
for i in $(seq 1 40); do docker ps --format '{{.Names}} {{.Status}}' | grep -q '^white-whale .*(healthy)' && break; sleep 15; done
sleep 30
env -u SHELLOPTS bash "$S/step4.sh" noplan
