#!/bin/bash
# Session Y G-0: flags-off identity of white-whale:7e6a429 and the promoted flips (cold prime, then C1 + plan1
# hashes; harness verdicts against the r82 digests / planning reference with WW_PREFIX_TURN_STEPS=0). The harness
# restores production at exit.
ROOT=/home/theo/llm/white-whale/.claude/worktrees/agent-a2e173eeb5747cc53
cd "$ROOT" || exit 2
S=$ROOT/benchmarks/results/agents/session-y-20261213
for _ in $(seq 1 60); do python3 -I "$S/idle_check.py" >> "$S/idle.log" 2>&1 && break; sleep 30; done
WW_IMAGE=white-whale:7e6a429 STOP_PRODUCTION=1 PRIME=cold PHASES=c1,plan1 WW_BENCH_OUT=$S/G0 WW_SESSION_DIR=$S \
    env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh \
    C P:WW_PREFIX_RESTORE_ASYNC=1,WW_TOKENIZER=fast C
echo "g0 exit $? xid $(journalctl -k -b 2>/dev/null | grep -ci xid)"
