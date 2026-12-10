#!/bin/bash
R=/home/theo/llm/white-whale/benchmarks/results/agents/identity-concurrency-20261211
EXTRA=WW_HEAD_PARALLEL_PREFILL=0 env -u SHELLOPTS bash /tmp/ident/boot2.sh M1-hp0-c1 white-whale:28ff1bc 1 c1 > /tmp/ident/M1.out 2>&1
sleep 30
EXTRA=WW_Q_BF16=0 env -u SHELLOPTS bash /tmp/ident/boot2.sh M2-qbf16off-c1 white-whale:28ff1bc 1 c1 > /tmp/ident/M2.out 2>&1
