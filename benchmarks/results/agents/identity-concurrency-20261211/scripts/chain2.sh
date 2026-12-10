#!/bin/bash
until [ -e /home/theo/llm/white-whale/benchmarks/results/agents/identity-concurrency-20261211/C1-31c-grid1-c3/DONE ]; do sleep 20; done
sleep 30
EXTRA=WW_HEAD_PARALLEL_MIXED=1 env -u SHELLOPTS bash /tmp/ident/boot2.sh H1-grid1-hpmixed-c3 white-whale:28ff1bc 1 c3 > /tmp/ident/H1.out 2>&1
