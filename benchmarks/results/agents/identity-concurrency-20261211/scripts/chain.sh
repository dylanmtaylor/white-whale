#!/bin/bash
until [ -e /home/theo/llm/white-whale/benchmarks/results/agents/identity-concurrency-20261211/B1-grid1-seq/DONE ]; do sleep 20; done
sleep 30
env -u SHELLOPTS bash /tmp/ident/boot.sh A1-grid0-c3 white-whale:28ff1bc 0 c3 > /tmp/ident/A1.out 2>&1
sleep 30
env -u SHELLOPTS bash /tmp/ident/boot.sh C1-31c-grid1-c3 white-whale:31c2377 1 c3 > /tmp/ident/C1.out 2>&1
