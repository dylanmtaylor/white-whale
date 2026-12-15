#!/bin/bash
# run1.sh TAG BIN SET TEST [VAR=VAL...]: one test run through testlib.sh's t() (for bisect.py).
O=${O:-/tmp/ww-inv/benchmarks/results/agents/session-pack-1214-inv-20261215/T}
. /tmp/ww-inv/benchmarks/results/agents/session-pack-1214-inv-20261215/testlib.sh
t "$@"
