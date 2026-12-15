#!/bin/bash
# usage: build_one.sh NAME: the /tmp/ww-inv working tree's test binary as bin/white_whale-NAME (diff in NAME.patch).
S=/tmp/ww-inv/benchmarks/results/agents/session-pack-1214-inv-20261215
git -C /tmp/ww-inv diff -- src/ native/ > "$S/$1.patch"
env -u SHELLOPTS bash "$S/build_tests.sh" /tmp/ww-inv "$1"
