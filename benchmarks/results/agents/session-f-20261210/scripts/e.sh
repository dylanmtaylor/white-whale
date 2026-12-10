#!/bin/bash
# After d.sh: planning C3 (default history seed, greedy) on the restored production engine (white-whale:28ff1bc) to check
# whether production reproduces session D's C3 reference 6a67ed038993.
R=/home/theo/llm/white-whale/benchmarks/results/agents/session-f-20261210
until [ -e $R/ilv2/DONE ]; do sleep 15; done
D=$R/prodc3; mkdir -p $D
for i in $(seq 1 60); do docker ps --format '{{.Names}} {{.Status}}' | grep -q '^white-whale .*(healthy)' && break; sleep 10; done
echo "$(date -Is) start image=$(docker inspect -f '{{.Config.Image}}' white-whale) $(docker image inspect -f '{{.Id}}' white-whale:latest | cut -c8-19)" >> $D/run.log
python3 /tmp/sessf/ww.py metrics $D/P-c3.m0.json
python3 /home/theo/llm/white-whale/tools/app_build.py --tasks planning --clients 3 --transcripts $D/P-c3-tr \
  --log-cmd 'docker logs -t --since {since} white-whale' > $D/P-c3.jsonl 2> $D/P-c3.err
echo "$(date -Is) rc=$? xid=$(journalctl -k --no-pager | grep -c 'NVRM: Xid')" >> $D/run.log
python3 /tmp/sessf/ww.py metrics $D/P-c3.m1.json
echo DONE >> $D/run.log
