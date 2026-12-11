O=/home/theo/llm/white-whale/benchmarks/results/agents/session-l-20261211
cd $O
while ! grep -q 'QUEUE DONE\|rc=[1-9]\|FAULT\|failed' q5.log; do sleep 20; done
grep -q 'QUEUE DONE' q5.log || { echo "q5 failed, not starting q6"; exit 1; }
WW_IMAGE=white-whale:a4421c3 env -u SHELLOPTS bash queue.sh q6 "STEP=boot ARM=B BOOT=BAg2 WW_COLD_RESIDENT_FIRST=1" "STEP=g2 ARM=B" "STEP=release"
