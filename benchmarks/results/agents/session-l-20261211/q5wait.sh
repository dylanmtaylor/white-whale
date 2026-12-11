O=/home/theo/llm/white-whale/benchmarks/results/agents/session-l-20261211
cd $O
while ! grep -q 'QUEUE DONE\|rc=[1-9]\|FAULT\|failed' q4.log; do sleep 20; done
grep -q 'QUEUE DONE' q4.log || { echo "q4 failed, not starting q5"; exit 1; }
WW_IMAGE=white-whale:a4421c3 env -u SHELLOPTS bash queue.sh q5 "STEP=cold ARM=K PICK=3 BOOT=KA3 SRC=J-B WW_COLD_RESIDENT_FIRST=1" "STEP=cold ARM=K PICK=4 BOOT=KA4 SRC=J-B WW_COLD_RESIDENT_FIRST=1"
