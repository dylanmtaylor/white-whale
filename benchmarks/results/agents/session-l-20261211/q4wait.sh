O=/home/theo/llm/white-whale/benchmarks/results/agents/session-l-20261211
cd $O
while ! grep -q 'QUEUE DONE\|rc=[1-9]\|FAULT' q3.log; do sleep 20; done
grep -q 'QUEUE DONE' q3.log || { echo "q3 failed, not starting q4"; exit 1; }
( while true; do echo "$(date +%s) $(nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader,nounits -i 1,2 | tr '\n' ' ')"; sleep 1; done ) > $O/vram-q4.txt 2>&1 &
sp=$!
WW_IMAGE=white-whale:a4421c3 env -u SHELLOPTS bash queue.sh q4 "STEP=boot ARM=B BOOT=BAR WW_COLD_RESIDENT_FIRST=1 WW_COLD_RING=96 WW_MOE_CACHE_GIB=82" "STEP=pair ARM=B HALF=a SRC=J-B" "STEP=guard ARM=L PHASE=prime WW_COLD_RESIDENT_FIRST=1 WW_COLD_RING=96 WW_MOE_CACHE_GIB=82" "STEP=guard ARM=B PHASE=prime WW_COLD_RESIDENT_FIRST=1" "STEP=guard ARM=B PHASE=c1 WW_COLD_RESIDENT_FIRST=1"
kill $sp
