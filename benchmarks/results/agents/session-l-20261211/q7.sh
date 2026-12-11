O=/home/theo/llm/white-whale/benchmarks/results/agents/session-l-20261211
cd $O
WW_IMAGE=white-whale:a4421c3 env -u SHELLOPTS bash queue.sh q7 "STEP=guard ARM=L PHASE=c1 WW_COLD_RESIDENT_FIRST=1"
mv guard-L-c1 guard-LA-c1
WW_IMAGE=white-whale:a4421c3 env -u SHELLOPTS bash queue.sh q7b "STEP=guard ARM=B PHASE=c1 WW_COLD_RESIDENT_FIRST=probe"
mv guard-B-c1 guard-Bp-c1
echo Q7 ALL DONE
