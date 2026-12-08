#!/bin/bash
# r78: the vLLM recipe (dsv41-flash-exl3) on the same six-cold client: model-cli stop, switch to vLLM, wait, warm up
# (one 5k cold prompt + one 60k cold prompt, kernels compile on first use), six_cold.py seed 880001 (cold for vLLM, the
# native S12/S16 seed) and seed 880101, Xid before/after, then model-cli stop + switch back to dsv41-flash-rust.
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r78-20261208
R=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine
L=$O/V.meta
export API_KEY=$(grep -E '^LITELLM_MASTER_KEY=' ~/llm/models/.env | head -1 | cut -d= -f2-)
xb=$(journalctl -k -b | grep -ci xid)
echo "start $(date -Is) xid_before=$xb" > $L
model-cli stop >> $L 2>&1
model-cli switch dsv41-flash-exl3 >> $L 2>&1
echo "switched $(date -Is)" >> $L
ok=0
for i in $(seq 1 240); do
  curl -s -m 5 -H "Authorization: Bearer $API_KEY" http://127.0.0.1:8001/v1/models | grep -q 'DeepSeek' && { ok=1; break; }
  sleep 5
done
echo "serving=$ok $(date -Is) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $L
if [ $ok = 1 ]; then
  (while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits -i 1,2 | tr '\n' ' ')"; sleep 2; done) > $O/V.vram & vs=$!
  python3 $R/tools/cold_prefill.py --no-metrics --timing-only 5000,990047 19000,990041 > $O/V.warm 2>&1
  echo "warm $(date -Is)" >> $L
  python3 -I $O/six_cold.py --seed 880001 > $O/V-six-880001.jsonl 2> $O/V-six-880001.err
  echo "six 880001 rc=$? $(date -Is)" >> $L
  python3 -I $O/six_cold.py --seed 880101 > $O/V-six-880101.jsonl 2> $O/V-six-880101.err
  echo "six 880101 rc=$? $(date -Is)" >> $L
  kill $vs
  docker logs --since 40m dsv41-flash-exl3 > $O/V.server.log 2>&1; gzip -f $O/V.server.log
fi
echo "xid_after=$(journalctl -k -b | grep -ci xid) $(date -Is)" >> $L
model-cli stop >> $L 2>&1
model-cli switch dsv41-flash-rust >> $L 2>&1
echo "restored $(date -Is) $(docker ps --format '{{.Names}} {{.Image}}' | grep dsv41)" >> $L
touch $O/V-DONE
