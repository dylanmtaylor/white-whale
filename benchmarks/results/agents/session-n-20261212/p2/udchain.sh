cd /home/theo/llm/white-whale
export WW_IMAGE=white-whale:c47ad99 HOLD_MAX_S=7200
env -u SHELLOPTS bash benchmarks/results/agents/session-n-20261212/p2/queue.sh UDE "STEP=boot ARM=E BOOT=Eud" && env -u SHELLOPTS bash benchmarks/results/agents/session-n-20261212/p2/ud.sh Eud g1 g2 t1a t1b && env -u SHELLOPTS bash benchmarks/results/agents/session-n-20261212/p2/queue.sh UDW "STEP=boot ARM=W BOOT=Wud" && env -u SHELLOPTS bash benchmarks/results/agents/session-n-20261212/p2/ud.sh Wud g1 g2 t1a t1b
echo "CHAIN rc=$?"
