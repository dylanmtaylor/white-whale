cd /home/theo/llm/white-whale
export WW_COLD_PLAN=/home/theo/llm/white-whale/plans/cold-local.json WW_COLD_PROMPT=1 WW_RECIPE_PREFILL=1 WW_RES_ACQUIRE_LITE=1 \
  WW_PROMPT_GROUPS=4 WW_HALF_STAGE=1 WW_WIDE_STAGE=1 WW_FUSED_FINISH=1 WW_PROMPT_THREADS=1 WW_EXPERT_STAGED=1 \
  WW_FLASHINFER_DIR=$HOME/.cache/flashinfer-946200de-handoff
flock -n /tmp/ds4-gpu-job.lock timeout 1500 env -u SHELLOPTS bash tools/test_gpu.sh cold_resident_first_matches_ring -- --nocapture
echo "rc=$?"
