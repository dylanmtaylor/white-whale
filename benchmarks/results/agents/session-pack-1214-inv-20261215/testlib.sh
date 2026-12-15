# Session pack-1214-inv GPU test helpers (sourced). t TAG BIN ENVSET TEST [VAR=VAL...]: run one test of a copied test
# binary ($S/bin/white_whale-BIN, cwd = its checkout) with a clean environment:
#   T = tools/test_gpu.sh's exports (the GPU suite's env), P = production.env's WW_* (without container paths), then T's
#   exports on top (as the session-pack-1214 reruns did: env $PROD tools/test_gpu.sh); extra VAR=VAL last.
S=/tmp/ww-inv/benchmarks/results/agents/session-pack-1214-inv-20261215
O=${O:-$S/T}; mkdir -p "$O"
X0=$(cat "$S/X0")
log() { echo "$(date -Is) $*" | tee -a "$O/runs.log" >> "$S/run.log"; }
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
UUIDS=$(nvidia-smi -i 1,2 --query-gpu=uuid --format=csv,noheader | paste -sd,)
BASE=(CUDA_VISIBLE_DEVICES="$UUIDS" WW_TEST_DEVICE=0 WW_TEST_PEER=1 WW_TEST_CUDA_DEVICE=0
      WW_TEST_PACK=/mnt/models/dsv41-flash-1214-exl3 WW_PACK=/mnt/models/dsv41-flash-1214-exl3)
TEXP=(WW_DRAFTER=released WW_PREFIX_RAM_MIB=1024 WW_PREFIX_DISK_MIB=0 WW_PREFIX_DIR= WW_PROMPT_LOOKUP=1
      WW_OUTPUT_LOOKUP=repeated WW_ADAPTIVE_LOOKUP=1 WW_LOOKUP_K=128 WW_C1_OUTPUT_CONSENSUS=1 WW_AGENT_TEXT_CACHE=1
      WW_IDLE_TOOL_PREFILL_MAX_TOKENS=32768 WW_BATCH_TOPK=1 WW_EXTEND_REPETITION=1 WW_HEAD_ROW_TILES=1
      WW_EXPERT_EVICTION=lfu)
mapfile -t PROD < <(grep -E '^WW_' /tmp/ww-inv/benchmarks/harness/production.env | grep -vE '^WW_(COLD_PLAN|SWAP_DIR|PREFIX_DIR)=')
gpus_free() { [ -z "$(nvidia-smi -i 1,2 --query-compute-apps=pid --format=csv,noheader)" ]; }
t() {
    local tag=$1 bin=$2 set=$3 name=$4; shift 4
    local dir=/tmp/ww-inv; [[ $bin == 1017* ]] && dir=/tmp/ww-1017
    local envs=("${BASE[@]}")
    [ "$set" = P ] && envs+=("${PROD[@]}")
    envs+=("${TEXP[@]}" "$@")
    gpus_free || { log "$tag: GPUs 1/2 busy: refuse"; return 9; }
    local t0; t0=$(date +%s)
    printf '%s\n' "${envs[@]}" | grep -v '^CUDA_VISIBLE' > "$O/$tag.env"
    ( cd "$dir" && env -i PATH="$PATH" HOME="$HOME" RUST_BACKTRACE=1 "${envs[@]}" timeout 1800 "$S/bin/white_whale-$bin" "$name" \
        --include-ignored --exact --test-threads=1 --nocapture ) > "$O/$tag.log" 2>&1
    local rc=$?
    log "$tag [$bin $set $* ] $name rc=$rc in $(( $(date +%s) - t0 )) s: $(grep -E '^test result:' "$O/$tag.log" | tail -1 | cut -c1-60)"
    grep -E 'DIAG|DIAGH|DIAGK|panicked|left:|right:|Error:|mismatch' "$O/$tag.log" | head -24 | cut -c1-400 | sed 's/^/    /' | tee -a "$O/runs.log" >> "$S/run.log"
    local x; x=$(xid); [ "$x" = "$X0" ] || { log "Xid changed ($X0 -> $x) after $tag"; exit 5; }
    return 0
}
