#!/bin/bash
# Session Q GPU tests (production must already be stopped by the caller, or STOP=1 stops it here).
# Usage: gpu_tests.sh NAME   NAME in split | graph | balance-synth | balance-prod
# Holds the harness GPU lock for the duration. Writes <out>/test-NAME.log and test-NAME.rc. No restore here.
ROOT=/home/theo/llm/white-whale; cd "$ROOT" || exit 2
O=$ROOT/benchmarks/results/agents/session-q-20261212; NAME=$1
export WW_FLASHINFER_DIR=$HOME/.cache/flashinfer-946200de-handoff
xid() { journalctl -k -b 2>/dev/null | grep -ci xid || true; }
exec 9>>/tmp/ds4-gpu-job.lock
flock -w 900 9 || { echo "lock busy" > "$O/test-$NAME.log"; echo 90 > "$O/test-$NAME.rc"; exit 90; }
docker ps -a --format '{{.Names}}' | grep -qx white-whale-bench && { echo "bench container exists" > "$O/test-$NAME.log"; echo 91 > "$O/test-$NAME.rc"; exit 91; }
pgrep -x cargo >/dev/null && { echo "a cargo build is running" > "$O/test-$NAME.log"; echo 92 > "$O/test-$NAME.rc"; exit 92; }
if [ "${STOP:-0}" = 1 ]; then python3 tools/ww down > "$O/test-$NAME.down.log" 2>&1; fi
for _ in $(seq 1 60); do [ -z "$(nvidia-smi -i 1,2 --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 2; done
X0=$(xid)
prod_env() { set -a; . benchmarks/harness/production.env; set +a; unset WW_PREFIX_DIR WW_SWAP_DIR
    export WW_COLD_PLAN=$ROOT/plans/cold-local.json
    # GRID0=1: no prefix-grid restores. The e2e tests run arm 0 cold and restore the prompt in later arms; with the
    # grid on, a later arm restores the 3,520-token last-prefix snapshot and computes a 56-row tail, a different row
    # count (kernel family) than the cold 1,528-row chunk, so greedy tokens differ by design at token 26 (session Q)
    [ "${GRID0:-0}" = 1 ] && export WW_PREFIX_GRID=0; }
# tree-section decode flags (tools/test_gpu.sh header), used by the graph and balance identity tests
DECODE="WW_GROUP_ATTN=1 WW_GROUP_ROT=1 WW_GROUP_WIN=1 WW_FAST_ATTN=1 WW_FAST_ATTN_V2=1 WW_FAST_ATTN_V3=1 WW_FAST_ATTN_V3_MIN_ROWS=16 WW_GPU_INDEX=1 WW_GPU_COMPRESS=1 WW_DECODE_DEVICE_PAIRS=1 WW_PREFILL_GPU_POOL_PAIRS=1 WW_INDEX_SELECT_BATCH=1 WW_INDEX_SELECT_RADIX=1 WW_DECODE_INDEX_MMA=3 WW_QKV_PREP_FUSE=1 WW_SPLIT_ARGMAX=1 WW_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.5+survival:0.2 WW_CONFIDENCE_THRESHOLD=0.4 WW_SPEC_K_SOLO=9"
rc=0
{
echo "start $(date -Is) xid=$X0"
case $NAME in
split)
    env -u SHELLOPTS bash tools/test_gpu.sh spec_verify_split_kernel -- --nocapture; r1=$?
    echo "=== spec_verify_split_kernel rc=$r1"
    env -u SHELLOPTS bash tools/test_gpu.sh spec_sampling_device_kernels -- --nocapture; r2=$?
    echo "=== spec_sampling_device_kernels rc=$r2"
    r3=99
    if [ $r1 = 0 ] && [ $r2 = 0 ]; then
        ( prod_env; env | grep -E '^WW_(HOP_FUSION|DECODE_ARENA|HC_SIDE|GPU_EMBED|COLD_PLAN)=' | sort
          env -u SHELLOPTS bash tools/test_gpu.sh cuda_spec_sampling_verify_split_matches -- --nocapture ); r3=$?
    fi
    echo "=== cuda_spec_sampling_verify_split_matches (production.env) rc=$r3"
    rc=$(( r1 | r2 | r3 )) ;;
graph)
    # production.env (as the bracket boot) + WW_DECODE_GRAPH=2: the test opens chunk 2048, which needs WW_TP2_PREFILL=1
    ( prod_env; export WW_DECODE_GRAPH=2
      env -u SHELLOPTS bash tools/test_gpu.sh cuda_e2e_decode_graph_identity -- --nocapture ); rc=$?
    echo "=== cuda_e2e_decode_graph_identity rc=$rc" ;;
graph-min)
    # the documented test_gpu.sh flags + WW_TP2_PREFILL=1 (chunk 2048 needs it); no other production flag
    ( export WW_DECODE_GRAPH=2 WW_TP2_PREFILL=1 WW_FUSE_RESIDUAL=1 WW_GPU_DISPATCH=1 WW_GPU_SLOT_TABLE=1 WW_TP_DENSE=1 WW_DECODE_ARENA=2 $DECODE
      env -u SHELLOPTS bash tools/test_gpu.sh cuda_e2e_decode_graph_identity -- --nocapture ); rc=$?
    echo "=== cuda_e2e_decode_graph_identity (graph-min) rc=$rc" ;;
graph-nolookup)
    # production.env + WW_DECODE_GRAPH=2 as "graph", but without cross-arm draft state (agent text cache, output and
    # prompt lookup off): tools/test_gpu.sh's fixed exports replicated by hand, then overridden
    ( prod_env; export WW_DECODE_GRAPH=2
      uuids=$(nvidia-smi -i 1,2 --query-gpu=uuid --format=csv,noheader | paste -sd,)
      export CUDA_VISIBLE_DEVICES=$uuids WW_TEST_DEVICE=0 WW_TEST_PEER=1 WW_TEST_CUDA_DEVICE=0 WW_TEST_PACK=/mnt/models/dsv41-flash-exl3
      export WW_DRAFTER=code WW_PREFIX_RAM_MIB=1024 WW_PREFIX_DISK_MIB=0 WW_PREFIX_DIR= WW_LOOKUP_K=128 WW_C1_OUTPUT_CONSENSUS=1 \
          WW_IDLE_TOOL_PREFILL_MAX_TOKENS=32768 WW_BATCH_TOPK=1 WW_EXTEND_REPETITION=1 WW_HEAD_ROW_TILES=1 WW_EXPERT_EVICTION=lfu
      export WW_PROMPT_LOOKUP=0 WW_OUTPUT_LOOKUP=0 WW_ADAPTIVE_LOOKUP=0 WW_AGENT_TEXT_CACHE=0
      cargo test --release --locked --features recipe-prefill,flashinfer-prefill cuda_e2e_decode_graph_identity -- --include-ignored --test-threads=1 --nocapture ); rc=$?
    echo "=== cuda_e2e_decode_graph_identity (graph-nolookup) rc=$rc" ;;
graph-cold|balance-synth-cold|balance-prod-cold)
    # every arm computes the prompt cold: tools/test_gpu.sh's exports replicated by hand with the prefix RAM tier at
    # 0 MiB (arm 0 runs cold and later arms restored the prompt, which under production.env changes the decode by
    # itself: the split test's own first arm shows it, 323 against 327 steps); lookups as test_gpu.sh sets them
    P=${BALANCE_PLAN:-/tmp/balance-synth.json}
    ( prod_env
      uuids=$(nvidia-smi -i 1,2 --query-gpu=uuid --format=csv,noheader | paste -sd,)
      export CUDA_VISIBLE_DEVICES=$uuids WW_TEST_DEVICE=0 WW_TEST_PEER=1 WW_TEST_CUDA_DEVICE=0 WW_TEST_PACK=/mnt/models/dsv41-flash-exl3
      export WW_DRAFTER=code WW_PREFIX_RAM_MIB=0 WW_PREFIX_DISK_MIB=0 WW_PREFIX_DIR= WW_PROMPT_LOOKUP=1 \
          WW_OUTPUT_LOOKUP=repeated WW_ADAPTIVE_LOOKUP=1 WW_LOOKUP_K=128 WW_C1_OUTPUT_CONSENSUS=1 WW_AGENT_TEXT_CACHE=1 \
          WW_IDLE_TOOL_PREFILL_MAX_TOKENS=32768 WW_BATCH_TOPK=1 WW_EXTEND_REPETITION=1 WW_HEAD_ROW_TILES=1 WW_EXPERT_EVICTION=lfu
      # NOLOOKUP=1: no cross-arm draft state either (agent text cache, output / prompt lookup off)
      [ "${NOLOOKUP:-0}" = 1 ] && export WW_PROMPT_LOOKUP=0 WW_OUTPUT_LOOKUP=0 WW_ADAPTIVE_LOOKUP=0 WW_AGENT_TEXT_CACHE=0 WW_C1_OUTPUT_CONSENSUS=0
      case $NAME in
      graph-cold) export WW_DECODE_GRAPH=2; T=cuda_e2e_decode_graph_identity ;;
      balance-*) export WW_HOT_PIN=1 WW_COLD_PROMPT=1 WW_BALANCE_PLAN=$P; T=cuda_expert_balance_identity
          [ $NAME = balance-synth-cold ] && unset WW_FETCH_SPLIT WW_HOP_FUSION WW_HOP_FUSION_MODE WW_HOP_FUSION_TP_RETURN WW_EARLY_STAGING ;;
      esac
      env | grep -E '^WW_(HOP_FUSION|FETCH_SPLIT|EARLY_STAGING|BALANCE_PLAN|PREFIX_RAM_MIB|PREFIX_GRID|DECODE_GRAPH)=' | sort
      cargo test --release --locked --features recipe-prefill,flashinfer-prefill $T -- --include-ignored --test-threads=1 --nocapture ); rc=$?
    echo "=== $NAME rc=$rc" ;;
balance-synth|balance-prod)
    P=${BALANCE_PLAN:-/tmp/balance-synth.json}
    [ -f "$P" ] || python3 tools/make_balance_plan.py --synthetic 8 --cold plans/cold-local.json --out "$P"
    # production.env (the test opens chunk 2048: needs WW_TP2_PREFILL=1) + the plan; balance-synth drops the
    # production collect path (fetch split, fused hop collect, early staging), balance-prod keeps it (review M2)
    ( prod_env; export WW_HOT_PIN=1 WW_COLD_PROMPT=1 WW_BALANCE_PLAN=$P
      if [ $NAME = balance-synth ]; then
          unset WW_FETCH_SPLIT WW_HOP_FUSION WW_HOP_FUSION_MODE WW_HOP_FUSION_TP_RETURN WW_EARLY_STAGING
      fi
      env | grep -E '^WW_(HOP_FUSION|FETCH_SPLIT|EARLY_STAGING|BALANCE_PLAN|TP2_PREFILL)=' | sort
      env -u SHELLOPTS bash tools/test_gpu.sh cuda_expert_balance_identity -- --nocapture ); rc=$?
    echo "=== cuda_expert_balance_identity ($NAME) rc=$rc" ;;
*) echo "unknown test set $NAME"; rc=64 ;;
esac
X1=$(xid); echo "end $(date -Is) xid=$X1"; [ "$X1" = "$X0" ] || { echo "NEW XID $X0 -> $X1"; rc=95; }
} > "$O/test-$NAME.log" 2>&1
echo $rc > "$O/test-$NAME.rc"
exit $rc
