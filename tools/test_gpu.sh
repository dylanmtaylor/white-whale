#!/usr/bin/env bash
# White Whale GPU suite: the #[ignore]d CUDA/checkpoint tests (docs/testing.md, "GPU and checkpoint tests").
#
# Usage: env -u SHELLOPTS bash tools/test_gpu.sh [--no-features] [TEST_FILTER] [-- extra libtest args]
#   --no-features   build without recipe-prefill,flashinfer-prefill (default: the production feature set,
#                   which also compiles the feature-only GPU tests; needs WW_FLASHINFER_DIR)
#   TEST_FILTER     optional libtest name filter (e.g. cuda_index)
#
# Needs exclusive use of both inference GPUs: stop the serving profile first (docs/testing.md has the
# docker compose stop/up pair) and restart it afterwards. The script refuses to start while a compute
# process holds one of the cards. GPUs: WW_GPUS (default physical cards 1,2) become CUDA_VISIBLE_DEVICES;
# WW_TEST_DEVICE=0, WW_TEST_PEER=1; checkpoint tests read WW_TEST_PACK (default /mnt/models/dsv41-flash-exl3).
# Tests that need extra opt-in flags (WW_PREFILL_LT=1, WW_GPU_SLOT_TABLE=1, WW_FREE_ALL_DEVICES=1, ...) are
# listed by reason in docs/testing.md; export the flag and pass the test name as TEST_FILTER.
#
# Low-confidence tree speculation (WW_TREE_LOWCONF, docs/notes/tree-speculation-lowconf-2026-12-09.md section 8):
#   kernels (one GPU, bit-identity with the per-path chain kernel + masked-mean oracle, copy/remap helpers) and the
#   drafter candidates (checkpoint): env -u SHELLOPTS bash tools/test_gpu.sh cuda_tree_
#   end-to-end identity (checkpoint; ~2k and ~34k prompts, control and tree arms on one model, tokens + attention
#   and drafter snapshots; needs the production decode path, which this script does not export; its name does not
#   match the filter above):
#     WW_GROUP_ATTN=1 WW_GROUP_ROT=1 WW_GROUP_WIN=1 WW_FAST_ATTN=1 WW_FAST_ATTN_V2=1 WW_FAST_ATTN_V3=1 \
#     WW_FAST_ATTN_V3_MIN_ROWS=16 WW_GPU_INDEX=1 WW_GPU_COMPRESS=1 WW_DECODE_DEVICE_PAIRS=1 WW_PREFILL_GPU_POOL_PAIRS=1 \
#     WW_INDEX_SELECT_BATCH=1 WW_INDEX_SELECT_RADIX=1 WW_DECODE_INDEX_MMA=3 WW_QKV_PREP_FUSE=1 WW_SPLIT_ARGMAX=1 \
#     WW_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.5+survival:0.2 WW_CONFIDENCE_THRESHOLD=0.4 WW_SPEC_K_SOLO=9 \
#       env -u SHELLOPTS bash tools/test_gpu.sh cuda_e2e_tree_lowconf -- --nocapture
#
# Decode expert balance (WW_BALANCE_PLAN + WW_EXPERT_BALANCE, docs/notes/expert-balance-2026-12-12.md): end-to-end
#   identity on the checkpoint (~2k and ~34k prompts; arms off / on / on bias -2 / off on one model: tokens over >= 200
#   decode steps, attention and drafter snapshots, moved jobs > 0). Needs the pinned hot set, a balance plan
#   (tools/make_balance_plan.py; --synthetic 8 when no stats file exists) and the production decode path above:
#     python3 tools/make_balance_plan.py --synthetic 8 --cold plans/cold-local.json --out /tmp/balance-synth.json
#     WW_HOT_PIN=1 WW_COLD_PLAN=$PWD/plans/cold-local.json WW_COLD_PROMPT=1 WW_BALANCE_PLAN=/tmp/balance-synth.json \
#     WW_EXPERT_PARALLEL=1 WW_EXPERT_STAGED=1 WW_GPU_DISPATCH=1 WW_GPU_SLOT_TABLE=1 WW_FAST_BUILD=1 WW_EXPERT_GRID_FIT=1 \
#     WW_GROUP_ATTN=1 WW_GROUP_ROT=1 WW_GROUP_WIN=1 WW_FAST_ATTN=1 WW_FAST_ATTN_V2=1 WW_FAST_ATTN_V3=1 \
#     WW_FAST_ATTN_V3_MIN_ROWS=16 WW_GPU_INDEX=1 WW_GPU_COMPRESS=1 WW_DECODE_DEVICE_PAIRS=1 WW_PREFILL_GPU_POOL_PAIRS=1 \
#     WW_INDEX_SELECT_BATCH=1 WW_INDEX_SELECT_RADIX=1 WW_DECODE_INDEX_MMA=3 WW_QKV_PREP_FUSE=1 WW_SPLIT_ARGMAX=1 \
#     WW_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.5+survival:0.2 WW_CONFIDENCE_THRESHOLD=0.4 WW_SPEC_K_SOLO=9 \
#       env -u SHELLOPTS bash tools/test_gpu.sh cuda_expert_balance_identity -- --nocapture
#
# Decode graphs (WW_DECODE_GRAPH=2, docs/notes/decode-graph-50k-2026-12-12.md section 8): end-to-end identity on the
#   checkpoint (~2k and ~34k prompts, >= 200 greedy decode steps per arm; arms eager / graphs / graphs after a runtime
#   flag change / eager on one model, tokens + attention snapshot equal, graphs replayed, no host sync inside a
#   recording). Boot environment WW_DECODE_GRAPH=2 plus the production decode path (the tree section's flags):
#     WW_DECODE_GRAPH=2 WW_GROUP_ATTN=1 WW_GROUP_ROT=1 WW_GROUP_WIN=1 WW_FAST_ATTN=1 WW_FAST_ATTN_V2=1 WW_FAST_ATTN_V3=1 \
#     WW_FAST_ATTN_V3_MIN_ROWS=16 WW_GPU_INDEX=1 WW_GPU_COMPRESS=1 WW_DECODE_DEVICE_PAIRS=1 WW_PREFILL_GPU_POOL_PAIRS=1 \
#     WW_INDEX_SELECT_BATCH=1 WW_INDEX_SELECT_RADIX=1 WW_DECODE_INDEX_MMA=3 WW_QKV_PREP_FUSE=1 WW_SPLIT_ARGMAX=1 \
#     WW_FUSE_RESIDUAL=1 WW_GPU_DISPATCH=1 WW_GPU_SLOT_TABLE=1 WW_TP_DENSE=1 WW_DECODE_ARENA=2 \
#     WW_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.5+survival:0.2 WW_CONFIDENCE_THRESHOLD=0.4 WW_SPEC_K_SOLO=9 \
#       env -u SHELLOPTS bash tools/test_gpu.sh cuda_e2e_decode_graph_identity -- --nocapture
#
# Speculative sampling (WW_SPEC_SAMPLING, docs/notes/spec-sampling-2026-12-10.md): one GPU, no checkpoint;
# ds4_spec_verify vs the CPU reference on random rows (<= 1 % of rows may differ by float ULPs), the device
# committed-token histogram (chi2), ds4_markov_sample's rows and draws, and the adaptive draft
# (WW_SPEC_SAMPLING_ADAPTIVE_TAU: argmax decisions, one-hot rows, the verify histogram on a one-hot row):
#   env -u SHELLOPTS bash tools/test_gpu.sh spec_sampling_kernels -- --nocapture
#
# Split verification and device feed (WW_SPEC_VERIFY_SPLIT, WW_SPEC_SAMPLING_DEVICE,
# docs/notes/planning-gap-ledger-2026-12-12.md section 10):
#   kernels (no checkpoint; the split kernel bit-identical to ds4_spec_verify at 1-256 blocks per row, the device feed's
#   async read-back and scatter on one GPU and onto the peer):
#     env -u SHELLOPTS bash tools/test_gpu.sh spec_verify_split_kernel -- --nocapture
#     env -u SHELLOPTS bash tools/test_gpu.sh spec_sampling_device_kernels -- --nocapture
#   end-to-end identity (checkpoint; seeded T = 1, arms control / split 32 / split 7 / feed / split + feed / control, one
#   session >= 200 decode steps, then two concurrent sessions: every step's committed tokens and the spec_sampling
#   counters must equal the control's; needs the device embedding gather and the production decode path, which this
#   script does not export):
#     WW_GPU_EMBED=1 WW_GROUP_ATTN=1 WW_GROUP_ROT=1 WW_GROUP_WIN=1 WW_FAST_ATTN=1 WW_FAST_ATTN_V2=1 WW_FAST_ATTN_V3=1 \
#     WW_FAST_ATTN_V3_MIN_ROWS=16 WW_GPU_INDEX=1 WW_GPU_COMPRESS=1 WW_DECODE_DEVICE_PAIRS=1 WW_PREFILL_GPU_POOL_PAIRS=1 \
#     WW_INDEX_SELECT_BATCH=1 WW_INDEX_SELECT_RADIX=1 WW_DECODE_INDEX_MMA=3 WW_QKV_PREP_FUSE=1 WW_SPLIT_ARGMAX=1 \
#     WW_CONFIDENCE_POLICY=fixed:0.4+survival:0.2/fixed:0.5+survival:0.2 WW_CONFIDENCE_THRESHOLD=0.4 WW_SPEC_K_SOLO=9 \
#       env -u SHELLOPTS bash tools/test_gpu.sh cuda_spec_sampling_verify_split_matches -- --nocapture
#
# Lenient acceptance (WW_SPEC_ACCEPT=typical, src/spec_accept.rs): one GPU, no checkpoint; ds4_spec_typical vs the CPU
# reference (<= 1 % of rows may differ near the threshold), own tokens equal to ds4_argmax / ds4_sample:
#   env -u SHELLOPTS bash tools/test_gpu.sh spec_accept_kernel -- --nocapture
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# shellcheck source=ww_env.sh
source tools/ww_env.sh; ww_env_import  # legacy-prefix exports -> WW_*
features=(--features recipe-prefill,flashinfer-prefill)
if [[ ${1:-} == --no-features ]]; then features=(); shift; fi
filter=()
if [[ $# -gt 0 && $1 != -- ]]; then filter=("$1"); shift; fi
[[ ${1:-} == -- ]] && shift
gpus=${WW_GPUS:-1,2}
uuids=$(nvidia-smi -i "$gpus" --query-gpu=uuid --format=csv,noheader | paste -sd,)
[[ -n $uuids ]] || { echo "test_gpu: no GPUs for WW_GPUS=$gpus" >&2; exit 1; }
busy=$(nvidia-smi -i "$gpus" --query-compute-apps=pid,process_name --format=csv,noheader || true)
if [[ -n $busy ]]; then
    echo "test_gpu: the inference GPUs are in use; stop the serving profile first:" >&2
    echo "$busy" >&2
    exit 1
fi
if [[ ${#features[@]} -gt 0 && -z ${WW_FLASHINFER_DIR:-} ]]; then
    echo "test_gpu: set WW_FLASHINFER_DIR (FlashInfer 946200de) or pass --no-features" >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES=$uuids WW_TEST_DEVICE=${WW_TEST_DEVICE:-0} WW_TEST_PEER=${WW_TEST_PEER:-1} \
    WW_TEST_CUDA_DEVICE=${WW_TEST_CUDA_DEVICE:-0} WW_TEST_PACK=${WW_TEST_PACK:-/mnt/models/dsv41-flash-exl3}
# The production engine flags the fixtures were validated with (same set as docs/testing.md).
export WW_DRAFTER=code WW_PREFIX_RAM_MIB=1024 WW_PREFIX_DISK_MIB=0 WW_PREFIX_DIR= WW_PROMPT_LOOKUP=1 \
    WW_OUTPUT_LOOKUP=repeated WW_ADAPTIVE_LOOKUP=1 WW_LOOKUP_K=128 WW_C1_OUTPUT_CONSENSUS=1 WW_AGENT_TEXT_CACHE=1 \
    WW_IDLE_TOOL_PREFILL_MAX_TOKENS=32768 WW_BATCH_TOPK=1 WW_EXTEND_REPETITION=1 WW_HEAD_ROW_TILES=1 \
    WW_EXPERT_EVICTION=lfu
exec cargo test --release --locked "${features[@]}" "${filter[@]}" -- --include-ignored --test-threads=1 "$@"
