#!/usr/bin/env bash
# A recipe-enabled libwhitewhale.a supplies the production peer and shard code.
set -euo pipefail
cd "$(dirname "$0")/.."
archive=${1:?supply the absolute path to a recipe-prefill libwhitewhale.a}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cuda=${CUDA_HOME:-/usr/local/cuda}
features=()
nm -g --defined-only "$archive" > "$scratch/symbols"
if grep -q ' T ds4_attn_flash_mirror$' "$scratch/symbols"; then
    features+=(-DTEST_FLASH_MIRROR)
fi
"$cuda/bin/nvcc" -std=c++17 -arch=sm_120f -include native/release_trace.cuh "${features[@]}" -c tests/moe_pressure.cu -o "$scratch/test.o"
wrap=()
while read -r symbol; do wrap+=(-Xlinker "--wrap=$symbol"); done < <(
    nm -g --defined-only "$scratch/test.o" | sed -n 's/.* T __wrap_//p'
)
"$cuda/bin/nvcc" --cudart shared "$scratch/test.o" "$archive" "${wrap[@]}" \
    -lcublasLt -lcublas -lcuda -ldl -o "$scratch/moe_pressure"
export CUDA_VISIBLE_DEVICES="" WW_SLOT_ASYNC_ALLOC=0 WW_FREE_ALL_DEVICES=0 WW_STAGE_STREAM=0
export WW_XFER_COLLECT=1 WW_COLLECT_SLICES=2 WW_HALF_COLLECT=1 LD_LIBRARY_PATH="$cuda/lib64:${LD_LIBRARY_PATH:-}"
WW_ASYNC_TRANSIENTS=0 "$scratch/moe_pressure"
if (( ${#features[@]} )); then WW_ASYNC_TRANSIENTS=0 "$scratch/moe_pressure" flash-mirror; fi
WW_ASYNC_TRANSIENTS=0 WW_FREE_ALL_DEVICES=1 "$scratch/moe_pressure" plain-retirement
WW_ASYNC_TRANSIENTS=0 "$scratch/moe_pressure" early-staging
WW_ASYNC_TRANSIENTS=0 "$scratch/moe_pressure" hc-side
WW_ASYNC_TRANSIENTS=0 "$scratch/moe_pressure" dense-workspace
WW_ASYNC_TRANSIENTS=0 WW_FREE_ALL_DEVICES=1 "$scratch/moe_pressure" dense-scratch-recovery
WW_ASYNC_TRANSIENTS=0 "$scratch/moe_pressure" hop-staging
WW_ASYNC_TRANSIENTS=0 "$scratch/moe_pressure" hop-staging-direct
WW_EXPAND_PREPARE_V2=1 WW_ASYNC_TRANSIENTS=0 "$scratch/moe_pressure" hop-staging-direct
WW_ASYNC_TRANSIENTS=0 "$scratch/moe_pressure" hop-collect
WW_ASYNC_TRANSIENTS=0 "$scratch/moe_pressure" upload-stream
WW_ASYNC_TRANSIENTS=0 "$scratch/moe_pressure" split-argmax
WW_ASYNC_TRANSIENTS=0 "$scratch/moe_pressure" expert-grid-fit
WW_ASYNC_TRANSIENTS=0 "$scratch/moe_pressure" expert-epilogue
WW_ASYNC_TRANSIENTS=1 "$scratch/moe_pressure" pooled-collect
WW_SLOT_ASYNC_ALLOC=1 WW_ASYNC_TRANSIENTS=1 "$scratch/moe_pressure" slot-pressure
WW_RECIPE_ASYNC_META=1 WW_ASYNC_TRANSIENTS=0 "$scratch/moe_pressure" cold-recipe
WW_RECIPE_ASYNC_META=0 WW_ASYNC_TRANSIENTS=0 "$scratch/moe_pressure" cold-recipe
WW_ASYNC_TRANSIENTS=0 "$scratch/moe_pressure" prompt-release
WW_ASYNC_TRANSIENTS=0 WW_FREE_ALL_DEVICES=1 "$scratch/moe_pressure" prefill-copy-hide
WW_ASYNC_TRANSIENTS=0 WW_FREE_ALL_DEVICES=0 "$scratch/moe_pressure" prefill-copy-hide
WW_ASYNC_TRANSIENTS=0 WW_FREE_ALL_DEVICES=1 "$scratch/moe_pressure" engram-return
WW_ASYNC_TRANSIENTS=0 WW_FREE_ALL_DEVICES=0 "$scratch/moe_pressure" engram-return
WW_ASYNC_TRANSIENTS=0 WW_FREE_ALL_DEVICES=1 "$scratch/moe_pressure" prefix-store
WW_ASYNC_TRANSIENTS=0 WW_FREE_ALL_DEVICES=0 "$scratch/moe_pressure" prefix-store
WW_ASYNC_TRANSIENTS=0 WW_FREE_ALL_DEVICES=1 "$scratch/moe_pressure" prompt-release
WW_ASYNC_TRANSIENTS=0 WW_FREE_ALL_DEVICES=1 WW_SLOT_ASYNC_ALLOC=1 "$scratch/moe_pressure" prompt-lanes
WW_ASYNC_TRANSIENTS=0 WW_FREE_ALL_DEVICES=0 "$scratch/moe_pressure" prompt-lanes
