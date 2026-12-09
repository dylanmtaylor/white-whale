#!/usr/bin/env bash
# Build the White Whale engine image (docs/notes/portability-2026-12-09.md).
#
# Usage: deploy/build-image.sh [source|host] [TAG]
#   source  (default) self-contained image from this checkout: deploy/Dockerfile.source compiles the engine
#           in a pinned nvidia/cuda:13.5.0-devel builder and bundles the CUDA runtime libraries. Needs only
#           Docker with BuildKit and the model pack's recipe/ directory. Run the result with
#           --env-file deploy/bundled-cuda.env (host CUDA bind moved out of the way).
#   host    the workstation's fast path: cargo build on the host (Rust 1.100, CUDA 13.5 toolkit, FlashInfer
#           checkout in WW_FLASHINFER_DIR), then the root Dockerfile copies target/release/ds4-flash-rs; the
#           container mounts the host toolkit (WW_CUDA_DIR, default /usr/local/cuda).
#   TAG     default ${WW_TP2_IMAGE:-ds4-flash-rs:ww-env-latest}, the image deploy/profiles/tp2-prefill.yml runs
#
# Environment: WW_MODEL_DIR (default /mnt/models/dsv41-flash-exl3), WW_RECIPE_DIR (default
# $WW_MODEL_DIR/recipe), WW_FLASHINFER_DIR (host: required; source: optional offline copy, else fetched),
# WW_CUDA_DIR (host: toolkit, default /usr/local/cuda), CARGO_BUILD_JOBS, DRY_RUN=1 (print the commands).
# Unset WW_* names above are also read from deploy/.env.
# Run with `env -u SHELLOPTS bash deploy/build-image.sh ...` on hosts that export SHELLOPTS.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# shellcheck source=../tools/ww_env.sh
source tools/ww_env.sh; ww_env_import  # legacy-prefix exports -> WW_*
die() { echo "build-image: $*" >&2; exit 1; }
# deploy/.env (the setup file compose reads with --env-file) fills the build names that are not exported.
if [[ -f deploy/.env ]]; then
    while IFS='=' read -r k v; do
        [[ $k =~ ^WW_(MODEL_DIR|RECIPE_DIR|FLASHINFER_DIR|CUDA_DIR|TP2_IMAGE)$ && -z ${!k:-} && -n $v ]] && export "$k=$v"
    done < deploy/.env
fi
run() { if [[ ${DRY_RUN:-0} == 1 ]]; then printf '+'; printf ' %q' "$@"; echo; else "$@"; fi; }

mode=${1:-source}
tag=${2:-${WW_TP2_IMAGE:-ds4-flash-rs:ww-env-latest}}
rev=$(git rev-parse HEAD 2>/dev/null || echo unknown)
git diff --quiet HEAD -- 2>/dev/null || echo "build-image: warning: the checkout has uncommitted changes (revision label $rev)" >&2
recipe=${WW_RECIPE_DIR:-${WW_MODEL_DIR:-/mnt/models/dsv41-flash-exl3}/recipe}
[[ -f $recipe/kernels/xmoe_do_i8/dof_gemm.cu ]] \
    || die "$recipe/kernels/xmoe_do_i8/dof_gemm.cu not found: set WW_MODEL_DIR (model pack) or WW_RECIPE_DIR"

case $mode in
source)
    args=(-f deploy/Dockerfile.source --build-context "recipe=$recipe" --build-arg "REVISION=$rev")
    [[ -n ${WW_FLASHINFER_DIR:-} ]] && args+=(--build-context "flashinfer=$WW_FLASHINFER_DIR")
    [[ -n ${CARGO_BUILD_JOBS:-} ]] && args+=(--build-arg "CARGO_BUILD_JOBS=$CARGO_BUILD_JOBS")
    run docker build "${args[@]}" -t "$tag" .
    ;;
host)
    [[ -n ${WW_FLASHINFER_DIR:-} ]] || die "host build: set WW_FLASHINFER_DIR to a FlashInfer 946200de checkout (csrc/, include/)"
    [[ -z ${CARGO_TARGET_DIR:-} ]] || die "host build: unset CARGO_TARGET_DIR (the Dockerfile copies target/release/ds4-flash-rs)"
    run env CUDA_HOME="${WW_CUDA_DIR:-/usr/local/cuda}" WW_RECIPE_DIR="$recipe" WW_FLASHINFER_DIR="$WW_FLASHINFER_DIR" \
        cargo build --release --locked --features recipe-prefill,flashinfer-prefill
    run docker build --label "org.opencontainers.image.revision=$rev" -t "$tag" .
    ;;
*) die "unknown mode $mode (source or host)" ;;
esac
[[ ${DRY_RUN:-0} == 1 ]] || docker image inspect -f '{{index .Config.Labels "io.whitewhale.env-prefix"}}' "$tag"
