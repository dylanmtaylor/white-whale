#!/usr/bin/env bash
# Build the White Whale engine image (docs/notes/portability-2026-12-09.md).
#
# Usage: deploy/build-image.sh [source|host] [TAG]
#   source  (default) self-contained image from this checkout: deploy/Dockerfile.source compiles the engine
#           in a pinned nvidia/cuda:13.5.0-devel builder and bundles the CUDA runtime libraries. Needs only
#           Docker with BuildKit and the model pack's recipe/ directory. Run the result with
#           --env-file deploy/bundled-cuda.env (host CUDA bind moved out of the way).
#   host    the workstation's fast path: cargo build on the host (Rust 1.100, CUDA 13.5 toolkit, FlashInfer
#           checkout in WW_FLASHINFER_DIR), then the root Dockerfile copies target/release/white-whale; the
#           container mounts the host toolkit (WW_CUDA_DIR, default /usr/local/cuda). With CARGO_TARGET_DIR set (the
#           shared target directory of tools/ww_build.sh, the way to build on the workstation), the binary built there
#           is copied to target/release/white-whale first.
#   TAG     the image name. Default: the release scheme white-whale:<short sha>. The moving tags are
#           white-whale:latest (the tp2-prefill.yml and tools/ww default) and ds4-flash-rs:ww-env-latest (deprecated
#           alias of white-whale:latest, kept for one release cycle; docs/notes/rename-white-whale-2026-12-09.md).
#           A tag-less build moves them only when all of these hold (since 2026-12-13, ops review pass 2 N4):
#             - production follows them (WW_TP2_IMAGE unset, white-whale:latest or ds4-flash-rs:ww-env-latest);
#             - the checkout is clean (no uncommitted change, no untracked file);
#             - it is the production checkout (WW_PROD_REPO when set, else a checkout with deploy/.env, as the
#               harness decides; a linked worktree has none), or FORCE=1.
#           Otherwise the build gets white-whale:<short sha> only and prints how to run it (tools/ww switch-image).
#           When WW_TP2_IMAGE pins another image (tools/ww switch-image / rollback), that name is never retagged
#           (ops review M10). An explicit TAG gets only that tag. LATEST=1 moves the moving tags to the build (any
#           TAG; a checkout with uncommitted changes needs FORCE=1); LATEST=0 never moves them. Building the selected
#           name itself from a checkout with uncommitted changes needs FORCE=1.
#
# Environment: WW_MODEL_DIR (default /mnt/models/dsv41-flash-exl3), WW_RECIPE_DIR (default
# $WW_MODEL_DIR/recipe), WW_FLASHINFER_DIR (host: required; source: optional offline copy, else fetched),
# WW_CUDA_DIR (host: toolkit, default /usr/local/cuda), CARGO_BUILD_JOBS, CARGO_TARGET_DIR (host), LATEST=0|1,
# FORCE=1, WW_PROD_REPO, DRY_RUN=1 (print the commands),
# WW_TARGET_CPU (empty = the portable x86-64 build, the default and the published image; a value such as znver5, native or
# x86-64-v4 adds -C target-cpu=<value> to RUSTFLAGS: an opt-in native build that only runs on hosts with that CPU, labelled
# io.whitewhale.target-cpu on the image; use it only for a measured gain, see docs/setup.md).
# Unset WW_* names above are also read from the env files (tools/ww_env.sh ww_env_files: the file deploy/.env bridges
# with its WW_ENV_FILE line first, then deploy/.env), so a production pin in the bridged file counts too.
# Run with `env -u SHELLOPTS bash deploy/build-image.sh ...` on hosts that export SHELLOPTS.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# shellcheck source=../tools/ww_env.sh
source tools/ww_env.sh; ww_env_import  # legacy-prefix exports -> WW_*
die() { echo "build-image: $*" >&2; exit 1; }
# The env files compose reads (the bridge first, then deploy/.env; first non-empty value wins, as for compose) fill
# the build names that are not exported.
while IFS= read -r envf; do
    [[ -f $envf ]] || continue
    while IFS='=' read -r k v; do
        [[ $k =~ ^WW_(MODEL_DIR|RECIPE_DIR|FLASHINFER_DIR|CUDA_DIR|TP2_IMAGE|PROD_REPO)$ && -z ${!k:-} && -n $v ]] && export "$k=$v"
    done < "$envf"
done < <(ww_env_files)
run() { if [[ ${DRY_RUN:-0} == 1 ]]; then printf '+'; printf ' %q' "$@"; echo; else "$@"; fi; }

mode=${1:-source}
rev=$(git rev-parse HEAD 2>/dev/null || echo unknown)
# Primary name white-whale (stage 2 of the rename); the moving tags follow a default build or LATEST=1.
MOVING_TAGS=(white-whale:latest ds4-flash-rs:ww-env-latest)
# WW_TP2_IMAGE is the production SELECTION (tools/ww switch-image / rollback write it to deploy/.env), never the name
# of a new build: retagging it would put an unqualified build under the name production and the rollback history
# trust (ops review M10). Without a TAG argument the build is white-whale:<short sha>; the moving tags follow it only
# when production follows them (selection unset or a moving tag).
selected=${WW_TP2_IMAGE:-}
follows_latest=1
if [[ -n $selected ]]; then
    follows_latest=0; for t in "${MOVING_TAGS[@]}"; do [[ $t == "$selected" ]] && follows_latest=1; done
fi
# clean: no uncommitted change and no untracked file (build.rs compiles every native/*.cu, tracked or not)
clean=1; [[ -z $(git status --porcelain 2>/dev/null | head -1) ]] && git rev-parse -q --verify HEAD >/dev/null 2>&1 || clean=0
# production checkout: WW_PROD_REPO (environment or env files), else a checkout with deploy/.env (benchmarks/harness/lib.sh)
here=$(pwd -P)
if [[ -n ${WW_PROD_REPO:-} ]]; then
    prod=0; [[ $(cd "$WW_PROD_REPO" 2>/dev/null && pwd -P) == "$here" ]] && prod=1
else
    prod=0; [[ -f deploy/.env ]] && prod=1
fi
tag=${2:-}
latest_note=""
if [[ -z $tag ]]; then
    tag=white-whale:$(git rev-parse --short=7 HEAD 2>/dev/null || echo local)
    if [[ $follows_latest == 1 && -z ${LATEST:-} ]]; then
        if [[ $clean == 0 ]]; then latest_note="the checkout has uncommitted changes or untracked files"
        elif [[ $prod == 0 && ${FORCE:-0} != 1 ]]; then
            why=${WW_PROD_REPO:+WW_PROD_REPO is $WW_PROD_REPO}; why=${why:-no deploy/.env}
            latest_note="$here is not the production checkout ($why; FORCE=1 overrides)"
        else LATEST=1; fi
    fi
fi
if [[ ${LATEST:-0} == 1 && $clean == 0 && ${FORCE:-0} != 1 ]]; then
    die "LATEST=1 from a checkout with uncommitted changes or untracked files would put an unqualified build under" \
        "white-whale:latest, which production follows. Commit first, or FORCE=1"
fi
if [[ $tag == "$selected" && $follows_latest == 0 && ${FORCE:-0} != 1 ]] && ! git diff --quiet HEAD -- 2>/dev/null; then
    die "$tag is the production selection (WW_TP2_IMAGE) and the checkout has uncommitted changes: building it would" \
        "change what that name runs. Commit first, pass another TAG, or FORCE=1"
fi
names=("$tag")
if [[ ${LATEST:-0} == 1 ]]; then for t in "${MOVING_TAGS[@]}"; do [[ $t == "$tag" ]] || names+=("$t"); done; fi
tags=(); for t in "${names[@]}"; do tags+=(-t "$t"); done
git diff --quiet HEAD -- 2>/dev/null || echo "build-image: warning: the checkout has uncommitted changes (revision label $rev)" >&2
recipe=${WW_RECIPE_DIR:-${WW_MODEL_DIR:-/mnt/models/dsv41-flash-exl3}/recipe}
[[ -f $recipe/kernels/xmoe_do_i8/dof_gemm.cu ]] \
    || die "$recipe/kernels/xmoe_do_i8/dof_gemm.cu not found: set WW_MODEL_DIR (model pack) or WW_RECIPE_DIR"

case $mode in
source)
    args=(-f deploy/Dockerfile.source --build-context "recipe=$recipe" --build-arg "REVISION=$rev")
    [[ -n ${WW_FLASHINFER_DIR:-} ]] && args+=(--build-context "flashinfer=$WW_FLASHINFER_DIR")
    [[ -n ${CARGO_BUILD_JOBS:-} ]] && args+=(--build-arg "CARGO_BUILD_JOBS=$CARGO_BUILD_JOBS")
    [[ -n ${WW_TARGET_CPU:-} ]] && args+=(--build-arg "TARGET_CPU=$WW_TARGET_CPU")
    run docker build "${args[@]}" "${tags[@]}" .
    ;;
host)
    [[ -n ${WW_FLASHINFER_DIR:-} ]] || die "host build: set WW_FLASHINFER_DIR to a FlashInfer 946200de checkout (csrc/, include/)"
    rustflags=${RUSTFLAGS:-}
    [[ -n ${WW_TARGET_CPU:-} ]] && rustflags="$rustflags -C target-cpu=$WW_TARGET_CPU"
    run env CUDA_HOME="${WW_CUDA_DIR:-/usr/local/cuda}" WW_RECIPE_DIR="$recipe" WW_FLASHINFER_DIR="$WW_FLASHINFER_DIR" \
        RUSTFLAGS="$rustflags" cargo build --release --locked --features recipe-prefill,flashinfer-prefill
    # the Dockerfile copies target/release/white-whale (the build context): bring a binary built in another target
    # directory there (tools/ww_build.sh holds that directory's lock until this script ends, so it is this build's)
    if [[ -n ${CARGO_TARGET_DIR:-} ]]; then
        built=$(realpath -m "$CARGO_TARGET_DIR/release/white-whale")
        # tools/ww_build.sh records the checkout that built last (.ww-source); a binary of another checkout must not
        # ship under this revision (ops review pass 2, N5)
        src=$(sed -n 's/^path=\([^ ]*\) .*/\1/p' "$CARGO_TARGET_DIR/.ww-source" 2>/dev/null | head -1) || src=""
        if [[ -n $src && $(realpath -m "$src") != "$here" ]]; then
            die "the shared target directory $CARGO_TARGET_DIR was last built for $src, not $here: build through" \
                "tools/ww_build.sh with this checkout's deploy/build-image.sh (it cleans and records the checkout)"
        fi
        if [[ $built != "$(realpath -m target/release/white-whale)" ]]; then
            run mkdir -p target/release
            run cp -f "$built" target/release/white-whale.tmp
            run mv -f target/release/white-whale.tmp target/release/white-whale
        fi
    fi
    run docker build --label "org.opencontainers.image.revision=$rev" --build-arg "REVISION=$rev" \
        --build-arg "TARGET_CPU=${WW_TARGET_CPU:-}" "${tags[@]}" .
    ;;
*) die "unknown mode $mode (source or host)" ;;
esac
# production pinned to another image, or the moving tags held back: say so, and how to run this build
switch_hint() {
    if [[ -n $latest_note ]]; then
        echo "build-image: white-whale:latest not moved: $latest_note. To run this build: tools/ww switch-image $tag," \
             "then tools/ww down && tools/ww up (docs/operate.md, Upgrade and rollback)" >&2
        return 0
    fi
    [[ $follows_latest == 0 && $tag != "$selected" ]] || return 0
    echo "build-image: production selects $selected (WW_TP2_IMAGE); it is unchanged. To run this build:" \
         "tools/ww switch-image $tag, then tools/ww down && tools/ww up (docs/operate.md, Upgrade and rollback)" >&2
}
[[ ${DRY_RUN:-0} == 1 ]] && { switch_hint; exit 0; }
docker image inspect -f '{{index .Config.Labels "io.whitewhale.env-prefix"}} {{index .Config.Labels "io.whitewhale.image"}}' "$tag"
# tag drift check: every tag of this build names one image id
[[ $(docker image inspect -f '{{.Id}}' "${names[@]}" | sort -u | wc -l) == 1 ]] || die "tags disagree: ${names[*]}"
echo "build-image: tagged ${names[*]}"
switch_hint
