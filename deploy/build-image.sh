#!/usr/bin/env bash
# Build the White Whale engine image (docs/notes/portability-2026-12-09.md).
#
# Usage: deploy/build-image.sh [source|host] [TAG]
#        LATEST=1 deploy/build-image.sh promote IMAGE
#   source  (default) self-contained image from this checkout: deploy/Dockerfile.source compiles the engine
#           in a pinned nvidia/cuda:13.5.0-devel builder and bundles the CUDA runtime libraries. Needs only
#           Docker with BuildKit and the model pack's recipe/ directory. Run the result with
#           --env-file deploy/bundled-cuda.env (host CUDA bind moved out of the way).
#   host    the workstation's fast path: cargo build on the host (Rust 1.100, CUDA 13.5 toolkit, FlashInfer
#           checkout in WW_FLASHINFER_DIR), then the root Dockerfile copies target/release/white-whale; the
#           container mounts the host toolkit (WW_CUDA_DIR, default /usr/local/cuda). With CARGO_TARGET_DIR set (the
#           shared target directory of tools/ww_build.sh, the way to build on the workstation), the binary built there
#           is copied to target/release/white-whale first.
#   TAG     the image name, never a moving tag or white-whale:previous (refused). Default: the release scheme
#           white-whale:<short sha>. The moving tags are white-whale:latest (the tp2-prefill.yml and tools/ww default) and ds4-flash-rs:ww-env-latest (deprecated
#           alias of white-whale:latest, kept for one release cycle; docs/notes/rename-white-whale-2026-12-09.md).
#           Tag rule (since 2026-12-13, ops review pass 4, S1): the moving tags move ONLY with LATEST=1, whatever the
#           checkout, its state or the production pin. Without it the build gets TAG (default white-whale:<short sha>)
#           and nothing else, and prints the two ways to run it: `LATEST=1 deploy/build-image.sh host` (production
#           follows white-whale:latest) or `tools/ww switch-image white-whale:<short sha>` (a pin). A checkout with
#           uncommitted changes or untracked files only prints a warning that names them.
#   promote the roll (since 2026-12-13, ops review pass 5, T2): moves white-whale:latest and the alias to IMAGE, an image
#           that exists locally (the one a session tested, e.g. white-whale:<sha>); nothing is built. Needs LATEST=1
#           (the tag rule). Prints the image's revision label; then tools/ww down && tools/ww up. DRY_RUN=1 prints the
#           docker tag commands (the existence check still runs). Warns when a pin is active (production follows the
#           pin, not latest) and when this is not the production checkout (no deploy/.env, or a linked worktree): the
#           pin check reads this checkout's env files.
#   Previous image (ops review pass 6, U4; pass 7, V4; pass 8, W1 / W2): every move of white-whale:latest (promote,
#           and a LATEST=1 host or source build) is one ordered step, move_latest: first white-whale:previous moves to
#           the image production runs (the pin, WW_TP2_IMAGE from the shell or the env files, when one is set; else
#           white-whale:latest), by image id, then the moving tags move. A build moves them only after it succeeded
#           (it tags TAG alone), so a failed build moves nothing. white-whale:previous is a host-wide docker tag that
#           `tools/ww rollback` reads first while production follows white-whale:latest: the image production ran
#           before latest's last move. One mechanism for every path and every checkout; there is no file record. A
#           rebuild that reproduces the image production runs leaves white-whale:previous unchanged.
#           promote refuses white-whale:previous and the moving tags as its source (name the stable tag; the rollback
#           is `tools/ww rollback`), and tags the image id it resolved first, never a name resolved again later.
#
# Test sandbox: with WW_TEST_SANDBOX=1 (tests/_sandbox.py) every mode except DRY_RUN=1 refuses with exit 3.
#
# Environment: WW_MODEL_DIR (default /mnt/models/dsv41-flash-1214-exl3), WW_RECIPE_DIR (default
# $WW_MODEL_DIR/recipe), WW_FLASHINFER_DIR (host: required; source: optional offline copy, else fetched),
# WW_CUDA_DIR (host: toolkit, default /usr/local/cuda), CARGO_BUILD_JOBS, CARGO_TARGET_DIR (host), LATEST=1,
# DRY_RUN=1 (print the commands),
# WW_TARGET_CPU (empty = the portable x86-64 build, the default and the published image; a value such as znver5, native or
# x86-64-v4 adds -C target-cpu=<value> to RUSTFLAGS: an opt-in native build that only runs on hosts with that CPU, labelled
# io.whitewhale.target-cpu on the image; use it only for a measured gain, see docs/setup.md).
# Unset WW_* names above are also read from the env files (tools/ww_env.sh ww_env_files: the file deploy/.env bridges
# with its WW_ENV_FILE line first, then deploy/.env); WW_TP2_IMAGE from there (the production pin) only adds a note.
# Run with `env -u SHELLOPTS bash deploy/build-image.sh ...` on hosts that export SHELLOPTS.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# shellcheck source=../tools/ww_env.sh
source tools/ww_env.sh; ww_env_import  # legacy-prefix exports -> WW_*
die() { echo "build-image: $*" >&2; exit 1; }
# second belt of the test sandbox (tests/_sandbox.py; the fake docker is the first): no real build or tag from a test
if [[ ${WW_TEST_SANDBOX:-} == 1 && ${DRY_RUN:-0} != 1 ]]; then
    echo "build-image: refused under WW_TEST_SANDBOX=1 (the test sandbox, tests/_sandbox.py); DRY_RUN=1 only; unset" \
         "WW_TEST_SANDBOX to run for real" >&2
    exit 3
fi
# The env files compose reads (the bridge first, then deploy/.env; first non-empty value wins, as for compose) fill
# the build names that are not exported.
while IFS= read -r envf; do
    [[ -f $envf ]] || continue
    while IFS='=' read -r k v; do
        [[ $k =~ ^WW_(MODEL_DIR|RECIPE_DIR|FLASHINFER_DIR|CUDA_DIR|TP2_IMAGE)$ && -z ${!k:-} && -n $v ]] && export "$k=$v"
    done < "$envf"
done < <(ww_env_files)
run() { if [[ ${DRY_RUN:-0} == 1 ]]; then printf '+'; printf ' %q' "$@"; echo; else "$@"; fi; }

mode=${1:-source}
rev=$(git rev-parse HEAD 2>/dev/null || echo unknown)
here=$(pwd -P)
# Primary name white-whale (stage 2 of the rename); the moving tags follow LATEST=1 only (header, "Tag rule").
MOVING_TAGS=(white-whale:latest ds4-flash-rs:ww-env-latest)
PREVIOUS_TAG=white-whale:previous
case ${LATEST:-} in ""|0|1) ;; *) die "LATEST=1 moves the moving tags; LATEST=$LATEST is not a value" ;; esac
# production_image: the image production runs (header, "Previous image"): the pin when one is set, else white-whale:latest
production_image() {
    case ${WW_TP2_IMAGE:-} in
    ""|white-whale:latest|ds4-flash-rs:ww-env-latest) echo white-whale:latest ;;
    *) echo "$WW_TP2_IMAGE" ;;
    esac
}
# keep_previous [NEW_ID]: right before white-whale:latest moves, tag the image production runs white-whale:previous, by
# its id (header, "Previous image"). NEW_ID (the image latest will name; unknown in a dry-run build) equal to it:
# nothing to keep.
keep_previous() {
    local new=${1:-} prod prev
    prod=$(production_image)
    prev=$(docker image inspect -f '{{.Id}}' "$prod" 2>/dev/null) || {
        echo "build-image: $prod (the image production runs) is not present locally: $PREVIOUS_TAG unchanged" \
             "(nothing for tools/ww rollback)" >&2
        return 0; }
    if [[ -n $new && $prev == "$new" ]]; then
        echo "build-image: production already runs that image ($prod): $PREVIOUS_TAG unchanged" >&2
        return 0
    fi
    run docker tag "$prev" "$PREVIOUS_TAG"
    echo "build-image: $PREVIOUS_TAG now names the image production runs ($prod, id ${prev#sha256:}):" \
         "\`tools/ww rollback\` goes back to it" >&2
}
# move_latest REF [NEW_ID]: the one ordered step of every move of the moving tags: keep_previous, then the moving tags
# to REF (an image id, or in a dry-run build the new TAG)
move_latest() {
    keep_previous "${2:-}"
    local t
    for t in "${MOVING_TAGS[@]}"; do run docker tag "$1" "$t"; done
}

# promote IMAGE: the roll moves the moving tags to the image a session tested; nothing is built (header, "promote")
if [[ $mode == promote ]]; then
    src=${2:-}
    [[ -n $src ]] || die "promote: name the tested image (deploy/build-image.sh promote white-whale:<sha>)"
    [[ ${LATEST:-0} == 1 ]] || die "promote moves white-whale:latest: run it with LATEST=1 (the tag rule)"
    for t in "${MOVING_TAGS[@]}"; do
        [[ $src != "$t" ]] || die "promote: $src is a moving tag; name the tested image (white-whale:<sha>)"
    done
    [[ $src != "$PREVIOUS_TAG" ]] || die "promote: $src is the rollback record, not a tested image: \`tools/ww" \
        "rollback\` goes back to it (a pin), or promote its stable tag (docker image inspect -f '{{.RepoTags}}' $src)"
    info=$(docker image inspect -f '{{.Id}} {{index .Config.Labels "org.opencontainers.image.revision"}}' "$src" \
        2>/dev/null) || die "promote: image $src is not present locally (build or pull it; nothing was tagged)"
    id=${info%% *}; label=${info#* }
    echo "build-image: promoting $src (id ${id#sha256:}, revision ${label:-<no revision label>})"
    move_latest "$id" "$id"   # by id: the source is never resolved again after a tag moved (pass 8, W1)
    if [[ ${DRY_RUN:-0} != 1 ]]; then
        [[ $(docker image inspect -f '{{.Id}}' "$id" "${MOVING_TAGS[@]}" | sort -u | wc -l) == 1 ]] \
            || die "tags disagree: $src ${MOVING_TAGS[*]}"
        echo "build-image: white-whale:latest and ds4-flash-rs:ww-env-latest now name $src"
    fi
    pin=${WW_TP2_IMAGE:-}
    if [[ -n $pin && $pin != white-whale:latest && $pin != ds4-flash-rs:ww-env-latest ]]; then
        echo "build-image: warning: production is pinned to $pin (WW_TP2_IMAGE): production follows the pin, not" \
             "latest; it follows white-whale:latest only after \`tools/ww switch-image latest\`" >&2
    fi
    # the pin check above read this checkout's env files: from another checkout it can miss the production pin
    if [[ ! -f deploy/.env ]]; then
        echo "build-image: warning: this is not the production checkout (no deploy/.env): the pin check used this" \
             "checkout's env files; the tags moved host-wide. Run tools/ww down && tools/ww up from the production" \
             "checkout" >&2
    elif [[ $(git rev-parse --git-dir 2>/dev/null) != $(git rev-parse --git-common-dir 2>/dev/null) ]]; then
        echo "build-image: warning: this is a linked worktree, not the production checkout: the pin check used this" \
             "checkout's env files; the tags moved host-wide. Run tools/ww down && tools/ww up from the production" \
             "checkout" >&2
    fi
    echo "build-image: then tools/ww down && tools/ww up (docs/operate.md, Image selection)" >&2
    exit 0
fi
tag=${2:-white-whale:$(git rev-parse --short=7 HEAD 2>/dev/null || echo local)}
for t in "${MOVING_TAGS[@]}" "$PREVIOUS_TAG"; do
    [[ $tag != "$t" ]] || die "TAG $tag is a moving tag or the rollback record: name the image (white-whale:<name>);" \
        "LATEST=1 moves the moving tags"
done
# the build tags TAG alone; LATEST=1 moves the moving tags after it succeeded (move_latest below)
names=("$tag")
if [[ ${LATEST:-0} == 1 ]]; then names+=("${MOVING_TAGS[@]}"); fi
tags=(-t "$tag")
# The image is labelled with HEAD's revision: name what it carries that HEAD does not (build.rs compiles every
# native/*.cu, tracked or not). A warning only (tag rule in the header).
dirty=$(git status --porcelain 2>/dev/null | cut -c4- | awk 'NR <= 20' | paste -sd' ' -) || dirty=""
[[ -z $dirty ]] || echo "build-image: warning: uncommitted changes or untracked files (the image is labelled" \
    "revision $rev): $dirty" >&2
recipe=${WW_RECIPE_DIR:-${WW_MODEL_DIR:-/mnt/models/dsv41-flash-1214-exl3}/recipe}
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
*) die "unknown mode $mode (source, host or promote)" ;;
esac
# the build succeeded (set -e): move the moving tags, previous first (header, "Previous image")
if [[ ${LATEST:-0} == 1 ]]; then
    if [[ ${DRY_RUN:-0} == 1 ]]; then move_latest "$tag"
    else new=$(docker image inspect -f '{{.Id}}' "$tag"); move_latest "$new" "$new"; fi
fi
# How to run this build (the tag rule in the header). A production pin (WW_TP2_IMAGE in the env files or the shell)
# wins over white-whale:latest: name it. Information only; it changes no tag.
switch_hint() {
    local pin=${WW_TP2_IMAGE:-}
    [[ $pin == white-whale:latest || $pin == ds4-flash-rs:ww-env-latest ]] && pin=""
    local unpin="${pin:+; production is pinned to $pin (WW_TP2_IMAGE) and follows white-whale:latest only after \`tools/ww switch-image latest\`}"
    if [[ ${LATEST:-0} == 1 ]]; then
        [[ -z $pin ]] || echo "build-image: white-whale:latest moved$unpin" >&2
        return 0
    fi
    echo "build-image: white-whale:latest not moved (only LATEST=1 moves it). To run $tag: either" \
         "\`LATEST=1 deploy/build-image.sh $mode\` (production follows white-whale:latest$unpin)," \
         "or \`tools/ww switch-image $tag\` (pins it); then tools/ww down && tools/ww up (docs/operate.md, Image selection)" >&2
}
[[ ${DRY_RUN:-0} == 1 ]] && { switch_hint; exit 0; }
docker image inspect -f '{{index .Config.Labels "io.whitewhale.env-prefix"}} {{index .Config.Labels "io.whitewhale.image"}}' "$tag"
# tag drift check: every tag of this build names one image id
[[ $(docker image inspect -f '{{.Id}}' "${names[@]}" | sort -u | wc -l) == 1 ]] || die "tags disagree: ${names[*]}"
echo "build-image: tagged ${names[*]}"
switch_hint
