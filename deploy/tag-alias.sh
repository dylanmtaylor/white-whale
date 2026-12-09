#!/usr/bin/env bash
# Deprecated-name alias tags for a White Whale image (docs/notes/rename-white-whale-2026-12-09.md, stage 2).
# Since stage 2, white-whale:* is the primary image name (deploy/build-image.sh builds white-whale:<sha> and moves
# white-whale:latest). This script adds the pre-rename alias tags to an existing white-whale image, for pre-rename
# templates and profiles that still name ds4-flash-rs:ww-env-latest. Tags only; nothing is rebuilt, pushed, started
# or stopped. A default build-image.sh run already sets the alias; use this after LATEST=0 builds or a manual tag.
# Retire with the alias after one release cycle.
#
# Usage: deploy/tag-alias.sh [SOURCE_IMAGE] [ALIAS...]
#   SOURCE_IMAGE  default white-whale:latest
#   ALIAS         default ds4-flash-rs:ww-env-latest
# DRY_RUN=1 prints the commands only. Afterwards every name must report one image id (tag drift check).
set -euo pipefail

src=${1:-white-whale:latest}
shift || true
aliases=("$@")
[[ ${#aliases[@]} -gt 0 ]] || aliases=(ds4-flash-rs:ww-env-latest)
run() { if [[ ${DRY_RUN:-0} == 1 ]]; then echo "+ $*"; else "$@"; fi; }

if [[ ${DRY_RUN:-0} != 1 ]] && ! docker image inspect "$src" >/dev/null 2>&1; then
    echo "tag-alias: image $src not found" >&2
    exit 1
fi
for a in "${aliases[@]}"; do run docker tag "$src" "$a"; done
if [[ ${DRY_RUN:-0} != 1 ]]; then
    n=$(docker image inspect -f '{{.Id}}' "$src" "${aliases[@]}" | sort -u | wc -l)
    [[ $n == 1 ]] || { echo "tag-alias: tags disagree" >&2; exit 1; }
    docker image ls --format '{{.Repository}}:{{.Tag}} {{.ID}}' | grep -E '^(white-whale|ds4-flash-rs):' || true
fi
