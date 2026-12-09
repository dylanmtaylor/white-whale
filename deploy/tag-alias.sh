#!/usr/bin/env bash
# Stage 1 of the White Whale rename (docs/notes/rename-white-whale-2026-12-09.md):
# add white-whale:* alias tags to an existing engine image. Tags only; nothing
# is rebuilt, pushed, started or stopped, and the ds4-flash-rs:* tags stay.
#
# Usage: deploy/tag-alias.sh [SOURCE_IMAGE] [ALIAS_TAG]
#   SOURCE_IMAGE  default ds4-flash-rs:tp2-r82-20261208 (production as of 2026-12-08)
#   ALIAS_TAG     default: the source tag (tp2-r82-20261208)
# Also tags white-whale:latest. DRY_RUN=1 prints the commands only.
set -euo pipefail

src=${1:-ds4-flash-rs:tp2-r82-20261208}
tag=${2:-${src##*:}}
run() { if [[ ${DRY_RUN:-0} == 1 ]]; then echo "+ $*"; else "$@"; fi; }

if [[ ${DRY_RUN:-0} != 1 ]] && ! docker image inspect "$src" >/dev/null 2>&1; then
    echo "tag-alias: image $src not found" >&2
    exit 1
fi
run docker tag "$src" "white-whale:$tag"
run docker tag "$src" white-whale:latest
if [[ ${DRY_RUN:-0} != 1 ]]; then
    docker image ls --format '{{.Repository}}:{{.Tag}} {{.ID}}' | grep -E "^(white-whale|${src%%:*}):" || true
fi
