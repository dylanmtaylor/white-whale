#!/bin/bash
# Symbolised host stacks of a hung engine, and cuda-gdb on GPU cores. CPU-only; never touches the GPUs.
#
#   hang_stacks.sh stacks <container> <out-prefix>
#       gdb sidecar in the container's PID namespace. Writes <out-prefix>.stacks.<i> (SAMPLES dumps, GAP s apart:
#       a frame that moves between samples is spinning, one that stays is blocked), <out-prefix>.threads (state,
#       wchan, CPU ticks per thread, before and after), <out-prefix>.maps (load bases for offline re-symbolisation)
#       and a one-line verdict in <out-prefix>.summary (frames, unresolved `??` frames, engine frames).
#   hang_stacks.sh cudacore <core> <binary|container|image> <out-file>
#       cuda-gdb `target cudacore` (the 2026-12-05 recipe) against the engine binary: exception, kernel, PC,
#       disassembly at $errorpc, kernels and warps. A container or image argument extracts the engine binary (its entrypoint).
#   hang_stacks.sh cores <dir> <binary|container|image> <out-prefix>
#       cudacore for every core.* in <dir> (GPU cores from CUDA_COREDUMP_FILE=/prefix/core.%h.%p).
#
# Env: WW_GDB_IMAGE (ds4-gdb:local; built from gdb-sidecar.Dockerfile if missing), SAMPLES (2), GAP (5 s),
# ENGINE_EXE (default: the image's entrypoint when it is the engine, else /usr/local/bin/white-whale, falling back to the
# pre-rename /usr/local/bin/ds4-flash-rs), ENGINE_CRATE (regex, white_whale|ds4_flash_rs; frames counted as engine frames), CUDA_GDB (/usr/local/cuda/bin/cuda-gdb), DRY_RUN=1 prints commands only.
#
# Root cause of the unsymbolised GX3 stacks (r3-kernels, 2026-12-06): the sidecar ran plain `gdb -p <pid>` with the
# default sysroot "target:". The engine lives in another mount namespace, so gdb tried to setns() into it to read
# /proc/<pid>/exe and the libraries; without CAP_SYS_ADMIN every read returned EIO and gdb had no executable, no libc,
# no unwind tables (all frames `??`). The binary itself was fine: release builds carry .symtab + DWARF (debug = 1).
# sidecar_dump.sh now sets sysroot and the executable to /proc/<pid>/root/..., which needs only SYS_PTRACE.
set -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../../tools/ww_env.sh
source "$HERE/../../../tools/ww_env.sh"; ww_env_import  # legacy-prefix exports -> WW_*
IMG=${WW_GDB_IMAGE:-ds4-gdb:local}
SAMPLES=${SAMPLES:-2}; GAP=${GAP:-5}
EXE=${ENGINE_EXE:-}   # empty: per target, see engine_exe
CRATE_RE=${ENGINE_CRATE:-white_whale|ds4_flash_rs}   # crate idents after / before the rename's stage 3
CUDA_GDB=${CUDA_GDB:-/usr/local/cuda/bin/cuda-gdb}
run() { if [ "${DRY_RUN:-0}" = 1 ]; then printf '+'; printf ' %q' "$@"; echo; else "$@"; fi; }

ensure_image() {
    docker image inspect "$IMG" >/dev/null 2>&1 && return 0
    run docker build -q -t "$IMG" -f "$HERE/gdb-sidecar.Dockerfile" "$HERE" >/dev/null
}

# engine_exe <container|image>: ENGINE_EXE, else the entrypoint when it names the engine (white-whale, or ds4-flash-rs
# on pre-rename images), else empty (sidecar_dump.sh then tries both install paths).
engine_exe() {
    [ -n "$EXE" ] && { echo "$EXE"; return; }
    local e; e=$(docker inspect -f '{{index .Config.Entrypoint 0}}' "$1" 2>/dev/null)
    case ${e##*/} in white-whale|ds4-flash-rs) echo "$e" ;; esac
}

sidecar() { # sidecar <container> <mode>
    run docker run --rm --pid="container:$1" --cap-add SYS_PTRACE --security-opt seccomp=unconfined \
        -e ENGINE_EXE="$(engine_exe "$1")" \
        -v "$HERE/sidecar_dump.sh:/sidecar_dump.sh:ro" --entrypoint /bin/sh "$IMG" /sidecar_dump.sh "$2"
}

stacks() { # stacks <container> <out-prefix>
    local c=$1 o=$2 i
    [ -n "$c" ] && [ -n "$o" ] || { echo "usage: hang_stacks.sh stacks <container> <out-prefix>" >&2; return 64; }
    ensure_image || { echo "cannot build $IMG" >&2; return 1; }
    if [ "${DRY_RUN:-0}" = 1 ]; then sidecar "$c" stacks; return 0; fi
    sidecar "$c" maps > "$o.maps" 2>&1
    { echo "## before $(date -Is)"; sidecar "$c" threads; } > "$o.threads" 2>&1
    for i in $(seq 1 "$SAMPLES"); do
        [ "$i" -gt 1 ] && sleep "$GAP"
        sidecar "$c" stacks > "$o.stacks.$i" 2>&1
    done
    { echo "## after $(date -Is)"; sidecar "$c" threads; } >> "$o.threads" 2>&1
    local f=$o.stacks.1 frames unres eng thr
    frames=$(grep -c '^#[0-9]' "$f"); unres=$(grep -c '^#[0-9].* in ?? ()$' "$f")   # no symbol AND no object
    eng=$(grep -cE "($CRATE_RE)::" "$f"); thr=$(grep -c '^Thread ' "$f")
    local verdict=symbolised
    { [ "$frames" = 0 ] || [ "$eng" = 0 ] || grep -q 'Input/output error' "$f"; } && verdict=UNSYMBOLISED
    echo "$(date -Is) container=$c threads=$thr frames=$frames unresolved=$unres engine_frames=$eng samples=$SAMPLES gap=${GAP}s verdict=$verdict" | tee "$o.summary"
}

engine_binary() { # engine_binary <binary|container|image> <dest-dir>: prints the path of a host copy of the binary
    local src=$1 d=$2 c e
    if [ -f "$src" ]; then echo "$src"; return 0; fi
    e=$(engine_exe "$src"); e=${e:-/usr/local/bin/white-whale}
    # -L: follow the deprecated ds4-flash-rs -> white-whale symlink
    if docker container inspect "$src" >/dev/null 2>&1; then
        docker cp -L "$src:$e" "$d/${e##*/}" >/dev/null || return 1
    else
        c=$(docker create "$src") || return 1
        docker cp -L "$c:$e" "$d/${e##*/}" >/dev/null; docker rm "$c" >/dev/null
    fi
    echo "$d/${e##*/}"
}

cudacore() { # cudacore <core> <binary|container|image> <out-file>
    local core=$1 src=$2 out=$3 tmp bin
    [ -f "$core" ] && [ -n "$src" ] && [ -n "$out" ] || { echo "usage: hang_stacks.sh cudacore <core> <binary|container|image> <out-file>" >&2; return 64; }
    tmp=$(mktemp -d); bin=$(engine_binary "$src" "$tmp") || { echo "cannot get the engine binary from $src" >&2; rm -rf "$tmp"; return 1; }
    # env -u SHELLOPTS: cuda-gdb is a bash wrapper; the login shell's `onecmd` would make it exit after one line.
    # CUDA_VISIBLE_DEVICES= : opening a core needs no GPU; make sure none is touched.
    run env -u SHELLOPTS CUDA_VISIBLE_DEVICES= "$CUDA_GDB" -nx -batch \
        -ex 'set pagination off' -ex 'set width 0' \
        -ex "file $bin" -ex "target cudacore $core" \
        -ex 'bt' -ex 'info cuda kernels' -ex 'x/12i $errorpc - 0x60' -ex 'info cuda warps' -ex 'info registers' \
        > "$out" 2>&1
    rm -rf "$tmp"
    [ "${DRY_RUN:-0}" = 1 ] || echo "$(date -Is) cudacore $core -> $out ($(grep -m1 -E 'CUDA Exception|exception was triggered' "$out" || echo 'no exception line'))"
}

cores() { # cores <dir> <binary|container|image> <out-prefix>
    local f n=0 tmp bin
    tmp=$(mktemp -d); bin=$(engine_binary "$2" "$tmp") || { rm -rf "$tmp"; return 1; }
    for f in "$1"/core.*; do
        [ -f "$f" ] || continue
        cudacore "$f" "$bin" "$3.$(basename "$f").cuda-gdb.txt"; n=$((n+1))
    done
    rm -rf "$tmp"; echo "$(date -Is) cores: $n in $1"
}

cmd=${1:-}; shift || true
case $cmd in
stacks) stacks "$@" ;;
cudacore) cudacore "$@" ;;
cores) cores "$@" ;;
*) sed -n '2,17p' "$0" >&2; exit 64 ;;
esac
