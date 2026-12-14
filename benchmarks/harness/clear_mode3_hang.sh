#!/bin/bash
# clear_mode3_hang.sh [--dry-run]: hang-clearance plan for R3-4 (WW_DECODE_INDEX_MMA=3, multi-row indexer scorer).
# FOR THE GPU OWNER. Takes both inference GPUs for ~1.5 h and stops production (restored at the end).
#
# Why: in r3-kernels-20261206 the first light-nsys gate boot with mode 3 (GX3) stopped decoding right after its C1
# capture stop; the watchdog fired after 5 min but its gdb sidecar returned only `??` frames, so the hang could not be
# attributed (benchmarks/reports/r3-kernels-20261206.md, "R3-4 fault"). The sidecar is fixed (hang/hang_stacks.sh:
# sysroot = /proc/<pid>/root), so this repeats the report's clearance list with it armed:
#   1. gate (light nsys, core dumps off): mode 3 x3 and mode 1 x2, interleaved H3a H1a H3b H1b H3c
#      (does a capture stop ever stall, and only with mode 3?)
#   2. abx with mode 3 and GPU core dumps on: HX3a HX3b (ABX=3 adds HX3c). These boots also arm a user-triggered GPU
#      core (USER_CORE=1, default) so a hang on them yields a cuda-gdb view of what the GPUs were running.
# Workloads and image are exactly r3-kernels' (run2.sh/run3.sh "GX3:gate,$CB,WW_DECODE_INDEX_MMA=3,$K" and run.sh/runB.sh
# "X3:abx,$CB,WW_DECODE_INDEX_MMA=3,$K"): image ds4-flash-rs:multirow-scorer-20261206 (680104e), worktree
# /tmp/ds4-multirow-scorer, WW_STEP_TIMING=1, check.py --off --arena2. Two-sample cap: every phase is --rounds 2 /
# WAVES=2 as in arm.sh, and the sidecar takes 2 stack samples. The session stops at the first fault or hang
# (session.sh) and restores production either way, through this script's exit trap alone (lib.sh restore_at_exit:
# tools/ww up); an interrupt also restores. This script holds the GPU job lock for the whole run (lib.sh gpu_lock_take,
# before anything is stopped; held by another job: exit 75), so no other GPU job enters between two arms (ops review
# pass 7, V5); the copies inherit it.
#
# Method: copies r3-kernels' arm.sh / session.sh / check.py / summarize.py / nsys-light.yml into a fresh results dir,
# rewriting the results path and dropping session.sh's own `restore_production` call (the exit trap restores, under
# the restore rule), and installs watchdog.sh there as a wrapper around hang/hang_watchdog.sh.
# Outputs per hang: HANG-<label>, <label>.hang-<ts>.{stacks.1,stacks.2,threads,maps,summary}, any
# <label>.hang-<ts>.core.*.cuda-gdb.txt, <label>.hang.server.log. summary.jsonl via summarize.py afterwards.
#
# Run (from the repo that has this script; production must be idle of other benchmark sessions):
#   env -u SHELLOPTS bash benchmarks/harness/clear_mode3_hang.sh            # whole plan
#   ARMS="H3a:gate,..." env -u SHELLOPTS bash benchmarks/harness/clear_mode3_hang.sh   # explicit arm list
#   env -u SHELLOPTS bash benchmarks/harness/clear_mode3_hang.sh --dry-run  # CPU only: build the dir in /tmp, print the plan
set -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../tools/ww_env.sh
source "$HERE/../../tools/ww_env.sh"; ww_env_import  # legacy-prefix exports -> WW_*
MAIN=${MAIN:-$(cd "$HERE/../.." && pwd)}   # the checkout holding r3-kernels-20261206 (histories, tools); MAIN= overrides
SRC=$MAIN/benchmarks/results/agents/r3-kernels-20261206
DRY=0; [ "${1:-}" = --dry-run ] && DRY=1
NAME=${NAME:-clear-mode3-hang-$(date +%Y%m%d)}
if [ $DRY = 1 ]; then O=${OUT:-/tmp/$NAME-dryrun}; else O=$MAIN/benchmarks/results/agents/$NAME; fi  # check.py needs a sibling of e0-e2-20261205
# 2026-12-07 (r74): the flag is merged into main, so the default is now the PRODUCTION image with the main checkout's
# harness (production.env r73; mode-1 arms = production). IMG= / WT= restore the old pair
# (IMG=ds4-flash-rs:multirow-scorer-20261206 WT=/tmp/ds4-multirow-scorer) or name another one.
# 2026-12-09: the default follows WW_IMAGE, else the current production tag white-whale:latest (the r73 image predates
# the WW_* rename and the harness gate refuses it).
IMG=${IMG:-${WW_IMAGE:-white-whale:latest}}; WT=${WT:-$MAIN}
USER_CORE=${USER_CORE:-1}; ABX=${ABX:-2}

die() { echo "clear_mode3_hang: $*" >&2; exit 1; }
# --- preflight (CPU only) ---
for f in arm.sh session.sh check.py summarize.py nsys-light.yml core-compose.yml; do [ -f "$SRC/$f" ] || die "missing $SRC/$f"; done
[ -f "$WT/benchmarks/harness/lib.sh" ] || die "missing worktree $WT"
docker image inspect "$IMG" >/dev/null 2>&1 || die "missing image $IMG"
[ -x "$HERE/hang/hang_watchdog.sh" ] || die "missing $HERE/hang/hang_watchdog.sh"
exe=$(docker image inspect -f '{{index .Config.Entrypoint 0}}' "$IMG")   # the engine binary (also on pre-stage-3 images)
tmp=$(mktemp -d); c=$(docker create "$IMG") && docker cp -L "$c:$exe" "$tmp/b" >/dev/null; docker rm "$c" >/dev/null 2>&1
syms=$(readelf -S -W "$tmp/b" 2>/dev/null | grep -cE '\.symtab|\.debug_info|\.debug_line'); rm -rf "$tmp"
[ "$syms" = 3 ] || die "$IMG binary lacks .symtab/.debug_info/.debug_line (found $syms of 3): stacks would be unsymbolised"
docker image inspect "${WW_GDB_IMAGE:-ds4-gdb:local}" >/dev/null 2>&1 || \
    docker build -q -t "${WW_GDB_IMAGE:-ds4-gdb:local}" -f "$HERE/hang/gdb-sidecar.Dockerfile" "$HERE/hang" >/dev/null || die "cannot build the gdb sidecar image"

# --- results dir: r3-kernels scripts with the results path rewritten and their flag names converted to WW_*
# (tools/env_rename.py; the historical copies speak the legacy prefix) ---
mkdir -p "$O"; [ -e "$O/SESSION-DONE" ] && [ $DRY = 0 ] && die "$O already holds a finished session; set NAME="
# --services: the copies name the pre-rename compose service dsv41-flash-exl3; a worktree whose compose.yml has the
# white-whale service (rename note, stage 2) needs them renamed, an older one keeps them.
SVC_ARG=(); grep -q '^  white-whale:' "$WT/compose.yml" && SVC_ARG=(--services)
ww() { python3 -I "$HERE/../../tools/env_rename.py" "${SVC_ARG[@]}" "$@"; }
# session.sh's own end-of-session restore (its `restore_production` line, outside the restore rule and its lock wait) is
# dropped: the exit trap below restores (pass 7, V5). The patterns spell the name with a bracket so that
# tests/test_harness_restore.py's "no driver restores around the rule" grep does not take them for a call.
rewrite() { sed "s#\\\$REPO/benchmarks/results/agents/r3-kernels-20261206#$O#g; s#$SRC#$O#g; /^restore_productio[n]\$/d; /restoring productio[n]/d" "$1" | ww -; }
for f in arm.sh session.sh; do rewrite "$SRC/$f" > "$O/$f"; grep -q r3-kernels-20261206 "$O/$f" && die "path rewrite missed in $f"; done
grep -q '^restore_productio[n]' "$O/session.sh" && die "the session.sh copy still restores on its own"
for f in check.py summarize.py nsys-light.yml; do ww "$SRC/$f" > "$O/$f"; done
cat > "$O/watchdog.sh" <<WD
#!/bin/bash
# arm.sh calls \$O/watchdog.sh <out-dir> <label>; this run uses the fixed, symbolising watchdog.
exec env -u SHELLOPTS bash $HERE/hang/hang_watchdog.sh "\$@"
WD
{ ww "$SRC/core-compose.yml"
  [ "$USER_CORE" = 1 ] && cat <<'UC'
      # user-triggered GPU core for hangs (hang_watchdog.sh writes to the pipe; prefix-scratch is /prefix)
      CUDA_ENABLE_USER_TRIGGERED_COREDUMP: "1"
      CUDA_COREDUMP_PIPE: "/prefix/corepipe.cuda.%h.%p"
UC
} > "$O/core-compose.yml"
cp "$0" "$O/clear_mode3_hang.sh.used"
for f in arm.sh session.sh watchdog.sh; do env -u SHELLOPTS bash -n "$O/$f" || die "syntax error in $O/$f"; done

# --- schedule ---
# WW_FAULT_EXIT_SECONDS=0 (lib.sh HANG_CAPTURE_ENV; code review API pass 4, P1): every arm runs the watchdog, so a hung
# engine reports down but stays up for the capture instead of exiting about 95 s after the engine's step-hang verdict.
CB="WT=$WT,WW_IMAGE=$IMG,WW_STEP_TIMING=1,WW_FAULT_EXIT_SECONDS=0"; K="CHECK=--off,CHECK=--arena2"
G3="gate,$CB,WW_DECODE_INDEX_MMA=3,$K"; G1="gate,$CB,WW_DECODE_INDEX_MMA=1,$K"; X3="abx,$CB,WW_DECODE_INDEX_MMA=3,$K"
if [ -n "${ARMS:-}" ]; then read -r -a arms <<< "$ARMS"
else
    arms=("H3a:$G3" "H1a:$G1" "H3b:$G3" "H1b:$G1" "H3c:$G3" "HX3a:$X3" "HX3b:$X3")
    [ "$ABX" -ge 3 ] && arms+=("HX3c:$X3")
fi
if [ $DRY = 1 ]; then
    echo "dry run: results dir $O (scripts generated and syntax-checked; nothing started)"
    echo "would run: env -u SHELLOPTS bash $O/session.sh ${arms[*]}"
    diff "$SRC/arm.sh" "$O/arm.sh"; diff "$SRC/session.sh" "$O/session.sh"
    diff "$SRC/core-compose.yml" "$O/core-compose.yml"
    exit 0
fi
# The GPU job lock for the whole run (lib.sh gpu_lock_take; every arm's server_up inherits WW_GPU_LOCK_FD), before
# anything is stopped; held by another job: exit 75, nothing touched (pass 7, V5).
export WW_BENCH_OUT=$O
# shellcheck source=lib.sh
source "$MAIN/benchmarks/harness/lib.sh"
gpu_lock_take 120 || exit 75
# end of run, also on error or signal: the restore rule (lib.sh restore_at_exit, decision in $O/restore.log; NO_RESTORE=1
# skips), then the `production: up|DOWN` line. The only restore of the run: the session.sh copy has none.
trap '[ -e "$O/SESSION-DONE" ] || echo "$(date -Is) interrupted" >> "$O/runner.log"; restore_at_exit; production_postcheck' EXIT
trap 'exit 130' INT TERM HUP
rm -f "$O/RUN-DONE"
echo "$(date -Is) clear_mode3_hang start xid=$(journalctl -k -b | grep -ci xid) user_core=$USER_CORE arms=${arms[*]}" >> "$O/runner.log"
env -u SHELLOPTS bash "$O/session.sh" "${arms[@]}"
echo "$(date -Is) clear_mode3_hang done; xid=$(journalctl -k -b | grep -ci xid) $(docker ps --format '{{.Names}} {{.Image}}' | grep -E '^(white-whale|dsv41-flash-rust) ')" >> "$O/runner.log"
python3 -I "$O/summarize.py" "$O" $(for a in "${arms[@]}"; do echo "${a%%:*}"; done) > "$O/summary.jsonl" 2> "$O/summarize.err" || true
touch "$O/RUN-DONE"
tail -n 20 "$O/runner.log"
