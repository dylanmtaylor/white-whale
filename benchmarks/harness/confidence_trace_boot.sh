#!/bin/bash
# confidence_trace_boot.sh [WW_IMAGE=img] [ESSAY=1] [OUT=dir] [ENV=VAL...]
#
# Stage-0 "wide trace" boot of docs/notes/speculation-acceptance-study-2026-12-07.md (section 4). NOT a timing run: tracing
# prints one log line per verified round, which distorts throughput (ledger 1201). GPU boot; run it only when you own
# the inference GPUs (WW_GPUS, default 1,2). Run with `env -u SHELLOPTS bash` (the login SHELLOPTS onecmd trap).
#
# Settings: production.env + WW_CONFIDENCE_THRESHOLD=0 WW_CONFIDENCE_TRACE=1 (every learned round drafts and verifies
# its full width, so the trace has each round's full confidence curve and its true accepted length), WW_STEP_TIMING=1,
# WW_MOE_STATS=0, GPU core dumps, the hang watchdog with WW_FAULT_EXIT_SECONDS=0 (lib.sh HANG_CAPTURE_ENV: a step hang
# or fault marks the engine down but never exits it during the capture), a fresh prefix tier. Phases (as R3-1 / r71 abx):
#   prime  six_streams.py 6 x 404k (cold prefix tier)
#   c6     long_decode.py --clients 6 --output 768 --rounds 2      (C6 404k coding)
#   c1     long_decode.py --clients 1 --output 768 --rounds 2      (C1 404k coding)
#   25k    edit_scaling.py --clients 6 --waves 2 --vary 7          (decode.sh SERVER=external)
#   essay  ESSAY=1 only: long_ctx.sh WORDS=127000 WAVES=2 (6 x 400k essays; ~10 min of cold prefill)
# Then production is restored by the restore rule (lib.sh restore_at_exit: tools/ww up), whatever happened.
#
# Image. The attributed trace line (session/step/round/source/width/sessions/committed) needs an engine built from
# experiment/confidence-trace-replay (default-off flag; identical to r71 otherwise):
#   cd <worktree> && cargo build --release --locked --features recipe-prefill,flashinfer-prefill \
#     && docker build --label "org.opencontainers.image.revision=$(git rev-parse HEAD)" \
#        -t white-whale:tp2-r71-conftrace-$(git rev-parse --short HEAD) .
# (the Dockerfile copies target/release/white-whale (ds4-flash-rs before the rename's stage 3): build without
# CARGO_TARGET_DIR, or copy the binary there).
# The production image (ds4-flash-rs:tp2-r71-20261206) also works but prints the legacy line (kept/accepted/scores,
# learned rounds only): C1 is then fine, C6 / 25k can be attributed per phase only.
#
# Exactness: drafting and the gate never change greedy outputs (verify_proposals commits the target's argmax whatever
# was proposed), so threshold 0 must reproduce production's hashes. The post-check runs r71's check.py (prime 6/6,
# C6 rows = A1, C1 = A1[0], 25k = the e0-e2 C2 waves) and marks the run TRACE-HASH-FAIL on any difference.
#
# Outputs under benchmarks/results/agents/conf-trace-<date>/ (label T): T.meta (phase markers), T.server.log.gz (the
# trace), T.env, T.prime.jsonl, T.jsonl (C6), T-c1.jsonl, T-c6-25k-c6.jsonl, T.metrics-<phase>.json, T.check,
# T.replay.txt / T.replay.json (analysis/confidence_replay.py production + sweep + histogram), DONE-T / FAULT-T.
set -u
HARNESS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HARNESS/../.." && pwd)"
# shellcheck source=../../tools/ww_env.sh
source "$REPO/tools/ww_env.sh"; ww_env_import  # legacy-prefix exports -> WW_*
IMAGE=ds4-flash-rs:tp2-r71-20261206
ESSAY=0
O=$REPO/benchmarks/results/agents/conf-trace-$(date +%Y%m%d)
extra=()
for a in "$@"; do
    a=$(ww_env_kv "$a")
    case $a in
        WW_IMAGE=*) IMAGE=${a#WW_IMAGE=} ;;
        ESSAY=*) ESSAY=${a#ESSAY=} ;;
        OUT=*) O=${a#OUT=} ;;
        *=*) extra+=("$a") ;;
        *) echo "unknown argument $a" >&2; exit 2 ;;
    esac
done
export WW_IMAGE=$IMAGE WW_BENCH_OUT=$O
mkdir -p "$O"
# WW_CONFIDENCE_TRACE is not in the generated override.yml (production.env does not set it): pass it here, with
# the r71 core-dump settings.
cat > "$O/trace-compose.yml" <<'YML'
services:
  white-whale:
    environment:
      WW_CONFIDENCE_TRACE: "1"
      CUDA_ENABLE_COREDUMP_ON_EXCEPTION: "1"
      CUDA_COREDUMP_GENERATION_FLAGS: "skip_nonrelocated_elf_images,skip_global_memory,skip_shared_memory,skip_local_memory"
      CUDA_COREDUMP_FILE: "/prefix/core.%h.%p"
      CUDA_COREDUMP_SHOW_PROGRESS: "1"
      CUDA_ENABLE_USER_TRIGGERED_COREDUMP: "1"
      CUDA_COREDUMP_PIPE: "/prefix/corepipe.cuda.%h.%p"
YML
export WW_EXTRA_COMPOSE="-f $O/trace-compose.yml"
source "$HARNESS/lib.sh"
install_restore_trap   # lib.sh: engine down, the restore rule, `production: up|DOWN` last, on any exit
label=T
HIST=$REPO/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
CHECK=$REPO/benchmarks/results/agents/r71-20261206/check.py
rm -f "$O/DONE-$label" "$O/FAULT-$label" "$O/HANG-$label" "$O/TRACE-HASH-FAIL"
now() { date +%Y-%m-%dT%H:%M:%S.%N%:z; }
xb=$(xid_count)
{
echo "start $(now) label=$label image=$IMAGE image_id=$(docker image inspect "$IMAGE" --format '{{.Id}}') revision=$(docker image inspect "$IMAGE" --format '{{index .Config.Labels "org.opencontainers.image.revision"}}') essay=$ESSAY args=${HANG_CAPTURE_ENV[*]} WW_CONFIDENCE_THRESHOLD=0 WW_CONFIDENCE_TRACE=1 WW_STEP_TIMING=1 WW_MOE_STATS=0 ${extra[*]}"
echo "xid_before=$xb"
nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader -i "${WW_GPUS:-1,2}"
} > "$O/$label.meta"
load_key || exit 1
auth_header_file || exit 1  # tools/ww_env.sh (via lib.sh): the key for ww_curl, never on a command line
uvpy() { (cd "$REPO/tools" && uv run -q --with tokenizers==0.22.2 python "$@"); }
snap() { ww_curl -s -m 10 "$BASE/metrics" > "$O/$label.metrics-$1.json"; echo "phase_$1 $(now)" >> "$O/$label.meta"; }
begin() { echo "phase_start_$1 $(now)" >> "$O/$label.meta"; }
# lib.sh FATAL_RE (includes the engine's own `engine down:` line) plus the hop-fusion fallbacks
faulted() { [ -e "$O/HANG-$label" ] || docker logs $SERVICE 2>&1 | grep -qE "$FATAL_RE|hop fusion: poller timeout|hop fusion: disabled for the process" || [ "$(xid_count)" != "$xb" ]; }
ok() { [ "$crc" = 0 ] && ! faulted; }
rc=0; crc=0; wd=
if server_up "${HANG_CAPTURE_ENV[@]}" WW_CONFIDENCE_THRESHOLD=0 WW_CONFIDENCE_TRACE=1 WW_STEP_TIMING=1 WW_MOE_STATS=0 "${extra[@]}"; then
    echo "serving $(now)" >> "$O/$label.meta"
    docker exec $SERVICE env | grep -E '^CUDA_|^WW_|^DS4_' | sort > "$O/$label.env"  # ww-env: legacy (a leaked DS4_ name shows in the dump)
    grep -qx 'WW_CONFIDENCE_TRACE=1' "$O/$label.env" && grep -qx 'WW_CONFIDENCE_THRESHOLD=0' "$O/$label.env" \
        || { echo "env check failed: trace flags not in the container" >> "$O/$label.meta"; crc=8; }
    grep -qx 'WW_FAULT_EXIT_SECONDS=0' "$O/$label.env" \
        || echo "warning: WW_FAULT_EXIT_SECONDS is not 0: a step hang's fault exit can cut the hang capture short" >> "$O/$label.meta"
    ww_curl -s -m 10 "$BASE/metrics" > "$O/$label.metrics-start.json"
    # the restore trap (lib.sh harness_on_exit) kills it on every exit path, an interrupt included (pass 7, V3); it
    # also ends on its own once the engine is gone
    env -u SHELLOPTS bash "$HARNESS/hang/hang_watchdog.sh" "$O" "$label" & wd=$!; HARNESS_BG_PIDS=$wd
    if ok; then
        begin prime
        uvpy six_streams.py --base "$BASE" --seed 26611502719397 --input 404000 --output 128 --rounds 1 \
            > "$O/$label.prime.jsonl" 2> "$O/$label.prime.err" || crc=$?
        snap prime
    fi
    if ok; then
        begin c6
        uvpy long_decode.py --base "$BASE" --histories "$HIST" --clients 6 --output 768 --rounds 2 > "$O/$label.jsonl" 2> "$O/$label.err" || crc=$?
        snap c6
    fi
    if ok; then
        begin c1
        uvpy long_decode.py --base "$BASE" --histories "$HIST" --clients 1 --output 768 --rounds 2 > "$O/$label-c1.jsonl" 2> "$O/$label-c1.err" || crc=$?
        snap c1
    fi
    if ok; then
        begin 25k
        SERVER=external CLIENTS=6 WAVES=2 VARY=7 env -u SHELLOPTS bash "$HARNESS/decode.sh" "$label-c6-25k" \
            > "$O/$label-c6-25k.summary" 2>&1 || crc=$?
        snap 25k
    fi
    if ok && [ "$ESSAY" = 1 ]; then
        begin essay
        SERVER=external WORDS=127000 WAVES=2 env -u SHELLOPTS bash "$HARNESS/long_ctx.sh" "$label-400k" > "$O/$label-400k.out" 2>&1 || crc=$?
        snap essay
    fi
    ww_curl -s -m 10 "$BASE/metrics" > "$O/$label.metrics-final.json"
    faulted && touch "$O/FAULT-$label"
    sleep 3
    docker logs -t $SERVICE > "$O/$label.server.log" 2>&1; server_down
else
    rc=1; echo "server_up failed" >> "$O/$label.meta"; docker logs -t $SERVICE > "$O/$label.server.log" 2>&1; server_down
fi
auth_cleanup; restore_at_exit || true   # restore before the analysis; the exit trap then finds production up
log="$O/$label.server.log"
xa=$(xid_count)
lines=$(grep -c 'draft-confidence ' "$log")
attributed=$(grep -c 'draft-confidence .* session=' "$log")
err=$(grep -c -E "$FATAL_RE|hop fusion: poller timeout" "$log")
{ echo "trace_lines=$lines attributed=$attributed fatal_lines=$err client_rc=$crc xid_after=$xa"
  [ "$lines" -gt 0 ] && [ "$attributed" = 0 ] && echo "legacy trace format (image predates the attributed line): C6 per phase only"
  echo "rc=$rc end $(now)"; } >> "$O/$label.meta"
gzip -f "$log"
# Exactness post-check: threshold 0 must reproduce production's hashes.
python3 -I "$CHECK" "$O" "$label" > "$O/$label.check" 2>&1 || touch "$O/TRACE-HASH-FAIL"
metrics=(start="$O/$label.metrics-start.json")
for p in prime c6 c1 25k essay; do [ -e "$O/$label.metrics-$p.json" ] && metrics+=("$p=$O/$label.metrics-$p.json"); done
R="$HARNESS/analysis/confidence_replay.py"
python3 -I "$R" "$log.gz" --phases "$O/$label.meta" --histogram --sweep --per-session --metrics "${metrics[@]}" \
    > "$O/$label.replay.txt" 2>&1
python3 -I "$R" "$log.gz" --phases "$O/$label.meta" --histogram --sweep --metrics "${metrics[@]}" --json \
    > "$O/$label.replay.json" 2>/dev/null
{ [ "$xa" != "$xb" ] || [ "$err" != 0 ] || [ "$crc" != 0 ] || [ "$rc" != 0 ] || [ -e "$O/HANG-$label" ]; } && touch "$O/FAULT-$label"
echo $rc > "$O/DONE-$label"
echo "done: $(cat "$O/$label.check" | tail -1); trace lines $lines (attributed $attributed); $([ -e "$O/TRACE-HASH-FAIL" ] && echo HASH FAIL || echo hashes ok)"
