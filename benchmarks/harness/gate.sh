#!/bin/bash
# gate.sh <label> [ENV=VAL...]
# The release gate used before deploying a round (about 1.5 h, unattended):
#   quality (GSM8K, HumanEval, needles), 5 fresh-boot 196k prompts (GPU-fault count),
#   the ~505k prompt, the mixed sequence, the essay -> 6 x 100k out-of-memory check,
#   and C1 / C4 / C6 decode. Results: $OUT/summary.log; then restores production.
H="$(dirname "$0")"; source "$H/lib.sh"
# end of run, also on error or signal: harness engine down, lib.sh restore_at_exit (NO_RESTORE=1 skips), then the
# `production: up|DOWN` line
trap 'server_down; restore_at_exit; production_postcheck' EXIT
trap 'exit 130' INT TERM HUP
label=$1; shift
echo "=== gate $label $(date +%F' '%T) image=$WW_IMAGE $*" | tee -a "$OUT/summary.log"
before=$(xid_count)
"$H/quality.sh" "$label" "$@"
"$H/repro196.sh" "$label-196k" 5 "$@"
PROMPTS="160000,$(( (RANDOM<<15) + RANDOM ))" "$H/prompts.sh" "$label-505k" "$@"
"$H/mixed.sh" "$label-mixed" "$@"
SAMPLE=1 WORDS=32000 WAVES=1 "$H/long_ctx.sh" "$label-essay100k" "$@"
CLIENTS="1 4 6" WAVES=5 VARY=7 "$H/decode.sh" "$label-decode" "$@" | tee -a "$OUT/summary.log"
after=$(xid_count)
echo "=== gate $label end $(date +%T): GPU faults during gate: $((after-before))" | tee -a "$OUT/summary.log"
