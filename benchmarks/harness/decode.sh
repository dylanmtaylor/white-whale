#!/bin/bash
# decode.sh <label> [ENV=VAL...]
# Agentic code-edit decode: fresh server, tools/edit_scaling.py waves per client count.
#   CLIENTS="1 4 6"  WAVES=5 (first wave is warm-up)  VARY=7 (distinct completions per wave)
#   PRE="<tokens>,<seed>"  optional fresh prompt before decoding (tools/cold_prefill.py)
#   FUNCTIONS=<n>  module size, i.e. the context (edit_scaling.py --functions; default 700 = 25,625 tokens)
#   DISTINCT=1     every client its own module, no shared prefix (edit_scaling.py --distinct)
#   MAX_TOKENS=<n> output tokens per request, every request stops on this length (default 1500)
#   PRIME=1        before the timed loop, one untimed wave of the largest client count (cold prompts: the measured
#                  waves then decode on warm prefixes); output <label>-prime.jsonl
#   The decode matrix (C1-C6 x context) runs this once per context: CLIENTS="1 2 3 4 5 6" DISTINCT=1 PRIME=1 FUNCTIONS=...
#   SERVER=external  use an already-running server on :$WW_PORT (default 8001) (e.g. the vLLM baseline)
# Output: $OUT/<label>-c<N>.jsonl; summary via analysis/summarize_decode.py
source "$(dirname "$0")/lib.sh"
label=$1; shift
NOMETRICS=$([ "${SERVER:-}" = external ] && echo --no-metrics)   # other servers (vLLM) have no engine counters
if [ "${SERVER:-}" = external ]; then load_key || exit 1; else install_restore_trap; server_up "$@" || exit 1; fi
harness_bg vram_sampler "$OUT/$label.vram"; sampler=$HARNESS_BG_PID   # lib.sh; the exit trap kills it on an early exit
ES_ARGS=(${FUNCTIONS:+--functions "$FUNCTIONS"} ${MAX_TOKENS:+--max-tokens "$MAX_TOKENS"})
[ "${DISTINCT:-}" = 1 ] && ES_ARGS+=(--distinct)
if [ "${PRIME:-}" = 1 ]; then   # untimed: cold prompts (prefill), not a result
    cmax=$(printf '%s\n' ${CLIENTS:-4 6} | sort -n | tail -1)
    python3 "$REPO/tools/edit_scaling.py" --base "$BASE" --clients "$cmax" --waves 1 "${ES_ARGS[@]}" > "$OUT/$label-prime.jsonl" || exit 1
fi
measure_begin "$label"   # lib.sh: timed window (tools/ww_build.sh freezes builds)
[ -n "${PRE:-}" ] && python3 "$REPO/tools/cold_prefill.py" --base "$BASE" $NOMETRICS --timing-only $PRE > "$OUT/$label.pre" 2>&1
for c in ${CLIENTS:-4 6}; do
    python3 "$REPO/tools/edit_scaling.py" --base "$BASE" --clients "$c" --waves "${WAVES:-5}" ${VARY:+--vary $VARY} "${ES_ARGS[@]}" > "$OUT/$label-c$c.jsonl"
done
measure_end
kill $sampler 2>/dev/null
[ "${SERVER:-}" = external ] || { save_log "$label"; [ -n "${KEEP:-}" ] || server_down; }
python3 "$(dirname "$0")/analysis/summarize_decode.py" "$OUT"/$label-c*.jsonl
