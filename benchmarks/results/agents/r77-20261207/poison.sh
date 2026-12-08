#!/bin/bash
# r77 step 5: warm poison run. One boot of the candidate with production env + DS4_DECODE_ARENA_POISON=1
# DS4_STEP_TIMING=1 DS4_MOE_STATS=0, GPU cores, hang watchdog, the image's warm prefix tier (PRIME=warm tier: the
# C6/C1 coding prompts restore). During a C6 404k wave set (--rounds 2 = 3 waves) and a C1 wave set (--rounds 1) a
# flipper POSTs /admin/flags every FLIP_S seconds through: SPLIT_ARGMAX=0, INDEX_SELECT_BATCH=0,
# EXPERT_EPILOGUE_FUSE=1, FAST_ATTN_V3=1, DENSE_GROUPED=1 (accumulating), reset, all of them + the other bracket
# flags (INDEX_SCORE_EPILOGUE=2, HEAD_TOKEN_TILES=8, DRAFT_EXPERT_GROUP=1), reset. DS4_DECODE_INDEX_MMA is never
# flipped, so every row must stay identical to A1. Files follow check.py's naming (label PZ); then
# check.py PZ --off --arena2 (poison_checked > 0, no POISON CHECK FAILED, hashes).
# Usage: poison.sh <image> <prefix tier dir>
O=/home/theo/llm/custom-deepseek-4.1-flash-inference-engine/benchmarks/results/agents/r77-20261207
IMG=$1; TIER=$2; L=PZ; FLIP_S=${FLIP_S:-4}
H=/tmp/ds4-r77/benchmarks/harness
export DS4_BENCH_OUT=$O DS4_IMAGE=$IMG
source $H/lib.sh
load_key || exit 1
HIST=/tmp/ds4-r77/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
B=http://127.0.0.1:8001
rm -f $O/DONE-$L $O/FAULT-$L $O/HANG-$L
xb=$(xid_count)
echo "start $(date -Is) image=$IMG image_id=$(docker image inspect $IMG --format '{{.Id}}') tier=$TIER xid_before=$xb" > $O/$L.meta
apply_env DS4_STEP_TIMING=1 DS4_MOE_STATS=0 DS4_DECODE_ARENA_POISON=1
export DS4_HOST_PREFIX_DIR=$TIER DS4_EXTRA_COMPOSE="-f $O/core-compose.yml"
rm -rf "$TIER/live"; rm -f "$TIER"/corepipe.*
{ docker stop -t 240 dsv41-flash-rust; docker rm dsv41-flash-rust; } >/dev/null 2>&1
compose down --timeout 240 >/dev/null 2>&1
compose up --no-build -d >/dev/null 2>&1 || { echo "compose up failed" >> $O/$L.meta; echo 1 > $O/DONE-$L; exit 1; }
up=0; for i in $(seq 1 400); do docker logs $SERVICE 2>&1 | grep -q '^serving' && { up=1; sleep 3; break; }; docker ps -q -f name=$SERVICE | grep -q . || break; sleep 5; done
[ $up = 1 ] || { echo "boot failed" >> $O/$L.meta; docker logs -t $SERVICE > $O/$L.server.log 2>&1; gzip -f $O/$L.server.log; server_down; echo 1 > $O/DONE-$L; exit 1; }
echo "serving $(date -Is)" >> $O/$L.meta
docker exec $SERVICE env | grep -E '^CUDA_|^DS4_' | sort > $O/$L.env
mkdir -p $O/wd-$L; ln -sfn $TIER $O/wd-$L/prefix-scratch
env -u SHELLOPTS bash $H/hang/hang_watchdog.sh $O/wd-$L $L & wd=$!
cu() { curl -s -m 60 -H "Authorization: Bearer $API_KEY" -H 'Content-Type: application/json' "$@"; }
SEQ=('{"set":{"DS4_SPLIT_ARGMAX":"0"}}' '{"set":{"DS4_INDEX_SELECT_BATCH":"0"}}' '{"set":{"DS4_EXPERT_EPILOGUE_FUSE":"1"}}'
     '{"set":{"DS4_FAST_ATTN_V3":"1"}}' '{"set":{"DS4_DENSE_GROUPED":"1"}}' RESET
     '{"set":{"DS4_SPLIT_ARGMAX":"0","DS4_INDEX_SELECT_BATCH":"0","DS4_EXPERT_EPILOGUE_FUSE":"1","DS4_FAST_ATTN_V3":"1","DS4_DENSE_GROUPED":"1","DS4_INDEX_SCORE_EPILOGUE":"2","DS4_HEAD_TOKEN_TILES":"8","DS4_DRAFT_EXPERT_GROUP":"1"}}' RESET)
flipper() { # flipper <stopfile>
    local i=0
    while [ ! -e "$1" ]; do
        local s=${SEQ[$((i % ${#SEQ[@]}))]} r
        if [ "$s" = RESET ]; then r=$(cu -X POST -d '{}' $B/admin/flags/reset); else r=$(cu -X POST -d "$s" $B/admin/flags); fi
        echo "$(date +%T.%N | cut -c1-12) $s -> $(echo "$r" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("gen", d.get("generation"), "quiesced", d.get("quiesced"), d.get("error", ""))' 2>&1)" >> $O/$L.flips
        i=$((i + 1)); sleep $FLIP_S
    done
}
uvpy() { (cd /tmp/ds4-r77/tools && uv run -q --with tokenizers==0.22.2 python "$@"); }
crc=0
rm -f $O/$L.flips /tmp/r77/pz.stop
flipper /tmp/r77/pz.stop & fp=$!
uvpy long_decode.py --histories $HIST --clients 6 --output 768 --rounds 2 --base $B > $O/$L.jsonl 2> $O/$L.err || crc=$?
echo "coding_rc=$crc $(date -Is)" >> $O/$L.meta
uvpy long_decode.py --histories $HIST --clients 1 --output 768 --rounds 1 --base $B > $O/$L-c1.jsonl 2> $O/$L-c1.err || crc=$?
echo "coding-c1_rc=$crc $(date -Is)" >> $O/$L.meta
touch /tmp/r77/pz.stop; wait $fp
cu -X POST -d '{}' $B/admin/flags/reset >> $O/$L.flips; echo >> $O/$L.flips
cu $B/metrics > $O/$L.metrics-final.json
kill $wd 2>/dev/null
sleep 3
docker logs -t $SERVICE > $O/$L.server.log 2>&1; server_down
xa=$(xid_count); n=0; for f in "$TIER"/core.*; do [ -e "$f" ] || continue; mv "$f" /tmp/r77/cores/; n=$((n+1)); done
err=$(grep -c -E 'error 700|terminating worker|illegal memory|Could not retire|LSE writes|Warp MMU|POISON CHECK FAILED|engine marked unavailable|recovery=exhausted|disabled for the process|disabled for this process' $O/$L.server.log)
echo "flips=$(grep -c gen $O/$L.flips) flip_errors=$(grep -c -v 'quiesced True' $O/$L.flips) poison_failed=$(grep -c 'POISON CHECK FAILED' $O/$L.server.log) fatal_lines=$err cores=$n client_rc=$crc xid_after=$xa end $(date -Is)" >> $O/$L.meta
gzip -f $O/$L.server.log
{ [ "$xa" != "$xb" ] || [ $n != 0 ] || [ $err != 0 ] || [ $crc != 0 ] || [ -e $O/wd-$L/HANG-$L ]; } && touch $O/FAULT-$L
python3 -I $O/check.py $O $L --off --arena2 > $O/$L.check 2>&1; echo "check_rc=$?" >> $O/$L.meta
echo 0 > $O/DONE-$L
