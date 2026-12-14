#!/bin/bash
# Session O step 1 (plans/planning-gap-round.md step 1, extended): ONE nsys boot of WW_IMAGE at production settings
# (production.env + harness pins: WW_PREFIX_TURN_STEPS=0, WW_THINK_STYLE=none) with WW_NVTX=1 WW_STEP_TIMING=1.
#   1. warm-up request, then the plan1 prime: planning task plan-configurator-state, greedy (identity bd69ad3e1899)
#   2. planning set C1 T=1 --seed-base 1000; capture CAP_DUR s at CAP_AT s into the run (NT); stop the client
#   3. planning set C1 greedy (repeat of the prime's text for task 1); capture at CAP_AT s (NG); stop the client
# A /metrics poller (5 s) runs throughout (untraced step ms before each capture). Production restored at exit.
# Usage: trace.sh OUTDIR   (env -u SHELLOPTS bash; nohup)
ROOT=/home/theo/llm/white-whale
HERE=$ROOT/benchmarks/harness
D=$1; [ -n "$D" ] || exit 2; mkdir -p "$D"; D=$(cd "$D" && pwd)
export WW_BENCH_OUT=$D WW_IMAGE=${WW_IMAGE:-white-whale:a4421c3}
CAP_AT=${CAP_AT:-120}; CAP_DUR=${CAP_DUR:-5}
exec 9>>"${WW_GPU_LOCK:-/tmp/ds4-gpu-job.lock}"
flock -w 3600 9 || { echo "GPU lock busy" >&2; exit 2; }
source "$HERE/lib.sh"
note() { echo "$(date -Is) $*" | tee -a "$D/runner.log"; }
load_key || exit 1
prod_up=0; production_running && prod_up=1
{ echo "start=$(date -Is)"; echo "image=$WW_IMAGE"; echo "image_id=$(docker image inspect "$WW_IMAGE" --format '{{.Id}}')"
  echo "prod_up=$prod_up"; echo "xid_before=$(xid_count)"; } > "$D/session.meta"
X0=$(xid_count)
metrics() { curl -s -m 20 ${API_KEY:+-H "Authorization: Bearer $API_KEY"} "$BASE/metrics"; }
POLLER=""; CL=""
on_exit() {
    local rc=$?
    trap - EXIT; trap '' INT TERM HUP
    [ -n "$POLLER" ] && kill "$POLLER" 2>/dev/null
    [ -n "$CL" ] && kill "$CL" 2>/dev/null
    if docker ps -aq -f "name=^$SERVICE\$" | grep -q .; then
        docker logs -t "$SERVICE" > "$D/server.log" 2>&1; server_down
    fi
    { echo "xid_after=$(xid_count)"; echo "end=$(date -Is)"; echo "rc=$rc"; } >> "$D/session.meta"
    unset WW_EXTRA_COMPOSE
    if [ $prod_up = 1 ]; then note "restoring production"; restore_production
        production_running || { note "RESTORE FAILED"; touch "$D/RESTORE-FAILED"; }; fi
    rm -rf "$D/prefix-scratch"
    note "exit rc=$rc"; echo "$rc" > "$D/DONE"; exit "$rc"
}
trap on_exit EXIT
trap 'exit 130' INT TERM HUP
check() { # check TAG: Xid and container
    local x; x=$(xid_count)
    [ "$x" = "$X0" ] || { note "STOP: new Xid ($X0 -> $x) after $1"; touch "$D/FAULT"; exit 3; }
    docker ps -q -f "name=^$SERVICE\$" | grep -q . || { note "STOP: container gone after $1"; touch "$D/FAULT"; exit 3; }
}
idle_wait() { # wait until no request is active (max 120 s)
    local i
    for i in $(seq 1 60); do
        metrics | python3 -I -c 'import json,sys; m=json.load(sys.stdin); a=[r for r in m.get("requests") or [] if r.get("phase") not in ("done","cancelled","failed","error")]; sys.exit(1 if a else 0)' && return 0
        sleep 2
    done; note "requests still active after 120 s"; return 1
}
poller() { while true; do metrics | python3 -I -c 'import json,sys,time
m=json.load(sys.stdin); print(json.dumps(dict(t=time.time(), step=m.get("step_time_ms"), generated=m.get("generated_tokens"), steps=m.get("batch_steps"), proposed=m.get("draft_proposed"), accepted=m.get("draft_accepted"))))' >> "$D/poll.jsonl" 2>/dev/null; sleep 5; done; }
APP=(python3 -I "$ROOT/tools/app_build.py" --base "$BASE" --log-cmd "docker logs -t --since {since} $SERVICE")
capture() { # capture NAME APP_ARGS...: run the planning client, capture at CAP_AT s, stop the client
    local name=$1; shift
    metrics > "$D/metrics-$name-start.json"
    "${APP[@]}" "$@" > "$D/$name-partial.jsonl" 2> "$D/$name-partial.err" & CL=$!
    local t0; t0=$(date +%s)
    while [ $(( $(date +%s) - t0 )) -lt "$CAP_AT" ]; do sleep 5; kill -0 "$CL" 2>/dev/null || { note "$name: client ended early"; break; }; done
    metrics > "$D/metrics-$name-before.json"
    note "$name: capture start at +$(( $(date +%s) - t0 )) s"
    docker exec "$SERVICE" /opt/nsys/target-linux-x64/nsys start --session=ds4 --sample=none -o "/out/$name" --force-overwrite=true > "$D/$name-nsys-start.log" 2>&1 || note "$name: nsys start rc=$?"
    sleep "$CAP_DUR"
    docker exec "$SERVICE" /opt/nsys/target-linux-x64/nsys stop --session=ds4 > "$D/$name-nsys-stop.log" 2>&1 || note "$name: nsys stop rc=$?"
    metrics > "$D/metrics-$name-after.json"
    kill "$CL" 2>/dev/null; wait "$CL" 2>/dev/null; CL=""
    note "$name: client stopped"
    idle_wait; check "$name"
}
note "stop production"; stop_production
export WW_EXTRA_COMPOSE="-f $HERE/nsys.yml"
note "boot $WW_IMAGE (nsys, WW_NVTX=1 WW_STEP_TIMING=1)"
t0=$(date +%s)
server_up WW_STEP_TIMING=1 WW_NVTX=1 || { note "boot failed"; exit 2; }
note "serving after $(( $(date +%s) - t0 )) s"
docker exec "$SERVICE" env | grep -E '^CUDA_|^WW_' | grep -v -E 'KEY' | sort > "$D/env"
check boot
poller & POLLER=$!
curl -s -m 900 ${API_KEY:+-H "Authorization: Bearer $API_KEY"} -H 'Content-Type: application/json' "$BASE/v1/chat/completions" \
    -d '{"model":"DeepSeek V4.1 Flash","max_tokens":64,"temperature":0,"messages":[{"role":"user","content":"Write a Python function that reverses a string."}]}' > "$D/warmup.json"
note "prime: plan-configurator-state greedy"
metrics > "$D/metrics-prime-before.json"
"${APP[@]}" --tasks plan-configurator-state > "$D/prime.jsonl" 2> "$D/prime.err"; r=$?
metrics > "$D/metrics-prime-after.json"
note "prime rc=$r"; [ $r = 0 ] || exit 4
python3 -I - "$D/prime.jsonl" <<'PY' >> "$D/runner.log" || { note "IDENTITY MISMATCH"; touch "$D/HASH-MISMATCH"; exit 4; }
import json, sys
L = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
h = [x for x in L if x.get("summary")][-1]["hashes"]
got = h.get("plan-configurator-state", "")[:12]
print("identity plan-configurator-state", got, "ref bd69ad3e1899", "ok" if got == "bd69ad3e1899" else "MISMATCH")
sys.exit(0 if got == "bd69ad3e1899" else 1)
PY
check prime
capture NT --tasks planning --temperature 1 --seed-base 1000
capture NG --tasks planning
docker logs "$SERVICE" 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU' | head -20 > "$D/fatal-grep.txt"
note "fatal-grep lines: $(wc -l < "$D/fatal-grep.txt")"
exit 0
