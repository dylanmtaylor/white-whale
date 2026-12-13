#!/bin/bash
# Session AB, boot V (held; production settings + harness pins, BOOT_ENV WW_PREFIX_TURN_STEPS=1, PRIME=cold).
# The harness arms (C A C; phases c1, plan1; A = WW_DECODE_FUSE=prep,hop,entry) ran first: G-0 prime / coding prime
# (A1_TURN1) / C1, and G1 (plan1 greedy identity of A). Here (plan decode-fuse.md steps 2-3):
# 1. G-0 planning greedy, 4 tasks (turn steps on: digest c72046787758 = d270793ab7a6 / 0599cd31d267 / 458c6f3c5ae2 /
#    ff26ebf2dfeb).
# 2. BRACKET=1: planning C1 T = 1, halves A + B per arm; seed 1000: W C prep hop entry all C; seed 20261210:
#    W C all entry hop prep C. Groups killed by an earlier gate are dropped ($S/groups lists the live ones; `all` =
#    the live set). T = 1 text identical across the arms of a seed. /metrics before / after every run.
# 3. EDIT=1: code-edit fixture (edit_scaling.py --clients 1 --waves 3 --vary 7), arms C all C.
# 3b. C6PROBE=1: C6 per-group probe (arms C prep hop entry C, long_decode --rounds 6), added after boot S.
# 4. Confirmation: waits up to 30 min for $S/confirm.spec (a flip spec such as `P:WW_DECODE_FUSE=prep`, or `none`);
#    with a spec: arms C P C, each C6 decode (~2 min, long_decode --rounds 10) and the 25k six-edit burst
#    (edit_scaling --clients 6 --waves 2 --vary 7).
# Stops (RELEASE) on a new Xid, a dead container, a failed flip or run, a T = 1 identity mismatch.
D=$1; O=$D/runs; mkdir -p "$O"
. "$(dirname "$0")/common.sh"
APP=(timeout 900 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
HIST=$ROOT/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
LD=(timeout 1200 uv run -q --with tokenizers==0.22.2 python "$ROOT/tools/long_decode.py" --histories "$HIST" --clients 6 --output 768 --base "$B")
ED=(timeout 1200 python3 -I "$ROOT/tools/edit_scaling.py" --base "$B")
HALF_A=plan-configurator-state,plan-rust-async
HALF_B=plan-fastapi-review,plan-dashboard-spec
LIVE=$(cat "$S/groups" 2>/dev/null || echo "prep hop entry")
ALL=$(echo $LIVE | tr ' ' ',')
log "live groups: [$LIVE] all=$ALL"
declare -A SPEC=([C]=C [W]=C [prep]='prep:WW_DECODE_FUSE=prep' [hop]='hop:WW_DECODE_FUSE=hop'
    [entry]='entry:WW_DECODE_FUSE=entry' [all]="all:WW_DECODE_FUSE=$ALL")
vflip() {
    python3 -I "$ROOT/benchmarks/harness/warm_bracket.py" flip --base "$B" "$2" > "$O/flip-$1.json" 2>&1 || release "flip $1 failed: $(tail -2 "$O/flip-$1.json")" 8
    curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-$1.json"
    log "flip $1: $(python3 -I -c 'import json,sys; f=json.load(open(sys.argv[1]))["flags"]; print({k: f.get(k) for k in ("WW_DECODE_FUSE","WW_PDL","WW_SPEC_VERIFY_PREFETCH","WW_PREFIX_TURN_STEPS")})' "$O/flags-$1.json" 2>&1)"
}
summ() {
    python3 -I - "$O" "$1" <<'PY'
import json, sys
o, t = sys.argv[1], sys.argv[2]
try:
    s = [json.loads(x) for x in open(f"{o}/{t}.jsonl") if x.strip().startswith("{")]
    a, b = (json.load(open(f"{o}/metrics-{t}-{w}.json")) for w in ("before", "after"))
except Exception as e:  # noqa: BLE001
    print("summary error", e); sys.exit()
last = ([x for x in s if x.get("summary")] or s or [{}])[-1]
d = lambda k: (b.get(k) or 0) - (a.get(k) or 0)
f = {k: d(k) for k in ("decode_fuse_steps", "decode_fuse_prep_launches", "decode_fuse_hop_launches", "decode_fuse_entry_launches",
                       "decode_fuse_declined_capture", "decode_fuse_declined_grid", "decode_fuse_declined_path")}
st = f["decode_fuse_steps"] or 1
print("tok/s", last.get("decode_tok_s") or last.get("aggregate_decode_tok_s"), "steps", last.get("batch_steps"),
      "hashes", {k: x[:12] for k, x in (last.get("hashes") or {}).items()},
      "per-step prep/hop/entry", [round(f[f"decode_fuse_{g}_launches"] / st, 1) for g in ("prep", "hop", "entry")], "fuse", f,
      "timeouts", d("hop_fusion_timeouts"), "violations", d("hop_fusion_order_violations"),
      "spec", {k: (b.get("spec_sampling") or {}).get(k, 0) - (a.get("spec_sampling") or {}).get(k, 0) for k in ("steps", "proposed", "accepted")})
PY
}
hashes() { tail -1 "$O/$1.jsonl" | python3 -I -c 'import json,sys; s=json.load(sys.stdin); print(" ".join(f"{k}={v[:12]}" for k, v in sorted((s.get("hashes") or {}).items())))'; }
same() { local ref; ref=$(hashes "$1"); shift; for t in "$@"; do [ "$(hashes "$t")" = "$ref" ] || { log "T1 IDENTITY MISMATCH $t: $(hashes "$t") vs $ref"; return 1; }; done; log "identity ok: $ref"; }
wait_hold; xid_check "at hold start"
log "holding; /home free $(df -h --output=avail /home | tail -1)"
curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-boot.json"
vflip g0 C
for h in g1:plan-configurator-state,plan-fastapi-review g2:plan-rust-async,plan-dashboard-spec; do
    n=${h%%:*}; t=${h#*:}
    run "g0-$n" "${APP[@]}" --tasks "$t" --history 40000 --transcripts "$O/transcripts-g0-$n"
    log "g0-$n $(summ "g0-$n")"
done
if [ "${BRACKET:-1}" = 1 ]; then
    for s in 1000 20261210; do
        if [ $s = 1000 ]; then order="W C prep hop entry all C"; else order="W C all entry hop prep C"; fi
        i=0; tags=()
        for arm in $order; do
            case $arm in prep|hop|entry) [[ " $LIVE " == *" $arm "* ]] || { log "skip arm $arm (group killed)"; continue; } ;; esac
            [ "$arm" = all ] && [ -z "$ALL" ] && continue
            tag="s$s-$i-$arm"; tags+=("$tag"); i=$((i + 1))
            vflip "$tag" "${SPEC[$arm]}"
            for h in A B; do
                [ $h = A ] && t=$HALF_A || t=$HALF_B
                run "t1-$h-$tag" "${APP[@]}" --tasks $t --temperature 1 --seed-base $s
                log "t1-$h-$tag $(summ "t1-$h-$tag")"
            done
        done
        for h in A B; do same $(printf "t1-$h-%s " "${tags[@]}") || release "s$s identity" 7; done
    done
fi
if [ "${EDIT:-1}" = 1 ] && [ -n "$ALL" ]; then
    i=0
    # edit.spec (written during the bracket): the candidate set for the code-edit arm (default: all live groups)
    ESPEC=$(cat "$S/edit.spec" 2>/dev/null || echo "${SPEC[all]}")
    log "edit arm spec: [$ESPEC]"
    for arm in C X C; do
        tag="ed-$i-$arm"; i=$((i + 1))
        [ $arm = C ] && sp=C || sp=$ESPEC
        vflip "$tag" "$sp"
        run "$tag" "${ED[@]}" --clients 1 --waves 3 --vary 7
        log "$tag $(summ "$tag") $(python3 -I -c 'import json,sys; w=[json.loads(x) for x in open(sys.argv[1]) if x.startswith("{")]; print([(x.get("wave"), round(x.get("upstream_tok_s") or 0, 2), round(x.get("whole_wave_tok_s") or 0, 2)) for x in w])' "$O/$tag.jsonl")"
    done
fi
if [ "${C6PROBE:-1}" = 1 ]; then
    # C6 per-group probe (added after boot S: all three groups cost ~3-4 % C6 tok/s there): C6 404k, 6 rounds per arm
    i=0
    for arm in C prep hop entry C; do
        case $arm in prep|hop|entry) [[ " $LIVE " == *" $arm "* ]] || continue ;; esac
        tag="p6-$i-$arm"; i=$((i + 1))
        vflip "$tag" "${SPEC[$arm]}"
        run "$tag" "${LD[@]}" --rounds 6
        log "$tag $(summ "$tag") $(tail -1 "$O/$tag.jsonl" | cut -c1-200)"
    done
fi
touch "$O/BRACKET-DONE"
log "bracket done; waiting for $S/confirm.spec (30 min)"
for _ in $(seq 1 180); do [ -e "$S/confirm.spec" ] && break; alive "while waiting"; sleep 10; done
CS=$(cat "$S/confirm.spec" 2>/dev/null || echo none)
log "confirm spec: [$CS]"
if [ "$CS" != none ]; then
    i=0
    for arm in C P C; do
        [ $arm = C ] && sp=C || sp=$CS
        vflip "cf-$i-$arm" "$sp"
        run "cf-$i-$arm-c6" "${LD[@]}" --rounds 10
        log "cf-$i-$arm-c6 $(summ "cf-$i-$arm-c6") $(tail -1 "$O/cf-$i-$arm-c6.jsonl" | cut -c1-300)"
        run "cf-$i-$arm-25k" "${ED[@]}" --clients 6 --waves 2 --vary 7
        log "cf-$i-$arm-25k $(summ "cf-$i-$arm-25k")"
        i=$((i + 1))
    done
fi
vflip end C
metrics > "$O/metrics-end.json"
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout|order violation|disabled for' | head -40 > "$O/fatal-grep.txt"
log "fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
touch "$O/ALL-DONE"
release "all runs done" 0
