#!/bin/bash
# Session AA, boot V (held; production settings + harness pins, BOOT_ENV WW_PREFIX_TURN_STEPS=1, PRIME=cold).
# The harness arms (C B C; phases c1, plan1) ran first: G-0 prime / coding prime (A1_TURN1) / C1, and plan1 + C1
# identity of B = WW_SPEC_VERIFY_HOIST_Q=1,WW_SPEC_VERIFY_PREFETCH=16 (greedy: the levers do not run, review F7).
# Here (plan verify-normaliser.md step 2):
# 1. G-0 planning greedy, 4 tasks (digest c72046787758 = d270793ab7a6 / 0599cd31d267 / 458c6f3c5ae2 / ff26ebf2dfeb).
# 2. BRACKET=1: planning C1 T = 1, halves A + B per arm; seed 1000: W C H P8 P16 B C; seed 20261210: W C B P16 P8 H C.
#    T = 1 text identical across the arms of a seed (W included: same control). /metrics before / after every run
#    (spec_sampling verify_* counters, expert_cache room for planning-cold-plan step 3).
# Stops (RELEASE) on a new Xid, a dead container, a failed flip or run, a T = 1 identity mismatch.
D=$1; O=$D/runs; mkdir -p "$O"
. "$(dirname "$0")/common.sh"
APP=(timeout 590 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
HALF_A=plan-configurator-state,plan-rust-async
HALF_B=plan-fastapi-review,plan-dashboard-spec
declare -A SPEC=([C]=C [W]=C [H]='H:WW_SPEC_VERIFY_HOIST_Q=1' [P8]='P8:WW_SPEC_VERIFY_PREFETCH=8'
    [P16]='P16:WW_SPEC_VERIFY_PREFETCH=16' [B]='B:WW_SPEC_VERIFY_HOIST_Q=1,WW_SPEC_VERIFY_PREFETCH=16')
vflip() {
    python3 -I "$ROOT/benchmarks/harness/warm_bracket.py" flip --base "$B" "$2" > "$O/flip-$1.json" 2>&1 || release "flip $1 failed: $(tail -2 "$O/flip-$1.json")" 8
    curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-$1.json"
    log "flip $1: $(python3 -I -c 'import json,sys; f=json.load(open(sys.argv[1]))["flags"]; print({k: f.get(k) for k in ("WW_SPEC_VERIFY_SPLIT","WW_SPEC_VERIFY_HOIST_Q","WW_SPEC_VERIFY_PREFETCH","WW_PREFIX_TURN_STEPS","WW_PDL")})' "$O/flags-$1.json" 2>&1)"
}
summ() {
    python3 -I - "$O" "$1" <<'PY'
import json, sys
o, t = sys.argv[1], sys.argv[2]
try:
    s = [json.loads(x) for x in open(f"{o}/{t}.jsonl") if x.strip().startswith("{")]
    s = [x for x in s if x.get("summary")][-1]
    a, b = (json.load(open(f"{o}/metrics-{t}-{w}.json")) for w in ("before", "after"))
except Exception as e:  # noqa: BLE001
    print("summary error", e); sys.exit()
sa, sb = a.get("spec_sampling") or {}, b.get("spec_sampling") or {}
v = {k: sb.get(k, 0) - sa.get(k, 0) for k in ("verify_split_rounds", "verify_hoisted_rounds", "verify_prefetch_rounds", "verify_hoist_declined")}
e = b.get("expert_cache") or {}
print("tok/s", s.get("decode_tok_s"), "steps", s.get("batch_steps"), "hashes", {k: x[:12] for k, x in (s.get("hashes") or {}).items()},
      "verify", v, "room", {k: e.get(k) for k in ("capacity_free_mib", "above_budget", "capacity", "resident_experts")},
      "misses", (b.get("expert_cache") or {}).get("misses", 0) - (a.get("expert_cache") or {}).get("misses", 0))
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
        if [ $s = 1000 ]; then order="W C H P8 P16 B C"; else order="W C B P16 P8 H C"; fi
        i=0; tags=()
        for arm in $order; do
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
vflip end C
metrics > "$O/metrics-end.json"
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout' | head -20 > "$O/fatal-grep.txt"
log "fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
touch "$O/ALL-DONE"
release "all runs done" 0
