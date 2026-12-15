#!/bin/bash
# Step 4 gates on the production compose path (boot A): white-whale:19d0c0f via tools/ww up of this worktree
# (compose.yml + deploy/profiles/tp2-prefill.yml, production flags, the pin) on a SCRATCH prefix tier.
# 1. boot: `model pack: 1214` log line, /metrics model_pack, /v1/models metadata.model_pack, no env errors;
# 2. API conformance (live), the grounding goldens on all four wires, a chat request;
# 3. prefix tier: P1 cold, P2 identical repeat (RAM), graceful down, boot A2 on the same tier, P3 (disk); texts equal.
# Leaves production DOWN (the GPU tests follow).
. "$(dirname "$0")/common.sh"
D=$S/A; O=$S/A; mkdir -p "$O"
cd "$ROOT" || exit 2
P=$O/prefix-scratch; mkdir -p "$P"
up() {  # up TAG: tools/ww up on the scratch tier, timeline of /health
    local t0; t0=$(date +%s.%N)
    WW_HOST_PREFIX_DIR=$P python3 tools/ww up --no-wait > "$O/up-$1.txt" 2>&1; log "ww up ($1) rc=$? ($(tail -1 "$O/up-$1.txt"))"
    for _ in $(seq 1 240); do
        h=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "$B/health")
        [ "$h" = 200 ] && break
        docker ps -q -f name='^white-whale$' | grep -q . || { log "container gone during boot $1"; docker logs white-whale > "$O/boot-$1.log" 2>&1; return 1; }
        sleep 5
    done
    log "boot $1 healthy after $(python3 -c "import time; print(round(time.time()-$t0,1))") s (health $h)"
    [ "$h" = 200 ]
}
log "boot A: Xid $(xid); image pin: $(python3 tools/ww env 2>&1 | grep 'image pin')"
up A || exit 3
docker logs -t white-whale > "$O/boot.log" 2>&1
log "pack line: $(grep -m1 'model pack:' "$O/boot.log" | cut -c1-300)"
log "env errors: $(grep -c -E 'invalid environment|unknown WW_' "$O/boot.log")"
log "drafter/spec lines: $(grep -m4 -i -E 'drafter|spec.k|cold plan' "$O/boot.log" | cut -c1-200 | tr '\n' '|')"
metrics > "$O/metrics-boot.json"
acurl -m 30 "$B/v1/models" > "$O/models.json"
acurl -m 30 "$B/admin/flags" > "$O/flags.json"
python3 -I - "$O" <<'PY' > "$O/pack-checks.txt" 2>&1
import json, sys
o = sys.argv[1]
m = json.load(open(f"{o}/metrics-boot.json")); v = json.load(open(f"{o}/models.json"))
print("metrics model_pack:", json.dumps(m.get("model_pack")))
print("models:", [(e["id"], json.dumps((e.get("metadata") or {}).get("model_pack"))) for e in v["data"]][:2], "entries", len(v["data"]),
      "all carry model_pack:", all((e.get("metadata") or {}).get("model_pack") == m.get("model_pack") for e in v["data"]))
f = json.load(open(f"{o}/flags.json"))["flags"]
print("flags:", {k: f.get(k) for k in ("WW_DRAFTER", "WW_SPEC_K", "WW_SPEC_K_SOLO", "WW_COLD_PLAN", "WW_CONFIDENCE_POLICY", "WW_PREFIX_TURN_STEPS")})
PY
log "pack checks: $(tr '\n' '|' < "$O/pack-checks.txt" | cut -c1-1200)"
log "start conformance"
(cd "$ROOT" && timeout 600 uv run -q --no-project --with openai --with anthropic python tools/api_conformance.py --base "$B") > "$O/conformance.txt" 2>&1
log "conformance rc=$?: $(tail -3 "$O/conformance.txt" | tr '\n' '|' | cut -c1-400)"
timeout 900 python3 -I "$S/grounding_live.py" "$B" "$O/grounding.json" > "$O/grounding.txt" 2>&1
log "grounding rc=$?: $(tail -1 "$O/grounding.txt")"
for t in P1-cold P2-repeat; do
    timeout 900 python3 -I "$S/prefix_check.py" "$B" "$t" "$O/prefix.jsonl" > /dev/null 2> "$O/prefix-$t.err"; log "prefix $t rc=$?: $(tail -1 "$O/prefix.jsonl")"
done
metrics > "$O/metrics-before-down.json"
docker logs -t white-whale > "$O/boot-A-full.log" 2>&1
td=$(date +%s); python3 tools/ww down > "$O/down-A.txt" 2>&1; log "ww down rc=$? in $(( $(date +%s) - td )) s"
log "tier after A: $(find "$P" -maxdepth 1 -name '*.kv' | wc -l) kv files, $(du -sh "$P" | cut -f1)"
up A2 || exit 3
timeout 900 python3 -I "$S/prefix_check.py" "$B" P3-after-restart "$O/prefix.jsonl" > /dev/null 2> "$O/prefix-P3.err"; log "prefix P3 rc=$?: $(tail -1 "$O/prefix.jsonl")"
metrics > "$O/metrics-A2.json"
docker logs -t white-whale > "$O/boot-A2-full.log" 2>&1
grep -h -E 'prefix tier=' "$O/boot-A-full.log" "$O/boot-A2-full.log" | cut -c1-220 > "$O/prefix-lines.txt"
python3 -I - "$O/prefix.jsonl" <<'PY' >> "$O/pack-checks.txt" 2>&1
import json, sys
r = [json.loads(x) for x in open(sys.argv[1])]
p1 = r[0]
print("prefix gate:", "PASS" if p1["cached_tokens"] in (0, None) and all(x["sha256"] == p1["sha256"] for x in r)
      and all((x["cached_tokens"] or 0) > 0.8 * x["prompt_tokens"] for x in r[1:]) else "FAIL",
      [(x["label"], x["prompt_tokens"], x["cached_tokens"], x["wall_s"], x["sha256"][:12]) for x in r])
PY
log "$(tail -1 "$O/pack-checks.txt")"
td=$(date +%s); python3 tools/ww down > "$O/down-A2.txt" 2>&1; log "ww down (A2) rc=$? in $(( $(date +%s) - td )) s; Xid $(xid)"
docker run --rm -v "$O:/d" alpine rm -rf /d/prefix-scratch > /dev/null 2>&1 || rm -rf "$P"
log "boot A done"
