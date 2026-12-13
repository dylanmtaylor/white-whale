#!/bin/bash
# Session AB, boot S (held): forward-progress stress, plan decode-fuse.md step 1b. Boot with
# WW_DECODE_FUSE=prep,hop,entry (harness pins: turn steps 0), cold six 404k prime + coding prime, harness arms F1 F2
# (phase c6, hashes vs A1). Here:
# 1. ~10 min of C6 decode, fused, bracketed: F (20 rounds) / X control (fusion off, 12 rounds) / F (20 rounds);
#    /metrics sampled every 2 s (step_time ring p50 / p95 / max of the last 256 steps, hop_fusion_* counters).
# 2. G-0 planning greedy with fusion off (harness pins: digest 2bb91304ddcd = bd69ad3e1899 / f2c88bd52bba /
#    2c10e19dcca4 / 276dd8351570).
# Stops (RELEASE) on a new Xid, a dead container, a failed flip or run.
D=$1; O=$D/runs; mkdir -p "$O"
. "$(dirname "$0")/common.sh"
HIST=$ROOT/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
LD=(timeout 1800 uv run -q --with tokenizers==0.22.2 python "$ROOT/tools/long_decode.py" --histories "$HIST" --clients 6 --output 768 --base "$B")
APP=(timeout 900 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
FUSE=WW_DECODE_FUSE=prep,hop,entry
sflip() {
    python3 -I "$ROOT/benchmarks/harness/warm_bracket.py" flip --base "$B" "$2" > "$O/flip-$1.json" 2>&1 || release "flip $1 failed: $(tail -2 "$O/flip-$1.json")" 8
    curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-$1.json"
    log "flip $1: $(python3 -I -c 'import json,sys; f=json.load(open(sys.argv[1]))["flags"]; print({k: f.get(k) for k in ("WW_DECODE_FUSE","WW_PDL","WW_PREFIX_TURN_STEPS","WW_HOP_FUSION")})' "$O/flags-$1.json" 2>&1)"
}
sampler() {  # sampler TAG: background /metrics sampler, pid in SPID
    python3 -I - "$B" "$O/samples-$1.jsonl" <<'PY' &
import json, os, sys, time, urllib.request
sys.path.insert(0, "/home/theo/llm/white-whale/tools"); import ww_env
b, out = sys.argv[1].rstrip("/"), sys.argv[2]
h = ww_env.auth_headers(os.environ["API_KEY"])
with open(out, "a") as f:
    while True:
        try:
            m = json.load(urllib.request.urlopen(urllib.request.Request(b + "/metrics", headers=h), timeout=10))
            st = m.get("step_time_ms") or {}
            f.write(json.dumps(dict(t=time.time(), active=m.get("active"), st={k: st.get(k) for k in ("steps_in_window", "p50", "p95", "max", "mean")},
                    hist=(st.get("histogram") or {}).get("counts"),
                    hop={k: v for k, v in m.items() if k.startswith("hop_fusion_") and isinstance(v, (int, float))},
                    fuse={k: v for k, v in m.items() if k.startswith("decode_fuse_")})) + "\n"); f.flush()
        except Exception as e:  # noqa: BLE001
            f.write(json.dumps(dict(t=time.time(), error=str(e))) + "\n"); f.flush()
        time.sleep(2)
PY
    SPID=$!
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
last = s[-1] if s else {}
d = lambda k: (b.get(k) or 0) - (a.get(k) or 0)
print("summary", {k: last.get(k) for k in ("aggregate_decode_tok_s", "mean_decode_tok_s", "errors") if k in last},
      "hashes", sorted({str(x.get("hashes") or x.get("hash"))[:60] for x in s if x.get("hashes") or x.get("hash")})[:3],
      "timeouts", d("hop_fusion_timeouts"), "violations", d("hop_fusion_order_violations"),
      "fuse", {k: d(k) for k in ("decode_fuse_steps", "decode_fuse_prep_launches", "decode_fuse_hop_launches", "decode_fuse_entry_launches",
                                 "decode_fuse_declined_capture", "decode_fuse_declined_grid", "decode_fuse_declined_path")})
PY
}
wait_hold; xid_check "at hold start"
log "holding; /home free $(df -h --output=avail /home | tail -1)"
metrics > "$O/metrics-hold-start.json"
curl -s -m 30 "${H[@]}" "$B/admin/flags" > "$O/flags-boot.json"
log "at hold start: $(python3 -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print({k: v for k, v in m.items() if k.startswith(("hop_fusion_timeouts","hop_fusion_order","decode_fuse_"))})' "$O/metrics-hold-start.json")"
i=0
for arm in F X F; do
    tag="c6-$i-$arm"; i=$((i + 1))
    if [ $arm = F ]; then sflip "$tag" "F:$FUSE"; rounds=20; else sflip "$tag" "X:WW_DECODE_FUSE="; rounds=12; fi
    sampler "$tag"
    run "$tag" "${LD[@]}" --rounds $rounds
    kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null
    log "$tag $(summ "$tag")"
done
sflip g0 "X:WW_DECODE_FUSE="
for h in g1:plan-configurator-state,plan-fastapi-review g2:plan-rust-async,plan-dashboard-spec; do
    n=${h%%:*}; t=${h#*:}
    run "g0-$n" "${APP[@]}" --tasks "$t" --history 40000 --transcripts "$O/transcripts-g0-$n"
    log "g0-$n $(tail -1 "$O/g0-$n.jsonl" | python3 -I -c 'import json,sys; s=json.load(sys.stdin); print(s.get("decode_tok_s"), {k: v[:12] for k, v in (s.get("hashes") or {}).items()})')"
done
metrics > "$O/metrics-end.json"
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout|order violation|disabled for' | head -40 > "$O/fatal-grep.txt"
log "fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
log "at end: $(python3 -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print({k: v for k, v in m.items() if k.startswith(("hop_fusion_timeouts","hop_fusion_order","decode_fuse_"))})' "$O/metrics-end.json")"
touch "$O/ALL-DONE"
release "all runs done" 0
