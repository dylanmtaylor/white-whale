#!/bin/bash
# Session AD step 6, gate 4 (resident-dispatch review): 10-minute C6 stress with evictions forced. Boot RS: white-whale:4c1fe9e,
# production.env + harness pins + WW_RESIDENT_DISPATCH=1 + WW_MOE_CACHE_GIB=70 (production 80; ~830 evictable slots
# instead of ~2,440 beside the 10,460 pinned), PRIME=none, held. Phases:
#   s1  C6 404k coding (long_decode, cold prefill of six 404k + 8 rounds), dispatch on
#   flip OFF at idle (WW_RESIDENT_DISPATCH=, idle-only), s2 six 100k essay contexts (SEED 7171) + 2 waves, dispatch off
#   flip ON at idle (reset to the boot value), s3 C6 404k coding again (restored prompts) + 8 rounds, dispatch on
# Pass: resident_dispatch_unserved_routes 0, promotions and miss_routes > 0, no "missing LRU slot" / Xid, expert_cache
# above_budget 0 and resident_experts <= capacity after every phase.
D=$1
. "$(dirname "$0")/common.sh"
O=$D/runs; mkdir -p "$O"
HIST=$ROOT/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
LD=(timeout 1200 uv run -q --with tokenizers==0.22.2 python "$ROOT/tools/long_decode.py" --histories "$HIST" --clients 6 --output 768 --base "$B")
rd() { metrics | python3 -I -c 'import json,sys; m=json.load(sys.stdin); d=m.get("decode_moe") or {}; e=m.get("expert_cache") or {}; print({k[18:] or "on": d.get(k) for k in d if k.startswith("resident_dispatch")}, {k: e.get(k) for k in ("misses","evictions","resident_experts","capacity","above_budget","capacity_free_mib")})'; }
wait_hold; xid_check "at hold start"
log "RS holding; flags: $(acurl -m 30 "$B/admin/flags" | tee "$O/flags-boot.json" | python3 -I -c 'import json,sys; f=json.load(sys.stdin)["flags"]; print({k: f.get(k) for k in ("WW_RESIDENT_DISPATCH","WW_MOE_CACHE_GIB","WW_DECODE_FUSE")})')"
log "RS boot: $(rd)"
run s1 "${LD[@]}" --rounds 8
log "RS after s1 (on): $(rd)"
flip_soft off "OFF:WW_RESIDENT_DISPATCH=" || release "flip off failed" 8
run s2 env -u SHELLOPTS SERVER=external WORDS=32000 WAVES=2 SEED=7171 WW_BENCH_OUT="$O/essays" WW_SESSION_DIR="$O/essays" timeout 590 bash "$ROOT/benchmarks/harness/long_ctx.sh" RS-s2
log "RS after s2 (off): $(rd)"
flip_soft on C || release "flip on failed" 8
run s3 "${LD[@]}" --rounds 8
log "RS after s3 (on): $(rd)"
metrics > "$O/metrics-end.json"
docker logs white-whale-bench 2>&1 | grep -n -i -E 'missing LRU slot|unserved|panic|fatal|illegal|CUDA error|Warp MMU|timeout|engine down|disabled for' | head -40 > "$O/fatal-grep.txt"
log "RS fatal-grep lines: $(wc -l < "$O/fatal-grep.txt") ($(head -3 "$O/fatal-grep.txt" | cut -c1-200 | tr '\n' '|')); xid=$(xid)"
docker logs white-whale-bench 2>&1 | gzip > "$O/server.log.gz"
touch "$O/ALL-DONE"
release "all runs done" 0
