#!/bin/bash
# Session W, boot H (held, production settings + WW_PREFIX_TURN_STEPS=1 + WW_PREFIX_PENDING_PIN=0 + WW_PREFIX_EVICT=oldest).
# The harness arms (C A E C; phases c1, plan1) ran first: G-0 prime / coding (A1_TURN1) / C1, and plan section 1 (flips).
# 1. G-0 planning greedy (4 tasks, digest c72046787758 = d270793ab7a6 / 0599cd31d267 / 458c6f3c5ae2 / ff26ebf2dfeb).
# 2. B1: salted six-edit cold fan-outs (edit_salted.py), arms L1 S1 S2 L2 (L = WW_PREFIX_SHARE_EXTENT=chunk, the boot
#    value; S = step), one fresh preamble per arm; then the 404k shared fan-out on S (seed 20261211) and L (20261214).
D=$1; O=$D/runs; mkdir -p "$O"
. "$(dirname "$0")/common.sh"
APP=(timeout 590 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
wait_hold; xid_check "at hold start"
log "holding; /home free $(df -h --output=avail /home | tail -1)"
flip g0 C
for h in g1:plan-configurator-state,plan-fastapi-review g2:plan-rust-async,plan-dashboard-spec; do
    n=${h%%:*}; t=${h#*:}
    run "g0-$n" "${APP[@]}" --tasks "$t" --history 40000 --transcripts "$O/transcripts-g0-$n"
    log "g0-$n hashes $(tail -1 "$O/g0-$n.jsonl" | python3 -I -c 'import json,sys; s=json.load(sys.stdin); print({k: v[:12] for k, v in (s.get("hashes") or {}).items()})')"
done
declare -A PRE=([L1]="Here is a Python file:" [S1]="Below is a Python module:" [S2]="This is a Python module:" [L2]="Here is the Python module:")
for arm in L1 S1 S2 L2; do
    case $arm in L*) flip "b1-$arm" C ;; S*) flip "b1-$arm" "S:WW_PREFIX_SHARE_EXTENT=step" ;; esac
    run "b1-$arm" python3 -I "$S/edit_salted.py" --preamble "${PRE[$arm]}" --clients 6 --waves 1 --base "$B"
    log "b1-$arm slowest first $(python3 -I -c 'import json,sys; r=json.loads(open(sys.argv[1]).readline())["rows"]; print(round(max(x["first_s"] for x in r),3), sorted(x["content_sha256"][:8] for x in r))' "$O/b1-$arm.jsonl")"
done
cd "$ROOT/tools" || exit 9
flip b1-S404 "S:WW_PREFIX_SHARE_EXTENT=step"
run b1-S404 timeout 590 uv run -q --with tokenizers==0.22.2 python six_streams.py --shared --seed 20261211 --input 404000 --output 128 --base "$B"
flip b1-L404 C
run b1-L404 timeout 590 uv run -q --with tokenizers==0.22.2 python six_streams.py --shared --seed 20261214 --input 404000 --output 128 --base "$B"
flip end C
docker logs white-whale-bench 2>&1 | grep -E 'prefix share|prefix tier=|prompt_order' > "$O/share-lines.txt"
docker logs white-whale-bench 2>&1 | grep -n -i -E 'panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout' | head -20 > "$O/fatal-grep.txt"
log "fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
touch "$O/ALL-DONE"
release "all runs done" 0
