#!/bin/bash
# Session AD step 6, gate 5: resident-dispatch held bracket (plans/resident-dispatch.md steps 2-4, adapted: production
# now carries WW_DECODE_FUSE=hop, so "dispatch + hop" is what a promotion would run). Boot RB: white-whale:4c1fe9e,
# production.env + harness pins, BOOT_ENV WW_PREFIX_TURN_STEPS=1, PRIME=cold, harness arms C A:WW_RESIDENT_DISPATCH=1 C
# with phases c6, c1, plan1 (G1 greedy identity and the C6 / C1 404k guards, warm instead of the plan's cold boot).
# Held, planning C1 T = 1, halves A + B per arm:
#   C  = production (hop on, dispatch off);  DH = WW_RESIDENT_DISPATCH=1 (with hop);  D = dispatch with hop off
#   seed 1000: W C DH D C;  seed 20261210: W C D DH C
# Miss-heavy (step 3), per seed: one coding task greedy (C), planning half A (C), the coding task again, half A (DH).
# Promotion bar (record only, no roll): DH -0.15 ms per step or better at both seeds against the seed's control average.
D=$1
. "$(dirname "$0")/common.sh"
O=$D/runs; mkdir -p "$O"
APP=(timeout 900 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
HALF_A=plan-configurator-state,plan-rust-async
HALF_B=plan-fastapi-review,plan-dashboard-spec
declare -A SPEC=([C]=C [W]=C [DH]='DH:WW_RESIDENT_DISPATCH=1' [D]='D:WW_RESIDENT_DISPATCH=1,WW_DECODE_FUSE=')
summ() { python3 -I "$S/summ.py" "$O" "$1"; }
rdl() { python3 -I -c 'import json,sys; a,b=(json.load(open(f)) for f in sys.argv[1:3]); d=lambda k: (b.get("decode_moe") or {}).get(k,0)-(a.get("decode_moe") or {}).get(k,0); st=b.get("batch_steps",0)-a.get("batch_steps",0); print("steps", st, {k[18:]: d(k) for k in (b.get("decode_moe") or {}) if k.startswith("resident_dispatch_")}, "layers/step", round(d("resident_dispatch_layers")/st, 2) if st else None)' "$O/metrics-$1-before.json" "$O/metrics-$1-after.json"; }
hashes() { tail -1 "$O/$1.jsonl" | python3 -I -c 'import json,sys; s=json.load(sys.stdin); print(" ".join(f"{k}={v[:12]}" for k, v in sorted((s.get("hashes") or {}).items())))'; }
same() { local ref; ref=$(hashes "$1"); shift; for t in "$@"; do [ "$(hashes "$t")" = "$ref" ] || { log "T1 IDENTITY MISMATCH $t: $(hashes "$t") vs $ref"; return 1; }; done; log "identity ok: $ref"; }
wait_hold; xid_check "at hold start"
log "RB holding; /home free $(df -h --output=avail /home | tail -1)"
acurl -m 30 "$B/admin/flags" > "$O/flags-boot.json"
for s in 1000 20261210; do
    [ $s = 1000 ] && order="W C DH D C" || order="W C D DH C"
    i=0; tags=()
    for arm in $order; do
        tag="s$s-$i-$arm"; tags+=("$tag"); i=$((i + 1))
        flip_soft "$tag" "${SPEC[$arm]}" || release "flip $tag" 8
        for h in A B; do
            [ $h = A ] && t=$HALF_A || t=$HALF_B
            run "t1-$h-$tag" "${APP[@]}" --tasks $t --temperature 1 --seed-base $s
            log "t1-$h-$tag $(summ "t1-$h-$tag") :: $(rdl "t1-$h-$tag")"
        done
    done
    for h in A B; do same $(printf "t1-$h-%s " "${tags[@]}") || release "s$s identity" 7; done
done
touch "$O/BRACKET-DONE"
[ -e "$S/RB.skip-miss" ] && { log "miss-heavy skipped"; } || for s in 1000 20261210; do
    [ $s = 1000 ] && order="C DH" || order="DH C"
    for arm in $order; do
        flip_soft "mh-$s-$arm-code" C || release "flip" 8
        run "mh-code-s$s-$arm" "${APP[@]}" --tasks fastapi-todo --history 40000
        flip_soft "mh-$s-$arm" "${SPEC[$arm]}" || release "flip" 8
        run "t1-A-mh$s-$arm" "${APP[@]}" --tasks $HALF_A --temperature 1 --seed-base $s
        log "t1-A-mh$s-$arm $(summ "t1-A-mh$s-$arm") :: $(rdl "t1-A-mh$s-$arm")"
    done
    same "t1-A-mh$s-C" "t1-A-mh$s-DH" || log "miss-heavy identity mismatch s$s"
done
flip_soft end C
metrics > "$O/metrics-end.json"
docker logs white-whale-bench 2>&1 | grep -n -i -E 'missing LRU slot|panic|fatal|illegal|CUDA error|terminating worker|Warp MMU|timeout|order violation|disabled for|engine down' | head -40 > "$O/fatal-grep.txt"
log "RB fatal-grep lines: $(wc -l < "$O/fatal-grep.txt"); xid=$(xid)"
docker logs white-whale-bench 2>&1 | gzip > "$O/server.log.gz"
touch "$O/ALL-DONE"
release "all runs done" 0
