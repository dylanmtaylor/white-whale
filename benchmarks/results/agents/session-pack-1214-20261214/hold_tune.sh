#!/bin/bash
# Drafter tuning on a held engine (runtime arms; WW_SPEC_K / WW_SPEC_K_SOLO are boot-only, so narrower widths are
# emulated with a cap in the confidence policy, which truncates the drafted chain to at most that many positions;
# wider widths need a boot arm). Per arm: flip (C = reset to boot values), then planning C1 T = 1 halves A + B at seed
# 1000 and at seed 20261210, C1 404k (long_decode --clients 1 --rounds 2), C6 404k (--clients 6 --rounds 2).
# usage: hold_tune.sh DIR ARM...   (ARM = C or NAME:FLAG=VAL[,...] as warm_bracket.py flip)
D=$1; shift
. "$(dirname "$0")/common.sh"
O=$D/tune; mkdir -p "$O"
APP=(timeout 900 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
HIST=$ROOT/benchmarks/results/agents/vllm-gap-coding-20261205/histories.json
LD=(timeout 1200 uv run -q --with tokenizers==0.22.2 python "$ROOT/tools/long_decode.py" --histories "$HIST" --output 768 --base "$B")
HALF_A=plan-configurator-state,plan-rust-async
HALF_B=plan-fastapi-review,plan-dashboard-spec
summ() { python3 -I "$S/summ.py" "$O" "$1"; }
alive "tune start"; xid_check "tune start"
i=0
for arm in "$@"; do
    name=${arm%%:*}; [ "$arm" = C ] && name=C; tag="$i-$name"; i=$((i + 1))
    flip "$tag" "$arm"
    for s in 1000 20261210; do
        for h in A B; do
            [ $h = A ] && t=$HALF_A || t=$HALF_B
            run "$tag-t1-$h-s$s" "${APP[@]}" --tasks $t --temperature 1 --seed-base $s
            log "tune $tag-t1-$h-s$s $(summ "$tag-t1-$h-s$s")"
        done
    done
    run "$tag-c1" "${LD[@]}" --clients 1 --rounds 2
    log "tune $tag-c1 $(summ "$tag-c1")"
    run "$tag-c6" "${LD[@]}" --clients 6 --rounds 2
    log "tune $tag-c6 $(summ "$tag-c6")"
done
flip end C
touch "$O/TUNE-DONE"
