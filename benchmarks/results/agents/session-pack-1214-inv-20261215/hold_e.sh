#!/bin/bash
# End-to-end batch-vs-solo boots (production settings + harness pins, WW_PREFIX_TURN_STEPS=0, PRIME=none).
# usage: hold_e.sh DIR NAME MODE: MODE c3 = batch_solo.py, then planning C3 fresh (--clients 3); MODE solo = solo
# clients 1 and 2 of the planning set (fresh on this boot), then batch_solo.py again.
D=$1; NAME=$2; MODE=$3
. "$(dirname "$0")/common.sh"
O=$D/runs; mkdir -p "$O"
APPG=(timeout 3000 python3 -I "$ROOT/tools/app_build.py" --base "$B" --log-cmd "docker logs -t --since {since} white-whale-bench")
summ() { python3 -I "$S/summ.py" "$O" "$1"; }
hashes() { python3 -I -c 'import json,sys
rows=[json.loads(x) for x in open(sys.argv[1]) if x.strip().startswith("{")]
last=[x for x in rows if x.get("summary")][-1]
print(last.get("sha256","")[:12], "clients", json.dumps({str(k): {t: h[:12] for t, h in sorted(v.items())} for k, v in (last.get("client_hashes") or {}).items()}) if last.get("client_hashes") else "", "hashes", {k: v[:12] for k, v in sorted((last.get("hashes") or {}).items())})' "$O/$1.jsonl"; }
wait_hold; xid_check "at hold start"
log "$NAME holding ($MODE)"
acurl -m 30 "$B/admin/flags" > "$O/flags-boot.json"
if [ "$MODE" = c3 ]; then
    run bs "python3" -I "$S/batch_solo.py" "$B" "$O/batch_solo.json"
    log "$NAME batch_solo: $(tr '\n' ' ' < "$O/bs.jsonl")"
    run c3 "${APPG[@]}" --tasks planning --clients 3 --transcripts "$O/transcripts-c3"
    log "$NAME planning C3 fresh: $(hashes c3)"
else
    for k in 1 2; do
        run "solo$k" "${APPG[@]}" --tasks planning --solo-client $k --transcripts "$O/transcripts-solo$k"
        log "$NAME planning solo client $k: $(hashes "solo$k")"
    done
    run bs "python3" -I "$S/batch_solo.py" "$B" "$O/batch_solo.json"
    log "$NAME batch_solo: $(tr '\n' ' ' < "$O/bs.jsonl")"
fi
metrics > "$O/metrics-end.json"
docker logs -t white-whale-bench 2>&1 | gzip > "$O/server.log.gz"
touch "$O/ALL-DONE"
release "all runs done" 0
