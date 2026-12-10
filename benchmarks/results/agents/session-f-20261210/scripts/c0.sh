#!/bin/bash
# Session F C: production stopped (trap restores), interleave GPU identity test, then warm_bracket C (cold prime, c1) HOLD on the ilv image.
R=/home/theo/llm/white-whale/benchmarks/results/agents/session-f-20261210
O=$R/ilv; mkdir -p $O
xid() { journalctl -k --no-pager | grep -c 'NVRM: Xid'; }
restore() { rm -rf $R/wb2/prefix-scratch; echo "restore start $(date +%T)" >> $O/run.log; env -u SHELLOPTS model-cli switch white-whale > $O/restore.log 2>&1; echo "restore rc=$? $(date +%T) xid_after=$(xid) disk=$(df -h /home | awk 'NR==2{print $4}')" >> $O/run.log; touch $O/DONE; }
trap restore EXIT
echo "start $(date +%T) xid_before=$(xid) disk=$(df -h /home | awk 'NR==2{print $4}')" > $O/run.log
avail=$(df -BG /home | awk 'NR==2{gsub("G","",$4); print $4}'); [ "$avail" -ge 80 ] || { echo "ABORT disk ${avail}G" >> $O/run.log; exit 5; }
env -u SHELLOPTS model-cli stop >> $O/run.log 2>&1
for i in $(seq 1 60); do [ -z "$(nvidia-smi -i 1,2 --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 2; done
cd /tmp/ww-ilv-f
(set -a; . /tmp/ww-ilv-f/benchmarks/harness/production.env; set +a; unset WW_PREFIX_DIR WW_SWAP_DIR; export WW_COLD_PLAN=/home/theo/llm/white-whale/plans/cold-local.json; WW_FLASHINFER_DIR=/tmp/flashinfer-946200de env -u SHELLOPTS bash tools/test_gpu_noprefix.sh cuda_prefill_interleave_matches -- --nocapture) > $O/test-interleave.log 2>&1
echo "interleave test rc=$? $(date +%T) xid=$(xid)" >> $O/run.log
grep -q "test result: ok. 1 passed" $O/test-interleave.log || { echo "TEST FAILED: no bracket" >> $O/run.log; exit 3; }
cd /home/theo/llm/white-whale
WW_IMAGE=white-whale:ilv-916c417 WT=/tmp/ww-ilv-f WW_BENCH_OUT=$R/wb2 PRIME=cold PHASES=c1 HOLD=1 STOP_PRODUCTION=0 NO_RESTORE=1 \
  env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C > $O/wb2.out 2>&1
echo "warm_bracket rc=$? $(date +%T) xid=$(xid)" >> $O/run.log
