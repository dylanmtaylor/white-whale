#!/bin/bash
# Session F step 0 + A identity: production stopped (trap restores), GPU kernel test, then warm_bracket C C cold + needle, HOLD.
R=/home/theo/llm/white-whale/benchmarks/results/agents/session-f-20261210
O=$R/step0; mkdir -p $O
xid() { journalctl -k --no-pager | grep -c 'NVRM: Xid'; }
restore() { echo "restore start $(date +%T)" >> $O/run.log; env -u SHELLOPTS model-cli switch white-whale > $O/restore.log 2>&1; echo "restore rc=$? $(date +%T) xid_after=$(xid)" >> $O/run.log; touch $O/DONE; }
trap restore EXIT
echo "start $(date +%T) xid_before=$(xid) disk=$(df -h /home | awk 'NR==2{print $4}')" > $O/run.log
avail=$(df -BG /home | awk 'NR==2{gsub("G","",$4); print $4}'); [ "$avail" -ge 80 ] || { echo "ABORT disk ${avail}G" >> $O/run.log; exit 5; }
env -u SHELLOPTS model-cli stop >> $O/run.log 2>&1
for i in $(seq 1 60); do [ -z "$(nvidia-smi -i 1,2 --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 2; done
cd /tmp/ww-main-f
WW_FLASHINFER_DIR=/tmp/flashinfer-946200de env -u SHELLOPTS bash tools/test_gpu.sh spec_sampling_kernels -- --nocapture > $O/test-sampling.log 2>&1
echo "sampling test rc=$? $(date +%T) xid=$(xid)" >> $O/run.log
cd /home/theo/llm/white-whale
WW_IMAGE=white-whale:28ff1bc WW_BENCH_OUT=$R/wb1 PRIME=cold PHASES=c6,c1,25k,needle HOLD=1 STOP_PRODUCTION=0 NO_RESTORE=1 \
  env -u SHELLOPTS bash benchmarks/harness/warm_bracket.sh C C > $O/wb1.out 2>&1
echo "warm_bracket rc=$? $(date +%T) xid=$(xid)" >> $O/run.log
