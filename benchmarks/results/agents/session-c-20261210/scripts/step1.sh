#!/bin/bash
O=/tmp/sessd/step1; mkdir -p $O
restore() { echo "restore start $(date +%T)" >> $O/run.log; env -u SHELLOPTS model-cli switch white-whale > $O/restore.log 2>&1; echo "restore rc=$? $(date +%T) xid_after=$(journalctl -k --no-pager | grep -c Xid)" >> $O/run.log; touch $O/DONE; }
trap restore EXIT
echo "start $(date +%T) xid_before=$(journalctl -k --no-pager | grep -c Xid)" > $O/run.log
env -u SHELLOPTS model-cli stop >> $O/run.log 2>&1
for i in $(seq 1 60); do [ -z "$(nvidia-smi -i 1,2 --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 2; done
cd /tmp/ww-main-c
export WW_FLASHINFER_DIR=/tmp/flashinfer-946200de
env -u SHELLOPTS bash tools/test_gpu.sh spec_sampling_kernels -- --nocapture > $O/test.log 2>&1
echo "test rc=$? $(date +%T)" >> $O/run.log
