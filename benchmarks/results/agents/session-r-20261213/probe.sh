#!/bin/bash
# Session R PDL step 0: cuda_pdl_probe (four arms: non-blocking, legacy idle, legacy + busy blocking stream, legacy +
# interleaved blocking-stream kernel) from the /tmp/ww-pdl worktree (review/pdl-decode-rebased e89de801 + the
# blocking-stream arms, pdl-probe-blocking.patch). Needs the inference GPUs free (production / bench stopped).
S=/home/theo/llm/white-whale/benchmarks/results/agents/session-r-20261213
cd /tmp/ww-pdl || exit 2
x0=$(journalctl -k -b 2>/dev/null | grep -ci xid)
WW_FLASHINFER_DIR=$HOME/.cache/flashinfer-946200de-handoff timeout 580 env -u SHELLOPTS bash tools/test_gpu.sh cuda_pdl_probe -- --nocapture > "$S/pdl-probe.log" 2>&1
rc=$?; x1=$(journalctl -k -b 2>/dev/null | grep -ci xid)
echo "probe rc=$rc xid $x0 -> $x1" | tee -a "$S/pdl-probe.log"
