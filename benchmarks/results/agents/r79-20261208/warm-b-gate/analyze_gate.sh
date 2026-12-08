#!/bin/bash
# analyze_gate.sh <label>...: export each light capture (/tmp/warm-b-gate/nsys/<label>-{c6,c1}.nsys-rep) to sqlite, run
# nsys_idle_ledger.py --layers --pairs --json -> nsys_path_families.py, and nsys_phase_shapes.py for the lever kernels.
# Text outputs go to the results dir; sqlite/json stay in /tmp/warm-b-gate/nsys.
O=/tmp/ds4-r79/benchmarks/results/agents/warm-b-gate
A=/tmp/ds4-r79/benchmarks/harness/analysis
NS=/opt/nvidia/nsight-systems/2026.5.2/bin/nsys
K=fast_qk_g3,fast_pv_g3,score_mma_rows,expand_prepare,expand_prepare_v2,prepare,prepare_v2,stable_dot,route_topk_kernel,fast_keys_g,fast_qk_g,fast_softmax_g,fast_pv_g,fast_keys_g2,fast_qk_g2,fast_pv_g2,project,mx_project,normalize_rows,normalize_rows_v2,transform_heads,window_rows,qkv_prep,window_out_rot,sample_threshold,finish_compact_top,merge_thresholds,collect_above_threshold,chronological_ids,ib_index_ids,ib_sample,ib_merge,ib_collect,ib_finish,ib_rescue,ib_chrono,ib_hist,ib_rcollect,ib_rfinish,score_rows,finish_split,score_parts
for l in "$@"; do for p in c6 c1; do
  r=/tmp/warm-b-gate/nsys/$l-$p.nsys-rep; s=/tmp/warm-b-gate/nsys/$l-$p.sqlite
  [ -e $r ] || { echo "$l-$p: no capture" > $O/$l-$p.gate.txt; continue; }
  [ -e $s ] || $NS export --type sqlite -o $s $r > /dev/null 2>&1
  python3 -I $A/nsys_idle_ledger.py $s --layers --pairs --json /tmp/warm-b-gate/nsys/$l-$p.ledger.json > $O/$l-$p.ledger.txt 2>&1
  { echo "== path families $l-$p"; python3 -I $A/nsys_path_families.py /tmp/warm-b-gate/nsys/$l-$p.ledger.json 2>&1
    echo "== phase shapes $l-$p"; python3 -I $A/nsys_phase_shapes.py $s $K 2>&1; } > $O/$l-$p.gate.txt
done; done
