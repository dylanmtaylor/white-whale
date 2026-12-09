#!/usr/bin/env python3
"""usage: nsys_path_families.py <idle-ledger.json> ...

Groups the critical path's kernel time (`critical_path.kernels_by_phase_name` written by
`nsys_idle_ledger.py --json`) into the kernel families of docs/notes/kernel-roofline-r73-2026-12-07.md:
flag waits and SM push wires (cross-device hops executed as kernels), the expert pass and its
epilogues, owner dense projections, indexer score / top-k selection, attention core, q/kv prep,
router, shared expert, route_topk, expand_prepare, small FP32 dots, and the head/drafter tail.
`WW_EXPAND_PREPARE_V2=1` kernels (`expand_prepare_v2`, the residual `prepare_v2`) count in the
same families as their v1 kernels, and the `WW_QKV_PREP_FUSE=1` kernels (`normalize_rows_v2`,
`qkv_prep`, `window_out_rot`) count in q/kv prep. `WW_EXPERT_EPILOGUE_FUSE=1` kernels: the fused projections
(`project_gate_up_fused`, `project_down_fused`, which also run the split-K epilogues) count in the expert `project`
family and `finish_gather` in the epilogues; compare project + epilogues together against an unfused run.
`WW_DRAFT_EXPERT_GROUP=1`'s `rotate_input_staged` and fused projections count in the drafter expert family.
Prints ms per step per family; the families sum to the ledger's "kernels on the path".
"""
import json,sys,collections
F=[("flag wait (hop_poll)",lambda p,n:n=="hop_poll_kernel"),
("SM push wire (hop_push)",lambda p,n:n in("hop_push_kernel","hop_signal_kernel")),
("expert pass project (target)",lambda p,n:n in("project","project_gate_up_fused","project_down_fused") and "res_" in p),
("expert pass epilogues (rotate/prepare_down/build/scatter/finish)",lambda p,n:"res_" in p and n in("prepare_down","rotate_output","rotate_input","build_decode_descriptors_fast","scatter_peer","finish","finish_gather","fetch_split_view","slot_table_set","slot_table_set_many")),
("attn dense mx_project (+mx_sum/prepare)",lambda p,n:p in("owner attn","peer attn","owner expand","peer expand") and n in("mx_project","mx_sum","prepare","prepare_v2")),
("indexer score (score_mma_*)",lambda p,n:n.startswith("score_mma") or n in("score_batched_mqa","score_fp8_rows","score_bf16_rows_fallback")),
("indexer top-k select",lambda p,n:n in("sample_threshold","finish_compact_top","DeviceTopKKernel","DeviceTopKHistogramKernel","DeviceTopKLastFilterKernel","chronological_ids","merge_thresholds","collect_above_threshold","index_ids","materialize_rescue_ranks","select_tile","rank_blocks","rank_positions","index_bounds","pool_pair_rows","prepare_index_fp8",
 # WW_INDEX_SELECT_BATCH / _RADIX (docs/notes/index-select-batch-2026-12-07.md)
 "ib_index_ids","ib_sample","ib_merge","ib_collect","ib_finish","ib_rescue","ib_chrono","ib_hist","ib_rcollect","ib_rfinish")),
("attention core (fast_keys/qk/softmax/pv)",lambda p,n:n.startswith("fast_") or n=="flash_compressed_pages" or n.startswith("sparse_mla")),
("q/kv prep (normalize/transform/interleave/window/compressor)",lambda p,n:n in("normalize_rows","transform_heads","hop_interleave_split","window_rows","pack_compressor","interleave","store",
 # WW_QKV_PREP_FUSE (docs/notes/qkv-prep-fuse-2026-12-07.md)
 "normalize_rows_v2","qkv_prep","window_out_rot")  and p!="tail"),
("router stable_dot (moe_entry)",lambda p,n:p=="owner moe_entry" and n=="stable_dot"),
("shared expert (mx_project+sum+prepare+swiglu)",lambda p,n:p=="owner moe_entry" and n in("mx_project","mx_sum","prepare","prepare_v2","shared_swiglu")),
("route_topk",lambda p,n:n=="route_topk_kernel"),
("expand_prepare",lambda p,n:n in("expand_prepare","expand_prepare_v2")),
("HC/residual dots + mix (stable_dot/apply/hc_proj/mix_update)",lambda p,n:p!="tail" and n in("stable_dot","apply","hc_proj_parts","hc_proj_sum","mix_update","expand","prepare_hc")),
("tail: head+drafter mx_project",lambda p,n:p.endswith("tail") and n=="mx_project"),
("tail: drafter experts (project+epilogues)",lambda p,n:p.endswith("tail") and n in("project","prepare_down","rotate_output","rotate_input","finish","shared_swiglu","write_descriptors","rotate_input_staged","project_gate_up_fused","project_down_fused")),
("tail: drafter attend",lambda p,n:p.endswith("tail") and n=="attend"),
("tail: markov/sampling",lambda p,n:p.endswith("tail") and n in("markov_parts","finish_parts","score_parts","confidence","finish_split","score_rows")),
("tail: other",lambda p,n:p.endswith("tail")),
]
for f in sys.argv[1:]:
    d=json.load(open(f));k=d['critical_path']['kernels_by_phase_name']
    g=collections.OrderedDict((name,0.0) for name,_ in F); g["other"]=0.0; other=collections.Counter()
    for key,v in k.items():
        p,n=[s.strip() for s in key.split("|")]
        for name,fn in F:
            if fn(p,n): g[name]+=v; break
        else: g["other"]+=v; other[key]+=v
    print("==",f, "sum",round(sum(k.values()),2))
    for name,v in g.items(): print(f"  {v:6.2f}  {name}")
    print("  other:",[(a,round(b,3)) for a,b in other.most_common(12)])
