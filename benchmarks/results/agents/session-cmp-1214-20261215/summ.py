#!/usr/bin/env python3
"""usage: summ.py <runs dir> <tag>: one-line summary of a held run (session AC): tok/s, batch steps, hashes, and the
/metrics deltas the plans read (expert_cache misses per batch step, decode_moe fetch_split_layers per step,
spec_sampling steps / proposed / accepted). Session cmp-1214 adds the drafter slot uploads by source
(decode_moe draft_uploads_pinned / draft_uploads_pageable) and their rate per batch step."""
import json, sys
o, t = sys.argv[1], sys.argv[2]
try:
    s = [json.loads(x) for x in open(f"{o}/{t}.jsonl") if x.strip().startswith("{")]
    a, b = (json.load(open(f"{o}/metrics-{t}-{w}.json")) for w in ("before", "after"))
except Exception as e:  # noqa: BLE001
    print("summary error", e); sys.exit()
last = ([x for x in s if x.get("summary")] or s or [{}])[-1]
d = lambda k, sub=None: ((b.get(sub) or {}) if sub else b).get(k, 0) - ((a.get(sub) or {}) if sub else a).get(k, 0)
steps = d("batch_steps")
miss = d("misses", "expert_cache")
fsl = d("fetch_split_layers", "decode_moe")
dpin = d("draft_uploads_pinned", "decode_moe")
dpag = d("draft_uploads_pageable", "decode_moe")
print("tok/s", last.get("decode_tok_s") or last.get("aggregate_decode_tok_s") or last.get("median_decode_tok_s"),
      "app_steps", last.get("batch_steps"), "metric_steps", steps,
      "hashes", {k: x[:12] for k, x in (last.get("hashes") or {}).items()},
      "misses", miss, "misses/step", round(miss / steps, 3) if steps else None,
      "fetch_split/step", round(fsl / steps, 3) if steps else None,
      "draft_up pinned/pageable", dpin, dpag,
      "draft_pageable/step", round(dpag / steps, 4) if steps else None,
      "draft_all/step", round((dpin + dpag) / steps, 4) if steps else None,
      "spec", {k: d(k, "spec_sampling") for k in ("steps", "proposed", "accepted")},
      "cap_free_mib", (b.get("expert_cache") or {}).get("capacity_free_mib"),
      "resident", (b.get("expert_cache") or {}).get("resident_experts"), "capacity", (b.get("expert_cache") or {}).get("capacity"))
