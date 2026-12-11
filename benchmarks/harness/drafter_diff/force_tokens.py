# SPDX-License-Identifier: MIT
"""Teacher forcing for the vLLM reference (drafter-diff probe, plans/drafter-diff-probe.md).

A Model Runner V2 logits processor (vLLM nightly-5555a2d8, `vllm/v1/worker/gpu/sample/logits_processor/interface.py`)
that makes the target emit a given token sequence: every logits row of a forced request whose predicted output index
k has a forced id gets -inf everywhere except that id (0). At temperature 0 the rejection sampler then accepts a draft
iff it equals the forced token, so vLLM's `vllm:spec_decode_*` counters measure the DSpark drafter's acceptance on the
forced text: the same quantity White Whale's `draft-confidence` trace records on its own greedy text.

Loaded with `--logits-processors force_tokens:ForceTokens` and this directory on PYTHONPATH (a scratch compose
override; the recipe is never modified). Per request: `vllm_xargs: {"force_ids": "<id>,<id>,..."}`, the output ids
from index 0; a negative id leaves that index unforced (index 0 is unknown from White Whale's trace: the prompt's
sampled token, not in any round's `committed` list). Requests without `force_ids` are untouched.

Untested on a GPU when written (CPU-only session): the probe's first request is the dry run (plan, step V0).
"""
from __future__ import annotations

import torch

from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsProcessor

MAX_FORCED = 16384


def _parse(sampling_params) -> list[int] | None:
    raw = (getattr(sampling_params, "extra_args", None) or {}).get("force_ids")
    if raw is None:
        return None
    if isinstance(raw, str):
        ids = [int(x) for x in raw.split(",") if x.strip()]
    else:
        ids = [int(x) for x in raw]
    if len(ids) > MAX_FORCED:
        raise ValueError(f"force_ids: {len(ids)} ids, at most {MAX_FORCED}")
    return ids


class ForceTokens(LogitsProcessor):
    def __init__(self, vllm_config, req_states):
        self.device = req_states.device
        n = req_states.max_num_reqs
        self.table = torch.full((n, MAX_FORCED), -1, dtype=torch.int64, device=self.device)
        self.lens = torch.zeros(n, dtype=torch.int64, device=self.device)
        self.prompt_len = req_states.prompt_len
        self.pending: dict[int, list[int]] = {}

    @classmethod
    def validate_params(cls, sampling_params) -> None:
        _parse(sampling_params)

    def add_request(self, req_idx: int, sampling_params) -> bool:
        ids = _parse(sampling_params) or []
        self.pending[req_idx] = ids  # an empty list also clears a recycled slot
        return bool(ids)

    def apply_staged_writes(self) -> None:
        for idx, ids in self.pending.items():
            self.table[idx].fill_(-1)
            if ids:
                self.table[idx, : len(ids)] = torch.tensor(ids, dtype=torch.int64, device=self.device)
            self.lens[idx] = len(ids)
        self.pending.clear()

    def apply(self, logits: torch.Tensor, ctx) -> torch.Tensor:
        slot = ctx.expanded_idx_mapping.to(torch.int64)
        valid = slot >= 0
        s = slot.clamp(min=0)
        prompt_len = getattr(self.prompt_len, "gpu", self.prompt_len)
        # A row at input position p predicts output index p + 1 - prompt_len.
        k = ctx.pos.to(torch.int64) + 1 - prompt_len[s].to(torch.int64)
        ok = valid & (k >= 0) & (k < self.lens[s])
        tok = self.table[s, k.clamp(0, MAX_FORCED - 1)]
        ok &= tok >= 0
        col = tok.clamp(min=0).unsqueeze(1)
        keep = logits.gather(1, col)
        logits.masked_fill_(ok.unsqueeze(1), float("-inf"))
        logits.scatter_(1, col, torch.where(ok.unsqueeze(1), torch.zeros_like(keep), keep))
        return logits
