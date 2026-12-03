"""Evaluation-only expert restriction: route each MoE layer over a fixed subset of experts.

Set ``OLMOE3_EXPERT_KEEP`` to a JSON file before vLLM builds the model::

    {"n_routed_experts": 256, "layers": {"1": [3, 17, ...], "2": [...], ...}}

Every MoE layer must be listed. Dropped experts are masked after the router softmax and
before top-k, so the full-model denominator is kept and the router's own weight
normalization applies to the surviving top-k, as in the HF modularity eval. With L1
normalization this equals a softmax over the kept experts only. Unset, routing is unchanged.
"""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path

import torch

KEEP_ENV = "OLMOE3_EXPERT_KEEP"


@functools.lru_cache(maxsize=4)
def _read_keep_file(path: str) -> dict:
    data = json.loads(Path(path).read_text())
    if not isinstance(data.get("layers"), dict) or "n_routed_experts" not in data:
        raise ValueError(f"{path}: expected {{'n_routed_experts': N, 'layers': {{idx: [ids]}}}}")
    return data


def load_keep_mask(layer_idx: int, num_experts: int, top_k: int) -> torch.Tensor | None:
    """Boolean mask over this layer's routed experts, or None when no keep file is set."""
    path = os.environ.get(KEEP_ENV)
    if not path:
        return None
    data = _read_keep_file(path)
    if int(data["n_routed_experts"]) != num_experts:
        raise ValueError(
            f"{path}: keep sets are for {data['n_routed_experts']} experts, model has {num_experts}"
        )
    ids = data["layers"].get(str(layer_idx))
    if ids is None:
        raise ValueError(f"{path}: no keep set for MoE layer {layer_idx}")
    if len(set(ids)) != len(ids) or any(not 0 <= int(i) < num_experts for i in ids):
        raise ValueError(f"{path}: layer {layer_idx} keep set has duplicate or out-of-range ids")
    if len(ids) < top_k:
        raise ValueError(
            f"{path}: layer {layer_idx} keeps {len(ids)} experts, fewer than top-k {top_k}"
        )
    mask = torch.zeros(num_experts, dtype=torch.bool)
    mask[torch.tensor([int(i) for i in ids], dtype=torch.long)] = True
    return mask
