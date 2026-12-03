"""FP32 routing shared by the native and grouped expert paths."""

import torch


def route_experts(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    *,
    config,
    keep: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match the exported HF router, including Lp normalization and scaling.

    ``keep`` (a boolean mask over experts) restricts top-k to the kept experts; see
    ``expert_keep``.
    """
    del hidden_states, renormalize
    if config.gating_function == "softmax":
        scores = gating_output.softmax(dim=-1)
    elif config.gating_function == "sigmoid":
        scores = gating_output.sigmoid() + 1e-7
    else:
        raise ValueError(f"Unsupported gating function: {config.gating_function}")
    if keep is not None:
        scores = scores.masked_fill(~keep.to(scores.device), float("-inf"))
    weights, indices = torch.topk(scores, topk, dim=-1)
    if config.normalize_expert_weights is not None:
        weights = weights / torch.linalg.vector_norm(
            weights,
            ord=config.normalize_expert_weights,
            dim=-1,
            keepdim=True,
        )
    if config.restore_weight_scale:
        weights = weights * topk
    if (
        config.original_num_experts_per_tok is not None
        and topk != config.original_num_experts_per_tok
    ):
        weights = weights * (config.original_num_experts_per_tok / topk) ** 0.5
    return weights, indices
