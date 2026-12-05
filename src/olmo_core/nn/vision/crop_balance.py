"""
Share the vision encoder's work evenly among data-parallel ranks.

The image crops of a packed multimodal batch are unevenly spread: one rank's micro-batch can hold
hundreds of crops while another's is text only. When the language model keeps its ranks in step
(an MoE router all-reduces its load-balancing statistics in every routed layer), every rank then
waits for the one with the most crops. The encoder treats every crop independently, so
:func:`balanced_encode` sends the crops around for each rank to encode an equal share and returns
the features, and in the backward pass their gradients, to the ranks the crops came from. The
features and the encoder's gradients summed over ranks are those of unbalanced encoding up to
floating-point rounding.
"""

import os
from typing import Callable, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from olmo_core.distributed.utils import OLMO_LOCAL_WORLD_SIZE_ENV_VAR

__all__ = ["plan_crop_balance", "balanced_encode"]


def _match_transfers(
    send: List[List[int]],
    surplus: List[int],
    deficit: List[int],
    ranks: Sequence[int],
) -> None:
    """Greedily route surplus crops to deficit ranks within ``ranks``."""
    srcs = [r for r in ranks if surplus[r] > 0]
    dsts = [r for r in ranks if deficit[r] > 0]
    si = di = 0
    while si < len(srcs) and di < len(dsts):
        src, dst = srcs[si], dsts[di]
        take = min(surplus[src], deficit[dst])
        send[src][dst] += take
        surplus[src] -= take
        deficit[dst] -= take
        if surplus[src] == 0:
            si += 1
        if deficit[dst] == 0:
            di += 1


def plan_crop_balance(
    counts: Sequence[int],
    world_size: int,
    *,
    local_world_size: Optional[int] = None,
) -> List[List[int]]:
    """
    Balance all ranks' crops into ``world_size`` shares differing by at most one crop while
    keeping as many crops local as possible and preferring intra-node transfers over inter-node
    ones.

    Each rank first retains ``min(counts[r], share[r])`` of its own crops locally; remaining
    surpluses are matched to deficits within each ``local_world_size`` node group before routing
    any leftover across nodes.

    :param counts: Crops each rank holds, indexed by rank.
    :param world_size: Number of ranks.
    :param local_world_size: Optional ranks per node for topology-aware intra-node-first routing.

    :returns: ``send[src][dst]``, the number of ``src``'s crops that ``dst`` encodes. Row ``src``
        sums to ``counts[src]`` and column ``dst`` to ``dst``'s share. Each source sends a
        contiguous block of its crops to each destination, in destination order, so concatenating
        the returned features over destinations restores the source's crop order.

    :raises ValueError: If ``counts`` does not hold ``world_size`` non-negative entries or
        ``local_world_size`` is not positive.
    """
    if len(counts) != world_size:
        raise ValueError(f"Expected {world_size} crop counts, got {len(counts)}")
    if any(count < 0 for count in counts):
        raise ValueError(f"Crop counts must be non-negative, got {list(counts)}")
    if local_world_size is not None and local_world_size < 1:
        raise ValueError(f"local_world_size must be positive, got {local_world_size}")

    send = [[0] * world_size for _ in range(world_size)]
    if world_size == 0:
        return send

    total = sum(counts)
    base, rem = divmod(total, world_size)
    shares = [base] * world_size
    # Assign remainder slots to ranks that already exceed ``base`` so they keep one more crop.
    order = [r for r in range(world_size) if counts[r] > base] + [
        r for r in range(world_size) if counts[r] <= base
    ]
    for rank in order[:rem]:
        shares[rank] += 1

    surplus = [0] * world_size
    deficit = [0] * world_size
    for rank in range(world_size):
        keep = min(counts[rank], shares[rank])
        send[rank][rank] = keep
        surplus[rank] = counts[rank] - keep
        deficit[rank] = shares[rank] - keep

    if local_world_size is not None and 1 < local_world_size < world_size:
        for start in range(0, world_size, local_world_size):
            _match_transfers(
                send, surplus, deficit, range(start, min(start + local_world_size, world_size))
            )

    _match_transfers(send, surplus, deficit, range(world_size))
    return send


def _infer_local_world_size(world_size: int, device: torch.device) -> Optional[int]:
    """Infer ranks per node assuming consecutive ranks in the group are co-located on a node."""
    raw = os.environ.get(OLMO_LOCAL_WORLD_SIZE_ENV_VAR)
    if raw is not None:
        try:
            local = int(raw)
        except ValueError:
            local = 0
        if 1 < local < world_size:
            return local
    if device.type == "cuda":
        local = torch.cuda.device_count()
        if 1 < local < world_size:
            return local
    return None


class _CropAllToAll(torch.autograd.Function):
    """``all_to_all_single`` along the crop axis; the backward sends the gradients back."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        output_splits: List[int],
        input_splits: List[int],
        group: dist.ProcessGroup,
    ) -> torch.Tensor:
        ctx.output_splits = output_splits
        ctx.input_splits = input_splits
        ctx.group = group
        out = x.new_empty((sum(output_splits),) + tuple(x.shape[1:]))
        dist.all_to_all_single(out, x.contiguous(), output_splits, input_splits, group=group)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        grad_in = grad_out.new_empty((sum(ctx.input_splits),) + tuple(grad_out.shape[1:]))
        dist.all_to_all_single(
            grad_in,
            grad_out.contiguous(),
            ctx.input_splits,
            ctx.output_splits,
            group=ctx.group,
        )
        return grad_in, None, None, None


def balanced_encode(
    encode: Callable[[torch.Tensor], torch.Tensor],
    crops: torch.Tensor,
    group: dist.ProcessGroup,
    *,
    local_world_size: Optional[int] = None,
) -> Tuple[torch.Tensor, List[int]]:
    """
    Encode ``crops`` with the work shared evenly among the ranks of ``group``.

    Every rank of ``group`` must call this at the same point and hold at least one crop, so that
    every rank encodes at least one crop and its encoder parameters take part in the backward
    pass.

    :param encode: Maps ``(n, ...)`` crops to ``(n, ...)`` features, each row depending only on
        its own crop.
    :param crops: This rank's crops, ``(n_local, ...)``, shaped alike beyond the first dimension
        on every rank.
    :param group: The ranks that share the work.
    :param local_world_size: Optional ranks per node for intra-node-first transfer routing.
        Inferred from ``LOCAL_WORLD_SIZE`` or local CUDA device count when omitted.

    :returns: The features of this rank's own crops, in order, and every rank's crop count.

    :raises ValueError: If any rank holds no crop.
    """
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    local = torch.tensor([crops.shape[0]], device=crops.device, dtype=torch.int64)
    gathered = torch.empty(world_size, device=crops.device, dtype=torch.int64)
    dist.all_gather_into_tensor(gathered, local, group=group)
    # One device-to-host sync per call: the split sizes must be known on the host.
    counts = [int(count) for count in gathered.tolist()]
    if min(counts) < 1:
        raise ValueError(f"Every rank must hold at least one crop to balance, got {counts}")
    if local_world_size is None:
        local_world_size = _infer_local_world_size(world_size, crops.device)

    def _encode_checked(x: torch.Tensor) -> torch.Tensor:
        out = encode(x)
        if out.shape[0] != x.shape[0]:
            raise ValueError(f"The encoder returned {out.shape[0]} rows for {x.shape[0]} crops")
        return out

    send = plan_crop_balance(counts, world_size, local_world_size=local_world_size)
    if all(send[src][src] == counts[src] for src in range(world_size)):
        return _encode_checked(crops), counts
    input_splits = send[rank]
    output_splits = [send[src][rank] for src in range(world_size)]
    received = _CropAllToAll.apply(crops, output_splits, input_splits, group)
    # Return each encoded slice to the source rank that owned those crops.
    return (
        _CropAllToAll.apply(_encode_checked(received), input_splits, output_splits, group),
        counts,
    )
