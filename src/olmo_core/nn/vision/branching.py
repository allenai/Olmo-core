"""Packed sibling-branch parsing and execution-plan builders for multimodal models."""

from __future__ import annotations

from collections.abc import Iterator

import torch

from olmo_core.nn.attention.kda import KimiBranchPlan


def _row_run_bounds(row_sub: torch.Tensor, row_eid: torch.Tensor) -> tuple[list[int], list[int]]:
    """Return ``(starts, ends)`` of contiguous ``(example_id, subsegment_id)`` runs in a 1D row."""
    S = row_sub.numel()
    if S == 0:
        return [], []
    change = torch.ones(S, dtype=torch.bool)
    if S > 1:
        change[1:] = (row_eid[1:] != row_eid[:-1]) | (row_sub[1:] != row_sub[:-1])
    starts = torch.nonzero(change, as_tuple=False).flatten().tolist()
    ends = starts[1:] + [S]
    return starts, ends


def has_sibling_branches(
    subsegment_ids: torch.Tensor, example_ids: torch.Tensor | None = None
) -> bool:
    """Return whether any packed example carries more than one sibling branch.

    :param subsegment_ids: ``(B, S)`` per-token subsegment IDs; shared prefixes use
        ``ATTEND_ALL_SUBSEGMENT_ID`` and do not count as a branch.
    :param example_ids: ``(B, S)`` per-token example IDs (``-1`` = padding); ``None`` treats
        each row as one example.
    """
    from olmo_core.data.multimodal.sequence_builder import ATTEND_ALL_SUBSEGMENT_ID

    sub_cpu = subsegment_ids.detach().cpu()
    eid_cpu = example_ids.detach().cpu() if example_ids is not None else torch.zeros_like(sub_cpu)
    for row_sub, row_eid in zip(sub_cpu, eid_cpu):
        starts, _ = _row_run_bounds(row_sub, row_eid)
        if not starts:
            continue
        seen_by_example: dict[int, set[int]] = {}
        for s in starts:
            eid = int(row_eid[s])
            sub = int(row_sub[s])
            if eid < 0 or sub == ATTEND_ALL_SUBSEGMENT_ID:
                continue
            subs = seen_by_example.setdefault(eid, set())
            subs.add(sub)
            if len(subs) > 1:
                return True
    return False


def _iter_validated_examples(
    subsegment_ids: torch.Tensor, example_ids: torch.Tensor | None
) -> Iterator[tuple[int, int, int, list[tuple[int, int]] | None]]:
    """Yield ``(row, root_start, root_end, branches)`` per contiguous packed example.

    For unbranched or padding examples, ``branches`` is ``None`` and ``[root_start, root_end)``
    spans the whole example. For branched examples, ``[root_start, root_end)`` is the optional
    leading ``ATTEND_ALL_SUBSEGMENT_ID`` shared prefix (empty when ``root_start == root_end``)
    and ``branches`` is the validated list of contiguous strictly increasing sibling branch
    ``(start, end)`` spans.
    """
    from olmo_core.data.multimodal.sequence_builder import ATTEND_ALL_SUBSEGMENT_ID

    if subsegment_ids.dim() != 2:
        raise ValueError(
            f"subsegment_ids must be (B, seq_len), got shape {tuple(subsegment_ids.shape)}"
        )
    B, S = subsegment_ids.shape
    sub_cpu = subsegment_ids.detach().cpu().to(torch.long)
    eid_cpu = (
        example_ids.detach().cpu().to(torch.long)
        if example_ids is not None
        else torch.zeros((B, S), dtype=torch.long)
    )

    for b in range(B):
        starts, ends = _row_run_bounds(sub_cpu[b], eid_cpu[b])
        seen_examples: set[int] = set()
        run_i = 0
        n_runs = len(starts)
        while run_i < n_runs:
            eid = int(eid_cpu[b, starts[run_i]])
            ex_runs: list[tuple[int, int, int]] = []
            while run_i < n_runs and int(eid_cpu[b, starts[run_i]]) == eid:
                s, e = starts[run_i], ends[run_i]
                ex_runs.append((s, e, int(sub_cpu[b, s])))
                run_i += 1
            if eid >= 0:
                if eid in seen_examples:
                    raise ValueError(
                        "example_ids must be contiguous per example; interleaved example IDs "
                        "are not supported"
                    )
                seen_examples.add(eid)

            ex_start, ex_end = ex_runs[0][0], ex_runs[-1][1]
            branch_subs = {sub for _, _, sub in ex_runs if sub != ATTEND_ALL_SUBSEGMENT_ID}
            if eid < 0 or len(branch_subs) <= 1:
                yield b, ex_start, ex_end, None
                continue

            if ex_runs[0][2] == ATTEND_ALL_SUBSEGMENT_ID:
                p_start, p_end, _ = ex_runs[0]
                branch_runs = ex_runs[1:]
            else:
                p_start = p_end = ex_start
                branch_runs = ex_runs

            prev_branch: int | None = None
            branches: list[tuple[int, int]] = []
            for b_start, b_end, b_sub in branch_runs:
                if b_sub >= ATTEND_ALL_SUBSEGMENT_ID or (
                    prev_branch is not None and b_sub <= prev_branch
                ):
                    raise ValueError(
                        "Sibling-branch packing requires contiguous strictly increasing branch "
                        f"IDs below ATTEND_ALL_SUBSEGMENT_ID ({ATTEND_ALL_SUBSEGMENT_ID}) after "
                        f"any shared prefix (unexpected subsegment_id={b_sub})"
                    )
                prev_branch = b_sub
                branches.append((b_start, b_end))
            yield b, p_start, p_end, branches


def build_emo_branch_metadata(
    subsegment_ids: torch.Tensor,
    example_ids: torch.Tensor | None,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Build EMO segment and prefix-parent metadata for branched sequences.

    :returns: ``(emo_segment_ids, emo_branch_prefix_end)`` on ``device``, or ``None`` when no
        packed example has sibling branches.
    """
    if subsegment_ids.dim() != 2:
        raise ValueError(
            f"subsegment_ids must be (B, seq_len), got shape {tuple(subsegment_ids.shape)}"
        )
    B, S = subsegment_ids.shape
    emo_seg = torch.zeros((B, S), dtype=torch.long)
    emo_prefix_end = torch.full((B, S), -1, dtype=torch.long)
    next_emo_seg = [0] * B
    has_any_branches = False

    for b, root_start, root_end, branches in _iter_validated_examples(subsegment_ids, example_ids):
        if root_end > root_start:
            emo_seg[b, root_start:root_end] = next_emo_seg[b]
            next_emo_seg[b] += 1
        if branches is None:
            continue
        has_any_branches = True
        parent_end = root_end - 1 if root_end > root_start else -1
        for b_start, b_end in branches:
            emo_seg[b, b_start:b_end] = next_emo_seg[b]
            emo_prefix_end[b, b_start:b_end] = parent_end
            next_emo_seg[b] += 1

    if not has_any_branches:
        return None
    return emo_seg.to(device, non_blocking=True), emo_prefix_end.to(device, non_blocking=True)


def build_kda_branch_plan(
    subsegment_ids: torch.Tensor,
    example_ids: torch.Tensor | None,
    *,
    conv_tail_len: int,
    device: torch.device,
) -> tuple[KimiBranchPlan, torch.Tensor, torch.Tensor] | None:
    """Build a :class:`KimiBranchPlan` plus EMO segment metadata from packed ``(B, S)`` IDs.

    :returns: ``(plan, emo_segment_ids, emo_branch_prefix_end)`` on ``device``, or ``None`` when
        no packed example has sibling branches.
    """
    if subsegment_ids.dim() != 2:
        raise ValueError(
            f"subsegment_ids must be (B, seq_len), got shape {tuple(subsegment_ids.shape)}"
        )
    B, S = subsegment_ids.shape
    T = B * S

    root_idx: list[int] = []
    root_cu: list[int] = [0]
    branch_idx: list[int] = []
    branch_cu: list[int] = [0]
    branch_parent: list[int] = []
    conv_gather: list[int] = []
    conv_cu: list[int] = [0]
    conv_keep: list[int] = []
    needs_conv_zero_pad = False

    emo_seg = torch.zeros((B, S), dtype=torch.long)
    emo_prefix_end = torch.full((B, S), -1, dtype=torch.long)
    next_emo_seg = [0] * B
    has_any_branches = False

    for b, root_start, root_end, branches in _iter_validated_examples(subsegment_ids, example_ids):
        offset = b * S
        if branches is None:
            root_idx.extend(range(offset + root_start, offset + root_end))
            root_cu.append(len(root_idx))
            emo_seg[b, root_start:root_end] = next_emo_seg[b]
            next_emo_seg[b] += 1
            continue

        has_any_branches = True
        p_len = root_end - root_start
        if p_len == 0:
            # No materialized shared prefix: each sibling branch starts from zero recurrent state
            # and zero conv history, so run it directly as an isolated root segment.
            for b_start, b_end in branches:
                root_idx.extend(range(offset + b_start, offset + b_end))
                root_cu.append(len(root_idx))
                emo_seg[b, b_start:b_end] = next_emo_seg[b]
                next_emo_seg[b] += 1
            continue

        root_seg_idx = len(root_cu) - 1
        root_idx.extend(range(offset + root_start, offset + root_end))
        root_cu.append(len(root_idx))
        emo_seg[b, root_start:root_end] = next_emo_seg[b]
        next_emo_seg[b] += 1
        if conv_tail_len > 0:
            if p_len >= conv_tail_len:
                prefix_tail = list(range(offset + root_end - conv_tail_len, offset + root_end))
            else:
                needs_conv_zero_pad = True
                # Sentinel index T addresses the zero-padded token in F.pad(t, (0, 0, 0, 1)).
                prefix_tail = [T] * (conv_tail_len - p_len) + list(
                    range(offset + root_start, offset + root_end)
                )
        else:
            prefix_tail = []

        for b_start, b_end in branches:
            b_len = b_end - b_start
            branch_idx.extend(range(offset + b_start, offset + b_end))
            branch_cu.append(len(branch_idx))
            branch_parent.append(root_seg_idx)

            conv_offset = len(conv_gather)
            conv_gather.extend(prefix_tail)
            conv_gather.extend(range(offset + b_start, offset + b_end))
            conv_cu.append(len(conv_gather))
            conv_keep.extend(
                range(conv_offset + conv_tail_len, conv_offset + conv_tail_len + b_len)
            )

            emo_seg[b, b_start:b_end] = next_emo_seg[b]
            emo_prefix_end[b, b_start:b_end] = root_end - 1
            next_emo_seg[b] += 1

    if not has_any_branches:
        return None

    combined = torch.tensor(root_idx + branch_idx, dtype=torch.long)
    inv_perm = torch.empty(T, dtype=torch.long)
    inv_perm[combined] = torch.arange(T, dtype=torch.long)

    def _to_dev(values: list[int], dtype: torch.dtype) -> torch.Tensor:
        return torch.tensor(values, dtype=dtype).to(device, non_blocking=True)

    plan = KimiBranchPlan(
        root_gather_idx=_to_dev(root_idx, torch.long),
        root_cu_seqlens=_to_dev(root_cu, torch.int32),
        branch_gather_idx=_to_dev(branch_idx, torch.long),
        branch_cu_seqlens=_to_dev(branch_cu, torch.int32),
        branch_parent_root_idx=_to_dev(branch_parent, torch.long),
        branch_conv_gather_idx=_to_dev(conv_gather, torch.long),
        branch_conv_cu_seqlens=_to_dev(conv_cu, torch.int32),
        branch_conv_keep_idx=_to_dev(conv_keep, torch.long),
        inv_perm=inv_perm.to(device, non_blocking=True),
        conv_tail_len=conv_tail_len,
        needs_conv_zero_pad=needs_conv_zero_pad,
    )
    return (
        plan,
        emo_seg.to(device, non_blocking=True),
        emo_prefix_end.to(device, non_blocking=True),
    )
