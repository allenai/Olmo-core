"""Sequence packing for Molmo2 multimodal training.

Most stage-1 examples are far shorter than the training sequence length (caption/pointing
real lengths are ~1.1-1.5k tokens vs a 4096 pad length → ~65% of every sequence is
padding, i.e. wasted compute). Packing concatenates several whole examples into one
sequence so there is little/no padding, recovering that compute as useful tokens — the
OLMo-core analogue of mm_olmo's dynamic packer.

Cross-example isolation reuses the same machinery as intra-example branch isolation:

* a per-token ``example_ids`` vector marks which packed example each token belongs to;
  :class:`~olmo_core.nn.vision.MultimodalLM` ANDs ``example_ids[q] == example_ids[k]`` into
  the attention keep-mask so a token never attends across an example boundary.
* per-example ``position_ids`` are preserved (each example keeps its own 0-based RoPE
  positions / branch overlap), so packing is invisible to RoPE.
* ``subsegment_ids`` are concatenated (examples without branches get a constant id, which
  is unrestrictive within the example); the existing ``subseg[q] <= subseg[k]`` rule then
  applies *within* each example, gated by the example-id equality above.
* image crops are concatenated along the crop axis and each example's
  ``pooled_patches_idx`` is offset by the running crop-patch count so the connector still
  gathers the right patches.
* an example that holds several documents sharing one image's crops (a per-token
  ``document_ids`` array, from ``annotation_sampling="documents"``) gets a packed
  ``document_ids`` vector numbering every document of the pack; the model isolates by it
  instead of ``example_ids``. Without such an example the pack carries no ``document_ids``.

Examples are never split, so the ``#<im_patch> == #pooled-features`` invariant is preserved
per example (and hence for the pack).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "pack_examples",
    "greedy_pack_indices",
    "iter_packs",
    "example_has_images",
    "is_at_token_capacity",
    "select_subset_2d_knapsack",
    "PackingConstraint",
    "DynamicPacker",
    "iter_dynamic_packs",
]


@dataclass(frozen=True)
class _PackedImageParts:
    """Float32 crop arrays copied directly into the collator's final allocation."""

    parts: tuple[np.ndarray, ...]
    shape: tuple[int, int, int]


def example_has_images(ex: Dict[str, np.ndarray]) -> bool:
    """True when the example carries real image crops (not text-only NLP)."""
    return ex["images"].shape[0] > 0


def example_crop_count(ex: Dict[str, np.ndarray]) -> int:
    """Number of image crops in an example (0 for text-only)."""
    return int(ex["images"].shape[0])


def greedy_pack_indices(
    lengths: Sequence[int],
    seq_len: int,
    *,
    crop_counts: Optional[Sequence[int]] = None,
    max_crops_per_pack: Optional[int] = None,
) -> List[List[int]]:
    """Greedily group example indices so each group's total length ``<= seq_len``.

    A simple next-fit over the given order keeps the sampling order stable and remains the
    default packing policy for backwards compatibility.

    :param lengths: real token length of each example, in the order they should be packed.
    :param seq_len: maximum packed length.
    :param crop_counts: per-example crop counts (required when ``max_crops_per_pack`` is set).
    :param max_crops_per_pack: maximum total crops in one pack (mm_olmo ``image_weight`` parity).
    :returns: a list of groups, each a list of indices into ``lengths``.
    """
    if max_crops_per_pack is not None and crop_counts is None:
        raise ValueError("crop_counts is required when max_crops_per_pack is set")
    groups: List[List[int]] = []
    cur: List[int] = []
    cur_len = 0
    cur_crops = 0
    for i, n in enumerate(lengths):
        n = int(n)
        crops = int(crop_counts[i]) if crop_counts is not None else 0
        over_tokens = cur and cur_len + n > seq_len
        over_crops = (
            max_crops_per_pack is not None and cur and cur_crops + crops > max_crops_per_pack
        )
        if over_tokens or over_crops:
            groups.append(cur)
            cur, cur_len, cur_crops = [], 0, 0
        cur.append(i)
        cur_len += n
        cur_crops += crops
    if cur:
        groups.append(cur)
    return groups


def _top_off_pack(
    selected: List[int],
    lens_1: Sequence[int],
    lens_2: Sequence[int],
    max_1: int,
    max_2: int,
    obj_vals: Sequence[float],
) -> List[int]:
    """Greedily fill unquantized capacity left over from DP ceiling rounding."""
    rem_1 = max_1 - sum(lens_1[i] for i in selected)
    rem_2 = max_2 - sum(lens_2[i] for i in selected)
    if rem_1 <= 0:
        return selected
    chosen = set(selected)
    candidates = [
        i
        for i in range(len(lens_1))
        if i not in chosen and lens_1[i] <= rem_1 and lens_2[i] <= rem_2
    ]
    if not candidates:
        return selected
    candidates.sort(key=lambda i: (-obj_vals[i], i))
    out = list(selected)
    for i in candidates:
        if lens_1[i] <= rem_1 and lens_2[i] <= rem_2:
            out.append(i)
            rem_1 -= lens_1[i]
            rem_2 -= lens_2[i]
    return out


def is_at_token_capacity(length: int, seq_len: int) -> bool:
    """Return whether ``length`` reaches quantized token capacity for ``seq_len``."""
    granularity = max(1, seq_len // 512)
    return (length + granularity - 1) // granularity >= seq_len // granularity


def _select_buffered_pack_indices(
    lengths: Sequence[int],
    crop_counts: Sequence[int],
    seq_len: int,
    max_crops_per_pack: int,
    image_weight: float = 1.0,
) -> List[int]:
    """Select one pack with Molmo2's two-constraint dynamic program plus exact top-off."""
    if not np.isfinite(image_weight) or image_weight < 0:
        raise ValueError("image_weight must be finite and non-negative")
    token_granularity = max(1, seq_len // 512)
    crop_granularity = max(1, max_crops_per_pack // 256)
    token_values = [(int(n) + token_granularity - 1) // token_granularity for n in lengths]
    crop_values = [(int(c) + crop_granularity - 1) // crop_granularity for c in crop_counts]
    # Floor division is conservative so quantization can never select a pack exceeding capacity.
    max_tokens = seq_len // token_granularity
    max_crops = max_crops_per_pack // crop_granularity

    # Match Molmo2's objective: useful text tokens plus weighted image crops. Stage 1 uses
    # image_weight=1 while Stage 2 uses image_weight=30.
    objective = [float(n) + float(c) * float(image_weight) for n, c in zip(lengths, crop_counts)]
    selected = select_subset_2d_knapsack(
        token_values,
        crop_values,
        max_tokens,
        max_crops,
        objective,
    )
    return _top_off_pack(selected, lengths, crop_counts, seq_len, max_crops_per_pack, objective)


def _pop_buffered_pack(
    buffer: List[Dict[str, np.ndarray]],
    seq_len: int,
    max_crops_per_pack: int,
    image_weight: float = 1.0,
) -> List[Dict[str, np.ndarray]]:
    selected = _select_buffered_pack_indices(
        [len(ex["input_ids"]) for ex in buffer],
        [example_crop_count(ex) for ex in buffer],
        seq_len,
        max_crops_per_pack,
        image_weight,
    )
    if not selected:
        raise RuntimeError("Buffered packer could not select an example within its constraints")
    # Emit in buffer order, like Molmo2's DynamicSolver and :class:`DynamicPacker`.
    packed = [buffer[i] for i in sorted(selected)]
    for i in sorted(selected, reverse=True):
        buffer.pop(i)
    return packed


def pack_examples(
    examples: List[Dict[str, np.ndarray]], *, defer_image_copy: bool = False
) -> Dict[str, Any]:
    """Concatenate several example dicts into one packed example.

    Each input is a dict as produced by the stage-1 datasets (``input_ids``, ``labels``,
    ``loss_masks``, ``position_ids``, ``token_type_ids``, optional ``subsegment_ids``,
    ``images`` ``(n_crops, n_patches, patch_dim)``, ``pooled_patches_idx``
    ``(n_pooled, pool_size)``). The result is the concatenation along the token axis (and
    crop axis for images), plus an ``example_ids`` vector. It is **not** padded — the
    collator pads to the batch/seq length.

    :param defer_image_copy: Retain float32 image parts for direct final-batch assembly by
        :class:`~olmo_core.data.multimodal.collator.MultimodalCollator`. Other image dtypes
        retain the ordinary concatenation path and its dtype-promotion behavior. Input
        image arrays must remain unmodified until collation when this option is enabled.
    :raises ValueError: if ``examples`` is empty.
    """
    if not examples:
        raise ValueError("pack_examples requires at least one example")

    tok_keys = ["input_ids", "labels", "loss_masks", "position_ids", "token_type_ids"]
    out: Dict[str, Any] = {}
    for k in tok_keys:
        out[k] = np.concatenate([ex[k] for ex in examples], axis=0)

    # Subsegment ids: keep each example's own (branch isolation); examples without branches
    # get a constant id so `subseg[q] <= subseg[k]` is unrestrictive within them. The values
    # need not be globally unique — example-id equality gates cross-example attention.
    subseg_parts = []
    for ex in examples:
        n = len(ex["input_ids"])
        if "subsegment_ids" in ex:
            subseg_parts.append(ex["subsegment_ids"])
        else:
            subseg_parts.append(np.zeros(n, dtype=np.int64))
    out["subsegment_ids"] = np.concatenate(subseg_parts, axis=0)

    # Per-token example id (0, 1, 2, ...).
    out["example_ids"] = np.concatenate(
        [np.full(len(ex["input_ids"]), i, dtype=np.int64) for i, ex in enumerate(examples)],
        axis=0,
    )

    if any("document_ids" in ex for ex in examples):
        # Number the pack's documents: an example's own documents, or the example as one.
        document_parts = []
        next_document = 0
        for ex in examples:
            n = len(ex["input_ids"])
            if "document_ids" in ex and n:
                ids = np.asarray(ex["document_ids"], dtype=np.int64) + next_document
                next_document = int(ids.max()) + 1
            else:
                ids = np.full(n, next_document, dtype=np.int64)
                next_document += 1
            document_parts.append(ids)
        out["document_ids"] = np.concatenate(document_parts, axis=0)

    if any("router_token_mask" in ex for ex in examples):
        out["router_token_mask"] = np.concatenate(
            [
                np.asarray(ex["router_token_mask"], dtype=np.bool_)
                if "router_token_mask" in ex
                else np.ones(len(ex["input_ids"]), dtype=np.bool_)
                for ex in examples
            ],
            axis=0,
        )

    if any("_source_name" in ex for ex in examples):
        out["pack_source_names"] = [ex.get("_source_name", "?") for ex in examples]

    # Images: concatenate crops; offset each example's pooled indices by the running
    # crop-patch count so they index into the concatenated (total_crops * n_patches) axis.
    images = [ex["images"] for ex in examples]
    n_patches = next((im.shape[1] for im in images if im.shape[0]), images[0].shape[1])
    patch_dim = next((im.shape[2] for im in images if im.shape[0]), images[0].shape[2])
    pool_size = examples[0]["pooled_patches_idx"].shape[1]

    pooled_parts: List[np.ndarray] = []
    crop_offset = 0
    for ex in examples:
        im = ex["images"]
        pp = ex["pooled_patches_idx"].copy()
        if pp.shape[0]:
            valid = pp >= 0
            pp[valid] = pp[valid] + crop_offset * n_patches
            pooled_parts.append(pp)
        crop_offset += im.shape[0]

    image_parts = tuple(im for im in images if im.shape[0])
    if (
        defer_image_copy
        and image_parts
        and all(
            im.dtype == np.float32 and im.ndim == 3 and im.shape[1:] == (n_patches, patch_dim)
            for im in image_parts
        )
    ):
        out["images"] = _PackedImageParts(image_parts, (crop_offset, n_patches, patch_dim))
    else:
        out["images"] = (
            np.concatenate(image_parts, axis=0)
            if image_parts
            else np.zeros((0, n_patches, patch_dim), dtype=np.float32)
        )
    out["pooled_patches_idx"] = (
        np.concatenate(pooled_parts, axis=0)
        if pooled_parts
        else np.full((0, pool_size), -1, dtype=np.int64)
    )
    return out


def iter_packs(
    examples: Iterable[Dict[str, np.ndarray]],
    seq_len: int,
    *,
    max_crops_per_pack: Optional[int] = None,
    buffer_size: int = 0,
    image_weight: float = 1.0,
    defer_image_copy: bool = False,
) -> Iterator[Dict[str, Any]]:
    """Pack a stream of example dicts into ``<= seq_len`` sequences.

    ``examples`` is an iterator of example dicts — typically an infinite, cycled (and
    optionally prefetched) stream, in which case this yields indefinitely and the caller
    caps the number of batches. Cycling in the caller keeps every data-parallel rank
    yielding the same number of batches regardless of how its examples pack (no collective
    desync). An example longer than ``seq_len`` is emitted alone (the collator tail-truncates
    it; the image block at the front is preserved). A finite stream flushes all examples.

    The default ``buffer_size=0`` retains the original deterministic next-fit behavior.
    A positive buffer enables the same two-constraint knapsack policy used by Molmo2: it
    selects examples that maximize useful tokens while respecting the token and crop
    budgets. Buffered packing may safely mix image and text-only examples because selected
    packs are guaranteed not to be tail-truncated.

    :param examples: iterator of per-example dicts (the heavy loading happens upstream, so it
        can be prefetched off the training thread).
    :param seq_len: target packed length.
    :param max_crops_per_pack: cap total image crops per pack (mm_olmo crop-budget parity).
    :param buffer_size: number of examples considered by the dynamic packing solver; zero
        keeps the original next-fit policy.
    :param image_weight: objective value assigned to each image crop by the buffered
        solver. Molmo2 Stage 1 uses 1 and Stage 2 uses 30.
    :param defer_image_copy: Retain float32 image parts for direct final-batch collation.
    """
    if buffer_size < 0:
        raise ValueError("buffer_size must be non-negative")
    if buffer_size:
        if max_crops_per_pack is None:
            raise ValueError("max_crops_per_pack is required when buffer_size is positive")
        if max_crops_per_pack <= 0:
            raise ValueError("max_crops_per_pack must be positive")

        buffer: List[Dict[str, np.ndarray]] = []
        for ex in examples:
            length = len(ex["input_ids"])
            crops = example_crop_count(ex)
            # Emit individually oversized or at-capacity examples directly.
            if is_at_token_capacity(length, seq_len) or crops > max_crops_per_pack:
                yield pack_examples([ex], defer_image_copy=defer_image_copy)
                continue
            if len(buffer) < buffer_size:
                buffer.append(ex)
                continue
            packed = _pop_buffered_pack(
                buffer, seq_len, max_crops_per_pack, image_weight=image_weight
            )
            buffer.append(ex)
            yield pack_examples(packed, defer_image_copy=defer_image_copy)

        while buffer:
            yield pack_examples(
                _pop_buffered_pack(buffer, seq_len, max_crops_per_pack, image_weight=image_weight),
                defer_image_copy=defer_image_copy,
            )
        return

    cur: List[Dict[str, np.ndarray]] = []
    cur_len = 0
    cur_crops = 0
    for ex in examples:
        length = len(ex["input_ids"])
        crops = example_crop_count(ex)
        # Do not mix text-only NLP (e.g. Tulu4) with image-bearing examples in one pack:
        # head-truncating a cross-modal pack can orphan <im_patch> tokens from their
        # pooled rows (mm_olmo uses separate packing constraints when NLP is enabled).
        over_tokens = cur and cur_len + length > seq_len
        over_crops = (
            max_crops_per_pack is not None
            and cur
            and example_has_images(cur[0])
            and cur_crops + crops > max_crops_per_pack
        )
        if cur and (
            over_tokens or over_crops or example_has_images(ex) != example_has_images(cur[0])
        ):
            yield pack_examples(cur, defer_image_copy=defer_image_copy)
            cur, cur_len, cur_crops = [], 0, 0
        cur.append(ex)
        cur_len += length
        cur_crops += crops
    if cur:
        yield pack_examples(cur, defer_image_copy=defer_image_copy)


# ---------------------------------------------------------------------------
# 2D-knapsack dynamic packer (port of mm_olmo ``olmo/data/dynamic_packer.py``)
# ---------------------------------------------------------------------------


# Per-thread reusable DP buffers for :func:`select_subset_2d_knapsack`.
_knapsack_tables = threading.local()


def select_subset_2d_knapsack(
    t_values: Sequence[int],
    i_values: Sequence[int],
    max_t: int,
    max_i: int,
    obj_vals: Sequence[float],
) -> List[int]:
    """Vectorized 2D knapsack dynamic-program solver (2D running DP + bool backtrack table).

    Selects the subset of items maximizing ``sum(obj_vals)`` subject to
    ``sum(t_values) <= max_t`` and ``sum(i_values) <= max_i``.

    :returns: selected indices (descending).
    """
    M = len(t_values)
    if M == 0:
        return []
    eff_t = min(max_t, sum(t_values))
    eff_i = min(max_i, sum(i_values))

    # Reused thread-local 2D DP frontier and bool backtrack table (grow-only to avoid realloc churn).
    t_cap, i_cap = eff_t + 1, eff_i + 1
    dp_buf = getattr(_knapsack_tables, "dp", None)
    if dp_buf is None or dp_buf.shape[0] < t_cap or dp_buf.shape[1] < i_cap:
        new_t = max(t_cap, dp_buf.shape[0] if dp_buf is not None else 0)
        new_i = max(i_cap, dp_buf.shape[1] if dp_buf is not None else 0)
        dp_buf = _knapsack_tables.dp = np.empty((new_t, new_i), dtype=np.float32)
    dp = dp_buf[:t_cap, :i_cap]
    dp.fill(0.0)

    take_buf = getattr(_knapsack_tables, "take", None)
    if (
        take_buf is None
        or take_buf.shape[0] < M
        or take_buf.shape[1] < t_cap
        or take_buf.shape[2] < i_cap
    ):
        new_m = max(M, take_buf.shape[0] if take_buf is not None else 0)
        new_t = max(t_cap, take_buf.shape[1] if take_buf is not None else 0)
        new_i = max(i_cap, take_buf.shape[2] if take_buf is not None else 0)
        take_buf = _knapsack_tables.take = np.empty((new_m, new_t, new_i), dtype=np.bool_)
    take = take_buf[:M, :t_cap, :i_cap]

    for item in range(M):
        t_val_q = t_values[item]
        i_val_q = i_values[item]
        obj_val = float(obj_vals[item])
        take_layer = take[item]
        if t_val_q <= eff_t and i_val_q <= eff_i:
            if t_val_q:
                take_layer[:t_val_q, :] = False
            if i_val_q:
                take_layer[t_val_q:, :i_val_q] = False
            take_val = dp[: t_cap - t_val_q, : i_cap - i_val_q] + np.float32(obj_val)
            cur = dp[t_val_q:, i_val_q:]
            better = take_val > cur
            take_layer[t_val_q:, i_val_q:] = better
            np.copyto(cur, take_val, where=better)
        else:
            take_layer.fill(False)

    # Backtrack to find the solution.
    selected_indices: List[int] = []
    t_rem_q, i_rem_q = eff_t, eff_i
    for item in range(M - 1, -1, -1):
        if take[item, t_rem_q, i_rem_q]:
            selected_indices.append(item)
            t_rem_q -= t_values[item]
            i_rem_q -= i_values[item]
    return selected_indices


class PackingConstraint:
    """One capacity dimension of the dynamic packer (mm_olmo ``Constraint``).

    :param key: example-dict key whose ``len()`` is constrained (``len(images)`` is the
        crop count for our ``(n_crops, n_patches, patch_dim)`` arrays).
    :param max_len: max total ``len(example[key])`` in one pack.
    :param allow_shortcut: emit an example alone (without buffering) when it already
        reaches ``max_len`` on its own.
    :param weight: objective value per unit of this dimension in the knapsack.
    :param granularity: quantization step for the DP table.
    """

    def __init__(
        self, key: str, max_len: int, allow_shortcut: bool, weight: float, granularity: int
    ):
        self.key = key
        self.max_len = max_len
        self.allow_shortcut = allow_shortcut
        self.weight = weight
        self.granularity = max(1, int(granularity))

    def get_quantized_value(self, val: int) -> int:
        return (val + self.granularity - 1) // self.granularity

    def get_quantized_max_len(self) -> int:
        return self.max_len // self.granularity


class DynamicPacker:
    """Buffered 2D-knapsack packer (port of mm_olmo ``DynamicSolver``).

    Buffers up to ``max_buffer_size`` examples; once full, a 2D knapsack picks the
    highest-value subset that fits both capacities (text tokens and image crops) and
    emits it as one pack. Text-only and image examples pack together, exactly like
    mm_olmo (``pack()`` gives text-only rows an empty crop array).

    Deviation from mm_olmo (documented): an example that *alone* exceeds a
    non-shortcut constraint (e.g. a >max-crops example) is emitted as its own pack
    instead of being buffered — mm_olmo would keep it in the buffer forever (the
    knapsack can never select it), eventually starving the buffer.
    """

    def __init__(
        self,
        max_buffer_size: int,
        constraints: Sequence[PackingConstraint],
        pack_fn=None,
    ):
        if len(constraints) != 2:
            raise NotImplementedError("DynamicPacker currently supports exactly 2 constraints")
        self.max_buffer_size = max_buffer_size
        self.constraints = list(constraints)
        self.pack_fn = pack_fn or pack_examples
        # Entries: (example, (len1, len2), (qlen1, qlen2), value).
        self._items: List[
            Tuple[Dict[str, np.ndarray], Tuple[int, int], Tuple[int, int], float]
        ] = []

    def __len__(self) -> int:
        return len(self._items)

    def _measure(
        self, example: Dict[str, np.ndarray]
    ) -> Tuple[Tuple[int, int], Tuple[int, int], float]:
        c1, c2 = self.constraints
        n1 = len(example[c1.key]) if c1.key in example else 0
        n2 = len(example[c2.key]) if c2.key in example else 0
        q1 = c1.get_quantized_value(n1) if n1 else 0
        q2 = c2.get_quantized_value(n2) if n2 else 0
        return (n1, n2), (q1, q2), n1 * c1.weight + n2 * c2.weight

    def _select_indices(self) -> List[int]:
        c1, c2 = self.constraints
        values = [item[3] for item in self._items]
        indices = select_subset_2d_knapsack(
            [item[2][0] for item in self._items],
            [item[2][1] for item in self._items],
            c1.get_quantized_max_len(),
            c2.get_quantized_max_len(),
            values,
        )
        return _top_off_pack(
            indices,
            [item[1][0] for item in self._items],
            [item[1][1] for item in self._items],
            c1.max_len,
            c2.max_len,
            values,
        )

    def _pop_pack(self, indices: List[int]) -> Dict[str, np.ndarray]:
        out = self.pack_fn([self._items[i][0] for i in sorted(indices)])
        for ix in sorted(indices, reverse=True):
            self._items.pop(ix)
        return out

    def __call__(self, example: Dict[str, np.ndarray]) -> Optional[Dict[str, np.ndarray]]:
        """Offer one example; returns a finished pack or ``None`` (buffered)."""
        lens, qlens, value = self._measure(example)
        for c, n, q in zip(self.constraints, lens, qlens):
            if (c.allow_shortcut and q >= c.get_quantized_max_len()) or n > c.max_len:
                return self.pack_fn([example])

        entry = (example, lens, qlens, value)
        if len(self._items) < self.max_buffer_size:
            self._items.append(entry)
            return None

        indices = self._select_indices()
        if not indices:
            raise RuntimeError("No indices returned by select_subset_2d_knapsack")
        out = self._pop_pack(indices)
        self._items.append(entry)
        return out

    def flush(self) -> Iterator[Dict[str, np.ndarray]]:
        """Drain the buffer (finite streams / end of epoch)."""
        while self._items:
            indices = self._select_indices() or [len(self._items) - 1]
            yield self._pop_pack(indices)


def iter_dynamic_packs(
    examples: Iterable[Dict[str, np.ndarray]],
    seq_len: int,
    *,
    max_crops_per_pack: int,
    buffer_size: int = 48,
    text_weight: float = 1.0,
    image_weight: float = 30.0,
    flush: bool = True,
) -> Iterator[Dict[str, np.ndarray]]:
    """2D-knapsack-pack a stream of example dicts (mm_olmo SFT packing parity).

    mm_olmo stage-2 uses ``PackingConfig(buffer_size=48, image_weight=30,
    shortcut_max_len_images=False)`` with capacities = (sequence length, per-sequence
    crop capacity) and quantization ``(seq_len // 512, max(1, max_crops // 256))``. Text-only
    examples pack together with image examples.

    :param seq_len: token capacity per pack.
    :param max_crops_per_pack: crop capacity per pack. Use the max crops a single
        example can produce (global crop + locals; the high-res budget if any dataset
        uses ``p_high_res > 0``) or more.
    :param buffer_size: candidate buffer size (mm_olmo: 48).
    :param flush: drain the buffer once ``examples`` is exhausted (set False to match
        mm_olmo's ``packed_iterator``, which drops the tail of infinite streams).
    """
    packer = DynamicPacker(
        buffer_size,
        [
            PackingConstraint("input_ids", seq_len, True, text_weight, max(1, seq_len // 512)),
            PackingConstraint(
                "images",
                max_crops_per_pack,
                False,
                image_weight,
                max(1, max_crops_per_pack // 256),
            ),
        ],
    )
    for ex in examples:
        out = packer(ex)
        if out is not None:
            yield out
    if flush:
        yield from packer.flush()
