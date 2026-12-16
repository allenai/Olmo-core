"""Collator for Molmo2 multimodal training batches.

Right-pads variable-length token / image fields produced by
:class:`~olmo_core.data.multimodal.pixmo_cap.PixMoCapDataset` into dense batch
tensors consumable by :class:`~olmo_core.nn.vision.MultimodalLM`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from olmo_core.config import Config, DType
from olmo_core.nn.vision.molmo2_tokens import IM_PATCH_ID

from .packing import _PackedImageParts

__all__ = ["MultimodalCollator", "MultimodalCollatorConfig"]


@dataclass
class MultimodalCollatorConfig(Config):
    """Configuration for :class:`MultimodalCollator`."""

    pad_token_id: int
    """Token id used to pad ``input_ids`` (typically EOS)."""

    label_ignore_index: int = -100
    """Pad value for ``labels`` (ignored by the loss)."""

    pad_sequence_length: Optional[int] = None
    """If set, pad every batch's token fields to this fixed length instead of the
    per-batch max. Use this to give every batch a constant token count (required by
    the token-based :class:`~olmo_core.train.Trainer` batching)."""

    batch_metadata: bool = False
    """Also emit ``router_token_mask``, ``image_crop_counts`` and ``pooled_token_counts``
    (consumed by the OLMoDDP multimodal train module); off by default."""

    image_dtype: Optional[DType] = None
    """Dtype of the emitted ``images`` tensor; ``None`` keeps the datasets' float32. The
    model casts pixels to its vision tower's dtype anyway, so ``bfloat16`` halves what is
    copied to the device for a bf16 tower without changing what it computes."""

    compact_images: bool = False
    """Emit ``images`` as the batch's real crops only, ``(total_crops, n_patches, patch_dim)``,
    with ``image_crop_counts`` saying how many belong to each example, instead of padding every
    example's crop axis to the batch maximum (see :class:`MultimodalCollator`). Consumed by the
    OLMoDDP multimodal train module; off by default."""

    image_patch_token_id: int = IM_PATCH_ID
    """Token ID of ``<im_patch>`` guarded against truncation when ``pad_sequence_length`` is set;
    override to match non-default tokenizers."""

    def build(self) -> "MultimodalCollator":
        return MultimodalCollator(
            pad_token_id=self.pad_token_id,
            label_ignore_index=self.label_ignore_index,
            pad_sequence_length=self.pad_sequence_length,
            batch_metadata=self.batch_metadata,
            image_dtype=self.image_dtype.as_pt() if self.image_dtype is not None else None,
            compact_images=self.compact_images,
            image_patch_token_id=self.image_patch_token_id,
        )


class MultimodalCollator:
    """Pad and stack a list of per-example dicts into a training batch.

    Each example is a dict of ``np.ndarray`` with (at least) ``input_ids``,
    ``labels``, ``loss_masks``, ``position_ids``, ``token_type_ids``, ``images``,
    ``pooled_patches_idx`` and optionally ``subsegment_ids``. Packed examples may retain
    their original float32 image parts for direct assembly into the final batch.

    Token fields are right-padded to the batch's max sequence length; ``images`` is
    padded along the crop axis (or compacted, see ``compact_images``) and
    ``pooled_patches_idx`` along the pooled-token axis (with ``-1``, which the connector
    treats as padding).

    :param batch_metadata: Also emit a boolean ``router_token_mask`` (real, non-padding token
        slots) and per-row ``image_crop_counts`` / ``pooled_token_counts``. Off by default,
        so the batch keys match the Molmo2 training scripts.
    :param compact_images: Emit ``images`` as the batch's real crops concatenated in example
        order, ``(total_crops, n_patches, patch_dim)``, together with ``image_crop_counts``
        (``(B,)``, crops per example), instead of the ``(B, max_crops, ...)`` layout padded with
        zero crops. ``pooled_patches_idx`` is unchanged: its indices address each example's own
        crop axis. A batch without any crop emits an empty ``(0, n_patches, patch_dim)`` tensor;
        the model then runs its one dummy crop itself. Off by default (the stage-1 train module
        and the Molmo2 scripts read the padded layout).
    :param shared_memory_images: Allocate compact images, in ``image_dtype``, in shared memory
        and cast each example's crops straight into them, so a batch built in another process
        crosses a ``torch.multiprocessing`` queue without being copied (see
        :class:`~olmo_core.data.multimodal.batch_prefetch.BatchProcessPrefetcher`). Off by
        default; the mixture loader turns it on in its prefetch process.
    """

    def __init__(
        self,
        pad_token_id: int,
        label_ignore_index: int = -100,
        pad_sequence_length: Optional[int] = None,
        batch_metadata: bool = False,
        image_dtype: Optional[torch.dtype] = None,
        compact_images: bool = False,
        shared_memory_images: bool = False,
        image_patch_token_id: int = IM_PATCH_ID,
    ):
        self.pad_token_id = pad_token_id
        self.label_ignore_index = label_ignore_index
        self.pad_sequence_length = pad_sequence_length
        self.batch_metadata = batch_metadata
        self.image_dtype = image_dtype
        self.compact_images = compact_images
        self.shared_memory_images = shared_memory_images
        self.image_patch_token_id = image_patch_token_id

    def _pad_1d(self, arrays: List[np.ndarray], value, max_len: int, dtype) -> torch.Tensor:
        out = np.full((len(arrays), max_len), value, dtype=dtype)
        for i, a in enumerate(arrays):
            k = min(len(a), max_len)
            out[i, :k] = a[:k]
        return torch.from_numpy(out)

    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(ex["input_ids"]) for ex in examples)
        if self.pad_sequence_length is not None:
            # Truncate over-long examples to the fixed length (tail-cut). Only trailing
            # branch/response tokens may go: cutting an <im_patch> token would leave more
            # pooled features than image tokens, which the model rejects, so refuse early.
            max_len = self.pad_sequence_length
            for ex in examples:
                if np.any(ex["input_ids"][max_len:] == self.image_patch_token_id):
                    raise ValueError(
                        f"pad_sequence_length={max_len} would truncate <im_patch> tokens "
                        f"(id={self.image_patch_token_id}; the image block must fit entirely "
                        "within the sequence)"
                    )
        max_crops = max(ex["images"].shape[0] for ex in examples)
        max_pool = max(ex["pooled_patches_idx"].shape[0] for ex in examples)
        n_patches = examples[0]["images"].shape[1]
        patch_dim = examples[0]["images"].shape[2]
        pool_size = examples[0]["pooled_patches_idx"].shape[1]

        batch: Dict[str, torch.Tensor] = {
            "input_ids": self._pad_1d(
                [ex["input_ids"] for ex in examples], self.pad_token_id, max_len, np.int64
            ),
            "labels": self._pad_1d(
                [ex["labels"] for ex in examples], self.label_ignore_index, max_len, np.int64
            ),
            "loss_masks": self._pad_1d(
                [ex["loss_masks"] for ex in examples], 0.0, max_len, np.float32
            ),
            "position_ids": self._pad_1d(
                [ex["position_ids"] for ex in examples], 0, max_len, np.int64
            ),
            "token_type_ids": self._pad_1d(
                [ex["token_type_ids"] for ex in examples], 0, max_len, np.int64
            ),
        }
        if self.batch_metadata or any("router_token_mask" in ex for ex in examples):
            # Padding is attention-isolated below, but MoE routing needs the same boundary
            # explicitly so padded tensor slots and explicitly masked tokens do not consume
            # routed-expert capacity or contribute to router losses. Over-long examples are valid
            # through the retained (tail-truncated) prefix.
            batch["router_token_mask"] = self._pad_1d(
                [
                    np.asarray(ex["router_token_mask"], dtype=np.bool_)[:max_len]
                    if "router_token_mask" in ex
                    else np.ones(min(len(ex["input_ids"]), max_len), dtype=np.bool_)
                    for ex in examples
                ],
                False,
                max_len,
                np.bool_,
            )
        if self.batch_metadata:
            # Diagnostic-only metadata (with padded images; compact images need the crop
            # counts). The train module records these before removing them from model kwargs.
            batch["pooled_token_counts"] = torch.tensor(
                [ex["pooled_patches_idx"].shape[0] for ex in examples], dtype=torch.int64
            )
        if self.batch_metadata or self.compact_images:
            batch["image_crop_counts"] = torch.tensor(
                [ex["images"].shape[0] for ex in examples], dtype=torch.int64
            )

        # Images. Text-only examples contribute 0 real crops / 0 pooled rows. We *always*
        # emit an images tensor (never None): a fully text-only batch gets a single dummy
        # zero crop whose pooled indices are all -1, so it splices no features into the
        # sequence. This keeps the vision + connector forward running on every rank every
        # step, so their FSDP all-gather / reduce-scatter collectives stay in lockstep even
        # when a rank's whole microbatch is text-only (a mismatch there deadlocks NCCL).
        # ``MultimodalLM.forward`` adds a 0-weighted tie so the connector also participates
        # in the backward pass for these dummy crops.
        #
        # With ``compact_images`` the real crops are concatenated instead (no padded slots, no
        # dummy crop: the model adds its own when the tensor is empty).
        # Pooled patch indices: (B, max_pool, pool_size), pad with -1 (connector ignores;
        # text-only rows are entirely -1 -> contribute no spliced features).
        pooled = np.full((len(examples), max(max_pool, 1), pool_size), -1, dtype=np.int64)
        for i, ex in enumerate(examples):
            pp = ex["pooled_patches_idx"]
            if pp.shape[0]:
                pooled[i, : pp.shape[0]] = pp
        batch["pooled_patches_idx"] = torch.from_numpy(pooled)
        if self.compact_images:
            batch["images"] = self._compact_images(examples, n_patches, patch_dim)
            return self._finish(batch, examples, max_len)
        crops = max(max_crops, 1)
        images = np.zeros((len(examples), crops, n_patches, patch_dim), dtype=np.float32)
        for i, ex in enumerate(examples):
            im = ex["images"]
            if isinstance(im, _PackedImageParts):
                offset = 0
                for part in im.parts:
                    end = offset + part.shape[0]
                    images[i, offset:end] = part
                    offset = end
            elif im.shape[0]:
                images[i, : im.shape[0]] = im
        batch["images"] = torch.from_numpy(images)
        if self.image_dtype is not None:
            batch["images"] = batch["images"].to(self.image_dtype)
        return self._finish(batch, examples, max_len)

    def _compact_images(
        self, examples: List[Dict[str, Any]], n_patches: int, patch_dim: int
    ) -> torch.Tensor:
        """The batch's real crops in example order, ``(total_crops, n_patches, patch_dim)``.

        Each part is cast to ``image_dtype`` before the concatenation so the float32 crops never
        exist as one batch-sized tensor.
        """
        if self.shared_memory_images and self.image_dtype is not None:
            return self._shared_compact_images(examples, n_patches, patch_dim)
        parts: List[torch.Tensor] = []
        for ex in examples:
            im = ex["images"]
            for part in im.parts if isinstance(im, _PackedImageParts) else (im,):
                if part.shape[0] == 0:
                    continue
                crops = torch.from_numpy(np.ascontiguousarray(part))
                parts.append(crops if self.image_dtype is None else crops.to(self.image_dtype))
        if parts:
            return torch.cat(parts)
        return torch.zeros(
            (0, n_patches, patch_dim),
            dtype=torch.float32 if self.image_dtype is None else self.image_dtype,
        )

    def _shared_compact_images(
        self, examples: List[Dict[str, Any]], n_patches: int, patch_dim: int
    ) -> torch.Tensor:
        """:meth:`_compact_images` allocated in shared memory, each part cast straight into it."""
        assert self.image_dtype is not None
        parts = [
            part
            for ex in examples
            for part in (
                ex["images"].parts
                if isinstance(ex["images"], _PackedImageParts)
                else (ex["images"],)
            )
            if part.shape[0]
        ]
        n_crops = sum(part.shape[0] for part in parts)
        if n_crops == 0:
            return torch.zeros((0, n_patches, patch_dim), dtype=self.image_dtype)
        storage = torch.UntypedStorage._new_shared(  # type: ignore[attr-defined]
            n_crops * n_patches * patch_dim * self.image_dtype.itemsize
        )
        out = torch.empty(0, dtype=self.image_dtype).set_(
            storage, 0, (n_crops, n_patches, patch_dim)
        )
        offset = 0
        for part in parts:
            out[offset : offset + part.shape[0]].copy_(torch.from_numpy(np.ascontiguousarray(part)))
            offset += part.shape[0]
        return out

    def _finish(
        self, batch: Dict[str, torch.Tensor], examples: List[Dict[str, Any]], max_len: int
    ) -> Dict[str, torch.Tensor]:
        """Add the packing fields (subsegment / example ids, source names) and return the batch."""

        # Subsegment ids only when at least one example is multi-branch (packed). For
        # padded / single-branch positions a uniform id leaves attention unrestricted.
        if any("subsegment_ids" in ex for ex in examples):
            subseg_arrays = [
                ex.get("subsegment_ids", np.zeros(len(ex["input_ids"]), dtype=np.int64))
                for ex in examples
            ]
            batch["subsegment_ids"] = self._pad_1d(subseg_arrays, 0, max_len, np.int64)

        # Example ids (sequence packing): mark which packed example each token belongs to so
        # the model can block cross-example attention. Pad positions get a distinct sentinel
        # (-1) so padding is isolated from every real example.
        if any("example_ids" in ex for ex in examples):
            example_arrays = [
                ex.get("example_ids", np.zeros(len(ex["input_ids"]), dtype=np.int64))
                for ex in examples
            ]
            batch["example_ids"] = self._pad_1d(example_arrays, -1, max_len, np.int64)

        # Document ids (documents sharing an image's crops): the model isolates by them instead
        # of example ids. Rows without any number their examples as single documents.
        if any("document_ids" in ex for ex in examples):
            document_arrays = [
                ex.get(
                    "document_ids",
                    ex.get("example_ids", np.zeros(len(ex["input_ids"]), dtype=np.int64)),
                )
                for ex in examples
            ]
            batch["document_ids"] = self._pad_1d(document_arrays, -1, max_len, np.int64)

        if any("pack_source_names" in ex for ex in examples):
            batch["pack_source_names"] = [ex.get("pack_source_names", []) for ex in examples]

        return batch
