"""Reusable multi-image and interleaved image-text dataset loader for v9 mid-training.

Supports two layouts on prepared ``IndexedArrow`` (or HF) datasets:

1. **True interleaved document mode** (``OBELICS_HQ``, ``MINT-1T-PDF``):
   Each row has ``images`` (list of image bytes / paths / PIL images) and ``segments`` (list of
   ``len(images) + 1`` prose strings: ``[text_before_img0, text_after_img0, ..., text_after_last]``).
   Builds a single causal document interleaving prose tokens (``loss_mask = 1.0``) and image
   blocks (``loss_mask = 0.0``). Dynamically scales crops per image so documents with up to
   ``max_images`` fit within ``max_total_crops``; if a document is truncated by ``max_images``,
   ``max_total_crops``, or ``max_sequence_length``, trailing EOS loss is masked out so the model
   is never trained to predict end-of-document on a cut document.

2. **Multi-image branched mode** (multi-image ``VST-500K``, multi-image visual reasoning):
   Each row has ``images`` and ``branches`` (list of ``{"style", "text", optional "prompt"}``),
   delegating directly to :func:`encode_sft_example` with shared multi-image prefix encoding.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from olmo_core.config import Config
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_image_processor import preprocess_image_molmo2
from olmo_core.nn.vision.molmo2_tokens import (
    DEFAULT_MOLMO2_TOKEN_IDS,
    Molmo2TokenIds,
    build_image_token_ids,
)

from .dataset_compat import BATCH_INDEX, IndexedArrow
from .message_sequence import encode_sft_example
from .pixmo_cap import style_tag_prompt
from .sequence_builder import build_branched_sequence
from .sft_common import (
    AnnotationSampling,
    EpochSeededExamples,
    SftMessageFormat,
    decode_pil_image,
    get_example_with_skip,
    load_hf_dataset,
    load_keep_rows,
    select_annotation,
    truncate_for_format,
    validate_annotation_sampling,
    validate_crop_config,
    validate_max_turns_per_doc,
    validate_sft_message_format,
)

__all__ = [
    "InterleavedImageTextDatasetConfig",
    "InterleavedImageTextDataset",
]

log = logging.getLogger(__name__)


@dataclass
class InterleavedImageTextDatasetConfig(Config):
    """Configuration for :class:`InterleavedImageTextDataset`."""

    dataset_path: str
    split: str = "train"
    images_column: str = "images"
    segments_column: Optional[str] = "segments"
    branches_column: Optional[str] = None
    style: Optional[str] = None
    max_images: int = 8
    max_crops_per_image: int = 4
    max_total_crops: int = 32
    p_high_res: float = 0.0
    high_res_max_crops: int = 8
    max_sequence_length: int = 8192
    loss_token_weighting: str = "none"
    message_weight: Optional[float] = None
    message_format: SftMessageFormat = "document"
    annotation_sampling: AnnotationSampling = "sequence"
    max_turns_per_doc: Optional[int] = None
    seed: int = 0
    keep_rows_path: Optional[str] = None
    token_ids: Molmo2TokenIds = field(default_factory=Molmo2TokenIds, repr=False)

    def __post_init__(self) -> None:
        if (self.segments_column is None) == (self.branches_column is None):
            raise OLMoConfigurationError(
                "Set exactly one of segments_column (interleaved doc) or branches_column (multi-image QA)"
            )
        validate_sft_message_format(self.message_format)
        validate_annotation_sampling(self.annotation_sampling, self.loss_token_weighting)
        validate_max_turns_per_doc(self.max_turns_per_doc, self.annotation_sampling)
        validate_crop_config(self.max_crops_per_image, self.p_high_res, self.high_res_max_crops)
        if self.max_images < 1:
            raise OLMoConfigurationError(f"max_images must be >= 1, got {self.max_images!r}")
        if self.max_total_crops < 1:
            raise OLMoConfigurationError(
                f"max_total_crops must be >= 1, got {self.max_total_crops!r}"
            )

    def build(self, tokenizer) -> "InterleavedImageTextDataset":
        return InterleavedImageTextDataset(self, tokenizer)


class InterleavedImageTextDataset(EpochSeededExamples):
    """Map-style dataset for interleaved image-text documents and multi-image branched tasks."""

    def __init__(self, config: InterleavedImageTextDatasetConfig, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        if os.path.isfile(os.path.join(config.dataset_path, BATCH_INDEX)):
            self._data: Any = IndexedArrow(config.dataset_path)
        else:
            self._data = load_hf_dataset(config.dataset_path, split=config.split)
        cols = set(self._data.column_names)
        target_col = config.segments_column or config.branches_column
        assert target_col is not None
        for req in (config.images_column, target_col):
            if req not in cols:
                raise OLMoConfigurationError(
                    f"{config.dataset_path!r} lacks column {req!r} (has {sorted(cols)})"
                )
        self._keep: Optional[np.ndarray] = (
            load_keep_rows(config.keep_rows_path, len(self._data), config.dataset_path)
            if config.keep_rows_path is not None
            else None
        )
        self._warned = 0
        log.info(
            "InterleavedImageText (%s): %d / %d rows (mode=%s, max_images=%d)",
            config.dataset_path,
            len(self),
            len(self._data),
            "interleaved" if config.segments_column else "multi_image_branches",
            config.max_images,
        )

    def __len__(self) -> int:
        return len(self._data) if self._keep is None else len(self._keep)

    def _build_interleaved(
        self, row: Dict[str, Any], rng: np.random.RandomState
    ) -> Dict[str, np.ndarray]:
        import torch

        cfg = self.config
        resolved_token_ids = cfg.token_ids or DEFAULT_MOLMO2_TOKEN_IDS
        eos_id = self.tokenizer.eos_token_id
        if eos_id is None:
            raise ValueError("InterleavedImageTextDataset requires tokenizer.eos_token_id")
        eos_id = int(eos_id)

        raw_images = list(row.get(cfg.images_column) or [])
        segments = [str(s or "") for s in (row.get(cfg.segments_column) or [])]
        if len(segments) != len(raw_images) + 1:
            raise ValueError(
                f"Expected len(segments) == len(images) + 1, got {len(segments)} vs {len(raw_images)}"
            )

        prefix = [eos_id]
        n_tokens = len(prefix)
        # Reserve 1 slot for trailing EOS emitted by build_branched_sequence
        max_len = cfg.max_sequence_length - 1
        truncated = len(raw_images) > cfg.max_images

        crops_list: List[np.ndarray] = []
        pooling_list: List[np.ndarray] = []
        pooled_offset = 0
        total_crops = 0
        turn_segments: List[Tuple[List[int], List[int]]] = []

        seg0_ids = (
            self.tokenizer.encode(segments[0], add_special_tokens=False)
            if segments[0].strip()
            else []
        )
        if seg0_ids:
            avail = max_len - n_tokens
            if avail <= 0:
                raise ValueError("max_sequence_length too small")
            if len(seg0_ids) > avail:
                seg0_ids = seg0_ids[:avail]
                truncated = True
            turn_segments.append(([], seg0_ids))
            n_tokens += len(seg0_ids)

        imgs_to_use = raw_images[: cfg.max_images]
        # Skip trailing images that have zero downstream text anywhere after them.
        last_text_idx = max(
            (j for j in range(1, min(len(segments), len(imgs_to_use) + 1)) if segments[j].strip()),
            default=0,
        )
        imgs_to_use = imgs_to_use[:last_text_idx]
        n_imgs = max(1, len(imgs_to_use))
        # Each image with high-res max_crops=k uses up to k+1 crops (overview + k tiles), while
        # max_crops=0 uses exactly 1 overview crop. Choose per-image crop budget so all images fit.
        per_img_slots = max(1, cfg.max_total_crops // n_imgs)
        dyn_max_crops = min(cfg.max_crops_per_image, max(0, per_img_slots - 1))

        for i, img_raw in enumerate(imgs_to_use):
            if total_crops >= cfg.max_total_crops or n_tokens >= max_len - 8:
                truncated = True
                break
            rem_crops = cfg.max_total_crops - total_crops
            eff_crops = min(dyn_max_crops, max(0, rem_crops - 1))
            pil_img = decode_pil_image(img_raw)
            images_t, pooling_t, grid = preprocess_image_molmo2(
                pil_img,
                dtype=torch.float32,
                device=torch.device("cpu"),
                max_crops=eff_crops,
                p_high_res=cfg.p_high_res if eff_crops > 0 else 0.0,
                high_res_max_crops=cfg.high_res_max_crops,
                is_training=True,
                rng=rng,
            )
            crops = images_t[0].numpy()
            n_img_crops = int(crops.shape[0])
            if total_crops + n_img_crops > cfg.max_total_crops:
                # Retry with overview-only 1 crop if 1 slot remains
                if total_crops + 1 <= cfg.max_total_crops and eff_crops > 0:
                    images_t, pooling_t, grid = preprocess_image_molmo2(
                        pil_img,
                        dtype=torch.float32,
                        device=torch.device("cpu"),
                        max_crops=0,
                        is_training=True,
                        rng=rng,
                    )
                    crops = images_t[0].numpy()
                    n_img_crops = int(crops.shape[0])
                else:
                    truncated = True
                    break
            resized_h, resized_w, height, width = (int(grid[k]) for k in range(4))
            img_ids = build_image_token_ids(
                resized_h, resized_w, height, width, token_ids=resolved_token_ids
            )
            seg_text = segments[i + 1]
            seg_ids = (
                self.tokenizer.encode(seg_text, add_special_tokens=False)
                if seg_text.strip()
                else []
            )
            if n_tokens + len(img_ids) > max_len:
                truncated = True
                break
            rem = max_len - n_tokens - len(img_ids)
            if rem < len(seg_ids):
                seg_ids = seg_ids[:rem]
                truncated = True
            pooled = pooling_t[0].numpy()
            pooled = np.where(pooled >= 0, pooled + pooled_offset, pooled)
            pooled_offset += int(np.prod(crops.shape[:2]))
            crops_list.append(crops)
            pooling_list.append(pooled)
            total_crops += n_img_crops
            turn_segments.append((img_ids, seg_ids))
            n_tokens += len(img_ids) + len(seg_ids)

        # Trim any trailing image segment whose downstream text was truncated to empty.
        while turn_segments and turn_segments[-1][0] and not turn_segments[-1][1]:
            turn_segments.pop()
            crops_list.pop()
            pooling_list.pop()

        total_text_tokens = sum(len(r) for _, r in turn_segments)
        if total_text_tokens == 0 or not crops_list:
            raise ValueError("interleaved example has no valid image+text tokens within budget")

        seq = build_branched_sequence(
            prefix,
            [turn_segments],
            eos_id=eos_id,
            image_token_ids=resolved_token_ids.image_token_ids,
            loss_token_weighting="none",
        )
        # Never train EOS prediction at the end of a truncated document cut.
        if truncated and len(seq["loss_masks"]) > 0 and int(seq["labels"][-1]) == eos_id:
            seq["loss_masks"][-1] = 0.0
        if cfg.message_weight is not None:
            seq["loss_masks"] = (seq["loss_masks"] * float(cfg.message_weight)).astype(np.float32)
        seq["images"] = np.concatenate(crops_list, axis=0) if len(crops_list) > 1 else crops_list[0]
        seq["pooled_patches_idx"] = (
            np.concatenate(pooling_list, axis=0) if len(pooling_list) > 1 else pooling_list[0]
        )
        return seq

    def _build_multi_image_branches(
        self, row: Dict[str, Any], index: int, epoch: Optional[int], rng: np.random.RandomState
    ) -> Dict[str, np.ndarray]:
        cfg = self.config
        raw_images = list(row.get(cfg.images_column) or [])[: cfg.max_images]
        if not raw_images:
            raise ValueError("empty images list")
        pil_images = [decode_pil_image(x) for x in raw_images]
        raw_branches = row.get(cfg.branches_column) or []
        turns: List[Tuple[str, str]] = []
        for b in raw_branches:
            style = str(b.get("style") or cfg.style or "").strip()
            prompt = str(b.get("prompt") or "").strip()
            text = str(b.get("text") or "").strip()
            if (not style and not prompt) or not text:
                continue
            user_msg = (
                f"{style_tag_prompt(style)} {prompt}"
                if (style and prompt)
                else (prompt or style_tag_prompt(style))
            )
            turns.append((user_msg, text))
        if not turns:
            raise ValueError("no valid branches")
        if cfg.annotation_sampling == "one" and len(turns) > 1:
            k = select_annotation(cfg.seed, index, self.resolve_epoch(epoch), len(turns))
            turns = [turns[k]]
        per_img_slots = max(1, cfg.max_total_crops // len(pil_images))
        per_img_crops = min(cfg.max_crops_per_image, max(0, per_img_slots - 1))
        seq = encode_sft_example(
            self.tokenizer,
            pil_images,
            turns,
            max_crops=per_img_crops,
            max_images=cfg.max_images,
            p_high_res=cfg.p_high_res if per_img_crops > 0 else 0.0,
            high_res_max_crops=cfg.high_res_max_crops,
            loss_token_weighting=cfg.loss_token_weighting,
            message_weight=cfg.message_weight,
            token_ids=cfg.token_ids,
            message_format=cfg.message_format,
            shuffle_rng=rng,
            branches_as_documents=cfg.annotation_sampling == "documents",
            branches_as_sequence=cfg.annotation_sampling == "sequence",
            max_branches_per_doc=cfg.max_turns_per_doc,
            document_token_budget=cfg.max_sequence_length,
        )
        return truncate_for_format(seq, cfg.max_sequence_length, cfg.token_ids, cfg.message_format)

    def _build(self, index: int, epoch: Optional[int] = None) -> Dict[str, np.ndarray]:
        row_idx = index if self._keep is None else int(self._keep[index])
        row = self._data[row_idx]
        rng = self.epoch_rng(index, epoch)
        if self.config.segments_column is not None:
            return self._build_interleaved(row, rng)
        return self._build_multi_image_branches(row, index, epoch, rng)

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        return get_example_with_skip(self, index, len(self))
