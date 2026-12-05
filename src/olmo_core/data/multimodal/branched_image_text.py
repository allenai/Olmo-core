"""Single-image single- or multi-branch image-to-text dataset.

Reads a saved HuggingFace Arrow dataset (or parquet directory) where each row carries one
image (embedded bytes, PIL image, or path on disk) and either:

* a list of ``{"style": ..., "text": ...}`` branches in
  :attr:`BranchedImageTextDatasetConfig.branches_column`, or
* a single text column :attr:`BranchedImageTextDatasetConfig.caption_column` emitted behind a
  bare ``"<style>:"`` tag.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from olmo_core.config import Config
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from .dataset_compat import BATCH_INDEX, IndexedArrow
from .message_sequence import encode_sft_example
from .pixmo_cap import style_tag_prompt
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
    "BranchedImageTextDatasetConfig",
    "BranchedImageTextDataset",
]

log = logging.getLogger(__name__)


@dataclass
class BranchedImageTextDatasetConfig(Config):
    """Configuration for :class:`BranchedImageTextDataset`."""

    dataset_path: str = ""
    """HuggingFace ``save_to_disk`` Arrow directory or parquet directory."""
    split: str = "train"
    image_column: str = "image"
    """Column holding the image (PIL image, ``{"bytes": ..., "path": ...}``, or file path str)."""
    branches_column: Optional[str] = None
    """Column holding ``[{"style": str, "text": str}, ...]``. Mutually exclusive with
    :attr:`caption_column`."""
    caption_column: Optional[str] = None
    """Single text column to emit behind :attr:`style`. Mutually exclusive with
    :attr:`branches_column`."""
    style: Optional[str] = None
    """Bare style tag (``"<style>:"``) used with :attr:`caption_column` (or as fallback when a
    branch omits ``style``)."""
    keep_rows_path: Optional[str] = None
    """Optional JSON ``{"prepared_rows": N, "rows": [...]}`` restricting training to selected row
    indices."""
    annotation_sampling: AnnotationSampling = "documents"
    """How multi-branch rows are encoded: ``"documents"``, ``"sequence"``, ``"all"`` (branched
    prefix sharing), or ``"one"``."""
    max_turns_per_doc: Optional[int] = None
    max_crops: int = 8
    p_high_res: float = 0.0
    high_res_max_crops: int = 24
    max_sequence_length: Optional[int] = None
    loss_token_weighting: str = "none"
    message_weight: Optional[float] = None
    token_ids: Molmo2TokenIds = field(default_factory=Molmo2TokenIds)
    message_format: SftMessageFormat = "document"
    seed: int = 0

    def validate(self) -> None:
        if not self.dataset_path:
            raise OLMoConfigurationError("dataset_path must point at a dataset directory")
        validate_sft_message_format(self.message_format)
        validate_annotation_sampling(self.annotation_sampling, self.loss_token_weighting)
        validate_max_turns_per_doc(self.max_turns_per_doc, self.annotation_sampling)
        if (self.branches_column is not None) == (self.caption_column is not None):
            raise OLMoConfigurationError("Set exactly one of branches_column or caption_column")
        if self.branches_column is not None and not self.branches_column.strip():
            raise OLMoConfigurationError("branches_column must be non-empty when set")
        if self.caption_column is not None:
            if not self.caption_column.strip():
                raise OLMoConfigurationError("caption_column must be non-empty when set")
            if not self.style or not self.style.strip():
                raise OLMoConfigurationError("style must be non-empty when caption_column is set")
        validate_crop_config(self.max_crops, self.p_high_res, self.high_res_max_crops)

    def build(self, tokenizer) -> "BranchedImageTextDataset":
        self.validate()
        return BranchedImageTextDataset(self, tokenizer)


class BranchedImageTextDataset(EpochSeededExamples):
    """Map-style dataset for single-image single- or multi-branch corpora."""

    def __init__(self, config: BranchedImageTextDatasetConfig, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        if os.path.isfile(os.path.join(config.dataset_path, BATCH_INDEX)):
            self._data: Any = IndexedArrow(config.dataset_path)
        else:
            self._data = load_hf_dataset(config.dataset_path, split=config.split)
        cols = set(self._data.column_names)
        if config.image_column not in cols:
            raise OLMoConfigurationError(
                f"{config.dataset_path!r} lacks image column {config.image_column!r} (has {sorted(cols)})"
            )
        target_col = config.branches_column or config.caption_column
        assert target_col is not None
        if target_col not in cols:
            raise OLMoConfigurationError(
                f"{config.dataset_path!r} lacks target column {target_col!r} (has {sorted(cols)})"
            )
        self._keep: Optional[np.ndarray] = (
            load_keep_rows(config.keep_rows_path, len(self._data), config.dataset_path)
            if config.keep_rows_path is not None
            else None
        )
        self._warned = 0
        log.info(
            "BranchedImageText (%s): %d / %d rows (layout=%s)",
            config.dataset_path,
            len(self),
            len(self._data),
            config.annotation_sampling,
        )

    def __len__(self) -> int:
        return len(self._data) if self._keep is None else len(self._keep)

    def _extract_turns(self, row: Dict[str, Any]) -> List[Tuple[str, str]]:
        cfg = self.config
        if cfg.caption_column is not None:
            assert cfg.style is not None
            text = str(row.get(cfg.caption_column) or "").strip()
            if not text:
                raise ValueError("empty caption")
            return [(style_tag_prompt(cfg.style.strip()), text)]
        assert cfg.branches_column is not None
        raw_branches = row.get(cfg.branches_column) or []
        turns: List[Tuple[str, str]] = []
        for branch in raw_branches:
            style = str(branch.get("style") or cfg.style or "").strip()
            text = str(branch.get("text") or "").strip()
            if not style or not text:
                continue
            turns.append((style_tag_prompt(style), text))
        if not turns:
            raise ValueError("no non-empty branches")
        return turns

    def _build(self, index: int, epoch: Optional[int] = None) -> Dict[str, np.ndarray]:
        cfg = self.config
        row_idx = index if self._keep is None else int(self._keep[index])
        row = self._data[row_idx]
        rng = self.epoch_rng(index, epoch)
        image = decode_pil_image(row[cfg.image_column])
        turns = self._extract_turns(row)
        if cfg.annotation_sampling == "one" and len(turns) > 1:
            k = select_annotation(cfg.seed, index, self.resolve_epoch(epoch), len(turns))
            turns = [turns[k]]
        seq = encode_sft_example(
            self.tokenizer,
            image,
            turns,
            max_crops=cfg.max_crops,
            p_high_res=cfg.p_high_res,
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

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        return get_example_with_skip(self, index, len(self))
