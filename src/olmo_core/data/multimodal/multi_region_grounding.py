"""Reusable single-image multi-region grounding dataset for 2D boxes, GUI elements, and region captions.

Covers v9 Pillar 5/6/7 corpora (Visual Genome regions, Objects365-2020, RefCOCO/+/g,
VGPhraseCut attributes, GroundCUA, OS-Atlas AMEX, WidgetCap, UIBert, AndroidWorld,
GUIAct web-single, GUIEnv, MolmoWeb2 grounding, RefSpatial, RoboPoint, cap-region-points)
with a single shared image prefix and epoch-seeded region subsampling.

Expected prepared Arrow schema:
  - ``id``: string
  - ``image``: binary bytes, PIL image, or path on disk (e.g. Objects365 JPEG path)
  - ``regions``: list of structs with fields:
      - ``task``: ``"box"`` | ``"gui_box"`` | ``"gui_point"`` | ``"point"`` | ``"region_caption"``
      - ``label``: string (phrase / class name / UI element description)
      - ``boxes``: list of ``[x1, y1, x2, y2]`` normalized in ``[0, 1]`` (empty for point-only)
      - ``points``: list of ``[x, y]`` normalized in ``[0, 1]`` (empty for box-only)
      - ``prompt``: optional explicit prompt override (empty string -> sample from task prompt pool)
      - ``text``: optional explicit target override (empty string -> format with ``coord_format``)
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from olmo_core.config import Config
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from .dataset_compat import BATCH_INDEX, IndexedArrow
from .grounding import (
    BOX_PROMPTS,
    GUI_GROUNDING_PROMPTS,
    POINTING_PROMPTS,
    REGION_CAPTION_PROMPTS,
    boxes_answer,
    format_coord,
    pointing_answer,
    validate_coord_format,
)
from .message_sequence import encode_sft_example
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
    "MultiRegionGroundingDatasetConfig",
    "MultiRegionGroundingDataset",
]

log = logging.getLogger(__name__)


def _format_box_prompt_coords(
    box: Sequence[float], *, coord_format: str = "html-v2"
) -> str:
    max_val = 999 if coord_format == "spaced_digits" else 1000
    x1 = min(max(round(1000.0 * min(float(box[0]), float(box[2]))), 0), max_val)
    y1 = min(max(round(1000.0 * min(float(box[1]), float(box[3]))), 0), max_val)
    x2 = min(max(round(1000.0 * max(float(box[0]), float(box[2]))), x1), max_val)
    y2 = min(max(round(1000.0 * max(float(box[1]), float(box[3]))), y1), max_val)
    return (
        f"[{format_coord(x1, coord_format)}, {format_coord(y1, coord_format)}, "
        f"{format_coord(x2, coord_format)}, {format_coord(y2, coord_format)}]"
    )


@dataclass
class MultiRegionGroundingDatasetConfig(Config):
    """Configuration for :class:`MultiRegionGroundingDataset`."""

    dataset_path: str
    split: str = "train"
    image_column: str = "image"
    regions_column: str = "regions"
    max_crops: int = 8
    p_high_res: float = 0.0
    high_res_max_crops: int = 24
    max_sequence_length: int = 4096
    max_regions_per_image: Optional[int] = 10
    coord_format: str = "html-v2"
    gui_emit_center_point: bool = False
    reverse_region_caption_prob: float = 0.0
    loss_token_weighting: str = "none"
    message_weight: Optional[float] = None
    message_format: SftMessageFormat = "document"
    annotation_sampling: AnnotationSampling = "sequence"
    max_turns_per_doc: Optional[int] = None
    seed: int = 0
    keep_rows_path: Optional[str] = None
    token_ids: Molmo2TokenIds = field(default_factory=Molmo2TokenIds, repr=False)

    def __post_init__(self) -> None:
        validate_sft_message_format(self.message_format)
        validate_annotation_sampling(self.annotation_sampling, self.loss_token_weighting)
        validate_max_turns_per_doc(self.max_turns_per_doc, self.annotation_sampling)
        validate_crop_config(self.max_crops, self.p_high_res, self.high_res_max_crops)
        validate_coord_format(self.coord_format)
        if self.max_regions_per_image is not None and self.max_regions_per_image < 1:
            raise OLMoConfigurationError(
                f"max_regions_per_image must be >= 1 or None, got {self.max_regions_per_image!r}"
            )
        if not (0.0 <= self.reverse_region_caption_prob <= 1.0):
            raise OLMoConfigurationError(
                f"reverse_region_caption_prob must be in [0, 1], got {self.reverse_region_caption_prob!r}"
            )

    def build(self, tokenizer) -> "MultiRegionGroundingDataset":
        return MultiRegionGroundingDataset(self, tokenizer)


class MultiRegionGroundingDataset(EpochSeededExamples):
    """Map-style dataset for single-image multi-region 2D box, GUI, point, and region-caption tasks."""

    def __init__(self, config: MultiRegionGroundingDatasetConfig, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        if os.path.isfile(os.path.join(config.dataset_path, BATCH_INDEX)):
            self._data: Any = IndexedArrow(config.dataset_path)
        else:
            self._data = load_hf_dataset(config.dataset_path, split=config.split)
        cols = set(self._data.column_names)
        for req in (config.image_column, config.regions_column):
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
            "MultiRegionGrounding (%s): %d / %d rows (max_regions=%s, coord_format=%s)",
            config.dataset_path,
            len(self),
            len(self._data),
            config.max_regions_per_image,
            config.coord_format,
        )

    def __len__(self) -> int:
        return len(self._data) if self._keep is None else len(self._keep)

    def _region_to_turn(
        self, region: Dict[str, Any], rng: np.random.RandomState
    ) -> Optional[Tuple[str, str]]:
        cfg = self.config
        task = str(region.get("task") or "box").strip()
        label = str(region.get("label") or "").strip()
        explicit_prompt = str(region.get("prompt") or "").strip()
        explicit_text = str(region.get("text") or "").strip()
        boxes = region.get("boxes") or []
        points = region.get("points") or []

        if explicit_prompt and explicit_text:
            return (explicit_prompt, explicit_text)

        if task == "region_caption" or (
            task == "box"
            and len(boxes) == 1
            and label
            and cfg.reverse_region_caption_prob > 0.0
            and rng.random() < cfg.reverse_region_caption_prob
        ):
            if not boxes or not (explicit_text or label):
                return None
            box_str = _format_box_prompt_coords(boxes[0], coord_format=cfg.coord_format)
            tmpl = REGION_CAPTION_PROMPTS[int(rng.randint(len(REGION_CAPTION_PROMPTS)))]
            prompt = explicit_prompt or tmpl.format(box=box_str)
            return (prompt, explicit_text or label)

        if task in ("point", "gui_point"):
            if not label and not explicit_prompt:
                return None
            pts = points
            if not pts and boxes:
                pts = [[(float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5] for b in boxes]
            if not pts:
                return None
            pool = GUI_GROUNDING_PROMPTS if task == "gui_point" else POINTING_PROMPTS
            prompt = explicit_prompt or pool[int(rng.randint(len(pool)))].format(label=label)
            ans = explicit_text or pointing_answer(
                pts, label or "element", "gui_point" if task == "gui_point" else "pointing",
                coord_format=cfg.coord_format,
            )
            return (prompt, ans)

        if task in ("gui_box", "box"):
            if not label and not explicit_prompt:
                return None
            if not boxes and not explicit_text:
                return None
            pool = GUI_GROUNDING_PROMPTS if task == "gui_box" else BOX_PROMPTS
            prompt = explicit_prompt or pool[int(rng.randint(len(pool)))].format(label=label)
            if task == "gui_box" and cfg.gui_emit_center_point and boxes and not explicit_text:
                pts = [[(float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5] for b in boxes]
                ans = pointing_answer(pts, label, "gui_point", coord_format=cfg.coord_format)
            else:
                ans = explicit_text or boxes_answer(boxes, label, coord_format=cfg.coord_format)
            return (prompt, ans)

        return None

    def _extract_turns(
        self, row: Dict[str, Any], rng: np.random.RandomState
    ) -> List[Tuple[str, str]]:
        cfg = self.config
        regions = list(row.get(cfg.regions_column) or [])
        if not regions:
            raise ValueError("empty regions")
        if cfg.max_regions_per_image is not None and len(regions) > cfg.max_regions_per_image:
            chosen = rng.choice(len(regions), size=cfg.max_regions_per_image, replace=False)
            regions = [regions[int(i)] for i in chosen]
        turns: List[Tuple[str, str]] = []
        for reg in regions:
            t = self._region_to_turn(reg, rng)
            if t is not None and t[0] and t[1]:
                turns.append(t)
        if not turns:
            raise ValueError("no valid region turns")
        return turns

    def _build(self, index: int, epoch: Optional[int] = None) -> Dict[str, np.ndarray]:
        cfg = self.config
        row_idx = index if self._keep is None else int(self._keep[index])
        row = self._data[row_idx]
        rng = self.epoch_rng(index, epoch)
        image = decode_pil_image(row[cfg.image_column])
        turns = self._extract_turns(row, rng)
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
