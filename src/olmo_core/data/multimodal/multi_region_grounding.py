"""Reusable single-image multi-region grounding dataset for 2D boxes, GUI elements, and region captions.

Covers v9 Pillar 1/5/6/7 corpora (DocLayNet layout+region OCR, Visual Genome regions,
Objects365-2020, RefCOCO/+/g, VGPhraseCut attributes, GroundCUA, OS-Atlas AMEX, WidgetCap,
UIBert, AndroidWorld, GUIAct web-single, GUIEnv, MolmoWeb2 grounding, RefSpatial, RoboPoint,
cap-region-points) with a single shared image prefix and epoch-seeded region subsampling.

Expected prepared Arrow schema:
  - ``id``: string
  - ``image``: binary bytes, PIL image, or path on disk (e.g. Objects365 JPEG path)
  - ``regions``: list of structs with fields:
      - ``task``: one of:
          * ``"box"``: exhaustive 2D box detection (``BOX_PROMPTS``)
          * ``"box_non_exhaustive"``: non-exhaustive 2D box grounding (``NON_EXHAUSTIVE_BOX_PROMPTS``)
          * ``"ref_object"``: pooled referring expressions for one object (expressions joined by ``\\n``
            in ``label``; one expression sampled per epoch)
          * ``"gui_interactive"`` / ``"gui_box"``: interactive UI controls; per-turn coin flip with
            :attr:`MultiRegionGroundingDatasetConfig.gui_point_prob` where click prompts emit
            ``<points>`` (box centers) and box prompts emit ``<boxes>``
          * ``"gui_text"``: static on-screen text targets; same per-turn click-vs-box split with
            text-specific prompts (never "interactive element")
          * ``"gui_ocr"`` / ``"region_ocr"``: box-to-text OCR (``GUI_OCR_BOX_PROMPTS``)
          * ``"sentence_point"``: full-sentence description -> single/few points (``SENTENCE_POINTING_PROMPTS``,
            short ``"region"`` tag label)
          * ``"point"`` / ``"gui_point"``: direct pointing
          * ``"region_caption"``: box -> descriptive caption (``REGION_CAPTION_PROMPTS``)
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from olmo_core.config import Config
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from .dataset_compat import BATCH_INDEX, IndexedArrow
from .grounding import (
    BOX_PROMPTS,
    GUI_BOX_INTERACTIVE_PROMPTS,
    GUI_BOX_TEXT_PROMPTS,
    GUI_CLICK_INTERACTIVE_PROMPTS,
    GUI_CLICK_TEXT_PROMPTS,
    GUI_OCR_BOX_PROMPTS,
    NON_EXHAUSTIVE_BOX_PROMPTS,
    POINTING_PROMPTS,
    REGION_CAPTION_PROMPTS,
    SENTENCE_POINTING_PROMPTS,
    boxes_answer,
    format_box_inline,
    format_point_inline,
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


def _box_centers(boxes: List[List[float]]) -> List[List[float]]:
    return [
        [(float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5]
        for b in boxes
        if len(b) >= 4
    ]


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
    gui_point_prob: float = 0.7
    """Per-turn probability that a GUI grounding turn asks for click point(s) (``<points>`` at box
    center) using click prompts instead of bounding box(es) (``<boxes>``) using box prompts. The
    prompt unambiguously specifies the output format."""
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
        if not (0.0 <= self.gui_point_prob <= 1.0):
            raise OLMoConfigurationError(
                f"gui_point_prob must be in [0, 1], got {self.gui_point_prob!r}"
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
            "MultiRegionGrounding (%s): %d / %d rows (max_regions=%s, coord_format=%s, gui_point_prob=%.2f)",
            config.dataset_path,
            len(self),
            len(self._data),
            config.max_regions_per_image,
            config.coord_format,
            config.gui_point_prob,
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

        # Box-to-text OCR (GUIEnv bbox2text, DocLayNet region OCR) — dedicated OCR prompt pool.
        if task in ("gui_ocr", "region_ocr"):
            if not boxes or not (explicit_text or label):
                return None
            box_str = format_box_inline(boxes[0], coord_format=cfg.coord_format)
            if explicit_prompt:
                prompt = explicit_prompt.replace("{box}", box_str)
            else:
                tmpl = GUI_OCR_BOX_PROMPTS[int(rng.randint(len(GUI_OCR_BOX_PROMPTS)))]
                prompt = tmpl.format(box=box_str)
            return (prompt, explicit_text or label)

        if explicit_prompt and explicit_text:
            prompt = explicit_prompt
            if boxes:
                if "{box}" in prompt:
                    prompt = prompt.replace(
                        "{box}", format_box_inline(boxes[0], coord_format=cfg.coord_format)
                    )
                for i, b in enumerate(boxes):
                    tok = f"{{box{i}}}"
                    if tok in prompt:
                        prompt = prompt.replace(tok, format_box_inline(b, coord_format=cfg.coord_format))
            if points:
                if "{pt}" in prompt:
                    prompt = prompt.replace(
                        "{pt}", format_point_inline(points[0], coord_format=cfg.coord_format)
                    )
                for i, p in enumerate(points):
                    tok = f"{{pt{i}}}"
                    if tok in prompt:
                        prompt = prompt.replace(
                            tok, format_point_inline(p, coord_format=cfg.coord_format)
                        )
            return (prompt, explicit_text)

        # Pooled referring object (RefCOCO/+/g): pick ONE expression per object per epoch.
        if task == "ref_object":
            exprs = [e.strip() for e in label.split("\n") if e.strip()]
            if not exprs or not boxes:
                return None
            expr = exprs[int(rng.randint(len(exprs)))]
            if cfg.reverse_region_caption_prob > 0.0 and rng.random() < cfg.reverse_region_caption_prob:
                box_str = format_box_inline(boxes[0], coord_format=cfg.coord_format)
                tmpl = REGION_CAPTION_PROMPTS[int(rng.randint(len(REGION_CAPTION_PROMPTS)))]
                return (tmpl.format(box=box_str), expr)
            tmpl = NON_EXHAUSTIVE_BOX_PROMPTS[int(rng.randint(len(NON_EXHAUSTIVE_BOX_PROMPTS)))]
            return (tmpl.format(label=expr), boxes_answer(boxes, expr, coord_format=cfg.coord_format))

        # Descriptive box-to-caption (DCI regions, reverse VG regions, etc.).
        if task == "region_caption" or (
            task in ("box", "box_non_exhaustive")
            and len(boxes) == 1
            and label
            and cfg.reverse_region_caption_prob > 0.0
            and rng.random() < cfg.reverse_region_caption_prob
        ):
            if not boxes or not (explicit_text or label):
                return None
            box_str = format_box_inline(boxes[0], coord_format=cfg.coord_format)
            if explicit_prompt:
                prompt = explicit_prompt.replace("{box}", box_str)
            else:
                tmpl = REGION_CAPTION_PROMPTS[int(rng.randint(len(REGION_CAPTION_PROMPTS)))]
                prompt = tmpl.format(box=box_str)
            return (prompt, explicit_text or label)

        # Sentence-description pointing (cap_region_points): dedicated sentence prompts + short tag.
        if task == "sentence_point":
            if not label and not explicit_prompt:
                return None
            pts = points or _box_centers(boxes)
            if not pts:
                return None
            prompt = explicit_prompt or SENTENCE_POINTING_PROMPTS[
                int(rng.randint(len(SENTENCE_POINTING_PROMPTS)))
            ].format(label=label)
            ans = explicit_text or pointing_answer(
                pts, "region", "pointing", coord_format=cfg.coord_format
            )
            return (prompt, ans)

        # Direct pointing (RefSpatial, RoboPoint, explicit gui_point).
        if task in ("point", "gui_point"):
            if not label and not explicit_prompt:
                return None
            pts = points or _box_centers(boxes)
            if not pts:
                return None
            pool = GUI_CLICK_INTERACTIVE_PROMPTS if task == "gui_point" else POINTING_PROMPTS
            prompt = explicit_prompt or pool[int(rng.randint(len(pool)))].format(label=label)
            ans = explicit_text or pointing_answer(
                pts,
                label or "target",
                "gui_point" if task == "gui_point" else "pointing",
                coord_format=cfg.coord_format,
            )
            return (prompt, ans)

        # GUI grounding (interactive controls vs static text): prompt strictly decides <points> vs <boxes>.
        if task in ("gui_interactive", "gui_box", "gui_text"):
            if not label and not explicit_prompt:
                return None
            if not boxes and not explicit_text:
                return None
            is_text = task == "gui_text"
            emit_point = (not explicit_text) and (rng.random() < cfg.gui_point_prob)
            if emit_point:
                pts = points or _box_centers(boxes)
                if not pts:
                    return None
                pool = GUI_CLICK_TEXT_PROMPTS if is_text else GUI_CLICK_INTERACTIVE_PROMPTS
                prompt = explicit_prompt or pool[int(rng.randint(len(pool)))].format(label=label)
                ans = pointing_answer(pts, label, "gui_point", coord_format=cfg.coord_format)
                return (prompt, ans)
            pool = GUI_BOX_TEXT_PROMPTS if is_text else GUI_BOX_INTERACTIVE_PROMPTS
            prompt = explicit_prompt or pool[int(rng.randint(len(pool)))].format(label=label)
            ans = explicit_text or boxes_answer(boxes, label, coord_format=cfg.coord_format)
            return (prompt, ans)

        # Exhaustive ("box") and non-exhaustive ("box_non_exhaustive") 2D box grounding.
        if task in ("box", "box_non_exhaustive"):
            if not label and not explicit_prompt:
                return None
            if not boxes and not explicit_text:
                return None
            pool = NON_EXHAUSTIVE_BOX_PROMPTS if task == "box_non_exhaustive" else BOX_PROMPTS
            prompt = explicit_prompt or pool[int(rng.randint(len(pool)))].format(label=label)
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
