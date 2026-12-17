"""Single-image single- or multi-branch image-to-text dataset.

Reads a saved HuggingFace Arrow dataset (or parquet directory) where each row carries one
image (embedded bytes, PIL image, or path on disk) and either:

* a list of ``{"style": ..., "text": ...}`` branches in
  :attr:`BranchedImageTextDatasetConfig.branches_column`, or
* a single text column :attr:`BranchedImageTextDatasetConfig.caption_column` emitted behind a
  bare ``"<style>:"`` tag.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from olmo_core.config import Config
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from .dataset_compat import BATCH_INDEX, IndexedArrow
from .grounding import format_box_inline, format_point_inline, validate_coord_format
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
    "fix_sparsetables_html",
    "is_derived_mark_chart_code",
]

log = logging.getLogger(__name__)

_ROW_RE = re.compile(r"(<tr[^>]*>)(.*?)(</tr>)", re.S | re.I)
_CELL_RE = re.compile(r"<(t[dh])([^>]*)>(.*?)</t[dh]>", re.S | re.I)
_COLSPAN_RE = re.compile(r'colspan\s*=\s*["\']?(\d+)["\']?', re.I)
_ROWSPAN_RE = re.compile(r'rowspan\s*=\s*["\']?(\d+)["\']?', re.I)
_HTML_TAG_RE = re.compile(r"<[^>]+>")

_HISTOGRAM_CHART_CODE_RE = re.compile(
    r"\b(?:histplot|distplot|geom_histogram)\s*\("
    r"|\.(?:hist)\s*\("
    r"|\b(?:go|graph_objects)\.Histogram\s*\("
    r"|\bpx\.histogram\s*\("
    r"|\b(?:np|numpy)\.histogram\s*\("
    r"|\bkind\s*=\s*['\"]hist['\"]",
    re.IGNORECASE,
)

_KDE_CHART_CODE_RE = re.compile(
    r"\b(?:kdeplot|gaussian_kde|KernelDensity|create_distplot|geom_density)\b"
    r"|\.(?:kde|density)\s*\("
    r"|\bkind\s*=\s*['\"](?:kde|density)['\"]",
    re.IGNORECASE,
)

_OVERLAY_POINTS_RE = re.compile(
    r"\b(?:scatter|rugplot|stripplot|swarmplot|geom_point|geom_rug|jitter)\b"
    r"|\brug\s*=\s*True\b"
    r"|\bmarker\s*=",
    re.IGNORECASE,
)

# Visual audit (20 histograms + 20 pure-KDE charts): chart_csv is systematically wrong/fabricated
# on histograms (wrong bins/counts) and pure KDEs (fabricated density grids or un-derivable raw
# rows), whereas chart_summary describes the drawn chart accurately (~16/20 hist, ~20/20 KDE).
# Drop chart_csv only; keep chart_code and chart_summary.
_DERIVED_CHART_DROPPED_STYLES = frozenset({"chart_csv"})


def _cell_spans(attr: str) -> Tuple[int, int]:
    cm = _COLSPAN_RE.search(attr)
    rm = _ROWSPAN_RE.search(attr)
    return (int(cm.group(1)) if cm else 1, int(rm.group(1)) if rm else 1)


def fix_sparsetables_html(html: str) -> str:
    """Repair Nemotron SparseTables 2-D merged-cell HTML into valid standard rectangular HTML.

    The SparseTables generator emits an extra empty ``<td colspan="C"></td>`` placeholder in each
    covered row below every 2-D merged cell (``colspan > 1`` and ``rowspan > 1``), making 81.5%
    of tables non-rectangular under standard HTML table semantics. Stripping those exact covered
    empty placeholders yields 100% valid rectangular HTML across the entire 36,871-row corpus.
    """
    low = html.lower()
    if "rowspan" not in low or "colspan" not in low:
        return html
    occ: set[Tuple[int, int]] = set()
    expect: Dict[Tuple[int, int], int] = {}
    row_idx = 0

    def _fix_row(match: re.Match) -> str:
        nonlocal row_idx
        ri = row_idx
        row_idx += 1
        open_tr, inner, close_tr = match.group(1), match.group(2), match.group(3)
        col = 0
        out_parts: List[str] = []
        last_end = 0
        for cm in _CELL_RE.finditer(inner):
            cs, rs = _cell_spans(cm.group(2))
            while (ri, col) in occ:
                col += 1
            body_txt = _HTML_TAG_RE.sub("", cm.group(3)).strip()
            if (ri, col) in expect and cs == expect[(ri, col)] and rs == 1 and not body_txt:
                out_parts.append(inner[last_end : cm.start()])
                last_end = cm.end()
                col += cs
                continue
            out_parts.append(inner[last_end : cm.end()])
            last_end = cm.end()
            if rs > 1:
                if cs == 1:
                    for dr in range(1, rs):
                        occ.add((ri + dr, col))
                else:
                    for dr in range(1, rs):
                        expect[(ri + dr, col)] = cs
            col += cs
        out_parts.append(inner[last_end:])
        return open_tr + "".join(out_parts) + close_tr

    return _ROW_RE.sub(_fix_row, html)


def is_derived_mark_chart_code(code: str) -> bool:
    """Return whether plotting code draws a histogram or a pure KDE/density chart (with no overlaid
    raw points) whose ``chart_csv`` target cannot be faithfully read from the rendered image.

    Swarm, strip, box, violin, errorbar, heatmap, and contour charts are NOT flagged (visual audit
    verified their CSVs match the drawn marks).
    """
    if not code:
        return False
    if _HISTOGRAM_CHART_CODE_RE.search(code):
        return True
    if _KDE_CHART_CODE_RE.search(code) and not _OVERLAY_POINTS_RE.search(code):
        return True
    return False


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
    fix_sparsetables_merged_cells: bool = False
    """Strip Nemotron SparseTables extra empty ``<td colspan=N></td>`` placeholders under 2-D
    ``rowspan>1 & colspan>1`` cells via :func:`fix_sparsetables_html`."""
    drop_derived_chart_csv_summary: bool = False
    """On multi-branch chart rows whose ``chart_code`` branch draws a histogram or pure-KDE chart
    (:func:`is_derived_mark_chart_code`), drop ``chart_csv`` while keeping ``chart_code`` and
    ``chart_summary``."""
    annotation_sampling: AnnotationSampling = "documents"
    """How multi-branch rows are encoded: ``"documents"``, ``"sequence"``, ``"all"`` (branched
    prefix sharing), or ``"one"``."""
    max_turns_per_doc: Optional[int] = None
    max_branches_per_example: Optional[int] = None
    """Optional epoch-seeded cap on how many branches are drawn per row (e.g. for dense region
    corpora like DCI that store all eligible regions)."""
    coord_format: str = "html-v2"
    """Coordinate encoding applied to any structured ``boxes`` / ``points`` placeholders
    (``{box0}``, ``{pt0}``, ...) carried by branch dicts."""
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
        validate_coord_format(self.coord_format)
        if self.max_branches_per_example is not None and self.max_branches_per_example < 1:
            raise OLMoConfigurationError(
                f"max_branches_per_example must be >= 1 or None, got {self.max_branches_per_example!r}"
            )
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

    def _render_branch_coords(self, branch: Dict[str, Any], s: str) -> str:
        if "{" not in s:
            return s
        boxes = branch.get("boxes")
        points = branch.get("points")
        if boxes is None and points is None:
            raw_meta = branch.get("meta_json")
            if raw_meta:
                meta = json.loads(raw_meta) if isinstance(raw_meta, str) else raw_meta
                if isinstance(meta, dict):
                    boxes = meta.get("boxes")
                    points = meta.get("points")
        fmt = self.config.coord_format
        if boxes:
            for i, b in enumerate(boxes):
                token = f"{{box{i}}}"
                if token in s:
                    s = s.replace(token, format_box_inline(b, coord_format=fmt))
        if points:
            for i, p in enumerate(points):
                token = f"{{pt{i}}}"
                if token in s:
                    s = s.replace(token, format_point_inline(p, coord_format=fmt))
        return s

    def _extract_turns(
        self, row: Dict[str, Any], rng: Optional[np.random.RandomState] = None
    ) -> List[Tuple[str, str]]:
        cfg = self.config
        if cfg.caption_column is not None:
            assert cfg.style is not None
            text = str(row.get(cfg.caption_column) or "").strip()
            if cfg.fix_sparsetables_merged_cells and text:
                text = fix_sparsetables_html(text).strip()
            if not text:
                raise ValueError("empty caption")
            return [(style_tag_prompt(cfg.style.strip()), text)]
        assert cfg.branches_column is not None
        raw_branches = list(row.get(cfg.branches_column) or [])
        drop_derived = False
        if cfg.drop_derived_chart_csv_summary:
            for branch in raw_branches:
                b_style = str(branch.get("style") or cfg.style or "").strip()
                if b_style == "chart_code" and is_derived_mark_chart_code(
                    str(branch.get("text") or "")
                ):
                    drop_derived = True
                    break
        if (
            cfg.max_branches_per_example is not None
            and len(raw_branches) > cfg.max_branches_per_example
            and rng is not None
        ):
            # Always keep whole-image summary/dense_caption branches first, subsample the rest.
            pinned = [
                b for b in raw_branches if str(b.get("style") or "") in ("image_caption", "dense_caption")
            ]
            rest = [
                b for b in raw_branches if str(b.get("style") or "") not in ("image_caption", "dense_caption")
            ]
            rem = max(0, cfg.max_branches_per_example - len(pinned))
            if rem < len(rest):
                chosen = rng.choice(len(rest), size=rem, replace=False)
                rest = [rest[int(i)] for i in sorted(chosen)]
            raw_branches = pinned[: cfg.max_branches_per_example] + rest

        turns: List[Tuple[str, str]] = []
        for branch in raw_branches:
            style = str(branch.get("style") or cfg.style or "").strip()
            text = str(branch.get("text") or "").strip()
            prompt = str(branch.get("prompt") or "").strip()
            if (not style and not prompt) or not text:
                continue
            if drop_derived and style in _DERIVED_CHART_DROPPED_STYLES:
                continue
            if cfg.fix_sparsetables_merged_cells:
                text = fix_sparsetables_html(text).strip()
                if not text:
                    continue
            prompt = self._render_branch_coords(branch, prompt)
            text = self._render_branch_coords(branch, text)
            if prompt:
                user_msg = f"{style_tag_prompt(style)} {prompt}" if style else prompt
            else:
                user_msg = style_tag_prompt(style)
            turns.append((user_msg, text))
        if not turns:
            raise ValueError("no non-empty branches")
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
