"""MMFineReason-SFT multimodal reasoning SFT dataset.

Reads ``OpenDataArena/MMFineReason-SFT-586K-Qwen3-VL-235B-Thinking`` (and its siblings, e.g.
the 123K subset or the unfiltered 1.8M parent) — the difficulty-filtered "hardest 33%" of
MMFineReason, where a 4B thinking model fails at least once out of four attempts, annotated
with long-form chain-of-thought from Qwen3-VL-235B-A22B-Thinking.

Each row is one image + one question + one answer, so every example is a single-turn
conversation over an image prefix, assembled by
:func:`~olmo_core.data.multimodal.message_sequence.encode_sft_example` (the same qwen3
layout as every other stage-2 source: no BOS, image block inside the user turn).

**Supervision target.** The answer column (``original_answer`` by default) comes in two
shapes, roughly half the corpus each:

* ``<think>…</think><answer>…</answer>`` — a private reasoning trace followed by the
  user-facing answer. Only the ``<answer>`` content is supervised; the trace is dropped
  (it is ~2/3 of the raw characters, and training on it would teach the model to emit
  reasoning it was not asked for).
* plain prose with no tags — supervised in full.

See :func:`extract_answer_text` for the exact rule, including malformed-tag fallbacks.

.. note::
    ``question`` carries an inline ``<image>`` marker (always exactly one). It is stripped
    and the image is supplied as an explicit token block instead — see
    :func:`~olmo_core.data.multimodal.sft_common.strip_image_placeholders`.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

import numpy as np

from olmo_core.config import Config
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from .message_sequence import encode_sft_example
from .sft_common import (
    EpochSeededExamples,
    SftMessageFormat,
    decode_pil_image,
    get_example_with_skip,
    load_hf_dataset,
    sft_example_rng,
    strip_image_placeholders,
    truncate_for_format,
    validate_crop_config,
    validate_sft_message_format,
)

__all__ = [
    "MMFineReasonDatasetConfig",
    "MMFineReasonDataset",
    "extract_answer_text",
    "format_thinking_answer",
]

log = logging.getLogger(__name__)

DATA_PATH = (
    "/weka/oe-training-default/mm-olmo/hf_datasets/"
    "OpenDataArena___MMFineReason-SFT-586K-Qwen3-VL-235B-Thinking/data"
)
"""Default location of the parquet shards on weka."""

ThinkMode = Literal["strip", "keep"]

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_THINK_SPLIT_RE = re.compile(r"^\s*<think>(.*?)</think>(.*)$", re.DOTALL)
_STRAY_TAGS_RE = re.compile(r"</?(?:think|answer)>", re.IGNORECASE)
_ANSWER_TAG_ONLY_RE = re.compile(r"</?answer\s*>", re.IGNORECASE)


def format_thinking_answer(raw: Optional[str]) -> str:
    """Format a raw ``<think>...</think>...`` response into exact Olmo 3.5 C18 text-SFT format:
    ``<think>{trace}\\n</think>\\n\\n{clean_answer}`` with Qwen ``<answer>`` tags stripped.

    Returns ``""`` on malformed, unclosed, nested, or empty responses so the loader skips them.
    """
    if not raw:
        return ""
    m = _THINK_SPLIT_RE.match(raw)
    if not m:
        return ""
    trace = _ANSWER_TAG_ONLY_RE.sub("", m.group(1)).strip()
    post = _ANSWER_TAG_ONLY_RE.sub("", m.group(2)).strip()
    if not trace or not post:
        return ""
    if "<think>" in trace or "</think>" in trace or "<think>" in post or "</think>" in post:
        return ""
    return f"<think>{trace}\n</think>\n\n{post}"


def extract_answer_text(raw: Optional[str]) -> str:
    """Extract the user-facing supervision target from a raw MMFineReason answer.

    The rule, in order:

    1. If one or more well-formed ``<answer>…</answer>`` blocks are present, return the
       contents of the **last** one. (Last, not first, so a reasoning trace that merely
       *mentions* ``<answer>`` cannot hijack the result.)
    2. Otherwise drop any ``<think>…</think>`` block and return the remaining text — this is
       the common no-tag case, where the whole answer is the target.
    3. Any leftover unpaired ``<think>`` / ``<answer>`` tag is removed so stray markup never
       reaches the loss.

    :param raw: The raw answer text (``None`` / empty is allowed).

    :returns: The supervision text, stripped. Empty if nothing survives, which the dataset
        treats as an unusable row.
    """
    if not raw:
        return ""
    blocks = _ANSWER_RE.findall(raw)
    for block in reversed(blocks):
        text = block.strip()
        if text:
            return _STRAY_TAGS_RE.sub("", text).strip()
    cleaned = _THINK_RE.sub("", raw)
    return _STRAY_TAGS_RE.sub("", cleaned).strip()


@dataclass
class MMFineReasonDatasetConfig(Config):
    """Configuration for :class:`MMFineReasonDataset`."""

    dataset_path: str = DATA_PATH
    """Parquet shard directory / glob / file, or a ``save_to_disk`` Arrow directory."""

    split: str = "train"

    question_column: str = "question"
    """Column holding the prompt."""

    answer_column: str = "original_answer"
    """Column holding the direct supervision target when ``think='strip'``."""

    thinking_answer_column: str = "qwen3vl_235b_thinking_response"
    """Column holding the ``<think>...</think>...`` target when ``think='keep'``."""

    think: ThinkMode = "strip"
    """``'strip'`` supervises direct answers only; ``'keep'`` formats ``<think>`` traces in
    exact Olmo 3.5 C18 text-SFT format."""

    image_column: str = "image"

    sources: Optional[List[str]] = None
    """If set, keep only rows whose ``source`` is in this list (the corpus mixes MMR1,
    GameQA, BMMR, LLaVA-CoT, several FineVision subsets, ...). ``None`` keeps everything."""

    exclude_sources: Optional[List[str]] = None
    """If set, drop rows whose ``source`` is in this list (e.g., to deduplicate against a
    standalone FineVision source in the same mixture)."""

    max_pass_rate: Optional[float] = None
    """If set, keep only rows with ``pass_rate <=`` this (smaller = harder)."""

    require_consistent: Optional[bool] = None
    """If set, keep only rows whose ``is_consistent`` flag matches."""

    max_crops: int = 8
    p_high_res: float = 0.0
    high_res_max_crops: int = 24
    max_sequence_length: int = 4096
    loss_token_weighting: str = "root_subsegments"
    message_weight: Optional[float] = None
    token_ids: Molmo2TokenIds = field(default_factory=Molmo2TokenIds)
    message_format: SftMessageFormat = "qwen3"
    seed: int = 0

    def validate(self) -> None:
        if self.think not in ("strip", "keep"):
            raise OLMoConfigurationError(f"think must be 'strip' or 'keep', got {self.think!r}")
        validate_crop_config(self.max_crops, self.p_high_res, self.high_res_max_crops)
        validate_sft_message_format(self.message_format)

    def build(self, tokenizer) -> "MMFineReasonDataset":
        """Construct the dataset.

        :param tokenizer: A Molmo2 chat tokenizer.
        """
        self.validate()
        return MMFineReasonDataset(self, tokenizer)


class MMFineReasonDataset(EpochSeededExamples):
    """Map-style dataset yielding packed MMFineReason SFT examples."""

    def __init__(self, config: MMFineReasonDatasetConfig, tokenizer):
        config.validate()
        self.config = config
        self.tokenizer = tokenizer

        ans_col = config.thinking_answer_column if config.think == "keep" else config.answer_column
        needed = [config.question_column, ans_col, config.image_column]
        filter_cols = ["source", "pass_rate", "is_consistent"]
        self._data = load_hf_dataset(
            config.dataset_path,
            config.split,
            keep_columns=list(dict.fromkeys(needed + filter_cols)),
        )
        self._index = self._build_index()
        self._warned = 0

    def _build_index(self) -> Optional[np.ndarray]:
        """Row positions kept after metadata filters."""
        cfg = self.config
        if (
            cfg.sources is None
            and cfg.exclude_sources is None
            and cfg.max_pass_rate is None
            and cfg.require_consistent is None
        ):
            return None

        cols = self._data.column_names
        keep = np.ones(len(self._data), dtype=bool)
        if cfg.sources is not None and "source" in cols:
            wanted = set(cfg.sources)
            keep &= np.array([s in wanted for s in self._data["source"]], dtype=bool)
        if cfg.exclude_sources is not None and "source" in cols:
            blocked = set(cfg.exclude_sources)
            keep &= np.array([s not in blocked for s in self._data["source"]], dtype=bool)
        if cfg.max_pass_rate is not None and "pass_rate" in cols:
            rates = np.array(
                [np.inf if r is None else float(r) for r in self._data["pass_rate"]],
                dtype=np.float64,
            )
            keep &= rates <= cfg.max_pass_rate
        if cfg.require_consistent is not None and "is_consistent" in cols:
            keep &= np.array(
                [bool(v) == cfg.require_consistent for v in self._data["is_consistent"]],
                dtype=bool,
            )
        index = np.nonzero(keep)[0]
        log.info("MMFineReason: kept %d / %d rows after filtering", len(index), len(self._data))
        return index

    def __len__(self) -> int:
        return len(self._data) if self._index is None else len(self._index)

    def _row(self, i: int) -> Dict:
        pos = int(i if self._index is None else self._index[i])
        return self._data[pos]

    def _build(self, i: int, epoch: Optional[int] = None) -> Dict[str, np.ndarray]:
        cfg = self.config
        row = self._row(i)

        question = strip_image_placeholders(row[cfg.question_column])
        if cfg.think == "keep":
            answer = format_thinking_answer(row.get(cfg.thinking_answer_column))
        else:
            answer = extract_answer_text(row.get(cfg.answer_column))
        if not question or not answer:
            raise ValueError("empty question or answer after parsing")

        image = row.get(cfg.image_column)
        pil_images = [decode_pil_image(image)] if image is not None else []

        seq = encode_sft_example(
            self.tokenizer,
            pil_images,
            [[(question, answer)]],
            max_crops=cfg.max_crops,
            p_high_res=cfg.p_high_res if len(pil_images) == 1 else 0.0,
            high_res_max_crops=cfg.high_res_max_crops,
            loss_token_weighting=cfg.loss_token_weighting,
            message_weight=cfg.message_weight,
            token_ids=cfg.token_ids,
            message_format=cfg.message_format,
            shuffle_rng=sft_example_rng(cfg.seed, i, self.resolve_epoch(epoch), cfg.message_format),
        )
        return truncate_for_format(
            seq,
            cfg.max_sequence_length,
            cfg.token_ids,
            cfg.message_format,
        )

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        """Build the example at ``index``, skipping ahead over unusable rows.

        See :func:`~olmo_core.data.multimodal.sft_common.get_example_with_skip`.
        """
        return self.get(index, self._epoch)

    def get(self, index: int, epoch: int = 0) -> Dict[str, np.ndarray]:
        return get_example_with_skip(self, index, len(self), epoch)
