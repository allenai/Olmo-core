"""
Nemotron VL SFT subsets (``nvidia/Nemotron-Image-Training-v3``/``-v3.5``, ``nvidia/Nemotron-VLM-Dataset-v2``)
as stage-2 image sources.

Each subset ships a JSONL of chat rows::

    {"id": ..., "messages": [
        {"role": "user", "content": [{"type": "image", "image": "rel/path.jpg"}, "question text"]},
        {"role": "assistant", "content": ["<think>trace</think>answer"]}, ...]}

with the images rebuilt from their original sources by the subset's instructions. The loader reads a *prepared*
JSONL (the release rows whose images exist, minus contamination hits and duplicates; written offline next to the
release, see H313's ``experiments/h313``) and image paths relative to ``image_root``.

User/assistant pairs become sequential turns of one example; every image of a row goes into the example (at most
``max_images``). ``think="strip"`` trains the answer only (the ``<think>...</think>`` block is removed);
``think="keep"`` keeps the trace inside the chat template's think tags.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np

from olmo_core.config import Config
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from .message_sequence import encode_sft_example
from .sft_common import (
    EpochSeededExamples,
    SftMessageFormat,
    get_example_with_skip,
    sft_example_rng,
    truncate_for_format,
    validate_crop_config,
    validate_sft_message_format,
)

__all__ = [
    "NEMOTRON_VL_ROOT",
    "NemotronVlDatasetConfig",
    "NemotronVlDataset",
    "parse_nemotron_row",
    "split_think",
]

log = logging.getLogger(__name__)

NEMOTRON_VL_ROOT = "/weka/oe-training-default/jasonr/nemotron-vl"
"""Root of the downloaded releases, the rebuilt images and the prepared JSONLs."""

ThinkMode = Literal["strip", "keep"]

_THINK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*", re.DOTALL)


def split_think(text: str) -> Tuple[str, str]:
    """``(trace, answer)`` of an assistant message: the leading ``<think>...</think>`` block (``""`` if none or
    empty) and the rest."""
    m = _THINK_RE.match(text)
    if not m:
        return "", text.strip()
    return m.group(1).strip(), text[m.end() :].strip()


def parse_nemotron_row(
    row: Dict[str, Any], think: ThinkMode = "strip"
) -> Tuple[List[str], List[Tuple[str, str]]]:
    """``(image paths, turns)`` of one release row: the images in order of appearance and the (question, answer)
    pairs. A user message's text pieces are joined; an assistant message closes the pair.

    :raises ValueError: If the row has no question/answer pair.
    """
    images: List[str] = []
    turns: List[Tuple[str, str]] = []
    question: Optional[str] = None
    for msg in row["messages"]:
        content = msg["content"]
        if isinstance(content, str):
            content = [content]
        texts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "image":
                    images.append(str(item["image"]))
                elif item.get("type") == "text":
                    texts.append(str(item.get("text", "")))
            else:
                texts.append(str(item))
        text = "".join(texts).strip()
        if msg["role"] == "user":
            question = text if question is None else f"{question}\n{text}"
        elif msg["role"] == "assistant":
            if question is None:
                continue
            trace, answer = split_think(text)
            if think == "keep" and trace:
                answer = f"<think>\n{trace}\n</think>\n\n{answer}"
            turns.append((question, answer))
            question = None
    if not turns:
        raise ValueError(f"row {row.get('id')} has no question/answer pair")
    return images, turns


@dataclass
class NemotronVlDatasetConfig(Config):
    """One prepared Nemotron VL subset (see the module docstring)."""

    name: str
    """Source name in the mixture (e.g. ``nemotron_sat_spatial_qa``)."""
    jsonl_path: str
    """The prepared JSONL."""
    image_root: str
    """Directory the rows' image paths are relative to."""
    think: ThinkMode = "strip"
    max_crops: int = 8
    max_images: int = 8
    p_high_res: float = 0.0
    """Probability that a single-image example's image is cut into up to 24 crops (multi-image rows keep
    ``max_crops``)."""
    loss_token_weighting: str = "root_subsegments_root_tokens"
    message_weight: Optional[float] = None
    max_sequence_length: Optional[int] = None
    """Tail-truncate the built sequence to this many tokens (``None``: no limit)."""
    token_ids: Molmo2TokenIds = field(default_factory=Molmo2TokenIds)
    message_format: SftMessageFormat = "olmo35"
    seed: int = 0

    def validate(self):
        if self.think not in ("strip", "keep"):
            raise OLMoConfigurationError(f"think must be 'strip' or 'keep', got {self.think!r}")
        if self.max_images < 1:
            raise OLMoConfigurationError("max_images must be at least 1")
        validate_crop_config(self.max_crops, self.p_high_res)
        validate_sft_message_format(self.message_format)

    def build(self, tokenizer) -> "NemotronVlDataset":
        self.validate()
        return NemotronVlDataset(self, tokenizer)


@functools.lru_cache(maxsize=16)
def _handle(path: str, pid: int):
    del pid  # part of the key only: a forked worker opens its own handle
    return open(path, "rb")


class NemotronVlDataset(EpochSeededExamples):
    """Map-style rows of one prepared Nemotron VL JSONL (byte offsets kept, rows parsed on access)."""

    def __init__(self, config: NemotronVlDatasetConfig, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self._warned = 0
        offsets = []
        with open(config.jsonl_path, "rb") as f:
            pos = 0
            for line in f:
                if line.strip():
                    offsets.append(pos)
                pos += len(line)
        if not offsets:
            raise OLMoConfigurationError(f"{config.jsonl_path} has no rows")
        self._offsets = np.asarray(offsets, dtype=np.int64)
        log.info("nemotron %s: %d rows", config.name, len(self._offsets))

    def __len__(self) -> int:
        return len(self._offsets)

    def row(self, index: int) -> Dict[str, Any]:
        """The parsed JSON of row ``index``."""
        f = _handle(self.config.jsonl_path, os.getpid())
        f.seek(int(self._offsets[index]))
        return json.loads(f.readline())

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        return self._build(index)

    def get(self, index: int, epoch: int = 0) -> Dict[str, np.ndarray]:
        return get_example_with_skip(self, index, len(self), epoch)

    def _build(self, index: int, epoch: Optional[int] = None) -> Dict[str, np.ndarray]:
        from PIL import Image

        cfg = self.config
        rng = sft_example_rng(cfg.seed, index, self.resolve_epoch(epoch), cfg.message_format)
        paths, turns = parse_nemotron_row(self.row(index), cfg.think)
        if not paths:
            raise ValueError(f"{cfg.name} row {index} has no image")
        images = [
            Image.open(os.path.join(cfg.image_root, p)).convert("RGB")
            for p in paths[: cfg.max_images]
        ]
        seq = encode_sft_example(
            self.tokenizer,
            images if len(images) > 1 else images[0],
            [turns],
            max_crops=cfg.max_crops,
            max_images=cfg.max_images,
            p_high_res=cfg.p_high_res if len(images) == 1 else 0.0,
            loss_token_weighting=cfg.loss_token_weighting,
            message_weight=cfg.message_weight,
            token_ids=cfg.token_ids,
            message_format=cfg.message_format,
            shuffle_rng=rng,
        )
        return truncate_for_format(seq, cfg.max_sequence_length, cfg.token_ids, cfg.message_format)
