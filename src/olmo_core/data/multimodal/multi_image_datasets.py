"""Multi-image SFT datasets (mm_olmo all-v9 image slice).

Four source families whose examples carry several images:

* **Mantis-Instruct** (``mantis_instruct_{subset}_multi_only``) — multiple-choice QA
  over 2+ images (mm_olmo ``MantisInstructConfig``, non-flat, MC style).
* **CorrectionQa** (``correction_qa_multi_only_max5``) — human QA grouped by image
  set, 2-5 images (mm_olmo ``CorrectionQaConfig(multi_image_only=True, max_images=5)``).
* **CoSyn multi-document** (``cosyn_multidoc_{doc_type}_exp``) — several synthetic
  document images with explanation answers (mm_olmo ``CoSynMultiDocsConfig``).
* **PixMo multi-points** (``pixmo_multi_points``) — pointing/counting across several
  images (mm_olmo ``PixMoMultiPointsConfig``), and Molmo3's audited
  ``pixmo_multi_points_v2`` (``version="v2"``, mm_olmo ``PixMoMultiPointV2Config``).

All route through the shared :class:`~olmo_core.data.multimodal.sft_formatter.SftFormatter`
and :func:`~olmo_core.data.multimodal.message_sequence.encode_sft_example` (which handles
``Image {i+1}`` prefixes, crop concatenation, and pooled-index offsets).
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass
from os.path import join
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from olmo_core.config import Config
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from .dataset_compat import load_from_disk_compat
from .detect_counting_question import is_pixmo_point_and_count_question
from .grounding import (
    MULTI_IMAGE_LABEL_POINTING_PROMPTS,
    POINTING_PROMPTS,
    multi_image_pointing_answer,
)
from .message_sequence import encode_sft_example
from .paths import ACADEMIC_DATASETS, PIXMO_DATASETS, TORCH_DATASETS
from .pixmo_ama import NO_POINT_PREFIX
from .sequence_builder import example_rng
from .sft_common import (
    EpochSeededExamples,
    SftMessageFormat,
    sft_example_rng,
    truncate_for_format,
    validate_sft_message_format,
)
from .sft_formatter import SftFormatter

__all__ = [
    "MantisInstructDatasetConfig",
    "MantisInstructDataset",
    "CorrectionQaDatasetConfig",
    "CorrectionQaDataset",
    "CoSynMultiDocDatasetConfig",
    "CoSynMultiDocDataset",
    "PixMoMultiPointsDatasetConfig",
    "PixMoMultiPointsDataset",
    "PixMoMultiPointsV2Dataset",
    "PIXMO_MULTI_POINTS_V2_PATH",
    "format_multi_points_v2",
]

_CORRECTION_URL_PREFIX = (
    "https://explore-multimodal-datasets.s3.us-west-2.amazonaws.com/correction-urls"
)


def _open_images(paths) -> List[Image.Image]:
    return [Image.open(p) for p in paths]


class _MultiImageSftDataset:
    """Shared __getitem__: format rows -> SftFormatter turns -> multi-image encode."""

    #: subclasses set these
    config: Any
    tokenizer: Any
    _formatter: SftFormatter
    _rows: List[Any]

    def __len__(self) -> int:
        return len(self._rows)

    def _format_row(self, row, rng: np.random.RandomState) -> Dict[str, Any]:
        raise NotImplementedError

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        rng = example_rng(self.config.seed, index)
        formatted = self._format_row(self._rows[index], rng)
        turns = self._formatter.format_branches(formatted, index=index, rng=rng)
        images = _open_images(formatted["image"])
        return encode_sft_example(
            self.tokenizer,
            images,
            turns,
            max_crops=self.config.max_crops,
            max_images=self.config.max_images,
            p_high_res=getattr(self.config, "p_high_res", 0.0),
            loss_token_weighting=self.config.loss_token_weighting,
            message_weight=self.config.message_weight,
            shuffle_rng=rng,
            token_ids=self.config.token_ids,
            message_format=self.config.message_format,
        )


@dataclass
class MantisInstructDatasetConfig(Config):
    """``mantis_instruct_{subset}_multi_only`` (mm_olmo ``MantisInstructConfig``)."""

    subset: str = "nlvr2"
    multi_image_only: bool = True
    max_crops: int = 8
    max_images: int = 5
    loss_token_weighting: str = "root_subsegments_root_tokens"
    message_weight: Optional[float] = None
    token_ids: Optional[Molmo2TokenIds] = None
    """Image token IDs of the language model; the mixture sets them (``None``: Molmo2's)."""
    message_format: SftMessageFormat = "qwen3"
    """``qwen3`` (released Molmo2) or ``olmo35`` (the Olmo 3.5 text SFT chat template)."""
    seed: int = 0

    def build(self, tokenizer) -> "MantisInstructDataset":
        return MantisInstructDataset(self, tokenizer)


class MantisInstructDataset(_MultiImageSftDataset):
    def __init__(self, config: MantisInstructDatasetConfig, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self._formatter = SftFormatter(seed=config.seed)
        ds = load_from_disk_compat(join(ACADEMIC_DATASETS, "mantis-instruct", config.subset))
        data = ds["train"] if hasattr(ds, "keys") and "train" in ds else ds
        self._data = data
        if config.multi_image_only:
            n_images = [len(x) for x in data["images"]]
            self._rows = [i for i, n in enumerate(n_images) if n > 1]
        else:
            self._rows = list(range(len(data)))

    @staticmethod
    def _shuffle_options(options: List[str], answer_idx: int, rng: np.random.RandomState):
        """mm_olmo ``MantisInstructConfig.shuffle_options``."""
        perm = rng.permutation(len(options))
        shuffled = [options[i] for i in perm]
        inverse = np.empty_like(perm)
        inverse[perm] = np.arange(len(perm))
        return shuffled, int(inverse[answer_idx])

    def _format_row(self, row_idx: int, rng: np.random.RandomState) -> Dict[str, Any]:
        ex = self._data[int(row_idx)]
        style = "mantis_instruct_mc"
        messages = []
        for i, question in enumerate(ex["mc_question"]):
            options, answer_idx = self._shuffle_options(
                ex["choices"][i], int(ex["correct_choice_idx"][i]), rng
            )
            messages.append(
                dict(question=question, options=options, answer_idx=answer_idx, style=style)
            )
        return dict(
            image=list(ex["images"]),
            message_list=messages,
            metadata=dict(example_id=ex["example_id"], subset=ex["subset"]),
        )


@dataclass
class CorrectionQaDatasetConfig(Config):
    """``correction_qa_multi_only_max5`` (mm_olmo ``CorrectionQaConfig``)."""

    multi_image_only: bool = True
    max_images: int = 5
    prefix_how_many: bool = True
    max_crops: int = 8
    loss_token_weighting: str = "root_subsegments_root_tokens"
    message_weight: Optional[float] = None
    token_ids: Optional[Molmo2TokenIds] = None
    """Image token IDs of the language model; the mixture sets them (``None``: Molmo2's)."""
    message_format: SftMessageFormat = "qwen3"
    """``qwen3`` (released Molmo2) or ``olmo35`` (the Olmo 3.5 text SFT chat template)."""
    seed: int = 0

    def build(self, tokenizer) -> "CorrectionQaDataset":
        return CorrectionQaDataset(self, tokenizer)


class CorrectionQaDataset(_MultiImageSftDataset):
    def __init__(self, config: CorrectionQaDatasetConfig, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self._formatter = SftFormatter(seed=config.seed)
        with open(join(PIXMO_DATASETS, "correction-qa", "train-records.json")) as f:
            records = json.load(f)
        grouped: Dict[Tuple[str, ...], List[dict]] = defaultdict(list)
        for record in records:
            if "imageUrls" in record:
                grouped[tuple(record["imageUrls"])].append(record)
            else:
                grouped[tuple([record["imageUrl"]])].append(record)
        rows = grouped.items()
        if config.multi_image_only:
            rows = [(k, v) for k, v in rows if len(k) > 1]
        if config.max_images:
            rows = [(k, v) for k, v in rows if len(k) <= config.max_images]
        self._rows = list(rows)

    def _format_row(self, row, rng: np.random.RandomState) -> Dict[str, Any]:
        image_urls, records = row
        dst_prefix = join(TORCH_DATASETS, "correction_images")
        images = [url.replace(_CORRECTION_URL_PREFIX, dst_prefix) for url in image_urls]
        messages = []
        for record in records:
            q, a = record["question"], record["answer"]
            if self.config.prefix_how_many and is_pixmo_point_and_count_question(q, a):
                q = NO_POINT_PREFIX[rng.randint(0, len(NO_POINT_PREFIX))] + q
            messages.append(dict(question=q, answer=a, style="correction_qa"))
        return dict(image=images, message_list=messages)


@dataclass
class CoSynMultiDocDatasetConfig(Config):
    """``cosyn_multidoc_{doc_type}_exp`` (mm_olmo ``CoSynMultiDocsConfig``)."""

    doc_type: str = "chart"
    use_exp: bool = True
    max_images: int = 5
    max_crops: int = 8
    loss_token_weighting: str = "root_subsegments_root_tokens"
    message_weight: Optional[float] = None
    token_ids: Optional[Molmo2TokenIds] = None
    """Image token IDs of the language model; the mixture sets them (``None``: Molmo2's)."""
    message_format: SftMessageFormat = "qwen3"
    """``qwen3`` (released Molmo2) or ``olmo35`` (the Olmo 3.5 text SFT chat template)."""
    seed: int = 0

    def build(self, tokenizer) -> "CoSynMultiDocDataset":
        return CoSynMultiDocDataset(self, tokenizer)


class CoSynMultiDocDataset(_MultiImageSftDataset):
    SRC = join(PIXMO_DATASETS, "pixmo_docs_multi")

    def __init__(self, config: CoSynMultiDocDatasetConfig, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self._formatter = SftFormatter(seed=config.seed)
        with open(join(self.SRC, f"{config.doc_type}_metadata_v3.json")) as f:
            metadata = json.load(f)
        rows = {k: v for k, v in metadata.items() if v is not None and v > 0}
        if config.max_images is not None:
            rows = {k: v for k, v in rows.items() if v <= config.max_images}
        self._rows = list(rows)

    def _format_row(self, folder: str, rng: np.random.RandomState) -> Dict[str, Any]:
        src = join(self.SRC, self.config.doc_type, folder)
        images = [f for f in os.listdir(src) if f.endswith(".png")]
        assert len(images) > 0
        images.sort(key=lambda x: int(x.split(".")[0].split("-")[-1]))
        images = [join(src, f) for f in images]
        with open(join(src, "qa.json")) as f:
            qas = json.load(f)["raw"]
        style = f"cosyn_{self.config.doc_type}"
        if self.config.use_exp:
            style += "_exp"
            message_list = [
                dict(
                    question=q["question"],
                    answer=q["answer"],
                    explanation=q["reasoning"],
                    style=style,
                )
                for q in qas
            ]
        else:
            message_list = [
                dict(question=q["question"], answer=q["answer"], style=style) for q in qas
            ]
        return dict(image=images, message_list=message_list, metadata=dict(image_paths=images))


PIXMO_MULTI_POINTS_V2_PATH = join(PIXMO_DATASETS, "pixmo-multi-points-v2")
"""mm_olmo's ``PixMoMultiPointV2Config`` build (``pixmo-multi-points-v2``): the Molmo2 multi-image
groups re-resolved against the audited PixMo-Points V2 table, kept when every member passed the
VLM audit or carries masks. 232,836 train groups of 2-5 images; the ``validation`` split holds
every group sharing an image with the held-out images, so train and validation images are
disjoint."""

PixMoMultiPointsVersion = Literal["v1", "v2"]


@dataclass
class PixMoMultiPointsDatasetConfig(Config):
    """``pixmo_multi_points`` (mm_olmo ``PixMoMultiPointsConfig``) or, with ``version="v2"``,
    ``pixmo_multi_points_v2`` (mm_olmo ``PixMoMultiPointV2Config``, pixmo_datasets.py:1833).

    The two builds share the row layout (parallel per-image ``images`` / ``labels`` /
    ``normalized_labels`` / ``points``) but not the question. v1 picks a label and asks about
    "all images" or a named image subset (:meth:`~.sft_formatter.SftFormatter.
    _format_multi_image_points`). v2 follows Molmo3: one normalized label is drawn, asked as itself
    or as one of its raw spellings (even odds), every image carrying it contributes its points,
    and the question is a single-image pointing template or a multi-image one
    (:data:`~.grounding.MULTI_IMAGE_LABEL_POINTING_PROMPTS`) that names no image. The answer is the
    multi-image points tag (1-based image indices, point ids continuing across images), or
    "There are none." when no image with the label has points.

    v2 drops what this model does not train: the segmentation copy of masked groups and the
    pseudo 3D-point / surface-normal copies (Molmo3 ``pseudo_3d_rate``).
    """

    styles: Tuple[str, ...] = ("multi_image_pointing", "multi_image_point_then_count")
    version: PixMoMultiPointsVersion = "v1"
    """``"v1"`` (Molmo2's ``pixmo-multi-points``) or ``"v2"`` (Molmo3's audited build)."""
    dataset_path: Optional[str] = None
    """The ``DatasetDict`` on disk; ``None`` is the version's mm-olmo build."""
    image_dir: Optional[str] = None
    """v2: read each image as ``image_dir/<basename>`` instead of the absolute path stored in the
    rows (``.../torch_datasets/pixmo_images/<sha256>``), for a copied image tree."""
    min_images: int = 2
    """v2: drop groups with fewer images."""
    max_images: int = 5
    max_crops: int = 8
    p_high_res: float = 0.0
    loss_token_weighting: str = "none"
    message_weight: Optional[float] = None
    max_sequence_length: Optional[int] = None
    """v2: tail-truncate the built sequence to this many tokens (``None``: no limit)."""
    token_ids: Optional[Molmo2TokenIds] = None
    """Image token IDs of the language model; the mixture sets them (``None``: Molmo2's)."""
    message_format: SftMessageFormat = "qwen3"
    """``qwen3`` (released Molmo2) or ``olmo35`` (the Olmo 3.5 text SFT chat template)."""
    seed: int = 0

    def validate(self):
        if self.version not in ("v1", "v2"):
            raise OLMoConfigurationError(f"version must be 'v1' or 'v2', got {self.version!r}")
        bad = [s for s in self.styles if s not in PixMoMultiPointsV2Dataset.STYLES]
        if not self.styles or bad:
            raise OLMoConfigurationError(
                f"styles must be a non-empty subset of {PixMoMultiPointsV2Dataset.STYLES}"
            )
        if self.version == "v1":
            v2_only = dict(
                dataset_path=self.dataset_path,
                image_dir=self.image_dir,
                max_sequence_length=self.max_sequence_length,
            )
            set_fields = [k for k, v in v2_only.items() if v is not None]
            if set_fields or self.min_images != 2:
                raise OLMoConfigurationError(
                    f"{set_fields + (['min_images'] if self.min_images != 2 else [])} "
                    "only apply to version='v2'"
                )
        if not 1 <= self.min_images <= self.max_images:
            raise OLMoConfigurationError("need 1 <= min_images <= max_images")
        validate_sft_message_format(self.message_format)

    def build(self, tokenizer) -> "_MultiImageSftDataset":
        self.validate()
        if self.version == "v2":
            return PixMoMultiPointsV2Dataset(self, tokenizer)
        return PixMoMultiPointsDataset(self, tokenizer)


class PixMoMultiPointsDataset(_MultiImageSftDataset):
    def __init__(self, config: PixMoMultiPointsDatasetConfig, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self._formatter = SftFormatter(seed=config.seed)
        ds = load_from_disk_compat(join(PIXMO_DATASETS, "pixmo-multi-points"))
        self._data = ds["train"] if hasattr(ds, "keys") and "train" in ds else ds
        self._rows = list(range(len(self._data)))

    def _format_row(self, row_idx: int, rng: np.random.RandomState) -> Dict[str, Any]:
        ex = dict(self._data[int(row_idx)])
        limit = self.config.max_images
        images = list(ex["images"])[:limit]
        ex["style"] = str(rng.choice(list(self.config.styles)))
        ex["image"] = images
        for key in ("labels", "normalized_labels", "points", "counts", "masks"):
            if key in ex and isinstance(ex[key], list):
                ex[key] = ex[key][:limit]
        ex["point_scale"] = 100
        ex["clip_points"] = True
        ex["metadata"] = dict(image_paths=images)
        return ex


def format_multi_points_v2(
    row: Dict[str, Any], styles: Sequence[str], rng: np.random.RandomState
) -> Tuple[str, str, str]:
    """One Molmo3 ``PixMoMultiPointV2Config.format_example`` message, as Molmo2 text points.

    :param row: A v2 group with parallel per-image ``labels``, ``normalized_labels`` and
        ``points`` (lists of ``{"x", "y"}`` dicts on a 0-100 scale).
    :param styles: The answer styles to draw from.
    :param rng: The example's RNG stream.

    :returns: ``(question, answer, style)``.
    """
    normalized = [str(x) for x in row["normalized_labels"]]
    chosen = sorted(set(normalized))[rng.randint(len(set(normalized)))]
    matching = [i for i, nl in enumerate(normalized) if nl == chosen]
    if rng.random() < 0.5:
        label = chosen
    else:
        label = str(row["labels"][matching[rng.randint(len(matching))]])
    style = str(styles[rng.randint(len(styles))])
    pool = POINTING_PROMPTS + MULTI_IMAGE_LABEL_POINTING_PROMPTS
    question = pool[rng.randint(len(pool))].format(label=label)
    by_image = []
    for i in matching:
        xy = [(float(p["x"]) / 100.0, float(p["y"]) / 100.0) for p in row["points"][i]]
        if xy:
            by_image.append((i + 1, xy))
    return question, multi_image_pointing_answer(by_image, label, style), style


class PixMoMultiPointsV2Dataset(EpochSeededExamples, _MultiImageSftDataset):
    """Molmo3's ``pixmo_multi_points_v2`` train split (see :class:`PixMoMultiPointsDatasetConfig`).

    The label and template are drawn per ``(seed, index, epoch)``.
    """

    STYLES: Tuple[str, ...] = ("multi_image_pointing", "multi_image_point_then_count")

    def __init__(self, config: PixMoMultiPointsDatasetConfig, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self._formatter = SftFormatter(seed=config.seed)
        path = config.dataset_path or PIXMO_MULTI_POINTS_V2_PATH
        ds = load_from_disk_compat(path)
        data = ds["train"] if hasattr(ds, "keys") else ds
        self._data = data.select_columns(["images", "labels", "normalized_labels", "points"])
        n_images = [len(x) for x in self._data["images"]]
        self._rows = [
            i for i, n in enumerate(n_images) if config.min_images <= n <= config.max_images
        ]

    def _image_paths(self, images: Sequence[str]) -> List[str]:
        if self.config.image_dir is None:
            return list(images)
        return [join(self.config.image_dir, os.path.basename(p)) for p in images]

    def format_row(self, row_idx: int, rng: np.random.RandomState) -> Tuple[List[str], str, str]:
        """``(image paths, question, answer)`` of one group."""
        row = self._data[int(self._rows[row_idx])]
        question, answer, _ = format_multi_points_v2(row, self.config.styles, rng)
        return self._image_paths(row["images"]), question, answer

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        return self._build(index)

    def _build(self, index: int, epoch: Optional[int] = None) -> Dict[str, np.ndarray]:
        cfg = self.config
        rng = sft_example_rng(cfg.seed, index, self.resolve_epoch(epoch), cfg.message_format)
        paths, question, answer = self.format_row(index, rng)
        seq = encode_sft_example(
            self.tokenizer,
            _open_images(paths),
            [(question, answer)],
            max_crops=cfg.max_crops,
            max_images=cfg.max_images,
            p_high_res=cfg.p_high_res,
            loss_token_weighting=cfg.loss_token_weighting,
            message_weight=cfg.message_weight,
            shuffle_rng=rng,
            token_ids=cfg.token_ids,
            message_format=cfg.message_format,
        )
        return truncate_for_format(
            seq,
            cfg.max_sequence_length,
            cfg.token_ids or Molmo2TokenIds(),
            cfg.message_format,
        )
