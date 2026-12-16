"""Multi-image SFT datasets (mm_olmo all-v9 image slice).

Four source families whose examples carry several images:

* **Mantis-Instruct** (``mantis_instruct_{subset}_multi_only``) — multiple-choice QA
  over 2+ images (mm_olmo ``MantisInstructConfig``, non-flat, MC style).
* **CorrectionQa** (``correction_qa_multi_only_max5``) — human QA grouped by image
  set, 2-5 images (mm_olmo ``CorrectionQaConfig(multi_image_only=True, max_images=5)``).
* **CoSyn multi-document** (``cosyn_multidoc_{doc_type}_exp``) — several synthetic
  document images with explanation answers (mm_olmo ``CoSynMultiDocsConfig``).
* **PixMo multi-points** (``pixmo_multi_points``) — pointing/counting across several
  images (mm_olmo ``PixMoMultiPointsConfig``).

All route through the shared :class:`~olmo_core.data.multimodal.sft_formatter.SftFormatter`
and :func:`~olmo_core.data.multimodal.message_sequence.encode_sft_example` (which handles
``Image {i+1}`` prefixes, crop concatenation, and pooled-index offsets).
"""

from __future__ import annotations

import json
import logging
import os
from collections import defaultdict
from dataclasses import dataclass, field
from os.path import join
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image

from olmo_core.config import Config
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from .dataset_compat import load_from_disk_compat
from .detect_counting_question import is_pixmo_point_and_count_question
from .grounding import validate_coord_format
from .message_sequence import encode_sft_example
from .paths import ACADEMIC_DATASETS, PIXMO_DATASETS, TORCH_DATASETS
from .pixmo_ama import NO_POINT_PREFIX
from .sequence_builder import example_rng
from .sft_common import (
    EpochSeededExamples,
    SftMessageFormat,
    get_example_with_skip,
    sft_example_rng,
    truncate_for_format,
    validate_crop_config,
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
]

log = logging.getLogger(__name__)


_HELDOUT_COLUMN_SPECS = (
    ("image_sha256", False, "shas", True),
    ("image", False, "shas", True),
    ("images", True, "shas", True),
    ("selected_images", True, "shas", True),
    ("image_url", False, "urls", False),
    ("image_urls", True, "urls", False),
)
_HELDOUT_COLUMNS = frozenset(col for col, _, _, _ in _HELDOUT_COLUMN_SPECS)


def _collect_heldout_images(
    heldout_paths: Sequence[str],
    heldout_jsonl_paths: Sequence[str] = (),
    *,
    extra_splits: Sequence[Any] = (),
) -> Tuple[Set[str], Set[str]]:
    """Collect held-out ``(image_basenames_or_shas, image_urls)`` from HF Arrow directories,
    extra splits (e.g. validation splits), and JSONL eval manifests.

    Fails closed (:class:`OLMoConfigurationError`) if any configured held-out path, non-empty
    split, or JSONL manifest yields no usable image identifiers.
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    buckets: Dict[str, Set[str]] = {"shas": set(), "urls": set()}

    def _add_values(values: Sequence[Any], dest: Set[str], *, basename: bool = False) -> int:
        added = 0
        for v in values:
            if isinstance(v, dict):
                v = v.get("path")
            if isinstance(v, str) and v:
                dest.add(os.path.basename(v) if basename else v)
                added += 1
        return added

    def _consume_split(split: Any, source_desc: str, *, allow_empty: bool) -> None:
        cols = set(split.column_names)
        if not (cols & _HELDOUT_COLUMNS):
            raise OLMoConfigurationError(
                f"held-out set {source_desc} has no recognized image identifier column "
                f"(columns={sorted(cols)}); fix the held-out dataset or pass heldout_paths=() "
                "to skip the check deliberately"
            )
        if len(split) == 0:
            if not allow_empty:
                raise OLMoConfigurationError(
                    f"held-out set {source_desc} is empty and yielded no image identifiers; "
                    "fix the held-out dataset or pass heldout_paths=() to skip deliberately"
                )
            return
        extracted = 0
        for col, nested, bucket_name, basename in _HELDOUT_COLUMN_SPECS:
            if col not in cols:
                continue
            dest = buckets[bucket_name]
            col_arr = split.data.column(col)
            # Project only the "path" field on Arrow Image structs so embedded image bytes are
            # never copied into Python.
            if nested and (
                pa.types.is_list(col_arr.type)
                or pa.types.is_large_list(col_arr.type)
                or pa.types.is_fixed_size_list(col_arr.type)
            ):
                flat = pc.list_flatten(col_arr)
                if pa.types.is_struct(flat.type):
                    if flat.type.get_field_index("path") < 0:
                        continue
                    values = pc.struct_field(flat, "path").to_pylist()
                else:
                    values = flat.to_pylist()
                extracted += _add_values(values, dest, basename=basename)
            elif not nested and pa.types.is_struct(col_arr.type):
                if col_arr.type.get_field_index("path") < 0:
                    continue
                extracted += _add_values(
                    pc.struct_field(col_arr, "path").to_pylist(), dest, basename=basename
                )
            else:
                raw = col_arr.to_pylist()
                if nested:
                    for items in raw:
                        if items:
                            extracted += _add_values(items, dest, basename=basename)
                else:
                    extracted += _add_values(raw, dest, basename=basename)
        if extracted == 0:
            raise OLMoConfigurationError(
                f"held-out set {source_desc} yielded no usable image identifiers "
                f"(columns={sorted(cols)}); fix the held-out dataset or pass heldout_paths=() "
                "to skip the check deliberately"
            )

    for idx, entry in enumerate(extra_splits):
        if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], str):
            desc, split = entry
        else:
            desc, split = f"extra_splits[{idx}]", entry
        _consume_split(split, desc, allow_empty=True)

    for path in heldout_paths:
        if not os.path.isdir(path):
            raise OLMoConfigurationError(
                f"held-out set {path!r} not found, so train/eval image overlap cannot be checked; "
                "fix the path, or pass heldout_paths=() to skip the check deliberately"
            )
        ds = load_from_disk_compat(path)
        splits = (
            [(k, ds[k]) for k in ds.keys() if k != "train"] if hasattr(ds, "keys") else [(None, ds)]
        )
        if not splits:
            raise OLMoConfigurationError(
                f"held-out set {path!r} has no non-train split to check against; "
                "fix the path, or pass heldout_paths=() to skip the check deliberately"
            )
        for split_name, split in splits:
            desc = f"{path!r} (split={split_name!r})" if split_name is not None else repr(path)
            _consume_split(split, desc, allow_empty=False)

    for path in heldout_jsonl_paths:
        if not os.path.isfile(path):
            raise OLMoConfigurationError(
                f"held-out manifest {path!r} not found, so train/eval image overlap cannot be "
                "checked; fix the path, or pass heldout_jsonl_paths=() to skip deliberately"
            )
        extracted = 0
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                extracted += _add_values(
                    [rec.get(k) for k in ("image_id", "image_sha256", "image")],
                    buckets["shas"],
                    basename=True,
                )
                extracted += _add_values(
                    [rec.get(k) for k in ("url", "image_url")], buckets["urls"]
                )
        if extracted == 0:
            raise OLMoConfigurationError(
                f"held-out manifest {path!r} yielded no usable image identifiers; "
                "fix the manifest, or pass heldout_jsonl_paths=() to skip deliberately"
            )

    return buckets["shas"], buckets["urls"]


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
        rows = list(grouped.items())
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


@dataclass
class PixMoMultiPointsDatasetConfig(Config):
    """``pixmo_multi_points`` (v1 SFT or v2 audited multi-image pointing)."""

    dataset_path: Optional[str] = None
    """HF ``save_to_disk`` directory. ``None`` reads ``pixmo-multi-points`` (v1)."""
    styles: Tuple[str, ...] = ("multi_image_pointing", "multi_image_point_then_count")
    filter_audit: bool = False
    """Drop rows where ``all_audit_ok`` is false (requires an audited dataset with that column)."""
    heldout_paths: Tuple[str, ...] = ()
    """Optional held-out HF dataset directories whose image paths/URLs are excluded."""
    heldout_jsonl_paths: Tuple[str, ...] = ()
    """Optional held-out JSONL manifests whose image paths/URLs are excluded."""
    max_images: int = 5
    max_crops: int = 8
    p_high_res: float = 0.0
    high_res_max_crops: int = 24
    max_sequence_length: Optional[int] = None
    loss_token_weighting: str = "none"
    message_weight: Optional[float] = None
    token_ids: Molmo2TokenIds = field(default_factory=Molmo2TokenIds)
    message_format: SftMessageFormat = "qwen3"
    prompt_templates: str = "uber_model_v2"
    system_prompt: str = "demo_or_style_v2"
    coord_format: str = "html-v2"
    seed: int = 0

    def validate(self) -> None:
        if not self.styles:
            raise OLMoConfigurationError("styles must name at least one style")
        if isinstance(self.max_images, bool) or self.max_images < 1:
            raise OLMoConfigurationError(f"max_images must be >= 1, got {self.max_images!r}")
        validate_sft_message_format(self.message_format)
        validate_crop_config(self.max_crops, self.p_high_res, self.high_res_max_crops)
        validate_coord_format(self.coord_format)

    def build(self, tokenizer) -> "PixMoMultiPointsDataset":
        self.validate()
        return PixMoMultiPointsDataset(self, tokenizer)


class PixMoMultiPointsDataset(EpochSeededExamples):
    def __init__(self, config: PixMoMultiPointsDatasetConfig, tokenizer):
        config.validate()
        self.config = config
        self.tokenizer = tokenizer
        self._formatter = SftFormatter(
            seed=config.seed,
            prompt_templates=config.prompt_templates,
            system_prompt=config.system_prompt,
            coord_format=config.coord_format,
        )
        path = config.dataset_path or join(PIXMO_DATASETS, "pixmo-multi-points")
        ds = load_from_disk_compat(path)
        extra_splits = (
            [(f"{path!r} (split={k!r})", ds[k]) for k in ds.keys() if k != "train"]
            if hasattr(ds, "keys")
            else []
        )
        self._data = ds["train"] if hasattr(ds, "keys") and "train" in ds else ds
        self._rows = self._build_index(extra_splits)
        self._warned = 0

    def _build_index(self, extra_splits: Sequence[Any]) -> List[int]:
        cfg = self.config
        n = len(self._data)
        keep = np.ones(n, dtype=bool)
        cols = set(self._data.column_names)
        if cfg.filter_audit:
            if "all_audit_ok" not in cols:
                raise OLMoConfigurationError(
                    f"filter_audit=True requires an 'all_audit_ok' column; "
                    f"{cfg.dataset_path or 'pixmo-multi-points'!r} has {sorted(cols)}"
                )
            keep &= np.asarray(
                [bool(v) for v in self._data.data.column("all_audit_ok").to_pylist()],
                dtype=bool,
            )
        heldout_shas, heldout_urls = (
            _collect_heldout_images(
                cfg.heldout_paths, cfg.heldout_jsonl_paths, extra_splits=extra_splits
            )
            if (cfg.heldout_paths or cfg.heldout_jsonl_paths or extra_splits)
            else (set(), set())
        )
        self.n_heldout_dropped = 0
        if heldout_shas:
            if "images" not in cols:
                raise OLMoConfigurationError(
                    f"held-out filtering collected {len(heldout_shas)} image hashes/paths, "
                    f"but {cfg.dataset_path or 'pixmo-multi-points'!r} has no 'images' column "
                    f"(columns={sorted(cols)})"
                )
            img_lists = self._data.data.column("images").to_pylist()
            clean = np.fromiter(
                (
                    not any(os.path.basename(str(p)) in heldout_shas for p in (ps or ()))
                    for ps in img_lists
                ),
                dtype=bool,
                count=n,
            )
            self.n_heldout_dropped += int((keep & ~clean).sum())
            keep &= clean
        if heldout_urls:
            if "image_urls" not in cols:
                raise OLMoConfigurationError(
                    f"held-out filtering collected {len(heldout_urls)} image URLs, "
                    f"but {cfg.dataset_path or 'pixmo-multi-points'!r} has no 'image_urls' column "
                    f"(columns={sorted(cols)})"
                )
            url_lists = self._data.data.column("image_urls").to_pylist()
            clean = np.fromiter(
                (not any(str(u) in heldout_urls for u in (us or ())) for us in url_lists),
                dtype=bool,
                count=n,
            )
            self.n_heldout_dropped += int((keep & ~clean).sum())
            keep &= clean
        rows = np.flatnonzero(keep).tolist()
        log.info(
            "PixMoMultiPoints (%s): kept %d / %d rows (%d held-out dropped)",
            cfg.dataset_path or "pixmo-multi-points",
            len(rows),
            n,
            self.n_heldout_dropped,
        )
        return rows

    def __len__(self) -> int:
        return len(self._rows)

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

    def _build(self, index: int, epoch: Optional[int] = None) -> Dict[str, np.ndarray]:
        cfg = self.config
        resolved_epoch = self.resolve_epoch(epoch)
        rng = sft_example_rng(cfg.seed, index, resolved_epoch, cfg.message_format)
        formatted = self._format_row(self._rows[index], rng)
        turns = self._formatter.format_branches(formatted, index=index, rng=rng)
        images = _open_images(formatted["image"])
        seq = encode_sft_example(
            self.tokenizer,
            images,
            turns,
            max_crops=cfg.max_crops,
            max_images=cfg.max_images,
            p_high_res=cfg.p_high_res,
            high_res_max_crops=cfg.high_res_max_crops,
            loss_token_weighting=cfg.loss_token_weighting,
            message_weight=cfg.message_weight,
            token_ids=cfg.token_ids,
            message_format=cfg.message_format,
            shuffle_rng=rng,
        )
        return truncate_for_format(seq, cfg.max_sequence_length, cfg.token_ids, cfg.message_format)

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        return get_example_with_skip(self, index, len(self))
