"""Shared building blocks for image + instruction (SFT) datasets read from parquet.

:mod:`~olmo_core.data.multimodal.mmfinereason` and
:mod:`~olmo_core.data.multimodal.finevision` both turn a HuggingFace row of
``(image(s), user prompt, assistant response)`` into a packed Molmo2 training example.
They differ only in *which columns hold the text* and *how the supervision target is
extracted*; everything shared lives here:

* :func:`load_hf_dataset` — open a parquet shard directory / glob / file, or a
  ``datasets.save_to_disk`` Arrow directory, as a map-style ``datasets.Dataset``.
* :func:`strip_image_placeholders` — drop the ``<image>`` markers that these corpora put
  in the prompt text (the image is instead supplied as an explicit token block inside the
  first user turn — see
  :func:`~olmo_core.data.multimodal.qwen3_layout.multi_image_prefix_ids`).
* :func:`truncate_example` — right-truncate a built example, refusing to cut image tokens
  or to drop every loss token.
* :func:`get_example_with_skip` — deterministic bad-row skipping for ``__getitem__``.
* :class:`EpochSeededExamples` — per-example RNG streams that rotate with the training epoch.

Sequence assembly itself goes through
:func:`~olmo_core.data.multimodal.message_sequence.encode_sft_example`, with a selectable
released-Qwen or native-document serializer. Multi-turn conversations remain one
sequential branch in either layout.
"""

from __future__ import annotations

import glob as _glob
import json
import logging
import os
import re
import threading
from contextlib import contextmanager
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    Iterator,
    List,
    Literal,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
    cast,
)

import numpy as np

from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_tokens import IM_PATCH_ID, Molmo2TokenIds

from .message_weight import ATTEND_ALL_SUBSEGMENT_ID
from .sequence_builder import example_rng

SftMessageFormat = Literal["qwen3", "document"]
SFT_MESSAGE_FORMATS: Tuple[SftMessageFormat, ...] = ("qwen3", "document")
AnnotationSampling = Literal["all", "one", "documents", "sequence"]
_ANNOTATION_SAMPLINGS: Tuple[AnnotationSampling, ...] = ("all", "one", "documents", "sequence")
_ANNOTATION_STREAM = 0x0A11

__all__ = [
    "heldout_ids",
    "IMAGE_PLACEHOLDER",
    "MAX_ROW_SKIP",
    "EpochSeededExamples",
    "AnnotationSampling",
    "SFT_MESSAGE_FORMATS",
    "SftMessageFormat",
    "load_hf_dataset",
    "load_keep_rows",
    "write_keep_rows",
    "pread_exact",
    "prepend_style_tag",
    "select_annotation",
    "strip_image_placeholders",
    "count_image_placeholders",
    "decode_pil_image",
    "truncate_example",
    "truncate_for_format",
    "get_example_with_skip",
    "get_row_skip_stats",
    "track_row_skips",
    "sft_example_rng",
    "validate_annotation_sampling",
    "validate_crop_config",
    "validate_max_turns_per_doc",
    "validate_sft_message_format",
]

log = logging.getLogger(__name__)

MAX_ROW_SKIP = 32
"""How many following rows :func:`get_example_with_skip` tries before giving up."""


def heldout_ids(paths: Sequence[str], column: str) -> Set[str]:
    """The identifiers (image urls / hashes, row ids) a training source must not contain.

    Each path is a ``save_to_disk`` dataset. For a ``DatasetDict`` every split except ``train`` is
    held out; a flat ``Dataset`` (an eval set) is held out entirely.

    :param paths: Held-out dataset directories.
    :param column: The identifier column to read from each (``image_url`` / ``image_sha256`` /
        ``id``).

    :returns: The union of the held-out identifiers.

    :raises OLMoConfigurationError: If a path is missing or lacks ``column``. A guard that cannot
        be checked fails the build rather than passing silently; pass no paths to skip it on
        purpose.
    """
    import os

    from olmo_core.exceptions import OLMoConfigurationError

    from .dataset_compat import load_from_disk_compat

    ids: Set[str] = set()
    for path in paths:
        if not os.path.isdir(path):
            raise OLMoConfigurationError(
                f"held-out set {path!r} not found, so train/eval image overlap cannot be checked; "
                "fix the path, or pass heldout_paths=() to skip the check deliberately"
            )
        ds = load_from_disk_compat(path)
        splits = [ds[k] for k in ds.keys() if k != "train"] if hasattr(ds, "keys") else [ds]
        for split in splits:
            if column not in split.column_names:
                raise OLMoConfigurationError(
                    f"held-out set {path!r} has no {column!r} column (it has {split.column_names})"
                )
            ids.update(x for x in split.data.column(column).to_pylist() if x)
    return ids


class EpochSeededExamples:
    """Mixin for map-style datasets whose ``__getitem__`` *samples* something.

    A source that draws a subset per example — a few of an image's negatives, a render size —
    must advance its RNG stream with the training epoch, or it redraws the same subset forever
    and the remainder of each pool is never trained on. mm_olmo does this by folding the epoch
    into the per-example seed (``dataset.py:70-73``); the data loader calls :meth:`set_epoch`
    from ``reshuffle`` so the same happens here.

    Requires the host class to expose ``config.seed`` and ``__len__``. The epoch is restored
    with the loader's state, so a resumed run replays the epoch it was in.

    :meth:`get` instead takes the epoch per call, as the continuous-stream mixture loader
    passes each source's own epoch. It never touches the shared epoch, so concurrent loader
    threads cannot race on it. It requires the host class to define ``_build(index, epoch)``
    and skips unusable rows deterministically (:func:`get_example_with_skip`).
    """

    _epoch: int = 0

    def set_epoch(self, epoch: int) -> None:
        """Set the epoch used to derive per-example RNG streams (called by the data loader)."""
        self._epoch = int(epoch)

    def resolve_epoch(self, epoch: Optional[int] = None) -> int:
        """``epoch`` when given, else the epoch last set by :meth:`set_epoch`."""
        return self._epoch if epoch is None else int(epoch)

    def epoch_rng(self, index: int, epoch: Optional[int] = None) -> np.random.RandomState:
        """This row's RNG stream for ``epoch`` (default: the current epoch)."""
        return example_rng(
            self.config.seed,  # type: ignore[attr-defined]
            index,
            epoch=self.resolve_epoch(epoch),
            dataset_len=len(self),  # type: ignore[arg-type]
        )

    def get(self, index: int, epoch: int = 0) -> Dict[str, Any]:
        """Build row ``index`` for source epoch ``epoch``, skipping unusable rows.

        :param index: Row index.
        :param epoch: Source epoch; it seeds the row's RNG stream in place of the shared epoch.
        """
        return get_example_with_skip(self, index, len(self), epoch)  # type: ignore[arg-type]


IMAGE_PLACEHOLDER = "<image>"
"""Inline marker used by these corpora to indicate where an image belongs in the prompt."""

_PLACEHOLDER_RE = re.compile(r"<image>\s*")


def validate_sft_message_format(message_format: str) -> SftMessageFormat:
    """Validate the released Molmo2 or native pretraining-document serializer."""
    if message_format not in SFT_MESSAGE_FORMATS:
        raise ValueError(
            f"Unknown message_format {message_format!r}; expected one of {SFT_MESSAGE_FORMATS}"
        )
    return cast(SftMessageFormat, message_format)


def sft_example_rng(
    seed: int,
    index: int,
    epoch: int,
    message_format: SftMessageFormat,
) -> np.random.RandomState:
    """Return the augmentation stream for a Stage 1 document or Stage 2 SFT example.

    Qwen examples retain the seeded per-example stream used by the Molmo2 adapters.
    Native document examples additionally vary their stream with the source epoch.

    :param seed: Dataset seed.
    :param index: Example index.
    :param epoch: Source epoch.
    :param message_format: Selected document or chat serializer.

    :returns: A deterministic NumPy random-state stream.
    """
    validate_sft_message_format(message_format)
    from .rng import make_random_state
    from .sequence_builder import example_rng

    if message_format == "document":
        return make_random_state(seed + index, epoch)
    return example_rng(seed, index)


def load_hf_dataset(path: str, split: str = "train", *, keep_columns: Optional[List[str]] = None):
    """Open a dataset for map-style (random-access) reading.

    Three layouts are accepted:

    * a directory of ``.parquet`` shards (as produced by ``hf download`` of a parquet
      dataset repo) — searched non-recursively, then recursively;
    * an explicit glob such as ``".../data/train-*.parquet"``, or a single ``.parquet`` file;
    * a ``datasets.save_to_disk`` Arrow directory (what the PixMo sources on weka use).

    .. note::
        Loading parquet builds a one-time memory-mapped Arrow cache under
        ``HF_DATASETS_CACHE``; for image corpora that is roughly the size of the parquet
        itself. Point ``path`` at a ``save_to_disk`` directory to avoid the extra copy.

    :param path: Directory, glob, or file as described above.
    :param split: Split to select when the source is a ``DatasetDict``.
    :param keep_columns: If given, drop every other column right after loading. This keeps
        row access cheap (notably: it avoids carrying long unused reasoning-trace columns).

    :returns: A ``datasets.Dataset``.

    :raises FileNotFoundError: If no parquet files match a glob / directory.
    """
    from datasets import load_dataset

    from .dataset_compat import load_from_disk_compat

    files: List[str] = []
    if any(ch in path for ch in "*?["):
        files = sorted(_glob.glob(path))
    elif path.endswith(".parquet"):
        files = [path]
    elif os.path.isdir(path):
        files = sorted(_glob.glob(os.path.join(path, "*.parquet")))
        if not files:
            files = sorted(_glob.glob(os.path.join(path, "**", "*.parquet"), recursive=True))

    if files:
        ds = load_dataset("parquet", data_files=files, split=split)
    else:
        if any(ch in path for ch in "*?[") or path.endswith(".parquet"):
            raise FileNotFoundError(f"No parquet files matched {path!r}")
        loaded = load_from_disk_compat(path)
        ds = loaded[split] if hasattr(loaded, "keys") and split in loaded else loaded

    if keep_columns is not None:
        extra = [c for c in ds.column_names if c not in keep_columns]
        if extra:
            ds = ds.remove_columns(extra)
    return ds


def strip_image_placeholders(text: Optional[str]) -> str:
    """Remove ``<image>`` markers (and the whitespace that follows them) from ``text``.

    The image is presented to the model as an explicit token block *before* the prompt
    text, so the inline marker would otherwise be tokenized as literal text. Markers that
    sit mid-sentence are simply dropped, which reorders the image to the front of the turn.

    :param text: Raw prompt text (``None`` is treated as empty).

    :returns: The text with every marker removed, stripped of surrounding whitespace.
    """
    if not text:
        return ""
    return _PLACEHOLDER_RE.sub("", text).strip()


def count_image_placeholders(text: Optional[str]) -> int:
    """Return how many ``<image>`` markers appear in ``text``."""
    return (text or "").count(IMAGE_PLACEHOLDER)


def decode_pil_image(obj: Any):
    """Coerce a HuggingFace image cell into a PIL image.

    Handles an already-decoded ``PIL.Image``, the ``{"bytes": ..., "path": ...}`` struct that
    parquet round-trips when the ``Image`` feature is not decoded, and a plain path/URL str.

    :param obj: The image cell.

    :returns: A ``PIL.Image.Image``.

    :raises TypeError: If the cell is not one of the supported forms.
    :raises ValueError: If an image struct carries neither bytes nor a path.
    """
    import io

    from PIL import Image

    if isinstance(obj, Image.Image):
        return obj
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return Image.open(io.BytesIO(obj))
    if isinstance(obj, dict):
        data = obj.get("bytes")
        if data:
            return Image.open(io.BytesIO(data))
        path = obj.get("path")
        if path:
            return Image.open(path)
        raise ValueError("Image struct has neither 'bytes' nor 'path'")
    if isinstance(obj, str):
        return Image.open(obj)
    raise TypeError(f"Unsupported image cell type: {type(obj)}")


def truncate_for_format(
    seq: Dict[str, Any],
    max_len: Optional[int],
    token_ids: Molmo2TokenIds,
    message_format: str,
) -> Dict[str, Any]:
    """:func:`truncate_example` for a source's selected tokenizer and serializer.

    The released Qwen layout protects only ``<im_patch>`` (the stage-1 sources' existing
    behaviour); the document layout protects every structural image token.

    :param seq: A built example.
    :param max_len: Maximum token count; ``None`` leaves the example unchanged.
    :param token_ids: The source's image token IDs.
    :param message_format: ``"qwen3"`` or ``"document"``.
    """
    if max_len is None:
        return seq
    return truncate_example(
        seq,
        max_len,
        image_patch_token_id=token_ids.im_patch_id,
        image_token_ids=token_ids.image_token_ids if message_format == "document" else None,
    )


def truncate_example(
    seq: Dict[str, Any],
    max_len: int,
    *,
    image_patch_token_id: int = IM_PATCH_ID,
    image_token_ids: Optional[Collection[int]] = None,
    recompute_root_subsegments: bool = False,
) -> Dict[str, Any]:
    """Right-truncate every per-token field of ``seq`` to ``max_len``.

    :param seq: A built example (as returned by the sequence builders).
    :param max_len: Maximum token count.
    :param image_patch_token_id: ``<im_patch>`` ID for the selected language model.
    :param image_token_ids: All structural image-token IDs. When supplied, truncation
        rejects any image structure in the discarded suffix, matching the vendor collator.
    :param recompute_root_subsegments: Drop a trailing branch whose response would be
        entirely truncated, then rescale surviving branch weights as mm_olmo does.

    :returns: The example with per-token fields truncated (other fields untouched).

    :raises ValueError: If truncation would drop image-structural tokens or every loss token.
    """
    if len(seq["input_ids"]) <= max_len:
        return seq
    original_branch_count = 0
    if recompute_root_subsegments and "subsegment_ids" in seq:
        subsegment_ids = seq["subsegment_ids"]
        original_branch_ids = [
            int(branch_id)
            for branch_id in np.unique(subsegment_ids)
            if branch_id != ATTEND_ALL_SUBSEGMENT_ID
        ]
        original_branch_count = len(original_branch_ids)
        # Vendor preprocessing stops before a branch whose first supervised token would
        # fall outside the context. Avoid retaining that branch's prompt without its answer.
        for branch_id in original_branch_ids:
            branch_positions = np.flatnonzero(subsegment_ids == branch_id)
            if branch_positions.size == 0 or branch_positions[0] >= max_len:
                continue
            retained_positions = branch_positions[branch_positions < max_len]
            if not np.any(seq["loss_masks"][retained_positions] > 0):
                max_len = min(max_len, int(branch_positions[0]))
                break
    protected_ids = image_token_ids or (image_patch_token_id,)
    if np.any(np.isin(seq["input_ids"][max_len:], list(protected_ids))):
        raise ValueError(
            "max_sequence_length too small: truncation would drop <im_patch> or other "
            "image-structural tokens (the complete image block must fit within the sequence)."
        )
    if not np.any(seq["loss_masks"][:max_len] > 0):
        raise ValueError(f"Truncation to {max_len} removed all loss tokens")
    n = len(seq["input_ids"])
    out = {
        k: (v[:max_len] if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == n else v)
        for k, v in seq.items()
    }
    if original_branch_count > 1 and "subsegment_ids" in out:
        surviving_branch_ids = np.unique(out["subsegment_ids"][out["loss_masks"] > 0])
        surviving_branch_ids = surviving_branch_ids[
            surviving_branch_ids != ATTEND_ALL_SUBSEGMENT_ID
        ]
        if 0 < len(surviving_branch_ids) < original_branch_count:
            out["loss_masks"] = out["loss_masks"] * np.sqrt(
                original_branch_count / len(surviving_branch_ids)
            )
    return out


_THREAD_ROW_SKIPS = threading.local()


def _get_thread_row_skip_count() -> int:
    return int(getattr(_THREAD_ROW_SKIPS, "count", 0))


def _record_thread_row_skip() -> None:
    _THREAD_ROW_SKIPS.count = _get_thread_row_skip_count() + 1


@contextmanager
def track_row_skips() -> Iterator[Callable[[], int]]:
    """Yield a callable returning the number of internal row skips on this thread inside the block."""
    before = _get_thread_row_skip_count()
    yield lambda: max(0, _get_thread_row_skip_count() - before)


def get_row_skip_stats(dataset) -> Dict[str, Any]:
    """Return per-source row-attempt and skip accounting for a dataset using
    :func:`get_example_with_skip`."""
    attempts = int(getattr(dataset, "_row_attempt_count", 0))
    skips = int(getattr(dataset, "_row_skip_count", 0))
    by_err = dict(getattr(dataset, "_row_skip_by_error", {}) or {})
    cfg = getattr(dataset, "config", None)
    source_path = getattr(cfg, "dataset_path", "") if cfg is not None else ""
    source_name = os.path.basename(str(source_path).rstrip("/")) if source_path else type(dataset).__name__
    return {
        "source": source_name,
        "dataset_class": type(dataset).__name__,
        "attempts": attempts,
        "skips": skips,
        "skip_rate": (skips / attempts) if attempts > 0 else 0.0,
        "by_error": by_err,
    }


def get_example_with_skip(
    dataset,
    index: int,
    size: int,
    epoch: int | None = None,
) -> Dict[str, np.ndarray]:
    """Build ``dataset._build(index)``, deterministically skipping over unusable rows.

    A corrupt image or a row whose supervision text parses to nothing must never raise out
    of ``__getitem__``: that kills the data worker and, under distributed packing, hangs the
    other ranks' collectives into a NCCL watchdog abort. Up to :data:`MAX_ROW_SKIP`
    subsequent rows are tried instead (wrapping at the end), which keeps the substitution
    deterministic and therefore identical across ranks and resumes.

    Skipped rows are counted and reported per source on the dataset (``_row_attempt_count``,
    ``_row_skip_count``, ``_row_skip_by_error``; queryable via :func:`get_row_skip_stats`) and
    recorded for :func:`track_row_skips`.

    :param dataset: Object exposing ``_build(i)`` and a mutable ``_warned`` counter.
    :param index: Requested row.
    :param size: Number of rows in the dataset.
    :param epoch: Optional source epoch. When set, call ``dataset._build(i, epoch)``;
        otherwise preserve the single-argument dataset interface.

    :returns: The built example.

    :raises OLMoConfigurationError: Immediately if ``dataset._build`` reports a fatal dataset or
        configuration integrity error.
    :raises RuntimeError: If :data:`MAX_ROW_SKIP` consecutive rows all failed.
    """
    cfg = getattr(dataset, "config", None)
    src_path = getattr(cfg, "dataset_path", "") if cfg is not None else ""
    src_tag = (
        f"{type(dataset).__name__}[{os.path.basename(str(src_path).rstrip('/'))}]"
        if src_path
        else type(dataset).__name__
    )
    dataset._row_attempt_count = int(getattr(dataset, "_row_attempt_count", 0)) + 1
    last: Optional[Exception] = None
    for step in range(MAX_ROW_SKIP):
        i = (index + step) % max(size, 1)
        try:
            return dataset._build(i) if epoch is None else dataset._build(i, epoch)
        except OLMoConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001 - never crash training on one bad row
            last = exc
            _record_thread_row_skip()
            total_skips = int(getattr(dataset, "_row_skip_count", 0)) + 1
            dataset._row_skip_count = total_skips
            by_err = getattr(dataset, "_row_skip_by_error", None)
            if not isinstance(by_err, dict):
                by_err = {}
                dataset._row_skip_by_error = by_err
            err_name = type(exc).__name__
            by_err[err_name] = by_err.get(err_name, 0) + 1
            if getattr(dataset, "_warned", 0) < 5:
                dataset._warned = getattr(dataset, "_warned", 0) + 1
                log.warning(
                    "%s: skipping row %d (%s: %s) [skips=%d/%d]",
                    src_tag,
                    i,
                    err_name,
                    exc,
                    total_skips,
                    dataset._row_attempt_count,
                )
            elif total_skips in (50, 500, 5000) or (
                total_skips >= 10000 and total_skips % 10000 == 0
            ):
                log.warning(
                    "%s: %d internal row substitutions out of %d draws (latest row=%d, errors=%s)",
                    src_tag,
                    total_skips,
                    dataset._row_attempt_count,
                    i,
                    by_err,
                )
    raise RuntimeError(
        f"{src_tag}: {MAX_ROW_SKIP} consecutive rows from {index} were unusable "
        f"(total_skips={getattr(dataset, '_row_skip_count', 0)}, errors={getattr(dataset, '_row_skip_by_error', {})})"
    ) from last


def validate_crop_config(
    max_crops: int,
    p_high_res: float = 0.0,
    high_res_max_crops: Optional[int] = None,
) -> None:
    """Validate crop budget and optional high-res crop sampling parameters."""
    if isinstance(max_crops, bool) or max_crops < 1:
        raise OLMoConfigurationError(f"max_crops must be at least 1, got {max_crops!r}")
    if not 0.0 <= p_high_res <= 1.0:
        raise OLMoConfigurationError(f"p_high_res must be in [0, 1], got {p_high_res!r}")
    if high_res_max_crops is not None and (
        isinstance(high_res_max_crops, bool) or high_res_max_crops < 1
    ):
        raise OLMoConfigurationError(
            f"high_res_max_crops must be at least 1, got {high_res_max_crops!r}"
        )


def validate_annotation_sampling(
    value: str,
    loss_token_weighting: Optional[str] = None,
) -> None:
    """Validate an ``annotation_sampling`` mode name and its ``loss_token_weighting``."""
    if value not in _ANNOTATION_SAMPLINGS:
        raise ValueError(
            f"annotation_sampling must be one of {_ANNOTATION_SAMPLINGS}, got {value!r}"
        )
    if (
        loss_token_weighting is not None
        and value in ("documents", "sequence")
        and loss_token_weighting != "none"
    ):
        raise ValueError(
            f"annotation_sampling={value!r} requires loss_token_weighting='none', "
            f"got {loss_token_weighting!r}"
        )


def validate_max_turns_per_doc(value: Optional[int], annotation_sampling: str) -> None:
    """Validate ``max_turns_per_doc`` against ``annotation_sampling``."""
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise OLMoConfigurationError(f"max_turns_per_doc must be a positive integer, got {value!r}")
    if annotation_sampling not in ("sequence", "documents"):
        raise OLMoConfigurationError(
            "max_turns_per_doc requires annotation_sampling='sequence' (or 'documents' with 1), "
            f"got annotation_sampling={annotation_sampling!r}"
        )
    if annotation_sampling == "documents" and value != 1:
        raise OLMoConfigurationError(
            "max_turns_per_doc > 1 requires annotation_sampling='sequence', not 'documents'"
        )


def select_annotation(seed: int, index: int, epoch: int, count: int) -> int:
    """Deterministically pick one of ``count`` annotations for ``annotation_sampling="one"``."""
    from .rng import make_random_state

    if count <= 0:
        raise ValueError("count must be positive")
    if count == 1:
        return 0
    return int(make_random_state(seed, index, epoch, _ANNOTATION_STREAM).randint(count))


def prepend_style_tag(style: Optional[str], text: str) -> str:
    """Prepend ``"<style>: "`` when ``style`` is set."""
    if not style:
        return text
    return f"{style}: {text}" if text else f"{style}:"


def write_keep_rows(
    path: str,
    rows: Sequence[int],
    prepared_rows: int,
    *,
    id_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Write a ``{"prepared_rows": N, "rows": [...]}`` row-filter JSON file.

    Pass ``id_sha256`` (the ordered-ID SHA-256 digest of the prepared dataset) whenever the
    prepared dataset carries stable row IDs so :func:`load_keep_rows` refuses keep lists applied
    to a rebuilt or reordered preparation with the same row count.
    """
    if isinstance(prepared_rows, bool) or not isinstance(prepared_rows, int) or prepared_rows <= 0:
        raise OLMoConfigurationError(
            f"prepared_rows must be a positive integer, got {prepared_rows!r}"
        )
    if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in rows):
        raise OLMoConfigurationError("rows must contain only integers")
    row_list = [int(i) for i in rows]
    if not row_list or min(row_list) < 0 or max(row_list) >= prepared_rows:
        raise OLMoConfigurationError(f"rows must be non-empty indices within [0, {prepared_rows})")
    payload: Dict[str, Any] = {"prepared_rows": prepared_rows, "rows": row_list}
    if id_sha256 is not None:
        if not isinstance(id_sha256, str) or not id_sha256:
            raise OLMoConfigurationError(f"id_sha256 must be a non-empty string, got {id_sha256!r}")
        payload["id_sha256"] = id_sha256
    with open(path, "w") as f:
        json.dump(payload, f)
    return payload


def load_keep_rows(
    path: str,
    expected_rows: int,
    source_desc: str = "dataset",
    *,
    expected_id_sha256: Optional[Union[str, Callable[[], str]]] = None,
    require_id_sha256: bool = False,
) -> np.ndarray:
    """Load and validate a ``{"prepared_rows": N, "rows": [...]}`` row-filter JSON file.

    When the JSON includes ``"id_sha256"``, verifies it against ``expected_id_sha256`` (a digest
    string or zero-argument callable) so a keep list built for a rebuilt or reordered preparation
    with the same row count is refused. When ``expected_id_sha256`` is supplied but the file omits
    ``"id_sha256"``, logs a warning (or raises if ``require_id_sha256=True``).
    """
    if not os.path.exists(path):
        raise OLMoConfigurationError(f"keep_rows_path not found: {path!r}")
    with open(path) as f:
        keep = json.load(f)
    if not isinstance(keep, dict) or "prepared_rows" not in keep or "rows" not in keep:
        raise OLMoConfigurationError(
            f"{path!r} must be a JSON object with 'prepared_rows' and 'rows'"
        )
    if isinstance(keep["prepared_rows"], bool) or keep["prepared_rows"] != expected_rows:
        raise OLMoConfigurationError(
            f"{path!r} was built for {keep['prepared_rows']} rows, "
            f"{source_desc!r} has {expected_rows}"
        )
    if "id_sha256" in keep:
        file_digest = keep["id_sha256"]
        if not isinstance(file_digest, str) or not file_digest:
            raise OLMoConfigurationError(f"{path!r} has invalid 'id_sha256': {file_digest!r}")
        if expected_id_sha256 is None:
            raise OLMoConfigurationError(
                f"{path!r} specifies 'id_sha256', which cannot be verified against {source_desc!r}"
            )
        actual_digest = expected_id_sha256() if callable(expected_id_sha256) else expected_id_sha256
        if file_digest != actual_digest:
            raise OLMoConfigurationError(f"{path!r}: row IDs do not match {source_desc!r}")
    elif expected_id_sha256 is not None:
        if require_id_sha256:
            raise OLMoConfigurationError(
                f"{path!r} is missing 'id_sha256' required to verify row identity for "
                f"{source_desc!r}"
            )
        log.warning(
            "%s: keep_rows file %r has no 'id_sha256'; row identity cannot be verified against "
            "same-count reorderings (regenerate with write_keep_rows(..., id_sha256=...))",
            source_desc,
            path,
        )
    raw_rows = keep["rows"]
    if not isinstance(raw_rows, list) or not all(
        isinstance(i, int) and not isinstance(i, bool) for i in raw_rows
    ):
        raise OLMoConfigurationError(f"{path!r} 'rows' must be a list of integers")
    rows = np.asarray(raw_rows, dtype=np.int64)
    if len(rows) == 0 or int(rows.min()) < 0 or int(rows.max()) >= expected_rows:
        raise OLMoConfigurationError(f"{path!r} lists no valid rows")
    return rows


def pread_exact(path: str, offset: int, size: int) -> bytes:
    """Read exactly ``size`` bytes at ``offset`` from ``path`` via ``os.pread``."""
    fd = os.open(path, os.O_RDONLY)
    try:
        chunks: List[bytes] = []
        remaining = size
        pos = offset
        while remaining > 0:
            chunk = os.pread(fd, remaining, pos)
            if not chunk:
                raise RuntimeError(f"{path}: read {size - remaining} of {size} bytes at {offset}")
            chunks.append(chunk)
            pos += len(chunk)
            remaining -= len(chunk)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)
    finally:
        os.close(fd)
