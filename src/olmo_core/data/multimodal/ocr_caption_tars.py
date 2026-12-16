"""Webdataset-style caption tars for Molmo2 stage-1 (the oe-encoder ``*_v6_tars`` OCR sources).

Layout: a directory of ``.tar`` shards in which every sample is an image member (``<key>.jpg`` /
``<key>.png``) next to a ``<key>.json`` member. The JSON always carries ``caption`` (and a
``dense_caption`` duplicate of it); OCR-type sources wrap the transcription in ``<text>...</text>``,
and per-source extras (``url`` / ``page`` / ``n_words`` / ``image_classes``) are ignored. The
sources and their styles live in :mod:`olmo_core.data.multimodal.mixtures.ocr`.

A map-style dataset needs random access, but tar has no index: :class:`TarShardIndex` scans every
shard's headers once (seeking over member data, roughly a second per GB) and caches the member
offsets as an ``.npz`` keyed by the shards' names, sizes and mtimes, so later ranks and runs load
it instantly. Examples are built like olmOCR-mix pages: the user turn is the style tag only, the
assistant turn is the text, tail-truncated to ``max_sequence_length``.
"""

from __future__ import annotations

import glob
import hashlib
import io
import json
import logging
import os
import re
import tarfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from olmo_core.config import Config
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from .message_sequence import encode_sft_example
from .pixmo_cap import style_tag_prompt
from .sft_common import (
    EpochSeededExamples,
    SftMessageFormat,
    get_example_with_skip,
    truncate_for_format,
    validate_crop_config,
    validate_sft_message_format,
)

__all__ = [
    "TarShardIndex",
    "OcrCaptionTarsDatasetConfig",
    "OcrCaptionTarsDataset",
    "strip_text_tags",
    "has_consecutive_repeats",
    "collapse_consecutive_repeats",
    "default_index_cache_dir",
]

log = logging.getLogger(__name__)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

INDEX_FORMAT_VERSION = 2
"""Bumped when the cached ``.npz`` layout changes, so an old cache is ignored rather than
mis-read (v2 stores ``keys`` as unicode; v1 stored ASCII-only bytes)."""
_TEXT_TAG_RE = re.compile(r"^\s*<text>\s*(.*?)\s*</text>\s*$", re.S)
_EDGE_PUNCT_RE = re.compile(r"^[^\w]+|[^\w]+$")


def strip_text_tags(text: str) -> str:
    """Drop the ``<text>...</text>`` wrapper the OCR-type sources put around a transcription
    (only the outer pair; anything inside is kept verbatim)."""
    m = _TEXT_TAG_RE.match(text)
    return m.group(1) if m else text


def _normalize_repeat_token(tok: str) -> str:
    stripped = _EDGE_PUNCT_RE.sub("", tok).lower()
    return stripped if stripped else tok.lower()


def has_consecutive_repeats(text: str, max_repeats: int, *, ngram_max: int = 1) -> bool:
    """Return ``True`` if ``text`` contains any 1..``ngram_max``-word phrase repeated more than
    ``max_repeats`` times consecutively (case- and edge-punctuation-insensitive)."""
    if max_repeats < 1 or ngram_max < 1:
        raise ValueError("max_repeats and ngram_max must be >= 1")
    norm = [_normalize_repeat_token(t) for t in text.split()]
    n = len(norm)
    needed = max_repeats + 1
    for g in range(1, min(ngram_max, n // needed) + 1):
        limit = n - needed * g + 1
        for i in range(limit):
            unit = norm[i : i + g]
            if all(norm[i + k * g : i + (k + 1) * g] == unit for k in range(1, needed)):
                return True
    return False


def collapse_consecutive_repeats(text: str, max_repeats: int, *, ngram_max: int = 1) -> str:
    """Collapse any consecutive repetition of a 1..``ngram_max``-word phrase exceeding
    ``max_repeats`` occurrences down to ``max_repeats`` copies."""
    if max_repeats < 1 or ngram_max < 1:
        raise ValueError("max_repeats and ngram_max must be >= 1")
    tokens = text.split()
    if len(tokens) <= max_repeats:
        return text
    for g in range(1, ngram_max + 1):
        norm = [_normalize_repeat_token(t) for t in tokens]
        out: List[str] = []
        i = 0
        n = len(tokens)
        while i < n:
            if i + g <= n:
                unit = norm[i : i + g]
                run = 1
                while i + (run + 1) * g <= n and norm[i + run * g : i + (run + 1) * g] == unit:
                    run += 1
                if run > max_repeats:
                    out.extend(tokens[i : i + max_repeats * g])
                    i += run * g
                    continue
            out.append(tokens[i])
            i += 1
        tokens = out
    return " ".join(tokens)


def default_index_cache_dir() -> str:
    """Where shard indices are cached: ``$OLMO_CORE_TAR_INDEX_DIR``, else next to the HF datasets
    cache (``$HF_DATASETS_CACHE/olmo_core_tar_index``), else ``~/.cache/olmo_core/tar_index``."""
    explicit = os.environ.get("OLMO_CORE_TAR_INDEX_DIR")
    if explicit:
        return explicit
    hf = os.environ.get("HF_DATASETS_CACHE")
    if hf:
        return os.path.join(hf, "olmo_core_tar_index")
    return os.path.join(os.path.expanduser("~"), ".cache", "olmo_core", "tar_index")


def _scan_shard(path: str) -> Tuple[List[str], np.ndarray]:
    """One shard's complete ``(image, json)`` pairs, in tar order.

    :returns: ``(keys, offsets)`` with ``offsets`` an ``(n, 4)`` int64 array of
        ``image_offset, image_size, json_offset, json_size``. Members without a partner (or with
        an unexpected extension) are skipped.
    """
    images: Dict[str, Tuple[int, int]] = {}
    jsons: Dict[str, Tuple[int, int]] = {}
    order: List[str] = []
    seen: Set[str] = set()  # membership on the list would make this scan O(n^2) in shard size
    with tarfile.open(path) as tf:  # random-access mode: `next()` seeks past member data
        for m in tf:
            if not m.isfile():
                continue
            stem, ext = os.path.splitext(m.name)
            ext = ext.lower()
            if ext == ".json":
                jsons[stem] = (m.offset_data, m.size)
            elif ext in IMAGE_EXTENSIONS:
                images[stem] = (m.offset_data, m.size)
            else:
                continue
            if stem not in seen:
                seen.add(stem)
                order.append(stem)
    keys = [k for k in order if k in images and k in jsons]
    offsets = np.asarray([[*images[k], *jsons[k]] for k in keys], dtype=np.int64).reshape(
        len(keys), 4
    )
    return keys, offsets


@dataclass
class TarShardIndex:
    """Member offsets of every ``(image, json)`` sample across a directory of tar shards."""

    shards: List[str]
    """Absolute shard paths, sorted; ``shard_idx`` indexes into this list."""
    keys: np.ndarray
    """``(N,)`` sample keys (unicode ``str_`` dtype), for provenance. Not ``bytes_``: numpy
    encodes str to bytes through the ASCII codec, so a single non-ASCII member name would raise
    ``UnicodeEncodeError`` out of ``__init__`` -- at mixture-build time, where the loader's
    per-example error tolerance does not apply, and after paying the whole shard scan. Nothing
    constrains tar member names to ASCII; the shards sampled so far happen to be clean (0
    non-ASCII keys in 13,884 samples across six sources), so this is a guard, not a live fix."""
    shard_idx: np.ndarray
    """``(N,)`` int32 shard of each sample."""
    offsets: np.ndarray
    """``(N, 4)`` int64: image offset, image size, json offset, json size."""

    def __len__(self) -> int:
        return len(self.keys)

    @staticmethod
    def list_shards(dataset_path: str, shard_glob: str = "*.tar") -> List[str]:
        shards = sorted(glob.glob(os.path.join(dataset_path, shard_glob)))
        if not shards:
            raise FileNotFoundError(f"No shards matching {shard_glob!r} under {dataset_path}")
        return shards

    @staticmethod
    def fingerprint(shards: Sequence[str]) -> str:
        """Hash of the shards' basenames, sizes and mtimes: any change invalidates the cache."""
        h = hashlib.sha1()
        for s in shards:
            st = os.stat(s)
            h.update(f"{os.path.basename(s)}\t{st.st_size}\t{int(st.st_mtime)}\n".encode())
        return h.hexdigest()[:16]

    @classmethod
    def build(cls, shards: Sequence[str], *, num_threads: int = 8) -> "TarShardIndex":
        """Scan the shards' headers (in parallel: the cost is weka seek latency)."""
        shards = list(shards)
        with ThreadPoolExecutor(max(1, num_threads)) as ex:
            scanned = list(ex.map(_scan_shard, shards))
        keys: List[str] = []
        shard_idx: List[np.ndarray] = []
        offsets: List[np.ndarray] = []
        for i, (ks, offs) in enumerate(scanned):
            keys.extend(ks)
            shard_idx.append(np.full(len(ks), i, dtype=np.int32))
            offsets.append(offs)
        return cls(
            shards=shards,
            keys=np.asarray(keys, dtype=np.str_),
            shard_idx=np.concatenate(shard_idx) if shard_idx else np.zeros(0, dtype=np.int32),
            offsets=np.concatenate(offsets) if offsets else np.zeros((0, 4), dtype=np.int64),
        )

    def save(self, path: str) -> None:
        """Atomic write (temp file + ``os.replace``), so a concurrent reader never sees a partial
        index.

        The temp name carries a uuid rather than only the pid: several ranks (or two threads) can
        build the same entry at once, and on separate container hosts sharing one cache
        filesystem their pids collide, which would let two writers interleave into one temp file.
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
        try:
            with open(tmp, "wb") as f:
                np.savez(
                    f,
                    shards=np.asarray(self.shards, dtype=np.str_),
                    keys=self.keys,
                    shard_idx=self.shard_idx,
                    offsets=self.offsets,
                )
            os.replace(tmp, path)
        except BaseException:
            # Never leave a half-written temp behind for the next run to trip over.
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    @classmethod
    def load(cls, path: str) -> "TarShardIndex":
        with np.load(path) as z:
            return cls(
                shards=[str(s) for s in z["shards"]],
                keys=z["keys"],
                shard_idx=z["shard_idx"],
                offsets=z["offsets"],
            )

    @classmethod
    def load_or_build(
        cls,
        dataset_path: str,
        *,
        shard_glob: str = "*.tar",
        cache_dir: Optional[str] = None,
        num_threads: int = 8,
    ) -> "TarShardIndex":
        """The cached index for ``dataset_path``'s shards, scanning and caching it if missing."""
        shards = cls.list_shards(dataset_path, shard_glob)
        cache_dir = cache_dir or default_index_cache_dir()
        name = os.path.basename(os.path.normpath(dataset_path)) or "tars"
        cache_path = os.path.join(
            cache_dir, f"{name}-v{INDEX_FORMAT_VERSION}-{cls.fingerprint(shards)}.npz"
        )
        if os.path.exists(cache_path):
            try:
                index = cls.load(cache_path)
            except Exception as e:  # noqa: BLE001 - a damaged cache must not end the run
                log.warning("Ignoring unreadable index cache %s (%s); rebuilding", cache_path, e)
            else:
                if index.shards == shards:
                    return index
        log.info("Indexing %d tar shard(s) under %s ...", len(shards), dataset_path)
        index = cls.build(shards, num_threads=num_threads)
        index.save(cache_path)
        log.info("Indexed %d samples -> %s", len(index), cache_path)
        return index

    def read_sample(self, i: int) -> Tuple[bytes, bytes]:
        """``(image_bytes, json_bytes)`` of sample ``i`` (one open + two seek-reads)."""
        img_off, img_size, js_off, js_size = (int(x) for x in self.offsets[i])
        with open(self.shards[int(self.shard_idx[i])], "rb") as f:
            f.seek(img_off)
            image = f.read(img_size)
            f.seek(js_off)
            meta = f.read(js_size)
        return image, meta


@dataclass
class OcrCaptionTarsDatasetConfig(Config):
    """One caption-tars source: image -> free text behind a style tag."""

    dataset_path: str = ""
    """Directory of ``.tar`` shards (see :mod:`.mixtures.ocr` for the known sources)."""

    style: str = "textocr"
    """Style name shown in the user turn's tag; see :mod:`.mixtures.ocr` for the ones the tar
    sources use (``olmocr`` / ``textocr``)."""

    text_field: str = "caption"
    """JSON field holding the target text."""

    strip_text_tags: bool = True
    """Drop the ``<text>...</text>`` wrapper of OCR-type sources so the target is the bare text,
    like olmOCR-mix's ``natural_text``."""

    max_consecutive_repeats: Optional[int] = None
    """Optional spam filter targeting consecutive repeated words/phrases (e.g. ``2`` flags any
    run of ``>= 3`` identical consecutive words in ``textocr_v6_tars``). ``None`` disables filtering."""

    repeat_ngram_max: int = 1
    """Maximum n-gram length checked by :attr:`max_consecutive_repeats` (``1`` checks single
    words; e.g. ``4`` also catches repeated 2-4 word OCR loops)."""

    repeat_filter_mode: str = "drop"
    """Action when :attr:`max_consecutive_repeats` triggers: ``"drop"`` skips the sample via
    :func:`~.sft_common.get_example_with_skip`, ``"collapse"`` trims repeated runs to
    :attr:`max_consecutive_repeats` occurrences."""

    shard_glob: str = "*.tar"
    exclude_keys_path: Optional[str] = None
    """Optional JSON file listing tar member stems to drop (e.g. eval-deduplicated keys)."""
    index_cache_dir: Optional[str] = None
    """Where the shard index is cached; ``None`` -> :func:`default_index_cache_dir`."""
    index_threads: int = 8

    max_crops: int = 8
    p_high_res: float = 0.0
    """Probability that a training example is cropped with :attr:`high_res_max_crops` instead of
    :attr:`max_crops`."""
    high_res_max_crops: int = 24
    max_sequence_length: Optional[int] = None
    """Tail-truncate the built sequence to this many tokens (see :func:`~.sft_common.truncate_example`)."""
    loss_token_weighting: str = "none"
    """``"none"`` weights every response token equally, like the stage-1 caption source."""
    message_weight: Optional[float] = None
    token_ids: Molmo2TokenIds = field(default_factory=Molmo2TokenIds)
    """Image token IDs of the selected language-model tokenizer (set by the mixture)."""
    message_format: SftMessageFormat = "qwen3"
    """``"qwen3"`` (the released Molmo2 chat layout) or ``"document"`` (plain pretraining
    documents, for a language model trained without a chat template)."""
    seed: int = 0

    def validate(self):
        if not self.dataset_path:
            raise OLMoConfigurationError("dataset_path must point at a directory of tar shards")
        if not self.style:
            raise OLMoConfigurationError("style must be a non-empty style name")
        if not self.text_field:
            raise OLMoConfigurationError("text_field must be a JSON field name")
        if self.index_threads < 1:
            raise OLMoConfigurationError("index_threads must be >= 1")
        if self.max_consecutive_repeats is not None and self.max_consecutive_repeats < 1:
            raise OLMoConfigurationError(
                f"max_consecutive_repeats must be None or >= 1, got {self.max_consecutive_repeats}"
            )
        if self.repeat_ngram_max < 1:
            raise OLMoConfigurationError(
                f"repeat_ngram_max must be >= 1, got {self.repeat_ngram_max}"
            )
        if self.repeat_filter_mode not in ("drop", "collapse"):
            raise OLMoConfigurationError(
                f"repeat_filter_mode must be 'drop' or 'collapse', got {self.repeat_filter_mode!r}"
            )
        validate_sft_message_format(self.message_format)
        validate_crop_config(self.max_crops, self.p_high_res, self.high_res_max_crops)

    def build(self, tokenizer) -> "OcrCaptionTarsDataset":
        self.validate()
        return OcrCaptionTarsDataset(self, tokenizer)


class OcrCaptionTarsDataset(EpochSeededExamples):
    """Map-style dataset over the ``(image, json)`` samples of a directory of tar shards."""

    def __init__(self, config: OcrCaptionTarsDatasetConfig, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self.index = TarShardIndex.load_or_build(
            config.dataset_path,
            shard_glob=config.shard_glob,
            cache_dir=config.index_cache_dir,
            num_threads=config.index_threads,
        )
        self.n_excluded = 0
        if config.exclude_keys_path is not None:
            if not os.path.isfile(config.exclude_keys_path):
                raise OLMoConfigurationError(
                    f"exclude_keys_path {config.exclude_keys_path!r} does not exist"
                )
            with open(config.exclude_keys_path) as f:
                raw = json.load(f)
            if not isinstance(raw, list):
                raise OLMoConfigurationError(
                    f"exclude_keys_path {config.exclude_keys_path!r} must be a JSON list"
                )
            excluded = set(raw)
            if excluded:
                keep = np.fromiter(
                    (str(k) not in excluded for k in self.index.keys),
                    dtype=bool,
                    count=len(self.index.keys),
                )
                self.n_excluded = int((~keep).sum())
                self.index = TarShardIndex(
                    shards=self.index.shards,
                    keys=self.index.keys[keep],
                    shard_idx=self.index.shard_idx[keep],
                    offsets=self.index.offsets[keep],
                )
        self._lock = threading.Lock()
        self._warned = 0
        log.info(
            "caption tars %s (style=%s): %d samples in %d shards (%d excluded)",
            config.dataset_path,
            config.style,
            len(self.index),
            len(self.index.shards),
            self.n_excluded,
        )

    def __len__(self) -> int:
        return len(self.index)

    def key(self, i: int) -> str:
        """This sample's tar member stem (provenance; not used to build the example)."""
        return str(self.index.keys[i])

    def text(self, meta: Dict) -> str:
        """The target text of a decoded JSON record."""
        cfg = self.config
        raw = meta.get(cfg.text_field)
        if not isinstance(raw, str):
            raise ValueError(f"JSON field {cfg.text_field!r} missing or not a string")
        text = strip_text_tags(raw) if cfg.strip_text_tags else raw
        if not text.strip():
            raise ValueError("empty target text")
        if cfg.max_consecutive_repeats is not None:
            if cfg.repeat_filter_mode == "drop":
                if has_consecutive_repeats(
                    text, cfg.max_consecutive_repeats, ngram_max=cfg.repeat_ngram_max
                ):
                    raise ValueError("repeated token spam")
            else:
                text = collapse_consecutive_repeats(
                    text, cfg.max_consecutive_repeats, ngram_max=cfg.repeat_ngram_max
                )
        return text

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        """Build row ``index``, deterministically skipping rows with no usable target.

        An unusable row -- a blank caption, an undecodable image, a truncation that leaves no loss
        tokens -- must not raise out of here: it would spend the mixture loader's error budget
        (``max_consecutive_data_errors``) and a run of them inside one shard would abort training.
        Blank captions are plausible for the scene-text sources in particular, since not every
        photo holds legible text, though the shards sampled so far contain none. Same policy as
        ``finevision`` / ``mmfinereason``; see
        :func:`~olmo_core.data.multimodal.sft_common.get_example_with_skip`.
        """
        return get_example_with_skip(self, index, len(self))

    def _build(self, i: int, epoch: Optional[int] = None) -> Dict[str, np.ndarray]:
        from PIL import Image

        cfg = self.config
        image_bytes, json_bytes = self.index.read_sample(i)
        text = self.text(json.loads(json_bytes))
        image = Image.open(io.BytesIO(image_bytes))
        rng = self.epoch_rng(i, epoch)
        prompt = style_tag_prompt(cfg.style)
        seq = encode_sft_example(
            self.tokenizer,
            image,
            [(prompt, text)],
            max_crops=cfg.max_crops,
            p_high_res=cfg.p_high_res,
            high_res_max_crops=cfg.high_res_max_crops,
            loss_token_weighting=cfg.loss_token_weighting,
            message_weight=cfg.message_weight,
            token_ids=cfg.token_ids,
            message_format=cfg.message_format,
            shuffle_rng=rng,
        )
        return truncate_for_format(seq, cfg.max_sequence_length, cfg.token_ids, cfg.message_format)
