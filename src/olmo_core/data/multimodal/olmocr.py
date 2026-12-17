"""olmOCR-mix page transcription for Molmo2 stage-1.

Port of mm_olmo's ``OlmOcrMixConfig`` (``olmo/data/olmocr_datasets.py``), one of the two OCR
groups in its molmo3 stage-1 mixture (``launch_scripts/train_molmo3_stage1.py``,
``_base_mixture``). ``allenai/olmOCR-mix-1025`` holds, per subset (``documents``, ``books``,
``loc_transcripts``, ``national_archives``) and split (``train`` / ``eval``), one parquet of page
records plus the source PDFs. mm_olmo's ``download`` fetches those and expands every tarball
into ``pdfs/<chunk>/<arcname>``; this module reads that layout -- already materialised on weka
at :data:`~olmo_core.data.multimodal.paths.OLMOCR_MIX` -- and does not download.

Each example is one rendered page and its ``natural_text`` transcription. There is no question:
the user turn is just the style tag, the bare ``"olmocr:"`` (mm_olmo's name; its formatter has no
template for this style), and the assistant turn is the transcription
(``"No text found"`` for blank pages). Pages are rasterised on the fly with ``pypdfium2`` at a
longest side sampled from ``target_longest_image_dim_range`` for training (mm_olmo: 1024-2048)
and fixed (1536) otherwise, following olmOCR's own per-page DPI rule.

Transcriptions run long (documents pages: median ~580 tokens, p99 ~2900 with the Molmo2
tokenizer), so ``max_sequence_length`` should be set to the training sequence length; the
sequence is then tail-truncated like mm_olmo's preprocessor does.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from olmo_core.config import Config
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from .message_sequence import encode_sft_example
from .paths import OLMOCR_MIX
from .pixmo_cap import style_tag_prompt
from .sft_common import (
    EpochSeededExamples,
    SftMessageFormat,
    get_example_with_skip,
    load_hf_dataset,
    truncate_for_format,
    validate_crop_config,
)

__all__ = [
    "OLMOCR_STYLE",
    "OLMOCR_SUBSETS",
    "OLMOCR_SPLITS",
    "OlmOcrMixDatasetConfig",
    "OlmOcrMixDataset",
    "canonical_subset",
    "canonical_split",
    "render_pdf_page",
    "render_pdf_pages",
    "sample_target_image_dim",
]

log = logging.getLogger(__name__)

#: Style of page transcription in olmOCR's output form (reading order, HTML tables, ``\( \)`` /
#: ``\[ \]`` math); the user turn is this tag alone, ``"olmocr:"``, mm_olmo's name for it.
OLMOCR_STYLE = "olmocr"

#: Hub config names. The numeric prefix is part of the parquet / tarball filenames.
OLMOCR_SUBSETS: Tuple[str, ...] = (
    "00_documents",
    "01_books",
    "02_loc_transcripts",
    "03_national_archives",
)
OLMOCR_SPLITS: Tuple[str, ...] = ("train", "eval")

#: Columns the dataset reads; everything else in the parquet is provenance / flags.
_COLUMNS = ["id", "url", "page_number", "pdf_relpath", "primary_language", "natural_text"]


def canonical_subset(subset: str) -> str:
    """Accept either the hub name (``00_documents``) or the bare one (``documents``)."""
    if subset in OLMOCR_SUBSETS:
        return subset
    matches = [s for s in OLMOCR_SUBSETS if s.split("_", 1)[1] == subset]
    if not matches:
        bare = [s.split("_", 1)[1] for s in OLMOCR_SUBSETS]
        raise OLMoConfigurationError(
            f"Unknown olmOCR-mix subset {subset!r}, expected one of {bare} "
            f"(or a full name from {list(OLMOCR_SUBSETS)})"
        )
    return matches[0]


def canonical_split(split: str) -> str:
    """The hub calls the held-out split ``eval``; accept the repo's usual ``validation`` too."""
    if split == "validation":
        return "eval"
    if split not in OLMOCR_SPLITS:
        raise OLMoConfigurationError(
            f"Unknown olmOCR-mix split {split!r}, expected one of {list(OLMOCR_SPLITS)} "
            "or 'validation'"
        )
    return split


_TARBALL_SEP = ".tar.gz:"


def pdf_path_for(root: str, pdf_relpath: str) -> str:
    """Resolve a row's ``pdf_relpath`` to the expanded PDF.

    ``pdf_tarballs/00_documents_train_00000.tar.gz:0000/abc-1.pdf`` ->
    ``<root>/pdfs/00_documents_train_00000/0000/abc-1.pdf``. The separator is the colon right
    after the tarball name, so the split is on ``".tar.gz:"``: an arcname is a path and may
    itself contain a colon (mm_olmo's ``rsplit(":")`` would then cut inside it).
    """
    if _TARBALL_SEP not in pdf_relpath:
        raise ValueError(f"pdf_relpath {pdf_relpath!r} has no '{_TARBALL_SEP}' separator")
    tar_part, arcname = pdf_relpath.split(_TARBALL_SEP, 1)
    return os.path.join(root, "pdfs", os.path.basename(tar_part), arcname)


_PDFIUM_LOCK = threading.Lock()


def sample_target_image_dim(
    target_dim: int,
    target_dim_range: Optional[Tuple[int, int]],
    is_train: bool,
    rng: np.random.RandomState,
) -> int:
    """Draw a render longest-side dimension for training, or return ``target_dim``."""
    if target_dim_range is None or not is_train:
        return target_dim
    lo, hi = target_dim_range
    return int(rng.randint(lo, hi + 1))


def render_pdf_pages(
    pdf_source: Union[str, bytes],
    pages: Sequence[int],
    target_longest_image_dim: int,
    *,
    expect_single_page: bool = False,
) -> List[Any]:
    """Render selected 0-based ``pages`` from a PDF path or raw bytes to RGB PIL images.

    Each page is scaled so its longest side equals ``target_longest_image_dim`` pixels.
    Serialized behind ``_PDFIUM_LOCK`` because ``pypdfium2`` is not thread-safe.
    """
    try:
        import pypdfium2
    except ImportError as e:
        raise ImportError(
            "Rendering PDF pages requires pypdfium2 (`pip install pypdfium2`)."
        ) from e

    with _PDFIUM_LOCK:
        pdf = pypdfium2.PdfDocument(pdf_source)
        try:
            if expect_single_page and len(pdf) != 1:
                raise RuntimeError(
                    f"{pdf_source}: expected a pre-split single-page PDF, got {len(pdf)}"
                )
            images = []
            for p in pages:
                page = pdf[p]
                longest_dim = max(page.get_size())
                scale = target_longest_image_dim / longest_dim
                images.append(page.render(scale=scale).to_pil().convert("RGB"))
            return images
        finally:
            pdf.close()


def render_pdf_page(pdf_path: str, target_longest_image_dim: int):
    """Render a single-page PDF to an RGB PIL image with longest side ``target_longest_image_dim``."""
    return render_pdf_pages(pdf_path, (0,), target_longest_image_dim, expect_single_page=True)[0]


@dataclass
class OlmOcrMixDatasetConfig(Config):
    """One subset of olmOCR-mix-1025: transcribe a rendered PDF page (mm_olmo
    ``OlmOcrMixConfig``). Field names follow mm_olmo's."""

    subset: str = "documents"
    """``documents`` / ``books`` / ``loc_transcripts`` / ``national_archives`` (hub names with the
    numeric prefix are accepted too)."""

    split: str = "train"
    """``train`` or ``eval`` (``validation`` is an alias)."""

    dataset_path: str = OLMOCR_MIX
    """Root holding ``<subset>_<split>.parquet`` and the expanded ``pdfs/`` tree."""

    target_longest_image_dim_range: Optional[Tuple[int, int]] = (1024, 2048)
    """Training-time render size: the longest side is drawn uniformly from this inclusive range
    per example. ``None`` always renders at ``target_longest_image_dim``."""

    target_longest_image_dim: int = 1536
    """Render size (longest side) for the eval split, or for training when no range is set."""

    languages: Optional[Tuple[str, ...]] = ("en",)
    """Keep only rows whose ``primary_language`` (ISO 639-1; English is ~94% of the corpus) is
    listed. ``None`` keeps every language."""

    drop_empty_transcripts: bool = False
    """Drop rows whose ``natural_text`` is null or blank instead of emitting ``"No text found"``.
    Recommended for v9+: 9–16% of ``loc_transcripts`` and ``national_archives`` have empty
    ``natural_text`` even when the scan shows visible text."""

    max_crops: int = 8
    p_high_res: float = 0.0
    """Probability of cropping a training page with :attr:`high_res_max_crops` instead of
    :attr:`max_crops`."""
    high_res_max_crops: int = 24
    max_sequence_length: Optional[int] = None
    """Tail-truncate the built sequence to this many tokens (the image block always fits; an
    example left without loss tokens is rejected, and the loader skips it). Set it to the
    training sequence length: long pages otherwise overflow it."""

    loss_token_weighting: str = "none"
    """``"none"`` weights every response token equally, like the stage-1 caption source."""
    message_weight: Optional[float] = None
    """Scalar loss multiplier for this source (mm_olmo's ``ocr_weight``)."""
    token_ids: Molmo2TokenIds = field(default_factory=Molmo2TokenIds)
    """Image token IDs of the selected language-model tokenizer (set by the mixture)."""
    message_format: SftMessageFormat = "qwen3"
    """``"qwen3"`` (the released Molmo2 chat layout) or ``"document"`` (plain pretraining
    documents, for a language model trained without a chat template)."""

    seed: int = 0

    def validate(self):
        canonical_subset(self.subset)
        canonical_split(self.split)
        if self.target_longest_image_dim_range is not None:
            lo, hi = self.target_longest_image_dim_range
            if lo <= 0 or hi < lo:
                raise OLMoConfigurationError(
                    "target_longest_image_dim_range must be a positive (lo, hi) with lo <= hi, "
                    f"got {(lo, hi)}"
                )
        if self.target_longest_image_dim <= 0:
            raise OLMoConfigurationError("target_longest_image_dim must be positive")
        validate_crop_config(self.max_crops, self.p_high_res, self.high_res_max_crops)
        if self.languages is not None and len(self.languages) == 0:
            raise OLMoConfigurationError(
                "languages=() would filter out every row; use None to keep all languages"
            )

    def build(self, tokenizer) -> "OlmOcrMixDataset":
        self.validate()
        return OlmOcrMixDataset(self, tokenizer)


class OlmOcrMixDataset(EpochSeededExamples):
    """Map-style dataset over the (language-filtered) pages of one olmOCR-mix subset."""

    def __init__(self, config: OlmOcrMixDatasetConfig, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self.subset = canonical_subset(config.subset)
        self.split = canonical_split(config.split)
        self.parquet_path = os.path.join(config.dataset_path, f"{self.subset}_{self.split}.parquet")
        if not os.path.exists(self.parquet_path):
            raise FileNotFoundError(
                f"{self.parquet_path} not found; materialise olmOCR-mix with mm_olmo's "
                f"`OlmOcrMixConfig.download(subsets=[{config.subset!r}])` or point "
                "`dataset_path` at it"
            )
        # The parquet is one file, so `split="train"` here is just `load_dataset`'s name for it.
        self._data = load_hf_dataset(self.parquet_path, split="train", keep_columns=_COLUMNS)
        self._index = self._build_index()
        self._warned = 0
        log.info(
            "olmOCR-mix %s/%s: %d of %d pages kept (languages=%s)",
            self.subset,
            self.split,
            len(self._index),
            len(self._data),
            config.languages,
        )

    def _build_index(self) -> np.ndarray:
        """Rows passing the ``languages`` and ``drop_empty_transcripts`` filters, computed on the
        Arrow columns so no cache file is written."""
        mask = np.ones(len(self._data), dtype=bool)
        if self.config.languages is not None:
            import pyarrow as pa
            import pyarrow.compute as pc

            keep = pc.is_in(
                self._data.data.column("primary_language"),
                value_set=pa.array(list(self.config.languages)),
            )
            mask &= pc.fill_null(keep, False).to_numpy(zero_copy_only=False).astype(bool)
        if self.config.drop_empty_transcripts:
            import pyarrow.compute as pc

            trimmed = pc.utf8_trim_whitespace(self._data.data.column("natural_text"))
            non_empty = pc.greater(pc.utf8_length(trimmed), 0)
            mask &= pc.fill_null(non_empty, False).to_numpy(zero_copy_only=False).astype(bool)
        return np.flatnonzero(mask)

    def __len__(self) -> int:
        return len(self._index)

    # -- per-example pieces (mm_olmo `format_example` + the formatter's system prompt) --------

    def target_dim_for(self, rng: np.random.RandomState) -> int:
        """Render target for one example: sampled on train when a range is set, fixed otherwise
        (mm_olmo ``target_dim_for``)."""
        cfg = self.config
        return sample_target_image_dim(
            cfg.target_longest_image_dim,
            cfg.target_longest_image_dim_range,
            self.split == "train",
            rng,
        )

    def pdf_path(self, row: Dict[str, Any]) -> str:
        return pdf_path_for(self.config.dataset_path, row["pdf_relpath"])

    @staticmethod
    def transcription(row: Dict[str, Any]) -> str:
        """The target text; blank pages are transcribed as ``"No text found"`` (mm_olmo)."""
        return row["natural_text"] or "No text found"

    def user_prompt(self) -> str:
        """The user turn: only the style tag, since the ``olmocr`` style has no question
        (:func:`~.pixmo_cap.style_tag_prompt`)."""
        return style_tag_prompt(OLMOCR_STYLE)

    # -- example ---------------------------------------------------------------------------

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        """Build page ``index``, deterministically skipping unusable rows.

        A page whose PDF fails to render, or whose transcription leaves no loss tokens after
        truncation, must not raise out of here: it would spend the mixture loader's error budget
        and a run of them would abort training. Same policy as the other sources; see
        :func:`~olmo_core.data.multimodal.sft_common.get_example_with_skip`.
        """
        return get_example_with_skip(self, index, len(self))

    def _build(self, i: int, epoch: Optional[int] = None) -> Dict[str, np.ndarray]:
        cfg = self.config
        row = self._data[int(self._index[i])]
        # Per (row, epoch): `target_dim_for` samples a render size, which should vary by epoch.
        rng = self.epoch_rng(i, epoch)
        # mm_olmo draw order: the render size in `format_example`, then the formatter's prefix.
        target_dim = self.target_dim_for(rng)
        if cfg.drop_empty_transcripts:
            raw_text = row["natural_text"]
            if not isinstance(raw_text, str) or not raw_text.strip():
                raise ValueError(f"row {row.get('id')!r} has an empty natural_text")
        text = self.transcription(row)
        image = render_pdf_page(self.pdf_path(row), target_dim)
        prompt = self.user_prompt()
        # One image, one (tag, transcription) turn: the shared message encoder builds exactly the
        # stage-1 single-branch layout (user header + image block + tag, then the response).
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
