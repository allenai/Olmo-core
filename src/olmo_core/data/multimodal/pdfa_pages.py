"""PDFA pages with LightOn transcripts: page transcription and multi-page document tasks.

Reads a pre-indexed store of ``pixparse/pdfa-eng-wds`` PDFs joined with page transcripts from
``lightonai/LightOnOCR-mix-0126`` at :data:`~.paths.PDFA_PAGES`:

* ``index.parquet``: one row per document with its page count, split, and byte offsets;
* ``pdfa/pdfa-NNNN.tar``: the PDF bytes, read with ``pread`` at ``pdf_off``;
* ``lighton/lighton-XXX.jsonl``: one line per document with its transcribed pages, read with
  ``pread`` at ``lo_off`` (not every page has a transcript).

Pages are rasterised on the fly with ``pypdfium2``. One source is one task (:data:`PDFA_TASKS`):

``page_ocr``
    One page, transcribed. Every transcribed page of every document is one example.
``transcribe_page``
    A run of consecutive pages, each written after its page label (``"Page 12:"``); the answer
    transcribes one of them.
``missing_page``
    The same run with one page left out; the answer is that page's text.
``find_page``
    The same run and a line quoted from one page, found on no other page of the run (checked
    against the other pages' transcripts and their PDF text layer); the answer is the page number.
``page_order``
    A run of consecutive pages in shuffled order, labelled ``"Image k"``; the answer lists the
    image numbers in reading order.

For multi-page tasks an example is one document, and each epoch draws a new run of pages and a
new target from it.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from olmo_core.config import Config
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from .message_sequence import encode_sft_example
from .olmocr import render_pdf_pages, sample_target_image_dim
from .paths import PDFA_PAGES
from .sft_common import (
    EpochSeededExamples,
    SftMessageFormat,
    get_example_with_skip,
    pread_exact,
    truncate_for_format,
    validate_sft_message_format,
)

__all__ = [
    "PDFA_TASKS",
    "PdfaPagesDatasetConfig",
    "PdfaPagesDataset",
    "normalize_lighton_text",
    "quotable_lines",
    "render_pdf_pages",
]

log = logging.getLogger(__name__)

PDFA_TASKS: Tuple[str, ...] = (
    "page_ocr",
    "transcribe_page",
    "missing_page",
    "find_page",
    "page_order",
)

#: Upper bound on image tokens per crop, used to size a run of pages before rendering.
_TOKENS_PER_CROP = 140
#: Tokens reserved for the prompt and answer when sizing a run of pages.
_ANSWER_RESERVE = 3500

_PROMPTS: Dict[str, Tuple[str, ...]] = {
    "page_ocr": (
        "Transcribe this page to Markdown.",
        "Write out the text of this page in Markdown.",
        "Convert this page to Markdown, in reading order.",
    ),
    "transcribe_page": (
        "Transcribe page {page} to Markdown.",
        "Write out the text of page {page} in Markdown.",
        "Convert page {page} of this document to Markdown, in reading order.",
    ),
    "missing_page": (
        "Page {page} of this document is missing. Write the text of page {page} in Markdown.",
        "Page {page} is not shown. Write out what page {page} says, in Markdown.",
    ),
    "find_page": (
        'Question: Which page contains this line? "{line}"\nAnswer:',
        'Question: On which page does this line appear? "{line}"\nAnswer:',
    ),
    "page_order": (
        "Question: These images are consecutive pages of one document, in shuffled order. "
        "List the image numbers in reading order.\nAnswer:",
        "Question: The pages of this document were shuffled. In which order should the images "
        "be read? Give the image numbers.\nAnswer:",
    ),
}

_STYLE_ATTR = re.compile(r'\s+(?:style|class|border|cellpadding|cellspacing)="[^"]*"')
_WRAPPER_TAG = re.compile(r"</?(?:div|span)\b[^>]*>")
_IMAGE_MARK = re.compile(r"!\[[^\]]*\]\([^)]*\)|<!--.*?-->|<img\b[^>]*>", re.S)
_TEACHER_NOTE = re.compile(
    r"(?im)^[ \t>*_(\[]*note:.*(?:the image contains|not transcribed|not included in the "
    r"(?:markdown|transcription)|graphical element).*$"
)
_BLANK_RUN = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)+")
_MARKUP = re.compile(r"<[^>]+>|[#*_`|>]+|\$+|\\[()\[\]]")
_SPACE = re.compile(r"\s+")


def normalize_lighton_text(text: str) -> str:
    """Clean one LightOn page transcript for use as a target.

    Removes inline CSS and table attributes, ``<div>`` / ``<span>`` layout wrappers (keeping their
    content), image placeholders, and boilerplate notes about omitted elements.

    :param text: The ``content`` field of a LightOnOCR-mix row.

    :returns: The cleaned transcript; empty if nothing is left.
    """
    text = _IMAGE_MARK.sub("", text)
    text = _TEACHER_NOTE.sub("", text)
    text = _STYLE_ATTR.sub("", text)
    text = _WRAPPER_TAG.sub("", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return _BLANK_RUN.sub("\n\n", text).strip()


def _plain(text: str) -> str:
    """Text with markup removed, case folded and whitespace collapsed (for line matching)."""
    return _SPACE.sub(" ", _MARKUP.sub(" ", text)).strip().casefold()


def quotable_lines(text: str, others: Sequence[str]) -> List[str]:
    """Lines of ``text`` that identify its page among ``others``.

    A line qualifies if, with markup removed, it has 30 to 160 characters and at least five
    words, and its case-folded form occurs in none of the other pages' texts. Repeated headers
    and footers therefore never qualify.

    :param text: The target page's transcript.
    :param others: The texts of every other page in the run.

    :returns: The qualifying lines, markup removed, in page order.
    """
    haystack = [_plain(o) for o in others]
    out = []
    for line in text.split("\n"):
        line = _SPACE.sub(" ", _MARKUP.sub(" ", line)).strip()
        if not 30 <= len(line) <= 160 or len(line.split()) < 5 or '"' in line:
            continue
        folded = line.casefold()
        if not any(folded in h for h in haystack):
            out.append(line)
    return out


@dataclass(frozen=True)
class _PagePlan:
    doc: int
    pages: List[int]
    labels: Optional[List[str]]
    crops: Optional[List[int]]
    target: Optional[int]
    turn: Tuple[str, str]


@dataclass
class PdfaPagesDatasetConfig(Config):
    """One task over the PDFA pages build (see the module docstring)."""

    task: str = "page_ocr"
    """One of :data:`PDFA_TASKS`."""

    split: str = "train"
    """``train`` or ``heldout``."""

    dataset_path: str = PDFA_PAGES
    """Root holding ``index.parquet``, ``pdfa/`` and ``lighton/``."""

    min_doc_pages: int = 1
    """Keep only documents with at least this many pages."""

    window_pages: Tuple[int, int] = (4, 32)
    """Multi-page tasks: the run length is drawn uniformly from this inclusive range, then
    limited by the document, by ``max_sequence_length`` and (``page_order``) by 20."""

    min_coverage: float = 0.8
    """Transcript-dependent multi-page tasks: keep documents with a transcript for at least this
    share of pages (ignored by ``page_order``)."""

    target_longest_image_dim_range: Optional[Tuple[int, int]] = (1024, 2048)
    """Training-time render size: the longest side is drawn uniformly from this inclusive range
    per example. ``None``, or the ``heldout`` split, renders at ``target_longest_image_dim``."""

    target_longest_image_dim: int = 1536

    max_crops: int = 8
    context_max_crops: Optional[int] = None
    """``transcribe_page``: crop budget of the pages that are not the target (default
    ``max_crops``). The other tasks read every page at ``max_crops``."""

    max_sequence_length: Optional[int] = None
    """Longest example in tokens. A run of pages is sized to fit; a transcript is tail-truncated."""

    loss_token_weighting: str = "none"
    message_weight: Optional[float] = None
    token_ids: Molmo2TokenIds = field(default_factory=Molmo2TokenIds)
    """Image token IDs of the selected language-model tokenizer (set by the mixture)."""
    message_format: SftMessageFormat = "qwen3"
    seed: int = 0

    def validate(self):
        if not self.dataset_path:
            raise OLMoConfigurationError("dataset_path must point at a PDFA pages directory")
        if self.task not in PDFA_TASKS:
            raise OLMoConfigurationError(f"task must be one of {PDFA_TASKS}, got {self.task!r}")
        if self.split not in ("train", "heldout"):
            raise OLMoConfigurationError(f"split must be train or heldout, got {self.split!r}")
        if self.min_doc_pages < 1:
            raise OLMoConfigurationError(f"min_doc_pages must be >= 1, got {self.min_doc_pages}")
        if not 0.0 <= self.min_coverage <= 1.0:
            raise OLMoConfigurationError(f"min_coverage must be in [0, 1], got {self.min_coverage}")
        lo, hi = self.window_pages
        if lo < 3 or hi < lo:
            raise OLMoConfigurationError(
                f"window_pages must be (lo >= 3, hi >= lo), got {(lo, hi)}"
            )
        if self.target_longest_image_dim_range is not None:
            lo, hi = self.target_longest_image_dim_range
            if lo <= 0 or hi < lo:
                raise OLMoConfigurationError(
                    f"target_longest_image_dim_range must be a positive (lo, hi), got {(lo, hi)}"
                )
        if self.target_longest_image_dim <= 0:
            raise OLMoConfigurationError("target_longest_image_dim must be positive")
        if self.max_crops < 1:
            raise OLMoConfigurationError(f"max_crops must be >= 1, got {self.max_crops}")
        if self.context_max_crops is not None and self.context_max_crops < 1:
            raise OLMoConfigurationError(
                f"context_max_crops must be >= 1, got {self.context_max_crops}"
            )
        if self.max_sequence_length is not None and self.max_sequence_length <= 0:
            raise OLMoConfigurationError(
                f"max_sequence_length must be positive, got {self.max_sequence_length}"
            )
        validate_sft_message_format(self.message_format)

    def build(self, tokenizer) -> "PdfaPagesDataset":
        self.validate()
        return PdfaPagesDataset(self, tokenizer)


class PdfaPagesDataset(EpochSeededExamples):
    """Map-style dataset over the PDFA pages build for one task."""

    def __init__(self, config: PdfaPagesDatasetConfig, tokenizer):
        import pyarrow.parquet as pq

        self.config = config
        self.tokenizer = tokenizer
        self.multi_page = config.task != "page_ocr"
        self._needs_transcripts = config.task != "page_order"
        index_path = os.path.join(config.dataset_path, "index.parquet")
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"PDFA pages index not found: {index_path}")
        columns = [
            "key",
            "shard",
            "pages",
            "pdf_off",
            "pdf_size",
            "split",
            "lo_bucket",
            "lo_off",
            "lo_size",
            "lo_pages",
            "lines_off",
            "lines_size",
        ]
        table = pq.read_table(index_path, columns=columns).to_pydict()
        pages = np.asarray(table["pages"], dtype=np.int64)
        lo_pages = np.asarray([0 if v is None else v for v in table["lo_pages"]], dtype=np.int64)
        keep = np.asarray(table["split"]) == config.split
        if self._needs_transcripts:
            keep &= lo_pages > 0
        keep &= pages >= config.min_doc_pages
        if self.multi_page:
            keep &= pages >= config.window_pages[0]
            if self._needs_transcripts:
                keep &= lo_pages >= config.min_coverage * pages
        rows = np.flatnonzero(keep)
        self._docs = {
            name: np.asarray(table[name])[rows]
            for name in (
                "shard",
                "pages",
                "pdf_off",
                "pdf_size",
                "lo_bucket",
                "lo_off",
                "lo_size",
                "lines_off",
                "lines_size",
            )
        }
        self._keys = [table["key"][i] for i in rows]
        self._page_ends = np.cumsum(lo_pages[rows])  # page_ocr: example -> document
        self._warned = 0
        log.info(
            "PDFA pages %s/%s: %d documents, %d examples",
            config.task,
            config.split,
            len(rows),
            len(self),
        )

    def __len__(self) -> int:
        if self.multi_page:
            return len(self._keys)
        return int(self._page_ends[-1]) if len(self._page_ends) else 0

    # -- reading ---------------------------------------------------------------------------

    def _pdfa_tar_path(self, doc: int) -> str:
        return os.path.join(
            self.config.dataset_path, "pdfa", f"pdfa-{int(self._docs['shard'][doc]):04d}.tar"
        )

    def pdf_bytes(self, doc: int) -> bytes:
        """The PDF of document ``doc`` (an index into the kept documents)."""
        d = self._docs
        return pread_exact(
            self._pdfa_tar_path(doc), int(d["pdf_off"][doc]), int(d["pdf_size"][doc])
        )

    def text_layer(self, doc: int) -> List[str]:
        """The PDF text layer of document ``doc``: one string per page (empty for scans)."""
        d = self._docs
        raw = pread_exact(
            self._pdfa_tar_path(doc), int(d["lines_off"][doc]), int(d["lines_size"][doc])
        )
        record = json.loads(raw)
        return ["\n".join(lines) for lines in record["lines"]]

    def transcripts(self, doc: int) -> Dict[int, str]:
        """Zero-based page index -> raw LightOn transcript, for the transcribed pages."""
        d = self._docs
        lo_bucket, lo_off, lo_size = d["lo_bucket"][doc], d["lo_off"][doc], d["lo_size"][doc]
        if (
            lo_bucket is None
            or lo_off is None
            or lo_size is None
            or int(lo_bucket) < 0
            or int(lo_off) < 0
            or int(lo_size) <= 0
        ):
            return {}
        path = os.path.join(
            self.config.dataset_path, "lighton", f"lighton-{int(lo_bucket):03d}.jsonl"
        )
        record = json.loads(pread_exact(path, int(lo_off), int(lo_size)))
        if record["key"] != self._keys[doc]:
            raise RuntimeError(f"LightOn record {record['key']} read for {self._keys[doc]}")
        return {int(p[0]): p[1] for p in record["pages"]}

    # -- example ---------------------------------------------------------------------------

    def target_dim_for(self, rng: np.random.RandomState) -> int:
        """Render size of one example: sampled on train when a range is set, fixed otherwise."""
        cfg = self.config
        return sample_target_image_dim(
            cfg.target_longest_image_dim,
            cfg.target_longest_image_dim_range,
            cfg.split == "train",
            rng,
        )

    def max_window(self) -> int:
        """Most pages a run can hold within ``max_sequence_length`` (an upper-bound estimate)."""
        cfg = self.config
        hi = cfg.window_pages[1] if cfg.task != "page_order" else min(cfg.window_pages[1], 20)
        if cfg.max_sequence_length is None:
            return hi
        crops = (
            cfg.max_crops
            if cfg.task != "transcribe_page"
            else (cfg.context_max_crops or cfg.max_crops)
        )
        per_page = _TOKENS_PER_CROP * (crops + 1) + 8
        return max(3, min(hi, (cfg.max_sequence_length - _ANSWER_RESERVE) // per_page))

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        """Build example ``index``, deterministically skipping unusable rows
        (:func:`~olmo_core.data.multimodal.sft_common.get_example_with_skip`)."""
        return get_example_with_skip(self, index, len(self))

    def _plan_single_page(self, i: int, rng: np.random.RandomState) -> _PagePlan:
        prompts = _PROMPTS[self.config.task]
        doc = int(np.searchsorted(self._page_ends, i, side="right"))
        nth = i - (int(self._page_ends[doc - 1]) if doc else 0)
        texts = self.transcripts(doc)
        page = sorted(texts)[nth]
        answer = normalize_lighton_text(texts[page])
        if not answer:
            raise ValueError("empty transcript")
        return _PagePlan(
            doc=doc,
            pages=[page],
            labels=None,
            crops=None,
            target=page,
            turn=(prompts[rng.randint(len(prompts))], answer),
        )

    def _plan_multi_page(self, doc: int, rng: np.random.RandomState) -> _PagePlan:
        cfg = self.config
        prompts = _PROMPTS[cfg.task]
        n_pages = int(self._docs["pages"][doc])
        width = min(
            int(rng.randint(cfg.window_pages[0], cfg.window_pages[1] + 1)),
            n_pages,
            self.max_window(),
        )
        start = int(rng.randint(0, n_pages - width + 1))
        window = list(range(start, start + width))
        prompt = prompts[rng.randint(len(prompts))]

        if cfg.task == "page_order":
            order = rng.permutation(width)
            shown = [window[j] for j in order]
            answer = ", ".join(str(int(k) + 1) for k in np.argsort(order))
            return _PagePlan(
                doc=doc, pages=shown, labels=None, crops=None, target=None, turn=(prompt, answer)
            )

        raw = self.transcripts(doc)
        texts = {p: t for p in window if p in raw and (t := normalize_lighton_text(raw[p]))}
        if not texts:
            raise ValueError("no transcribed page in the run")
        candidates = sorted(texts)
        labels = [f"Page {p + 1}:" for p in window]

        if cfg.task == "find_page":
            rng.shuffle(candidates)
            layer = self.text_layer(doc)
            for target in candidates:
                others = [t for p, t in texts.items() if p != target]
                others += [layer[p] for p in window if p != target and p < len(layer)]
                lines = quotable_lines(texts[target], others)
                if lines:
                    line = lines[rng.randint(len(lines))]
                    return _PagePlan(
                        doc=doc,
                        pages=window,
                        labels=labels,
                        crops=None,
                        target=target,
                        turn=(prompt.format(line=line), f"Page {target + 1}"),
                    )
            raise ValueError("no page of the run has a line found on no other page")

        target = candidates[rng.randint(len(candidates))]
        prompt = prompt.format(page=target + 1)
        if cfg.task == "missing_page":
            shown = [p for p in window if p != target]
            return _PagePlan(
                doc=doc,
                pages=shown,
                labels=[f"Page {p + 1}:" for p in shown],
                crops=None,
                target=target,
                turn=(prompt, texts[target]),
            )
        crops = (
            [cfg.max_crops if p == target else cfg.context_max_crops for p in window]
            if cfg.context_max_crops is not None
            else None
        )
        return _PagePlan(
            doc=doc,
            pages=window,
            labels=labels,
            crops=crops,
            target=target,
            turn=(prompt, texts[target]),
        )

    def _plan(self, i: int, rng: np.random.RandomState) -> _PagePlan:
        """Choose the document, shown pages, labels, and (prompt, answer) turn."""
        if not self.multi_page:
            return self._plan_single_page(i, rng)
        return self._plan_multi_page(i, rng)

    def _build(self, i: int, epoch: Optional[int] = None) -> Dict[str, np.ndarray]:
        cfg = self.config
        rng = self.epoch_rng(i, epoch)
        target_dim = self.target_dim_for(rng)
        plan = self._plan(i, rng)
        images = render_pdf_pages(self.pdf_bytes(plan.doc), plan.pages, target_dim)
        seq = encode_sft_example(
            self.tokenizer,
            images,
            [plan.turn],
            max_crops=cfg.max_crops,
            max_images=len(images),
            image_labels=plan.labels,
            per_image_max_crops=plan.crops,
            loss_token_weighting=cfg.loss_token_weighting,
            message_weight=cfg.message_weight,
            token_ids=cfg.token_ids,
            message_format=cfg.message_format,
            shuffle_rng=rng,
        )
        return truncate_for_format(seq, cfg.max_sequence_length, cfg.token_ids, cfg.message_format)
