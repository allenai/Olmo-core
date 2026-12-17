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
    AnnotationSampling,
    EpochSeededExamples,
    SftMessageFormat,
    get_example_with_skip,
    pread_exact,
    select_annotation,
    truncate_for_format,
    validate_annotation_sampling,
    validate_max_turns_per_doc,
    validate_sft_message_format,
)

__all__ = [
    "PDFA_TASKS",
    "PdfaPagesDatasetConfig",
    "PdfaPagesDataset",
    "is_seo_spam_page",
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
#: Additional tokens reserved per extra ``transcribe_page`` branch when branching.
_EXTRA_TRANSCRIBE_RESERVE = 2000
#: Tokens reserved per extra ``find_page`` branch when branching.
_FIND_PAGE_RESERVE = 80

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
    r"(?im)^[ \t>*_(\[]*(?:please\s+)?notes?[*_]*:(?!\s*data\s+are\s+represented).*(?:"
    r"the image contains|not transcribed|not included in the (?:markdown|transcription|ocr)|"
    r"graphical element|as a placeholder|represented as (?:a )?placeholder|"
    r"cannot be (?:embedded|rendered|extracted|displayed)|"
    r"(?:actual )?image(?:s| file| path| url| data| link| collage)? (?:is|are) (?:not (?:available|provided|included)|represented as)|"
    r"alt[- ]text\s+(?:is\s+)?(?:used|provided|included)|as per instructions|"
    r"preserved (?:as[- ]is|as a note|as closely|in the markdown)|"
    r"in a real (?:implementation|scenario)|in actual implementation|"
    r"in practice,\s*you would replace"
    r").*$"
)
_SEO_LEAD_FMT = re.compile(r"^(?:\s*(?:<[^>]+>|[#*_`|>\-]+)\s*)+")
_SEO_SPAM_FIRST_LINE = re.compile(
    r"^(?:Read\s+PDF|Where\s+To\s+Download|Download\s+Free|Read\s+Free|Bookmark\s+File\s+PDF|"
    r"Access\s+Free|Get\s+Free|Download\s+File\s+PDF|Read\s+Online|Online\s+Library|Acces\s+PDF|"
    r"File\s+Type\s+PDF|Read\s+Book|Download\s+Ebook|Site\s+To\s+Download|Kindle\s+File\s+Format|"
    r"\[PDF\]\s+\S+)\b",
    re.IGNORECASE,
)
_SEO_SPAM_BODY = re.compile(
    r"(?:"
    r"Thank\s+you\s+(?:very\s+much\s+)?for\s+(?:reading|downloading)\b.{0,120}\b(?:people\s+have\s+search|as\s+you\s+may\s+know|maybe\s+you\s+have\s+knowledge|numerous\s+times)"
    r"|Recognizing\s+the\s+(?:pretension|artifice|mannerism|exaggeration)\s+ways\s+to\s+get\s+this\s+books?"
    r"|As\s+recognized,\s+adventure\s+as\s+(?:without\s+difficulty|capably|competently|skillfully)\s+as\s+experience"
    r"|Eventually,\s+you\s+will\s+(?:agreed|unquestionably|utterly|definitely|completely)\s+discover"
    r"|Right\s+here,\s+we\s+have\s+countless\s+(?:book|ebook)\b.{0,100}\bcollections\s+to\s+check\s+out"
    r"|When\s+somebody\s+should\s+go\s+to\s+the\s+(?:book|ebook)\s+stores?,\s+search\s+(?:foundation|instigation|establishment|launch|creation)"
    r"|You\s+might\s+not\s+require\s+more\s+(?:become\s+old|epoch|era|mature|period)\s+to\s+spend\s+to\s+go\s+to\s+the\s+(?:book|ebook)"
    r")",
    re.IGNORECASE | re.DOTALL,
)
_SEO_LEGIT_GUARD = re.compile(
    r"^(?:Online\s+Library\s+(?:Services?|Catalog|Guide|Policy|System|Resources?|Access)|"
    r"Read\s+Book\s+Club|Get\s+Free\s+(?:Wi-?Fi|Shipping|Quote|Advice|Help|Consultation)|"
    r"Access\s+Free\s+(?:School|Healthcare|Clinic|Legal|Public|Meal)|"
    r"Download\s+Free\s+(?:Adobe|Acrobat|Reader|Software|App|Trial)|"
    r"Read\s+Online\s+(?:Safety|Privacy|Terms|Help|Manual|Policy))\b",
    re.IGNORECASE,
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


def is_seo_spam_page(text: str) -> bool:
    """Return whether a PDFA page transcript matches a known SEO-spam PDF header or boilerplate
    template (e.g. ``"Read PDF ..."``, ``"Access Free ..."``, ``"Where To Download ..."``)."""
    if not text:
        return False
    head = text[:1000]
    if _SEO_SPAM_BODY.search(head):
        return True
    lines = [ln.strip() for ln in head.splitlines() if ln.strip()][:2]
    if not lines:
        return False
    first = _SEO_LEAD_FMT.sub("", lines[0]).strip()
    cands = [first]
    if len(lines) > 1 and (not first or len(first.split()) <= 2):
        cands.append(_SEO_LEAD_FMT.sub("", lines[1]).strip())
    for clean in cands:
        if not clean or _SEO_LEGIT_GUARD.search(clean):
            continue
        if _SEO_SPAM_FIRST_LINE.search(clean):
            return True
    return False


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
    targets: List[int]
    turns: List[Tuple[str, str]]

    @property
    def target(self) -> Optional[int]:
        return self.targets[0] if self.targets else None

    @property
    def turn(self) -> Tuple[str, str]:
        return self.turns[0]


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

    num_branches: Tuple[int, int] = (1, 1)
    """Inclusive ``(lo, hi)`` range of sibling branches per example for branchable multi-page tasks
    (``transcribe_page`` and ``find_page``). Drawn uniformly per ``(doc, epoch)`` and capped by
    the eligible pages or unique quotable lines in the window. ``(1, 1)`` keeps the unbranched
    single-turn example."""

    extra_find_page_branches: Tuple[int, int] = (0, 0)
    """Optional inclusive ``(lo, hi)`` range of additional ``find_page`` sibling branches attached
    to the same shared multi-page prefix for ``transcribe_page`` or ``missing_page`` (querying the
    shown pages only). ``(0, 0)`` disables multi-task branching."""

    annotation_sampling: AnnotationSampling = "all"
    """How multi-branch examples are serialized: ``"all"`` trains every branch as sibling branches
    sharing one multi-page image prefix; ``"one"`` keeps a single branch per ``(seed, index, epoch)``;
    ``"documents"`` emits each branch as its own document sharing the rendered crops; ``"sequence"``
    packs branches sequentially after one image prefix."""

    max_turns_per_doc: Optional[int] = None
    """With ``annotation_sampling="sequence"``, cap how many branches appear in each document
    before resetting ``document_ids`` and repeating the image prefix."""

    filter_seo_spam: bool = False
    """Drop whole SEO-spam PDFs at index-build time (for all tasks including ``page_ocr`` and
    ``page_order``). When ``seo_spam_keys_path`` is set, drops those precomputed document keys;
    on small datasets (<= 5,000 docs) without a precomputed file, scans transcripts at init."""
    seo_spam_keys_path: Optional[str] = None
    """Optional JSON file ``{"keys": [...]}`` listing document keys flagged as SEO spam."""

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
        b_lo, b_hi = self.num_branches
        if b_lo < 1 or b_hi < b_lo:
            raise OLMoConfigurationError(
                f"num_branches must be (lo >= 1, hi >= lo), got {(b_lo, b_hi)}"
            )
        if (b_lo, b_hi) != (1, 1) and self.task not in ("transcribe_page", "find_page"):
            raise OLMoConfigurationError(
                f"num_branches != (1, 1) is only supported for transcribe_page and find_page, "
                f"got task={self.task!r} with num_branches={(b_lo, b_hi)}"
            )
        fp_lo, fp_hi = self.extra_find_page_branches
        if fp_lo < 0 or fp_hi < fp_lo:
            raise OLMoConfigurationError(
                f"extra_find_page_branches must be (lo >= 0, hi >= lo), got {(fp_lo, fp_hi)}"
            )
        if (fp_lo, fp_hi) != (0, 0) and self.task not in ("transcribe_page", "missing_page"):
            raise OLMoConfigurationError(
                f"extra_find_page_branches is only supported for transcribe_page and missing_page, "
                f"got task={self.task!r} with extra_find_page_branches={(fp_lo, fp_hi)}"
            )
        validate_sft_message_format(self.message_format)
        validate_annotation_sampling(self.annotation_sampling, self.loss_token_weighting)
        validate_max_turns_per_doc(self.max_turns_per_doc, self.annotation_sampling)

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
        if config.filter_seo_spam and config.seo_spam_keys_path is not None:
            if not os.path.isfile(config.seo_spam_keys_path):
                raise FileNotFoundError(
                    f"PDFA SEO-spam key list not found: {config.seo_spam_keys_path}"
                )
            with open(config.seo_spam_keys_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            spam_keys = set(str(k) for k in (payload["keys"] if isinstance(payload, dict) else payload))
            all_keys = table["key"]
            spam_mask = np.fromiter(
                (str(k) not in spam_keys for k in all_keys), dtype=bool, count=len(all_keys)
            )
            keep &= spam_mask
        rows = np.flatnonzero(keep)
        if config.filter_seo_spam and config.seo_spam_keys_path is None:
            if len(rows) > 5000:
                raise OLMoConfigurationError(
                    "PdfaPagesDatasetConfig(filter_seo_spam=True) on >5,000 documents requires "
                    "seo_spam_keys_path so SEO-spam PDFs are filtered at index time without "
                    "per-row skips."
                )
            # Inline document-level scan for small / test datasets
            kept_rows = []
            lo_buckets = table["lo_bucket"]
            lo_offs = table["lo_off"]
            lo_sizes = table["lo_size"]
            for r in rows:
                b, o, sz = lo_buckets[r], lo_offs[r], lo_sizes[r]
                is_spam = False
                if b is not None and o is not None and sz is not None and int(b) >= 0 and int(o) >= 0 and int(sz) > 0:
                    path = os.path.join(config.dataset_path, "lighton", f"lighton-{int(b):03d}.jsonl")
                    rec = json.loads(pread_exact(path, int(o), int(sz)))
                    for p in rec.get("pages") or ():
                        if is_seo_spam_page(normalize_lighton_text(p[1])):
                            is_spam = True
                            break
                if not is_spam:
                    kept_rows.append(r)
            rows = np.asarray(kept_rows, dtype=np.int64)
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
        reserve = _ANSWER_RESERVE
        if cfg.num_branches != (1, 1) or cfg.extra_find_page_branches != (0, 0):
            if cfg.task == "transcribe_page":
                reserve += (cfg.num_branches[1] - 1) * _EXTRA_TRANSCRIBE_RESERVE
                reserve += cfg.extra_find_page_branches[1] * _FIND_PAGE_RESERVE
                if cfg.context_max_crops is not None and cfg.max_crops > cfg.context_max_crops:
                    max_targets = min(hi, cfg.num_branches[1] + cfg.extra_find_page_branches[1])
                    reserve += max_targets * (cfg.max_crops - cfg.context_max_crops) * _TOKENS_PER_CROP
            elif cfg.task == "find_page":
                reserve += (cfg.num_branches[1] - 1) * _FIND_PAGE_RESERVE
            elif cfg.task == "missing_page":
                reserve += cfg.extra_find_page_branches[1] * _FIND_PAGE_RESERVE
        return max(3, min(hi, (cfg.max_sequence_length - reserve) // per_page))

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        """Build example ``index``, deterministically skipping unusable rows
        (:func:`~olmo_core.data.multimodal.sft_common.get_example_with_skip`)."""
        return get_example_with_skip(self, index, len(self))

    def _sample_find_page_turns(
        self,
        doc: int,
        shown_pages: Sequence[int],
        texts: Dict[int, str],
        max_turns: int,
        rng: np.random.RandomState,
    ) -> Tuple[List[int], List[Tuple[str, str]]]:
        """Sample up to ``max_turns`` distinct ``find_page`` queries across ``shown_pages``.

        Prefers distinct pages first (one unique line per page), then fills any remaining budget
        round-robin with additional unused unique lines so queries span the whole window.
        """
        if max_turns <= 0:
            return [], []
        shown_set = set(shown_pages)
        candidates = sorted(p for p in shown_pages if p in texts)
        rng.shuffle(candidates)
        layer = self.text_layer(doc)
        prompts = _PROMPTS["find_page"]

        targets: List[int] = []
        turns: List[Tuple[str, str]] = []
        remaining_by_page: List[Tuple[int, List[str]]] = []

        for target in candidates:
            others = [t for p, t in texts.items() if p != target and p in shown_set]
            others += [layer[p] for p in shown_pages if p != target and p < len(layer)]
            lines = quotable_lines(texts[target], others)
            if not lines:
                continue
            order = list(range(len(lines)))
            rng.shuffle(order)
            shuffled = [lines[idx] for idx in order]
            line = shuffled.pop()
            prompt = prompts[rng.randint(len(prompts))].format(line=line)
            targets.append(target)
            turns.append((prompt, f"Page {target + 1}"))
            if len(turns) >= max_turns:
                return targets, turns
            if shuffled:
                remaining_by_page.append((target, shuffled))

        while len(turns) < max_turns and remaining_by_page:
            next_round: List[Tuple[int, List[str]]] = []
            for target, shuffled in remaining_by_page:
                if len(turns) >= max_turns:
                    break
                line = shuffled.pop()
                prompt = prompts[rng.randint(len(prompts))].format(line=line)
                targets.append(target)
                turns.append((prompt, f"Page {target + 1}"))
                if shuffled:
                    next_round.append((target, shuffled))
            remaining_by_page = next_round

        return targets, turns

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
            targets=[page],
            turns=[(prompts[rng.randint(len(prompts))], answer)],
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
                doc=doc, pages=shown, labels=None, crops=None, targets=[], turns=[(prompt, answer)]
            )

        raw = self.transcripts(doc)
        texts = {p: t for p in window if p in raw and (t := normalize_lighton_text(raw[p]))}
        if not texts:
            raise ValueError("no transcribed page in the run")
        candidates = sorted(texts)
        labels = [f"Page {p + 1}:" for p in window]

        if cfg.task == "find_page":
            if cfg.num_branches == (1, 1):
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
                            targets=[target],
                            turns=[(prompt.format(line=line), f"Page {target + 1}")],
                        )
                raise ValueError("no page of the run has a line found on no other page")
            n_find = int(rng.randint(cfg.num_branches[0], cfg.num_branches[1] + 1))
            find_targets, find_turns = self._sample_find_page_turns(doc, window, texts, n_find, rng)
            if not find_turns:
                raise ValueError("no page of the run has a line found on no other page")
            return _PagePlan(
                doc=doc,
                pages=window,
                labels=labels,
                crops=None,
                targets=find_targets,
                turns=find_turns,
            )

        if cfg.task == "missing_page":
            target = candidates[rng.randint(len(candidates))]
            shown = [p for p in window if p != target]
            targets = [target]
            turns: List[Tuple[str, str]] = [(prompt.format(page=target + 1), texts[target])]
            if cfg.extra_find_page_branches != (0, 0):
                n_find = int(
                    rng.randint(
                        cfg.extra_find_page_branches[0], cfg.extra_find_page_branches[1] + 1
                    )
                )
                extra_targets, extra_turns = self._sample_find_page_turns(
                    doc, shown, texts, n_find, rng
                )
                targets.extend(extra_targets)
                turns.extend(extra_turns)
            return _PagePlan(
                doc=doc,
                pages=shown,
                labels=[f"Page {p + 1}:" for p in shown],
                crops=None,
                targets=targets,
                turns=turns,
            )

        if cfg.num_branches == (1, 1) and cfg.extra_find_page_branches == (0, 0):
            target = candidates[rng.randint(len(candidates))]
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
                targets=[target],
                turns=[(prompt.format(page=target + 1), texts[target])],
            )

        n_transcribe = min(
            len(candidates), int(rng.randint(cfg.num_branches[0], cfg.num_branches[1] + 1))
        )
        chosen = [int(p) for p in rng.choice(candidates, size=n_transcribe, replace=False)]
        targets = list(chosen)
        turns = [
            (prompts[rng.randint(len(prompts))].format(page=target + 1), texts[target])
            for target in chosen
        ]
        if cfg.extra_find_page_branches != (0, 0):
            n_find = int(
                rng.randint(cfg.extra_find_page_branches[0], cfg.extra_find_page_branches[1] + 1)
            )
            extra_targets, extra_turns = self._sample_find_page_turns(
                doc, window, texts, n_find, rng
            )
            targets.extend(extra_targets)
            turns.extend(extra_turns)
        target_set = set(targets)
        crops = (
            [cfg.max_crops if p in target_set else cfg.context_max_crops for p in window]
            if cfg.context_max_crops is not None
            else None
        )
        return _PagePlan(
            doc=doc,
            pages=window,
            labels=labels,
            crops=crops,
            targets=targets,
            turns=turns,
        )

    def _plan(self, i: int, rng: np.random.RandomState) -> _PagePlan:
        """Choose the document, shown pages, labels, and ``(prompt, answer)`` turns."""
        if not self.multi_page:
            return self._plan_single_page(i, rng)
        return self._plan_multi_page(i, rng)

    def _build(self, i: int, epoch: Optional[int] = None) -> Dict[str, np.ndarray]:
        cfg = self.config
        rng = self.epoch_rng(i, epoch)
        target_dim = self.target_dim_for(rng)
        plan = self._plan(i, rng)
        turns = plan.turns
        if cfg.annotation_sampling == "one" and len(turns) > 1:
            k = select_annotation(cfg.seed, i, self.resolve_epoch(epoch), len(turns))
            turns = [turns[k]]
        images = render_pdf_pages(self.pdf_bytes(plan.doc), plan.pages, target_dim)
        seq = encode_sft_example(
            self.tokenizer,
            images,
            turns,
            max_crops=cfg.max_crops,
            max_images=len(images),
            image_labels=plan.labels,
            per_image_max_crops=plan.crops,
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
