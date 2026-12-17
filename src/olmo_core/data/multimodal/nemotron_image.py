"""Subsets of NVIDIA's Nemotron-Image-Training v3 / v3.5 for the stage-1 vision mixture.

The releases ship text only: each JSONL row is a ``messages`` conversation whose user turn names
an image by a path or key in its upstream dataset, and the images must be fetched from there.
:func:`prepare_nemotron_subset` does that once per subset: it downloads the subset's JSONL at a
pinned revision, parses and cleans the conversations, fetches every referenced image from its
upstream copy (:data:`NEMOTRON_IMAGE_SOURCES`), and saves rows of ``id`` / ``image`` (encoded
bytes, long side at most :data:`MAX_IMAGE_SIDE`) / ``prompts`` / ``responses`` with
``save_to_disk`` under ``<dataset_path>/<subset>``. Rows whose image cannot be fetched are
dropped and counted in ``<subset>/prepare_stats.json``.

The subsets are English and single-image. Two kinds are used:

* captions (``openimages_1``, ``openimages_2``, ``cc3m``: Qwen3-VL detailed captions, behind a
  ``detailed_caption`` tag; ``textcaps_commercial``: one-sentence captions that read the image's
  text, behind ``text_caption``). Filler openings ("Of course.", "This is a detailed description
  of ...") are dropped (:func:`clean_caption`).
* reasoning (``ecd`` charts, ``deepvision_reasoning`` visual logic puzzles,
  ``babyvision_reasoning`` early-vision perception puzzles, ``hopchain_fintabnet`` and
  ``hopchain_qa`` multi-hop questions over financial-report and web-PDF pages, ``raven``
  matrices), each behind a ``*_reasoning`` tag of its own. The ``<think>`` trace is trained, as the text mid-training mix trains its reasoning
  traces: the response is ``<think>\\n{trace}\\n</think>\\n{answer}`` in plain text
  (:func:`clean_reasoning`), and rows whose trace never closes or whose answer is empty are
  dropped.

Every source's user turn is its question behind its ``"<style>:"`` tag, as the stage-1 academic
sources do (``chart_reasoning: Which platform has ...``).

A caption source can train on other captions than the prepared ones: a caption overrides file
(:func:`write_caption_overrides`) holds one caption per prepared row, and
:attr:`NemotronImageDatasetConfig.caption_overrides` makes it the row's response behind the bare
``"<style>:"`` tag (dropping the prepared question, which was written for the original answer).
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
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
)

import numpy as np

from olmo_core.config import Config
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from .dataset_compat import (
    BATCH_INDEX,
    IndexedArrow,
    update_ordered_id_digest,
    write_batch_index,
)
from .message_sequence import encode_sft_example
from .paths import NEMOTRON_IMAGE, OE_ENCODER_DATA
from .pixmo_cap import style_tag_prompt
from .sft_common import (
    EpochSeededExamples,
    SftMessageFormat,
    get_example_with_skip,
    load_keep_rows,
    prepend_style_tag,
    truncate_for_format,
    validate_crop_config,
    validate_sft_message_format,
)

_IndexedArrow = IndexedArrow

__all__ = [
    "NEMOTRON_RELEASES",
    "NEMOTRON_SUBSETS",
    "NEMOTRON_IMAGE_SOURCES",
    "NemotronSubset",
    "NemotronImageDatasetConfig",
    "NemotronImageDataset",
    "clean_caption",
    "clean_reasoning",
    "strip_think_tags",
    "has_user_meta_reasoning",
    "parse_conversation",
    "prepare_nemotron_subset",
    "write_batch_index",
    "write_caption_overrides",
    "BATCH_INDEX",
]

log = logging.getLogger(__name__)

NEMOTRON_RELEASES: Dict[str, Tuple[str, str]] = {
    "v3": ("nvidia/Nemotron-Image-Training-v3", "7656391d4d4cb11ec3722b34f10d499435de0460"),
    "v3.5": ("nvidia/Nemotron-Image-Training-v3.5", "b82fcf11cb83b08fd11858f41a79b0cd0681f5b4"),
}
"""HF dataset repo and pinned revision of each release."""

MAX_IMAGE_SIDE = 1536
"""Images with a longer side are downscaled to it (and re-encoded as JPEG) when prepared. The
stage-1 processor tiles at most 8 crops, about 1,000 pixels a side, so nothing it sees is lost."""


@dataclass(frozen=True)
class NemotronSubset:
    """One Nemotron subset as a stage-1 source."""

    release: str
    """``"v3"`` or ``"v3.5"`` (:data:`NEMOTRON_RELEASES`)."""
    subset: str
    """The subset's directory in the release (its JSONL is ``<subset>/<subset>.jsonl``)."""
    style: str
    """The task tag in front of the user turn."""
    images: str
    """Key of the image source in :data:`NEMOTRON_IMAGE_SOURCES`."""
    reasoning: bool
    """Train the ``<think>`` trace (:func:`clean_reasoning`) rather than a caption
    (:func:`clean_caption`)."""


NEMOTRON_SUBSETS: Dict[str, NemotronSubset] = {
    "nemotron_openimages_1": NemotronSubset(
        "v3", "openimages_1", "detailed_caption", "openimages", False
    ),
    "nemotron_openimages_2": NemotronSubset(
        "v3", "openimages_2", "detailed_caption", "openimages", False
    ),
    "nemotron_cc3m": NemotronSubset("v3", "cc3m", "detailed_caption", "cc3m", False),
    "nemotron_textcaps": NemotronSubset(
        "v3", "textcaps_commercial", "text_caption", "textcaps", False
    ),
    "nemotron_ecd": NemotronSubset("v3", "ecd", "chart_reasoning", "ecd", True),
    "nemotron_deepvision": NemotronSubset(
        "v3.5", "deepvision_reasoning", "visual_logic_reasoning", "deepvision", True
    ),
    "nemotron_babyvision": NemotronSubset(
        "v3.5", "babyvision_reasoning", "visual_perception_reasoning", "babyvision", True
    ),
    "nemotron_fintabnet": NemotronSubset(
        "v3.5", "hopchain_fintabnet", "table_multihop_reasoning", "fintabnet", True
    ),
    "nemotron_hopchain": NemotronSubset(
        "v3.5", "hopchain_qa", "doc_multihop_reasoning", "hopchain", True
    ),
    "nemotron_raven": NemotronSubset("v3", "raven", "matrix_puzzle_reasoning", "raven", True),
}
"""The stage-1 sources, keyed by their mixture source names. Left out on purpose:
``visualpuzzles_reasoning`` and ``vision_language_reasoning`` (their images are the
VisualPuzzles and SpatialEval benchmarks), ``slake_med`` (more rows than Slake's English train
split), ``sa_finance_*`` (the JSONL names its images by file name only, with no URL), ``turing``
(no image source given) and ``pmc_vqa`` (2,000 rows)."""


# ---------------------------------------------------------------------------
# Conversation parsing and cleaning
# ---------------------------------------------------------------------------

_CAPTION_FILLER = re.compile(
    r"^\s*(of course[.,!]?|based on the image provided,|this is a detailed description of)"
    r"[^\n]*(\n+|$)",
    re.IGNORECASE,
)


def clean_caption(text: str) -> Optional[str]:
    """A caption without a filler opening line (``"Of course. Here is ..."``,
    ``"This is a detailed description of the provided image."``), or ``None`` when nothing is
    left."""
    text = _CAPTION_FILLER.sub("", text.strip(), count=1).strip()
    return text or None


def clean_reasoning(text: str) -> Optional[str]:
    """A reasoning response as ``<think>\\n{trace}\\n</think>\\n{answer}``, or ``None`` when it
    has no closed, non-empty trace followed by a non-empty answer."""
    text = text.strip()
    if text.count("<think>") != 1 or text.count("</think>") != 1 or not text.startswith("<think>"):
        return None
    trace, answer = text[len("<think>") :].split("</think>")
    trace, answer = trace.strip(), answer.strip()
    if not trace or not answer:
        return None
    return f"<think>\n{trace}\n</think>\n{answer}"


_USER_META_REASONING = re.compile(r"\bthe user\b", re.IGNORECASE)


def has_user_meta_reasoning(responses: Sequence[str]) -> bool:
    """Return whether any reasoning response contains third-person SFT meta-CoT references
    (``"The user..."``).

    On ``nemotron_babyvision``, this splits the bimodal pool right down the seam into the bloated
    third-person SFT-CoT half (median ~474 words) vs the short grounded half (~48K rows, median
    ~120 words).
    """
    return any(isinstance(r, str) and bool(_USER_META_REASONING.search(r)) for r in responses)


def strip_think_tags(text: str) -> str:
    """Strip ``<think>``/``</think>`` wrapper tags from a reasoning response while preserving
    both the reasoning trace and final answer as ``{trace}\\n\\n{answer}``.
    """
    stripped = text.strip()
    if stripped.startswith("<think>") and "</think>" in stripped:
        trace, answer = stripped[len("<think>") :].split("</think>", 1)
        trace, answer = trace.strip(), answer.strip()
        if trace and answer:
            return f"{trace}\n\n{answer}"
        return trace or answer
    return text


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(
        c if isinstance(c, str) else c.get("text", "")
        for c in content
        if isinstance(c, str) or c.get("type") == "text"
    )


def _content_images(content: Any) -> List[str]:
    if isinstance(content, str):
        return []
    return [c["image"] for c in content if isinstance(c, dict) and c.get("type") == "image"]


def parse_conversation(
    row: Dict[str, Any], clean: Callable[[str], Optional[str]]
) -> Optional[Tuple[str, List[str], List[str]]]:
    """``(image reference, prompts, responses)`` of one JSONL row, or ``None`` unless it is a
    single-image conversation of alternating user and assistant turns, with the image in the
    first user turn and every response surviving ``clean``."""
    messages = [m for m in row["messages"] if m["role"] != "system"]
    if not messages or len(messages) % 2:
        return None
    images: List[Tuple[int, str]] = []
    prompts: List[str] = []
    responses: List[str] = []
    for k, message in enumerate(messages):
        if message["role"] != ("user" if k % 2 == 0 else "assistant"):
            return None
        if k % 2 == 0:
            images.extend((k, ref) for ref in _content_images(message["content"]))
            prompts.append(_content_text(message["content"]).strip())
        else:
            response = clean(_content_text(message["content"]))
            if response is None:
                return None
            responses.append(response)
    if len(images) != 1 or images[0][0] != 0 or not prompts[0]:
        return None
    return images[0][1], prompts, responses


# ---------------------------------------------------------------------------
# Image sources (preparation only)
# ---------------------------------------------------------------------------


_SHARD_IMAGES = 250
"""Images per work item of the sources fetched by reference, small enough that decoding and
re-encoding spreads over every worker."""


def _chunks(items: Sequence[str], size: int) -> List[List[str]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


@dataclass(frozen=True)
class _UrlSource:
    """Images fetched over HTTP: ``url(ref)`` for each reference."""

    url: Callable[[str], str]
    threads: int = 32
    headers: Tuple[Tuple[str, str], ...] = ()

    def shards(self, needed: Sequence[str]) -> List[Any]:
        return _chunks(sorted(needed), _SHARD_IMAGES)

    def fetch(self, shard: List[str], needed: set) -> Iterator[Tuple[str, bytes]]:
        from concurrent.futures import ThreadPoolExecutor

        import requests

        session = requests.Session()
        session.headers.update(dict(self.headers))

        def get(ref: str) -> Tuple[str, Optional[bytes]]:
            for _ in range(3):
                try:
                    r = session.get(self.url(ref), timeout=60)
                    if r.status_code == 200:
                        return ref, r.content
                    if r.status_code == 404:
                        break
                except requests.RequestException:
                    pass
            return ref, None

        with ThreadPoolExecutor(self.threads) as pool:
            for ref, data in pool.map(get, shard):
                if data is not None:
                    yield ref, data


@dataclass(frozen=True)
class _TarSource:
    """Images inside tar files; ``ref(member name)`` is the JSONL reference of a member, or
    ``None`` for members that are not images."""

    pattern: str
    ref: Callable[[str], Optional[str]]

    def shards(self, needed: Sequence[str]) -> List[Any]:
        files = sorted(glob.glob(self.pattern))
        if not files:
            raise OLMoConfigurationError(f"no tar files match {self.pattern!r}")
        return files

    def fetch(self, shard: str, needed: set) -> Iterator[Tuple[str, bytes]]:
        with tarfile.open(shard, "r|*") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                ref = self.ref(member.name)
                if ref is not None and ref in needed:
                    stream = tar.extractfile(member)
                    if stream is not None:
                        yield ref, stream.read()


@dataclass(frozen=True)
class _DirectorySource:
    """Images under ``root`` at the JSONL reference's relative path."""

    root: str

    def shards(self, needed: Sequence[str]) -> List[Any]:
        return _chunks(sorted(needed), _SHARD_IMAGES)

    def fetch(self, shard: List[str], needed: set) -> Iterator[Tuple[str, bytes]]:
        for ref in shard:
            path = os.path.join(self.root, ref)
            if os.path.isfile(path):
                with open(path, "rb") as f:
                    yield ref, f.read()


@dataclass(frozen=True)
class _Sha256ParquetSource:
    """Images embedded in a parquet column, referenced as ``<prefix><sha256 of the bytes>.png``
    (NVIDIA's key for images it took from parquet releases)."""

    path: str
    column: str
    prefix: str

    def shards(self, needed: Sequence[str]) -> List[Any]:
        import pyarrow.parquet as pq

        if not os.path.isfile(self.path):
            raise OLMoConfigurationError(f"{self.path!r} does not exist")
        return list(range(pq.ParquetFile(self.path).num_row_groups))

    def fetch(self, shard: int, needed: set) -> Iterator[Tuple[str, bytes]]:
        import pyarrow.parquet as pq

        column = pq.ParquetFile(self.path).read_row_group(shard, columns=[self.column])
        for value in column.column(self.column).to_pylist():
            for image in value if isinstance(value, list) else [value]:
                data = image.get("bytes") if isinstance(image, dict) else None
                if data:
                    ref = f"{self.prefix}{hashlib.sha256(data).hexdigest()}.png"
                    if ref in needed:
                        yield ref, data


@dataclass(frozen=True)
class _CombinedSource:
    """Several sources, each serving the references its predicate accepts."""

    parts: Tuple[Tuple[Callable[[str], bool], Any], ...]

    def shards(self, needed: Sequence[str]) -> List[Any]:
        return [
            (k, shard)
            for k, (accepts, source) in enumerate(self.parts)
            for shard in source.shards([ref for ref in needed if accepts(ref)])
        ]

    def fetch(self, shard: Tuple[int, Any], needed: set) -> Iterator[Tuple[str, bytes]]:
        k, inner = shard
        return self.parts[k][1].fetch(inner, needed)


@dataclass(frozen=True)
class _PdfPage:
    """Where a referenced image is rendered from: page ``page`` of ``member`` in the zip at
    ``url``, at ``dpi`` (capped so the long side is at most :data:`MAX_IMAGE_SIDE`)."""

    url: str
    member: str
    page: int
    dpi: int


@dataclass(frozen=True)
class _RemoteZipPdfSource:
    """PDF pages rendered from members of remote zip files, read with HTTP range requests so only
    the referenced PDFs are downloaded."""

    pages: Dict[str, _PdfPage]

    def shards(self, needed: Sequence[str]) -> List[Any]:
        by_zip: Dict[str, List[str]] = {}
        for ref in sorted(needed):
            if ref in self.pages:
                by_zip.setdefault(self.pages[ref].url, []).append(ref)
        return [chunk for refs in by_zip.values() for chunk in _chunks(refs, _SHARD_IMAGES)]

    def fetch(self, shard: List[str], needed: set) -> Iterator[Tuple[str, bytes]]:
        import zipfile

        import fsspec
        import pypdfium2

        url = self.pages[shard[0]].url
        headers = {}
        if url.startswith("https://huggingface.co/"):
            from huggingface_hub import get_token

            token = get_token()
            if token:
                headers["Authorization"] = f"Bearer {token}"
        with fsspec.open(url, headers=headers, block_size=1 << 20).open() as remote:
            archive = zipfile.ZipFile(remote)
            members = set(archive.namelist())
            for ref in shard:
                page = self.pages[ref]
                if page.member not in members:
                    continue
                pdf = pypdfium2.PdfDocument(archive.read(page.member))
                try:
                    if page.page >= len(pdf):
                        continue
                    pdf_page = pdf[page.page]
                    scale = min(page.dpi / 72, MAX_IMAGE_SIDE / max(pdf_page.get_size()))
                    image = pdf_page.render(scale=scale).to_pil().convert("RGB")
                finally:
                    pdf.close()
                out = io.BytesIO()
                image.save(out, format="JPEG", quality=92)
                yield ref, out.getvalue()


@dataclass(frozen=True)
class _RavenSource:
    """RAVEN puzzles composed from HuggingFaceM4/RAVEN's panels in the layout NVIDIA's prompt
    describes: the 3x3 matrix on top (its last cell a question mark) and the eight answer options
    below, labelled A-H in the dataset's choice order. ``<config>_RAVEN_<id>_train.png`` is row
    ``id`` of ``<config>/train``, and NVIDIA's answer letter is that row's ``target`` (checked on
    all 12,000 rows of two configurations)."""

    files: Tuple[Tuple[str, str], ...]
    """``(configuration, local train parquet)`` pairs."""

    def shards(self, needed: Sequence[str]) -> List[Any]:
        import pyarrow.parquet as pq

        return [
            (config, path, group)
            for config, path in self.files
            for group in range(pq.ParquetFile(path).num_row_groups)
        ]

    def fetch(self, shard: Tuple[str, str, int], needed: set) -> Iterator[Tuple[str, bytes]]:
        import pyarrow.parquet as pq

        config, path, group = shard
        table = pq.ParquetFile(path).read_row_group(group, columns=["id", "panels", "choices"])
        for row_id, panels, choices in zip(
            table.column("id").to_pylist(),
            table.column("panels").to_pylist(),
            table.column("choices").to_pylist(),
        ):
            ref = f"{config}_RAVEN_{row_id}_train.png"
            if ref in needed:
                yield ref, compose_raven(
                    [p["bytes"] for p in panels], [c["bytes"] for c in choices]
                )


def compose_raven(panels: Sequence[bytes], choices: Sequence[bytes]) -> bytes:
    """One RAVEN puzzle as a PNG: eight context panels in a 3x3 grid whose last cell holds a
    question mark, and below it the eight choices in two rows of four, labelled A-H."""
    from PIL import Image, ImageDraw, ImageFont

    if len(panels) != 8 or len(choices) != 8:
        raise ValueError("a RAVEN puzzle has 8 context panels and 8 choices")
    tiles = [Image.open(io.BytesIO(b)).convert("L") for b in (*panels, *choices)]
    size = tiles[0].size[0]
    pad, label = 8, 28
    grid_w = 3 * size + 4 * pad
    choice_w = 4 * size + 5 * pad
    width = max(grid_w, choice_w)
    height = (3 * size + 4 * pad) + 2 * pad + 2 * (size + label + pad)
    canvas = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=22)
    x0 = (width - grid_w) // 2
    for k in range(9):
        x, y = x0 + pad + (k % 3) * (size + pad), pad + (k // 3) * (size + pad)
        draw.rectangle([x - 1, y - 1, x + size, y + size], outline=0)
        if k < 8:
            canvas.paste(tiles[k], (x, y))
        else:
            draw.text((x + size // 2, y + size // 2), "?", fill=0, font=font, anchor="mm")
    top = 3 * size + 6 * pad
    x0 = (width - choice_w) // 2
    for k in range(8):
        x = x0 + pad + (k % 4) * (size + pad)
        y = top + (k // 4) * (size + label + pad)
        draw.text((x + size // 2, y + label // 2), "ABCDEFGH"[k], fill=0, font=font, anchor="mm")
        draw.rectangle([x - 1, y + label - 1, x + size, y + label + size], outline=0)
        canvas.paste(tiles[8 + k], (x, y + label))
    out = io.BytesIO()
    canvas.save(out, format="PNG")
    return out.getvalue()


def _sources_dir(dataset_path: str) -> str:
    return os.path.join(dataset_path, "_sources")


def _cc3m_ref(name: str) -> Optional[str]:
    base = os.path.basename(name)
    return f"image_{base}" if base.endswith(".jpg") else None


def _image_ref(name: str) -> Optional[str]:
    return os.path.basename(name) if name.lower().endswith((".png", ".jpg", ".jpeg")) else None


def _babyvision_ref(name: str) -> Optional[str]:
    # Members are ``media/babyvision_synthetic_images/<file>``; the JSONL holds them under the
    # subset's directory.
    name = name[2:] if name.startswith("./") else name
    return f"babyvision_reasoning/{name}" if name.lower().endswith((".png", ".jpg")) else None


def _openimages_url(ref: str) -> str:
    # The JSONL holds ``train/data/<id>.jpg``; the CVDF mirror serves ``train/<id>.jpg``.
    return "https://s3.amazonaws.com/open-images-dataset/train/" + os.path.basename(ref)


def _openimages(root: str) -> _UrlSource:
    return _UrlSource(_openimages_url)


def _cc3m(root: str) -> _TarSource:
    # pixparse/cc3m-wds tars (``<key>.jpg``); the JSONL holds ``image_<key>.jpg``.
    return _TarSource(os.path.join(OE_ENCODER_DATA, "cc3m", "data", "cc3m-train-*.tar"), _cc3m_ref)


def _textcaps(root: str) -> _DirectorySource:
    # TextCaps' own train images; the JSONL holds ``train_images/<id>.jpg``.
    return _DirectorySource(os.path.join(OE_ENCODER_DATA, "textcaps", "images"))


def _ecd(root: str) -> _TarSource:
    # ChartFoundation/ECD-10k-Images ``images.tar``; the JSONL holds the file name.
    return _TarSource(os.path.join(_sources_dir(root), "ecd", "images.tar"), _image_ref)


def _deepvision(root: str) -> _Sha256ParquetSource:
    # skylenage-ai/DeepVision-103K ``visual_logic-26k.parquet``, keyed by SHA-256.
    return _Sha256ParquetSource(
        os.path.join(_sources_dir(root), "deepvision", "visual_logic-26k.parquet"),
        "images",
        "deepvision_reasoning/images/",
    )


def _is_url(ref: str) -> bool:
    return ref.startswith(("http://", "https://"))


def _is_not_url(ref: str) -> bool:
    return not _is_url(ref)


def _same_url(ref: str) -> str:
    return ref


def _babyvision(root: str) -> _CombinedSource:
    # The synthetic images bundled with the v3.5 release, and the web images the JSONL names by
    # URL (about 5% of them are gone).
    return _CombinedSource(
        (
            (
                _is_not_url,
                _TarSource(
                    os.path.join(
                        _sources_dir(root), "nemotron", "babyvision_reasoning", "media", "*.tar"
                    ),
                    _babyvision_ref,
                ),
            ),
            (
                _is_url,
                _UrlSource(_same_url, headers=(("User-Agent", "Mozilla/5.0 (X11; Linux x86_64)"),)),
            ),
        )
    )


def _subset_rows(root: str, subset: str) -> Iterator[Dict[str, Any]]:
    path = os.path.join(_sources_dir(root), "nemotron", subset, f"{subset}.jsonl")
    if not os.path.isfile(path):
        raise OLMoConfigurationError(f"{path!r} does not exist; download the subset's JSONL first")
    with open(path) as f:
        for line in f:
            yield json.loads(line)


_FINTABNET_ZIP = (
    "https://huggingface.co/datasets/Leon1207/FinTabNet/resolve/"
    "e30b3df79e3c3d253af3fa5764e8ad7d702e5891/archive.zip"
)
"""A mirror of the FinTabNet release (``fintabnet/pdf/<company>/<year>/page_<n>.pdf``, one page
per PDF), the corpus NVIDIA's renderer reads."""


def _fintabnet(root: str) -> _RemoteZipPdfSource:
    # The JSONL holds ``<company>_<year>_page_<n>.png``.
    pages = {}
    for row in _subset_rows(root, "hopchain_fintabnet"):
        for message in row["messages"]:
            for ref in _content_images(message["content"]):
                stem, _, page = ref[: -len(".png")].rpartition("_page_")
                company, _, year = stem.rpartition("_")
                pages[ref] = _PdfPage(
                    _FINTABNET_ZIP, f"fintabnet/pdf/{company}/{year}/page_{page}.pdf", 0, 200
                )
    return _RemoteZipPdfSource(pages)


def _hopchain(root: str) -> _RemoteZipPdfSource:
    # Each row's ``image_sources`` names the Digital Corpora CC-MAIN-2021-31 zip, the PDF in it,
    # the page and the DPI NVIDIA rendered it at.
    pages = {}
    for row in _subset_rows(root, "hopchain_qa"):
        for src in row.get("image_sources", []):
            pages[src["image"]] = _PdfPage(
                src["source_url"],
                src["source_path"],
                int(src["page_index"]),
                int(src["render_dpi"]),
            )
    return _RemoteZipPdfSource(pages)


_RAVEN_CONFIGS = (
    "center_single",
    "distribute_four",
    "distribute_nine",
    "in_center_single_out_center_single",
    "in_distribute_four_out_center_single",
    "left_center_single_right_center_single",
    "up_center_single_down_center_single",
)


def _raven(root: str) -> _RavenSource:
    from huggingface_hub import hf_hub_download

    return _RavenSource(
        tuple(
            (
                config,
                hf_hub_download(
                    "HuggingFaceM4/RAVEN",
                    f"{config}/train-00000-of-00001.parquet",
                    repo_type="dataset",
                    revision="6241dc4d84572609bd6e132cf93ca8d4cb66369d",
                    local_dir=os.path.join(_sources_dir(root), "raven"),
                ),
            )
            for config in _RAVEN_CONFIGS
        )
    )


NEMOTRON_IMAGE_SOURCES: Dict[str, Callable[[str], Any]] = {
    "openimages": _openimages,
    "cc3m": _cc3m,
    "textcaps": _textcaps,
    "ecd": _ecd,
    "deepvision": _deepvision,
    "babyvision": _babyvision,
    "fintabnet": _fintabnet,
    "hopchain": _hopchain,
    "raven": _raven,
}
"""Image source of each subset, built from the prepared dataset root (where the downloaded
upstream files live under ``_sources/``)."""


def _normalize_image(data: bytes, max_side: int) -> Optional[bytes]:
    """``data`` unchanged when it is a JPEG or PNG within ``max_side``; otherwise downscaled and
    re-encoded as JPEG. ``None`` when it does not decode."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            if max(image.size) <= max_side and image.format in ("JPEG", "PNG"):
                return data
            image = image.convert("RGB")
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            image.save(out, format="JPEG", quality=92)
            return out.getvalue()
    except Exception:
        return None


# Rows of the subset being prepared, by image reference: inherited by the forked workers.
_ROWS: Dict[str, List[Tuple[str, List[str], List[str]]]] = {}


def _prepare_shard(args: Tuple[Any, Any, str, int]) -> Tuple[List[str], int]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    source, shard, out_path, max_side = args
    columns: Dict[str, list] = {"id": [], "image": [], "prompts": [], "responses": []}
    images: set = set()
    bad = 0
    for ref, data in source.fetch(shard, _ROWS.keys()):
        if ref in images:
            continue
        image = _normalize_image(data, max_side)
        if image is None:
            bad += 1
            continue
        images.add(ref)
        for row_id, prompts, responses in _ROWS[ref]:
            columns["id"].append(row_id)
            columns["image"].append(image)
            columns["prompts"].append(prompts)
            columns["responses"].append(responses)
    if not columns["id"]:
        # Nothing this shard holds is referenced (most cc3m tars hold some, not all); an empty
        # parquet file would fail the final ``from_parquet``.
        return sorted(images), bad
    pq.write_table(
        pa.table(
            columns,
            schema=pa.schema(
                [
                    ("id", pa.string()),
                    ("image", pa.binary()),
                    ("prompts", pa.list_(pa.string())),
                    ("responses", pa.list_(pa.string())),
                ]
            ),
        ),
        out_path,
    )
    return sorted(images), bad


def prepare_nemotron_subset(
    name: str,
    dataset_path: str = NEMOTRON_IMAGE,
    *,
    jsonl_path: Optional[str] = None,
    num_workers: int = 32,
    max_side: int = MAX_IMAGE_SIDE,
    limit: Optional[int] = None,
) -> Dict[str, int]:
    """Prepare one subset of :data:`NEMOTRON_SUBSETS` under ``<dataset_path>/<name>``.

    :param jsonl_path: The subset's JSONL; downloaded from the pinned release into
        ``<dataset_path>/_sources/nemotron`` when not given.
    :param limit: Only the first ``limit`` JSONL rows (for a smoke test).
    :returns: Row and image counts, also written to ``<name>/prepare_stats.json``.
    """
    import multiprocessing
    import shutil

    import datasets

    subset = NEMOTRON_SUBSETS[name]
    if jsonl_path is None:
        from huggingface_hub import hf_hub_download

        repo, revision = NEMOTRON_RELEASES[subset.release]
        jsonl_path = hf_hub_download(
            repo,
            f"{subset.subset}/{subset.subset}.jsonl",
            repo_type="dataset",
            revision=revision,
            local_dir=os.path.join(_sources_dir(dataset_path), "nemotron"),
        )
    clean = clean_reasoning if subset.reasoning else clean_caption
    stats = {"jsonl_rows": 0, "parsed_rows": 0, "duplicate_rows": 0}
    _ROWS.clear()
    seen = set()
    with open(jsonl_path) as f:
        for line in f:
            if limit is not None and stats["jsonl_rows"] >= limit:
                break
            stats["jsonl_rows"] += 1
            row = json.loads(line)
            parsed = parse_conversation(row, clean)
            if parsed is None:
                continue
            ref, prompts, responses = parsed
            key = (ref, tuple(prompts), tuple(responses))
            if key in seen:
                stats["duplicate_rows"] += 1
                continue
            seen.add(key)
            stats["parsed_rows"] += 1
            _ROWS.setdefault(ref, []).append((str(row["id"]), prompts, responses))
    del seen
    source = NEMOTRON_IMAGE_SOURCES[subset.images](dataset_path)
    out = os.path.join(dataset_path, name)
    tmp = out + ".parts"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    shards = source.shards(list(_ROWS))
    jobs = [
        (source, s, os.path.join(tmp, f"{i:05d}.parquet"), max_side) for i, s in enumerate(shards)
    ]
    # A source can hold the same image more than once (identical bytes in several parquet rows),
    # so the shards may emit an image's rows twice; the copies are dropped after sorting.
    images: set = set()
    bad = 0
    with multiprocessing.get_context("fork").Pool(num_workers) as pool:
        for i, (found, n_bad) in enumerate(pool.imap_unordered(_prepare_shard, jobs)):
            images.update(found)
            bad += n_bad
            if (i + 1) % max(1, len(jobs) // 20) == 0:
                log.info("%s: %d/%d shards, %d images", name, i + 1, len(jobs), len(images))
    stats.update(referenced_images=len(_ROWS), images=len(images), undecodable_images=bad)
    _ROWS.clear()
    if not images:
        raise OLMoConfigurationError(f"{name}: none of the referenced images could be fetched")
    # Shards are named by their index and each emits its rows in a fixed order, so reading them
    # by name gives an order that does not depend on which worker finished first. Sorting the
    # dataset instead would leave an index mapping that save_to_disk resolves by random reads over
    # every image.
    import pyarrow.parquet as pq

    files = sorted(glob.glob(os.path.join(tmp, "*.parquet")))
    seen_ids: set = set()
    keep = []
    for path in files:
        for row_id in pq.read_table(path, columns=["id"]).column("id").to_pylist():
            keep.append(row_id not in seen_ids)
            seen_ids.add(row_id)
    del seen_ids
    data = datasets.Dataset.from_parquet(files, cache_dir=os.path.join(tmp, "cache"))
    if not all(keep):
        data = data.select(np.flatnonzero(keep))
    shutil.rmtree(out, ignore_errors=True)
    data.save_to_disk(out, max_shard_size="2GB")
    stats["rows"] = len(data)
    del data
    write_batch_index(out)
    shutil.rmtree(tmp, ignore_errors=True)
    with open(os.path.join(out, "prepare_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    log.info("%s: %s", name, stats)
    return stats


# ---------------------------------------------------------------------------
# Caption overrides (new captions for the prepared rows)
# ---------------------------------------------------------------------------

CAPTION_OVERRIDES_BATCH_ROWS = 1024
"""Rows per record batch of a caption overrides file: a lookup decodes one batch's offsets and
touches only the pages of its own caption."""


def write_caption_overrides(
    path: str,
    subset: str,
    rows: Iterable[Tuple[str, Optional[str]]],
    *,
    batch_rows: int = CAPTION_OVERRIDES_BATCH_ROWS,
) -> Dict[str, int]:
    """Write a caption overrides file for one prepared subset: an uncompressed Arrow IPC file of
    ``id`` / ``caption`` whose row ``k`` belongs to prepared row ``k``.

    The captions are stored as given, so clean them first (:func:`clean_caption`). A row with no
    usable caption (none was made, it was cut off, nothing is left of it) is given as ``None``; an
    empty or blank caption is stored as one too. Such rows are skipped in training.

    Records an ordered-ID SHA-256 digest (``id_sha256``) in the final record batch's IPC custom
    metadata so :class:`NemotronImageDataset` can validate every row ID in O(1) when the prepared
    subset's :data:`BATCH_INDEX` also carries ``id_sha256``.

    :param path: The file to write.
    :param subset: Source name in :data:`NEMOTRON_SUBSETS` the rows belong to.
    :param rows: ``(row id, caption or None)`` of every prepared row, in prepared order.
    :param batch_rows: Rows per record batch.

    :returns: ``{"rows": ..., "captions": ...}``: rows written and rows with a caption.
    """
    import pyarrow as pa

    if subset not in NEMOTRON_SUBSETS:
        raise OLMoConfigurationError(f"unknown Nemotron subset {subset!r}")
    if batch_rows <= 0:
        raise ValueError("batch_rows must be positive")
    schema = pa.schema(
        [("id", pa.string()), ("caption", pa.string())],
        metadata={"subset": subset, "batch_rows": str(batch_rows)},
    )
    hasher = hashlib.sha256()
    total = captions = 0
    ids: List[str] = []
    texts: List[Optional[str]] = []

    def flush(writer, *, final: bool = False) -> None:
        if ids:
            update_ordered_id_digest(hasher, ids)
            custom_metadata = {"id_sha256": hasher.hexdigest()} if final else None
            writer.write_batch(
                pa.record_batch([ids, texts], schema=schema),
                custom_metadata=custom_metadata,
            )
            ids.clear()
            texts.clear()

    with pa.OSFile(path, "wb") as sink, pa.ipc.new_file(sink, schema) as writer:
        for row_id, caption in rows:
            if len(ids) == batch_rows:
                flush(writer)
            if caption is not None and not caption.strip():
                caption = None
            ids.append(str(row_id))
            texts.append(caption)
            total += 1
            captions += caption is not None
        if ids:
            flush(writer, final=True)
    return {"rows": total, "captions": captions}


class _CaptionOverrides:
    """Captions of a :func:`write_caption_overrides` file by prepared row. The file is
    memory-mapped when first read (per process; nothing is mapped when pickled) and a lookup
    decodes one string, so data workers share the page cache instead of each holding the
    captions."""

    def __init__(self, path: str, subset: str, rows: int):
        if not os.path.isfile(path):
            raise OLMoConfigurationError(f"caption overrides file {path!r} does not exist")
        self._path = path
        self._reader: Any = None
        reader = self._open()
        metadata = {k.decode(): v.decode() for k, v in (reader.schema.metadata or {}).items()}
        if reader.schema.names != ["id", "caption"] or "batch_rows" not in metadata:
            raise OLMoConfigurationError(f"{path!r} is not a caption overrides file")
        if metadata.get("subset") != subset:
            raise OLMoConfigurationError(
                f"{path!r} holds captions of {metadata.get('subset')!r}, not of {subset!r}"
            )
        self._batch_rows = int(metadata["batch_rows"])
        batches = reader.num_record_batches
        stored = 0
        id_sha256: Optional[str] = None
        if batches:
            last = reader.get_batch_with_custom_metadata(batches - 1)
            stored = (batches - 1) * self._batch_rows + last.batch.num_rows
            if last.custom_metadata is not None:
                raw_digest = last.custom_metadata.get(b"id_sha256")
                if raw_digest is not None:
                    try:
                        id_sha256 = raw_digest.decode("utf-8")
                    except UnicodeDecodeError as exc:
                        raise OLMoConfigurationError(
                            f"{path!r} has invalid 'id_sha256' metadata"
                        ) from exc
                    if not id_sha256:
                        raise OLMoConfigurationError(f"{path!r} has empty 'id_sha256' metadata")
        else:
            id_sha256 = hashlib.sha256().hexdigest()
        if stored != rows:
            raise OLMoConfigurationError(
                f"{path!r} was made for {stored} rows, the prepared subset has {rows}"
            )
        if id_sha256 is None:
            hasher = hashlib.sha256()
            for b in range(batches):
                update_ordered_id_digest(hasher, reader.get_batch(b).column(0).to_pylist())
            id_sha256 = hasher.hexdigest()
        self._rows = rows
        self._id_sha256 = id_sha256

    @property
    def id_sha256(self) -> str:
        """SHA-256 digest of every stored row ID in prepared order."""
        return self._id_sha256

    def _open(self):
        import pyarrow as pa

        return pa.ipc.open_file(pa.memory_map(self._path, "r"))

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_reader"] = None
        return state

    def __len__(self) -> int:
        return self._rows

    def __getitem__(self, i: int) -> Tuple[str, Optional[str]]:
        """``(row id, caption or None)`` of prepared row ``i``."""
        if not 0 <= i < self._rows:
            raise IndexError(i)
        if self._reader is None:
            self._reader = self._open()
        batch = self._reader.get_batch(i // self._batch_rows)
        j = i % self._batch_rows
        return batch.column(0)[j].as_py(), batch.column(1)[j].as_py()


def _prepared_id_sha256(data: Any, prepared: str) -> str:
    """Ordered-ID SHA-256 digest of a prepared subset (O(1) with a modern :data:`BATCH_INDEX`)."""
    if isinstance(data, IndexedArrow):
        if data.id_sha256 is None:
            log.info(
                "%s: %s has no 'id_sha256'; scanning row IDs across shards "
                "(refresh with `python -m olmo_core.data.multimodal.nemotron_image "
                "--index-only` for instant O(1) validation)",
                prepared,
                BATCH_INDEX,
            )
        return data.ordered_id_sha256()
    if "id" not in data.column_names:
        raise OLMoConfigurationError(f"{prepared!r} has no 'id' column")
    hasher = hashlib.sha256()
    if hasattr(data, "data") and getattr(data, "_indices", None) is None:
        for chunk in data.data.column("id").chunks:
            update_ordered_id_digest(hasher, chunk.to_pylist())
    else:
        update_ordered_id_digest(hasher, data["id"])
    return hasher.hexdigest()


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


@dataclass
class NemotronImageDatasetConfig(Config):
    """One prepared subset of :data:`NEMOTRON_SUBSETS`, as ``"<style>: <question>"`` examples."""

    subset: str
    """Source name in :data:`NEMOTRON_SUBSETS` (``nemotron_ecd``, ...)."""
    dataset_path: str = NEMOTRON_IMAGE
    """Root of the prepared subsets (:func:`prepare_nemotron_subset`)."""
    keep_rows_path: Optional[str] = None
    """Train on a subset of the prepared rows: a JSON file
    ``{"prepared_rows": N, "rows": [...], "id_sha256": "..."}`` listing the row indices to keep
    (for example, the rows left after an audit's drop list; see
    :func:`~olmo_core.data.multimodal.sft_common.write_keep_rows`). ``prepared_rows`` must equal
    the prepared subset's length, and when ``"id_sha256"`` is present it must match the prepared
    subset's ordered-ID SHA-256 digest so a list made for a rebuilt or reordered preparation with
    the same row count is refused; legacy files without ``"id_sha256"`` still load with a
    warning."""
    caption_overrides: Optional[str] = None
    """Train on other captions than the prepared ones: a caption overrides file of this subset
    (:func:`write_caption_overrides`), whose caption replaces the response of each prepared row.
    The file must have one row per prepared row, with the prepared row ids. Rows it has no caption
    for are skipped like other unusable rows (the next usable row is built); they are never
    trained on their prepared caption. Only for single-turn rows (the caption subsets)."""
    style: Optional[str] = None
    """Optional style tag override (defaults to :data:`NEMOTRON_SUBSETS`[``subset``].style). Useful
    when pairing prepared images with human captions via :attr:`caption_overrides` behind a
    dedicated tag (e.g. ``"localized_narrative"``)."""
    strip_think_tags: bool = True
    """Strip ``<think>``/``</think>`` wrapper tags on reasoning subsets, leaving
    ``{trace}\\n\\n{answer}``. Ignored on caption subsets."""
    drop_user_meta_reasoning: bool = False
    """Drop rows whose responses contain third-person meta-CoT references matching
    ``\\bthe user\\b`` (case-insensitive). On ``nemotron_babyvision``, retains the ~48K short
    grounded half while dropping the bloated SFT-CoT half."""

    max_crops: int = 8
    p_high_res: float = 0.0
    """Probability that a training example is cropped with :attr:`high_res_max_crops` instead of
    :attr:`max_crops`."""
    high_res_max_crops: int = 24
    max_sequence_length: Optional[int] = None
    """Tail-truncate the built sequence to this many tokens (see
    :func:`~.sft_common.truncate_example`)."""
    loss_token_weighting: str = "none"
    """Token weighting mode for loss masks (``"none"`` weights every response token equally)."""
    message_weight: Optional[float] = None
    token_ids: Molmo2TokenIds = field(default_factory=Molmo2TokenIds)
    """Image token IDs of the selected language-model tokenizer (set by the mixture)."""
    message_format: SftMessageFormat = "qwen3"
    """``"qwen3"`` (the released Molmo2 chat layout) or ``"document"`` (plain pretraining
    documents, for a language model trained without a chat template)."""
    seed: int = 0

    def validate(self):
        if self.subset not in NEMOTRON_SUBSETS:
            raise OLMoConfigurationError(
                f"unknown Nemotron subset {self.subset!r}; expected one of "
                f"{sorted(NEMOTRON_SUBSETS)}"
            )
        if not self.dataset_path:
            raise OLMoConfigurationError("dataset_path must point at the prepared subsets")
        if self.style is not None and (not isinstance(self.style, str) or not self.style.strip()):
            raise OLMoConfigurationError("style must be None or a non-empty string")
        validate_sft_message_format(self.message_format)
        validate_crop_config(self.max_crops, self.p_high_res, self.high_res_max_crops)

    def build(self, tokenizer) -> "NemotronImageDataset":
        self.validate()
        return NemotronImageDataset(self, tokenizer)


class NemotronImageDataset(EpochSeededExamples):
    """Map-style dataset over one prepared Nemotron subset."""

    def __init__(self, config: NemotronImageDatasetConfig, tokenizer):
        from .dataset_compat import load_from_disk_compat

        self.config = config
        self.tokenizer = tokenizer
        self.style = (
            config.style.strip()
            if config.style is not None
            else NEMOTRON_SUBSETS[config.subset].style
        )
        self._is_reasoning = NEMOTRON_SUBSETS[config.subset].reasoning
        prepared = os.path.join(config.dataset_path, config.subset)
        if not os.path.isdir(prepared):
            # Not built here: every rank would race to write the same directory.
            raise OLMoConfigurationError(
                f"{prepared!r} does not exist; build it once with `python -m "
                f"olmo_core.data.multimodal.nemotron_image {config.subset} "
                f"--dataset-path {config.dataset_path}`"
            )
        # Subsets prepared before the index existed fall back to the (scanning) HF loader; add the
        # index with ``python -m olmo_core.data.multimodal.nemotron_image --index-only``.
        if os.path.isfile(os.path.join(prepared, BATCH_INDEX)):
            self._data: Any = IndexedArrow(prepared)
        else:
            self._data = load_from_disk_compat(prepared)
        self._keep: Optional[np.ndarray] = (
            load_keep_rows(
                config.keep_rows_path,
                len(self._data),
                prepared,
                expected_id_sha256=lambda: _prepared_id_sha256(self._data, prepared),
            )
            if config.keep_rows_path is not None
            else None
        )
        if config.drop_user_meta_reasoning:
            self._keep = self._filter_user_meta_reasoning(self._keep)
        self._captions: Optional[_CaptionOverrides] = None
        if config.caption_overrides is not None:
            if NEMOTRON_SUBSETS[config.subset].reasoning:
                raise OLMoConfigurationError(
                    f"caption_overrides: {config.subset!r} is not a caption subset"
                )
            self._captions = _CaptionOverrides(
                config.caption_overrides, config.subset, len(self._data)
            )
            # Verify every row ID matches the prepared subset in order, not just row count.
            if self._captions.id_sha256 != _prepared_id_sha256(self._data, prepared):
                raise OLMoConfigurationError(
                    f"{config.caption_overrides!r}: row IDs do not match {prepared!r}"
                )
        log.info("%s: %d of %d rows", config.subset, len(self), len(self._data))

    def _filter_user_meta_reasoning(self, keep: Optional[np.ndarray]) -> np.ndarray:
        """Filter ``responses`` column at init time to drop third-person ``"The user"`` CoT rows."""
        if isinstance(self._data, IndexedArrow):
            cand_set = None if keep is None else set(int(x) for x in keep)
            kept = [
                idx
                for idx, resps in self._data.iter_column("responses")
                if (cand_set is None or idx in cand_set)
                and not has_user_meta_reasoning(resps or ())
            ]
            return np.asarray(kept, dtype=np.int64)

        indices = range(len(self._data)) if keep is None else (int(x) for x in keep)
        if hasattr(self._data, "data") and getattr(self._data, "_indices", None) is None:
            all_resps = self._data.data.column("responses").to_pylist()
            kept = [idx for idx in indices if not has_user_meta_reasoning(all_resps[idx] or ())]
        else:
            kept = [
                idx
                for idx in indices
                if not has_user_meta_reasoning(self._data[idx]["responses"] or ())
            ]
        return np.asarray(kept, dtype=np.int64)

    def __len__(self) -> int:
        return len(self._data) if self._keep is None else len(self._keep)

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        """Build row ``index``, deterministically skipping unusable rows; see
        :func:`~olmo_core.data.multimodal.sft_common.get_example_with_skip`."""
        return get_example_with_skip(self, index, len(self))

    def _build(self, i: int, epoch: Optional[int] = None) -> Dict[str, np.ndarray]:
        from PIL import Image

        k = i if self._keep is None else int(self._keep[i])
        row = self._data[k]
        responses = row["responses"]
        if self._captions is not None:
            row_id, caption = self._captions[k]
            if row_id != row["id"]:
                raise OLMoConfigurationError(
                    f"caption overrides row {k} is {row_id!r}, not {row['id']!r}"
                )
            if caption is None:
                raise ValueError(f"no caption for row {k} ({row_id}) in the caption overrides")
            if len(row["prompts"]) != 1:
                raise ValueError(f"row {k} has {len(row['prompts'])} turns, expected one")
            prompts = [style_tag_prompt(self.style)]
            responses = [caption]
        else:
            prompts = list(row["prompts"])
            prompts[0] = prepend_style_tag(self.style, prompts[0])
            if self._is_reasoning and self.config.strip_think_tags:
                responses = [strip_think_tags(r) for r in responses]
        image = Image.open(io.BytesIO(row["image"]))
        cfg = self.config
        seq = encode_sft_example(
            self.tokenizer,
            image,
            list(zip(prompts, responses)),
            max_crops=cfg.max_crops,
            p_high_res=cfg.p_high_res,
            high_res_max_crops=cfg.high_res_max_crops,
            loss_token_weighting=cfg.loss_token_weighting,
            message_weight=cfg.message_weight,
            token_ids=cfg.token_ids,
            message_format=cfg.message_format,
            shuffle_rng=self.epoch_rng(i, epoch),
        )
        return truncate_for_format(seq, cfg.max_sequence_length, cfg.token_ids, cfg.message_format)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Prepare Nemotron-Image-Training subsets.")
    parser.add_argument("subsets", nargs="+", choices=sorted(NEMOTRON_SUBSETS))
    parser.add_argument("--dataset-path", default=NEMOTRON_IMAGE)
    parser.add_argument("--jsonl-path", default=None, help="Only with a single subset.")
    parser.add_argument("--num-workers", type=int, default=32)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--index-only",
        action="store_true",
        help=f"Only write {BATCH_INDEX} for already-prepared subsets.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.jsonl_path and len(args.subsets) != 1:
        parser.error("--jsonl-path needs exactly one subset")
    for subset_name in args.subsets:
        if args.index_only:
            n = write_batch_index(os.path.join(args.dataset_path, subset_name))
            log.info("%s: indexed %d rows", subset_name, n)
            continue
        prepare_nemotron_subset(
            subset_name,
            args.dataset_path,
            jsonl_path=args.jsonl_path,
            num_workers=args.num_workers,
            limit=args.limit,
        )
