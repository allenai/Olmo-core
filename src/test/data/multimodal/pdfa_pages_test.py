"""PDFA pages with LightOn transcripts: text clean-up, the five tasks, and page labels."""

import importlib.util
import io
import json

import numpy as np
import pytest

from olmo_core.data.multimodal import pdfa_pages as pdfa_mod
from olmo_core.data.multimodal.pdfa_pages import (
    PdfaPagesDatasetConfig,
    is_seo_spam_page,
    normalize_lighton_text,
    quotable_lines,
)

from ._helpers import contains_subseq
from .stage1_document_mode_test import DOLMA2_IDS, _Tok

_REQUIRES_PYPDFIUM2 = pytest.mark.skipif(
    importlib.util.find_spec("pypdfium2") is None,
    reason="pypdfium2 not installed",
)

_TOK = _Tok()
_HEADER = "Annual report of the harbour board, printed for the members"


def _page_text(doc, page):
    return f"# {_HEADER}\n\nDocument {doc} page {page + 1} discusses item number {doc * 100 + page} at length here."


def _pdf(n_pages, shade):
    from PIL import Image

    pages = [Image.new("RGB", (120, 160), color=(shade, 20 * (i % 10), 90)) for i in range(n_pages)]
    buf = io.BytesIO()
    pages[0].save(buf, format="PDF", save_all=True, append_images=pages[1:])
    return buf.getvalue()


@pytest.fixture(scope="module")
def pdfa_root(tmp_path_factory):
    """Four documents: 0 (12 pages, page 5 has no transcript), 1 (6 pages), 2 (2 pages), and
    3 (8 pages, held out)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = tmp_path_factory.mktemp("pdfa_pages")
    (root / "pdfa").mkdir()
    (root / "lighton").mkdir()
    specs = [(12, "train", {5}), (6, "train", set()), (2, "train", set()), (8, "heldout", set())]
    rows = []
    with (
        open(root / "pdfa" / "pdfa-0000.tar", "wb") as tar,
        open(root / "lighton" / "lighton-000.jsonl", "wb") as lo,
    ):
        for doc, (n_pages, split, untranscribed) in enumerate(specs):
            pdf = _pdf(n_pages, 40 * doc + 30)
            tar.write(b"\0" * 512)  # stands in for a tar header
            pdf_off = tar.tell()
            tar.write(pdf)
            # Text layer: every page repeats one footer; the untranscribed page of document 0 also
            # holds the body line of its page 5, which must then not be quoted for page 5.
            layer = [[f"Footer of document {doc}, all rights reserved"] for _ in range(n_pages)]
            if doc == 0:
                layer[5].append("Document 0 page 5 discusses item number 4 at length here.")
            lines = json.dumps({"lines": layer}).encode()
            lines_off = tar.tell()
            tar.write(lines)
            pages = [
                [p, _page_text(doc, p), 20, 0, 0, 0, "train"]
                for p in range(n_pages)
                if p not in untranscribed
            ]
            record = (json.dumps({"key": f"k{doc}", "pages": pages}) + "\n").encode()
            lo_off = lo.tell()
            lo.write(record)
            rows.append(
                dict(
                    key=f"k{doc}",
                    shard=0,
                    pages=n_pages,
                    pdf_off=pdf_off,
                    pdf_size=len(pdf),
                    split=split,
                    lo_bucket=0,
                    lo_off=lo_off,
                    lo_size=len(record),
                    lo_pages=len(pages),
                    lines_off=lines_off,
                    lines_size=len(lines),
                )
            )
    pq.write_table(pa.table({k: [r[k] for r in rows] for k in rows[0]}), root / "index.parquet")
    return str(root)


def _dataset(pdfa_root, task, **kw):
    kw.setdefault("window_pages", (4, 8))
    return PdfaPagesDatasetConfig(
        task=task,
        dataset_path=pdfa_root,
        max_crops=1,
        token_ids=DOLMA2_IDS,
        message_format="document",
        **kw,
    ).build(_TOK)


def _contains(ids, text):
    return contains_subseq(ids, _TOK.encode(text))


def _image_blocks(example):
    return int((example["input_ids"] == DOLMA2_IDS.im_start_id).sum())


def _answer(example):
    return example["labels"][example["loss_masks"] > 0]


def test_normalize_removes_what_the_labeller_added():
    raw = (
        '<div style="text-align: center;">\n  ![image](image_1.png)\n</div>\n\n# Title\n\n'
        '<table border="1" class="dataframe">\n  <tr style="text-align: right;"><td>1</td></tr>\n</table>\n\n'
        "<!-- Image: Figure 4 -->\nNote: * Authorisation letter should be attached\n"
        "**Note:** The 2019-2020 data are not available due to COVID-19.\n\n\n\n"
        "*Note: The image contains a logo in the top right corner, which is not transcribed.*\n"
        "Note: The actual image files are represented as placeholders (`image1.jpg`) since the "
        "original images cannot be embedded in Markdown.\n"
        "*Note: The image URL in the markdown above is a placeholder. In a real scenario, you would replace it.*"
    )
    out = normalize_lighton_text(raw)
    assert (
        out
        == "# Title\n\n<table>\n  <tr><td>1</td></tr>\n</table>\n\n"
        "Note: * Authorisation letter should be attached\n"
        "**Note:** The 2019-2020 data are not available due to COVID-19."
    )
    assert normalize_lighton_text("![image](image_1.png)\n") == ""


def test_seo_spam_detection_and_filtering(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    assert is_seo_spam_page("# Access Free Adrenal Fatigue\nClick here to download")
    assert is_seo_spam_page("Read PDF Toyota Forklift Manual Online")
    assert is_seo_spam_page("Where To Download Some Textbook")
    assert not is_seo_spam_page("# Annual Report 2024\nRead PDF attachments in Appendix A.")

    root = tmp_path / "pdfa_spam"
    (root / "pdfa").mkdir(parents=True)
    (root / "lighton").mkdir()
    pdf = _pdf(2, 60)
    with (
        open(root / "pdfa" / "pdfa-0000.tar", "wb") as tar,
        open(root / "lighton" / "lighton-000.jsonl", "wb") as lo,
    ):
        rows = []
        for key, page_texts in [
            (
                "k_spam",
                [
                    "# Access Free Spam Book\nDownload ebook now",
                    "# Continuation of spam PDF\nMore filler.",
                ],
            ),
            (
                "k_clean",
                [
                    "# Real Scientific Paper\nActual body content.",
                    "# Second Page\nMore verified content.",
                ],
            ),
        ]:
            tar.write(b"\0" * 512)
            pdf_off = tar.tell()
            tar.write(pdf)
            lines = json.dumps({"lines": [[], []]}).encode()
            lines_off = tar.tell()
            tar.write(lines)
            rec = (
                json.dumps(
                    {
                        "key": key,
                        "pages": [[i, t] for i, t in enumerate(page_texts)],
                    }
                )
                + "\n"
            ).encode()
            lo_off = lo.tell()
            lo.write(rec)
            rows.append(
                dict(
                    key=key,
                    shard=0,
                    pages=2,
                    pdf_off=pdf_off,
                    pdf_size=len(pdf),
                    split="train",
                    lo_bucket=0,
                    lo_off=lo_off,
                    lo_size=len(rec),
                    lo_pages=2,
                    lines_off=lines_off,
                    lines_size=len(lines),
                )
            )
    pq.write_table(pa.Table.from_pylist(rows), root / "index.parquet")

    monkeypatch.setattr(
        pdfa_mod,
        "render_pdf_pages",
        lambda pdf_bytes, pages, dim: [Image.new("RGB", (64, 64)) for _ in pages],
    )
    ds = _dataset(str(root), "page_ocr", filter_seo_spam=True)
    # Entire spam document k_spam is filtered at index build time; only k_clean's 2 pages remain!
    assert len(ds) == 2
    assert ds[0]["loss_masks"].sum() > 0
    assert ds[1]["loss_masks"].sum() > 0


def test_quotable_lines_skip_repeated_and_short_lines():
    text = _page_text(0, 3) + "\nshort line"
    assert quotable_lines(text, [_page_text(0, 4), _page_text(0, 5)]) == [
        "Document 0 page 4 discusses item number 3 at length here."
    ]


@_REQUIRES_PYPDFIUM2
def test_page_ocr_is_one_example_per_transcribed_page(pdfa_root):
    ds = _dataset(pdfa_root, "page_ocr")
    assert len(ds) == 11 + 6 + 2  # the held-out document's pages are not there
    assert len(_dataset(pdfa_root, "page_ocr", split="heldout")) == 8
    for i, (doc, page) in [(0, (0, 0)), (5, (0, 6)), (11, (1, 0)), (18, (2, 1))]:
        example = ds[i]
        assert _image_blocks(example) == 1
        expected = _TOK.encode(" " + _page_text(doc, page)) + [_TOK.eos_token_id]
        np.testing.assert_array_equal(_answer(example), expected)
        assert not _contains(example["input_ids"], "Page ")


def test_multi_page_tasks_use_documents_with_enough_pages(pdfa_root):
    assert len(_dataset(pdfa_root, "transcribe_page")) == 2  # 12 and 6 pages; not the 2-page one
    assert len(_dataset(pdfa_root, "transcribe_page", min_coverage=0.95)) == 1


@_REQUIRES_PYPDFIUM2
@pytest.mark.parametrize("task", ["transcribe_page", "missing_page"])
def test_run_of_labelled_pages_and_its_target(pdfa_root, task):
    ds = _dataset(pdfa_root, task)
    for epoch in range(4):
        rng = ds.epoch_rng(0, epoch)
        ds.target_dim_for(rng)
        plan = ds._plan(0, rng)
        example = ds.get(0, epoch)
        target = plan.target
        assert target != 5  # the page without a transcript is never the target
        assert _image_blocks(example) == len(plan.pages)
        for page in plan.pages:
            assert _contains(example["input_ids"], f"Page {page + 1}:")
        assert (target in plan.pages) == (task == "transcribe_page")
        if task == "missing_page":
            assert plan.labels == [f"Page {p + 1}:" for p in plan.pages]
            both = sorted(plan.pages + [target])
            assert both == list(range(both[0], both[-1] + 1))  # the run with its gap filled
        expected = _TOK.encode(" " + _page_text(0, target)) + [_TOK.eos_token_id]
        np.testing.assert_array_equal(_answer(example), expected)


@_REQUIRES_PYPDFIUM2
def test_find_page_quotes_a_line_only_its_page_has(pdfa_root):
    ds = _dataset(pdfa_root, "find_page")
    rng = ds.epoch_rng(1, 0)
    ds.target_dim_for(rng)
    plan = ds._plan(1, rng)
    prompt, answer = plan.turn
    target = plan.target
    assert answer == f"Page {target + 1}"
    assert f"page {target + 1} discusses item number {100 + target}" in prompt
    assert _HEADER not in prompt
    np.testing.assert_array_equal(
        _answer(ds.get(1, 0)), _TOK.encode(" " + answer) + [_TOK.eos_token_id]
    )


def test_find_page_checks_untranscribed_pages_through_the_text_layer(pdfa_root):
    ds = _dataset(pdfa_root, "find_page", window_pages=(12, 12))
    quoted = set()
    for epoch in range(40):
        rng = ds.epoch_rng(0, epoch)
        ds.target_dim_for(rng)
        quoted.add(ds._plan(0, rng).target)
    # Page 5 (index 4): its only distinctive line is also in the text layer of the untranscribed
    # page 6, so it is never the answer. Page 6 itself has no transcript to quote.
    assert quoted == set(range(12)) - {4, 5}


@_REQUIRES_PYPDFIUM2
def test_page_order_answer_puts_the_shuffled_images_back(pdfa_root):
    ds = _dataset(pdfa_root, "page_order")
    seen = set()
    for epoch in range(6):
        rng = ds.epoch_rng(0, epoch)
        ds.target_dim_for(rng)
        plan = ds._plan(0, rng)
        order = [int(k) - 1 for k in plan.turn[1].split(", ")]
        restored = [plan.pages[k] for k in order]
        assert restored == sorted(plan.pages) and restored == list(
            range(restored[0], restored[0] + len(restored))
        )
        assert plan.labels is None
        seen.add(tuple(plan.pages))
    assert len(seen) > 1  # a new run and order each epoch
    example = ds.get(0, 0)
    assert _contains(example["input_ids"], "Image 1") and not _contains(
        example["input_ids"], "Page "
    )


@_REQUIRES_PYPDFIUM2
def test_context_pages_can_use_fewer_crops(pdfa_root):
    full = _dataset(pdfa_root, "transcribe_page", window_pages=(6, 6)).get(1, 0)
    ds = _dataset(pdfa_root, "transcribe_page", window_pages=(6, 6), context_max_crops=1)
    ds.config.max_crops = 4
    mixed = ds.get(1, 0)
    assert _image_blocks(mixed) == _image_blocks(full) == 6
    assert len(mixed["images"]) >= len(full["images"])


@_REQUIRES_PYPDFIUM2
def test_sequence_length_limits_the_run(pdfa_root):
    ds = _dataset(
        pdfa_root, "missing_page", window_pages=(4, 12), max_sequence_length=3500 + 5 * 288
    )
    assert ds.max_window() == 5
    for epoch in range(4):
        example = ds.get(0, epoch)
        assert _image_blocks(example) <= 4
        assert len(example["input_ids"]) <= ds.config.max_sequence_length


def test_page_order_does_not_require_transcripts(tmp_path, monkeypatch):
    """``page_order`` admits PDFs without transcripts or below ``min_coverage`` and never reads
    LightOn transcripts when planning or building examples."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    root = tmp_path / "pdfa_no_lo"
    (root / "pdfa").mkdir(parents=True)
    (root / "lighton").mkdir()
    pdf_6 = _pdf(6, 50)
    pdf_8 = _pdf(8, 90)
    with (
        open(root / "pdfa" / "pdfa-0000.tar", "wb") as tar,
        open(root / "lighton" / "lighton-000.jsonl", "wb") as lo,
    ):
        # Doc 0: 6 pages, zero LightOn transcripts (sentinel -1/0 metadata, no LightOn record).
        tar.write(b"\0" * 512)
        off0 = tar.tell()
        tar.write(pdf_6)
        lines0 = json.dumps({"lines": [[] for _ in range(6)]}).encode()
        loff0 = tar.tell()
        tar.write(lines0)

        # Doc 1: 8 pages, only page 0 transcribed (12.5% < default 80% min_coverage); pages 4..7
        # have no transcripts at all.
        tar.write(b"\0" * 512)
        off1 = tar.tell()
        tar.write(pdf_8)
        lines1 = json.dumps({"lines": [[] for _ in range(8)]}).encode()
        loff1 = tar.tell()
        tar.write(lines1)
        rec1 = (json.dumps({"key": "k1", "pages": [[0, _page_text(1, 0)]]}) + "\n").encode()
        lo_off1 = lo.tell()
        lo.write(rec1)

        # Doc 2: 6 pages, nullable lo_* fields (no LightOn record).
        tar.write(b"\0" * 512)
        off2 = tar.tell()
        tar.write(pdf_6)
        lines2 = json.dumps({"lines": [[] for _ in range(6)]}).encode()
        loff2 = tar.tell()
        tar.write(lines2)

    rows = [
        dict(
            key="k0",
            shard=0,
            pages=6,
            pdf_off=off0,
            pdf_size=len(pdf_6),
            split="train",
            lo_bucket=-1,
            lo_off=-1,
            lo_size=0,
            lo_pages=0,
            lines_off=loff0,
            lines_size=len(lines0),
        ),
        dict(
            key="k1",
            shard=0,
            pages=8,
            pdf_off=off1,
            pdf_size=len(pdf_8),
            split="train",
            lo_bucket=0,
            lo_off=lo_off1,
            lo_size=len(rec1),
            lo_pages=1,
            lines_off=loff1,
            lines_size=len(lines1),
        ),
        dict(
            key="k2",
            shard=0,
            pages=6,
            pdf_off=off2,
            pdf_size=len(pdf_6),
            split="train",
            lo_bucket=None,
            lo_off=None,
            lo_size=None,
            lo_pages=None,
            lines_off=loff2,
            lines_size=len(lines2),
        ),
    ]
    pq.write_table(pa.table({k: [r[k] for r in rows] for k in rows[0]}), root / "index.parquet")

    # Transcript-dependent tasks still enforce lo_pages > 0 and min_coverage.
    assert len(_dataset(str(root), "page_ocr")) == 1
    for task in ("transcribe_page", "missing_page", "find_page"):
        assert len(_dataset(str(root), task)) == 0

    # page_order keeps all three documents regardless of LightOn coverage.
    ds = _dataset(str(root), "page_order", window_pages=(4, 4))
    assert len(ds) == 3
    assert ds.transcripts(0) == {}
    assert ds.transcripts(2) == {}

    # Stub PDF rendering so the full build path runs without pypdfium2, and forbid transcript I/O.
    monkeypatch.setattr(
        pdfa_mod,
        "render_pdf_pages",
        lambda pdf_bytes, pages, dim: [Image.new("RGB", (64, 64)) for _ in pages],
    )
    monkeypatch.setattr(
        ds,
        "transcripts",
        lambda doc: pytest.fail("page_order must not read LightOn transcripts"),
    )
    for doc in range(3):
        for epoch in range(4):
            rng = ds.epoch_rng(doc, epoch)
            ds.target_dim_for(rng)
            plan = ds._plan(doc, rng)
            assert len(plan.pages) == 4
            order = [int(k) - 1 for k in plan.turn[1].split(", ")]
            restored = [plan.pages[k] for k in order]
            assert restored == sorted(plan.pages)
            ex = ds.get(doc, epoch)
            assert _image_blocks(ex) == 4
    assert getattr(ds, "_row_skip_count", 0) == 0
