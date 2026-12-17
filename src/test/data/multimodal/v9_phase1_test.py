"""Unit and integration tests for v9 Mid-Training Phase 1 upgrades.

Covers:
1. Branched multi-page ``PdfaPagesDataset`` (``num_branches``, ``extra_find_page_branches``,
   ``annotation_sampling``, ``context_max_crops`` across multiple target pages, and ``max_window``).
2. ``TextRichCaptionDataset`` unlocked ``code`` and structured ``data`` sibling branches,
   placeholder/graphic-QA filtering, and ``include_models`` / ``exclude_models``.
3. ``OcrCaptionTarsDataset`` consecutive word & n-gram spam filtering (``drop`` and ``collapse``).
4. ``PixMoPointsV2Dataset`` / ``PixMoCountV2Dataset`` ``exclude_labels`` (``SA1B_STUFF_EXCLUDE_LABELS``),
   ``p_annotated_negatives`` refusal-prior control, and index/keep parity.
5. Single-digit coordinate formats (``spaced_digits`` and ``coord_tokens``) in ``grounding.py``,
   ``SftFormatter``, ``PixMoPointsV2``, ``CoSynPoint``, and ``PixMoMultiPoints`` plus round-trip
   parsing and legacy fingerprint preservation.
6. ``vision_alignment_data`` / ``vision_midtraining`` opt-in Phase 1 recipe wiring.
"""

from __future__ import annotations

import io
import json
import tarfile

import numpy as np
import pytest
from datasets import Dataset, DatasetDict
from PIL import Image

from olmo_core.data.multimodal import pdfa_pages as pdfa_mod
from olmo_core.data.multimodal.grounding import (
    COORD_FORMATS,
    COORD_TOKENS,
    format_coord,
    format_multi_image_points_tag,
    format_points_tag,
    multi_image_pointing_answer,
    parse_points_tag,
    pointing_answer,
    validate_coord_format,
)
from olmo_core.data.multimodal.ocr_caption_tars import (
    OcrCaptionTarsDatasetConfig,
    collapse_consecutive_repeats,
    has_consecutive_repeats,
)
from olmo_core.data.multimodal.pdfa_pages import PdfaPagesDatasetConfig
from olmo_core.data.multimodal.pixmo_points import (
    CoSynPointDatasetConfig,
    PixMoPointsDatasetConfig,
    _adapter_fingerprint,
)
from olmo_core.data.multimodal.pixmo_points_v2 import (
    SA1B_STUFF_EXCLUDE_LABELS,
    PixMoCountV2DatasetConfig,
    PixMoPointsV2DatasetConfig,
)
from olmo_core.data.multimodal.sft_formatter import SftFormatter
from olmo_core.data.multimodal.text_rich_caption import (
    ALL_LEVELS,
    CAPTION_LEVELS,
    TextRichCaptionDatasetConfig,
    is_usable_data_value,
    level_style,
)
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.internal.vision_alignment_data import (
    SA1B_POINTS_SOURCE_NAME,
    STAGE1_PDFA_BRANCHED_SOURCES,
    apply_v9_phase1_cleanups,
    build_stage1_pdfa_sources,
    build_stage1_sa1b_points_source,
)

from .stage1_document_mode_test import DOLMA2_IDS, _Tok

_TOK = _Tok()


# ---------------------------------------------------------------------------
# 1. Branched PdfaPagesDataset
# ---------------------------------------------------------------------------


def _make_pdfa_store(tmp_path, n_pages: int = 12):
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = tmp_path / "pdfa_branched"
    (root / "pdfa").mkdir(parents=True)
    (root / "lighton").mkdir()

    def page_text(p: int) -> str:
        # Three distinct quotable lines per page so find_page can draw > n_pages branches too.
        return (
            f"# Common Report Header Repeated On Every Page\n\n"
            f"First unique sentence on page {p + 1} discussing topic alpha_{p:03d} in detail.\n"
            f"Second unique sentence on page {p + 1} discussing topic beta_{p:03d} in detail.\n"
            f"Third unique sentence on page {p + 1} discussing topic gamma_{p:03d} in detail."
        )

    with (
        open(root / "pdfa" / "pdfa-0000.tar", "wb") as tar,
        open(root / "lighton" / "lighton-000.jsonl", "wb") as lo,
    ):
        pdf_bytes = b"%PDF-1.4 dummy"
        pdf_off = tar.tell()
        tar.write(pdf_bytes)
        layer = [["Common footer on every single page"] for _ in range(n_pages)]
        lines_bytes = json.dumps({"lines": layer}).encode()
        lines_off = tar.tell()
        tar.write(lines_bytes)
        pages = [[p, page_text(p), 40, 0, 0, 0, "train"] for p in range(n_pages)]
        record = (json.dumps({"key": "doc0", "pages": pages}) + "\n").encode()
        lo_off = lo.tell()
        lo.write(record)

    row = dict(
        key="doc0",
        shard=0,
        pages=n_pages,
        pdf_off=pdf_off,
        pdf_size=len(pdf_bytes),
        split="train",
        lo_bucket=0,
        lo_off=lo_off,
        lo_size=len(record),
        lo_pages=n_pages,
        lines_off=lines_off,
        lines_size=len(lines_bytes),
    )
    pq.write_table(pa.table({k: [v] for k, v in row.items()}), root / "index.parquet")
    return str(root)


def test_pdfa_branched_transcribe_and_extra_find_page(tmp_path, monkeypatch):
    root = _make_pdfa_store(tmp_path, n_pages=12)
    monkeypatch.setattr(
        pdfa_mod,
        "render_pdf_pages",
        lambda pdf_bytes, pages, dim: [Image.new("RGB", (64, 64)) for _ in pages],
    )
    ds = PdfaPagesDatasetConfig(
        task="transcribe_page",
        dataset_path=root,
        window_pages=(8, 8),
        num_branches=(4, 5),
        extra_find_page_branches=(6, 8),
        max_crops=4,
        context_max_crops=1,
        token_ids=DOLMA2_IDS,
        message_format="document",
    ).build(_TOK)

    rng = ds.epoch_rng(0, 0)
    ds.target_dim_for(rng)
    plan = ds._plan(0, rng)
    assert len(plan.pages) == 8
    n_transcribe = sum(1 for p, _ in plan.turns if p.startswith(("Transcribe", "Write out", "Convert")))
    n_find = sum(1 for p, _ in plan.turns if p.startswith("Question:"))
    assert 4 <= n_transcribe <= 5
    assert 6 <= n_find <= 8
    assert len(plan.turns) == n_transcribe + n_find
    # Every targeted page (both transcribe and find_page) receives max_crops; others context_max_crops.
    target_set = set(plan.targets)
    assert plan.crops == [4 if p in target_set else 1 for p in plan.pages]

    ex = ds.get(0, 0)
    # Exactly 8 rendered page prefixes shared across all sibling branches (0 extra ViT encodes).
    assert int((ex["input_ids"] == DOLMA2_IDS.im_start_id).sum()) == 8
    # subsegment_ids: one shared prefix + len(plan.turns) isolated sibling branches.
    unique_subs = sorted(set(ex["subsegment_ids"].tolist()))
    assert len(unique_subs) == len(plan.turns) + 1
    # Every sibling branch carries positive loss tokens.
    prefix_sub = int(ex["subsegment_ids"][0])
    for sub in unique_subs:
        if sub == prefix_sub:
            assert (ex["loss_masks"][ex["subsegment_ids"] == sub] == 0).all()
        else:
            assert (ex["loss_masks"][ex["subsegment_ids"] == sub] > 0).any()


def test_pdfa_branched_find_page_spans_distinct_pages_then_round_robins(tmp_path, monkeypatch):
    root = _make_pdfa_store(tmp_path, n_pages=6)
    monkeypatch.setattr(
        pdfa_mod,
        "render_pdf_pages",
        lambda pdf_bytes, pages, dim: [Image.new("RGB", (64, 64)) for _ in pages],
    )
    # Ask for 10 branches on a 6-page window (3 unique lines/page = 18 available):
    # first 6 branches must cover all 6 distinct pages; remaining 4 draw distinct additional lines.
    ds = PdfaPagesDatasetConfig(
        task="find_page",
        dataset_path=root,
        window_pages=(6, 6),
        num_branches=(10, 10),
        max_crops=1,
        token_ids=DOLMA2_IDS,
        message_format="document",
    ).build(_TOK)
    rng = ds.epoch_rng(0, 0)
    ds.target_dim_for(rng)
    plan = ds._plan(0, rng)
    assert len(plan.turns) == 10
    assert set(plan.targets[:6]) == set(range(6))
    # All quoted lines across the 10 branches must be distinct.
    assert len({prompt for prompt, _ in plan.turns}) == 10
    ex = ds.get(0, 0)
    assert int((ex["input_ids"] == DOLMA2_IDS.im_start_id).sum()) == 6
    assert len(set(ex["subsegment_ids"].tolist())) == 11


def test_pdfa_missing_page_extra_find_page_queries_only_shown_pages(tmp_path, monkeypatch):
    root = _make_pdfa_store(tmp_path, n_pages=8)
    monkeypatch.setattr(
        pdfa_mod,
        "render_pdf_pages",
        lambda pdf_bytes, pages, dim: [Image.new("RGB", (64, 64)) for _ in pages],
    )
    ds = PdfaPagesDatasetConfig(
        task="missing_page",
        dataset_path=root,
        window_pages=(8, 8),
        extra_find_page_branches=(4, 4),
        max_crops=1,
        token_ids=DOLMA2_IDS,
        message_format="document",
    ).build(_TOK)
    rng = ds.epoch_rng(0, 0)
    ds.target_dim_for(rng)
    plan = ds._plan(0, rng)
    missing = plan.targets[0]
    find_targets = plan.targets[1:]
    assert missing not in plan.pages
    assert len(find_targets) == 4
    assert all(t in plan.pages and t != missing for t in find_targets)
    ex = ds.get(0, 0)
    assert int((ex["input_ids"] == DOLMA2_IDS.im_start_id).sum()) == 7
    assert len(set(ex["subsegment_ids"].tolist())) == 6


@pytest.mark.parametrize(
    "kw",
    [
        {"task": "page_ocr", "num_branches": (2, 3)},
        {"task": "page_order", "num_branches": (2, 2)},
        {"task": "missing_page", "num_branches": (2, 2)},
        {"task": "transcribe_page", "num_branches": (0, 2)},
        {"task": "transcribe_page", "num_branches": (4, 2)},
        {"task": "find_page", "extra_find_page_branches": (2, 4)},
        {"task": "page_order", "extra_find_page_branches": (1, 2)},
        {"task": "transcribe_page", "extra_find_page_branches": (-1, 2)},
    ],
)
def test_pdfa_branch_config_validation_rejects_invalid(kw):
    with pytest.raises(OLMoConfigurationError):
        PdfaPagesDatasetConfig(**kw).validate()


def test_pdfa_unbranched_defaults_preserve_max_window(tmp_path):
    root = _make_pdfa_store(tmp_path, n_pages=12)
    ds_default = PdfaPagesDatasetConfig(
        task="transcribe_page",
        dataset_path=root,
        window_pages=(4, 12),
        max_crops=1,
        max_sequence_length=3500 + 5 * 288,
    ).build(_TOK)
    ds_branched = PdfaPagesDatasetConfig(
        task="transcribe_page",
        dataset_path=root,
        window_pages=(4, 12),
        num_branches=(4, 5),
        max_crops=1,
        max_sequence_length=3500 + 5 * 288,
    ).build(_TOK)
    assert ds_default.max_window() == 5
    assert ds_branched.max_window() <= ds_default.max_window()


# ---------------------------------------------------------------------------
# 2. TextRichCaptionDataset unlocked code + data branches
# ---------------------------------------------------------------------------


def _write_text_rich(tmp_path, category: str, rows):
    records = []
    for row in rows:
        rel = f"{category}/{row['id']}/{row['id']}.png"
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 48), color=(40, 120, 200)).save(p)
        rec = {
            "id": row["id"],
            "category": category,
            "image_relpath": rel,
            "model_name": row.get("model_name", "claude-sonnet-4-5"),
            "high_level": row.get("high_level", "High summary."),
            "mid_level": row.get("mid_level", "Mid description."),
            "low_level": row.get("low_level", "Low dense readout."),
            "code": row.get("code", "import matplotlib.pyplot as plt\nplt.plot([1, 2])"),
            "data": row.get("data", "already included in the code"),
        }
        records.append(rec)
    DatasetDict({"train": Dataset.from_list(records)}).save_to_disk(
        str(tmp_path / "hf" / category)
    )
    return str(tmp_path)


def test_text_rich_unlocks_code_and_filters_data_placeholders(tmp_path):
    assert ALL_LEVELS == ("high_level", "mid_level", "low_level", "code", "data")
    assert level_style("code") == "fig_code"
    assert level_style("data") == "fig_data"
    assert not is_usable_data_value("already included in the code")
    assert is_usable_data_value("a,b\n1,2\n3,4", category="chart")
    assert not is_usable_data_value(
        json.dumps({"question": "Which?", "answer": "A", "explanation": "Because", "graph": "..."}),
        category="graphic",
    )

    root = _write_text_rich(
        tmp_path,
        "chart",
        [
            {
                "id": "r0",
                "model_name": "claude-sonnet-4-5",
                "data": "already included in the code",
            },
            {
                "id": "r1",
                "model_name": "claude-sonnet-3-5",
                "data": "Category,Val\nA,10\nB,20",
            },
        ],
    )
    ds = TextRichCaptionDatasetConfig(
        category="chart",
        dataset_path=root,
        levels=ALL_LEVELS,
        max_crops=1,
        token_ids=DOLMA2_IDS,
        message_format="document",
    ).build(_TOK)

    # Row 0 has placeholder data -> 4 branches (high, mid, low, code); Row 1 has real CSV -> 5 branches.
    t0 = ds.turns(ds._data[0])
    t1 = ds.turns(ds._data[1])
    assert [p for p, _ in t0] == ["fig_caption_high:", "fig_caption_mid:", "fig_caption_low:", "fig_code:"]
    assert [p for p, _ in t1] == [
        "fig_caption_high:",
        "fig_caption_mid:",
        "fig_caption_low:",
        "fig_code:",
        "fig_data:",
    ]

    # Single shared image encode (0 extra crops) across all 5 branches on Row 1.
    ex0 = ds[0]
    ex1 = ds[1]
    assert ex0["images"].shape == ex1["images"].shape
    assert len(set(ex0["subsegment_ids"].tolist())) == 5  # prefix + 4 branches
    assert len(set(ex1["subsegment_ids"].tolist())) == 6  # prefix + 5 branches

    # Model filtering works cleanly.
    ds_modern = TextRichCaptionDatasetConfig(
        category="chart",
        dataset_path=root,
        levels=CAPTION_LEVELS + ("code",),
        exclude_models=("claude-sonnet-3-5",),
        max_crops=1,
    ).build(_TOK)
    assert len(ds_modern) == 1
    assert ds_modern._data[int(ds_modern._index[0])]["id"] == "r0"


def test_text_rich_skips_graphic_qa_json_data(tmp_path):
    qa_blob = json.dumps(
        {"question": "Which snack?", "answer": "Nuts", "explanation": "Highest", "graph": "asy"}
    )
    root = _write_text_rich(tmp_path, "graphic", [{"id": "g0", "data": qa_blob}])
    ds = TextRichCaptionDatasetConfig(
        category="graphic", dataset_path=root, levels=ALL_LEVELS, max_crops=1
    ).build(_TOK)
    styles = [p for p, _ in ds.turns(ds._data[0])]
    assert "fig_code:" in styles
    assert "fig_data:" not in styles


# ---------------------------------------------------------------------------
# 3. OcrCaptionTarsDataset spam filter
# ---------------------------------------------------------------------------


def _write_ocr_tar(tmp_path, samples):
    tar_path = tmp_path / "shard-000.tar"
    img_buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(img_buf, format="JPEG")
    img_bytes = img_buf.getvalue()
    with tarfile.open(tar_path, "w") as tf:
        for key, caption in samples:
            ti = tarfile.TarInfo(f"{key}.jpg")
            ti.size = len(img_bytes)
            tf.addfile(ti, io.BytesIO(img_bytes))
            js = json.dumps({"caption": caption}).encode()
            tj = tarfile.TarInfo(f"{key}.json")
            tj.size = len(js)
            tf.addfile(tj, io.BytesIO(js))
    return str(tmp_path)


def test_ocr_repeat_helpers_and_tar_dataset_modes(tmp_path):
    assert has_consecutive_repeats("RADAR RADAR RADAR", 2, ngram_max=1)
    assert not has_consecutive_repeats("RADAR RADAR OK", 2, ngram_max=1)
    assert has_consecutive_repeats(
        "ComfortZone TD ComfortZone TD ComfortZone TD", 2, ngram_max=4
    )
    assert not has_consecutive_repeats(
        "ComfortZone TD ComfortZone TD ComfortZone TD", 2, ngram_max=1
    )
    assert (
        collapse_consecutive_repeats("hello GATES GATES GATES GATES world", 2, ngram_max=1)
        == "hello GATES GATES world"
    )
    assert (
        collapse_consecutive_repeats("A B A B A B A B C", 2, ngram_max=2)
        == "A B A B C"
    )

    root = _write_ocr_tar(
        tmp_path,
        [
            ("s0", "<text>DELL DELL DELL</text>"),
            ("s1", "<text>P IN R P IN R P IN R</text>"),
            ("s2", "<text>CLEAN SIGN TEXT 2026</text>"),
        ],
    )
    cache_dir = str(tmp_path / "cache")

    # Default (v8): no spam filtering.
    ds_default = OcrCaptionTarsDatasetConfig(
        dataset_path=root,
        index_cache_dir=cache_dir,
        max_crops=1,
        token_ids=DOLMA2_IDS,
        message_format="document",
    ).build(_TOK)
    assert ds_default.text({"caption": "<text>DELL DELL DELL</text>"}) == "DELL DELL DELL"

    # Drop mode: skips s0 & s1 cleanly via get_example_with_skip -> returns s2.
    ds_drop = OcrCaptionTarsDatasetConfig(
        dataset_path=root,
        index_cache_dir=cache_dir,
        max_consecutive_repeats=2,
        repeat_ngram_max=4,
        repeat_filter_mode="drop",
        max_crops=1,
        token_ids=DOLMA2_IDS,
        message_format="document",
    ).build(_TOK)
    with pytest.raises(ValueError, match="repeated token spam"):
        ds_drop.text({"caption": "<text>DELL DELL DELL</text>"})
    with pytest.raises(ValueError, match="repeated token spam"):
        ds_drop.text({"caption": "<text>P IN R P IN R P IN R</text>"})
    np.testing.assert_array_equal(ds_drop[0]["input_ids"], ds_drop[2]["input_ids"])

    # Collapse mode: trims excess repeats in place.
    ds_collapse = OcrCaptionTarsDatasetConfig(
        dataset_path=root,
        index_cache_dir=cache_dir,
        max_consecutive_repeats=1,
        repeat_ngram_max=4,
        repeat_filter_mode="collapse",
        max_crops=1,
    ).build(_TOK)
    assert ds_collapse.text({"caption": "<text>DELL DELL DELL</text>"}) == "DELL"
    assert ds_collapse.text({"caption": "<text>P IN R P IN R P IN R</text>"}) == "P IN R"


# ---------------------------------------------------------------------------
# 4. PixMoPointsV2 exclude_labels + p_annotated_negatives + PixMoCountV2
# ---------------------------------------------------------------------------


def _write_points_v2(tmp_path, rows):
    records = []
    for idx, row in enumerate(rows):
        img = tmp_path / f"img_{idx}.png"
        Image.new("RGB", (64, 64), color=(100, 100, 100)).save(img)
        records.append(
            {
                "image": str(img),
                "image_url": f"http://example.com/{idx}.png",
                "source": "pointing",
                "annotations": row["annotations"],
                "easy_negatives": row.get("easy_negatives", []),
                "paired_negatives": row.get("paired_negatives", []),
                "paired_negatives_v2": row.get("paired_negatives_v2", []),
            }
        )
    path = str(tmp_path / "points_v2")
    Dataset.from_list(records).save_to_disk(path)
    return path


def test_points_v2_exclude_labels_and_max_points_agree_with_index(tmp_path):
    pts_35 = [[float(i), float(i), 0.0] for i in range(35)]
    pts_2 = [[10.0, 20.0, 0.0], [30.0, 40.0, 0.0]]
    path = _write_points_v2(
        tmp_path,
        [
            # Row 0: only broad stuff labels -> dropped completely by index!
            {
                "annotations": [
                    {"label": "Street", "points": pts_2, "audit_result": "correct"},
                    {"label": "building facade", "points": pts_2, "audit_result": "correct"},
                ]
            },
            # Row 1: >30 points only -> dropped by max_points=30!
            {
                "annotations": [
                    {"label": "person", "points": pts_35, "audit_result": "correct"},
                ]
            },
            # Row 2: mix of stuff + valid countable object -> kept, only "bicycle" survives!
            {
                "annotations": [
                    {"label": "street", "points": pts_2, "audit_result": "correct"},
                    {"label": "bicycle", "points": pts_2, "audit_result": "correct"},
                ],
                "easy_negatives": ["road", "dog"],
            },
        ],
    )
    ds = PixMoPointsV2DatasetConfig(
        dataset_path=path,
        heldout_paths=(),
        max_points=30,
        exclude_labels=SA1B_STUFF_EXCLUDE_LABELS,
        n_easy_samples=2,
        max_crops=1,
        token_ids=DOLMA2_IDS,
        message_format="document",
    ).build(_TOK)
    assert len(ds) == 1
    row = ds._data[int(ds._index[0])]
    msgs, _ = ds.format_row(row, np.random.RandomState(0))
    labels = [m["label"] for m in msgs]
    assert "bicycle" in labels
    assert "dog" in labels
    assert "street" not in labels and "road" not in labels


def test_points_v2_p_annotated_negatives_controls_refusal_rate(tmp_path):
    pts_1 = [[25.0, 50.0, 0.0]]
    path = _write_points_v2(
        tmp_path,
        [
            # Row 0: 1 positive + 10 annotated absences
            {
                "annotations": [{"label": "cat", "points": pts_1, "audit_result": "correct"}]
                + [{"label": f"absent_{k}", "points": [], "audit_result": "n/a"} for k in range(10)]
            },
            # Row 1: absence-only row (2 annotated absences, 0 positives)
            {
                "annotations": [
                    {"label": "unicorn", "points": [], "audit_result": "n/a"},
                    {"label": "dragon", "points": [], "audit_result": "n/a"},
                ]
            },
        ],
    )
    # p=0.0 drops absence-only row at index time and keeps only positive on row 0.
    ds_zero = PixMoPointsV2DatasetConfig(
        dataset_path=path,
        heldout_paths=(),
        p_annotated_negatives=0.0,
        n_easy_samples=0,
        max_crops=1,
    ).build(_TOK)
    assert len(ds_zero) == 1
    msgs0, _ = ds_zero.format_row(ds_zero._data[int(ds_zero._index[0])], np.random.RandomState(0))
    assert [m["label"] for m in msgs0] == ["cat"]

    # p=0.4 keeps ~4 of 10 annotated absences on row 0 AND never produces empty messages on row 1.
    ds_sub = PixMoPointsV2DatasetConfig(
        dataset_path=path,
        heldout_paths=(),
        p_annotated_negatives=0.4,
        n_easy_samples=0,
        max_crops=1,
    ).build(_TOK)
    assert len(ds_sub) == 2
    neg_counts = []
    for ep in range(30):
        m0, _ = ds_sub.format_row(ds_sub._data[0], np.random.RandomState(ep))
        neg_counts.append(sum(1 for m in m0 if len(m["points"]) == 0))
        m1, _ = ds_sub.format_row(ds_sub._data[1], np.random.RandomState(ep))
        assert len(m1) >= 1  # absence-only row still yields at least one valid branch
    assert 3.0 <= float(np.mean(neg_counts)) <= 5.0


def test_count_v2_exclude_labels(tmp_path):
    img = tmp_path / "c0.png"
    Image.new("RGB", (64, 64)).save(img)
    records = [
        {
            "image": str(img),
            "image_sha256": "aaa",
            "points": [{"label": "street", "points": [[10.0, 10.0]], "audit_result": "correct"}],
        },
        {
            "image": str(img),
            "image_sha256": "bbb",
            "points": [
                {"label": "street", "points": [[10.0, 10.0]], "audit_result": "correct"},
                {"label": "apple", "points": [[20.0, 30.0]], "audit_result": "correct"},
            ],
        },
    ]
    path = str(tmp_path / "count_v2")
    DatasetDict({"train": Dataset.from_list(records)}).save_to_disk(path)
    ds = PixMoCountV2DatasetConfig(
        dataset_path=path,
        heldout_paths=(),
        exclude_labels=("street",),
        max_crops=1,
    ).build(_TOK)
    assert len(ds) == 1
    msgs = ds.format_row(ds._data[int(ds._index[0])], np.random.RandomState(0), (64, 64))
    assert [m["label"] for m in msgs] == ["apple"]


# ---------------------------------------------------------------------------
# 5. Single-digit coordinate formats + round-trip + fingerprint preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("coord_format", COORD_FORMATS)
def test_grounding_coord_formats_round_trip(coord_format):
    pts = [(0.042, 0.789), (0.500, 0.123), (0.999, 0.001)]
    tag = format_points_tag(pts, "cat", coord_format=coord_format)
    if coord_format == "html-v2":
        assert tag == '<points coords="1 1 042 789 2 500 123 3 999 001">cat</points>'
    elif coord_format == "spaced_digits":
        assert tag == '<points coords="1 1 0 4 2 7 8 9 2 5 0 0 1 2 3 3 9 9 9 0 0 1">cat</points>'
    elif coord_format == "coord_tokens":
        assert "<|coord_0|><|coord_4|><|coord_2|>" in tag
        assert len(COORD_TOKENS) == 10
    parsed = parse_points_tag(tag)
    assert len(parsed) == 1
    img_idx, parsed_pts = parsed[0]
    assert img_idx == 1
    np.testing.assert_allclose(parsed_pts, pts, atol=1e-6)

    # Multi-image round-trip
    multi = [(1, [(0.042, 0.789)]), (3, [(0.500, 0.123), (0.999, 0.001)])]
    mtag = format_multi_image_points_tag(multi, "cat", coord_format=coord_format)
    mparsed = parse_points_tag(mtag)
    assert [idx for idx, _ in mparsed] == [1, 3]
    np.testing.assert_allclose(mparsed[0][1], multi[0][1], atol=1e-6)
    np.testing.assert_allclose(mparsed[1][1], multi[1][1], atol=1e-6)

    # Point-count wrapper
    ans = pointing_answer(pts, "cat", "point_count", coord_format=coord_format)
    assert ans.startswith("Counting the <points ") and ans.endswith(" shows a total of 3.")
    mans = multi_image_pointing_answer(multi, "cat", "multi_image_point_then_count", coord_format=coord_format)
    assert mans.endswith(" shows a total of 3.")


def test_spaced_digits_clamps_one_point_zero_to_999():
    assert format_coord(1000, "html-v2") == "1000"
    assert format_coord(1000, "spaced_digits") == "9 9 9"
    assert format_coord(1000, "coord_tokens") == "<|coord_1|><|coord_0|><|coord_0|><|coord_0|>"
    with pytest.raises(OLMoConfigurationError):
        validate_coord_format("bad_format")


def test_sft_formatter_and_adapter_fingerprint_with_coord_format():
    fmt = SftFormatter(
        prompt_templates="none",
        system_prompt="style_and_length_v2",
        coord_format="spaced_digits",
    )
    out = fmt.format_points(
        {"style": "pointing", "label": "dog", "points": [[4.2, 78.9]], "point_scale": 100}
    )
    assert out == '<points coords="1 1 0 4 2 7 8 9">dog</points>'

    # Legacy content fingerprint stays identical for default coord_format and changes when overridden.
    fp_default = _adapter_fingerprint("PixMoPointsDataset", PixMoPointsDatasetConfig(), [])
    fp_explicit = _adapter_fingerprint(
        "PixMoPointsDataset", PixMoPointsDatasetConfig(coord_format="html-v2"), []
    )
    fp_spaced = _adapter_fingerprint(
        "PixMoPointsDataset", PixMoPointsDatasetConfig(coord_format="spaced_digits"), []
    )
    assert fp_default == fp_explicit
    assert fp_spaced != fp_default


# ---------------------------------------------------------------------------
# 6. Recipe wiring helpers (vision_alignment_data)
# ---------------------------------------------------------------------------


def test_phase1_recipe_helpers_are_opt_in_and_wire_cleanly():
    # Default PDFA stays unbranched; branched=True applies STAGE1_PDFA_BRANCHED_SOURCES.
    unbranched = build_stage1_pdfa_sources(262144, dataset_path="/tmp/fake")
    branched = build_stage1_pdfa_sources(262144, dataset_path="/tmp/fake", branched=True)
    assert unbranched["pdfa_transcribe_page"].num_branches == (1, 1)
    assert branched["pdfa_transcribe_page"].num_branches == (4, 5)
    assert branched["pdfa_transcribe_page"].extra_find_page_branches == (8, 12)
    assert branched["pdfa_find_page_long"].num_branches == (8, 12)
    assert set(branched) == set(STAGE1_PDFA_BRANCHED_SOURCES)

    # SA-1B default vs clean_v9: v9 audit reverted stuff-label stripping and max_points=30 cap.
    sa1b_v8 = build_stage1_sa1b_points_source(262144, dataset_path="/tmp/fake")
    sa1b_v9 = build_stage1_sa1b_points_source(262144, dataset_path="/tmp/fake", clean_v9=True)
    assert sa1b_v8.max_points == 60 and sa1b_v8.exclude_labels == ()
    assert sa1b_v9.max_points == 60 and sa1b_v9.exclude_labels == ()
    # Explicit overrides still work if explicitly requested.
    sa1b_custom = build_stage1_sa1b_points_source(
        262144, dataset_path="/tmp/fake", max_points=25, exclude_labels=SA1B_STUFF_EXCLUDE_LABELS
    )
    assert sa1b_custom.max_points == 25 and sa1b_custom.exclude_labels == SA1B_STUFF_EXCLUDE_LABELS

    # apply_v9_phase1_cleanups updates every Phase 1 source cleanly.
    from olmo_core.data.multimodal.branched_image_text import BranchedImageTextDatasetConfig
    from olmo_core.data.multimodal.nemotron_image import NemotronImageDatasetConfig
    from olmo_core.data.multimodal.olmocr import OlmOcrMixDatasetConfig
    from olmo_core.internal.vision_alignment_data import STAGE1_V9_PHASE1_DROPPED_V8_SOURCES

    assert "nemotron_sparsetables" not in STAGE1_V9_PHASE1_DROPPED_V8_SOURCES
    assert "nemotron_babyvision" not in STAGE1_V9_PHASE1_DROPPED_V8_SOURCES
    assert "cosyn_music_exp" not in STAGE1_V9_PHASE1_DROPPED_V8_SOURCES

    sources = {
        "text_rich_chart": TextRichCaptionDatasetConfig(category="chart"),
        "text_rich_graphic": TextRichCaptionDatasetConfig(category="graphic"),
        "textocr": OcrCaptionTarsDatasetConfig(dataset_path="/tmp/t", style="textocr"),
        "gldv2": OcrCaptionTarsDatasetConfig(dataset_path="/tmp/g", style="landmark_caption"),
        "olmocr_loc_transcripts": OlmOcrMixDatasetConfig(subset="loc_transcripts"),
        "pdfa_page_ocr": PdfaPagesDatasetConfig(task="page_ocr"),
        "nemotron_sparsetables": BranchedImageTextDatasetConfig(
            dataset_path="/tmp/st", caption_column="text", style="sparse_table_html"
        ),
        "chartnet_core": BranchedImageTextDatasetConfig(
            dataset_path="/tmp/cn", branches_column="branches"
        ),
        "nemotron_babyvision": NemotronImageDatasetConfig(subset="nemotron_babyvision"),
        SA1B_POINTS_SOURCE_NAME: sa1b_v8,
        "pixmo_points_v2": PixMoPointsV2DatasetConfig(),
        "cosyn_point_v2": CoSynPointDatasetConfig(),
    }
    apply_v9_phase1_cleanups(
        sources,
        unlock_text_rich_code=True,
        unlock_text_rich_data=False,
        filter_textocr_spam=True,
        clean_sa1b=True,
        pointing_p_annotated_negatives=0.4,
        pointing_n_easy_samples=0,
        coord_format="coord_tokens",
        drop_empty_olmocr=True,
        filter_pdfa_seo_spam=True,
        fix_sparsetables_html=True,
        filter_chartnet_derived_branches=True,
        filter_babyvision_meta_cot=True,
    )
    assert sources["text_rich_chart"].levels == CAPTION_LEVELS + ("code",)
    assert sources["text_rich_graphic"].levels == CAPTION_LEVELS + ("code",)
    assert sources["textocr"].max_consecutive_repeats == 2
    assert sources["textocr"].repeat_ngram_max == 4
    assert sources["gldv2"].max_consecutive_repeats is None  # untouched non-textocr tar
    assert sources[SA1B_POINTS_SOURCE_NAME].max_points == 60
    assert sources[SA1B_POINTS_SOURCE_NAME].exclude_labels == ()
    assert sources["pixmo_points_v2"].p_annotated_negatives == 0.4
    assert sources["pixmo_points_v2"].n_easy_samples == 0
    assert sources["pixmo_points_v2"].coord_format == "coord_tokens"
    assert sources["cosyn_point_v2"].coord_format == "coord_tokens"
    assert sources["olmocr_loc_transcripts"].drop_empty_transcripts is True
    assert sources["pdfa_page_ocr"].filter_seo_spam is True
    assert sources["nemotron_sparsetables"].fix_sparsetables_merged_cells is True
    assert sources["chartnet_core"].drop_derived_chart_csv_summary is True
    assert sources["nemotron_babyvision"].drop_user_meta_reasoning is True


def test_vision_midtraining_recipe_wires_v9_phase1_flags():
    from olmo_core.internal.vision_midtraining import (
        MixedMidtrainingRecipeConfig,
        _build_stage1_visual_sources_and_means,
        _check_stage1_only_options,
    )

    # Non-stage1 recipe rejects Phase 1 flags cleanly.
    bad = MixedMidtrainingRecipeConfig(pdfa_branched=True)
    with pytest.raises(OLMoConfigurationError, match="recipe.pdfa_branched"):
        _check_stage1_only_options(bad)
    for bad_flag in (
        "olmocr_drop_empty",
        "pdfa_filter_seo_spam",
        "sparsetables_fix_html",
        "chartnet_drop_derived_branches",
        "babyvision_drop_meta_cot",
    ):
        with pytest.raises(OLMoConfigurationError, match=f"recipe.{bad_flag}"):
            _check_stage1_only_options(MixedMidtrainingRecipeConfig(**{bad_flag: True}))

    # Stage-1 v7 recipe with Phase 1 flags wires every upgraded config field.
    recipe = MixedMidtrainingRecipeConfig(
        visual_data="stage1_v7",
        sequence_length=262144,
        annotation_layout="branched",
        pdfa_loss_shares={"pdfa_transcribe_page": 0.05, "pdfa_find_page_long": 0.02},
        pdfa_mean_loss_weights={"pdfa_transcribe_page": 1500.0, "pdfa_find_page_long": 50.0},
        sa1b_points_loss_share=0.02,
        sa1b_points_mean_loss_weight=120.0,
        extra_loss_shares={"nemotron_sparsetables": 0.01, "chartnet_core": 0.02},
        extra_mean_loss_weights={"nemotron_sparsetables": 200.0, "chartnet_core": 400.0},
        pdfa_branched=True,
        text_rich_unlock_code_data=True,
        textocr_filter_spam=True,
        sa1b_clean_v9=True,
        pointing_p_annotated_negatives=0.4,
        pointing_n_easy_samples=0,
        pointing_coord_format="spaced_digits",
        olmocr_drop_empty=True,
        pdfa_filter_seo_spam=True,
        sparsetables_fix_html=True,
        chartnet_drop_derived_branches=True,
        babyvision_drop_meta_cot=True,
    )
    sources, _ = _build_stage1_visual_sources_and_means(
        recipe, documents=True, build_sources=True
    )
    assert sources["pdfa_transcribe_page"].num_branches == (4, 5)
    assert sources["pdfa_transcribe_page"].extra_find_page_branches == (8, 12)
    assert sources["pdfa_find_page_long"].num_branches == (8, 12)
    assert sources["pdfa_transcribe_page"].filter_seo_spam is True
    assert sources["text_rich_chart"].levels == CAPTION_LEVELS + ("code",)
    assert sources["text_rich_graphic"].levels == CAPTION_LEVELS + ("code",)
    assert sources["textocr"].max_consecutive_repeats == 2
    assert sources["textocr"].repeat_ngram_max == 4
    assert sources["sa1b_points"].max_points == 60
    assert sources["sa1b_points"].exclude_labels == ()
    assert sources["pixmo_points_v2"].p_annotated_negatives == 0.4
    assert sources["pixmo_points_v2"].n_easy_samples == 0
    assert sources["pixmo_points_v2"].coord_format == "spaced_digits"
    assert sources["sa1b_points"].coord_format == "spaced_digits"
    assert sources["cosyn_point_v2"].coord_format == "spaced_digits"
    assert sources["olmocr_loc_transcripts"].drop_empty_transcripts is True
    assert sources["nemotron_sparsetables"].fix_sparsetables_merged_cells is True
    assert sources["chartnet_core"].drop_derived_chart_csv_summary is True
    assert sources["nemotron_babyvision"].drop_user_meta_reasoning is True
    assert "cosyn_music_exp" in sources


def test_prepare_molmo2_tokenizer_registers_coord_tokens_as_non_special():
    from olmo_core.nn.vision.molmo2_tokens import (
        COORD_SPECIAL_TOKENS,
        IMAGE_SPECIAL_TOKENS,
        prepare_molmo2_tokenizer,
    )

    class _StubTok:
        def __init__(self):
            self._vocab = {"<|im_end|>": 100265, "a": 100277}
            self.added_calls = []

        def add_tokens(self, tokens, special_tokens=False):
            self.added_calls.append((tuple(tokens), special_tokens))
            next_id = max(self._vocab.values()) + 1
            for t in tokens:
                if t not in self._vocab:
                    self._vocab[t] = next_id
                    next_id += 1
            return len(tokens)

        def get_vocab(self):
            return dict(self._vocab)

        def convert_tokens_to_ids(self, tok):
            return self._vocab.get(tok, -1)

    tok = _StubTok()
    ids = prepare_molmo2_tokenizer(tok, model_vocab_size=100352, add_coord_tokens=True)
    assert ids.im_start_id == 100278
    assert ids.image_placeholder_id == 100283
    assert tok.added_calls == [
        (IMAGE_SPECIAL_TOKENS, True),
        (COORD_SPECIAL_TOKENS, False),
    ]
    assert [tok.convert_tokens_to_ids(t) for t in COORD_SPECIAL_TOKENS] == list(
        range(100284, 100294)
    )
    # Rejects if model_vocab_size cannot fit the extra 10 coord tokens.
    with pytest.raises(ValueError, match="Adapted tokenizer requires token ID"):
        prepare_molmo2_tokenizer(_StubTok(), model_vocab_size=100290, add_coord_tokens=True)
