"""CPU tests for BranchedImageTextDataset (multi-branch and single-caption corpora)."""

import io
import json

import datasets
import pytest
from PIL import Image

from olmo_core.data.multimodal.branched_image_text import (
    BranchedImageTextDatasetConfig,
    fix_sparsetables_html,
    is_derived_mark_chart_code,
)
from olmo_core.data.multimodal.dataset_compat import IndexedArrow, write_batch_index
from olmo_core.data.multimodal.message_weight import ATTEND_ALL_SUBSEGMENT_ID
from olmo_core.exceptions import OLMoConfigurationError

from ._helpers import FakeTokenizer


def _png_bytes(mode="RGBA", color=(0, 0, 0, 0)):
    buf = io.BytesIO()
    Image.new(mode, (48, 32), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_branched_image_text_multi_branch_layouts(tmp_path):
    img_path = tmp_path / "chart.png"
    img_path.write_bytes(_png_bytes("RGBA", (10, 20, 30, 255)))
    rows = [
        {
            "id": "r0",
            "image_path": str(img_path),
            "branches": [
                {"style": "chart_csv", "text": "x,y\n1,2"},
                {"style": "chart_code", "text": "import matplotlib.pyplot as plt"},
                {"style": "chart_summary", "text": "A simple line plot."},
            ],
        }
    ]
    ds_dir = tmp_path / "chart_ds"
    datasets.Dataset.from_list(rows).save_to_disk(str(ds_dir))

    # Branched ("all"): single prefix + 3 isolated subsegments
    tok = FakeTokenizer()
    ds_all = BranchedImageTextDatasetConfig(
        dataset_path=str(ds_dir),
        image_column="image_path",
        branches_column="branches",
        annotation_sampling="all",
        max_crops=1,
    ).build(tok)
    ex_all = ds_all[0]
    assert ex_all["loss_masks"].sum() > 0
    assert "subsegment_ids" in ex_all
    assert set(ex_all["subsegment_ids"].tolist()) == {ATTEND_ALL_SUBSEGMENT_ID, 0, 1, 2}
    joined = "".join(tok.encoded)
    assert "chart_csv:" in joined and "chart_code:" in joined and "chart_summary:" in joined

    # Single-branch ("one"): 1 branch selected deterministically per epoch
    ds_one = BranchedImageTextDatasetConfig(
        dataset_path=str(ds_dir),
        image_column="image_path",
        branches_column="branches",
        annotation_sampling="one",
        max_crops=1,
    ).build(FakeTokenizer())
    ex_one = ds_one[0]
    assert ex_one["loss_masks"].sum() < ex_all["loss_masks"].sum()

    # Documents mode respects max_sequence_length via document_token_budget instead of cutting
    # mid-image-block during truncation.
    full_docs = BranchedImageTextDatasetConfig(
        dataset_path=str(ds_dir),
        image_column="image_path",
        branches_column="branches",
        annotation_sampling="documents",
        max_crops=1,
    ).build(FakeTokenizer())[0]
    doc0_len = int((full_docs["document_ids"] == 0).sum())
    budgeted = BranchedImageTextDatasetConfig(
        dataset_path=str(ds_dir),
        image_column="image_path",
        branches_column="branches",
        annotation_sampling="documents",
        max_crops=1,
        max_sequence_length=doc0_len + 5,
    ).build(FakeTokenizer())[0]
    assert len(budgeted["input_ids"]) == doc0_len
    assert "document_ids" not in budgeted


def test_branched_image_text_single_caption_and_keep_rows(tmp_path):
    rows = [
        {"image": {"bytes": _png_bytes(), "path": None}, "caption": "Drop me."},
        {"image": {"bytes": _png_bytes(), "path": None}, "caption": "Keep scientific figure."},
    ]
    ds_dir = tmp_path / "cap_ds"
    datasets.Dataset.from_list(rows).save_to_disk(str(ds_dir))

    keep_path = tmp_path / "keep.json"
    keep_path.write_text(json.dumps({"prepared_rows": 2, "rows": [1]}))

    tok = FakeTokenizer()
    ds = BranchedImageTextDatasetConfig(
        dataset_path=str(ds_dir),
        image_column="image",
        branches_column=None,
        caption_column="caption",
        style="science_caption",
        keep_rows_path=str(keep_path),
        max_crops=1,
    ).build(tok)
    assert len(ds) == 1
    ex = ds[0]
    assert ex["loss_masks"].sum() > 0
    joined = "".join(tok.encoded)
    assert "science_caption:" in joined
    assert "Keep scientific figure." in joined
    assert "Drop me." not in joined

    # Fail-closed when prepared_rows mismatches
    bad_keep = tmp_path / "bad_keep.json"
    bad_keep.write_text(json.dumps({"prepared_rows": 99, "rows": [0]}))
    with pytest.raises(OLMoConfigurationError, match="was built for 99 rows"):
        BranchedImageTextDatasetConfig(
            dataset_path=str(ds_dir),
            branches_column=None,
            caption_column="caption",
            style="science_caption",
            keep_rows_path=str(bad_keep),
        ).build(FakeTokenizer())


def test_branched_image_text_config_validation():
    with pytest.raises(OLMoConfigurationError, match="exactly one"):
        BranchedImageTextDatasetConfig(
            dataset_path="/tmp/x", branches_column="branches", caption_column="caption", style="s"
        ).validate()
    with pytest.raises(OLMoConfigurationError, match="exactly one"):
        BranchedImageTextDatasetConfig(
            dataset_path="/tmp/x", branches_column="branches", caption_column="", style="s"
        ).validate()
    with pytest.raises(OLMoConfigurationError, match="branches_column must be non-empty"):
        BranchedImageTextDatasetConfig(
            dataset_path="/tmp/x", branches_column=" ", caption_column=None
        ).validate()
    with pytest.raises(OLMoConfigurationError, match="style must be non-empty"):
        BranchedImageTextDatasetConfig(
            dataset_path="/tmp/x", branches_column=None, caption_column="caption", style=""
        ).validate()
    for mode in ("documents", "sequence"):
        with pytest.raises(ValueError, match="requires loss_token_weighting='none'"):
            BranchedImageTextDatasetConfig(
                dataset_path="/tmp/x",
                branches_column="branches",
                annotation_sampling=mode,
                loss_token_weighting="root_subsegments",
            ).validate()


def test_branched_image_text_indexed_arrow_and_raw_bytes_white_bg(tmp_path):
    """Prepared Arrow stores with batch_index.json open via IndexedArrow and composite transparent
    PNGs onto white."""
    rows = [
        {"id": "a0", "image": _png_bytes("RGBA", (0, 0, 0, 0)), "text": "Transparent figure."},
        {"id": "a1", "image": _png_bytes("RGB", (0, 0, 0)), "text": "Solid black figure."},
    ]
    ds_dir = tmp_path / "indexed_ds"
    datasets.Dataset.from_list(rows).save_to_disk(str(ds_dir))
    assert write_batch_index(str(ds_dir)) == 2

    tok = FakeTokenizer()
    ds = BranchedImageTextDatasetConfig(
        dataset_path=str(ds_dir),
        branches_column=None,
        caption_column="text",
        style="wiki_ocr",
        max_crops=1,
    ).build(tok)
    assert isinstance(ds._data, IndexedArrow)
    assert len(ds) == 2
    ex_transparent = ds[0]
    ex_black = ds[1]
    assert ex_transparent["images"].mean() > ex_black["images"].mean() + 0.5
    joined = "".join(tok.encoded)
    assert "wiki_ocr:" in joined and "Transparent figure." in joined


def test_fix_sparsetables_html_and_config_option(tmp_path):
    broken = (
        "<table>"
        '<tr><td colspan="2" rowspan="2">Header</td><td>A</td></tr>'
        '<tr><td colspan="2"></td><td>B</td></tr>'
        "<tr><td>1</td><td>2</td><td>3</td></tr>"
        "</table>"
    )
    fixed = fix_sparsetables_html(broken)
    assert fixed == (
        "<table>"
        '<tr><td colspan="2" rowspan="2">Header</td><td>A</td></tr>'
        "<tr><td>B</td></tr>"
        "<tr><td>1</td><td>2</td><td>3</td></tr>"
        "</table>"
    )
    # Valid table without 2-D merged cells is untouched.
    valid = '<table><tr><td rowspan="2">A</td><td>1</td></tr><tr><td>2</td></tr></table>'
    assert fix_sparsetables_html(valid) == valid

    rows = [{"image": {"bytes": _png_bytes(), "path": None}, "text": broken}]
    ds_dir = tmp_path / "st_ds"
    datasets.Dataset.from_list(rows).save_to_disk(str(ds_dir))
    ds = BranchedImageTextDatasetConfig(
        dataset_path=str(ds_dir),
        caption_column="text",
        style="sparse_table_html",
        fix_sparsetables_merged_cells=True,
        max_crops=1,
    ).build(FakeTokenizer())
    assert ds._extract_turns(ds._data[0]) == [("sparse_table_html:", fixed)]


def test_drop_derived_chart_csv_summary_drops_csv_only_on_histograms_and_pure_kde(tmp_path):
    assert is_derived_mark_chart_code("g.map(sns.kdeplot, 'x')")
    assert is_derived_mark_chart_code("ax.hist(values, bins=20)")
    assert is_derived_mark_chart_code("sns.histplot(data=df, x='val')")
    # Swarm, violin, box, errorbar, heatmap, and KDE with overlaid points keep chart_csv.
    assert not is_derived_mark_chart_code("sns.swarmplot(data=df, x='a', y='b')")
    assert not is_derived_mark_chart_code("fig = px.violin(df, y='val')")
    assert not is_derived_mark_chart_code("sns.kdeplot(data=df, x='x')\nsns.rugplot(data=df, x='x')")
    assert not is_derived_mark_chart_code("ax.bar(labels, counts)")
    assert not is_derived_mark_chart_code("sns.lineplot(data=df, x='year', y='sales')")

    rows = [
        {
            "id": "kde0",
            "image": {"bytes": _png_bytes(), "path": None},
            "branches": [
                {"style": "chart_csv", "text": "x\n1\n2"},
                {"style": "chart_code", "text": "import seaborn as sns\nsns.kdeplot(data=df, x='x')"},
                {"style": "chart_summary", "text": "A KDE plot."},
            ],
        },
        {
            "id": "bar0",
            "image": {"bytes": _png_bytes(), "path": None},
            "branches": [
                {"style": "chart_csv", "text": "k,v\na,1"},
                {"style": "chart_code", "text": "import matplotlib.pyplot as plt\nplt.bar(['a'], [1])"},
                {"style": "chart_summary", "text": "A bar chart."},
            ],
        },
    ]
    ds_dir = tmp_path / "cn_ds"
    datasets.Dataset.from_list(rows).save_to_disk(str(ds_dir))
    ds = BranchedImageTextDatasetConfig(
        dataset_path=str(ds_dir),
        branches_column="branches",
        drop_derived_chart_csv_summary=True,
        max_crops=1,
    ).build(FakeTokenizer())
    assert [p for p, _ in ds._extract_turns(ds._data[0])] == ["chart_code:", "chart_summary:"]
    assert [p for p, _ in ds._extract_turns(ds._data[1])] == [
        "chart_csv:",
        "chart_code:",
        "chart_summary:",
    ]
