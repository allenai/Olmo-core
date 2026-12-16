"""CPU tests for the affordance pointing source (mm_olmo ``AffordancePointTrainConfig`` port) and
the PixMo multi-points v2 build (mm_olmo ``PixMoMultiPointV2Config``): rendering in Molmo2 text
points, the filters, and determinism per (seed, index, epoch)."""

from __future__ import annotations

import io
import os
import re

import numpy as np
import pytest
from PIL import Image

from olmo_core.data.multimodal.affordance import (
    AFFORDANCE_DATA_ROOT,
    HOVA_EGO4D_TEST_NEAR_DUPS,
    REASONAFF_EVAL_NEAR_DUPS,
    AffordancePointsDatasetConfig,
    bare_phrase,
)
from olmo_core.data.multimodal.grounding import (
    MULTI_IMAGE_LABEL_POINTING_PROMPTS,
    POINTING_PROMPTS,
)
from olmo_core.data.multimodal.multi_image_datasets import (
    PIXMO_MULTI_POINTS_V2_PATH,
    PixMoMultiPointsDatasetConfig,
    format_multi_points_v2,
)
from olmo_core.exceptions import OLMoConfigurationError

OLMO35_TOKENIZER_DIR = (
    "/weka/oe-training-default/jasonr/mmsft-eval/tokenizers/dolma2-tokenizer-olmo35-8b97170"
)


@pytest.fixture(scope="module")
def tokenizer():
    pytest.importorskip("transformers")
    if not os.path.isdir(OLMO35_TOKENIZER_DIR):
        pytest.skip("olmo35 tokenizer not on this machine")
    from olmo_core.data.multimodal.olmo35_layout import load_olmo35_sft_tokenizer

    return load_olmo35_sft_tokenizer(OLMO35_TOKENIZER_DIR)[0]


def _png(color, size=(40, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Affordance
# ---------------------------------------------------------------------------


def _hova_rows():
    base = dict(img_width=200, img_height=100, is_negative=False, label_noun="Mug")
    return [
        dict(
            base,
            id="a",
            problem="Point to the handle of the mug.",
            points=[[50.0, 25.0], [150.0, 75.0]],
            split="train",
            image_id="3doi/a.jpg",
        ),
        dict(
            base,
            id="b",
            problem="Where would you hold this?",
            points=[[20.0, 10.0]],
            split="train",
            image_id="3doi/b.jpg",
        ),
        # held-out split
        dict(base, id="c", problem="q", points=[[1.0, 1.0]], split="val", image_id="3doi/c.jpg"),
        # negative
        dict(
            base,
            id="d",
            problem="Point to the lid.",
            points=[],
            split="train",
            is_negative=True,
            image_id="3doi/d.jpg",
        ),
        # eval near-duplicate
        dict(
            base,
            id="e",
            problem="q",
            points=[[1.0, 1.0]],
            split="train",
            image_id=f"ego4d/{HOVA_EGO4D_TEST_NEAR_DUPS[0]}",
        ),
        dict(
            base,
            id="f",
            problem="Show me the spout.",
            points=[[100.0, 50.0]],
            split="train",
            image_id="3doi/f.jpg",
        ),
    ]


def _write_parquet(path, rows, colors):
    import pyarrow as pa
    import pyarrow.parquet as pq

    for row, color in zip(rows, colors):
        row["image"] = {"bytes": _png(color), "path": None}
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=2)


def _hova_cfg(tmp_path, **kw):
    root = tmp_path / "aff"
    (root / "hova/out").mkdir(parents=True)
    rows = _hova_rows()
    colors = [(10 * i, 0, 0) for i in range(len(rows))]
    _write_parquet(root / "hova/out/release.parquet", rows, colors)
    return AffordancePointsDatasetConfig(subset="hova", data_root=str(root), **kw)


def test_affordance_filters_split_negatives_and_eval_near_dups(tmp_path):
    ds = _hova_cfg(tmp_path).build(None)
    assert [ds._meta["id"][r] for r in ds._rows] == ["a", "b", "f"]
    kept_all = _hova_cfg(tmp_path / "x", exclude_eval_near_duplicates=False, drop_negatives=False)
    ds = kept_all.build(None)
    assert [ds._meta["id"][r] for r in ds._rows] == ["a", "b", "d", "e", "f"]


def test_affordance_answer_is_molmo2_text_points(tmp_path):
    ds = _hova_cfg(tmp_path).build(None)
    q, a = ds.format_row(0, np.random.RandomState(0))
    assert q == "Point to the handle of the mug."
    # pixels / (w, h) on the 0-1000 grid, sorted by x; label = the lowercased object
    assert a == '<points coords="1 1 250 250 2 750 750">mug</points>'
    ds_q = _hova_cfg(tmp_path / "q", answer_label="question").build(None)
    assert ds_q.format_row(1, np.random.RandomState(0))[1] == (
        '<points coords="1 1 100 100">Where would you hold this?</points>'
    )


def test_affordance_negatives_answer_there_are_none(tmp_path):
    ds = _hova_cfg(tmp_path, drop_negatives=False).build(None)
    i = [ds._meta["id"][r] for r in ds._rows].index("d")
    assert ds.format_row(i, np.random.RandomState(0))[1] == "There are none."


def test_affordance_reads_the_right_image_across_row_groups(tmp_path):
    ds = _hova_cfg(tmp_path).build(None)
    # kept rows a, b, f are parquet rows 0, 1, 5 (row groups 0, 0, 2)
    assert [ds.load_image(i).getpixel((0, 0)) for i in range(3)] == [
        (0, 0, 0),
        (10, 0, 0),
        (50, 0, 0),
    ]


def test_bare_phrase():
    assert bare_phrase("Point to the handle of the mug.") == "the handle of the mug"
    assert bare_phrase("Locate the lid") == "the lid"
    assert bare_phrase("Where would you hold this?") == "Where would you hold this?"
    assert bare_phrase("Point to a lid.") == "Point to a lid."


def test_affordance_bare_prompt_rate(tmp_path):
    ds = _hova_cfg(tmp_path, bare_prompt_rate=1.0).build(None)
    assert ds.format_row(0, np.random.RandomState(0))[0] == "the handle of the mug"
    assert ds.format_row(1, np.random.RandomState(0))[0] == "Where would you hold this?"


def test_affordance_reasonaff_label_and_filter(tmp_path):
    root = tmp_path / "aff"
    (root / "reasonaff/out").mkdir(parents=True)
    base = dict(
        img_width=840,
        img_height=840,
        is_negative=False,
        split="train",
        points=[[420.0, 210.0]],
        object_class="Bucket",
        part_name="handle",
    )
    rows = [
        dict(base, id="1__T0", problem="Point to the handle.", group_id="g1"),
        dict(base, id="2__T0", problem="q", group_id=REASONAFF_EVAL_NEAR_DUPS[0]),
        dict(base, id="3__T0", problem="q", group_id="g3", part_name=""),
    ]
    _write_parquet(root / "reasonaff/out/release.parquet", rows, [(0, 0, 0)] * 3)
    ds = AffordancePointsDatasetConfig(subset="reasonaff", data_root=str(root)).build(None)
    assert len(ds) == 2
    assert ds.format_row(0, np.random.RandomState(0))[1] == (
        '<points coords="1 1 500 250">bucket handle</points>'
    )
    assert ds.format_row(1, np.random.RandomState(0))[1].endswith(">bucket</points>")


@pytest.mark.parametrize(
    "kw",
    [
        dict(subset="nope"),
        dict(split="test"),
        dict(bare_prompt_rate=1.5),
        dict(answer_label="part"),
        dict(message_format="bad"),
    ],
)
def test_affordance_config_validation(kw):
    with pytest.raises((OLMoConfigurationError, ValueError)):
        AffordancePointsDatasetConfig(**kw).validate()


def test_affordance_build_is_deterministic_per_seed_index_epoch(tmp_path, tokenizer):
    ds = _hova_cfg(tmp_path, message_format="olmo35", bare_prompt_rate=0.5).build(tokenizer)
    a, b = ds.get(0, epoch=0), ds.get(0, epoch=0)
    assert np.array_equal(a["input_ids"], b["input_ids"])
    text = tokenizer.decode(a["input_ids"])
    assert '<points coords="1 1 250 250 2 750 750">mug</points>' in text
    # the bare-prompt coin is redrawn per epoch
    questions = {
        tokenizer.decode(ds.get(0, epoch=e)["input_ids"]).count("Point to") for e in range(8)
    }
    assert questions == {0, 1}


# ---------------------------------------------------------------------------
# PixMo multi-points v2
# ---------------------------------------------------------------------------


def _group(labels, normalized, points):
    return dict(
        images=[f"/x/img{i}" for i in range(len(labels))],
        labels=labels,
        normalized_labels=normalized,
        points=[[dict(x=x, y=y, depth=1.0) for x, y in pts] for pts in points],
    )


def test_multi_points_v2_points_only_images_with_the_label():
    row = _group(
        ["Dog", "Cat", "dogs"],
        ["dog", "cat", "dog"],
        [[(50.0, 50.0), (10.0, 20.0)], [(5.0, 5.0)], [(90.0, 90.0)]],
    )
    seen = set()
    for seed in range(64):
        q, a, style = format_multi_points_v2(
            row, ("multi_image_pointing",), np.random.RandomState(seed)
        )
        m = re.fullmatch(r'<points coords="([^"]+)">(.+)</points>', a)
        assert m, a
        label = m.group(2)
        seen.add(label)
        if label in ("dog", "Dog", "dogs"):
            # images 1 and 3; point ids continue across images; per-image (x, y) sort
            assert m.group(1) == "1 1 100 200 2 500 500;3 3 900 900"
        else:
            assert label in ("cat", "Cat") and m.group(1) == "2 1 050 050"
        assert label in q
    # the normalized label or one of its raw spellings
    assert seen == {"dog", "Dog", "dogs", "cat", "Cat"}


def test_multi_points_v2_question_pool_and_count_style():
    row = _group(["Dog", "Dog"], ["dog", "dog"], [[(50.0, 50.0)], [(25.0, 75.0)]])
    templates = set()
    for seed in range(200):
        q, a, style = format_multi_points_v2(
            row, ("multi_image_point_then_count",), np.random.RandomState(seed)
        )
        assert a.startswith("Counting the <points") and a.endswith("shows a total of 2.")
        templates.add(q.replace("Dog", "dog"))
    pool = {t.format(label="dog") for t in POINTING_PROMPTS + MULTI_IMAGE_LABEL_POINTING_PROMPTS}
    assert templates <= pool
    assert templates & {t.format(label="dog") for t in MULTI_IMAGE_LABEL_POINTING_PROMPTS}


def test_multi_points_v2_no_points_says_none():
    row = _group(["Sky", "Sky"], ["Sky", "Sky"], [[], []])
    _, a, _ = format_multi_points_v2(row, ("multi_image_pointing",), np.random.RandomState(0))
    assert a == "There are none."


def _v2_dataset(tmp_path, groups):
    from datasets import Dataset, DatasetDict

    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for g_idx, g in enumerate(groups):
        paths = []
        for i in range(len(g["labels"])):
            p = img_dir / f"g{g_idx}_{i}"
            Image.new("RGB", (32, 24), (g_idx * 20, i * 40, 0)).save(p, format="PNG")
            paths.append(f"/somewhere/else/pixmo_images/g{g_idx}_{i}")
        g["images"] = paths
    path = tmp_path / "mp2"
    DatasetDict(train=Dataset.from_list(groups)).save_to_disk(str(path))
    return str(path), str(img_dir)


def test_multi_points_v2_dataset_filters_and_remaps(tmp_path):
    groups = [
        _group(["a"] * 2, ["a"] * 2, [[(1.0, 1.0)], []]),
        _group(["a"] * 3, ["a"] * 3, [[(1.0, 1.0)], [], []]),
        _group(["a"] * 6, ["a"] * 6, [[(1.0, 1.0)]] + [[]] * 5),
    ]
    path, img_dir = _v2_dataset(tmp_path, groups)
    cfg = PixMoMultiPointsDatasetConfig(
        version="v2", dataset_path=path, image_dir=img_dir, min_images=3
    )
    ds = cfg.build(None)
    assert ds._rows == [1]  # 2 images < min_images, 6 > max_images
    paths, _, _ = ds.format_row(0, np.random.RandomState(0))
    assert paths == [os.path.join(img_dir, f"g1_{i}") for i in range(3)]


def test_multi_points_v2_config_validation():
    with pytest.raises(OLMoConfigurationError):
        PixMoMultiPointsDatasetConfig(version="v1", dataset_path="/x").validate()
    with pytest.raises(OLMoConfigurationError):
        PixMoMultiPointsDatasetConfig(version="v3").validate()  # type: ignore[arg-type]
    with pytest.raises(OLMoConfigurationError):
        PixMoMultiPointsDatasetConfig(version="v2", min_images=6).validate()
    with pytest.raises(OLMoConfigurationError):
        PixMoMultiPointsDatasetConfig(version="v2", styles=("multi_image_counting",)).validate()


def test_multi_points_v2_build_is_deterministic_per_seed_index_epoch(tmp_path, tokenizer):
    groups = [_group(["Dog", "Cat"], ["dog", "cat"], [[(50.0, 50.0)], [(25.0, 75.0)]])]
    path, img_dir = _v2_dataset(tmp_path, groups)
    cfg = PixMoMultiPointsDatasetConfig(
        version="v2",
        dataset_path=path,
        image_dir=img_dir,
        message_format="olmo35",
        max_crops=1,
        message_weight=0.2,
    )
    ds = cfg.build(tokenizer)
    a, b = ds.get(0, epoch=0), ds.get(0, epoch=0)
    assert np.array_equal(a["input_ids"], b["input_ids"])
    text = tokenizer.decode(a["input_ids"])
    assert "Image 1" in text and "Image 2" in text
    texts = {tokenizer.decode(ds.get(0, epoch=e)["input_ids"]) for e in range(8)}
    assert len(texts) > 1  # the label / template is redrawn per epoch


# ---------------------------------------------------------------------------
# Real data (skipped off weka)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not os.path.isdir(AFFORDANCE_DATA_ROOT), reason="affordance data not mounted")
@pytest.mark.parametrize("subset,expected", [("hova", 169_529), ("reasonaff", 3_651)])
def test_affordance_real_row_counts(subset, expected):
    ds = AffordancePointsDatasetConfig(subset=subset).build(None)
    assert len(ds) == expected
    q, a = ds.format_row(0, np.random.RandomState(0))
    assert q and a.startswith('<points coords="1 1 ')


@pytest.mark.skipif(not os.path.isdir(PIXMO_MULTI_POINTS_V2_PATH), reason="mm-olmo not mounted")
def test_multi_points_v2_real_row_count():
    ds = PixMoMultiPointsDatasetConfig(version="v2").build(None)
    assert len(ds) == 232_836
