"""Multi-image processing / formatting tests (mm_olmo MultiImagePreprocessor parity)."""

from __future__ import annotations

import os

import numpy as np
import pytest
from PIL import Image

from olmo_core.data.multimodal.grounding import (
    format_multi_image_points_tag,
    multi_image_pointing_answer,
)
from olmo_core.data.multimodal.message_sequence import encode_sft_example
from olmo_core.data.multimodal.sft_formatter import SftFormatter


@pytest.fixture(scope="module")
def tokenizer():
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained("allenai/Molmo2-4B", trust_remote_code=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"tokenizer unavailable: {e}")


def _img(w=64, h=48, color=(255, 0, 0)):
    return Image.new("RGB", (w, h), color)


# ---------------------------------------------------------------------------
# Point serialization
# ---------------------------------------------------------------------------


def test_multi_image_points_tag_continuing_indices_and_sep():
    tag = format_multi_image_points_tag([(1, [(0.5, 0.5), (0.1, 0.2)]), (3, [(0.9, 0.9)])], "cat")
    # Per-image points sorted by (x, y); point ids continue across images; image
    # groups joined by ";" (html-v2); image indices are 1-based display indices.
    assert tag == '<points coords="1 1 100 200 2 500 500;3 3 900 900">cat</points>'


def test_multi_image_pointing_answer_modes():
    pts = [(1, [(0.5, 0.5)]), (2, [(0.25, 0.75)])]
    tag = format_multi_image_points_tag(pts, "dog")
    assert multi_image_pointing_answer(pts, "dog", "multi_image_pointing") == tag
    assert (
        multi_image_pointing_answer(pts, "dog", "multi_image_point_then_count")
        == f"Counting the {tag} shows a total of 2."
    )
    assert multi_image_pointing_answer([], "dog", "multi_image_pointing") == "There are none."


# ---------------------------------------------------------------------------
# Formatter branch
# ---------------------------------------------------------------------------


def _multi_points_example():
    return {
        "style": "multi_image_pointing",
        "labels": ["Dog", "Dog"],
        "normalized_labels": ["dog", "dog"],
        "points": [[{"x": 50.0, "y": 50.0}], [{"x": 25.0, "y": 75.0}]],
        "point_scale": 100,
        "clip_points": True,
    }


def test_formatter_multi_image_pointing_produces_question_and_points():
    fmt = SftFormatter(seed=0)
    ex = _multi_points_example()
    turns = fmt.format_turns(ex, is_training=True, rng=np.random.RandomState(0))
    assert len(turns) == 1
    q, a = turns[0]
    assert "dog" in q.lower()
    assert a == "There are none." or "<points coords=" in a


def test_formatter_multi_image_pointing_no_label_match():
    fmt = SftFormatter(seed=0)
    ex = _multi_points_example()
    ex["points"] = [[], []]
    q, a = fmt.format_turns(ex, is_training=True, rng=np.random.RandomState(0))[0]
    assert a == "There are none."


def test_formatter_multi_image_pointing_deterministic():
    fmt = SftFormatter(seed=0)
    t1 = fmt.format_turns(_multi_points_example(), rng=np.random.RandomState(7))
    t2 = fmt.format_turns(_multi_points_example(), rng=np.random.RandomState(7))
    assert t1 == t2


# ---------------------------------------------------------------------------
# Multi-image encoding
# ---------------------------------------------------------------------------


def test_encode_two_images_prefixes_and_offsets(tokenizer):
    from olmo_core.nn.vision.molmo2_tokens import IM_PATCH_ID

    seq = encode_sft_example(
        tokenizer,
        [_img(64, 48), _img(96, 64, color=(0, 255, 0))],
        [("What differs?", "The color.")],
        max_crops=4,
    )
    text = tokenizer.decode(seq["input_ids"])
    assert "Image 1" in text and "Image 2" in text
    # Every pooled row indexes into the concatenated crop-patch axis.
    total_patches = seq["images"].shape[0] * seq["images"].shape[1]
    valid = seq["pooled_patches_idx"][seq["pooled_patches_idx"] >= 0]
    assert valid.max() < total_patches
    # One <im_patch> token per pooled row (the MultimodalLM splice invariant).
    n_pool_tokens = int((seq["input_ids"] == IM_PATCH_ID).sum())
    assert n_pool_tokens == seq["pooled_patches_idx"].shape[0]


def test_encode_single_image_has_no_image_prefix(tokenizer):
    seq = encode_sft_example(tokenizer, _img(), [("Describe.", "A red square.")], max_crops=4)
    text = tokenizer.decode(seq["input_ids"])
    assert "Image 1" not in text


def test_encode_single_image_unchanged_by_multi_support(tokenizer):
    """List-of-one and bare image must produce identical sequences."""
    a = encode_sft_example(tokenizer, _img(), [("Q?", "A.")], max_crops=4)
    b = encode_sft_example(tokenizer, [_img()], [("Q?", "A.")], max_crops=4)
    assert np.array_equal(a["input_ids"], b["input_ids"])
    assert np.array_equal(a["pooled_patches_idx"], b["pooled_patches_idx"])
    assert np.array_equal(a["images"], b["images"])


def test_encode_truncates_to_max_images(tokenizer):
    seq = encode_sft_example(
        tokenizer,
        [_img() for _ in range(4)],
        [("Q?", "A.")],
        max_crops=2,
        max_images=2,
    )
    text = tokenizer.decode(seq["input_ids"])
    assert "Image 2" in text and "Image 3" not in text


# ---------------------------------------------------------------------------
# Dataset smoke tests (weka data; skipped when unavailable)
# ---------------------------------------------------------------------------

_WEKA = "/weka/oe-training-default/mm-olmo/torch_datasets"


def _weka_or_skip(path: str):
    if not os.path.exists(path):
        pytest.skip(f"{path} not available")


@pytest.mark.parametrize("subset", ["nlvr2", "spot-the-diff"])
def test_mantis_dataset_smoke(tokenizer, subset):
    _weka_or_skip(f"{_WEKA}/academic_datasets/mantis-instruct/{subset}")
    from olmo_core.data.multimodal.multi_image_datasets import (
        MantisInstructDatasetConfig,
    )

    ds = MantisInstructDatasetConfig(subset=subset).build(tokenizer)
    assert len(ds) > 0
    seq = ds[0]
    assert seq["images"].shape[0] > 0
    assert (seq["loss_masks"] > 0).any()


def test_cosyn_multidoc_dataset_smoke(tokenizer):
    _weka_or_skip(f"{_WEKA}/pixmo_datasets/pixmo_docs_multi/chart_metadata_v3.json")
    from olmo_core.data.multimodal.multi_image_datasets import (
        CoSynMultiDocDatasetConfig,
    )

    ds = CoSynMultiDocDatasetConfig(doc_type="chart").build(tokenizer)
    assert len(ds) > 0
    seq = ds[0]
    assert (seq["loss_masks"] > 0).any()


def test_correction_qa_dataset_smoke(tokenizer):
    _weka_or_skip(f"{_WEKA}/pixmo_datasets/correction-qa/train-records.json")
    from olmo_core.data.multimodal.multi_image_datasets import CorrectionQaDatasetConfig

    ds = CorrectionQaDatasetConfig().build(tokenizer)
    assert len(ds) > 0
    seq = ds[0]
    text = tokenizer.decode(seq["input_ids"])
    assert "Image 1" in text  # multi_image_only guarantees >= 2 images
    assert (seq["loss_masks"] > 0).any()


def test_pixmo_multi_points_dataset_smoke(tokenizer):
    _weka_or_skip(f"{_WEKA}/pixmo_datasets/pixmo-multi-points")
    from olmo_core.data.multimodal.multi_image_datasets import (
        PixMoMultiPointsDatasetConfig,
    )

    ds = PixMoMultiPointsDatasetConfig(message_weight=0.2).build(tokenizer)
    assert len(ds) > 0
    seq = ds[1]
    assert (seq["loss_masks"] >= 0).all()


# ---------------------------------------------------------------------------
# Stage-1 multi-image pointing prefix + MultiPoints v2
# ---------------------------------------------------------------------------


def test_formatter_multi_image_pointing_stage1_prefix():
    fmt_s2 = SftFormatter(
        seed=0, prompt_templates="uber_model_v2", system_prompt="demo_or_style_v2"
    )
    fmt_s1 = SftFormatter(seed=0, prompt_templates="none", system_prompt="style_and_length_v2")
    q_s2, _ = fmt_s2.format_turns(_multi_points_example(), rng=np.random.RandomState(0))[0]
    q_s1, _ = fmt_s1.format_turns(_multi_points_example(), rng=np.random.RandomState(0))[0]
    assert not q_s2.startswith("multi_image_pointing:")
    assert q_s1.startswith("multi_image_pointing: ")


def test_pixmo_multi_points_v2_audit_and_heldout_filter(tmp_path):
    import json

    import datasets

    from olmo_core.data.multimodal.multi_image_datasets import (
        PixMoMultiPointsDatasetConfig,
    )
    from olmo_core.exceptions import OLMoConfigurationError

    from ._helpers import FakeTokenizer

    imgs = []
    for k in range(4):
        p = tmp_path / f"pt_{k}.png"
        _img(48, 32, color=(k * 50, 40, 200)).save(p)
        imgs.append(str(p))

    rows = [
        {
            "images": [imgs[0], imgs[1]],
            "image_urls": ["http://example.com/0", "http://example.com/1"],
            "labels": ["Dot", "Dot"],
            "normalized_labels": ["dot", "dot"],
            "points": [[{"x": 50.0, "y": 50.0, "depth": 1.0}], []],
            "all_audit_ok": True,
        },
        {
            "images": [imgs[0], imgs[1]],
            "image_urls": ["http://example.com/0", "http://example.com/1"],
            "labels": ["Dot", "Dot"],
            "normalized_labels": ["dot", "dot"],
            "points": [[{"x": 50.0, "y": 50.0, "depth": 1.0}], []],
            "all_audit_ok": False,
        },
        {
            "images": [imgs[0], imgs[2]],
            "image_urls": ["http://example.com/0", "http://example.com/heldout"],
            "labels": ["Dot", "Dot"],
            "normalized_labels": ["dot", "dot"],
            "points": [[{"x": 50.0, "y": 50.0, "depth": 1.0}], []],
            "all_audit_ok": True,
        },
        {
            "images": [imgs[0], imgs[3]],
            "image_urls": ["http://example.com/0", "http://example.com/jsonl_heldout"],
            "labels": ["Dot", "Dot"],
            "normalized_labels": ["dot", "dot"],
            "points": [[{"x": 50.0, "y": 50.0, "depth": 1.0}], []],
            "all_audit_ok": True,
        },
    ]
    ds_dir = tmp_path / "mp_v2"
    datasets.Dataset.from_list(rows).save_to_disk(str(ds_dir))
    ho_dir = tmp_path / "ho"
    datasets.Dataset.from_list([{"image_url": "http://example.com/heldout"}]).save_to_disk(
        str(ho_dir)
    )
    ho_jsonl = tmp_path / "ho.jsonl"
    ho_jsonl.write_text(json.dumps({"image_url": "http://example.com/jsonl_heldout"}) + "\n")

    ds = PixMoMultiPointsDatasetConfig(
        dataset_path=str(ds_dir),
        filter_audit=True,
        heldout_paths=(str(ho_dir),),
        heldout_jsonl_paths=(str(ho_jsonl),),
        max_crops=1,
        message_format="document",
        prompt_templates="none",
        system_prompt="style_and_length_v2",
    ).build(FakeTokenizer())
    assert len(ds) == 1
    assert ds.n_heldout_dropped == 2
    ex = ds[0]
    assert ex["loss_masks"].sum() > 0

    # Fail closed if filter_audit=True on a dataset lacking all_audit_ok.
    unaudited_dir = tmp_path / "mp_v1"
    datasets.Dataset.from_list(
        [{k: v for k, v in rows[0].items() if k != "all_audit_ok"}]
    ).save_to_disk(str(unaudited_dir))
    with pytest.raises(OLMoConfigurationError, match="all_audit_ok"):
        PixMoMultiPointsDatasetConfig(dataset_path=str(unaudited_dir), filter_audit=True).build(
            FakeTokenizer()
        )


def test_pixmo_multi_points_max_images_slices_annotations_before_formatting(tmp_path):
    import datasets

    from olmo_core.data.multimodal.multi_image_datasets import (
        PixMoMultiPointsDatasetConfig,
    )
    from olmo_core.exceptions import OLMoConfigurationError

    from ._helpers import FakeTokenizer

    imgs = []
    for k in range(3):
        p = tmp_path / f"img_{k}.png"
        _img(48, 32, color=(k * 70, 40, 200)).save(p)
        imgs.append(str(p))

    ds_dir = tmp_path / "mp_three"
    datasets.Dataset.from_list(
        [
            {
                "images": imgs,
                "labels": ["Dot", "Dot", "Dot"],
                "normalized_labels": ["dot", "dot", "dot"],
                "points": [
                    [{"x": 10.0, "y": 10.0}],
                    [{"x": 20.0, "y": 20.0}],
                    [{"x": 80.0, "y": 80.0}],
                ],
            }
        ]
    ).save_to_disk(str(ds_dir))

    ds = PixMoMultiPointsDatasetConfig(
        dataset_path=str(ds_dir),
        styles=("multi_image_pointing",),
        max_images=2,
        max_crops=1,
        message_format="document",
        prompt_templates="none",
        system_prompt="style_and_length_v2",
    ).build(FakeTokenizer())
    for epoch in range(6):
        rng = np.random.RandomState(epoch)
        formatted = ds._format_row(0, rng)
        assert len(formatted["image"]) == 2
        assert len(formatted["points"]) == 2
        turns = ds._formatter.format_branches(formatted, index=0, rng=rng)
        answer = turns[0][0][1]
        assert "800 800" not in answer
        assert ";3 " not in answer
    assert ds[0]["loss_masks"].sum() > 0

    for bad in (dict(max_images=0), dict(styles=())):
        with pytest.raises(OLMoConfigurationError):
            PixMoMultiPointsDatasetConfig(dataset_path=str(ds_dir), **bad).validate()


def test_pixmo_multi_points_heldout_structs_and_fail_closed(tmp_path):
    """Held-out filtering extracts paths from HF Image structs and fails closed when a configured
    held-out source yields no usable identifiers."""
    import json

    import datasets

    from olmo_core.data.multimodal.multi_image_datasets import (
        PixMoMultiPointsDatasetConfig,
    )
    from olmo_core.exceptions import OLMoConfigurationError

    from ._helpers import FakeTokenizer

    imgs = []
    for k in range(3):
        p = tmp_path / f"sha_{k}.png"
        _img(48, 32, color=(k * 70, 40, 200)).save(p)
        imgs.append(str(p))

    ds_dir = tmp_path / "mp_struct"
    datasets.Dataset.from_list(
        [
            {
                "images": [imgs[0], imgs[1]],
                "labels": ["Dot", "Dot"],
                "normalized_labels": ["dot", "dot"],
                "points": [[{"x": 50.0, "y": 50.0}], []],
            },
            {
                "images": [imgs[0], imgs[2]],
                "labels": ["Dot", "Dot"],
                "normalized_labels": ["dot", "dot"],
                "points": [[{"x": 50.0, "y": 50.0}], []],
            },
        ]
    ).save_to_disk(str(ds_dir))

    # HF Image struct (`{"bytes", "path"}`) and list-of-struct held-out dirs match by basename.
    ho_struct = tmp_path / "ho_struct"
    datasets.Dataset.from_dict(
        {"image": [{"bytes": b"fake", "path": f"/elsewhere/{os.path.basename(imgs[1])}"}]}
    ).save_to_disk(str(ho_struct))
    ds = PixMoMultiPointsDatasetConfig(
        dataset_path=str(ds_dir),
        heldout_paths=(str(ho_struct),),
        max_crops=1,
        message_format="document",
    ).build(FakeTokenizer())
    assert len(ds) == 1
    assert ds.n_heldout_dropped == 1

    ho_list_struct = tmp_path / "ho_list_struct"
    datasets.Dataset.from_dict(
        {"images": [[{"bytes": b"fake", "path": f"/other/{os.path.basename(imgs[2])}"}]]}
    ).save_to_disk(str(ho_list_struct))
    ds2 = PixMoMultiPointsDatasetConfig(
        dataset_path=str(ds_dir),
        heldout_paths=(str(ho_list_struct),),
        max_crops=1,
        message_format="document",
    ).build(FakeTokenizer())
    assert len(ds2) == 1
    assert ds2.n_heldout_dropped == 1

    # Fail closed on bytes-only image structs (`path=None`) with no other identifier column.
    ho_bytes_only = tmp_path / "ho_bytes_only"
    datasets.Dataset.from_dict({"image": [{"bytes": b"fake", "path": None}]}).save_to_disk(
        str(ho_bytes_only)
    )
    with pytest.raises(OLMoConfigurationError, match="no usable image identifiers"):
        PixMoMultiPointsDatasetConfig(
            dataset_path=str(ds_dir), heldout_paths=(str(ho_bytes_only),)
        ).build(FakeTokenizer())

    # Fail closed on a held-out dir with no recognized identifier column.
    ho_no_cols = tmp_path / "ho_no_cols"
    datasets.Dataset.from_dict({"caption": ["hello"]}).save_to_disk(str(ho_no_cols))
    with pytest.raises(OLMoConfigurationError, match="no recognized image identifier column"):
        PixMoMultiPointsDatasetConfig(
            dataset_path=str(ds_dir), heldout_paths=(str(ho_no_cols),)
        ).build(FakeTokenizer())

    # Fail closed on a train-only DatasetDict passed in heldout_paths.
    ho_train_only = tmp_path / "ho_train_only"
    datasets.DatasetDict(
        {"train": datasets.Dataset.from_dict({"image_url": ["http://example.com/x"]})}
    ).save_to_disk(str(ho_train_only))
    with pytest.raises(OLMoConfigurationError, match="no non-train split"):
        PixMoMultiPointsDatasetConfig(
            dataset_path=str(ds_dir), heldout_paths=(str(ho_train_only),)
        ).build(FakeTokenizer())

    # Fail closed on a JSONL manifest with no usable identifiers.
    ho_bad_jsonl = tmp_path / "ho_bad.jsonl"
    ho_bad_jsonl.write_text(json.dumps({"caption": "no id here"}) + "\n")
    with pytest.raises(OLMoConfigurationError, match="no usable image identifiers"):
        PixMoMultiPointsDatasetConfig(
            dataset_path=str(ds_dir), heldout_jsonl_paths=(str(ho_bad_jsonl),)
        ).build(FakeTokenizer())

    # Fail closed when held-out URLs are collected but the training dataset lacks 'image_urls'.
    ho_url_jsonl = tmp_path / "ho_url.jsonl"
    ho_url_jsonl.write_text(json.dumps({"image_url": "http://example.com/heldout"}) + "\n")
    with pytest.raises(OLMoConfigurationError, match="no 'image_urls' column"):
        PixMoMultiPointsDatasetConfig(
            dataset_path=str(ds_dir), heldout_jsonl_paths=(str(ho_url_jsonl),)
        ).build(FakeTokenizer())

    ho_url_dir = tmp_path / "ho_url_dir"
    datasets.Dataset.from_dict({"image_url": ["http://example.com/heldout"]}).save_to_disk(
        str(ho_url_dir)
    )
    with pytest.raises(OLMoConfigurationError, match="no 'image_urls' column"):
        PixMoMultiPointsDatasetConfig(
            dataset_path=str(ds_dir), heldout_paths=(str(ho_url_dir),)
        ).build(FakeTokenizer())

    # Fail closed when held-out image hashes/paths are collected but the training dataset lacks 'images'.
    ds_no_images = tmp_path / "mp_no_images"
    datasets.Dataset.from_dict({"image_urls": [["http://example.com/a"]]}).save_to_disk(
        str(ds_no_images)
    )
    with pytest.raises(OLMoConfigurationError, match="no 'images' column"):
        PixMoMultiPointsDatasetConfig(
            dataset_path=str(ds_no_images), heldout_paths=(str(ho_struct),)
        ).build(FakeTokenizer())
