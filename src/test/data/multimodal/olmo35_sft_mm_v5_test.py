"""Tests for Olmo 3.5 Small (v8) multimodal SFT stage-2 v5 mixture."""

import os

import pytest

from olmo_core.data.multimodal.finevision import FineVisionDatasetConfig
from olmo_core.data.multimodal.mixtures import olmo35_sft_mm_v4 as v4
from olmo_core.data.multimodal.mixtures import olmo35_sft_mm_v5 as v5


def test_v5_token_shares_sum_to_100():
    assert len(v5.SOURCES) == 85
    assert len(v5.NEW_SOURCES) == 17
    assert sum(v5.TOKEN_SHARES.values()) == pytest.approx(100.0, abs=1e-9)
    assert all(share > 0 for share in v5.TOKEN_SHARES.values())
    assert sum(v5.V5_CORE_DELTAS.values()) == pytest.approx(0.0, abs=1e-9)
    assert sum(v5.V5_NEW_SHARES.values()) == pytest.approx(27.0, abs=1e-9)


def test_v5_every_source_has_group_and_measurements():
    assert set(v5.GROUPS) == set(v5.SOURCES)
    assert v5.missing_mean_tokens() == ()
    assert set(v5.MEAN_TOKENS) == set(v5.SOURCES)
    assert set(v5.MEAN_LOSS_WEIGHTS) == set(v5.SOURCES)
    examples = v5.expected_examples(v5.V5_DOSE_TOKENS)
    assert sum(examples[n] * v5.MEAN_TOKENS[n] for n in v5.SOURCES) == pytest.approx(
        v5.V5_DOSE_TOKENS
    )
    loss_mass = v5.visual_loss_mass(v5.V5_DOSE_TOKENS)
    assert 200e6 < loss_mass < 350e6


@pytest.mark.parametrize("name", v5.SOURCES)
def test_v5_build_source_config(name):
    cfg = v5.build_source_config(name, data_root=v4.MMSFT_V4_DATA)
    assert getattr(cfg, "message_format") == "olmo35"
    expected_phr = v5.P_HIGH_RES.get(name, 0.0)
    if expected_phr > 0.0:
        assert getattr(cfg, "p_high_res") == expected_phr
    if name in v4.OCR_REPLAY:
        assert getattr(cfg, "prompt_style") == "instruction"


def test_v5_think_weighting_and_zero_scan_arrow_policy():
    mmfr = v5.build_source_config("mmfinereason_think")
    assert mmfr.think == "keep"
    assert mmfr.message_weight == 0.5
    # Pre-filtered Arrow dir: no runtime metadata filters so _build_index() is a 0-page-fault no-op.
    assert mmfr.require_consistent is None
    assert mmfr.exclude_sources is None
    assert mmfr.dataset_path.endswith("/arrow/mmfinereason_think")

    for name in (
        "finevision_visualwebinstruct",
        "finevision_mavis_math_rule_geo",
        "finevision_mavis_math_metagen",
        "finevision_geo170k_qa",
        "v5_medvlsynther_13k",
        "v5_pubmedvision_it",
    ):
        cfg = v5.build_source_config(name)
        assert isinstance(cfg, FineVisionDatasetConfig), name
        assert cfg.dataset_path.endswith(f"/arrow/{name}")
        assert cfg.min_visual_dependency is None and cfg.min_relevance is None and cfg.min_formatting is None
    assert v5.build_source_config("v5_pubmedvision_it").max_images == 8

    scr = v5.build_source_config("v5_screenshot_mc")
    assert scr.think == "keep"
    assert scr.p_high_res == 1.0

    for name in (
        "v5_nemotron_mulberry",
        "v5_nemotron_chartverse",
        "v5_nemotron_mapqa",
        "v5_nemotron_geomverse",
        "v5_nemotron_geometry3k",
        "v5_nemotron_visualpuzzles",
    ):
        assert v5.build_source_config(name).think == "keep", name

    for name in (
        "v5_nemotron_sat_spatial_qa",
        "v5_nemotron_mindcube_spatial_qa",
        "v5_nemotron_coco_count_spatial_qa",
    ):
        assert v5.build_source_config(name).think == "strip", name

    # Multi-image spatial stays at 8 crops/view
    assert v5.build_source_config("v5_nemotron_mindcube_spatial_qa").p_high_res == 0.0


def test_v5_unknown_source_raises():
    with pytest.raises(KeyError):
        v5.build_source_config("nonexistent_v5_source")


def test_v5_c18_think_parity_on_real_sources():
    tok_path = "/weka/oe-training-default/jasonr/mmsft-eval/tokenizers/dolma2-tokenizer-olmo35-8b97170"
    if not os.path.isdir(tok_path) or not os.path.isdir(os.path.join(v5.V5_DATA_ROOT, "arrow", "v5_pubmedvision_it")):
        pytest.skip("v5 arrow data or olmo35 tokenizer not available on this host")
    from olmo_core.data.multimodal.olmo35_layout import (
        OLMO35_PROMOTED_THINK_IDS,
        load_olmo35_sft_tokenizer,
    )

    tok, _ = load_olmo35_sft_tokenizer(tok_path)
    open_id = OLMO35_PROMOTED_THINK_IDS["<think>"]
    close_id = OLMO35_PROMOTED_THINK_IDS["</think>"]

    for name in (
        "mmfinereason_think",
        "finevision_visualwebinstruct",
        "v5_screenshot_mc",
        "v5_nemotron_mulberry",
        "v5_medvlsynther_13k",
        "v5_pubmedvision_it",
    ):
        ds = v5.build_source_config(name).build(tok)
        assert len(ds) > 0
        assert getattr(ds, "_index", None) is None, f"{name}: expected 0-scan _index=None"
        for i in range(min(4, len(ds))):
            ex = ds.get(i, 0)
            ids = ex["input_ids"]
            loss = ex["loss_masks"]
            opens = [idx for idx, tid in enumerate(ids.tolist()) if tid == open_id]
            closes = [idx for idx, tid in enumerate(ids.tolist()) if tid == close_id]
            assert len(opens) == len(closes) >= 1, name
            for o, c in zip(opens, closes):
                assert o > 0 and loss[o - 1] == 0.0, f"{name}: <think> must be unmasked"
                assert c > o and loss[c - 1] > 0.0, f"{name}: </think> must be supervised"
