"""Tests for Olmo 3.5 Small (v8) multimodal SFT stage-2 v6.2 (s2v62) mixture."""

import os

import pytest

from olmo_core.data.multimodal.finevision import FineVisionDatasetConfig
from olmo_core.data.multimodal.mixtures import olmo35_sft_mm_v4 as v4
from olmo_core.data.multimodal.mixtures import olmo35_sft_mm_v5 as v5
from olmo_core.data.multimodal.mixtures import olmo35_sft_mm_v62 as v62


def test_v62_token_shares_sum_to_100():
    assert len(v62.SOURCES) == 86
    assert len(v62.NEW_SOURCES) == 18
    assert sum(v62.TOKEN_SHARES.values()) == pytest.approx(100.0, abs=1e-9)
    assert all(share > 0 for share in v62.TOKEN_SHARES.values())
    assert sum(v62.V62_CORE_DELTAS.values()) == pytest.approx(0.0, abs=1e-9)
    assert sum(v62.V62_NEW_SHARES.values()) == pytest.approx(25.0, abs=1e-9)
    # Confirm dropped v6.1 prose-poison sources are absent
    for dropped in (
        "v6_visualwebinstruct",
        "v6_pubmedvision_it",
        "v6_iris_120k",
        "v6_nemotron_geomverse",
        "finevision_mavis_math_rule_geo",
        "finevision_mavis_math_metagen",
    ):
        assert dropped not in v62.TOKEN_SHARES


def test_v62_every_source_has_group_and_measurements():
    assert set(v62.GROUPS) == set(v62.SOURCES)
    assert v62.missing_mean_tokens() == ()
    assert set(v62.MEAN_TOKENS) == set(v62.SOURCES)
    assert set(v62.MEAN_LOSS_WEIGHTS) == set(v62.SOURCES)
    for n in v62._CORE_HIRES_50:
        assert v62.MEAN_TOKENS[n] == v5.MEAN_TOKENS[n]
    examples = v62.expected_examples(v62.V62_DOSE_TOKENS)
    assert sum(examples[n] * v62.MEAN_TOKENS[n] for n in v62.SOURCES) == pytest.approx(
        v62.V62_DOSE_TOKENS
    )
    loss_mass = v62.visual_loss_mass(v62.V62_DOSE_TOKENS)
    assert 220e6 < loss_mass < 340e6


@pytest.mark.parametrize("name", v62.SOURCES)
def test_v62_build_source_config(name):
    cfg = v62.build_source_config(name, data_root=v4.MMSFT_V4_DATA)
    assert getattr(cfg, "message_format") == "olmo35"
    expected_phr = v62.P_HIGH_RES.get(name, 0.0)
    if expected_phr > 0.0:
        assert getattr(cfg, "p_high_res") == expected_phr
        if hasattr(cfg, "high_res_max_crops"):
            assert getattr(cfg, "high_res_max_crops") == v4.HIGH_RES_MAX_CROPS
    if name in v4.OCR_REPLAY:
        assert getattr(cfg, "prompt_style") == "instruction"
    # Verify no source references v5_data (v5_data mount removed in v6.2)
    for attr in ("dataset_path", "jsonl_path", "image_root"):
        val = getattr(cfg, attr, None)
        if isinstance(val, str):
            assert "/v5_data/" not in val, f"{name}.{attr} unexpectedly points to v5_data: {val}"


def test_v62_hires_tiers_think_weighting_and_zero_scan_arrow_policy():
    assert v62.P_HIGH_RES["gui_syn_points"] == 1.0
    assert v62.P_HIGH_RES["v6_screenshot_mc_think"] == 1.0
    assert v62.P_HIGH_RES["v6_screenshot_mc_direct"] == 1.0
    assert v62.P_HIGH_RES["olmocr_documents"] == 0.50
    assert v62.P_HIGH_RES["pixmo_points_v2"] == 0.50
    assert v62.P_HIGH_RES["v6_mmfinereason_clean"] == 0.50
    assert v62.P_HIGH_RES["v6_medvlthinker_pmcvqa"] == 0.50
    assert v62.P_HIGH_RES["v62_visualwebinstruct"] == 0.50
    assert v62.P_HIGH_RES["v62_pubmedvision_it"] == 0.50
    assert v62.P_HIGH_RES["v62_nemotron_geomverse_concise"] == 0.50
    assert v62.P_HIGH_RES["pixmo_cap"] == 0.15
    assert v62.P_HIGH_RES["v6_metmuseum"] == 0.15
    assert v62.P_HIGH_RES.get("v6_nemotron_mindcube_spatial_qa", 0.0) == 0.0

    for name, expected_mw in (("v6_mmfinereason_clean", 0.55), ("v6_medvlthinker_pmcvqa", 1.0)):
        cfg = v62.build_source_config(name)
        assert cfg.think == "keep"
        assert cfg.thinking_answer_column == "response"
        assert cfg.message_weight == expected_mw
        assert cfg.require_consistent is None
        assert cfg.exclude_sources is None
        assert cfg.dataset_path.endswith(f"/v6_data/arrow/{name}")

    for name, expected_root, expected_mw in (
        ("v62_visualwebinstruct", "v62_data", 0.50),
        ("v62_pubmedvision_it", "v62_data", 0.50),
        ("v6_medvlsynther_13k", "v6_data", None),
        ("v6_drugcentral", "v6_data", None),
        ("v6_metmuseum", "v6_data", None),
    ):
        cfg = v62.build_source_config(name)
        assert isinstance(cfg, FineVisionDatasetConfig), name
        assert cfg.dataset_path.endswith(f"/{expected_root}/arrow/{name}")
        assert cfg.message_weight == expected_mw, name
        assert cfg.min_visual_dependency is None and cfg.min_relevance is None and cfg.min_formatting is None

    for name in (
        "v6_screenshot_mc_think",
        "v6_nemotron_mulberry",
        "v6_nemotron_chartverse",
        "v6_nemotron_chartverse_02",
        "v6_nemotron_mapqa",
        "v6_nemotron_geometry3k",
    ):
        cfg = v62.build_source_config(name)
        assert cfg.think == "keep", name
        assert cfg.message_weight == 0.80, name

    for name in (
        "v6_screenshot_mc_direct",
        "v62_nemotron_geomverse_concise",
        "v6_nemotron_sat_spatial_qa",
        "v6_nemotron_mindcube_spatial_qa",
        "v6_nemotron_coco_count_spatial_qa",
    ):
        cfg = v62.build_source_config(name)
        assert cfg.think == "strip", name
        assert cfg.message_weight is None, name

    gv_cfg = v62.build_source_config("v62_nemotron_geomverse_concise")
    assert gv_cfg.jsonl_path.endswith("/v62_data/prepared_nemotron/nemotron_geomverse_concise.jsonl")


def test_v62_unknown_source_raises():
    with pytest.raises(KeyError):
        v62.build_source_config("nonexistent_v62_source")


def test_v62_c18_think_parity_on_real_sources():
    tok_path = "/weka/oe-training-default/jasonr/mmsft-eval/tokenizers/dolma2-tokenizer-olmo35-8b97170"
    if not os.path.isdir(tok_path) or not os.path.isdir(os.path.join(v62.V62_DATA_ROOT, "arrow", "v62_visualwebinstruct")):
        pytest.skip("v6.2 arrow data or olmo35 tokenizer not available on this host")
    from olmo_core.data.multimodal.olmo35_layout import (
        OLMO35_PROMOTED_THINK_IDS,
        load_olmo35_sft_tokenizer,
    )

    tok, _ = load_olmo35_sft_tokenizer(tok_path)
    open_id = OLMO35_PROMOTED_THINK_IDS["<think>"]
    close_id = OLMO35_PROMOTED_THINK_IDS["</think>"]

    nonempty_expected = {
        "v6_mmfinereason_clean",
        "v6_medvlthinker_pmcvqa",
        "v6_screenshot_mc_think",
        "v6_nemotron_mulberry",
        "v6_nemotron_chartverse_02",
    }
    empty_expected = {
        "v62_visualwebinstruct",
        "v62_pubmedvision_it",
        "v62_nemotron_geomverse_concise",
        "v6_screenshot_mc_direct",
        "v6_medvlsynther_13k",
        "v6_drugcentral",
        "v6_metmuseum",
    }
    for name in tuple(nonempty_expected) + tuple(empty_expected):
        ds = v62.build_source_config(name).build(tok)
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
                if name in nonempty_expected:
                    assert c > o + 1, f"{name}: expected non-empty <think> block"
                elif name in empty_expected:
                    assert c == o + 1, f"{name}: expected empty <think></think> block"
