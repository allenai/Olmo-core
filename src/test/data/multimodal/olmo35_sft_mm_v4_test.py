import json

import pytest

from olmo_core.data.multimodal.mixtures import olmo35_sft_mm_v1 as v1
from olmo_core.data.multimodal.mixtures import olmo35_sft_mm_v4 as v4
from olmo_core.data.multimodal.ocr_instructions import (
    OCR_INSTRUCTIONS,
    ocr_prompt,
    validate_prompt_style,
)
from olmo_core.exceptions import OLMoConfigurationError


def test_token_shares_sum_to_100():
    assert sum(v4.TOKEN_SHARES.values()) == pytest.approx(100.0)
    assert all(share > 0 for share in v4.TOKEN_SHARES.values())


@pytest.mark.parametrize(
    "group, share",
    [
        ("captions", 11.19),
        ("general_vqa", 7.2),
        ("doc_qa", 9.49),
        ("math", 1.02),
        ("multi_image", 22.6),
        ("pointing", 22.2),
        ("spatial", 18.8),
        ("ocr_replay", 4.0),
        ("video_frames", 3.5),
    ],
)
def test_group_shares(group, share):
    total = sum(s for name, s in v4.TOKEN_SHARES.items() if v4.GROUPS[name] == group)
    assert total == pytest.approx(share, abs=1e-6)


def test_every_source_has_a_group():
    assert set(v4.GROUPS) == set(v4.SOURCES)


def test_excluded_sources_are_absent():
    # Molmo2 V1 pointing is replaced by V2; VST and FSD are not used.
    for name in (
        "pixmo_points_train",
        "pixmo_points_high_freq_train",
        "pixmo_count_train",
        "cosyn_point",
        "pixmo_multi_points",
    ):
        assert name not in v4.TOKEN_SHARES
    assert not any("vst" in name or "fsd" in name for name in v4.SOURCES)


def test_anchor_doses_match_v1_at_c18_dose():
    tokens = v4.expected_tokens(v4.C18_DOSE_TOKENS)
    for name, anchor in v1.ANCHOR_TOKENS.items():
        assert tokens[name] == pytest.approx(anchor, rel=0.01)


def test_ocr_replay_follows_stage1_loss_shares():
    shares = {name: v4.TOKEN_SHARES[name] for name in v4.OCR_REPLAY}
    assert sum(shares.values()) == pytest.approx(v4.OCR_REPLAY_SHARE)
    assert max(shares, key=lambda n: shares[n]) == "text_rich_doc"


def test_expected_examples_needs_every_mean():
    partial = {name: 1000.0 for name in v4.SOURCES[1:]}
    with pytest.raises(ValueError, match="mean-token measurement"):
        v4.expected_examples(mean_tokens=partial)
    means = {name: 1000.0 for name in v4.SOURCES}
    examples = v4.expected_examples(1e9, mean_tokens=means)
    assert sum(examples.values()) == pytest.approx(1e6)


def test_every_source_is_measured():
    assert v4.missing_mean_tokens() == ()
    assert set(v4.MEAN_LOSS_WEIGHTS) == set(v4.SOURCES)
    examples = v4.expected_examples(v4.C18_DOSE_TOKENS)
    assert sum(n * v4.MEAN_TOKENS[name] for name, n in examples.items()) == pytest.approx(
        v4.C18_DOSE_TOKENS
    )
    assert v4.visual_loss_mass() > 0


@pytest.mark.parametrize("name", [n for n in v4.SOURCES if n not in v4.PENDING_PORT])
def test_build_source_config(name):
    cfg = v4.build_source_config(name)
    assert getattr(cfg, "message_format") == "olmo35"
    if name in v4.OCR_REPLAY:
        assert getattr(cfg, "prompt_style") == "instruction"


@pytest.mark.parametrize("name", v4.PENDING_PORT)
def test_pending_sources_raise(name):
    with pytest.raises(NotImplementedError):
        v4.build_source_config(name)


def test_unknown_source_raises():
    with pytest.raises(KeyError):
        v4.build_source_config("pixmo_points_train")


@pytest.mark.parametrize("style", sorted(OCR_INSTRUCTIONS))
def test_ocr_prompt_tag_is_stage1_tag(style):
    assert ocr_prompt(style, "tag", seed=3, index=7, epoch=1) == f"{style}:"


@pytest.mark.parametrize("style", sorted(OCR_INSTRUCTIONS))
def test_ocr_prompt_instruction_is_deterministic_and_varies(style):
    draws = [ocr_prompt(style, "instruction", seed=0, index=i, epoch=0) for i in range(200)]
    assert set(draws) <= set(OCR_INSTRUCTIONS[style])
    assert len(set(draws)) == len(OCR_INSTRUCTIONS[style])
    assert draws == [ocr_prompt(style, "instruction", seed=0, index=i, epoch=0) for i in range(200)]


def test_validate_prompt_style():
    with pytest.raises(OLMoConfigurationError):
        validate_prompt_style("chat")
    with pytest.raises(OLMoConfigurationError):
        validate_prompt_style("instruction", "no_such_style")


@pytest.mark.parametrize("name", v4.SOURCES)
def test_data_root_points_copied_sources_under_the_root(name):
    root = "/copy/v4"
    default = v4.build_source_config(name).as_config_dict()
    moved = v4.build_source_config(name, data_root=root).as_config_dict()
    # JSON round trip: tuples (MVP's path_prefix_map) serialize as lists.
    overrides = json.loads(json.dumps(v4.data_root_overrides(name, root)))
    for field_name, value in moved.items():
        if field_name in overrides:
            assert value == overrides[field_name]
        else:
            assert value == default[field_name]
    for value in overrides.values():
        if isinstance(value, str):
            assert value.startswith(root + "/")


def test_pointing_high_res_follows_molmo3_release():
    # release_stage2: stage1_pointing legs at 0.30, synthetic GUI points at 1.0, multi-point off.
    assert v4.POINTING_HIGH_RES == {
        "pixmo_points_v2": 0.30,
        "pixmo_count_v2": 0.30,
        "cosyn_point_v2": 0.30,
        "gui_syn_points": 1.0,
    }
    for name in v4.SOURCES:
        cfg = v4.build_source_config(name)
        p = getattr(cfg, "p_high_res", 0.0)
        assert p == v4.POINTING_HIGH_RES.get(name, 0.0), name
        if name in v4.POINTING_HIGH_RES:
            assert cfg.max_crops == 8 and cfg.high_res_max_crops == v4.HIGH_RES_MAX_CROPS == 24


def test_audit_filter_on_every_audited_pointing_source():
    for name in ("pixmo_points_v2", "pixmo_count_v2", "cosyn_point_v2"):
        cfg = v4.build_source_config(name)
        assert getattr(cfg, "filter_audit") is True, name
        assert getattr(cfg, "audit_style") is None, name


def _olmo35_tokenizer():
    import os

    path = "/weka/oe-training-default/jasonr/mmsft-eval/tokenizers/dolma2-tokenizer-olmo35-8b97170"
    if not os.path.isdir(path):
        pytest.skip("olmo35 tokenizer not on this machine")
    from olmo_core.data.multimodal.olmo35_layout import load_olmo35_sft_tokenizer

    return load_olmo35_sft_tokenizer(path)[0]


def test_cosyn_point_v2_audit_filter_shrinks_the_real_build():
    import dataclasses
    import os

    from olmo_core.data.multimodal.pixmo_points import COSYN_POINT_V2_PATH

    if not os.path.isdir(COSYN_POINT_V2_PATH):
        pytest.skip("audited CoSyn build not on this machine")
    cfg = v4.build_source_config("cosyn_point_v2")
    filtered = cfg.build(None)
    unfiltered = dataclasses.replace(cfg, filter_audit=False).build(None)
    assert 0 < len(filtered) < len(unfiltered)


@pytest.mark.parametrize("name", sorted(v4.POINTING_HIGH_RES))
def test_pointing_high_res_on_the_real_builds(name):
    """Per (seed, index, epoch) the crop budget is fixed; across epochs a 30% source draws both
    budgets, and a high-res draw cuts more crops than the 8-crop one."""
    import dataclasses
    import os

    cfg = v4.build_source_config(name)
    path = getattr(cfg, "dataset_path", None)
    if path is not None and not os.path.exists(path):
        pytest.skip(f"{name} data not on this machine")
    tokenizer = _olmo35_tokenizer()
    ds = cfg.build(tokenizer)
    low = dataclasses.replace(cfg, p_high_res=0.0).build(tokenizer)
    high = dataclasses.replace(cfg, p_high_res=1.0).build(tokenizer)

    def crops(d, i, epoch):
        return d.get(i, epoch)["images"].shape[0]

    # The first row whose image is big enough to tile past 8 crops.
    index = next(i for i in range(32) if crops(high, i, 0) > crops(low, i, 0))
    assert crops(low, index, 0) <= 9
    drawn = [crops(ds, index, e) for e in range(16)]
    assert drawn == [crops(ds, index, e) for e in range(16)]
    assert drawn == [crops(cfg.build(tokenizer), index, e) for e in range(16)]
    if v4.POINTING_HIGH_RES[name] < 1.0:
        assert len(set(drawn)) == 2
    else:
        assert set(drawn) == {crops(high, index, 0)}


def test_doc_ocr_high_res_sources_are_doc_qa_and_ocr_replay():
    assert len(v4.DOC_OCR_HIGH_RES) == 27
    assert set(v4.DOC_OCR_HIGH_RES) == {
        n for n in v4.SOURCES if v4.GROUPS[n] in ("doc_qa", "ocr_replay")
    }


@pytest.mark.parametrize("name", v4.SOURCES)
def test_base_variant_is_the_default_build(name):
    assert (
        v4.build_source_config(name, variant="base").as_config_dict()
        == v4.build_source_config(name).as_config_dict()
    )


@pytest.mark.parametrize("name", v4.SOURCES)
def test_hires_variant_changes_only_the_crop_draw_of_doc_ocr_sources(name):
    base = v4.build_source_config(name).as_config_dict()
    hires = v4.build_source_config(name, variant="hires").as_config_dict()
    if name not in v4.DOC_OCR_HIGH_RES:
        assert hires == base
        return
    changed = {k for k in base if base[k] != hires[k]}
    assert changed == {"p_high_res"}
    assert hires["p_high_res"] == v4.DOC_OCR_P_HIGH_RES
    assert hires.get("high_res_max_crops", v4.HIGH_RES_MAX_CROPS) == v4.HIGH_RES_MAX_CROPS


@pytest.mark.parametrize("name", v4.SOURCES)
def test_hires_all_variant_changes_only_the_crop_draw_of_all_high_res_sources(name):
    base = v4.build_source_config(name).as_config_dict()
    hires_all = v4.build_source_config(name, variant="hires_all").as_config_dict()
    if name not in v4.ALL_HIGH_RES:
        assert hires_all == base
        return
    changed = {k for k in base if base[k] != hires_all[k]}
    assert changed == {"p_high_res"}
    assert hires_all["p_high_res"] == v4.DOC_OCR_P_HIGH_RES
    if name in v4.DOC_OCR_HIGH_RES:
        assert hires_all == v4.build_source_config(name, variant="hires").as_config_dict()


def test_hires_all_sources_are_single_image_and_disjoint_from_pointing():
    assert not set(v4.SINGLE_IMAGE_HIGH_RES) & set(v4.DOC_OCR_HIGH_RES)
    assert not set(v4.ALL_HIGH_RES) & set(v4.POINTING_HIGH_RES)
    for name in v4.ALL_HIGH_RES:
        assert v4.GROUPS[name] not in ("multi_image", "video_frames", "pointing")
    assert "pixmo_multi_points_v2" not in v4.ALL_HIGH_RES


def test_hires_all_means_replace_only_high_res_sources():
    base, hires_all = v4.mean_tokens("base"), v4.mean_tokens("hires_all")
    for name in v4.SOURCES:
        if name not in v4.ALL_HIGH_RES:
            assert hires_all[name] == base[name]
    assert set(v4.missing_mean_tokens(hires_all)) <= set(v4.SINGLE_IMAGE_HIGH_RES)


def test_unknown_variant_raises():
    with pytest.raises(ValueError):
        v4.build_source_config(v4.SOURCES[0], variant="lowres")
    with pytest.raises(ValueError):
        v4.mean_tokens("lowres")


def test_hires_means_replace_only_doc_ocr_sources():
    base, hires = v4.mean_tokens("base"), v4.mean_tokens("hires")
    assert base == {**v4.MEAN_TOKENS, **v4._NEMOTRON_MEAN_TOKENS}
    for name in v4.SOURCES:
        if name not in v4.DOC_OCR_HIGH_RES:
            assert hires[name] == base[name]
    unmeasured = set(v4.missing_mean_tokens(hires))
    assert unmeasured <= set(v4.DOC_OCR_HIGH_RES)
    assert set(v4.mean_loss_weights("hires")) == set(hires)


@pytest.mark.parametrize("name", ["synth_receipts_en", "text_rich_doc", "olmocr_documents"])
def test_ocr_high_res_on_the_real_builds(name):
    """The OCR loaders take ``p_high_res``: at 0 they build what they built before (no random
    draw), and at 1 a large page is cut into more crops than the 8-crop budget allows."""
    import dataclasses

    cfg = v4.build_source_config(name)
    tokenizer = _olmo35_tokenizer()
    try:
        low = cfg.build(tokenizer)
        low.get(0, 0)
    except (FileNotFoundError, OSError, ImportError) as exc:
        pytest.skip(f"{name} data or its reader not on this machine: {exc}")
    high = dataclasses.replace(cfg, p_high_res=1.0).build(tokenizer)
    hires = v4.build_source_config(name, variant="hires").build(tokenizer)

    def crops(d, i):
        return d.get(i, 0)["images"].shape[0]

    assert max(crops(low, i) for i in range(8)) <= 9
    assert any(crops(high, i) > 9 for i in range(8))
    assert len(hires) == len(low)


@pytest.mark.parametrize("variant", sorted(v4.SHARE_DELTAS))
def test_share_variants_sum_to_100_and_change_only_shares(variant):
    shares = v4.token_shares(variant)
    assert abs(sum(shares.values()) - 100.0) < 1e-9
    assert abs(sum(v4.SHARE_DELTAS[variant].values())) < 1e-9
    assert v4.mean_tokens(variant) == v4.mean_tokens("base")
    for name in v4.SOURCES:
        assert (
            v4.build_source_config(name, variant=variant).as_config_dict()
            == v4.build_source_config(name).as_config_dict()
        )


def test_base_shares_unchanged():
    assert v4.token_shares("base") == v4.TOKEN_SHARES
    assert v4.expected_examples(1e9) == v4.expected_examples(1e9, variant="base")


@pytest.mark.parametrize("variant", sorted(v4.NEMOTRON_VARIANT_SHARES))
def test_nemotron_variants_scale_v4_and_add_sources(variant):
    shares = v4.token_shares(variant)
    added = v4.NEMOTRON_VARIANT_SHARES[variant]
    assert abs(sum(shares.values()) - 100.0) < 1e-9
    scale = (100.0 - sum(added.values())) / 100.0
    for name, share in v4.TOKEN_SHARES.items():
        assert shares[name] == pytest.approx(share * scale)
    for name in added:
        assert name in v4.NEMOTRON_SOURCES
        cfg = v4.build_source_config(name, variant=variant)
        assert cfg.jsonl_path.endswith(f"prepared/{name}.jsonl")


def test_v8_hires75_ratio_variant_combines_ratio_shares_and_high_res():
    assert len(v4.V8_HIRES75_SOURCES) == 50
    assert v4.token_shares("v8_hires75_ratio") == v4.token_shares("ratio")
    assert sum(v4.token_shares("v8_hires75_ratio").values()) == pytest.approx(100.0)
    for name in v4.SOURCES:
        base = v4.build_source_config(name).as_config_dict()
        cfg = v4.build_source_config(name, variant="v8_hires75_ratio").as_config_dict()
        if name in v4.V8_HIRES75_SOURCES:
            changed = {k for k in base if base[k] != cfg[k]}
            assert changed == {"p_high_res"}, name
            assert cfg["p_high_res"] == v4.V8_HIRES75_P_HIGH_RES == 0.75
            assert cfg.get("high_res_max_crops", v4.HIGH_RES_MAX_CROPS) == 24
        else:
            assert cfg == base, name
    # gui_syn_points stays at 1.0 and v4fix SFT prompt family is preserved
    gui = v4.build_source_config("gui_syn_points", variant="v8_hires75_ratio")
    assert gui.p_high_res == 1.0
    for name in ("pixmo_points_v2", "pixmo_count_v2", "gui_syn_points"):
        cfg = v4.build_source_config(name, variant="v8_hires75_ratio")
        assert cfg.prompt_templates == "uber_model_v2"
        assert cfg.system_prompt == "demo_or_style_v2"
    means = v4.mean_tokens("v8_hires75_ratio")
    assert v4.missing_mean_tokens(means) == ()
    assert set(v4.mean_loss_weights("v8_hires75_ratio")) == set(means)
    ex = v4.expected_examples(2.0e9, mean_tokens=means, variant="v8_hires75_ratio")
    assert sum(ex[n] * means[n] for n in v4.SOURCES) == pytest.approx(2.0e9)
