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


def test_image_source_plan_is_the_dose_rule_and_carries_the_sft_prompt_family():
    from olmo_core.data.multimodal.pixmo_points_v2 import SFT_PROMPT_FAMILY

    dose = 1.55e9
    plan = v4.image_source_plan(dose)
    assert tuple(plan) == v4.SOURCES
    examples = v4.expected_examples(dose)
    for name, p in plan.items():
        assert p.examples == examples[name]
        assert p.loss_mass == examples[name] * v4.MEAN_LOSS_WEIGHTS[name]
        assert p.mean_tokens == v4.MEAN_TOKENS[name]
    # The SFT runs of both paths ask in natural language (H306 Amendment 2), not stage 1's tags.
    for name in ("pixmo_points_v2", "pixmo_count_v2", "gui_syn_points"):
        for key, value in SFT_PROMPT_FAMILY.items():
            assert getattr(plan[name].config, key) == value, (name, key)
    # Same data tree as the TPU configs read.
    assert plan["spatial_corpus_v3"].config.data_root.startswith(v4.MMSFT_V4_DATA)


def test_image_source_plan_refuses_unmeasured_sources():
    weights = dict(v4.MEAN_LOSS_WEIGHTS)
    weights.pop("pixmo_points_v2")
    with pytest.raises(ValueError, match="mean-loss-weight"):
        v4.image_source_plan(1.55e9, mean_loss_weights=weights)
