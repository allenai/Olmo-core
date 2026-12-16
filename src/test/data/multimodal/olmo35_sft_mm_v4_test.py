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
    with pytest.raises(ValueError, match="mean-token measurement"):
        v4.expected_examples()
    means = {name: 1000.0 for name in v4.SOURCES}
    examples = v4.expected_examples(1e9, mean_tokens=means)
    assert sum(examples.values()) == pytest.approx(1e6)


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
