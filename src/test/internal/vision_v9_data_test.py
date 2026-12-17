"""Unit tests for the unified v9 mid-training source registry and recipe wiring."""

from __future__ import annotations

import pytest

from olmo_core.data.multimodal.branched_image_text import BranchedImageTextDatasetConfig
from olmo_core.data.multimodal.multi_region_grounding import MultiRegionGroundingDatasetConfig
from olmo_core.data.multimodal.video_midtraining import VideoMidtrainingDatasetConfig
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.internal.vision_midtraining import (
    MixedMidtrainingRecipeConfig,
    _build_stage1_visual_sources_and_means,
    _check_stage1_only_options,
)
from olmo_core.internal.vision_v9_data import (
    STAGE1_V9_ADOPT_SOURCES,
    STAGE1_V9_ALL_SOURCES,
    STAGE1_V9_HARD_REJECTED_SOURCES,
    STAGE1_V9_PILOT_SOURCES,
    build_stage1_v9_sources,
)


def test_v9_registry_adopt_and_pilot_counts() -> None:
    adopt = build_stage1_v9_sources(8192, include_pilots=False)
    all_src = build_stage1_v9_sources(8192, include_pilots=True)
    assert set(adopt.keys()) == set(STAGE1_V9_ADOPT_SOURCES)
    assert set(all_src.keys()) == set(STAGE1_V9_ALL_SOURCES)
    assert set(all_src.keys()) - set(adopt.keys()) == set(STAGE1_V9_PILOT_SOURCES)
    assert not (set(STAGE1_V9_ALL_SOURCES) & STAGE1_V9_HARD_REJECTED_SOURCES)


def test_v9_registry_propagates_coord_format_gui_70_30_and_overview_video() -> None:
    srcs = build_stage1_v9_sources(16384, include_pilots=True, coord_format="coord_tokens")
    region_cfgs = [c for c in srcs.values() if isinstance(c, MultiRegionGroundingDatasetConfig)]
    branched_cfgs = [c for c in srcs.values() if isinstance(c, BranchedImageTextDatasetConfig)]
    video_cfgs = [c for c in srcs.values() if isinstance(c, VideoMidtrainingDatasetConfig)]
    assert len(region_cfgs) >= 16
    assert len(video_cfgs) == 10
    assert all(c.coord_format == "coord_tokens" for c in region_cfgs)
    assert all(c.coord_format == "coord_tokens" for c in branched_cfgs)
    assert all(c.coord_format == "coord_tokens" for c in video_cfgs)
    # All 10 video sources default to overview-only single crop (frame_max_crops=0 -> 198 tok/frame)
    assert all(c.frame_max_crops == 0 for c in video_cfgs)
    # Decision 5: all 8 GUI sources default to mixed 70/30 click-vs-box
    for gui_name in (
        "groundcua",
        "os_atlas_amex",
        "widget_cap",
        "uibert",
        "android_world",
        "guiact_web_single",
        "guienv",
        "molmoweb2_grounding",
    ):
        assert srcs[gui_name].gui_point_prob == pytest.approx(0.7)
    # Sibling-leak / branch-isolation sources enforce documents sampling
    for doc_src in (
        "doclaynet_layout",
        "widget_cap",
        "vg_regions",
        "refcoco_clean",
        "robovqa_human",
        "plm_sav_rcap",
        "academic_3dpoints_pilot",
        "molmo3_3ddet_ordinal_pilot",
    ):
        assert srcs[doc_src].annotation_sampling == "documents"


def test_vision_midtraining_recipe_wires_v9_loss_shares() -> None:
    # Non-stage1 recipe rejects v9_loss_shares cleanly
    bad = MixedMidtrainingRecipeConfig(v9_loss_shares={"groundcua": 0.01})
    with pytest.raises(OLMoConfigurationError, match="recipe.v9_loss_shares"):
        _check_stage1_only_options(bad)

    recipe = MixedMidtrainingRecipeConfig(
        visual_data="stage1_v7",
        sequence_length=262144,
        annotation_layout="branched",
        pointing_coord_format="spaced_digits",
        v9_loss_shares={"groundcua": 0.02, "molmo2_cap": 0.03, "academic_3dpoints_pilot": 0.01},
        v9_mean_loss_weights={"groundcua": 80.0, "molmo2_cap": 600.0, "academic_3dpoints_pilot": 40.0},
        v9_include_pilots=True,
    )
    sources, means = _build_stage1_visual_sources_and_means(
        recipe, documents=True, build_sources=True
    )
    assert "groundcua" in sources and sources["groundcua"].coord_format == "spaced_digits"
    assert "molmo2_cap" in sources and sources["molmo2_cap"].frame_max_crops == 0
    assert "academic_3dpoints_pilot" in sources
    assert means["groundcua"] == pytest.approx(80.0)


@pytest.mark.parametrize("bad", sorted(STAGE1_V9_HARD_REJECTED_SOURCES))
def test_v9_registry_blocks_hard_rejected_sources(bad: str) -> None:
    with pytest.raises(OLMoConfigurationError, match="hard-rejected"):
        build_stage1_v9_sources(8192, include_sources=[bad])
