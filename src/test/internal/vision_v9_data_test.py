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
    STAGE1_V9_ISOLATED_SOURCES,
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


def test_v9_tierb_pilots_opt_in_and_isolation_preserved_across_all_layouts() -> None:
    tierb_pilots = (
        "synth_multipanel_charts",
        "synth_som_grounding",
        "synth_degraded_pdf_ocr",
        "synth_ui_code",
        "synth_ui_grounding",
        "synth_siglip2_dci_contrastive",
        "synth_siglip2_mirror_contrastive",
    )
    # 1. All Tier B builds live ONLY in STAGE1_V9_PILOT_SOURCES (zero default loss share, blocked unless opt-in).
    for name in tierb_pilots:
        assert name in STAGE1_V9_PILOT_SOURCES
        assert name not in STAGE1_V9_ADOPT_SOURCES
        bad_recipe = MixedMidtrainingRecipeConfig(
            visual_data="stage1_v7",
            sequence_length=262144,
            v9_loss_shares={name: 0.01},
            v9_mean_loss_weights={name: 50.0},
            v9_include_pilots=False,
        )
        with pytest.raises(OLMoConfigurationError):
            _build_stage1_visual_sources_and_means(bad_recipe, documents=True, build_sources=True)

    # 2. Check resolved layouts across all 3 annotation_layout modes through full recipe assembly!
    all_v9 = list(STAGE1_V9_ALL_SOURCES)
    shares = {k: 0.001 for k in all_v9}
    means = {k: 50.0 for k in all_v9}

    for layout in ("documents", "sequence", "branched"):
        recipe = MixedMidtrainingRecipeConfig(
            visual_data="stage1_v7",
            sequence_length=262144,
            annotation_layout=layout,
            pointing_coord_format="coord_tokens",
            v9_loss_shares=shares,
            v9_mean_loss_weights=means,
            v9_include_pilots=True,
        )
        sources, _ = _build_stage1_visual_sources_and_means(recipe, documents=True, build_sources=True)
        # Isolated sources must NEVER get flat causal "sequence" in any layout!
        for iso in STAGE1_V9_ISOLATED_SOURCES:
            assert sources[iso].annotation_sampling != "sequence", f"{iso} leaked into sequence under {layout}"
        if layout == "branched":
            assert sources["synth_multipanel_charts"].annotation_sampling == "all"
            assert sources["synth_som_grounding"].annotation_sampling == "all"
            assert sources["academic_3dpoints_pilot"].annotation_sampling == "all"
            assert sources["groundcua"].annotation_sampling == "all"
            assert sources["metmuseum_catalogue"].annotation_sampling == "one"
        elif layout == "sequence":
            assert sources["academic_3dpoints_pilot"].annotation_sampling == "documents"
            assert sources["doclaynet_layout"].annotation_sampling == "documents"
            assert sources["vg_regions"].annotation_sampling == "documents"
            assert sources["groundcua"].annotation_sampling == "sequence"
        else:
            assert sources["academic_3dpoints_pilot"].annotation_sampling == "documents"
            assert sources["groundcua"].annotation_sampling == "documents"

        # 1E contrastive splits strictly bounded to 2 images / 8 total crops
        for c_name in ("synth_siglip2_dci_contrastive", "synth_siglip2_mirror_contrastive"):
            assert sources[c_name].max_images == 2
            assert sources[c_name].max_crops_per_image == 4
            assert sources[c_name].max_total_crops == 8
