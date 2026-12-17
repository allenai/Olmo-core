"""Unit tests for the unified v9 mid-training source registry."""

from __future__ import annotations

import pytest

from olmo_core.data.multimodal.multi_region_grounding import MultiRegionGroundingDatasetConfig
from olmo_core.exceptions import OLMoConfigurationError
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


def test_v9_registry_propagates_coord_format() -> None:
    srcs = build_stage1_v9_sources(8192, include_pilots=True, coord_format="coord_tokens")
    region_cfgs = [c for c in srcs.values() if isinstance(c, MultiRegionGroundingDatasetConfig)]
    assert len(region_cfgs) >= 12
    assert all(c.coord_format == "coord_tokens" for c in region_cfgs)


@pytest.mark.parametrize("bad", sorted(STAGE1_V9_HARD_REJECTED_SOURCES))
def test_v9_registry_blocks_hard_rejected_sources(bad: str) -> None:
    with pytest.raises(OLMoConfigurationError, match="hard-rejected"):
        build_stage1_v9_sources(8192, include_sources=[bad])
