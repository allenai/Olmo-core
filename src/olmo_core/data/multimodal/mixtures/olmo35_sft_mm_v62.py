"""Olmo 3.5 Small (v8) multimodal SFT stage-2 ``v6.2`` (``s2v62``) mixture.

Builds directly on ``v6`` / ``v6.1`` (:mod:`.olmo35_sft_mm_v6`, ``H320``) and the 68-source
``v4fix`` core (:mod:`.olmo35_sft_mm_v4`) at the same **3.0B image-token dose** (``75%`` core =
``2.25B`` tokens + ``25%`` gap-closing sources = ``750M`` tokens, **86 sources total**), preserving
``H320``'s ``24c`` direct-vision ATH (``75.32%``) and Dense Cap gain (``56.93``) while eliminating
every empirical root cause of ``H320``'s CoT regression (``MMMU-Pro std10 -4.39``):

1. **Restored ``<think>`` loss supervision** (``~159M`` tokens, ``~56%`` of visual loss, total
   visual loss share ``~3.59%`` matching ``H319:lowlr``'s ``3.52%`` sweet spot): raises
   ``message_weight`` on ``v6_mmfinereason_clean`` (``0.35 -> 0.55``), all scrubbed Nemotron
   ``<think>`` sources + ``v6_screenshot_mc_think`` (``0.50 -> 0.80``), and
   ``v6_medvlthinker_pmcvqa`` (``0.50 -> 1.00``).
2. **Eliminated all 5 empty-``<think>`` reasoning-prose poison sources** (lifting ``<think>/prose``
   loss ratio from ``4.35x`` in ``H320`` to ``~80x``):
   - ``v62_visualwebinstruct`` (``1.30%``, ``message_weight=0.50``): replaces raw
     ``v6_visualwebinstruct``; drops ``72,665`` long essays (``>350`` chars), ``3,958`` Study.com
     ``{eq}``/``<IMAGE-k>`` markup rows, ``3,305`` MC-prompted rows, ``2,742`` contradictory
     CoT-prompted empty-``<think>`` rows, and ``68`` ``Solution:`` prose rows (``44,523`` clean
     concise diagram/STEM rows).
   - ``v62_pubmedvision_it`` (``0.55%``, ``message_weight=0.50``): drops ``65,287`` verbose
     ``>550``-char medical essays and ``166`` MC/CoT rows (``30,398`` clean concise rows);
     ``v6_iris_120k`` dropped so medical loss flips from ``0.38x`` to ``~6.0x`` ``<think>``-first.
   - ``v62_nemotron_geomverse_concise`` (``0.40%``, ``think="strip"``): fixes the ``v6.1`` bug
     where ``89.2%`` of ``nemotron_geomverse`` lacked ``</think>`` and leaked ``278`` unweighted
     LaTeX proof tokens/row, and strips all 4 synthetic CoT prompt suffixes (``Explain step-by-step``
     / ``Explain your answer`` / ``Provide an explanation`` / ``Provide justification``) ->
     ``5,999`` clean concise geometry Q&A rows.
   - Dropped ``finevision_mavis_math_rule_geo`` and ``finevision_mavis_math_metagen`` (100%
     ``"please first perform/conduct reasoning... Answer: xxx"`` prompts paired with empty
     ``<think></think>`` + unweighted prose reasoning), reallocating their ``1.50%`` to clean
     C18 ``<think>`` STEM & chart reasoning (``v6_mmfinereason_clean``, ``v6_nemotron_mulberry``,
     ``v6_nemotron_chartverse``, ``v6_nemotron_chartverse_02``, ``v6_nemotron_mapqa``).
3. **Restored Screenshot MC share** (``3.00% -> 3.80%``: ``2.40%`` think @ ``0.80`` + ``1.40%``
   direct, ``p_high_res=1.0``) and trimmed narrow ``v6_metmuseum`` (``0.60% -> 0.40%``).
4. **Zero-scan memory-mapped Arrow & narrow mounts:** All Arrow sources live under
   ``<v62_data_root>/arrow/`` or ``<v6_data_root>/arrow/`` with ``_index=None`` (drops ``v5_data``
   dependency entirely).
"""

from __future__ import annotations

import os
from typing import Any, Dict, Mapping, Optional, Tuple

from olmo_core.config import Config
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from . import olmo35_sft_mm_v1 as v1
from . import olmo35_sft_mm_v4 as v4
from . import olmo35_sft_mm_v6 as v6

__all__ = [
    "V62_DOSE_TOKENS",
    "V62_DATA_ROOT",
    "V6_DATA_ROOT",
    "V62_NEW_SHARES",
    "V62_CORE_SCALE",
    "V62_CORE_DELTAS",
    "TOKEN_SHARES",
    "GROUPS",
    "SOURCES",
    "NEW_SOURCES",
    "P_HIGH_RES",
    "MEAN_TOKENS",
    "MEAN_LOSS_WEIGHTS",
    "build_source_config",
    "expected_tokens",
    "expected_examples",
    "visual_loss_mass",
    "missing_mean_tokens",
]

V62_DOSE_TOKENS: float = 3_000_000_000.0
"""Default v6.2 image-token dose (3.0B tokens: 2.25B core + 0.75B gap-closing sources)."""

V62_DATA_ROOT: str = "/weka/oe-training-default/rustin/mmsft/v62_data"
"""Root holding v6.2 cleaned Arrow dirs and concise Nemotron GeomVerse JSONL."""

V6_DATA_ROOT: str = v6.V6_DATA_ROOT
"""Root holding reused clean v6.1 Arrow dirs, scrubbed Nemotron JSONLs, and fresh screenshots."""

V62_CORE_SCALE: float = v6.V6_CORE_SCALE
"""Core ``v4fix`` base gets 75% of 3.0B = 2.25B tokens (identical to v6.1)."""

V62_CORE_DELTAS: Dict[str, float] = dict(v6.V6_CORE_DELTAS)
"""Core perception/OCR/docs/captions/counting/pointing/music protection deltas (identical to v6.1)."""

V62_NEW_SHARES: Dict[str, float] = {
    # Clean <think> STEM/Chart Reasoning + Concise Direct STEM (14.30%)
    "v6_mmfinereason_clean": 6.40,
    "v6_nemotron_mulberry": 3.10,
    "v6_nemotron_chartverse": 1.20,
    "v6_nemotron_chartverse_02": 1.20,
    "v6_nemotron_mapqa": 0.65,
    "v6_nemotron_geometry3k": 0.05,
    "v62_visualwebinstruct": 1.30,
    "v62_nemotron_geomverse_concise": 0.40,
    # Fresh Clean Disjoint Screenshot MC QA for MMMU-Pro vision (3.80%)
    "v6_screenshot_mc_think": 2.40,
    "v6_screenshot_mc_direct": 1.40,
    # <think>-First Medical / Clinical Diagnostic VQA & Reasoning (2.40%; v6_iris_120k dropped)
    "v6_medvlthinker_pmcvqa": 1.40,
    "v62_pubmedvision_it": 0.55,
    "v6_medvlsynther_13k": 0.30,
    "v6_drugcentral": 0.15,
    # Hygienic CC0 Art, Musical Instruments & World Culture (0.40%)
    "v6_metmuseum": 0.40,
    # Re-decontaminated Spatial / 3D QA (4.10%)
    "v6_nemotron_sat_spatial_qa": 2.72,
    "v6_nemotron_mindcube_spatial_qa": 1.05,
    "v6_nemotron_coco_count_spatial_qa": 0.33,
}

NEW_SOURCES: Tuple[str, ...] = tuple(V62_NEW_SHARES.keys())


def _compute_token_shares() -> Dict[str, float]:
    out: Dict[str, float] = {
        name: share * V62_CORE_SCALE for name, share in v4.TOKEN_SHARES.items()
    }
    for name, delta in V62_CORE_DELTAS.items():
        out[name] += delta
        if out[name] <= 0:
            raise ValueError(f"v6.2 core delta left {name} non-positive: {out[name]}")
    out.update(V62_NEW_SHARES)
    return out


TOKEN_SHARES: Dict[str, float] = _compute_token_shares()
SOURCES: Tuple[str, ...] = tuple(TOKEN_SHARES.keys())

_NEW_GROUPS: Dict[str, str] = {
    "v6_mmfinereason_clean": "stem_reasoning",
    "v6_nemotron_mulberry": "stem_reasoning",
    "v6_nemotron_chartverse": "stem_reasoning",
    "v6_nemotron_chartverse_02": "stem_reasoning",
    "v6_nemotron_mapqa": "stem_reasoning",
    "v6_nemotron_geometry3k": "stem_reasoning",
    "v62_visualwebinstruct": "stem_reasoning",
    "v62_nemotron_geomverse_concise": "math",
    "v6_screenshot_mc_think": "screenshot_mc",
    "v6_screenshot_mc_direct": "screenshot_mc",
    "v6_medvlthinker_pmcvqa": "medical",
    "v62_pubmedvision_it": "medical",
    "v6_medvlsynther_13k": "medical",
    "v6_drugcentral": "medical",
    "v6_metmuseum": "art_culture",
    "v6_nemotron_sat_spatial_qa": "spatial",
    "v6_nemotron_mindcube_spatial_qa": "spatial",
    "v6_nemotron_coco_count_spatial_qa": "spatial",
}

GROUPS: Dict[str, str] = {**v4.GROUPS, **_NEW_GROUPS}

# Identical smart p_high_res tiers to v6.1 on core + gap-closing sources:
# 1.0 on GUI/screenshots, 0.50 on doc/OCR/point/count/STEM/med, 0.15 on general/art/spatial, 0.0 multi-image.
_CORE_HIRES_50 = v6._CORE_HIRES_50
_CORE_HIRES_15 = v6._CORE_HIRES_15

P_HIGH_RES: Dict[str, float] = {
    "gui_syn_points": 1.0,
    "v6_screenshot_mc_think": 1.0,
    "v6_screenshot_mc_direct": 1.0,
    **{n: 0.50 for n in _CORE_HIRES_50},
    **{n: 0.15 for n in _CORE_HIRES_15},
    "v6_mmfinereason_clean": 0.50,
    "v6_nemotron_mulberry": 0.50,
    "v6_nemotron_chartverse": 0.50,
    "v6_nemotron_chartverse_02": 0.50,
    "v6_nemotron_mapqa": 0.50,
    "v6_nemotron_geometry3k": 0.50,
    "v62_visualwebinstruct": 0.50,
    "v62_nemotron_geomverse_concise": 0.50,
    "v6_medvlthinker_pmcvqa": 0.50,
    "v62_pubmedvision_it": 0.50,
    "v6_medvlsynther_13k": 0.50,
    "v6_drugcentral": 0.50,
    "v6_metmuseum": 0.15,
    "v6_nemotron_sat_spatial_qa": 0.15,
    "v6_nemotron_coco_count_spatial_qa": 0.15,
    # v6_nemotron_mindcube_spatial_qa is multi-image -> 0.0 (8c/view)
}

# Pre-filtered Arrow sources using MMFineReasonDatasetConfig (thinking_answer_column="response")
_MMFR_THINK_SPECS: Dict[str, Dict[str, Any]] = {
    "v6_mmfinereason_clean": dict(message_weight=0.55),
    "v6_medvlthinker_pmcvqa": dict(message_weight=1.0),
}

# Pre-filtered Arrow-backed FineVision-schema sources ({images, texts})
_ARROW_FINEVISION_SOURCES: Dict[str, Dict[str, Any]] = {
    # Cleaned v6.2 Arrow dirs under v62_data/arrow/ (concise, 0 CoT/MC/markup/essay poison, downweighted 0.50)
    "v62_visualwebinstruct": dict(base="v62", config_name="v62_visualwebinstruct", max_images=5, message_weight=0.50),
    "v62_pubmedvision_it": dict(base="v62", config_name="v62_pubmedvision_it", max_images=8, message_weight=0.50),
    # Reused spotless concise v6.1 Arrow dirs under v6_data/arrow/
    "v6_medvlsynther_13k": dict(base="v6", config_name="v6_medvlsynther_13k", max_images=8, message_weight=None),
    "v6_drugcentral": dict(base="v6", config_name="v6_drugcentral", max_images=1, message_weight=None),
    "v6_metmuseum": dict(base="v6", config_name="v6_metmuseum", max_images=1, message_weight=None),
}

# JSONL-backed sources using NemotronVlDatasetConfig
_JSONL_SPECS: Dict[str, Dict[str, Any]] = {
    "v6_screenshot_mc_think": dict(
        jsonl_base="v6",
        jsonl_rel="screenshot_mc_v61/screenshot_mc_think.jsonl",
        image_base="v6",
        image_rel="screenshot_mc_v61/images",
        think="keep",
        message_weight=0.80,
        max_images=1,
    ),
    "v6_screenshot_mc_direct": dict(
        jsonl_base="v6",
        jsonl_rel="screenshot_mc_v61/screenshot_mc_direct.jsonl",
        image_base="v6",
        image_rel="screenshot_mc_v61/images",
        think="strip",
        message_weight=None,
        max_images=1,
    ),
    "v6_nemotron_mulberry": dict(
        jsonl_base="v6",
        jsonl_rel="prepared_nemotron/nemotron_mulberry.jsonl",
        image_base="nemo",
        image_rel="sources/mulberry_1",
        think="keep",
        message_weight=0.80,
        max_images=8,
    ),
    "v6_nemotron_chartverse": dict(
        jsonl_base="v6",
        jsonl_rel="prepared_nemotron/nemotron_chartverse.jsonl",
        image_base="nemo",
        image_rel="sources/chartverse_reasoning_01",
        think="keep",
        message_weight=0.80,
        max_images=8,
    ),
    "v6_nemotron_chartverse_02": dict(
        jsonl_base="v6",
        jsonl_rel="prepared_nemotron/nemotron_chartverse_02.jsonl",
        image_base="v6",
        image_rel="chartverse_02_images",
        think="keep",
        message_weight=0.80,
        max_images=8,
    ),
    "v6_nemotron_mapqa": dict(
        jsonl_base="v6",
        jsonl_rel="prepared_nemotron/nemotron_mapqa.jsonl",
        image_base="nemo",
        image_rel="sources/mapqa",
        think="keep",
        message_weight=0.80,
        max_images=8,
    ),
    "v6_nemotron_geometry3k": dict(
        jsonl_base="v6",
        jsonl_rel="prepared_nemotron/nemotron_geometry3k.jsonl",
        image_base="nemo",
        image_rel="sources/geometry3k",
        think="keep",
        message_weight=0.80,
        max_images=8,
    ),
    "v62_nemotron_geomverse_concise": dict(
        jsonl_base="v62",
        jsonl_rel="prepared_nemotron/nemotron_geomverse_concise.jsonl",
        image_base="nemo",
        image_rel="sources/geomverse/GeomVerse/images",
        think="strip",
        message_weight=None,
        max_images=8,
    ),
    "v6_nemotron_sat_spatial_qa": dict(
        jsonl_base="v6",
        jsonl_rel="prepared_nemotron/nemotron_sat_spatial_qa.jsonl",
        image_base="nemo",
        image_rel="images/sat",
        think="strip",
        message_weight=None,
        max_images=8,
    ),
    "v6_nemotron_mindcube_spatial_qa": dict(
        jsonl_base="v6",
        jsonl_rel="prepared_nemotron/nemotron_mindcube_spatial_qa.jsonl",
        image_base="nemo",
        image_rel="sources/mindcube",
        think="strip",
        message_weight=None,
        max_images=8,
    ),
    "v6_nemotron_coco_count_spatial_qa": dict(
        jsonl_base="v6",
        jsonl_rel="prepared_nemotron/nemotron_coco_count_spatial_qa.jsonl",
        image_base="nemo",
        image_rel="images/coco",
        think="strip",
        message_weight=None,
        max_images=8,
    ),
}

# Reused exact core p_high_res measurements from v6.1 (identical core configs & p_high_res tiers).
_V62_CORE_HIRES_MEAN_TOKENS: Dict[str, float] = dict(v6._V6_CORE_HIRES_MEAN_TOKENS)

# Measured 2027-01-01 via v62_data/scripts/probe_v62.py (n=500 per source across all 18 new sources;
# 0 errors, 0 over_65536, 0 C18 <think>/phase-header/answer-tag/backspace/CJK/Study-eq/CoT-prompt
# parity violations, _index=None on all 18; receipt: /weka/oe-training-default/rustin/mmsft/v62_data/probe_v62/probe.json).
_V62_NEW_MEAN_TOKENS: Dict[str, float] = {
    "v6_mmfinereason_clean": 2647.85,
    "v6_nemotron_mulberry": 1855.67,
    "v6_nemotron_chartverse": 2562.91,
    "v6_nemotron_chartverse_02": 2618.11,
    "v6_nemotron_mapqa": 2107.48,
    "v6_nemotron_geometry3k": 1501.12,
    "v62_visualwebinstruct": 778.54,
    "v62_nemotron_geomverse_concise": 1989.07,
    "v6_screenshot_mc_think": 2803.94,
    "v6_screenshot_mc_direct": 1478.95,
    "v6_medvlthinker_pmcvqa": 1118.93,
    "v62_pubmedvision_it": 1095.83,
    "v6_medvlsynther_13k": 749.37,
    "v6_drugcentral": 967.93,
    "v6_metmuseum": 819.39,
    "v6_nemotron_sat_spatial_qa": 849.82,
    "v6_nemotron_mindcube_spatial_qa": 2853.72,
    "v6_nemotron_coco_count_spatial_qa": 810.65,
}

# Note: message_weight is already applied inside probe_v62.py measurements
# (0.55 on v6_mmfinereason_clean; 0.80 on Nemotron <think> + screenshot_mc_think;
# 1.0 on v6_medvlthinker_pmcvqa; 0.50 on v62_visualwebinstruct & v62_pubmedvision_it).
_V62_NEW_MEAN_LOSS_WEIGHTS: Dict[str, float] = {
    "v6_mmfinereason_clean": 1093.27,
    "v6_nemotron_mulberry": 562.73,
    "v6_nemotron_chartverse": 472.37,
    "v6_nemotron_chartverse_02": 469.0,
    "v6_nemotron_mapqa": 841.85,
    "v6_nemotron_geometry3k": 653.97,
    "v62_visualwebinstruct": 26.37,
    "v62_nemotron_geomverse_concise": 4.82,
    "v6_screenshot_mc_think": 1017.24,
    "v6_screenshot_mc_direct": 4.49,
    "v6_medvlthinker_pmcvqa": 107.49,
    "v62_pubmedvision_it": 39.34,
    "v6_medvlsynther_13k": 3.0,
    "v6_drugcentral": 10.11,
    "v6_metmuseum": 8.02,
    "v6_nemotron_sat_spatial_qa": 4.38,
    "v6_nemotron_mindcube_spatial_qa": 3.0,
    "v6_nemotron_coco_count_spatial_qa": 4.0,
}

MEAN_TOKENS: Dict[str, float] = {
    **v4.MEAN_TOKENS,
    **_V62_CORE_HIRES_MEAN_TOKENS,
    **_V62_NEW_MEAN_TOKENS,
}
MEAN_LOSS_WEIGHTS: Dict[str, float] = {
    **v4.MEAN_LOSS_WEIGHTS,
    **_V62_NEW_MEAN_LOSS_WEIGHTS,
}


def build_source_config(
    name: str,
    *,
    seed: int = 0,
    token_ids: Molmo2TokenIds = v4.OLMO35_TOKEN_IDS,
    max_sequence_length: int = v1.SEQUENCE_LENGTH,
    data_root: Optional[str] = None,
    v62_data_root: str = V62_DATA_ROOT,
    v6_data_root: str = V6_DATA_ROOT,
    nemotron_root: str = v4.NEMOTRON_ROOT,
) -> Config:
    """Build one ``v6.2`` source config in the ``olmo35`` layout."""
    if name not in TOKEN_SHARES:
        raise KeyError(f"{name!r} is not a v6.2 source")

    common: Dict[str, Any] = dict(seed=seed, token_ids=token_ids, message_format="olmo35")
    p_hr = P_HIGH_RES.get(name, 0.0)

    if name in v4.TOKEN_SHARES:
        cfg = v4.build_source_config(
            name,
            seed=seed,
            token_ids=token_ids,
            max_sequence_length=max_sequence_length,
            data_root=data_root,
            variant="base",
        )
        if p_hr > 0.0:
            if not hasattr(cfg, "p_high_res"):
                raise AttributeError(f"{type(cfg).__name__} has no field 'p_high_res'")
            setattr(cfg, "p_high_res", p_hr)
            if hasattr(cfg, "high_res_max_crops"):
                setattr(cfg, "high_res_max_crops", v4.HIGH_RES_MAX_CROPS)
        return cfg

    if name in _MMFR_THINK_SPECS:
        from olmo_core.data.multimodal.mmfinereason import MMFineReasonDatasetConfig

        sp = _MMFR_THINK_SPECS[name]
        return MMFineReasonDatasetConfig(
            dataset_path=os.path.join(v6_data_root, "arrow", name),
            thinking_answer_column="response",
            think="keep",
            max_crops=8,
            p_high_res=p_hr,
            high_res_max_crops=v4.HIGH_RES_MAX_CROPS,
            max_sequence_length=max_sequence_length,
            loss_token_weighting="none",
            message_weight=sp["message_weight"],
            **common,
        )

    if name in _ARROW_FINEVISION_SOURCES:
        from olmo_core.data.multimodal.finevision import FineVisionDatasetConfig

        sp = _ARROW_FINEVISION_SOURCES[name]
        base_root = v62_data_root if sp["base"] == "v62" else v6_data_root
        return FineVisionDatasetConfig(
            dataset_path=os.path.join(base_root, "arrow", name),
            config_name=sp["config_name"],
            max_crops=8,
            max_images=sp["max_images"],
            p_high_res=p_hr,
            high_res_max_crops=v4.HIGH_RES_MAX_CROPS,
            max_sequence_length=max_sequence_length,
            loss_token_weighting="none",
            message_weight=sp["message_weight"],
            **common,
        )

    if name in _JSONL_SPECS:
        from olmo_core.data.multimodal.nemotron_vl import NemotronVlDatasetConfig

        sp = _JSONL_SPECS[name]
        base_map = {"v62": v62_data_root, "v6": v6_data_root, "nemo": nemotron_root}
        jsonl_base = base_map[sp["jsonl_base"]]
        img_base = base_map[sp["image_base"]]
        return NemotronVlDatasetConfig(
            name=name,
            jsonl_path=os.path.join(jsonl_base, sp["jsonl_rel"]),
            image_root=os.path.join(img_base, sp["image_rel"]),
            think=sp["think"],
            max_crops=8,
            max_images=sp["max_images"],
            p_high_res=p_hr,
            high_res_max_crops=v4.HIGH_RES_MAX_CROPS,
            max_sequence_length=max_sequence_length,
            loss_token_weighting="none",
            message_weight=sp["message_weight"],
            **common,
        )

    raise KeyError(name)


def missing_mean_tokens(mean_tokens: Optional[Mapping[str, float]] = None) -> Tuple[str, ...]:
    means = MEAN_TOKENS if mean_tokens is None else mean_tokens
    return tuple(name for name in SOURCES if name not in means)


def expected_tokens(dose_tokens: float = V62_DOSE_TOKENS) -> Dict[str, float]:
    return {name: dose_tokens * share / 100.0 for name, share in TOKEN_SHARES.items()}


def expected_examples(
    dose_tokens: float = V62_DOSE_TOKENS,
    *,
    mean_tokens: Optional[Mapping[str, float]] = None,
) -> Dict[str, float]:
    means = MEAN_TOKENS if mean_tokens is None else mean_tokens
    tokens = expected_tokens(dose_tokens)
    missing = tuple(name for name in tokens if name not in means)
    if missing:
        raise ValueError(f"no mean-token measurement for {len(missing)} v6.2 sources: {list(missing)}")
    return {name: t / means[name] for name, t in tokens.items()}


def visual_loss_mass(
    dose_tokens: float = V62_DOSE_TOKENS,
    *,
    mean_tokens: Optional[Mapping[str, float]] = None,
    mean_loss_weights: Optional[Mapping[str, float]] = None,
) -> float:
    weights = MEAN_LOSS_WEIGHTS if mean_loss_weights is None else mean_loss_weights
    examples = expected_examples(dose_tokens, mean_tokens=mean_tokens)
    return sum(n * weights[name] for name, n in examples.items())
