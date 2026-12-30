"""Olmo 3.5 Small (v8) multimodal SFT stage-2 ``v6`` (``v6.1``) mixture (``H320``).

Builds directly on ``v5`` (:mod:`.olmo35_sft_mm_v5`) and the 68-source ``v4fix`` core
(:mod:`.olmo35_sft_mm_v4`) at a **3.0B image-token dose** (``75%`` core = ``2.25B`` tokens +
``25%`` spiral-free, thumbnail-decontaminated gap-closing sources = ``750M`` tokens):

* **Clean ``<think>`` Reasoning & College STEM (``14.30%``):**
  - ``v6_mmfinereason_clean`` (``4.50%``, ``message_weight=0.35``): scrubbed ``MMFineReason-586K``
    (drops 8 noisy/overlapping sub-sources, all ``2,061`` Jason flagged image rows, CJK, wrapper-
    stripped eval leaks, ``>24K`` chars, ``>=15``-wait spirals, and post-``</think>`` waits; strips
    all ``Phase 1-3`` headers & post-``</think>`` essays on 100% MC / 80% open-ended rows;
    ``message_weight=0.35`` prevents single-source visual loss dominance).
  - ``v6_visualwebinstruct`` (``3.20%``): CJK-scrubbed, decontaminated college STEM VQA (``0%``
    overlap with ``H323`` VWI).
  - Scrubbed ``Nemotron`` reasoning (``5.10%``): ``mulberry`` (``2.12%``), ``chartverse`` (``1.00%``),
    NEW ``v3.5/chartverse_reasoning_02`` (``1.00%``), ``mapqa`` (``0.55%``), ``geometry3k`` (``0.05%``,
    contradictory "Do not explain" prompt fixed) all with ``think="keep"`` & ``message_weight=0.5``
    (``<15`` waits, ``0`` CJK, ``0`` ``geo3k`` dupes); ``geomverse`` (``0.38%``) loaded with
    ``think="strip"`` (drops ``315``-token synthetic template trace). ``visualpuzzles`` dropped.
  - Decontaminated ``FineVision`` visual math (``1.50%``): MAVIS rule-geo (``0.80%``), MAVIS
    metagen (``0.70%``). (``finevision_geo170k_qa`` dropped due to 70% overlap.)
* **Fresh Clean Screenshot-Rendered MC QA for ``MMMU-Pro vision`` (``3.00%``):**
  - 100% disjoint re-renders from scrubbed ``MMFineReason`` (``0`` tofu boxes, ``0`` hidden eval
    images, ``0`` ``medvlsynther`` dupes, ``0`` cross-pool ``(image_md5, stem)`` overlap):
    ``v6_screenshot_mc_think`` (``2.00%``, ``think="keep"``, ``message_weight=0.5``,
    ``p_high_res=1.0``) and ``v6_screenshot_mc_direct`` (``1.00%``, ``think="strip"``,
    ``p_high_res=1.0``).
* **Upgraded Medical / Clinical Diagnostic VQA & Reasoning (``3.00%``):**
  - ``v6_medvlthinker_pmcvqa`` (``1.20%``, ``message_weight=0.5``): single-image, uniform A/B/C/D-
    balanced PMC-VQA clinical MCQA with clean C18 ``<think>`` traces (``PMC-VQA`` test MD5+thumb
    decontaminated; replaces test-split ``MedBookVQA`` & broken ``MedThinkVQA``).
  - ``v6_pubmedvision_it`` (``1.00%``, CJK-free & ``PMC-VQA`` test MD5+thumb scrubbed),
    ``v6_medvlsynther_13k`` (``0.35%``, ``PMC-VQA`` test MD5+thumb scrubbed), ``v6_iris_120k``
    (``0.25%``, clean open-ended clinical ophthalmology), and thumbnail-rescreened
    ``v6_drugcentral`` (``0.20%``).
* **Hygienic CC0 Art, Musical Instruments & World Culture (``0.60%``):**
  - ``v6_metmuseum`` (``0.60%``): rebuilt CC0 Metropolitan Museum catalog with ``|``-pipes fixed,
    frequency+length-matched MC distractors, CJK dropped, and visually grounded single-turn MCQA.
* **Spatial / 3D QA (``4.10%``):**
  - Re-decontaminated ``Nemotron H313 N1`` (SAT ``2.72%``, MindCube ``1.05%``, COCO-Count ``0.33%``).
* **Core Protection & ``0.50 / 0.15`` ``p_high_res`` Tiers:**
  - Restores ``75%`` core (``2.25B`` tokens) with ``p_high_res=0.50`` on documents, OCR, pointing,
    counting, STEM, and medical (matching ``H319``'s ``74.75%`` olmOCR recipe) and ``0.15`` on
    general/caption/art/spatial (``1.0`` on ``gui_syn_points`` & screenshots; ``0.0`` multi-image).

All Arrow-backed ``v6`` sources live under ``<v6_data_root>/arrow/`` (and reused ``v5`` Arrow dirs
under ``<v5_data_root>/arrow/``) with zero runtime metadata filters (``_index=None``) for instant
memory-mapped multi-host TPU loading over gcsfuse.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Mapping, Optional, Tuple

from olmo_core.config import Config
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from . import olmo35_sft_mm_v1 as v1
from . import olmo35_sft_mm_v4 as v4
from . import olmo35_sft_mm_v5 as v5

__all__ = [
    "V6_DOSE_TOKENS",
    "V6_DATA_ROOT",
    "V5_DATA_ROOT",
    "V6_NEW_SHARES",
    "V6_CORE_SCALE",
    "V6_CORE_DELTAS",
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

V6_DOSE_TOKENS: float = 3_000_000_000.0
"""Default v6.1 image-token dose (3.0B tokens: 2.25B core + 0.75B gap-closing sources)."""

V6_DATA_ROOT: str = "/weka/oe-training-default/rustin/mmsft/v6_data"
"""Root holding v6.1 pre-filtered Arrow dirs, scrubbed Nemotron JSONLs, and fresh screenshots."""

V5_DATA_ROOT: str = v5.V5_DATA_ROOT
"""Root holding reused v5 Arrow dirs (FineVision, MedVLSynther, PubMedVision)."""

V6_CORE_SCALE: float = 0.75
"""Core ``v4fix`` base gets 75% of 3.0B = 2.25B tokens."""

V6_CORE_DELTAS: Dict[str, float] = {
    # Protect perception/OCR/docs/captions/counting/pointing & Music gap (+3.03%)
    "pixmo_points_v2": +0.30,
    "pixmo_cap": +0.63,
    "doc_qa": +0.30,
    "info_qa": +0.35,
    "chart_qa_weighted": +0.35,
    "text_vqa": +0.30,
    "olmocr_documents": +0.20,
    "olmocr_books": +0.05,
    "tally_qa": +0.25,
    "cosyn_music_exp": +0.25,
    "textocr": +0.05,
    # Funded by trimming oversized multi-image / spatial / multi-point core blocks & science_qa_img cap (-3.03%)
    "mvp_2d": -1.00,
    "er_refspatial": -0.85,
    "correction_qa_multi_only_max5": -0.45,
    "pixmo_multi_points_v2": -0.30,
    "mantis_instruct_spot-the-diff_multi_only": -0.25,
    "er_robopoint": -0.15,
    "science_qa_img": -0.03,
}

V6_NEW_SHARES: Dict[str, float] = {
    # College STEM + Spiral-Free <think> Reasoning (14.30%)
    "v6_mmfinereason_clean": 4.50,
    "v6_visualwebinstruct": 3.20,
    "v6_nemotron_mulberry": 2.12,
    "v6_nemotron_chartverse": 1.00,
    "v6_nemotron_chartverse_02": 1.00,
    "v6_nemotron_mapqa": 0.55,
    "v6_nemotron_geometry3k": 0.05,
    "v6_nemotron_geomverse": 0.38,
    "finevision_mavis_math_rule_geo": 0.80,
    "finevision_mavis_math_metagen": 0.70,
    # Fresh Clean Screenshot MC QA for MMMU-Pro vision (3.00%; 100% disjoint think + direct)
    "v6_screenshot_mc_think": 2.00,
    "v6_screenshot_mc_direct": 1.00,
    # Upgraded Medical / Clinical Diagnostic VQA & Reasoning (3.00%)
    "v6_medvlthinker_pmcvqa": 1.20,
    "v6_pubmedvision_it": 1.00,
    "v6_medvlsynther_13k": 0.35,
    "v6_iris_120k": 0.25,
    "v6_drugcentral": 0.20,
    # Hygienic CC0 Art, Art History, Musical Instruments & World Culture (0.60%)
    "v6_metmuseum": 0.60,
    # Re-decontaminated Spatial / 3D QA (4.10%)
    "v6_nemotron_sat_spatial_qa": 2.72,
    "v6_nemotron_mindcube_spatial_qa": 1.05,
    "v6_nemotron_coco_count_spatial_qa": 0.33,
}

NEW_SOURCES: Tuple[str, ...] = tuple(V6_NEW_SHARES.keys())


def _compute_token_shares() -> Dict[str, float]:
    out: Dict[str, float] = {
        name: share * V6_CORE_SCALE for name, share in v4.TOKEN_SHARES.items()
    }
    for name, delta in V6_CORE_DELTAS.items():
        out[name] += delta
        if out[name] <= 0:
            raise ValueError(f"v6 core delta left {name} non-positive: {out[name]}")
    out.update(V6_NEW_SHARES)
    return out


TOKEN_SHARES: Dict[str, float] = _compute_token_shares()
SOURCES: Tuple[str, ...] = tuple(TOKEN_SHARES.keys())

_NEW_GROUPS: Dict[str, str] = {
    "v6_mmfinereason_clean": "stem_reasoning",
    "v6_visualwebinstruct": "stem_reasoning",
    "v6_nemotron_mulberry": "stem_reasoning",
    "v6_nemotron_chartverse": "stem_reasoning",
    "v6_nemotron_chartverse_02": "stem_reasoning",
    "v6_nemotron_mapqa": "stem_reasoning",
    "v6_nemotron_geometry3k": "stem_reasoning",
    "v6_nemotron_geomverse": "stem_reasoning",
    "finevision_mavis_math_rule_geo": "math",
    "finevision_mavis_math_metagen": "math",
    "v6_screenshot_mc_think": "screenshot_mc",
    "v6_screenshot_mc_direct": "screenshot_mc",
    "v6_medvlthinker_pmcvqa": "medical",
    "v6_pubmedvision_it": "medical",
    "v6_medvlsynther_13k": "medical",
    "v6_iris_120k": "medical",
    "v6_drugcentral": "medical",
    "v6_metmuseum": "art_culture",
    "v6_nemotron_sat_spatial_qa": "spatial",
    "v6_nemotron_mindcube_spatial_qa": "spatial",
    "v6_nemotron_coco_count_spatial_qa": "spatial",
}

GROUPS: Dict[str, str] = {**v4.GROUPS, **_NEW_GROUPS}

# Smart per-source p_high_res tiers (0.50 on doc/OCR/point/count/STEM/med matching v5 & H319;
# 0.15 on general/caption/art/spatial; 1.0 on GUI & screenshots; 0.0 on multi-image)
_CORE_HIRES_50 = set(v4.DOC_OCR_HIGH_RES) | {
    "text_vqa",
    "pixmo_points_v2",
    "pixmo_count_v2",
    "cosyn_point_v2",
}
_CORE_HIRES_15 = (set(v4.V8_HIRES75_SOURCES) - _CORE_HIRES_50) - {"gui_syn_points"}

P_HIGH_RES: Dict[str, float] = {
    "gui_syn_points": 1.0,
    "v6_screenshot_mc_think": 1.0,
    "v6_screenshot_mc_direct": 1.0,
    **{n: 0.50 for n in _CORE_HIRES_50},
    **{n: 0.15 for n in _CORE_HIRES_15},
    "v6_mmfinereason_clean": 0.50,
    "v6_visualwebinstruct": 0.50,
    "v6_nemotron_mulberry": 0.50,
    "v6_nemotron_chartverse": 0.50,
    "v6_nemotron_chartverse_02": 0.50,
    "v6_nemotron_mapqa": 0.50,
    "v6_nemotron_geometry3k": 0.50,
    "v6_nemotron_geomverse": 0.50,
    "finevision_mavis_math_rule_geo": 0.15,
    "finevision_mavis_math_metagen": 0.15,
    "v6_medvlthinker_pmcvqa": 0.50,
    "v6_pubmedvision_it": 0.50,
    "v6_medvlsynther_13k": 0.50,
    "v6_iris_120k": 0.15,
    "v6_drugcentral": 0.50,
    "v6_metmuseum": 0.15,
    "v6_nemotron_sat_spatial_qa": 0.15,
    "v6_nemotron_coco_count_spatial_qa": 0.15,
    # v6_nemotron_mindcube_spatial_qa is multi-image -> 0.0 (8c/view)
}

# Pre-filtered Arrow sources using MMFineReasonDatasetConfig (thinking_answer_column="response")
_MMFR_THINK_SPECS: Dict[str, Dict[str, Any]] = {
    "v6_mmfinereason_clean": dict(message_weight=0.35),
    "v6_medvlthinker_pmcvqa": dict(message_weight=0.5),
}

# Pre-filtered Arrow-backed FineVision-schema sources ({images, texts})
_ARROW_FINEVISION_SOURCES: Dict[str, Dict[str, Any]] = {
    # Reused from v5_data/arrow/ (0 CJK, 0 eval leaks)
    "finevision_mavis_math_rule_geo": dict(base="v5", config_name="mavis_math_rule_geo", max_images=5, message_weight=None),
    "finevision_mavis_math_metagen": dict(base="v5", config_name="mavis_math_metagen", max_images=5, message_weight=None),
    # Clean v6.1 Arrow dirs under v6_data/arrow/ (0 CJK, 0 PMC-VQA/eval leaks)
    "v6_visualwebinstruct": dict(base="v6", config_name="visualwebinstruct(filtered)", max_images=5, message_weight=None),
    "v6_medvlsynther_13k": dict(base="v6", config_name="v6_medvlsynther_13k", max_images=8, message_weight=None),
    "v6_pubmedvision_it": dict(base="v6", config_name="v6_pubmedvision_it", max_images=8, message_weight=None),
    "v6_iris_120k": dict(base="v6", config_name="v6_iris_120k", max_images=1, message_weight=None),
    "v6_drugcentral": dict(base="v6", config_name="v6_drugcentral", max_images=1, message_weight=None),
    "v6_metmuseum": dict(base="v6", config_name="v6_metmuseum", max_images=1, message_weight=None),
}

# JSONL-backed sources under <v6_data_root>/ using NemotronVlDatasetConfig
_JSONL_SPECS: Dict[str, Dict[str, Any]] = {
    "v6_screenshot_mc_think": dict(
        jsonl_rel="screenshot_mc_v61/screenshot_mc_think.jsonl",
        image_base="v6",
        image_rel="screenshot_mc_v61/images",
        think="keep",
        message_weight=0.5,
        max_images=1,
    ),
    "v6_screenshot_mc_direct": dict(
        jsonl_rel="screenshot_mc_v61/screenshot_mc_direct.jsonl",
        image_base="v6",
        image_rel="screenshot_mc_v61/images",
        think="strip",
        message_weight=None,
        max_images=1,
    ),
    "v6_nemotron_mulberry": dict(
        jsonl_rel="prepared_nemotron/nemotron_mulberry.jsonl",
        image_base="nemo",
        image_rel="sources/mulberry_1",
        think="keep",
        message_weight=0.5,
        max_images=8,
    ),
    "v6_nemotron_chartverse": dict(
        jsonl_rel="prepared_nemotron/nemotron_chartverse.jsonl",
        image_base="nemo",
        image_rel="sources/chartverse_reasoning_01",
        think="keep",
        message_weight=0.5,
        max_images=8,
    ),
    "v6_nemotron_chartverse_02": dict(
        jsonl_rel="prepared_nemotron/nemotron_chartverse_02.jsonl",
        image_base="v6",
        image_rel="chartverse_02_images",
        think="keep",
        message_weight=0.5,
        max_images=8,
    ),
    "v6_nemotron_mapqa": dict(
        jsonl_rel="prepared_nemotron/nemotron_mapqa.jsonl",
        image_base="nemo",
        image_rel="sources/mapqa",
        think="keep",
        message_weight=0.5,
        max_images=8,
    ),
    "v6_nemotron_geometry3k": dict(
        jsonl_rel="prepared_nemotron/nemotron_geometry3k.jsonl",
        image_base="nemo",
        image_rel="sources/geometry3k",
        think="keep",
        message_weight=0.5,
        max_images=8,
    ),
    "v6_nemotron_geomverse": dict(
        jsonl_rel="prepared_nemotron/nemotron_geomverse.jsonl",
        image_base="nemo",
        image_rel="sources/geomverse/GeomVerse/images",
        think="strip",
        message_weight=None,
        max_images=8,
    ),
    "v6_nemotron_sat_spatial_qa": dict(
        jsonl_rel="prepared_nemotron/nemotron_sat_spatial_qa.jsonl",
        image_base="nemo",
        image_rel="images/sat",
        think="strip",
        message_weight=None,
        max_images=8,
    ),
    "v6_nemotron_mindcube_spatial_qa": dict(
        jsonl_rel="prepared_nemotron/nemotron_mindcube_spatial_qa.jsonl",
        image_base="nemo",
        image_rel="sources/mindcube",
        think="strip",
        message_weight=None,
        max_images=8,
    ),
    "v6_nemotron_coco_count_spatial_qa": dict(
        jsonl_rel="prepared_nemotron/nemotron_coco_count_spatial_qa.jsonl",
        image_base="nemo",
        image_rel="images/coco",
        think="strip",
        message_weight=None,
        max_images=8,
    ),
}

# Core p_high_res measurements:
# - _CORE_HIRES_50 (p_high_res=0.50): exact measurements from v5 probe_v5.py (incl. nvidia_synth_en).
# - _CORE_HIRES_15 (p_high_res=0.15): exact measurements from v6 probe_v6.py (2026-12-29).
_V6_CORE_HIRES_15_MEAN_TOKENS: Dict[str, float] = {
    "a_okvqa_da": 797.45,
    "a_okvqa_mc": 819.86,
    "affordance_hova": 1184.44,
    "affordance_reasonaff": 932.54,
    "coco_2014_vqa_multi": 888.8,
    "cosyn_math_exp": 1487.0,
    "er_dopoints_mcq": 1141.8,
    "er_fit_yesno": 854.64,
    "er_refspatial": 1632.16,
    "er_robopoint": 860.71,
    "er_spatial_qa": 859.8,
    "er_traces": 1114.39,
    "okvqa": 786.14,
    "pixmo_ask_model_anything": 1325.63,
    "pixmo_cap": 1371.62,
    "pixmo_cap_qa_as_user_qa": 1453.2,
    "pixmo_clocks": 1167.27,
    "science_qa_img": 764.0,
    "tabwmp_da": 510.12,
    "tally_qa": 771.16,
}

_V6_CORE_HIRES_MEAN_TOKENS: Dict[str, float] = {
    **{n: v5.MEAN_TOKENS[n] for n in _CORE_HIRES_50},
    **_V6_CORE_HIRES_15_MEAN_TOKENS,
}

# Measured 2026-12-30 via v6_data/scripts/probe_v6.py (n=500 per source; 0 errors, 0 skips,
# 0 over_65536, 0 C18 <think>/phase-header/answer-tag/backspace/CJK parity violations across
# all 21 new sources; receipt: /weka/oe-training-default/rustin/mmsft/v6_data/probe_v61/probe.json).
_V6_NEW_MEAN_TOKENS: Dict[str, float] = {
    "v6_mmfinereason_clean": 2647.85,
    "v6_visualwebinstruct": 887.83,
    "v6_nemotron_mulberry": 1855.67,
    "v6_nemotron_chartverse": 2562.91,
    "v6_nemotron_chartverse_02": 2618.11,
    "v6_nemotron_mapqa": 2107.48,
    "v6_nemotron_geometry3k": 1501.12,
    "v6_nemotron_geomverse": 2226.92,
    "finevision_mavis_math_rule_geo": 1534.55,
    "finevision_mavis_math_metagen": 871.25,
    "v6_screenshot_mc_think": 2803.94,
    "v6_screenshot_mc_direct": 1478.95,
    "v6_medvlthinker_pmcvqa": 1118.93,
    "v6_pubmedvision_it": 1130.54,
    "v6_medvlsynther_13k": 749.37,
    "v6_iris_120k": 975.48,
    "v6_drugcentral": 967.93,
    "v6_metmuseum": 819.39,
    "v6_nemotron_sat_spatial_qa": 849.82,
    "v6_nemotron_mindcube_spatial_qa": 2853.72,
    "v6_nemotron_coco_count_spatial_qa": 810.65,
}

# Note: think="keep" sources already have message_weight applied in probe_v61
# (0.35 on v6_mmfinereason_clean; 0.50 on all other think="keep" sources).
_V6_NEW_MEAN_LOSS_WEIGHTS: Dict[str, float] = {
    "v6_mmfinereason_clean": 695.72,
    "v6_visualwebinstruct": 103.08,
    "v6_nemotron_mulberry": 351.71,
    "v6_nemotron_chartverse": 295.23,
    "v6_nemotron_chartverse_02": 293.12,
    "v6_nemotron_mapqa": 526.15,
    "v6_nemotron_geometry3k": 408.73,
    "v6_nemotron_geomverse": 278.21,
    "finevision_mavis_math_rule_geo": 116.31,
    "finevision_mavis_math_metagen": 56.21,
    "v6_screenshot_mc_think": 635.78,
    "v6_screenshot_mc_direct": 4.49,
    "v6_medvlthinker_pmcvqa": 53.74,
    "v6_pubmedvision_it": 122.77,
    "v6_medvlsynther_13k": 3.0,
    "v6_iris_120k": 162.05,
    "v6_drugcentral": 10.11,
    "v6_metmuseum": 8.02,
    "v6_nemotron_sat_spatial_qa": 4.38,
    "v6_nemotron_mindcube_spatial_qa": 3.0,
    "v6_nemotron_coco_count_spatial_qa": 4.0,
}

MEAN_TOKENS: Dict[str, float] = {
    **v4.MEAN_TOKENS,
    **_V6_CORE_HIRES_MEAN_TOKENS,
    **_V6_NEW_MEAN_TOKENS,
}
MEAN_LOSS_WEIGHTS: Dict[str, float] = {
    **v4.MEAN_LOSS_WEIGHTS,
    **_V6_NEW_MEAN_LOSS_WEIGHTS,
}


def build_source_config(
    name: str,
    *,
    seed: int = 0,
    token_ids: Molmo2TokenIds = v4.OLMO35_TOKEN_IDS,
    max_sequence_length: int = v1.SEQUENCE_LENGTH,
    data_root: Optional[str] = None,
    v6_data_root: str = V6_DATA_ROOT,
    v5_data_root: str = V5_DATA_ROOT,
    nemotron_root: str = v4.NEMOTRON_ROOT,
) -> Config:
    """Build one ``v6`` (``v6.1``) source config in the ``olmo35`` layout."""
    if name not in TOKEN_SHARES:
        raise KeyError(f"{name!r} is not a v6 source")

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
        # Pre-filtered Arrow dir (decontaminated, spiral-free, 100% C18 valid); omit runtime
        # filters so _build_index() is a 0-page-fault no-op over gcsfuse.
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
        base_root = v6_data_root if sp["base"] == "v6" else v5_data_root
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
        base_map = {"v6": v6_data_root, "v5": v5_data_root, "nemo": nemotron_root}
        img_base = base_map[sp["image_base"]]
        return NemotronVlDatasetConfig(
            name=name,
            jsonl_path=os.path.join(v6_data_root, sp["jsonl_rel"]),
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


def expected_tokens(dose_tokens: float = V6_DOSE_TOKENS) -> Dict[str, float]:
    return {name: dose_tokens * share / 100.0 for name, share in TOKEN_SHARES.items()}


def expected_examples(
    dose_tokens: float = V6_DOSE_TOKENS,
    *,
    mean_tokens: Optional[Mapping[str, float]] = None,
) -> Dict[str, float]:
    means = MEAN_TOKENS if mean_tokens is None else mean_tokens
    tokens = expected_tokens(dose_tokens)
    missing = tuple(name for name in tokens if name not in means)
    if missing:
        raise ValueError(f"no mean-token measurement for {len(missing)} v6 sources: {list(missing)}")
    return {name: t / means[name] for name, t in tokens.items()}


def visual_loss_mass(
    dose_tokens: float = V6_DOSE_TOKENS,
    *,
    mean_tokens: Optional[Mapping[str, float]] = None,
    mean_loss_weights: Optional[Mapping[str, float]] = None,
) -> float:
    weights = MEAN_LOSS_WEIGHTS if mean_loss_weights is None else mean_loss_weights
    examples = expected_examples(dose_tokens, mean_tokens=mean_tokens)
    return sum(n * weights[name] for name, n in examples.items())
