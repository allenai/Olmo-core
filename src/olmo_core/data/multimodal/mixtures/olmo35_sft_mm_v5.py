"""Olmo 3.5 Small (v8) multimodal SFT stage-2 ``v5`` mixture.

Builds directly on the 68-source ``v4fix`` core (:mod:`.olmo35_sft_mm_v4`, without ``ratio``'s
caption starvation) at a **3.0B image-token dose** (``73%`` core = ``2.19B`` tokens + ``27%``
decontaminated gap-closing sources = ``810M`` tokens):

* **College STEM, Math & Multimodal ``<think>`` Reasoning (``15.0%``):**
  - ``mmfinereason_think`` (``4.0%``, ``message_weight=0.5``): decontaminated ``MMFineReason-586K``
    (``is_consistent=True``, excluding FineVision overlap) with ``Qwen3-VL-235B-Thinking`` traces
    formatted in exact Olmo 3.5 C18 text-SFT ``<think>...</think>`` format.
  - ``finevision_visualwebinstruct`` (``4.5%``): decontaminated, quality-filtered college STEM VQA.
  - Decontaminated ``Nemotron H316`` reasoning (``5.0%``, ``think="keep"``): Mulberry,
    ChartVerse, MapQA, GeomVerse, Geometry3k, VisualPuzzles.
  - Decontaminated ``FineVision`` visual math (``1.5%``): MAVIS rule-geo, MAVIS metagen,
    Geo170K QA.
* **Synthetic Screenshot-Rendered MC QA for ``MMMU-Pro vision`` (``4.0%``):**
  - ``v5_screenshot_mc``: decontaminated STEM + biomedical multiple-choice questions rendered into
    diverse exam/webpage/dark-app/slide/compact screenshots (``p_high_res=1.0``), mixing direct
    (empty ``<think></think>``) and C18 ``<think>`` CoT prompts.
* **Medical / Biomedical VQA (``2.0%``):**
  - Decontaminated ``MedVLSynther-13K`` (``0.75%``, 5-option MC) + ``PubMedVision`` IT (``1.25%``;
    100K clean rows packed into Arrow, covers the 5/30 Health & Medicine subjects in MMMU).
* **Spatial / 3D QA (``6.0%``):**
  - Decontaminated ``Nemotron H313 N1`` (SAT, MindCube, COCO-Count; +6.8 pts on BLINK in H313 N1).

Smart per-source ``p_high_res`` keeps 24-crop draws high on documents, OCR, screenshots,
pointing, and college STEM while dialing down general/caption sources to preserve unique example
coverage and keeping multi-image sources at 8 crops/view.

All 7 Arrow-backed sources (``mmfinereason_think``, 4 ``FineVision`` subsets, and the 2 medical
sources) read from pre-filtered, decontaminated ``save_to_disk`` Arrow directories under
``<v5_data_root>/arrow/`` with no redundant runtime filters, so multi-host TPU pods memory-map
them directly with zero ``/tmp`` cache copies and zero startup filter scans.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Mapping, Optional, Tuple

from olmo_core.config import Config
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from . import olmo35_sft_mm_v1 as v1
from . import olmo35_sft_mm_v4 as v4

__all__ = [
    "V5_DOSE_TOKENS",
    "V5_DATA_ROOT",
    "V5_NEW_SHARES",
    "V5_CORE_SCALE",
    "V5_CORE_DELTAS",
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

V5_DOSE_TOKENS: float = 3_000_000_000.0
"""Default v5 image-token dose (3.0B tokens: 2.19B core + 0.81B new gap-closing sources)."""

V5_DATA_ROOT: str = "/weka/oe-training-default/rustin/mmsft/v5_data"
"""Root holding v5 pre-filtered Arrow dirs, clean Nemotron JSONLs, and screenshot MC."""

V5_CORE_SCALE: float = 0.73
"""Core ``v4fix`` base gets 73% of 3.0B = 2.19B tokens (+9.5% more than our 2.0B v4fix run)."""

V5_CORE_DELTAS: Dict[str, float] = {
    # Rebalance 2.50 pts inside the 73% core to protect Dense Caption, TextVQA, and Docs
    # while keeping SA-Co Gold / pointing and spatial strong at 3.0B total dose.
    "pixmo_points_v2": -1.00,
    "mvp_2d": -0.70,
    "er_refspatial": -0.50,
    "correction_qa_multi_only_max5": -0.30,
    "pixmo_cap": +0.80,
    "text_vqa": +0.60,
    "info_qa": +0.40,
    "doc_qa": +0.35,
    "chart_qa_weighted": +0.35,
}

V5_NEW_SHARES: Dict[str, float] = {
    # College STEM + Multimodal <think> Reasoning (15.00%)
    "mmfinereason_think": 4.00,
    "finevision_visualwebinstruct": 4.50,
    "v5_nemotron_mulberry": 2.50,
    "v5_nemotron_chartverse": 1.20,
    "v5_nemotron_mapqa": 0.60,
    "v5_nemotron_geomverse": 0.40,
    "v5_nemotron_geometry3k": 0.20,
    "v5_nemotron_visualpuzzles": 0.10,
    "finevision_mavis_math_rule_geo": 0.70,
    "finevision_mavis_math_metagen": 0.60,
    "finevision_geo170k_qa": 0.20,
    # Synthetic Screenshot MC QA for MMMU-Pro vision (4.00%)
    "v5_screenshot_mc": 4.00,
    # Medical / Biomedical VQA (2.00%)
    "v5_medvlsynther_13k": 0.75,
    "v5_pubmedvision_it": 1.25,
    # Spatial / 3D QA (6.00%)
    "v5_nemotron_sat_spatial_qa": 3.50,
    "v5_nemotron_mindcube_spatial_qa": 1.50,
    "v5_nemotron_coco_count_spatial_qa": 1.00,
}

NEW_SOURCES: Tuple[str, ...] = tuple(V5_NEW_SHARES.keys())


def _compute_token_shares() -> Dict[str, float]:
    out: Dict[str, float] = {
        name: share * V5_CORE_SCALE for name, share in v4.TOKEN_SHARES.items()
    }
    for name, delta in V5_CORE_DELTAS.items():
        out[name] += delta
        if out[name] <= 0:
            raise ValueError(f"v5 core delta left {name} non-positive: {out[name]}")
    out.update(V5_NEW_SHARES)
    return out


TOKEN_SHARES: Dict[str, float] = _compute_token_shares()
SOURCES: Tuple[str, ...] = tuple(TOKEN_SHARES.keys())

_NEW_GROUPS: Dict[str, str] = {
    "mmfinereason_think": "stem_reasoning",
    "finevision_visualwebinstruct": "stem_reasoning",
    "v5_nemotron_mulberry": "stem_reasoning",
    "v5_nemotron_chartverse": "stem_reasoning",
    "v5_nemotron_mapqa": "stem_reasoning",
    "v5_nemotron_geomverse": "stem_reasoning",
    "v5_nemotron_geometry3k": "stem_reasoning",
    "v5_nemotron_visualpuzzles": "stem_reasoning",
    "finevision_mavis_math_rule_geo": "math",
    "finevision_mavis_math_metagen": "math",
    "finevision_geo170k_qa": "math",
    "v5_screenshot_mc": "screenshot_mc",
    "v5_medvlsynther_13k": "medical",
    "v5_pubmedvision_it": "medical",
    "v5_nemotron_sat_spatial_qa": "spatial",
    "v5_nemotron_mindcube_spatial_qa": "spatial",
    "v5_nemotron_coco_count_spatial_qa": "spatial",
}

GROUPS: Dict[str, str] = {**v4.GROUPS, **_NEW_GROUPS}

# Smart per-source p_high_res (24-crop draws). Only set on sources whose loader supports it.
_CORE_HIRES_50 = set(v4.DOC_OCR_HIGH_RES) | {
    "text_vqa",
    "pixmo_points_v2",
    "pixmo_count_v2",
    "cosyn_point_v2",
}
_CORE_HIRES_25 = (set(v4.V8_HIRES75_SOURCES) - _CORE_HIRES_50) - {"gui_syn_points"}

P_HIGH_RES: Dict[str, float] = {
    "gui_syn_points": 1.0,
    "v5_screenshot_mc": 1.0,
    **{n: 0.50 for n in _CORE_HIRES_50},
    **{n: 0.25 for n in _CORE_HIRES_25},
    "mmfinereason_think": 0.50,
    "finevision_visualwebinstruct": 0.50,
    "v5_nemotron_mulberry": 0.50,
    "v5_nemotron_chartverse": 0.50,
    "v5_nemotron_mapqa": 0.50,
    "v5_nemotron_geomverse": 0.50,
    "v5_nemotron_geometry3k": 0.50,
    "v5_nemotron_visualpuzzles": 0.50,
    "finevision_mavis_math_rule_geo": 0.25,
    "finevision_mavis_math_metagen": 0.25,
    "finevision_geo170k_qa": 0.25,
    "v5_medvlsynther_13k": 0.50,
    "v5_pubmedvision_it": 0.50,
    "v5_nemotron_sat_spatial_qa": 0.25,
    "v5_nemotron_coco_count_spatial_qa": 0.25,
    # v5_nemotron_mindcube_spatial_qa is multi-image -> 0.0 (8c/view)
}

# Pre-filtered Arrow-backed FineVision-schema sources ({images, texts}) under <v5_data_root>/arrow/
_ARROW_FINEVISION_SOURCES: Dict[str, Dict[str, Any]] = {
    "finevision_visualwebinstruct": dict(config_name="visualwebinstruct(filtered)", max_images=5),
    "finevision_mavis_math_rule_geo": dict(config_name="mavis_math_rule_geo", max_images=5),
    "finevision_mavis_math_metagen": dict(config_name="mavis_math_metagen", max_images=5),
    "finevision_geo170k_qa": dict(config_name="geo170k(qa)", max_images=5),
    "v5_medvlsynther_13k": dict(config_name="v5_medvlsynther_13k", max_images=8),
    "v5_pubmedvision_it": dict(config_name="v5_pubmedvision_it", max_images=8),
}

# JSONL-backed sources using NemotronVlDatasetConfig
_JSONL_SPECS: Dict[str, Dict[str, Any]] = {
    "v5_screenshot_mc": dict(
        jsonl_rel="screenshot_mc/screenshot_mc.jsonl",
        image_base="v5",
        image_rel="screenshot_mc/images",
        think="keep",
        max_images=1,
    ),
    "v5_nemotron_mulberry": dict(
        jsonl_rel="prepared_nemotron/nemotron_mulberry.jsonl",
        image_base="nemo",
        image_rel="sources/mulberry_1",
        think="keep",
        max_images=8,
    ),
    "v5_nemotron_chartverse": dict(
        jsonl_rel="prepared_nemotron/nemotron_chartverse.jsonl",
        image_base="nemo",
        image_rel="sources/chartverse_reasoning_01",
        think="keep",
        max_images=8,
    ),
    "v5_nemotron_mapqa": dict(
        jsonl_rel="prepared_nemotron/nemotron_mapqa.jsonl",
        image_base="nemo",
        image_rel="sources/mapqa",
        think="keep",
        max_images=8,
    ),
    "v5_nemotron_geomverse": dict(
        jsonl_rel="prepared_nemotron/nemotron_geomverse.jsonl",
        image_base="nemo",
        image_rel="sources/geomverse/GeomVerse/images",
        think="keep",
        max_images=8,
    ),
    "v5_nemotron_geometry3k": dict(
        jsonl_rel="prepared_nemotron/nemotron_geometry3k.jsonl",
        image_base="nemo",
        image_rel="sources/geometry3k",
        think="keep",
        max_images=8,
    ),
    "v5_nemotron_visualpuzzles": dict(
        jsonl_rel="prepared_nemotron/nemotron_visualpuzzles.jsonl",
        image_base="nemo",
        image_rel="sources/visualpuzzles_reasoning",
        think="keep",
        max_images=8,
    ),
    "v5_nemotron_sat_spatial_qa": dict(
        jsonl_rel="prepared_nemotron/nemotron_sat_spatial_qa.jsonl",
        image_base="nemo",
        image_rel="images/sat",
        think="strip",
        max_images=8,
    ),
    "v5_nemotron_mindcube_spatial_qa": dict(
        jsonl_rel="prepared_nemotron/nemotron_mindcube_spatial_qa.jsonl",
        image_base="nemo",
        image_rel="sources/mindcube",
        think="strip",
        max_images=8,
    ),
    "v5_nemotron_coco_count_spatial_qa": dict(
        jsonl_rel="prepared_nemotron/nemotron_coco_count_spatial_qa.jsonl",
        image_base="nemo",
        image_rel="images/coco",
        think="strip",
        max_images=8,
    ),
}

# Measured 2026-12-24 via v5_data/scripts/probe_v5.py (n=400 for new + olmOCR, n=256 for
# p_high_res-changed core sources; 0 errors, 0 over_65536, 0 C18 <think> parity violations;
# receipt: /weka/oe-training-default/rustin/mmsft/v5_data/probe_v5/probe.json).
_V5_CORE_HIRES_MEAN_TOKENS: Dict[str, float] = {
    "a_okvqa_da": 797.45,
    "a_okvqa_mc": 819.86,
    "affordance_hova": 1269.61,
    "affordance_reasonaff": 1001.56,
    "ai2_diagram_v2_mix_transparent": 902.43,
    "chart_qa_weighted": 1068.62,
    "coco_2014_vqa_multi": 888.8,
    "cosyn_chart_exp": 2710.74,
    "cosyn_chemical_exp": 1463.3,
    "cosyn_diagram_exp": 2406.8,
    "cosyn_document": 2092.19,
    "cosyn_math_exp": 1517.9,
    "cosyn_music_exp": 1797.66,
    "cosyn_point_v2": 1890.23,
    "cosyn_table_exp": 2400.93,
    "doc_qa": 2011.32,
    "dv_qa": 1122.55,
    "er_dopoints_mcq": 1145.78,
    "er_fit_yesno": 854.64,
    "er_refspatial": 1632.16,
    "er_robopoint": 860.71,
    "er_spatial_qa": 859.8,
    "er_traces": 1186.39,
    "figure_qa": 1190.4,
    "info_qa": 1840.23,
    "nvidia_synth_en": 1583.89,
    "okvqa": 786.14,
    "olmocr_books": 2362.64,
    "olmocr_documents": 2460.53,
    "olmocr_loc_transcripts": 2100.7,
    "olmocr_national_archives": 2121.61,
    "pixmo_ask_model_anything": 1405.27,
    "pixmo_cap": 1405.16,
    "pixmo_cap_qa_as_user_qa": 1549.27,
    "pixmo_clocks": 1214.77,
    "pixmo_count_v2": 1755.38,
    "pixmo_points_v2": 1742.32,
    "plot_qa": 7239.81,
    "science_qa_img": 764.0,
    "st_qa": 699.03,
    "synth_receipts_en": 1295.95,
    "tabwmp_da": 510.12,
    "tally_qa": 771.16,
    "text_rich_chart": 1923.93,
    "text_rich_diagram": 1948.46,
    "text_rich_doc": 2164.51,
    "text_rich_graphic": 1222.64,
    "text_rich_table": 1974.75,
    "text_vqa": 1394.62,
    "textocr": 1422.11,
}

_V5_NEW_MEAN_TOKENS: Dict[str, float] = {
    "mmfinereason_think": 4830.19,
    "finevision_visualwebinstruct": 887.0,
    "v5_nemotron_mulberry": 2217.78,
    "v5_nemotron_chartverse": 2607.94,
    "v5_nemotron_mapqa": 2348.7,
    "v5_nemotron_geomverse": 2361.55,
    "v5_nemotron_geometry3k": 2622.3,
    "v5_nemotron_visualpuzzles": 3810.05,
    "finevision_mavis_math_rule_geo": 1713.63,
    "finevision_mavis_math_metagen": 871.26,
    "finevision_geo170k_qa": 664.74,
    "v5_screenshot_mc": 1947.99,
    "v5_medvlsynther_13k": 733.71,
    "v5_pubmedvision_it": 1148.13,
    "v5_nemotron_sat_spatial_qa": 849.76,
    "v5_nemotron_mindcube_spatial_qa": 2848.76,
    "v5_nemotron_coco_count_spatial_qa": 813.15,
}

_V5_NEW_MEAN_LOSS_WEIGHTS: Dict[str, float] = {
    "mmfinereason_think": 2062.18,  # already scaled by message_weight=0.5 in probe_v5_clean
    "finevision_visualwebinstruct": 105.73,
    "v5_nemotron_mulberry": 1181.75,
    "v5_nemotron_chartverse": 607.12,
    "v5_nemotron_mapqa": 1293.74,
    "v5_nemotron_geomverse": 396.62,
    "v5_nemotron_geometry3k": 1943.41,
    "v5_nemotron_visualpuzzles": 2746.11,
    "finevision_mavis_math_rule_geo": 118.12,
    "finevision_mavis_math_metagen": 56.78,
    "finevision_geo170k_qa": 83.84,
    "v5_screenshot_mc": 360.04,
    "v5_medvlsynther_13k": 3.0,
    "v5_pubmedvision_it": 125.92,
    "v5_nemotron_sat_spatial_qa": 4.3,
    "v5_nemotron_mindcube_spatial_qa": 3.0,
    "v5_nemotron_coco_count_spatial_qa": 4.0,
}

MEAN_TOKENS: Dict[str, float] = {
    **v4.MEAN_TOKENS,
    **_V5_CORE_HIRES_MEAN_TOKENS,
    **_V5_NEW_MEAN_TOKENS,
}
MEAN_LOSS_WEIGHTS: Dict[str, float] = {
    **v4.MEAN_LOSS_WEIGHTS,
    **_V5_NEW_MEAN_LOSS_WEIGHTS,
}


def build_source_config(
    name: str,
    *,
    seed: int = 0,
    token_ids: Molmo2TokenIds = v4.OLMO35_TOKEN_IDS,
    max_sequence_length: int = v1.SEQUENCE_LENGTH,
    data_root: Optional[str] = None,
    v5_data_root: str = V5_DATA_ROOT,
    nemotron_root: str = v4.NEMOTRON_ROOT,
) -> Config:
    """Build one ``v5`` source config in the ``olmo35`` layout."""
    if name not in TOKEN_SHARES:
        raise KeyError(f"{name!r} is not a v5 source")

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

    if name == "mmfinereason_think":
        from olmo_core.data.multimodal.mmfinereason import MMFineReasonDatasetConfig

        # Pre-filtered Arrow dir (consistent + decontaminated + FineVision-deduped); omit runtime
        # filters so _build_index() is a 0-page-fault no-op over gcsfuse.
        return MMFineReasonDatasetConfig(
            dataset_path=os.path.join(v5_data_root, "arrow", "mmfinereason_think"),
            think="keep",
            max_crops=8,
            p_high_res=p_hr,
            high_res_max_crops=v4.HIGH_RES_MAX_CROPS,
            max_sequence_length=max_sequence_length,
            loss_token_weighting="none",
            message_weight=0.5,
            **common,
        )

    if name in _ARROW_FINEVISION_SOURCES:
        from olmo_core.data.multimodal.finevision import FineVisionDatasetConfig

        sp = _ARROW_FINEVISION_SOURCES[name]
        return FineVisionDatasetConfig(
            dataset_path=os.path.join(v5_data_root, "arrow", name),
            config_name=sp["config_name"],
            max_crops=8,
            max_images=sp["max_images"],
            p_high_res=p_hr,
            high_res_max_crops=v4.HIGH_RES_MAX_CROPS,
            max_sequence_length=max_sequence_length,
            loss_token_weighting="none",
            **common,
        )

    if name in _JSONL_SPECS:
        from olmo_core.data.multimodal.nemotron_vl import NemotronVlDatasetConfig

        sp = _JSONL_SPECS[name]
        img_base = v5_data_root if sp["image_base"] == "v5" else nemotron_root
        return NemotronVlDatasetConfig(
            name=name,
            jsonl_path=os.path.join(v5_data_root, sp["jsonl_rel"]),
            image_root=os.path.join(img_base, sp["image_rel"]),
            think=sp["think"],
            max_crops=8,
            max_images=sp["max_images"],
            p_high_res=p_hr,
            max_sequence_length=max_sequence_length,
            loss_token_weighting="none",
            **common,
        )

    raise KeyError(name)


def missing_mean_tokens(mean_tokens: Optional[Mapping[str, float]] = None) -> Tuple[str, ...]:
    means = MEAN_TOKENS if mean_tokens is None else mean_tokens
    return tuple(name for name in SOURCES if name not in means)


def expected_tokens(dose_tokens: float = V5_DOSE_TOKENS) -> Dict[str, float]:
    return {name: dose_tokens * share / 100.0 for name, share in TOKEN_SHARES.items()}


def expected_examples(
    dose_tokens: float = V5_DOSE_TOKENS,
    *,
    mean_tokens: Optional[Mapping[str, float]] = None,
) -> Dict[str, float]:
    means = MEAN_TOKENS if mean_tokens is None else mean_tokens
    tokens = expected_tokens(dose_tokens)
    missing = tuple(name for name in tokens if name not in means)
    if missing:
        raise ValueError(f"no mean-token measurement for {len(missing)} v5 sources: {list(missing)}")
    return {name: t / means[name] for name, t in tokens.items()}


def visual_loss_mass(
    dose_tokens: float = V5_DOSE_TOKENS,
    *,
    mean_tokens: Optional[Mapping[str, float]] = None,
    mean_loss_weights: Optional[Mapping[str, float]] = None,
) -> float:
    weights = MEAN_LOSS_WEIGHTS if mean_loss_weights is None else mean_loss_weights
    examples = expected_examples(dose_tokens, mean_tokens=mean_tokens)
    return sum(n * weights[name] for name, n in examples.items())
