"""Stage-2 image data for Olmo 3.5 multimodal SFT, version 4.

Version 1 (:mod:`.olmo35_sft_mm_v1`) is Molmo2's ``image_only_v9`` at Molmo2's example rates. v4
sets each source's share of the image-data *tokens* directly (:data:`TOKEN_SHARES`), from the
small model's C18 evaluation (H269, Dec 2026) against Molmo2-4B and the Molmo3 stage-2 recipe
(mm_olmo ``release_stage2``, main ``56751718``):

* **multi-image cut** from 40.8% to 22.6% of the tokens: CoSyn multi-doc x0.38 (it was 37% of the
  image loss, on documents, where C18 already matches Molmo2), correction QA and Mantis LLaVA cut,
  Mantis NLVR2 and spot-the-diff raised (MuirBench retrieval and difference spotting), with
  spot-the-diff held to about 13 passes over its 7.5k rows;
* **pointing V1 -> V2**: the Molmo2 PixMo-Points / Count / CoSyn-Point / multi-point sources are
  replaced by Molmo3's audited V2 sources plus synthetic GUI points (22.2%). Molmo3's COCO leg is
  segmentation masks, which this model does not train, so it is not used. Its ``stage1_pointing``
  high-res sampling is kept (:data:`POINTING_HIGH_RES`): PixMo-Points / Count / CoSyn-Point V2
  cut 30% of their examples into up to 24 crops (as C18's v1 pointing did), GUI points every
  example; multi-image points stay at 8 crops, as in ``release_stage2``. Audit failures are
  dropped from CoSyn-Point as from PixMo-Points / Count;
* **spatial and embodied** (18.8%): MVP 2-D legs, Spatial Corpus V3, RefSpatial, RoboPoint, the
  ER spatial-QA image sets without VST (CC-BY-NC) and without FSD (VABench contamination), ER
  traces, the RefSpatial fit yes/no and DoPoints MCQ legs and affordance. Molmo3's multi-turn
  grounding (answers carry its segmentation and depth tokens) and point-to-depth (depth-value
  answers; RefSpatial carried BLINK-Depth in Molmo3's ablations) are not used;
* **short-answer VQA up** (AI2D, TextVQA, ST-VQA, VQA v2, A-OKVQA, TallyQA), CapQA cut; AI2D held
  to about 9 passes over its 15k rows, the rest of its share on CoSyn diagrams;
* **stage-1 academic sources restored** at small shares (DVQA, FigureQA, PlotQA, single-image
  CoSyn), in the chat format, although mid-training trained them 1.4-30 times;
* **OCR replay** (4%): the 12 stage-1 OCR sources in proportion to their mid-training loss
  shares, rendered with natural-language instructions (:mod:`~..ocr_instructions`) so the chat
  model transcribes when asked in words (C18 scored 34.2 on olmOCR-Bench against the base's 58.8);
* **video as frames** (3.5%): RoboVQA-STAR, EgoPlan, EVUD and STAR as at most 8 images, one crop
  each; no native video path.

The anchors of v1 (PixMo-Cap, PixMo-Clocks) keep v1's token doses at the C18 dose.

Every source renders in the Olmo 3.5 chat template (``message_format="olmo35"``), image rows
thinking off. Sources in :data:`PENDING_PORT` have no OLMo-core loader yet;
:func:`build_source_config` raises for them, and :func:`expected_examples` needs a measured
:data:`MEAN_TOKENS` entry for every source (``src/scripts/olmo35_sft_mm_probe.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

from olmo_core.config import Config
from olmo_core.data.multimodal.olmo35_layout import OLMO35_TOKEN_IDS
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from . import olmo35_sft_mm_v1 as v1

__all__ = [
    "C18_DOSE_TOKENS",
    "GROUPS",
    "MMSFT_V4_DATA",
    "MEAN_TOKENS",
    "OCR_REPLAY",
    "PENDING_PORT",
    "POINTING_HIGH_RES",
    "HIGH_RES_MAX_CROPS",
    "DOC_OCR_HIGH_RES",
    "DOC_OCR_P_HIGH_RES",
    "VARIANTS",
    "mean_tokens",
    "mean_loss_weights",
    "ImageSourcePlan",
    "ER_SOURCES",
    "AFFORDANCE_SOURCES",
    "FRAME_SOURCES",
    "RESTORED_ACADEMIC",
    "SOURCES",
    "TOKEN_SHARES",
    "V1_SOURCES",
    "build_source_config",
    "data_root_overrides",
    "expected_examples",
    "expected_tokens",
    "image_source_plan",
    "missing_mean_tokens",
    "visual_loss_mass",
]

C18_DOSE_TOKENS = 12_400_000_000
"""The small model's image-data dose in C18 (H269), which v4 keeps."""

_MULTIDOC_V1_TOKENS = {
    "cosyn_multidoc_chart_exp": 4.855874904839346,
    "cosyn_multidoc_chemical_exp": 0.9165940063453228,
    "cosyn_multidoc_diagram_exp": 3.267282530766682,
    "cosyn_multidoc_doc_exp": 4.4555785451109875,
    "cosyn_multidoc_music_exp": 1.34880517932613,
    "cosyn_multidoc_table_exp": 3.524731357499939,
}
"""CoSyn multi-doc token shares (%) in C18's v1 mixture; v4 scales them to 7% together."""

_OCR_V6_LOSS = {
    "olmocr_documents": 0.05966574922157764,
    "olmocr_books": 0.012759101298233131,
    "olmocr_loc_transcripts": 0.005997456729084796,
    "olmocr_national_archives": 0.006797825866820085,
    "text_rich_chart": 0.11486514715240281,
    "text_rich_diagram": 0.0380182187458612,
    "text_rich_doc": 0.1684955245061594,
    "text_rich_graphic": 0.022751318945827253,
    "text_rich_table": 0.13622745918986678,
    "textocr": 0.0019007510168207087,
    "nvidia_synth_en": 0.03762859250617401,
    "synth_receipts_en": 0.006359550974269873,
}
"""Loss shares of the OCR sources in the stage-1 v6 mixture the mid-training runs used
(``vision_alignment_data.STAGE1_V6_LOSS_TARGETS``)."""

OCR_REPLAY_SHARE = 4.0
"""Percent of the image tokens given to the OCR replay."""

OCR_REPLAY: Tuple[str, ...] = tuple(_OCR_V6_LOSS)

RESTORED_ACADEMIC: Tuple[str, ...] = v1.DROPPED
"""The stage-1 academic sources v1 dropped and v4 restores at small shares."""

_BASE_SHARES: Dict[str, float] = {
    # Captions / long QA
    "pixmo_cap_qa_as_user_qa": 5.0,
    "pixmo_ask_model_anything": 5.5,
    "pixmo_cap": 0.69,
    # General VQA
    "coco_2014_vqa_multi": 2.3,
    "tally_qa": 2.68,
    "a_okvqa_mc": 0.8,
    "a_okvqa_da": 0.7,
    "okvqa": 0.4,
    "pixmo_clocks": 0.32,
    # Doc / chart QA
    "doc_qa": 1.28,
    "text_vqa": 1.8,
    "chart_qa_weighted": 1.05,
    "st_qa": 0.9,
    "info_qa": 1.11,
    "ai2_diagram_v2_mix_transparent": 0.9,  # 15 -> 9 passes over 15k rows
    "dv_qa": 0.1,
    "figure_qa": 0.1,
    "plot_qa": 0.2,
    "cosyn_chart_exp": 0.25,
    "cosyn_document": 0.25,
    "cosyn_table_exp": 0.25,
    "cosyn_diagram_exp": 1.1,  # takes AI2D's 0.6
    "cosyn_music_exp": 0.1,
    "cosyn_chemical_exp": 0.1,
    # Math / science
    "tabwmp_da": 0.46,
    "science_qa_img": 0.36,
    "cosyn_math_exp": 0.2,
    # Multi-image
    "correction_qa_multi_only_max5": 5.6,
    "mantis_instruct_llava_665k_multi_multi_only": 5.0,
    "mantis_instruct_nlvr2_multi_only": 4.2,  # takes spot-the-diff's 0.7
    "mantis_instruct_spot-the-diff_multi_only": 0.8,  # 24 -> 13 passes over 7.5k rows
    # Pointing / counting (Molmo3 V2)
    "pixmo_points_v2": 10.0,
    "pixmo_count_v2": 3.5,
    "cosyn_point_v2": 2.5,
    "gui_syn_points": 1.0,
    "pixmo_multi_points_v2": 5.2,
    # Spatial / multi-view / embodied
    "mvp_2d": 7.0,
    "spatial_corpus_v3": 1.5,
    "er_robopoint": 2.5,
    "er_refspatial": 5.0,
    "er_spatial_qa": 1.2,
    "er_traces": 0.4,
    "affordance_hova": 0.68,
    "affordance_reasonaff": 0.12,
    "er_fit_yesno": 0.3,
    "er_dopoints_mcq": 0.1,
    # Video as frames
    "robovqa_star_frames": 1.2,
    "egoplan_frames": 0.5,
    "evud_frames": 0.8,
    "star_frames": 1.0,
}

TOKEN_SHARES: Dict[str, float] = {
    **_BASE_SHARES,
    **{
        name: 7.0 * share / sum(_MULTIDOC_V1_TOKENS.values())
        for name, share in _MULTIDOC_V1_TOKENS.items()
    },
    **{
        name: OCR_REPLAY_SHARE * loss / sum(_OCR_V6_LOSS.values())
        for name, loss in _OCR_V6_LOSS.items()
    },
}
"""Percent of the image-data tokens each v4 source takes; they sum to 100."""

SOURCES: Tuple[str, ...] = tuple(TOKEN_SHARES)

V1_SOURCES: Tuple[str, ...] = tuple(
    name for name in SOURCES if name in v1.KEPT and name not in v1.DROPPED
)
"""v4 sources built exactly as in v1 (only their share changes)."""

PENDING_PORT: Tuple[str, ...] = ()
"""Molmo3 sources with no OLMo-core loader yet."""

_GROUP_OF: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("captions", ("pixmo_cap_qa_as_user_qa", "pixmo_ask_model_anything", "pixmo_cap")),
    (
        "general_vqa",
        ("coco_2014_vqa_multi", "tally_qa", "a_okvqa_mc", "a_okvqa_da", "okvqa", "pixmo_clocks"),
    ),
    (
        "doc_qa",
        (
            "doc_qa",
            "text_vqa",
            "chart_qa_weighted",
            "st_qa",
            "info_qa",
            "ai2_diagram_v2_mix_transparent",
            "dv_qa",
            "figure_qa",
            "plot_qa",
            "cosyn_chart_exp",
            "cosyn_document",
            "cosyn_table_exp",
            "cosyn_diagram_exp",
            "cosyn_music_exp",
            "cosyn_chemical_exp",
        ),
    ),
    ("math", ("tabwmp_da", "science_qa_img", "cosyn_math_exp")),
    (
        "multi_image",
        (
            "correction_qa_multi_only_max5",
            "mantis_instruct_llava_665k_multi_multi_only",
            "mantis_instruct_nlvr2_multi_only",
            "mantis_instruct_spot-the-diff_multi_only",
            *_MULTIDOC_V1_TOKENS,
        ),
    ),
    (
        "pointing",
        (
            "pixmo_points_v2",
            "pixmo_count_v2",
            "cosyn_point_v2",
            "gui_syn_points",
            "pixmo_multi_points_v2",
        ),
    ),
    (
        "spatial",
        (
            "mvp_2d",
            "spatial_corpus_v3",
            "er_robopoint",
            "er_refspatial",
            "er_spatial_qa",
            "er_traces",
            "affordance_hova",
            "affordance_reasonaff",
            "er_fit_yesno",
            "er_dopoints_mcq",
        ),
    ),
    ("ocr_replay", OCR_REPLAY),
    ("video_frames", ("robovqa_star_frames", "egoplan_frames", "evud_frames", "star_frames")),
)

GROUPS: Dict[str, str] = {name: group for group, names in _GROUP_OF for name in names}
"""Each source's group, for reporting."""

_V4_MEAN_TOKENS: Dict[str, float] = {
    "dv_qa": 1120.3,  # n=400
    "figure_qa": 1190.8,  # n=400
    "plot_qa": 6974.7,  # n=400
    "cosyn_chart_exp": 1963.4,  # n=400
    "cosyn_document": 1383.0,  # n=400
    "cosyn_table_exp": 1910.7,  # n=400
    "cosyn_diagram_exp": 1810.9,  # n=400
    "cosyn_music_exp": 1534.3,  # n=400
    "cosyn_chemical_exp": 1390.4,  # n=400
    "cosyn_math_exp": 1474.1,  # n=400
    "pixmo_points_v2": 1614.4,  # n=400
    "pixmo_count_v2": 1501.4,  # n=400
    "cosyn_point_v2": 1660.6,  # n=400
    "gui_syn_points": 2796.0,  # n=400
    "pixmo_multi_points_v2": 2970.9,  # n=800
    "mvp_2d": 2689.3,  # n=1000
    "spatial_corpus_v3": 1641.8,  # n=1000
    "er_robopoint": 860.5,  # n=400
    "er_refspatial": 1605.8,  # n=400
    "er_spatial_qa": 854.8,  # n=600
    "er_traces": 1077.6,  # n=400
    "affordance_hova": 992.9,  # n=400
    "affordance_reasonaff": 845.5,  # n=400
    "er_fit_yesno": 854.9,  # n=400
    "er_dopoints_mcq": 1147.9,  # n=400
    "robovqa_star_frames": 3414.6,  # n=400
    "egoplan_frames": 3202.7,  # n=400
    "evud_frames": 3585.3,  # n=500
    "star_frames": 3490.4,  # n=500
    "olmocr_documents": 1769.0,  # n=600
    "olmocr_books": 1747.9,  # n=600
    "olmocr_loc_transcripts": 1410.5,  # n=600
    "olmocr_national_archives": 1382.3,  # n=600
    "text_rich_chart": 1329.3,  # n=400
    "text_rich_diagram": 1364.4,  # n=400
    "text_rich_doc": 1394.6,  # n=400
    "text_rich_graphic": 1055.8,  # n=400
    "text_rich_table": 1425.0,  # n=400
    "textocr": 1173.3,  # n=400
    "nvidia_synth_en": 1264.3,  # n=400
    "synth_receipts_en": 1209.0,  # n=400
}
"""Mean tokens per example of the non-v1 sources: the full encoded example in the ``olmo35``
layout, image tokens included, as v1 measured it. Measured 2026-12-16 with
``src/scripts/olmo35_sft_mm_probe.py --mixture v4`` (n random rows per source as listed, seed 0,
epoch 0, the text SFT tokenizer ``allenai/dolma2-tokenizer-olmo35@8b97170`` with the think tags
promoted). The pointing sources include :data:`POINTING_HIGH_RES` and CoSyn's audit filter.
EVUD and STAR were measured on the rows whose frames were extracted at the time (about 19% and
14%, from uniformly strided extraction shards; every example is 8 frames, 3,280 image tokens).
Receipt ``/weka/oe-training-default/jasonr/mmsft-v4-data/probe-v4/probe.json``."""

_V4_MEAN_LOSS_WEIGHTS: Dict[str, float] = {
    "dv_qa": 36.65,
    "figure_qa": 39.57,
    "plot_qa": 836.08,
    "cosyn_chart_exp": 458.63,
    "cosyn_document": 58.89,
    "cosyn_table_exp": 444.87,
    "cosyn_diagram_exp": 346.1,
    "cosyn_music_exp": 269.09,
    "cosyn_chemical_exp": 281.32,
    "cosyn_math_exp": 393.68,
    "pixmo_points_v2": 59.35,
    "pixmo_count_v2": 6.96,
    "cosyn_point_v2": 16.7,
    "gui_syn_points": 67.53,
    "pixmo_multi_points_v2": 27.84,
    "mvp_2d": 24.37,
    "spatial_corpus_v3": 20.73,
    "er_robopoint": 4.09,
    "er_refspatial": 38.67,
    "er_spatial_qa": 5.24,
    "er_traces": 8.23,
    "affordance_hova": 6.96,
    "affordance_reasonaff": 7.7,
    "er_fit_yesno": 4.28,
    "er_dopoints_mcq": 3.0,
    "robovqa_star_frames": 9.24,
    "egoplan_frames": 6.07,
    "evud_frames": 52.86,
    "star_frames": 15.74,
    "olmocr_documents": 684.23,
    "olmocr_books": 512.47,
    "olmocr_loc_transcripts": 250.15,
    "olmocr_national_archives": 276.45,
    "text_rich_chart": 185.72,
    "text_rich_diagram": 211.4,
    "text_rich_doc": 268.34,
    "text_rich_graphic": 163.39,
    "text_rich_table": 269.87,
    "textocr": 56.99,
    "nvidia_synth_en": 200.38,
    "synth_receipts_en": 160.59,
}
"""Mean summed ``loss_masks`` per example (the mixture's ``mean_loss_weight``) of the non-v1
sources, same probe as :data:`_V4_MEAN_TOKENS`."""

MEAN_TOKENS: Dict[str, float] = {
    **{name: v1.MEAN_TOKENS[name] for name in V1_SOURCES},
    **_V4_MEAN_TOKENS,
}
"""Mean tokens per example in the olmo35 layout for every v4 source: the v1 sources carry v1's
128-row measurement (2026-11-11), the rest :data:`_V4_MEAN_TOKENS` (2026-12-16)."""

MEAN_LOSS_WEIGHTS: Dict[str, float] = {
    **{name: v1.MEAN_LOSS_WEIGHTS[name] for name in V1_SOURCES},
    **_V4_MEAN_LOSS_WEIGHTS,
}
"""Mean summed loss weight per example, same probes and coverage as :data:`MEAN_TOKENS`."""


VARIANTS: Tuple[str, ...] = ("base", "hires")
"""Variants of the v4 mixture. ``base`` is H306's v4; ``hires`` (H309) draws 30% of the examples
of :data:`DOC_OCR_HIGH_RES` at up to :data:`HIGH_RES_MAX_CROPS` crops, at the same token shares."""

DOC_OCR_P_HIGH_RES = 0.30
"""``p_high_res`` of the ``hires`` variant on :data:`DOC_OCR_HIGH_RES` (the pointing rate,
:data:`POINTING_HIGH_RES`, and Rustin's mid-training ``high_res_share``)."""

DOC_OCR_HIGH_RES: Tuple[str, ...] = (
    *(name for name in SOURCES if GROUPS[name] == "doc_qa"),
    *OCR_REPLAY,
)
"""The document and chart QA sources and the OCR replay: the sources the ``hires`` variant draws
at high resolution."""

_HIRES_MEAN_TOKENS: Dict[str, float] = {
    "ai2_diagram_v2_mix_transparent": 869.8,  # n=400
    "chart_qa_weighted": 1055.0,  # n=400
    "cosyn_chart_exp": 2472.9,  # n=400
    "cosyn_chemical_exp": 1437.0,  # n=400
    "cosyn_diagram_exp": 2214.6,  # n=400
    "cosyn_document": 1825.7,  # n=400
    "cosyn_music_exp": 1689.9,  # n=400
    "cosyn_table_exp": 2168.8,  # n=400
    "doc_qa": 1659.5,  # n=400
    "dv_qa": 1120.3,  # n=400
    "figure_qa": 1190.8,  # n=400
    "info_qa": 1622.2,  # n=400
    "nvidia_synth_en": 1468.0,  # n=400
    "olmocr_books": 2134.8,  # n=600
    "olmocr_documents": 2184.9,  # n=600
    "olmocr_loc_transcripts": 1821.1,  # n=600
    "olmocr_national_archives": 1833.0,  # n=600
    "plot_qa": 7151.4,  # n=400
    "st_qa": 678.1,  # n=400
    "synth_receipts_en": 1269.6,  # n=400
    "text_rich_chart": 1750.9,  # n=400
    "text_rich_diagram": 1707.9,  # n=400
    "text_rich_doc": 1870.0,  # n=400
    "text_rich_graphic": 1129.3,  # n=400
    "text_rich_table": 1835.3,  # n=400
    "text_vqa": 1280.7,  # n=400
    "textocr": 1333.2,  # n=400
}
"""Mean tokens per example of :data:`DOC_OCR_HIGH_RES` under the ``hires`` variant
(``src/scripts/olmo35_sft_mm_probe.py --mixture v4 --variant hires``, 2026-12-17, seed 0, epoch 0,
400 rows per source and 600 for olmOCR; receipt
``/weka/oe-training-default/jasonr/mmsft-v4-data/probe-v4-hires/probe.json``)."""


def _check_variant(variant: str) -> None:
    if variant not in VARIANTS:
        raise ValueError(f"unknown v4 variant {variant!r}; expected one of {VARIANTS}")


def mean_tokens(variant: str = "base") -> Dict[str, float]:
    """Measured mean tokens per example of every source under ``variant``: :data:`MEAN_TOKENS`,
    with the ``hires`` measurements in place of the base ones for :data:`DOC_OCR_HIGH_RES`. A
    high-res source without a ``hires`` measurement is left out, so
    :func:`missing_mean_tokens` reports it."""
    _check_variant(variant)
    if variant == "base":
        return dict(MEAN_TOKENS)
    out = {n: v for n, v in MEAN_TOKENS.items() if n not in DOC_OCR_HIGH_RES}
    out.update(_HIRES_MEAN_TOKENS)
    return out


def mean_loss_weights(variant: str = "base") -> Dict[str, float]:
    """Mean summed loss weight per example under ``variant``: :data:`MEAN_LOSS_WEIGHTS` for every
    variant. A high-res draw changes an example's image crops, not its answer text, so the loss
    weight per example is unchanged (the ``hires`` probe reproduces the OCR sources' weights
    exactly; its readings of the academic sources differ from the 128-row v1 probe by sampling
    noise only, and are not used so that only the crop draw differs between the variants)."""
    _check_variant(variant)
    return dict(MEAN_LOSS_WEIGHTS)


def missing_mean_tokens(mean_tokens: Optional[Mapping[str, float]] = None) -> Tuple[str, ...]:
    """The v4 sources with no mean-token measurement in ``mean_tokens`` (default
    :data:`MEAN_TOKENS`)."""
    means = MEAN_TOKENS if mean_tokens is None else mean_tokens
    return tuple(name for name in SOURCES if name not in means)


def expected_tokens(dose_tokens: float = C18_DOSE_TOKENS) -> Dict[str, float]:
    """Image-data tokens each v4 source contributes at ``dose_tokens``."""
    return {name: dose_tokens * share / 100.0 for name, share in TOKEN_SHARES.items()}


def expected_examples(
    dose_tokens: float = C18_DOSE_TOKENS,
    *,
    mean_tokens: Optional[Mapping[str, float]] = None,
) -> Dict[str, float]:
    """Expected examples each v4 source contributes at ``dose_tokens`` image-data tokens: its
    token share of the dose over its mean tokens per example. Pass the result as the mixture's
    ``visual_example_weights``.

    :raises ValueError: If a source has no mean-token measurement.
    """
    means = MEAN_TOKENS if mean_tokens is None else mean_tokens
    missing = missing_mean_tokens(means)
    if missing:
        raise ValueError(
            f"no mean-token measurement for {len(missing)} v4 sources {list(missing)}; "
            "run src/scripts/olmo35_sft_mm_probe.py on them first"
        )
    return {name: tokens / means[name] for name, tokens in expected_tokens(dose_tokens).items()}


def visual_loss_mass(
    dose_tokens: float = C18_DOSE_TOKENS,
    *,
    mean_tokens: Optional[Mapping[str, float]] = None,
    mean_loss_weights: Optional[Mapping[str, float]] = None,
) -> float:
    """Expected summed loss weight of the image data at ``dose_tokens`` (see
    :func:`.olmo35_sft_mm_v1.visual_loss_mass`)."""
    weights = MEAN_LOSS_WEIGHTS if mean_loss_weights is None else mean_loss_weights
    examples = expected_examples(dose_tokens, mean_tokens=mean_tokens)
    return sum(n * weights[name] for name, n in examples.items())


MMSFT_V4_DATA = "/weka/oe-training-default/jasonr/mmsft-v4-data"
"""The copied v4 data tree (the copy manifests' ``dest_subpath`` layout); TPU pods mount its GCS
mirror at this path."""


def data_root_overrides(name: str, data_root: str = MMSFT_V4_DATA) -> Dict[str, Any]:
    """Config fields that point source ``name`` at a copy of the v4 data laid out under
    ``data_root`` as the copy manifests say. Empty for sources that read only the shared corpora
    (``MOLMO_DATA_DIR`` and the other trees they already name).

    :param name: A key of :data:`TOKEN_SHARES`.
    :param data_root: Root of the copied tree.
    """
    from os.path import join

    if name in ER_SOURCES:
        out: Dict[str, Any] = dict(er_data_root=join(data_root, "er"))
        if name == "er_dopoints_mcq":
            out["dopoints_root"] = join(data_root, "er", "dopoint-mcq")
        return out
    if name in ("affordance_hova", "affordance_reasonaff"):
        return dict(data_root=join(data_root, "affordance", "points_train"))
    if name in ("robovqa_star_frames", "egoplan_frames"):
        return dict(root=join(data_root, "er15_qa"), holdout_dir=join(data_root, "er15_holdouts"))
    if name == "evud_frames":
        return dict(evud_home=join(data_root, "evud"), frames_root=join(data_root, "frames"))
    if name == "star_frames":
        return dict(star_home=join(data_root, "star"), frames_root=join(data_root, "frames"))
    if name == "spatial_corpus_v3":
        return dict(data_root=join(data_root, "spatial_corpus_v3"))
    if name == "mvp_2d":
        from olmo_core.data.multimodal.multi_view_point import mvp_copied_tree_paths

        return mvp_copied_tree_paths(join(data_root, "mvp"))
    return {}


def build_source_config(
    name: str,
    *,
    seed: int = 0,
    token_ids: Molmo2TokenIds = OLMO35_TOKEN_IDS,
    max_sequence_length: int = v1.SEQUENCE_LENGTH,
    data_root: Optional[str] = None,
    variant: str = "base",
) -> Config:
    """The config of one v4 source in the ``olmo35`` layout.

    :param name: A key of :data:`TOKEN_SHARES`.
    :param seed: Dataset seed.
    :param token_ids: Image token IDs (the mixture overwrites them with the model's).
    :param max_sequence_length: The mixture's sequence length.
    :param data_root: Read the sources that have a copy in the v4 data tree from the copy under
        this root (:func:`data_root_overrides`, e.g. :data:`MMSFT_V4_DATA`) instead of their
        original locations. ``None`` keeps each loader's defaults.
    :param variant: One of :data:`VARIANTS`. ``hires`` sets ``p_high_res`` to
        :data:`DOC_OCR_P_HIGH_RES` (and ``high_res_max_crops`` to :data:`HIGH_RES_MAX_CROPS` where
        the config has it) on :data:`DOC_OCR_HIGH_RES`; every other source is built as in ``base``.

    :raises KeyError: If ``name`` is not a v4 source.
    :raises NotImplementedError: If the source's loader is not ported yet (:data:`PENDING_PORT`).
    """
    _check_variant(variant)
    config = _build_source_config(
        name, seed=seed, token_ids=token_ids, max_sequence_length=max_sequence_length
    )
    if variant == "hires" and name in DOC_OCR_HIGH_RES:
        if not hasattr(config, "p_high_res"):
            raise AttributeError(f"{type(config).__name__} has no field 'p_high_res'")
        setattr(config, "p_high_res", DOC_OCR_P_HIGH_RES)
        if hasattr(config, "high_res_max_crops"):
            setattr(config, "high_res_max_crops", HIGH_RES_MAX_CROPS)
    if data_root is not None:
        for field_name, value in data_root_overrides(name, data_root).items():
            if not hasattr(config, field_name):
                raise AttributeError(f"{type(config).__name__} has no field {field_name!r}")
            setattr(config, field_name, value)
    return config


# image_source_plan's mean_tokens / mean_loss_weights parameters shadow these functions.
_variant_mean_tokens = mean_tokens
_variant_mean_loss_weights = mean_loss_weights


@dataclass(frozen=True)
class ImageSourcePlan:
    """One v4 source as a training run uses it: its config and its share of the image loss."""

    config: Config
    """The source config (:func:`build_source_config`)."""
    loss_mass: float
    """Expected examples at the dose times the mean loss weight: the source's (unnormalized)
    target loss mass, so the mixture draws the expected examples."""
    mean_loss_weight: float
    mean_tokens: float
    examples: float


def image_source_plan(
    dose_tokens: float,
    *,
    max_sequence_length: int = v1.SEQUENCE_LENGTH,
    data_root: Optional[str] = MMSFT_V4_DATA,
    seed: int = 0,
    variant: str = "base",
    mean_tokens: Optional[Mapping[str, float]] = None,
    mean_loss_weights: Optional[Mapping[str, float]] = None,
) -> Dict[str, ImageSourcePlan]:
    """The v4 image data of a run at ``dose_tokens``: every source's config and loss mass.

    The one definition of the v4 mixture that both SFT paths train: the GPU recipe
    (:func:`olmo_core.internal.olmo35_mm_sft.stage2_v4_image_sources`, ``image_data="stage2_v4"``)
    and the TPU path (MaxText's ``make_small_mm_image_config.py --mixture v4``, which writes the
    configs and normalized masses into its OLMo-core mixture JSON). A change to a source (e.g. its
    prompt family) therefore reaches both.

    :param data_root: The copied v4 data tree (:func:`data_root_overrides`); ``None`` keeps each
        loader's defaults.
    :param variant: One of :data:`VARIANTS` (``hires``: H309's 24-crop document/OCR draws).
    :param mean_tokens: Mean tokens per example (default :func:`mean_tokens` of ``variant``).
    :param mean_loss_weights: Mean loss weight per example (default :func:`mean_loss_weights` of
        ``variant``).

    :raises ValueError: If a source has no mean-token or mean-loss-weight measurement.
    """
    _check_variant(variant)
    tokens = _variant_mean_tokens(variant) if mean_tokens is None else mean_tokens
    weights = _variant_mean_loss_weights(variant) if mean_loss_weights is None else mean_loss_weights
    missing = [name for name in SOURCES if name not in weights]
    if missing:
        raise ValueError(f"no mean-loss-weight measurement for {len(missing)} v4 sources {missing}")
    examples = expected_examples(dose_tokens, mean_tokens=tokens)
    return {
        name: ImageSourcePlan(
            config=build_source_config(
                name,
                seed=seed,
                max_sequence_length=max_sequence_length,
                data_root=data_root,
                variant=variant,
            ),
            loss_mass=examples[name] * weights[name],
            mean_loss_weight=float(weights[name]),
            mean_tokens=float(tokens[name]),
            examples=examples[name],
        )
        for name in SOURCES
    }


def _build_source_config(
    name: str,
    *,
    seed: int,
    token_ids: Molmo2TokenIds,
    max_sequence_length: int,
) -> Config:
    if name not in TOKEN_SHARES:
        raise KeyError(f"{name} is not a v4 source")
    if name in PENDING_PORT:
        raise NotImplementedError(f"v4 source {name} has no OLMo-core loader yet")
    common: Dict[str, Any] = dict(seed=seed, token_ids=token_ids, message_format="olmo35")
    if name in V1_SOURCES:
        return v1.build_source_config(
            name, seed=seed, token_ids=token_ids, max_sequence_length=max_sequence_length
        )
    if name in RESTORED_ACADEMIC:
        from olmo_core.data.multimodal.academic_dataset import AcademicDatasetConfig

        from .image_only_v9 import get_image_only_v9_source

        src = get_image_only_v9_source(name)
        if src is None:
            raise KeyError(f"{name} is not an image_only_v9 source")
        return AcademicDatasetConfig(name=name, message_weight=src.message_weight, **common)
    if name in OCR_REPLAY:
        return _ocr_replay_config(name, max_sequence_length=max_sequence_length, **common)
    if name in ER_SOURCES:
        return _er_config(name, max_sequence_length=max_sequence_length, **common)
    if name in AFFORDANCE_SOURCES:
        return _affordance_config(name, max_sequence_length=max_sequence_length, **common)
    if name in FRAME_SOURCES:
        return _frames_config(name, max_sequence_length=max_sequence_length, **common)
    if name == "mvp_2d":
        # Release MVP legs use the normal multi-image path (8 crops per view, at most 8 views)
        # and the group weight 0.2 * 2.284 (the config's default); the 3-D legs are excluded.
        from olmo_core.data.multimodal.multi_view_point import (
            MultiViewPoint2DMixtureDatasetConfig,
        )

        return MultiViewPoint2DMixtureDatasetConfig(
            max_crops=8,
            max_images=8,
            loss_token_weighting="none",
            max_sequence_length=max_sequence_length,
            **common,
        )
    if name == "spatial_corpus_v3":
        from olmo_core.data.multimodal.spatial_corpus_v3 import (
            SpatialCorpusV3DatasetConfig,
        )

        return SpatialCorpusV3DatasetConfig(max_sequence_length=max_sequence_length, **common)
    return _pointing_v2_config(name, max_sequence_length=max_sequence_length, **common)


ER_SOURCES: Tuple[str, ...] = (
    "er_robopoint",
    "er_refspatial",
    "er_spatial_qa",
    "er_traces",
    "er_fit_yesno",
    "er_dopoints_mcq",
)
"""Molmo3 er_v8 image legs (:mod:`olmo_core.data.multimodal.er_datasets`)."""

ER_POINT_MESSAGE_WEIGHT = 0.2 * 0.73
"""Release weight of the ER point legs (grounding 0.2 times the er group's 0.73)."""

AFFORDANCE_SOURCES: Tuple[str, ...] = (
    "affordance_hova",
    "affordance_reasonaff",
    "pixmo_multi_points_v2",
)
"""Affordance points and PixMo multi-image points V2."""

AFFORDANCE_MESSAGE_WEIGHT = 0.2 * 1.78
"""Release weight of the affordance group (grounding 0.2 times its replay_v9 scale 1.78)."""


def _er_config(name: str, *, max_sequence_length: int, **common) -> Config:
    from olmo_core.data.multimodal import er_datasets as er

    kw: Dict[str, Any] = dict(max_sequence_length=max_sequence_length, **common)
    if name == "er_robopoint":
        return er.ErRoboPointDatasetConfig(message_weight=ER_POINT_MESSAGE_WEIGHT, **kw)
    if name == "er_refspatial":
        return er.ErRefSpatialDatasetConfig(message_weight=ER_POINT_MESSAGE_WEIGHT, **kw)
    if name == "er_traces":
        return er.ErTracesDatasetConfig(message_weight=ER_POINT_MESSAGE_WEIGHT, **kw)
    if name == "er_spatial_qa":
        return er.ErSpatialQaDatasetConfig(**kw)
    if name == "er_fit_yesno":
        return er.ErFitYesNoDatasetConfig(**kw)
    if name == "er_dopoints_mcq":
        return er.DoPointsMcqDatasetConfig(**kw)
    raise KeyError(name)


def _affordance_config(name: str, *, max_sequence_length: int, **common) -> Config:
    from olmo_core.data.multimodal.affordance import AffordancePointsDatasetConfig
    from olmo_core.data.multimodal.multi_image_datasets import (
        PixMoMultiPointsDatasetConfig,
    )

    kw: Dict[str, Any] = dict(
        max_crops=8,
        max_sequence_length=max_sequence_length,
        loss_token_weighting="none",
        **common,
    )
    if name == "affordance_hova":
        return AffordancePointsDatasetConfig(
            subset="hova", bare_prompt_rate=0.5, message_weight=AFFORDANCE_MESSAGE_WEIGHT, **kw
        )
    if name == "affordance_reasonaff":
        return AffordancePointsDatasetConfig(
            subset="reasonaff", message_weight=AFFORDANCE_MESSAGE_WEIGHT, **kw
        )
    if name == "pixmo_multi_points_v2":
        return PixMoMultiPointsDatasetConfig(version="v2", message_weight=0.2, **kw)
    raise KeyError(name)


FRAME_SOURCES: Tuple[str, ...] = (
    "robovqa_star_frames",
    "egoplan_frames",
    "evud_frames",
    "star_frames",
)
"""Video sources as up to 8 still frames (:mod:`olmo_core.data.multimodal.video_frames`)."""


def _frames_config(name: str, *, max_sequence_length: int, **common) -> Config:
    from olmo_core.data.multimodal import video_frames as vf

    kw: Dict[str, Any] = dict(max_sequence_length=max_sequence_length, **common)
    if name == "robovqa_star_frames":
        return vf.Er15QaFramesDatasetConfig(subset="robovqa_star", yes_fraction=0.5, **kw)
    if name == "egoplan_frames":
        return vf.Er15QaFramesDatasetConfig(subset="egoplan", **kw)
    if name == "evud_frames":
        return vf.EvudFramesDatasetConfig(**kw)
    if name == "star_frames":
        return vf.StarFramesDatasetConfig(**kw)
    raise KeyError(name)


def _ocr_replay_config(name: str, *, max_sequence_length: int, **common) -> Config:
    from pathlib import Path

    from olmo_core.data.multimodal.mixtures.ocr import (
        OCR_TAR_SOURCES,
        OLMOCR_MIX_SOURCES,
        TEXT_RICH_SOURCES,
    )
    from olmo_core.data.multimodal.ocr_caption_tars import OcrCaptionTarsDatasetConfig
    from olmo_core.data.multimodal.olmocr import OlmOcrMixDatasetConfig
    from olmo_core.data.multimodal.paths import OE_ENCODER_DATA
    from olmo_core.data.multimodal.synthetic_ocr import (
        NvidiaSynthOcrDatasetConfig,
        SyntheticReceiptsDatasetConfig,
    )
    from olmo_core.data.multimodal.text_rich_caption import TextRichCaptionDatasetConfig

    ocr: Dict[str, Any] = dict(
        max_crops=8,
        max_sequence_length=max_sequence_length,
        loss_token_weighting="none",
        prompt_style="instruction",
        **common,
    )
    if name in OLMOCR_MIX_SOURCES:
        return OlmOcrMixDatasetConfig(subset=OLMOCR_MIX_SOURCES[name], **ocr)
    if name in TEXT_RICH_SOURCES:
        # One caption level per example: a replay reminder, not stage 1's three-branch rows.
        return TextRichCaptionDatasetConfig(
            category=TEXT_RICH_SOURCES[name], annotation_sampling="one", **ocr
        )
    if name == "textocr":
        tar = OCR_TAR_SOURCES["textocr"]
        return OcrCaptionTarsDatasetConfig(
            dataset_path=str(Path(OE_ENCODER_DATA) / tar.relpath),
            style=tar.style,
            strip_text_tags=tar.strip_text_tags,
            **ocr,
        )
    if name == "nvidia_synth_en":
        return NvidiaSynthOcrDatasetConfig(**ocr)
    if name == "synth_receipts_en":
        return SyntheticReceiptsDatasetConfig(**ocr)
    raise KeyError(name)


HIGH_RES_MAX_CROPS = 24
"""Crop budget of a high-res draw (mm_olmo ``max_high_res_crops=24``, ``chrisc_v4`` onward)."""

POINTING_HIGH_RES: Dict[str, float] = {
    "pixmo_points_v2": 0.30,
    "pixmo_count_v2": 0.30,
    "cosyn_point_v2": 0.30,
    "gui_syn_points": 1.0,
}
"""``p_high_res`` per pointing source, from mm_olmo ``release_stage2`` (main ``56751718``):
``_pointing`` gives the ``stage1_pointing`` legs ``override_p_high_res=pointing_p_high_res`` (0.30)
and the synthetic GUI points ``override_p_high_res=1.0``; ``pixmo_multipoint`` has
``multipoint_p_high_res=None`` (no high-res), so ``pixmo_multi_points_v2`` is not listed."""


def _pointing_v2_config(name: str, *, max_sequence_length: int, **common) -> Config:
    from olmo_core.data.multimodal.gui_syn import GuiSynDatasetConfig
    from olmo_core.data.multimodal.pixmo_points import (
        COSYN_POINT_V2_PATH,
        CoSynPointDatasetConfig,
    )
    from olmo_core.data.multimodal.pixmo_points_v2 import (
        SFT_PROMPT_FAMILY,
        PixMoCountV2DatasetConfig,
        PixMoPointsV2DatasetConfig,
    )

    # SFT prompt family on the V2 loaders (their default is stage 1's ``point_count: <label>``,
    # which taught counting only behind that tag: H306, v4 CountBench 2.45 vs 89.18 tagged).
    # Molmo3 stage 2 formats these sources with its global ``uber_model_v2`` formatter.
    # Molmo3 stage-2 ``stage1_pointing``: audit-filtered, a quarter of the paired negatives,
    # grounding message weight 0.2, high-res crops (:data:`POINTING_HIGH_RES`) (mm_olmo
    # ``train_molmo3_stage2.py``, ``release_stage2``).
    pointing: Dict[str, Any] = dict(
        max_crops=8,
        p_high_res=POINTING_HIGH_RES[name],
        high_res_max_crops=HIGH_RES_MAX_CROPS,
        max_sequence_length=max_sequence_length,
        loss_token_weighting="none",
        message_weight=0.2,
        **common,
    )
    if name == "pixmo_points_v2":
        return PixMoPointsV2DatasetConfig(
            p_paired_negatives=0.25,
            n_easy_samples=2,
            filter_audit=True,
            **SFT_PROMPT_FAMILY,
            **pointing,
        )
    if name == "pixmo_count_v2":
        return PixMoCountV2DatasetConfig(filter_audit=True, **SFT_PROMPT_FAMILY, **pointing)
    if name == "cosyn_point_v2":
        return CoSynPointDatasetConfig(
            dataset_path=COSYN_POINT_V2_PATH, filter_audit=True, **pointing
        )
    if name == "gui_syn_points":
        return GuiSynDatasetConfig(**SFT_PROMPT_FAMILY, **pointing)
    raise KeyError(name)
