"""Default visual sources for bridge, perception, and joint alignment."""

from __future__ import annotations

import hashlib
from math import isfinite
from pathlib import Path
from typing import Any, Callable, Collection, Sequence

from olmo_core.config import Config
from olmo_core.data.multimodal.pixmo_cap import PixMoCapDatasetConfig
from olmo_core.exceptions import OLMoConfigurationError

DEFAULT_ALIGNMENT_ARTIFACT_ROOT = (
    "/weka/oe-training-default/rustin/experiments/vision-moe/vision-alignment/artifacts"
)

ALIGNMENT_LOSS_TARGETS: dict[str, dict[str, float]] = {
    "bridge": {"pixmo_caption": 0.70, "pixmo_transcript": 0.30},
    "perception": {
        "pixmo_caption": 0.45,
        "pixmo_transcript": 0.20,
        "pixmo_points_basic": 0.10,
        "pixmo_points_high_frequency": 0.02,
        "cosyn_point": 0.03,
        "ocr_document": 0.10,
        "scalar_count": 0.05,
        "audited_alignment": 0.05,
    },
    "joint": {
        "native_text_replay": 0.35,
        "pixmo_caption": 0.28,
        "pixmo_transcript": 0.12,
        "pixmo_points_basic": 0.05,
        "pixmo_points_high_frequency": 0.01,
        "cosyn_point": 0.02,
        "ocr_document": 0.08,
        "count_numeric": 0.04,
        "audited_alignment": 0.05,
    },
}

ALIGNMENT_MEAN_LOSS_WEIGHTS: dict[str, dict[str, float]] = {
    "bridge": {
        "pixmo_caption": 28.504544186405838,
        "pixmo_transcript": 29.699449828243814,
    },
    "perception": {
        "audited_alignment": 18.696413921716157,
        "cosyn_point": 19.90814993873937,
        "ocr_document": 4.103901697322726,
        "pixmo_caption": 28.26835112122353,
        "pixmo_points_basic": 33.4985158557829,
        "pixmo_points_high_frequency": 27.439346029539593,
        "pixmo_transcript": 29.593976828677114,
        "scalar_count": 3.464101552963257,
    },
    "joint": {
        "audited_alignment": 18.266647445358103,
        "cosyn_point": 20.201689065172104,
        "count_numeric": 3.464101552963257,
        "native_text_replay": 8191.0,
        "ocr_document": 4.189212302095257,
        "pixmo_caption": 29.160138869367074,
        "pixmo_points_basic": 33.28980797799886,
        "pixmo_points_high_frequency": 28.820370947258198,
        "pixmo_transcript": 29.65188992714684,
    },
}
"""Loss-weight calibration at 8,192 tokens for each phase.

Bridge and perception were remeasured on 2026-11-02 with ``tokenizer.json``'s split
(:attr:`~olmo_core.data.multimodal.alignment.MultimodalMixtureConfig.tokenizer_json_split`);
the earlier GPT2Tokenizer split gave means up to 1.1% higher. The joint entries are unchanged:
today's builder no longer reproduces them even with the earlier split (it builds perception's
sources), so they predate the current code."""

ALIGNMENT_ONE_ANNOTATION_MEAN_LOSS_WEIGHTS: dict[str, dict[str, float]] = {
    "perception": {
        "cosyn_point": 9.248663923586719,
        "pixmo_points_basic": 9.417051777942106,
        "pixmo_points_high_frequency": 18.28113580151694,
    },
    "joint": {
        "cosyn_point": 9.248663923586719,
        "pixmo_points_basic": 9.417051777942106,
        "pixmo_points_high_frequency": 18.28113580151694,
    },
}
"""Calibration at 8,192 tokens of the multi-annotation sources when each example keeps one
sampled annotation (``annotation_sampling="one"``, used for language models with document
boundaries). The other sources keep :data:`ALIGNMENT_MEAN_LOSS_WEIGHTS`. Remeasured 2026-11-02 with
``tokenizer.json``'s split (at most 0.1% lower than with the earlier split)."""

ALIGNMENT_ARTIFACT_MANIFESTS: dict[str, str] = {
    "pixmo-cap-content-disjoint-v1/build-state.json": (
        "31a03bc22d2a2bfb04ac1d4a1d0b0626879cf05e269f2e1bd63679102f7acb72"
    ),
    "pixmo-cap-content-disjoint-v1/vision-alignment-validation-manifest.json": (
        "83cb9594648952c53d3ad042605a2e099e6a1e04bb24fed18625c1db53452d42"
    ),
    "perception-provenance-v2/build-state.json": (
        "23e2970fed5805f20a9acf13cb088a22723d1469dc52810fc4be1c9b500442fa"
    ),
    "perception-provenance-v2/vision-alignment-perception-provenance.json": (
        "73cb3920676db5e16d789f7257800dcb44b2553b6463cff81beb740213d921e2"
    ),
    "finevision-materialization-v1/build-plan.json": (
        "c074b71c1c234cb92d0f3d8b2c83b6dadb2eef13a672b92dc8cca33158d74ea0"
    ),
    "finevision-materialization-v1/vision-alignment-finevision-materialization.json": (
        "1436ad9d3f67d4e66a4f6e8e5f02c16a074af4707062ea28af6bacf89aada063"
    ),
}
"""SHA-256 of the build manifests of the prepared artifacts the calibration was measured on,
relative to the artifact root."""


def has_calibrated_artifacts(artifact_root: str, phase: str) -> bool:
    """Whether ``artifact_root`` holds the prepared artifacts the calibration of ``phase`` was
    measured on: the default root, or a copy whose build manifests are byte-identical.

    :param artifact_root: Directory containing the prepared alignment datasets and selections.
    :param phase: ``bridge``, ``perception``, or ``joint``.
    """
    if artifact_root == DEFAULT_ALIGNMENT_ARTIFACT_ROOT:
        return True
    for name, digest in ALIGNMENT_ARTIFACT_MANIFESTS.items():
        if phase == "bridge" and not name.startswith("pixmo-cap-content-disjoint-v1/"):
            continue  # bridge reads only the caption artifacts
        path = Path(artifact_root) / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            return False
    return True


def build_visual_sources(
    phase: str,
    sequence_length: int,
    artifact_root: str = DEFAULT_ALIGNMENT_ARTIFACT_ROOT,
    *,
    split: str = "train",
) -> dict[str, Config]:
    """Configure visual sources and their prepared image-disjoint selections.

    Source configs support recipe and CLI overrides. This function reads selection metadata
    without loading datasets or images.

    :param phase: ``bridge``, ``perception``, or ``joint``.
    :param sequence_length: Maximum serialized example length.
    :param artifact_root: Directory containing the prepared alignment datasets and selections.
    :param split: Logical ``train`` or ``validation`` split.
    :returns: Dataset configs keyed by source name.
    """
    if phase not in ALIGNMENT_LOSS_TARGETS:
        raise ValueError(f"Unknown alignment phase {phase!r}")
    if split not in ("train", "validation"):
        raise ValueError(f"Unknown alignment split {split!r}")
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    root = Path(artifact_root)
    common: dict[str, Any] = {
        "max_crops": 8,
        "max_sequence_length": sequence_length,
        "loss_token_weighting": "root_subsegments_root_tokens",
        "message_format": "document",
        "seed": 0,
    }

    sources: dict[str, Config] = {
        "pixmo_caption": PixMoCapDatasetConfig(
            dataset_path=str(root / "pixmo-cap-content-disjoint-v1/dataset"),
            split=split,
            require_split=True,
            mode="caption",
            fixed_prompt="Description:",
            style_length_conditioning=False,
            **common,
        ),
        "pixmo_transcript": PixMoCapDatasetConfig(
            dataset_path=str(root / "pixmo-cap-content-disjoint-v1/dataset"),
            split=split,
            require_split=True,
            mode="transcript",
            require_transcript=True,
            fixed_prompt="Transcript:",
            style_length_conditioning=False,
            **common,
        ),
    }
    if phase == "bridge":
        return sources
    extend = _PHASE_SOURCE_EXTENSIONS.get(phase)
    if extend is None:
        raise ValueError(
            f"Visual sources for the {phase!r} phase are provided by the alignment phases layer "
            "(olmo_core.internal.vision_alignment_phases); import it to register them."
        )
    return extend(sources, root, common, phase, split)


_PHASE_SOURCE_EXTENSIONS: dict[str, Callable[..., dict[str, Config]]] = {}
"""Perception and joint source builders, registered by the phases layer so the bridge path never
imports their data adapters."""


def register_phase_sources(phase: str, builder: Callable[..., dict[str, Config]]) -> None:
    """Register the visual-source builder of a non-bridge phase."""
    _PHASE_SOURCE_EXTENSIONS[phase] = builder


# ---------------------------------------------------------------------------------------------
# Stage-1 v3 data (``--recipe.data=stage1_v3``)
# ---------------------------------------------------------------------------------------------

STAGE1_V3_GROUPS: dict[str, tuple[str, ...]] = {
    "caption": ("pixmo_caption", "pixmo_transcript"),
    "pointing": ("pixmo_points_v2", "pixmo_count_v2", "cosyn_point_v2"),
    "ocr": (
        "olmocr_documents",
        "olmocr_books",
        "olmocr_loc_transcripts",
        "olmocr_national_archives",
        "text_rich_chart",
        "text_rich_diagram",
        "text_rich_doc",
        "text_rich_graphic",
        "text_rich_table",
        "textocr",
        "nvidia_synth_en",
        "synth_receipts_en",
    ),
    "academic": (
        "cosyn_chart_exp",
        "cosyn_chemical_exp",
        "cosyn_diagram_exp",
        "cosyn_document",
        "cosyn_math_exp",
        "cosyn_music_exp",
        "cosyn_table_exp",
        "dv_qa",
        "figure_qa",
        "plot_qa",
    ),
    "clocks": ("pixmo_clocks",),
}
"""The Molmo2-Stage1 ``v3`` groups, as perception/joint sources (Molmo2-Stage1's ``pixmo_cap``
is split into its caption and transcript branches)."""

STAGE1_V3_SOURCES: tuple[str, ...] = tuple(n for g in STAGE1_V3_GROUPS.values() for n in g)

_STAGE1_V3_SEED = 95818
"""Molmo2-Stage1's ``data_seed``: the seed of its caption, academic and clock sources."""


def _stage1_document_common(sequence_length: int) -> dict[str, Any]:
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    return {
        "max_crops": 8,
        "max_sequence_length": sequence_length,
        "loss_token_weighting": "none",
        "message_format": "document",
    }


def _build_stage1_caption_sources(
    sequence_length: int,
    artifact_root: str = DEFAULT_ALIGNMENT_ARTIFACT_ROOT,
    *,
    split: str = "train",
    seed: int = _STAGE1_V3_SEED,
    output_names: tuple[str, str] = ("pixmo_caption", "pixmo_transcript"),
) -> dict[str, Config]:
    import json

    from olmo_core.data.multimodal.alignment import MultimodalSourceConfig

    common = _stage1_document_common(sequence_length)
    root = Path(artifact_root)
    selection_root = root / "perception-provenance-v2"
    with (selection_root / "vision-alignment-perception-provenance.json").open() as stream:
        manifest = json.load(stream)
    specs: tuple[tuple[str, str, dict[str, Any]], ...] = (
        (output_names[0], "pixmo_caption", {"mode": "caption"}),
        (output_names[1], "pixmo_transcript", {"mode": "transcript", "require_transcript": True}),
    )
    out: dict[str, Config] = {}
    for out_name, source_name, kwargs in specs:
        selection = manifest["sources"][source_name][split]
        out[out_name] = MultimodalSourceConfig(
            dataset=PixMoCapDatasetConfig(
                dataset_path=str(root / "pixmo-cap-content-disjoint-v1/dataset"),
                split=selection["physical_split"],
                require_split=True,
                style_tag=True,
                seed=seed,
                **kwargs,
                **common,
            ),
            selection_path=str(selection_root / selection["selection"]["path"]),
        )
    return out


def build_stage1_v3_sources(
    phase: str,
    sequence_length: int,
    artifact_root: str = DEFAULT_ALIGNMENT_ARTIFACT_ROOT,
    *,
    filter_pointing_audit: bool = False,
) -> dict[str, Config]:
    """Configure the Molmo2-Stage1 ``v3`` mixture's sources for a perception or joint phase.

    Each source matches ``src/scripts/train/Molmo2-Stage1.py --recipe=v3`` (prompt tags, audit
    styles, negative sub-sampling, OCR, and academic source lists), except:

    * when ``filter_pointing_audit=True``, audit-failed pointing annotations are filtered out
      (``filter_audit=True``, ``audit_style=None``) and negative sampling rates on PixMo-Points v2
      are halved; the default ``False`` retains the original ``stage1_v3``–``stage1_v6`` pointing
      configuration;
    * examples are serialized as plain documents (``message_format="document"``) and truncated
      at ``sequence_length``; the mixture sets the image token IDs of the language model;
    * every source weights response tokens equally (``loss_token_weighting="none"``) with no
      per-source message weight: the per-source loss shares are set by the mixture's targets
      (:data:`STAGE1_V3_LOSS_TARGETS`) instead;
    * PixMo-Cap's caption and transcript are two sources (``long_caption:`` and
      ``transcript:``) over the prepared alignment caption selection, so the image-disjoint
      validation split stays disjoint.

    Multi-annotation sources (pointing, counting, figure captions, academic QA) keep
    ``annotation_sampling="all"`` here; callers can switch them to another layout as needed.

    :param phase: ``perception`` or ``joint``.
    :param sequence_length: Maximum serialized example length.
    :param artifact_root: Directory with the prepared alignment caption dataset and selections.
    :param filter_pointing_audit: Filter audit-failed pointing annotations and halve PixMo-Points
        v2 negative sampling rates.
    :returns: Dataset configs keyed by source name, in :data:`STAGE1_V3_SOURCES` order.
    """
    from olmo_core.data.multimodal.academic_dataset import Stage1AcademicDatasetConfig
    from olmo_core.data.multimodal.mixtures.ocr import (
        OCR_TAR_SOURCES,
        OLMOCR_MIX_SOURCES,
        TEXT_RICH_SOURCES,
    )
    from olmo_core.data.multimodal.ocr_caption_tars import OcrCaptionTarsDatasetConfig
    from olmo_core.data.multimodal.olmocr import OlmOcrMixDatasetConfig
    from olmo_core.data.multimodal.paths import OE_ENCODER_DATA
    from olmo_core.data.multimodal.pixmo_points import (
        COSYN_POINT_V2_PATH,
        CoSynPointDatasetConfig,
    )
    from olmo_core.data.multimodal.pixmo_points_v2 import (
        PixMoCountV2DatasetConfig,
        PixMoPointsV2DatasetConfig,
    )
    from olmo_core.data.multimodal.synthetic_ocr import (
        NvidiaSynthOcrDatasetConfig,
        SyntheticReceiptsDatasetConfig,
    )
    from olmo_core.data.multimodal.text_rich_caption import TextRichCaptionDatasetConfig

    if phase not in ("perception", "joint"):
        raise ValueError(f"Stage-1 v3 data is for the perception and joint phases, not {phase!r}")
    common = _stage1_document_common(sequence_length)
    pointing_audit_style = None if filter_pointing_audit else ("aux_point_count", "aux_pointing")
    sources: dict[str, Config] = {
        **_build_stage1_caption_sources(sequence_length, artifact_root),
        "pixmo_points_v2": PixMoPointsV2DatasetConfig(
            p_paired_negatives=0.125 if filter_pointing_audit else 0.25,
            n_easy_samples=1 if filter_pointing_audit else 2,
            audit_style=pointing_audit_style,
            filter_audit=filter_pointing_audit,
            **common,
        ),
        "pixmo_count_v2": PixMoCountV2DatasetConfig(
            audit_style=pointing_audit_style,
            filter_audit=filter_pointing_audit,
            **common,
        ),
        "cosyn_point_v2": CoSynPointDatasetConfig(
            dataset_path=COSYN_POINT_V2_PATH,
            audit_style=None if filter_pointing_audit else "aux_cosyn_point",
            filter_audit=filter_pointing_audit,
            prompt_templates="none",
            system_prompt="style_and_length_v2",
            **common,
        ),
    }
    for name, subset in OLMOCR_MIX_SOURCES.items():
        sources[name] = OlmOcrMixDatasetConfig(subset=subset, **common)
    for name, category in TEXT_RICH_SOURCES.items():
        sources[name] = TextRichCaptionDatasetConfig(category=category, **common)
    textocr = OCR_TAR_SOURCES["textocr"]
    sources["textocr"] = OcrCaptionTarsDatasetConfig(
        dataset_path=str(Path(OE_ENCODER_DATA) / textocr.relpath),
        style=textocr.style,
        strip_text_tags=textocr.strip_text_tags,
        **common,
    )
    sources["nvidia_synth_en"] = NvidiaSynthOcrDatasetConfig(**common)
    sources["synth_receipts_en"] = SyntheticReceiptsDatasetConfig(**common)
    for name in STAGE1_V3_GROUPS["academic"] + STAGE1_V3_GROUPS["clocks"]:
        sources[name] = Stage1AcademicDatasetConfig(name=name, seed=_STAGE1_V3_SEED, **common)
    if tuple(sources) != STAGE1_V3_SOURCES:
        raise RuntimeError(f"Stage-1 v3 sources {list(sources)} != {list(STAGE1_V3_SOURCES)}")
    return sources


def build_stage1_v3_validation_sources(
    sequence_length: int, artifact_root: str = DEFAULT_ALIGNMENT_ARTIFACT_ROOT
) -> dict[str, Config]:
    """Caption and transcript validation in the stage-1 v3 prompt form (``long_caption:`` /
    ``transcript:``), over the prepared image-disjoint caption validation selection.

    :param sequence_length: Maximum serialized example length.
    :param artifact_root: Directory with the prepared alignment caption dataset and selections.
    """
    return _build_stage1_caption_sources(
        sequence_length,
        artifact_root,
        split="validation",
        seed=0,
        output_names=("v3_long_caption", "v3_transcript"),
    )


STAGE1_V3_EXAMPLE_RATES: dict[str, float] = {
    "pixmo_caption": 0.32999999999999996,
    "pixmo_transcript": 0.32999999999999996,
    "pixmo_points_v2": 0.10836976774217352,
    "pixmo_count_v2": 0.018153129054673138,
    "cosyn_point_v2": 0.03347710320315334,
    "olmocr_documents": 0.051913124219767806,
    "olmocr_books": 0.013652104646113742,
    "olmocr_loc_transcripts": 0.01093646785071678,
    "olmocr_national_archives": 0.010991507167651411,
    "text_rich_chart": 0.040571169388423985,
    "text_rich_diagram": 0.025764369994072833,
    "text_rich_doc": 0.04517827828681451,
    "text_rich_graphic": 0.020153404131816606,
    "text_rich_table": 0.03833277819887207,
    "textocr": 0.016365994104406242,
    "nvidia_synth_en": 0.051913124219767806,
    "synth_receipts_en": 0.014227677791576233,
    "cosyn_chart_exp": 0.02636166459695638,
    "cosyn_chemical_exp": 0.007293612988017891,
    "cosyn_diagram_exp": 0.014422140678059707,
    "cosyn_document": 0.02059279616047255,
    "cosyn_math_exp": 0.01992204297925949,
    "cosyn_music_exp": 0.008438287456894922,
    "cosyn_table_exp": 0.016635501567530055,
    "dv_qa": 0.00771303642602405,
    "figure_qa": 0.00771303642602405,
    "plot_qa": 0.010907880720760916,
    "pixmo_clocks": 0.03,
}
"""Per-source example-sampling rates of Molmo2-Stage1 ``--recipe=v3`` (the mixture weights its
``_build_mixture_sources`` returns for the v3 run's source sizes; logged in that run as "Mixture
sources / sizes / weights"). ``pixmo_caption`` and ``pixmo_transcript`` both carry the rate of its
one ``pixmo_cap`` source, whose examples hold a caption and a transcript branch each."""

STAGE1_V3_REFERENCE_MEAN_LOSS_WEIGHTS: dict[str, float] = {
    "pixmo_caption": 274.384765625,
    "pixmo_transcript": 286.85546875,
    "pixmo_points_v2": 502.0625,
    "pixmo_count_v2": 47.28125,
    "cosyn_point_v2": 126.328125,
    "olmocr_documents": 688.1328125,
    "olmocr_books": 434.1015625,
    "olmocr_loc_transcripts": 254.71875,
    "olmocr_national_archives": 287.265625,
    "text_rich_chart": 655.2890625,
    "text_rich_diagram": 685.3984375,
    "text_rich_doc": 863.21875,
    "text_rich_graphic": 524.359375,
    "text_rich_table": 822.5390625,
    "textocr": 53.9453125,
    "nvidia_synth_en": 167.765625,
    "synth_receipts_en": 207.6171875,
    "cosyn_chart_exp": 482.4375,
    "cosyn_chemical_exp": 286.2890625,
    "cosyn_diagram_exp": 341.3203125,
    "cosyn_document": 52.484375,
    "cosyn_math_exp": 410.25,
    "cosyn_music_exp": 257.0859375,
    "cosyn_table_exp": 500.9140625,
    "dv_qa": 26.0,
    "figure_qa": 27.046875,
    "plot_qa": 167.3984375,
    "pixmo_clocks": 12.765625,
}
"""Mean loss weight per example of each source on the v3 Stage-1 path: the sources built exactly as
``Molmo2-Stage1.py --recipe=v3`` builds them (Qwen3 tokenizer, every annotation as a sibling
branch, ``loss_token_weighting="none"``, caption ``message_weight`` 1.25, 2,560-token
truncation), ``sum(loss_masks)`` over 128 rows per source drawn with
``numpy.random.default_rng(0)`` (as :meth:`MultimodalMixtureConfig.estimate_mean_loss_weights`
draws), source epoch 0. ``pixmo_cap``'s mass is split by branch: ``pixmo_caption`` is the caption
branch's mean, ``pixmo_transcript`` the transcript branch's (274.4 + 286.9 = 561.2)."""

_V3_LOSS_MASS = {
    name: STAGE1_V3_EXAMPLE_RATES[name] * STAGE1_V3_REFERENCE_MEAN_LOSS_WEIGHTS[name]
    for name in STAGE1_V3_SOURCES
}
STAGE1_V3_LOSS_TARGETS: dict[str, float] = {
    name: mass / sum(_V3_LOSS_MASS.values()) for name, mass in _V3_LOSS_MASS.items()
}
"""Target loss mass of each stage-1 v3 source: its expected share of the v3 Stage-1 run's loss
(rate x mean loss weight per example, normalized). By group: caption 39.2%, pointing 12.6%, OCR
39.3%, academic QA 8.8%, clocks 0.08% (the Molmo2-Stage1 recipe notes, from an 80-example sample:
39.2 / 12.8 / 38.9 / 9.1 / 0.08)."""

STAGE1_V3_MEAN_LOSS_WEIGHTS: dict[str, float] = {
    "pixmo_caption": 203.859375,
    "pixmo_transcript": 224.28125,
    "pixmo_points_v2": 28.5625,
    "pixmo_count_v2": 34.2265625,
    "cosyn_point_v2": 21.8984375,
    "olmocr_documents": 725.8515625,
    "olmocr_books": 485.2734375,
    "olmocr_loc_transcripts": 330.25,
    "olmocr_national_archives": 274.046875,
    "text_rich_chart": 200.421875,
    "text_rich_diagram": 218.8359375,
    "text_rich_doc": 271.1796875,
    "text_rich_graphic": 155.0,
    "text_rich_table": 257.9296875,
    "textocr": 50.234375,
    "nvidia_synth_en": 180.4453125,
    "synth_receipts_en": 170.046875,
    "cosyn_chart_exp": 46.7734375,
    "cosyn_chemical_exp": 45.390625,
    "cosyn_diagram_exp": 39.4921875,
    "cosyn_document": 5.4765625,
    "cosyn_math_exp": 380.4453125,
    "cosyn_music_exp": 37.234375,
    "cosyn_table_exp": 50.8515625,
    "dv_qa": 2.3125,
    "figure_qa": 3.0,
    "plot_qa": 5.8046875,
    "pixmo_clocks": 10.7421875,
}
"""Calibration of the stage-1 v3 sources as the alignment recipe builds them for a document-mode
LM (:func:`build_stage1_v3_sources` with ``annotation_sampling="one"``, dolma2 tokenizer at the
pinned revision, 8,192 tokens): :meth:`MultimodalMixtureConfig.estimate_mean_loss_weights` with
128 samples per source, seed 0. Perception and joint build the same sources. Measured again at
65,536 tokens (2026-10-10): every source's mean is identical, since no sampled example reaches
8,192 tokens, so these means hold for the merged mid-training + long-context stage too.
Remeasured 2026-11-02 with ``tokenizer.json``'s split
(:attr:`~olmo_core.data.multimodal.alignment.MultimodalMixtureConfig.tokenizer_json_split`);
the earlier GPT2Tokenizer split gave means up to 6.1% higher."""

STAGE1_V3_SOURCE_SIZES: dict[str, int] = {
    "pixmo_caption": 714_165,
    "pixmo_transcript": 714_165,
    "pixmo_points_v2": 220_290,
    "pixmo_count_v2": 36_901,
    "cosyn_point_v2": 68_051,
    "olmocr_documents": 218_831,
    "olmocr_books": 15_134,
    "olmocr_loc_transcripts": 9_712,
    "olmocr_national_archives": 9_810,
    "text_rich_chart": 353_439,
    "text_rich_diagram": 142_534,
    "text_rich_doc": 438_267,
    "text_rich_graphic": 87_212,
    "text_rich_table": 315_515,
    "textocr": 21_749,
    "nvidia_synth_en": 1_460_304,
    "synth_receipts_en": 16_437,
    "cosyn_chart_exp": 116_814,
    "cosyn_chemical_exp": 8_942,
    "cosyn_diagram_exp": 34_963,
    "cosyn_document": 71_282,
    "cosyn_math_exp": 66_714,
    "cosyn_music_exp": 11_969,
    "cosyn_table_exp": 46_518,
    "dv_qa": 200_000,
    "figure_qa": 100_000,
    "plot_qa": 157_070,
    "pixmo_clocks": 800_269,
}
"""Examples (rows) of each stage-1 v3 source as :func:`build_stage1_v3_sources` builds them from
the default artifacts (``len`` of each built dataset, 2026-10-11)."""

STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS: dict[str, float] = {
    **STAGE1_V3_MEAN_LOSS_WEIGHTS,
    "cosyn_chart_exp": 437.46875,
    "cosyn_chemical_exp": 283.7890625,
    "cosyn_diagram_exp": 338.234375,
    "cosyn_document": 47.7734375,
    "cosyn_music_exp": 254.3125,
    "cosyn_point_v2": 98.7578125,
    "cosyn_table_exp": 442.21875,
    "dv_qa": 26.140625,
    "figure_qa": 40.5703125,
    "pixmo_points_v2": 375.4609375,
    "plot_qa": 118.9140625,
    "text_rich_chart": 621.0546875,
    "text_rich_diagram": 679.640625,
    "text_rich_doc": 837.453125,
    "text_rich_graphic": 518.2421875,
    "text_rich_table": 781.3125,
}
"""Calibration of the stage-1 v3 sources at 65,536 tokens when every annotation of a drawn image is
its own document sharing the image's crops (``annotation_sampling="documents"``), for the
multi-annotation sources with more than one annotation per image; the others keep
:data:`STAGE1_V3_MEAN_LOSS_WEIGHTS`. Same probe (128 rows per source, seed 0, dolma2 at the pinned
revision), measured 2026-10-20. Documents per draw: PixMo-Points 15.5, PlotQA 20, FigureQA 13.5,
DVQA 11.4, CoSyn QA 6.3-9.5, CoSyn point 4.5, text-rich captions 3. Remeasured 2026-11-02 with
``tokenizer.json``'s split (up to 6.1% lower than with the earlier split)."""

STAGE1_V3_FILTERED_POINTING_MEAN_LOSS_WEIGHTS: dict[str, float] = {
    "pixmo_points_v2": 26.3125,
    "pixmo_count_v2": 36.984375,
    "cosyn_point_v2": 21.4140625,
}
"""Calibration of the three pointing sources under ``filter_pointing_audit=True`` with one
annotation per example (``annotation_sampling="one"``; identical at 8,192 and 65,536 tokens).
Same probe (128 rows per source, seed 0, dolma2 at the pinned revision)."""

STAGE1_V3_DOCUMENTS_FILTERED_POINTING_MEAN_LOSS_WEIGHTS: dict[str, float] = {
    "pixmo_points_v2": 254.40625,
    "pixmo_count_v2": 36.984375,
    "cosyn_point_v2": 82.703125,
}
"""Calibration of the three pointing sources under ``filter_pointing_audit=True`` in documents mode
(``annotation_sampling="documents"``, 65,536 tokens; audit-failed annotations filtered and
PixMo-Points v2 negative sampling halved). Same probe (128 rows per source, seed 0, dolma2 at the
pinned revision)."""

STAGE1_V5_POINTING_SCALE: float = 32.64 / 39.39
"""PixMo-Points v2 tokens per unit of loss with one annotation per example (32.64: the v3 merged
stage's logged draws, 4,181 steps) over every annotation as a document (39.39: the documents
calibration probe). Images with many annotations, which carry more short negative answers, weigh
more as documents, so pointing takes 21% more positions per unit of loss; scaling its loss share
by this factor keeps pointing's positions per step, and so the text's, as in v3."""

_V5_TARGETS = {
    name: share * (STAGE1_V5_POINTING_SCALE if name == "pixmo_points_v2" else 1.0)
    for name, share in STAGE1_V3_LOSS_TARGETS.items()
}
STAGE1_V5_LOSS_TARGETS: dict[str, float] = {
    name: share / sum(_V5_TARGETS.values()) for name, share in _V5_TARGETS.items()
}
"""Target loss mass of each stage-1 v5 source: the v3 targets with PixMo-Points v2 scaled by
:data:`STAGE1_V5_POINTING_SCALE`, renormalized. v5 trains every annotation of a drawn image as its
own document (``annotation_sampling="documents"``) with
:data:`STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS`; chosen 2026-10-20."""

STAGE1_V6_LOSS_TARGETS: dict[str, float] = {
    "pixmo_caption": 0.09168047944625687,
    "pixmo_transcript": 0.09926026569499166,
    "pixmo_points_v2": 0.09706423230611089,
    "pixmo_count_v2": 0.0007793197483872145,
    "cosyn_point_v2": 0.009104939182771337,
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
    "cosyn_chart_exp": 0.027380603499477497,
    "cosyn_chemical_exp": 0.004495485480977172,
    "cosyn_diagram_exp": 0.010597928615332885,
    "cosyn_document": 0.00232688263352371,
    "cosyn_math_exp": 0.017595904258143346,
    "cosyn_music_exp": 0.004670482673349251,
    "cosyn_table_exp": 0.017940240118627205,
    "dv_qa": 0.0004317455382692933,
    "figure_qa": 0.00044912952328374206,
    "plot_qa": 0.0039311617004130816,
    "pixmo_clocks": 0.0008245034269871309,
}
"""Target loss mass of each stage-1 v6 source: the v5 split with PixMo-Cap's caption and transcript
and PixMo-Count capped at 10 epochs over a 20,000-step run (v5 drew them 21.3, 20.5 and 23.7 times),
their loss moved to the large OCR sources (text-rich doc, table and chart and NVIDIA synthetic up
1.99x, olmOCR documents down 0.78x) in the ratio that keeps the vision share's loss and positions
per step those of v5, so the text and the step time are unchanged. Solved 2026-10-23 from v5's
logged per-source loss, positions and draws (4,181 logged steps; ``v6_mixture.json``). The v5 hero
showed training loss on the capped sources collapsing while their held-out loss rose (memorization);
the OCR sources had headroom (1.2-7.5 epochs) and kept improving. v6 trains every annotation as a
document, as v5 does."""

STAGE1_V7_NEMOTRON_EPOCHS: dict[str, float] = {
    "nemotron_openimages_1": 1.0,
    "nemotron_openimages_2": 1.0,
    "nemotron_cc3m": 1.0,
    "nemotron_textcaps": 2.0,
    "nemotron_ecd": 2.0,
    "nemotron_deepvision": 2.0,
    "nemotron_babyvision": 2.0,
    "nemotron_fintabnet": 2.0,
    "nemotron_hopchain": 2.0,
    "nemotron_raven": 2.0,
}
"""Passes over each Nemotron-Image-Training source in a 20,000-step stage-1 v7 run (v6's reference
horizon): one over the Qwen3-VL detailed captions, which stay a minority of the caption loss next to
PixMo-Cap, and two over TextCaps' one-line captions and the reasoning traces (chosen 2026-10-24;
FinTabNet, CC-PDF multi-hop QA, RAVEN and BabyVision's web images added 2026-10-25)."""

STAGE1_V7_NEMOTRON_SOURCE_SIZES: dict[str, int] = {
    "nemotron_openimages_1": 1_236_601,
    "nemotron_openimages_2": 504_262,
    "nemotron_cc3m": 867_064,
    "nemotron_textcaps": 106_447,
    "nemotron_ecd": 55_341,
    "nemotron_deepvision": 9_818,
    "nemotron_babyvision": 125_875,
    "nemotron_fintabnet": 56_479,
    "nemotron_hopchain": 7_328,
    "nemotron_raven": 41_995,
}
"""Rows of each prepared Nemotron source (``len`` of each built dataset, 2026-10-25). Open Images
lost 3.3% of openimages_1's images (not on the CVDF mirror), cc3m one image, TextCaps 3,355 exact
duplicate rows, BabyVision 7% (web images no longer online)."""

STAGE1_V7_NEMOTRON_MEAN_LOSS_WEIGHTS: dict[str, float] = {
    "nemotron_openimages_1": 519.703125,
    "nemotron_openimages_2": 516.6875,
    "nemotron_cc3m": 302.2890625,
    "nemotron_textcaps": 33.4453125,
    "nemotron_ecd": 1994.328125,
    "nemotron_deepvision": 2809.859375,
    "nemotron_babyvision": 1108.8359375,
    "nemotron_fintabnet": 2385.5,
    "nemotron_hopchain": 3044.7734375,
    "nemotron_raven": 1033.3671875,
}
"""Calibration of the Nemotron sources as :func:`build_stage1_nemotron_sources` builds them (dolma2
at the pinned revision, 65,536 tokens, documents mode):
:meth:`MultimodalMixtureConfig.estimate_mean_loss_weights` with 128 samples per source, seed 0,
measured 2026-10-25 and again 2026-11-02 with ``tokenizer.json``'s split (0.8-6.9% lower than
with the earlier GPT2Tokenizer split)."""

STAGE1_V6_REFERENCE_VISUAL_LOSS_MASS: float = (
    10.0
    * STAGE1_V3_SOURCE_SIZES["pixmo_caption"]
    * STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS["pixmo_caption"]
    / STAGE1_V6_LOSS_TARGETS["pixmo_caption"]
)
"""Visual loss (response tokens) of a 20,000-step v6 run: PixMo-Cap's caption branch is capped at
10 passes there, and its loss is this mass times its v6 share (about 15.9B tokens)."""

STAGE1_POSITIONS_PER_LOSS_TOKEN: dict[str, float] = {
    "pixmo_caption": 5.577,
    "pixmo_transcript": 5.442,
    "pixmo_points_v2": 36.499,
    "pixmo_count_v2": 25.826,
    "cosyn_point_v2": 54.674,
    "olmocr_documents": 2.514,
    "olmocr_books": 3.143,
    "olmocr_loc_transcripts": 4.757,
    "olmocr_national_archives": 5.209,
    "text_rich_chart": 6.297,
    "text_rich_diagram": 5.795,
    "text_rich_doc": 4.742,
    "text_rich_graphic": 5.618,
    "text_rich_table": 5.394,
    "textocr": 26.703,
    "nvidia_synth_en": 6.132,
    "synth_receipts_en": 7.056,
    "cosyn_chart_exp": 25.210,
    "cosyn_chemical_exp": 21.198,
    "cosyn_diagram_exp": 30.174,
    "cosyn_document": 185.839,
    "cosyn_math_exp": 3.528,
    "cosyn_music_exp": 27.090,
    "cosyn_table_exp": 23.467,
    "dv_qa": 336.619,
    "figure_qa": 286.728,
    "plot_qa": 184.216,
    "pixmo_clocks": 93.049,
    "nemotron_openimages_1": 3.124,
    "nemotron_openimages_2": 3.047,
    "nemotron_cc3m": 3.812,
    "nemotron_textcaps": 33.046,
    "nemotron_ecd": 1.424,
    "nemotron_deepvision": 1.469,
    "nemotron_babyvision": 2.003,
    "nemotron_fintabnet": 1.501,
    "nemotron_hopchain": 1.785,
    "nemotron_raven": 2.026,
    "gui_syn": 53.409,
}
"""Sequence positions (text and image tokens) per response token of each v6 and v7 source as the
merged stage builds it (dolma2 at the pinned revision, 65,536 tokens, every annotation a document):
mean ``len(input_ids)`` over 32 draws (seed 0) divided by the source's calibrated mean loss weight,
measured 2026-10-24/25. The Nemotron sources are text-dense (1.4-3.7, a long response per image),
the OCR captions 2.5-7, pointing and the multi-question academic sets 25-340. GUISyn was measured
the same way on 2026-10-26: 14.9 element documents per draw, each with its own copy of the
screenshot's ~1,100 image tokens. The Nemotron and GUISyn entries were remeasured 2026-11-02 with
``tokenizer.json``'s split (0.3-3.3% higher); the others are unchanged, because today's builders no
longer reproduce them even with the earlier split."""

_V7_NEMOTRON_TARGETS = {
    name: epochs
    * STAGE1_V7_NEMOTRON_SOURCE_SIZES[name]
    * STAGE1_V7_NEMOTRON_MEAN_LOSS_WEIGHTS[name]
    / STAGE1_V6_REFERENCE_VISUAL_LOSS_MASS
    for name, epochs in STAGE1_V7_NEMOTRON_EPOCHS.items()
}
_V6_OCR_SHARE = sum(STAGE1_V6_LOSS_TARGETS[name] for name in STAGE1_V3_GROUPS["ocr"])
_V7_OCR_SCALE = (_V6_OCR_SHARE - sum(_V7_NEMOTRON_TARGETS.values())) / _V6_OCR_SHARE
_V7_OCR_FUNDED = {
    **{
        name: share * (_V7_OCR_SCALE if name in STAGE1_V3_GROUPS["ocr"] else 1.0)
        for name, share in STAGE1_V6_LOSS_TARGETS.items()
    },
    **_V7_NEMOTRON_TARGETS,
}


def _share_per_pass(name: str) -> float:
    sizes = {**STAGE1_V3_SOURCE_SIZES, **STAGE1_V7_NEMOTRON_SOURCE_SIZES}
    means = {**STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS, **STAGE1_V7_NEMOTRON_MEAN_LOSS_WEIGHTS}
    return sizes[name] * means[name] / STAGE1_V6_REFERENCE_VISUAL_LOSS_MASS


STAGE1_V7_PASS_CAP: float = 5.0
"""Passes over a 20,000-step run beyond which v7 caps the CoSyn and olmOCR sources and the synthetic
receipts (v6 drew them 8.7-30 times; olmOCR documents, at 4.5, is under the cap). 5 is about olmOCR
documents' level, so both families come out even."""

STAGE1_V7_CAPPED_SOURCES: dict[str, tuple[str, ...]] = {
    "cosyn": tuple(name for name in STAGE1_V6_LOSS_TARGETS if name.startswith("cosyn_")),
    "olmocr": tuple(name for name in STAGE1_V6_LOSS_TARGETS if name.startswith("olmocr_")),
    "scene_ocr": ("synth_receipts_en", "textocr"),
}
"""The sources v7 caps: the CoSyn sets (the academic QA and CoSyn point), the olmOCR subsets, and the
small synthetic-receipt and TextOCR sets."""

STAGE1_V7_PASS_CAPS: dict[str, float] = {
    **{
        name: STAGE1_V7_PASS_CAP
        for family in ("cosyn", "olmocr")
        for name in STAGE1_V7_CAPPED_SOURCES[family]
    },
    "synth_receipts_en": STAGE1_V7_PASS_CAP,
    "textocr": 10.0,
}
"""Pass cap of each capped source. TextOCR keeps 10 (v6 drew it 25 times): its 21,749 real photos
are the stage's only natural-scene text transcription."""

_V7_CAPPED = {
    name: min(_V7_OCR_FUNDED[name], cap * _share_per_pass(name))
    for name, cap in STAGE1_V7_PASS_CAPS.items()
}
_V7_FREED = {
    family: sum(_V7_OCR_FUNDED[name] - _V7_CAPPED[name] for name in names)
    for family, names in STAGE1_V7_CAPPED_SOURCES.items()
}
# The receipts and TextOCR loss goes to the olmOCR sources still under their cap (olmOCR documents),
# up to the cap; anything left over joins the olmOCR cap's loss on the reasoning sets.
_V7_OLMOCR_ROOM = {
    name: STAGE1_V7_PASS_CAPS[name] * _share_per_pass(name) - _V7_CAPPED[name]
    for name in STAGE1_V7_CAPPED_SOURCES["olmocr"]
}
_V7_TO_OLMOCR = min(_V7_FREED["scene_ocr"], sum(_V7_OLMOCR_ROOM.values()))
_V7_OLMOCR_GROWN = {
    name: _V7_CAPPED[name] + _V7_TO_OLMOCR * room / sum(_V7_OLMOCR_ROOM.values())
    for name, room in _V7_OLMOCR_ROOM.items()
}
STAGE1_V7_NEMOTRON_CAPTIONS: tuple[str, ...] = (
    "nemotron_openimages_1",
    "nemotron_openimages_2",
    "nemotron_cc3m",
)
"""The Qwen3-VL detailed-caption sources, which take the loss the CoSyn cap frees and, to reach
:data:`STAGE1_V7_NEMOTRON_CAPTION_PASSES`, some of the text-rich sources' loss."""

STAGE1_V7_NEMOTRON_CAPTION_PASSES: float = 2.0
"""Passes over the Nemotron detailed captions in a 20,000-step run. The CoSyn cap frees enough for
1.74; the rest (1.9% of the visual loss) comes from the text-rich OCR sources, which keep their
ratio (about 5.9 to 5.4 passes on average)."""

_V7_TEXT_RICH = tuple(name for name in STAGE1_V3_GROUPS["ocr"] if name.startswith("text_rich_"))
STAGE1_V7_NEMOTRON_REASONING: tuple[str, ...] = (
    "nemotron_ecd",
    "nemotron_deepvision",
    "nemotron_babyvision",
    "nemotron_fintabnet",
    "nemotron_hopchain",
    "nemotron_raven",
)
"""The reasoning-trace sources, which take the loss the olmOCR cap frees."""


def _grow(names: tuple[str, ...], freed: float) -> dict[str, float]:
    # Spread ``freed`` over ``names`` in proportion to their loss, so they keep equal passes.
    total = sum(_V7_OCR_FUNDED[name] for name in names)
    return {name: _V7_OCR_FUNDED[name] * (1.0 + freed / total) for name in names}


_V7_CAPTIONS = {
    name: STAGE1_V7_NEMOTRON_CAPTION_PASSES * _share_per_pass(name)
    for name in STAGE1_V7_NEMOTRON_CAPTIONS
}
_V7_FROM_TEXT_RICH = (
    sum(_V7_CAPTIONS.values())
    - sum(_V7_OCR_FUNDED[name] for name in STAGE1_V7_NEMOTRON_CAPTIONS)
    - _V7_FREED["cosyn"]
)
_V7_TEXT_RICH_SHARE = sum(_V7_OCR_FUNDED[name] for name in _V7_TEXT_RICH)
STAGE1_V7_BASE_LOSS_TARGETS: dict[str, float] = {
    **_V7_OCR_FUNDED,
    **_V7_CAPPED,
    **_V7_OLMOCR_GROWN,
    **{
        name: _V7_OCR_FUNDED[name] * (1.0 - _V7_FROM_TEXT_RICH / _V7_TEXT_RICH_SHARE)
        for name in _V7_TEXT_RICH
    },
    **_V7_CAPTIONS,
    **_grow(
        STAGE1_V7_NEMOTRON_REASONING,
        _V7_FREED["olmocr"] + _V7_FREED["scene_ocr"] - _V7_TO_OLMOCR,
    ),
}
"""Target loss mass of each source of the stage-1 v7 base split (the v7 of OLMo-core #935), from
which :data:`STAGE1_V7_LOSS_TARGETS` sets the passes of the 256K hero, in two steps.

1. The Nemotron sources take the loss of their :data:`STAGE1_V7_NEMOTRON_EPOCHS` within
   :data:`STAGE1_V6_REFERENCE_VISUAL_LOSS_MASS`, all of it from the OCR group, whose sources keep
   v6's ratio: v6 moved the loss of the capped PixMo-Cap and PixMo-Count to OCR (39% to 61% of the
   visual loss) for want of fresh caption data, and the Nemotron captions are that data.
2. The sources of :data:`STAGE1_V7_PASS_CAPS` are capped. The loss the CoSyn cap frees goes to the
   Nemotron detailed captions, which the text-rich sources top up to
   :data:`STAGE1_V7_NEMOTRON_CAPTION_PASSES` (1 to 2 passes), the loss the olmOCR cap frees to the Nemotron
   reasoning sources (2 to about 2.5 passes, near the 7.5% reasoning traces have in the OLMo 3 text
   mix), and the loss the receipts and TextOCR caps free to olmOCR documents (4.5 to about 4.9
   passes, under its cap).

PixMo-Cap, PixMo-Count, PixMo-Points, NVIDIA synthetic OCR, DVQA, FigureQA, PlotQA and clocks keep
their step-1 shares. v7 trains every annotation as a document, as v5 does."""


def _visual_positions_per_loss_token(targets: dict[str, float]) -> float:
    return sum(share * STAGE1_POSITIONS_PER_LOSS_TOKEN[name] for name, share in targets.items())


_V6_TEXT_LOSS_SHARE = 0.9
STAGE1_V7_BASE_TEXT_LOSS_SHARE: float = (
    _V6_TEXT_LOSS_SHARE
    / (1.0 - _V6_TEXT_LOSS_SHARE)
    * _visual_positions_per_loss_token(STAGE1_V7_BASE_LOSS_TARGETS)
    / (
        _visual_positions_per_loss_token(STAGE1_V6_LOSS_TARGETS)
        + _V6_TEXT_LOSS_SHARE
        / (1.0 - _V6_TEXT_LOSS_SHARE)
        * _visual_positions_per_loss_token(STAGE1_V7_BASE_LOSS_TARGETS)
    )
)
"""Text loss share of the v7 base split (0.883, not 0.9). A v7
response token takes fewer positions than a v6 one (the Nemotron sources are text-dense and the
capped CoSyn sets were position-heavy: 9.7 positions per visual response token against 11.5), so at
v6's 0.9 the vision share would fill fewer positions per step and the text more. This share splits
the positions per step between text (one position per loss token) and vision exactly as v6 at 0.9
does, so the text seen per step and the step time stay v6's; the vision share trains about 19% more
response tokens in the same positions."""


def build_stage1_nemotron_sources(
    sequence_length: int, dataset_path: str | None = None
) -> dict[str, Config]:
    """Configure the prepared Nemotron-Image-Training sources of stage-1 v7 (see
    :mod:`olmo_core.data.multimodal.nemotron_image`), in :data:`STAGE1_V7_NEMOTRON_EPOCHS` order.

    :param sequence_length: Maximum serialized example length.
    :param dataset_path: Root of the prepared subsets; the module default when ``None``.
    """
    from olmo_core.data.multimodal.nemotron_image import NemotronImageDatasetConfig
    from olmo_core.data.multimodal.paths import NEMOTRON_IMAGE

    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    return {
        name: NemotronImageDatasetConfig(
            subset=name,
            max_crops=8,
            max_sequence_length=sequence_length,
            loss_token_weighting="none",
            message_format="document",
            dataset_path=NEMOTRON_IMAGE if dataset_path is None else dataset_path,
        )
        for name in STAGE1_V7_NEMOTRON_EPOCHS
    }


STAGE1_V7_GUI_SYN_ROWS: int = 36_192
"""Screenshots of MolmoPoint-GUISyn (desktop, mobile and web train splits) with at least one usable
element, as :class:`~olmo_core.data.multimodal.gui_syn.GuiSynDatasetConfig` builds them; they hold
1,985,821 usable elements, 550,240 of them drawn per pass (16 per screenshot)."""

STAGE1_V7_GUI_SYN_MEAN_LOSS_WEIGHT: float = 322.6484375
"""GUISyn's mean loss weight per draw in documents mode (each sampled element its own document),
with the Nemotron probe (128 draws, seed 0, dolma2 at the pinned revision, 65,536 tokens),
measured 2026-10-26 and again 2026-11-02 with ``tokenizer.json``'s split (0.4% lower)."""

STAGE1_V7_RUN_STEPS: int = 22_240
"""Steps of the 256K hero stage (373,125,283,840 tokens in 16 Mi-token batches). v7 counts passes
over this run, at the loss per step the run trains."""

_V7_RUN_SCALE = STAGE1_V7_RUN_STEPS / 20_000
# A base-split source's loss per step, in units of v6's visual loss per step: the base split holds
# v6's text per step and trains (1 - text share) / text share of it on vision, 1.2x v6's 1/9.
_V7_BASE_STEP_LOSS = {
    name: share
    * (1.0 - STAGE1_V7_BASE_TEXT_LOSS_SHARE)
    / STAGE1_V7_BASE_TEXT_LOSS_SHARE
    * _V6_TEXT_LOSS_SHARE
    / (1.0 - _V6_TEXT_LOSS_SHARE)
    for name, share in STAGE1_V7_BASE_LOSS_TARGETS.items()
}


def _v7_share_per_pass(name: str) -> float:
    if name == "gui_syn":
        return (
            STAGE1_V7_GUI_SYN_ROWS
            * STAGE1_V7_GUI_SYN_MEAN_LOSS_WEIGHT
            / STAGE1_V6_REFERENCE_VISUAL_LOSS_MASS
        )
    return _share_per_pass(name)


def stage1_run_passes(name: str, step_loss: float) -> float:
    """Passes over source ``name`` in a :data:`STAGE1_V7_RUN_STEPS`-step run that trains
    ``step_loss`` of its loss per step, in units of v6's visual loss per step."""
    return step_loss * _V7_RUN_SCALE / _v7_share_per_pass(name)


def _v7_step_loss(name: str, passes: float) -> float:
    return passes * _v7_share_per_pass(name) / _V7_RUN_SCALE


STAGE1_V7_POINTS_SCALE: float = 0.5
"""PixMo-Points' loss per step against the base split: half, 12.4 passes over the hero instead of
24.7 (the v6 hero's point F1 fell after step 10,000, about 10 passes in)."""

STAGE1_V7_RUN_PASS_CAPS: dict[str, float] = {
    "cosyn_point_v2": 5.0,
    "synth_receipts_en": 5.0,
    **{
        name: 5.0 for name in STAGE1_V7_CAPPED_SOURCES["cosyn"] + STAGE1_V7_CAPPED_SOURCES["olmocr"]
    },
}
"""The base split's 5-pass caps (:data:`STAGE1_V7_PASS_CAPS`) restated over the hero. The base
split counted passes over 20,000 steps at v6's visual loss per step, so its "5" is 6.7 over the
hero; its "10" (PixMo-Cap and TextOCR) is 13.3, which :data:`STAGE1_V7_RUN_PASSES` raises."""

STAGE1_V7_RUN_PASSES: dict[str, float] = {
    "pixmo_caption": 15.0,
    "pixmo_transcript": 15.0,
    "textocr": 15.0,
    "gui_syn": 12.0,
    "nvidia_synth_en": 5.0,
    **{name: 5.0 for name in STAGE1_V7_NEMOTRON_EPOCHS},
}
"""Passes over the hero of the sources v7 sets outright. PixMo-Cap, its transcripts and TextOCR go
from the base split's 13.3 to 15. GUISyn's 12 passes train each element about 3.4 times, as the
Molmo3 stage 1 of mm_olmo main does: there every screenshot is two examples of half its elements
(``split_annotations``) in a pointing group sized for 4 epochs of its 424,423 examples before
GUISyn joined, 3.4 epochs with it; here a pass draws 16 elements of each screenshot (550,240 of
1,985,821). NVIDIA's synthetic OCR set and the Nemotron sources, which the base split draws 2.4-3.3
times over the hero, go to 5."""

_V7_STEP_LOSS = {
    **{
        name: min(loss, _v7_step_loss(name, STAGE1_V7_RUN_PASS_CAPS[name]))
        if name in STAGE1_V7_RUN_PASS_CAPS
        else loss
        for name, loss in _V7_BASE_STEP_LOSS.items()
    },
    "pixmo_points_v2": STAGE1_V7_POINTS_SCALE * _V7_BASE_STEP_LOSS["pixmo_points_v2"],
    **{name: _v7_step_loss(name, passes) for name, passes in STAGE1_V7_RUN_PASSES.items()},
}
_V7_STEP_LOSS_TOTAL = sum(_V7_STEP_LOSS.values())

STAGE1_V7_LOSS_TARGETS: dict[str, float] = {
    name: loss / _V7_STEP_LOSS_TOTAL for name, loss in _V7_STEP_LOSS.items()
}
"""Target loss mass of each stage-1 v7 source: the base split (:data:`STAGE1_V7_BASE_LOSS_TARGETS`)
plus MolmoPoint-GUISyn, with PixMo-Points halved (:data:`STAGE1_V7_POINTS_SCALE`), the sources of
:data:`STAGE1_V7_RUN_PASS_CAPS` capped and those of :data:`STAGE1_V7_RUN_PASSES` set, in passes over
the 256K hero. Every other source (PixMo-Count, the text-rich captions, DVQA, FigureQA, PlotQA and
clocks) trains the base split's loss per step. v7 trains every annotation as a document, as v5
does."""

_V7_VISUAL_POSITIONS = sum(
    loss * STAGE1_POSITIONS_PER_LOSS_TOKEN[name] for name, loss in _V7_STEP_LOSS.items()
)
# Positions per step in units of v6's visual loss per step: 9 of text and v6's visual positions.
_V6_STEP_POSITIONS = _V6_TEXT_LOSS_SHARE / (
    1.0 - _V6_TEXT_LOSS_SHARE
) + _visual_positions_per_loss_token(STAGE1_V6_LOSS_TARGETS)
_V7_TEXT_STEP_LOSS = _V6_STEP_POSITIONS - _V7_VISUAL_POSITIONS
STAGE1_V7_TEXT_LOSS_SHARE: float = _V7_TEXT_STEP_LOSS / (_V7_TEXT_STEP_LOSS + _V7_STEP_LOSS_TOTAL)
"""Default text loss share of the merged stage with stage-1 v7 visual data. The step keeps v6's
positions, and the positions v7's vision does not use go to the text (one position per loss
token)."""


def build_stage1_gui_syn_source(sequence_length: int) -> Config:
    """Configure MolmoPoint-GUISyn as the stage-1 v7 ``gui_syn`` source: the v2 pointing sources'
    settings (eight crops, every response token weighted equally, plain documents, every sampled
    element its own document), truncated at ``sequence_length``.

    :param sequence_length: Maximum serialized example length.
    """
    from olmo_core.data.multimodal.gui_syn import GuiSynDatasetConfig

    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    return GuiSynDatasetConfig(
        max_crops=8,
        max_sequence_length=sequence_length,
        loss_token_weighting="none",
        message_format="document",
        annotation_sampling="documents",
    )


STAGE1_V4_EPOCHS: dict[str, float] = {
    "pixmo_caption": 3.7,
    "pixmo_transcript": 3.6,
    "pixmo_points_v2": 10.0,
    "pixmo_count_v2": 4.1,
    "cosyn_point_v2": 2.0,
    "olmocr_documents": 5.0,
    "olmocr_books": 5.1,
    "olmocr_loc_transcripts": 4.8,
    "olmocr_national_archives": 6.8,
    "text_rich_chart": 2.2,
    "text_rich_diagram": 3.2,
    "text_rich_doc": 1.9,
    "text_rich_graphic": 4.7,
    "text_rich_table": 2.3,
    "textocr": 4.8,
    "nvidia_synth_en": 1.0,
    "synth_receipts_en": 6.3,
    "cosyn_chart_exp": 2.0,
    "cosyn_chemical_exp": 2.0,
    "cosyn_diagram_exp": 2.0,
    "cosyn_document": 2.0,
    "cosyn_math_exp": 1.8,
    "cosyn_music_exp": 2.0,
    "cosyn_table_exp": 2.0,
    "dv_qa": 2.8,
    "figure_qa": 4.1,
    "plot_qa": 2.0,
    "pixmo_clocks": 0.3,
}
"""Passes over each source in the stage-1 v4 vision mixture of the merged mid-training +
long-context stage (one pass over its text, about 10,100 steps; chosen 2026-10-11). Starting from
the v3 loss split at 98% text (where single-annotation draws cycled PixMo-Points 53 times and the
CoSyn sets 14-31 times): PixMo-Points to 10, PlotQA and the CoSyn sets to 2 (CoSyn math stays at
1.8), NVIDIA's synthetic set up to 1 and olmOCR documents up to 5, like the other olmOCR sets;
every other source keeps its pass count."""

_V4_LOSS_MASS = {
    name: STAGE1_V4_EPOCHS[name] * STAGE1_V3_SOURCE_SIZES[name] * STAGE1_V3_MEAN_LOSS_WEIGHTS[name]
    for name in STAGE1_V3_SOURCES
}
STAGE1_V4_VISUAL_LOSS_MASS: float = sum(_V4_LOSS_MASS.values())
"""Supervised-loss mass (loss tokens) of one run of the v4 vision mixture."""
STAGE1_V4_LOSS_TARGETS: dict[str, float] = {
    name: mass / STAGE1_V4_VISUAL_LOSS_MASS for name, mass in _V4_LOSS_MASS.items()
}
"""Loss share of each source within the v4 vision mixture: passes x rows x mean loss weight per
example, normalized, so the mixture samples each source in proportion to passes x rows
(:meth:`MultimodalMixtureConfig.sampling_weights` divides a source's share by its mean). By
group: caption 34.9%, OCR 60.5%, pointing and counting 2.2%, academic QA 2.3%, clocks 0.1%
(v3: 39.2 / 39.5 / 12.6 / 8.6 / 0.1)."""


STAGE1_PDFA_SOURCES: dict[str, dict[str, Any]] = {
    "pdfa_page_ocr": {"task": "page_ocr"},
    "pdfa_transcribe_page": {"task": "transcribe_page", "window_pages": (4, 19)},
    "pdfa_transcribe_page_long": {
        "task": "transcribe_page",
        "window_pages": (20, 64),
        "min_doc_pages": 20,
    },
    "pdfa_find_page": {"task": "find_page", "window_pages": (4, 19)},
    "pdfa_find_page_long": {"task": "find_page", "window_pages": (20, 64), "min_doc_pages": 20},
    "pdfa_page_order": {"task": "page_order", "window_pages": (4, 20)},
}
"""PDFA page sources (:mod:`olmo_core.data.multimodal.pdfa_pages`): single-page transcription
and multi-page tasks over short (4-19) and long (20-64) page windows."""

STAGE1_PDFA_BRANCHED_SOURCES: dict[str, dict[str, Any]] = {
    "pdfa_page_ocr": {"task": "page_ocr"},
    "pdfa_transcribe_page": {
        "task": "transcribe_page",
        "window_pages": (4, 19),
        "num_branches": (4, 5),
        "extra_find_page_branches": (8, 12),
    },
    "pdfa_transcribe_page_long": {
        "task": "transcribe_page",
        "window_pages": (20, 64),
        "min_doc_pages": 20,
        "num_branches": (4, 5),
        "extra_find_page_branches": (8, 12),
    },
    "pdfa_find_page": {
        "task": "find_page",
        "window_pages": (4, 19),
        "num_branches": (8, 12),
    },
    "pdfa_find_page_long": {
        "task": "find_page",
        "window_pages": (20, 64),
        "min_doc_pages": 20,
        "num_branches": (8, 12),
    },
    "pdfa_page_order": {"task": "page_order", "window_pages": (4, 20)},
}
"""v9 branched PDFA multi-page settings: amortizes one 4-64p ViT+LM encode across 4-5
``transcribe_page`` and 8-12 ``find_page`` sibling branches."""


def build_stage1_pdfa_sources(
    sequence_length: int,
    dataset_path: str | None = None,
    *,
    branched: bool = False,
) -> dict[str, Config]:
    """Configure the PDFA page sources, in :data:`STAGE1_PDFA_SOURCES` order.

    :param sequence_length: Maximum serialized example length.
    :param dataset_path: Root of the PDFA pages build; the module default when ``None``.
    :param branched: When ``True``, use :data:`STAGE1_PDFA_BRANCHED_SOURCES` to emit multiple
        sibling branches off each shared multi-page prefix.
    """
    from olmo_core.data.multimodal.paths import PDFA_PAGES
    from olmo_core.data.multimodal.pdfa_pages import PdfaPagesDatasetConfig

    common = _stage1_document_common(sequence_length)
    root = PDFA_PAGES if dataset_path is None else dataset_path
    spec = STAGE1_PDFA_BRANCHED_SOURCES if branched else STAGE1_PDFA_SOURCES
    return {
        name: PdfaPagesDatasetConfig(dataset_path=root, **common, **settings)
        for name, settings in spec.items()
    }


def with_added_loss_shares(
    visual_loss_shares: dict[str, float],
    added_loss_shares: dict[str, float],
    *,
    allowed_sources: Collection[str] | None = None,
    label: str = "Added",
) -> dict[str, float]:
    """Give added sources their shares of the visual loss, scaling existing sources to make room.

    :param visual_loss_shares: Existing visual loss shares summing to one.
    :param added_loss_shares: Shares of the visual loss for newly added sources.
    :param allowed_sources: Optional allowed source names for validation.
    :param label: Group label used in validation error messages.

    :returns: Shares summing to one: added sources at theirs, existing sources scaled by
        ``1 - sum(added_loss_shares.values())``.

    :raises ValueError: For an unknown or duplicate source, a non-positive share, or shares
        summing to one or more.
    """
    if allowed_sources is not None:
        unknown = sorted(set(added_loss_shares) - set(allowed_sources))
        if unknown:
            raise ValueError(f"Unknown {label} sources {unknown}; known: {list(allowed_sources)}")
    present = sorted(set(added_loss_shares) & set(visual_loss_shares))
    if present:
        raise ValueError(f"Sources {present} are already in the recipe")
    total = sum(added_loss_shares.values())
    if any(share <= 0 for share in added_loss_shares.values()) or total >= 1:
        raise ValueError(f"{label} loss shares must be positive and sum to less than one")
    return {
        **{name: share * (1.0 - total) for name, share in visual_loss_shares.items()},
        **added_loss_shares,
    }


def with_pdfa_loss_shares(
    visual_loss_shares: dict[str, float], pdfa_loss_shares: dict[str, float]
) -> dict[str, float]:
    """Give PDFA page sources their shares of the visual loss, scaling existing sources to fit."""
    return with_added_loss_shares(
        visual_loss_shares,
        pdfa_loss_shares,
        allowed_sources=STAGE1_PDFA_SOURCES,
        label="PDFA page",
    )


SA1B_POINTS_SOURCE_NAME = "sa1b_points"
"""Mixture name of the SA-1B concept-point source."""


def build_stage1_sa1b_points_source(
    sequence_length: int,
    dataset_path: str | None = None,
    *,
    max_points: int | None = None,
    exclude_labels: tuple[str, ...] | None = None,
) -> Config:
    """Configure SA-1B concept points using :class:`PixMoPointsV2DatasetConfig`.

    :param sequence_length: Maximum serialized example length.
    :param dataset_path: Prepared ``save_to_disk`` directory; the module default when ``None``.
    :param max_points: Maximum points per target (defaults to ``60``).
    :param exclude_labels: Optional labels to exclude (defaults to ``()``; the v9 audit verified
        that stuff labels are 98.4% valid single-point targets).
    """
    from olmo_core.data.multimodal.paths import SA1B_POINTS
    from olmo_core.data.multimodal.pixmo_points_v2 import PixMoPointsV2DatasetConfig

    common = _stage1_document_common(sequence_length)
    resolved_max_points = 60 if max_points is None else max_points
    resolved_exclude = () if exclude_labels is None else exclude_labels
    return PixMoPointsV2DatasetConfig(
        dataset_path=SA1B_POINTS if dataset_path is None else dataset_path,
        heldout_paths=(),
        max_points=resolved_max_points,
        exclude_labels=resolved_exclude,
        n_easy_samples=0,
        p_paired_negatives=0.0,
        annotation_sampling="documents",
        **common,
    )


def build_stage1_shard_source(
    sequence_length: int,
    dataset_path: str,
    *,
    keep_column: str | None = None,
    kinds: Sequence[str] | None = None,
    max_crops: int = 8,
    style: str | None = None,
) -> Config:
    """Configure an image-text shards dataset as a document-mode transcription source.

    When ``style`` is ``None``, single-kind equation/table builds default to ``olmocr_eq`` /
    ``olmocr_table`` (:func:`default_shard_style`). Only the ``train`` split is read.

    :param sequence_length: Maximum serialized example length.
    :param dataset_path: Dataset directory containing the parquet index and ``shards/``.
    :param keep_column: Optional boolean filter column in the index.
    :param kinds: Row kinds to keep (``equation`` / ``table`` / ``page``); all when ``None``.
    :param max_crops: Crop budget per image.
    :param style: Explicit style tag override; ``None`` derives the tag from ``kinds``.
    """
    from olmo_core.data.multimodal.image_text_shards import (
        ImageTextShardsDatasetConfig,
        default_shard_style,
    )

    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if not dataset_path:
        raise ValueError("dataset_path must name an image-text shards directory")
    if isinstance(max_crops, bool) or not isinstance(max_crops, int) or max_crops < 1:
        raise ValueError("max_crops must be a positive integer")
    if kinds is not None and (len(kinds) == 0 or not all(kinds)):
        raise ValueError("kinds must be None or name at least one kind")
    if style is not None and (not isinstance(style, str) or not style):
        raise ValueError("style must be None or a non-empty style tag")
    resolved_kinds = None if kinds is None else tuple(kinds)
    cfg = ImageTextShardsDatasetConfig(
        dataset_path=dataset_path,
        split="train",
        kinds=resolved_kinds,
        keep_column=keep_column or None,
        style=default_shard_style(resolved_kinds) if style is None else style,
        max_crops=max_crops,
        max_sequence_length=sequence_length,
        loss_token_weighting="none",
        message_format="document",
    )
    cfg.validate()
    return cfg


STAGE1_EXTRA_SOURCES: tuple[str, ...] = (
    "lvis_points",
    "pixmo_multi_points_v2",
    "localized_narratives",
    "docci",
    "doclingmatix",
    "pubtables_full_docs",
    "cosyn_derender",
    "datikz_v4",
    "chartnet_multichart",
    "chartnet_core",
    "omniscience_captions",
    "arxivcap_clean",
    "inaturalist",
    "gldv2",
    "olmocr_synthmix",
    "nemotron_wiki_en",
    "nemotron_sparsetables",
)
"""Optional extended stage-1 visual sources."""


def build_stage1_extra_sources(
    sequence_length: int,
    *,
    extra_data_root: str | None = None,
) -> dict[str, Config]:
    """Configure the extended stage-1 visual sources in :data:`STAGE1_EXTRA_SOURCES` order.

    Every source uses document-mode settings (``message_format="document"``,
    ``loss_token_weighting="none"``, truncated at ``sequence_length``). Multi-branch sources
    default to ``annotation_sampling="documents"``.

    :param sequence_length: Maximum serialized example length.
    :param extra_data_root: Root directory of prepared extended sources; defaults to
        :data:`~olmo_core.data.multimodal.paths.EXTRA_MULTIMODAL_DATA` (with science caption
        corpora defaulting to :data:`~olmo_core.data.multimodal.paths.SCIENCE_CAPTIONS`, or
        ``<extra_data_root>/science_captions/captions`` when an explicit root is supplied).
    """
    from olmo_core.data.multimodal.branched_image_text import (
        BranchedImageTextDatasetConfig,
    )
    from olmo_core.data.multimodal.finevision import FineVisionDatasetConfig
    from olmo_core.data.multimodal.multi_image_datasets import (
        PixMoMultiPointsDatasetConfig,
    )
    from olmo_core.data.multimodal.nemotron_image import NemotronImageDatasetConfig
    from olmo_core.data.multimodal.ocr_caption_tars import OcrCaptionTarsDatasetConfig
    from olmo_core.data.multimodal.paths import (
        EXTRA_MULTIMODAL_DATA,
        OE_ENCODER_DATA,
        PIXMO_DATASETS,
        SCIENCE_CAPTIONS,
    )
    from olmo_core.data.multimodal.pixmo_points_v2 import (
        POINTS_V2_HELDOUT_PATHS,
        STAGE1_PROMPT_FAMILY,
        PixMoPointsV2DatasetConfig,
    )

    common = _stage1_document_common(sequence_length)
    data_root = Path(EXTRA_MULTIMODAL_DATA if extra_data_root is None else extra_data_root)
    science_captions_root = (
        Path(SCIENCE_CAPTIONS)
        if extra_data_root is None
        else data_root / "science_captions" / "captions"
    )
    pixmo_heldout_dirs = (*POINTS_V2_HELDOUT_PATHS, f"{PIXMO_DATASETS}/cap")
    pixmo_heldout_jsonls = (f"{PIXMO_DATASETS}/dense-caption-eval/test.jsonl",)
    knowledge_tar_cache = str(data_root / "knowledge_tars" / "tar_index_cache")

    def _caption(
        path: Path,
        style: str,
        *,
        caption_column: str = "text",
        keep_rows_path: str | None = None,
    ) -> BranchedImageTextDatasetConfig:
        return BranchedImageTextDatasetConfig(
            dataset_path=str(path),
            branches_column=None,
            caption_column=caption_column,
            style=style,
            keep_rows_path=keep_rows_path,
            **common,
        )

    def _branched(path: Path, **kwargs: Any) -> BranchedImageTextDatasetConfig:
        return BranchedImageTextDatasetConfig(
            dataset_path=str(path),
            branches_column="branches",
            annotation_sampling="documents",
            **kwargs,
            **common,
        )

    sources: dict[str, Config] = {
        "lvis_points": PixMoPointsV2DatasetConfig(
            dataset_path=str(data_root / "lvis_points"),
            heldout_paths=(),
            n_easy_samples=2,
            p_paired_negatives=0.0,
            annotation_sampling="documents",
            **common,
        ),
        "pixmo_multi_points_v2": PixMoMultiPointsDatasetConfig(
            dataset_path=f"{PIXMO_DATASETS}/pixmo-multi-points-v2",
            filter_audit=True,
            heldout_paths=pixmo_heldout_dirs,
            heldout_jsonl_paths=pixmo_heldout_jsonls,
            max_images=5,
            prompt_templates=STAGE1_PROMPT_FAMILY["prompt_templates"],
            system_prompt=STAGE1_PROMPT_FAMILY["system_prompt"],
            **common,
        ),
        "localized_narratives": NemotronImageDatasetConfig(
            subset="nemotron_openimages_2",
            caption_overrides=str(
                data_root / "localized_narratives" / "nemotron_openimages_2_ln.arrow"
            ),
            style="localized_narrative",
            **common,
        ),
        "docci": _caption(data_root / "docci_train", "docci_caption"),
        "doclingmatix": FineVisionDatasetConfig(
            config_name="DoclingMatix",
            dataset_path=str(data_root / "doclingmatix_multipage"),
            style="doc_qa",
            image_label_prefix="Page ",
            independent_turns=True,
            annotation_sampling="documents",
            max_images=4,
            **common,
        ),
        "pubtables_full_docs": FineVisionDatasetConfig(
            config_name="PubTablesFullDocs",
            dataset_path=str(data_root / "pubtables_full_docs"),
            style=None,
            image_label_prefix="Page ",
            independent_turns=True,
            annotation_sampling="documents",
            max_images=6,
            **common,
        ),
        "cosyn_derender": _branched(data_root / "cosyn_derender", image_column="image_path"),
        "datikz_v4": _branched(
            data_root / "datikz_v4",
            keep_rows_path=str(data_root / "datikz_v4" / "keep_rows.json"),
        ),
        "chartnet_multichart": _branched(data_root / "chartnet" / "multichart"),
        "chartnet_core": _branched(data_root / "chartnet" / "core_permissive_1m"),
        "omniscience_captions": _caption(
            science_captions_root / "omniscience",
            "science_caption",
            caption_column="caption",
            keep_rows_path=str(data_root / "science_captions" / "omniscience_keep_rows.json"),
        ),
        "arxivcap_clean": _caption(
            science_captions_root / "arxivcap",
            "science_caption",
            caption_column="caption",
            keep_rows_path=str(data_root / "science_captions" / "arxivcap_keep_rows.json"),
        ),
        "inaturalist": OcrCaptionTarsDatasetConfig(
            dataset_path=str(Path(OE_ENCODER_DATA) / "inaturalist_tars"),
            style="species_caption",
            strip_text_tags=False,
            exclude_keys_path=str(data_root / "knowledge_tars" / "inaturalist_exclude_keys.json"),
            index_cache_dir=knowledge_tar_cache,
            **common,
        ),
        "gldv2": OcrCaptionTarsDatasetConfig(
            dataset_path=str(Path(OE_ENCODER_DATA) / "gldv2_tars"),
            style="landmark_caption",
            strip_text_tags=False,
            exclude_keys_path=str(data_root / "knowledge_tars" / "gldv2_exclude_keys.json"),
            index_cache_dir=knowledge_tar_cache,
            **common,
        ),
        "olmocr_synthmix": _caption(data_root / "olmocr_synthmix", "olmocr"),
        "nemotron_wiki_en": _caption(data_root / "nemotron_ocr" / "wiki_en", "wiki_ocr"),
        "nemotron_sparsetables": _caption(
            data_root / "nemotron_ocr" / "sparsetables", "sparse_table_html"
        ),
    }

    if tuple(sources) != STAGE1_EXTRA_SOURCES:
        raise RuntimeError(f"Stage-1 extra sources {list(sources)} != {list(STAGE1_EXTRA_SOURCES)}")
    return sources


def with_extra_loss_shares(
    visual_loss_shares: dict[str, float], extra_loss_shares: dict[str, float]
) -> dict[str, float]:
    """Give extended stage-1 sources their shares of the visual loss, scaling others to fit."""
    return with_added_loss_shares(
        visual_loss_shares,
        extra_loss_shares,
        allowed_sources=STAGE1_EXTRA_SOURCES,
        label="Extra visual",
    )


def scale_visual_loss_shares(
    visual_loss_shares: dict[str, float], scale: dict[str, float]
) -> dict[str, float]:
    """Multiply named sources' shares of the visual loss and renormalize to one.

    A scale of zero removes the source. The mass a scaled-down source gives up goes to every
    remaining source in proportion to its share.

    :param visual_loss_shares: A recipe's shares of the visual loss, summing to one.
    :param scale: Multiplier per source name; sources not named keep their relative share.

    :returns: Shares of the remaining sources, summing to one.

    :raises ValueError: For an unknown source, a negative scale, or nothing left.
    """
    unknown = sorted(set(scale) - set(visual_loss_shares))
    if unknown:
        raise ValueError(f"Cannot scale visual sources that are not in the recipe: {unknown}")
    if any(value < 0 for value in scale.values()):
        raise ValueError("Visual loss share scales must not be negative")
    scaled = {name: share * scale.get(name, 1.0) for name, share in visual_loss_shares.items()}
    scaled = {name: share for name, share in scaled.items() if share > 0}
    total = sum(scaled.values())
    if total <= 0:
        raise ValueError("Scaling removed every visual source")
    return {name: share / total for name, share in scaled.items()}


# ---------------------------------------------------------------------------------------------
# Shared visual-source mutation helpers
# ---------------------------------------------------------------------------------------------

_UNSET = object()


def parse_shard_kinds(kinds: str | Sequence[str] | None) -> tuple[str, ...] | None:
    """Parse shard row kinds from a comma-separated string or sequence of non-empty names."""
    if kinds is None:
        return None
    if isinstance(kinds, str):
        parsed = tuple(kind.strip() for kind in kinds.split(","))
    elif isinstance(kinds, Sequence) and not isinstance(kinds, (bytes, bytearray)):
        if not all(isinstance(kind, str) for kind in kinds):
            raise ValueError("kinds must contain only strings")
        parsed = tuple(kind.strip() for kind in kinds)
    else:
        raise ValueError("kinds must be a comma-separated string or sequence of kind names")
    if not parsed or not all(parsed):
        raise ValueError("kinds must be a non-empty comma-separated list of kinds")
    return parsed


def set_annotation_sampling(
    sources: dict[str, Any],
    sampling: str,
    *,
    only_current: str | None = None,
    max_turns_per_doc: Any = _UNSET,
) -> None:
    """Set ``annotation_sampling`` (and optionally ``max_turns_per_doc``) on multi-annotation
    sources in ``sources``."""
    for source in sources.values():
        config = getattr(source, "dataset", source)  # unwrap MultimodalSourceConfig
        if not hasattr(config, "annotation_sampling"):
            continue
        if only_current is not None and getattr(config, "annotation_sampling") != only_current:
            continue
        setattr(config, "annotation_sampling", sampling)
        if max_turns_per_doc is not _UNSET and hasattr(config, "max_turns_per_doc"):
            setattr(config, "max_turns_per_doc", max_turns_per_doc)


def apply_nemotron_caption_overrides(
    sources: dict[str, Any],
    overrides: dict[str, str],
    *,
    verify_files: bool = False,
    error_cls: type[Exception] = ValueError,
    prefix: str = "nemotron_caption_overrides",
) -> None:
    """Apply recaption override paths to named Nemotron sources in ``sources``."""
    for name, path in overrides.items():
        if name not in sources:
            raise error_cls(f"{prefix}: no Nemotron source {name!r}")
        config = getattr(sources[name], "dataset", sources[name])
        if not hasattr(config, "caption_overrides"):
            raise error_cls(f"{prefix}: no Nemotron source {name!r}")
        if not isinstance(path, str) or not path:
            raise error_cls(f"{prefix}.{name}: {path!r} is not a file")
        if verify_files and not Path(path).is_file():
            raise error_cls(f"{prefix}.{name}: {path!r} is not a file")
        setattr(config, "caption_overrides", path)


def apply_high_res_share(
    sources: dict[str, Any],
    high_res_share: dict[str, float],
    high_res_max_crops: int,
    *,
    error_cls: type[Exception] = ValueError,
    prefix: str = "high_res_share",
) -> None:
    """Set per-source ``p_high_res`` and ``high_res_max_crops`` on named visual sources."""
    if (
        isinstance(high_res_max_crops, bool)
        or not isinstance(high_res_max_crops, int)
        or high_res_max_crops < 1
    ):
        raise error_cls(f"high_res_max_crops must be a positive integer, got {high_res_max_crops}")
    for name, share in high_res_share.items():
        if name not in sources:
            raise error_cls(f"{prefix}: no visual source {name!r} in this recipe")
        config = getattr(sources[name], "dataset", sources[name])
        if not hasattr(config, "p_high_res") or not hasattr(config, "high_res_max_crops"):
            raise error_cls(f"{prefix}: source {name!r} has no high-resolution option")
        if isinstance(share, bool) or not isinstance(share, (int, float)):
            raise error_cls(f"{prefix}.{name} must be numeric, got {share!r}")
        share_f = float(share)
        if not isfinite(share_f) or not 0.0 <= share_f <= 1.0:
            raise error_cls(f"{prefix}.{name} must be in [0, 1], got {share}")
        setattr(config, "p_high_res", share_f)
        setattr(config, "high_res_max_crops", high_res_max_crops)


DEFAULT_PDFA_SEO_SPAM_KEYS_PATH: str = (
    "/weka/oe-training-default/rustin/v7-recipe/v9-data/prepared/pdfa_seo_spam_keys.json"
)

#: Calibrated ``mean_loss_weight`` (active non--100 loss tokens/example) for v9 Phase-1 upgraded
#: sources under Dolma2 rev ``5292e5d6``, ``sequence_length=262144``, ``annotation_layout="branched"``,
#: and v8 high-res settings (``p_high_res=0.3 @ 24 crops`` where enabled; ``n=256`` draws/source).
STAGE1_V9_PHASE1_MEAN_LOSS_WEIGHTS: dict[str, float] = {
    "pdfa_transcribe_page": 2391.3203,
    "pdfa_transcribe_page_long": 2096.1406,
    "pdfa_find_page": 37.6406,
    "pdfa_find_page_long": 38.7656,
    "text_rich_chart": 1376.2578,
    "text_rich_diagram": 1341.6172,
    "text_rich_doc": 2580.4375,
    "text_rich_graphic": 1283.8203,
    "text_rich_table": 1937.0547,
    "textocr": 57.8828,
    "sa1b_points": 207.4414,
    "pixmo_points_v2": 275.9219,
}

#: Calibrated ``mean_loss_weight`` for all 6 pointing sources under single-digit coordinate formats
#: (``coord_tokens`` with ``<|coord_0|>..<|coord_9|>`` at IDs 100284..100293, and ``spaced_digits``).
#: ``iso_v8`` keeps v8 pointing configs unchanged for pure coordinate-format ablations; ``v9_clean``
#: keeps SA-1B at ``max_points=60`` with all labels (per v9 source audit) and applies PixMo refusal
#: balancing (``n_easy_samples=0, p_annotated_negatives=0.4``).
STAGE1_V9_COORD_MEAN_LOSS_WEIGHTS: dict[str, dict[str, float]] = {
    "iso_v8_coord_tokens": {
        "pixmo_points_v2": 381.4648,
        "pixmo_count_v2": 46.1641,
        "cosyn_point_v2": 104.7852,
        "lvis_points": 140.7070,
        "sa1b_points": 607.6992,
        "pixmo_multi_points_v2": 148.7695,
    },
    "iso_v8_spaced_digits": {
        "pixmo_points_v2": 477.1055,
        "pixmo_count_v2": 58.9297,
        "cosyn_point_v2": 126.8477,
        "lvis_points": 170.4375,
        "sa1b_points": 817.3398,
        "pixmo_multi_points_v2": 200.8789,
    },
    "v9_clean_coord_tokens": {
        "pixmo_points_v2": 371.5625,
        "pixmo_count_v2": 46.1641,
        "cosyn_point_v2": 104.7852,
        "lvis_points": 140.7070,
        "sa1b_points": 607.6992,
        "pixmo_multi_points_v2": 148.7695,
    },
    "v9_clean_spaced_digits": {
        "pixmo_points_v2": 467.2031,
        "pixmo_count_v2": 58.9297,
        "cosyn_point_v2": 126.8477,
        "lvis_points": 170.4375,
        "sa1b_points": 817.3398,
        "pixmo_multi_points_v2": 200.8789,
    },
}


def apply_v9_phase1_cleanups(
    sources: dict[str, Any],
    *,
    unlock_text_rich_code: bool = False,
    unlock_text_rich_data: bool = False,
    filter_textocr_spam: bool = False,
    clean_sa1b: bool = False,
    sa1b_max_points: int = 60,
    exclude_sa1b_stuff: bool = False,
    pointing_p_annotated_negatives: float | None = None,
    pointing_n_easy_samples: int | None = None,
    coord_format: str = "html-v2",
    drop_empty_olmocr: bool = False,
    filter_pdfa_seo_spam: bool = False,
    pdfa_seo_spam_keys_path: str | None = None,
    fix_sparsetables_html: bool = False,
    filter_chartnet_derived_branches: bool = False,
    filter_babyvision_meta_cot: bool = False,
) -> None:
    """Apply opt-in v9 Phase-1 source hygiene and branching upgrades in place.

    Every option defaults to inert v8-identical behavior.
    """
    from olmo_core.data.multimodal.branched_image_text import BranchedImageTextDatasetConfig
    from olmo_core.data.multimodal.grounding import validate_coord_format
    from olmo_core.data.multimodal.multi_image_datasets import PixMoMultiPointsDatasetConfig
    from olmo_core.data.multimodal.multi_region_grounding import MultiRegionGroundingDatasetConfig
    from olmo_core.data.multimodal.nemotron_image import NemotronImageDatasetConfig
    from olmo_core.data.multimodal.ocr_caption_tars import OcrCaptionTarsDatasetConfig
    from olmo_core.data.multimodal.olmocr import OlmOcrMixDatasetConfig
    from olmo_core.data.multimodal.pdfa_pages import PdfaPagesDatasetConfig
    from olmo_core.data.multimodal.pixmo_points import (
        CoSynPointDatasetConfig,
        PixMoCountDatasetConfig,
        PixMoPointsDatasetConfig,
    )
    from olmo_core.data.multimodal.pixmo_points_v2 import (
        SA1B_STUFF_EXCLUDE_LABELS,
        PixMoCountV2DatasetConfig,
        PixMoPointsV2DatasetConfig,
    )
    from olmo_core.data.multimodal.text_rich_caption import TextRichCaptionDatasetConfig
    from olmo_core.data.multimodal.video_midtraining import VideoMidtrainingDatasetConfig

    validate_coord_format(coord_format)
    if sa1b_max_points < 1:
        raise OLMoConfigurationError(f"sa1b_max_points must be >= 1, got {sa1b_max_points}")
    if pointing_p_annotated_negatives is not None and not (
        0.0 <= pointing_p_annotated_negatives <= 1.0
    ):
        raise OLMoConfigurationError(
            f"pointing_p_annotated_negatives must be in [0, 1], got {pointing_p_annotated_negatives}"
        )
    if pointing_n_easy_samples is not None and pointing_n_easy_samples < 0:
        raise OLMoConfigurationError(
            f"pointing_n_easy_samples must be >= 0, got {pointing_n_easy_samples}"
        )
    pointing_types = (
        PixMoPointsV2DatasetConfig,
        PixMoCountV2DatasetConfig,
        PixMoPointsDatasetConfig,
        PixMoCountDatasetConfig,
        CoSynPointDatasetConfig,
        PixMoMultiPointsDatasetConfig,
        MultiRegionGroundingDatasetConfig,
        BranchedImageTextDatasetConfig,
        VideoMidtrainingDatasetConfig,
    )
    for name, source in sources.items():
        config = getattr(source, "dataset", source)
        if isinstance(config, TextRichCaptionDatasetConfig) and (
            unlock_text_rich_code or unlock_text_rich_data
        ):
            levels = list(config.levels)
            if unlock_text_rich_code and "code" not in levels:
                levels.append("code")
            if unlock_text_rich_data and config.category != "graphic" and "data" not in levels:
                levels.append("data")
            config.levels = tuple(levels)
        if (
            filter_textocr_spam
            and isinstance(config, OcrCaptionTarsDatasetConfig)
            and config.style == "textocr"
        ):
            config.max_consecutive_repeats = 2
            config.repeat_ngram_max = 4
            config.repeat_filter_mode = "drop"
        if (clean_sa1b or sa1b_max_points != 60 or exclude_sa1b_stuff) and (
            name == SA1B_POINTS_SOURCE_NAME and isinstance(config, PixMoPointsV2DatasetConfig)
        ):
            config.max_points = sa1b_max_points
            config.exclude_labels = SA1B_STUFF_EXCLUDE_LABELS if exclude_sa1b_stuff else ()
        if name == "pixmo_points_v2" and isinstance(config, PixMoPointsV2DatasetConfig):
            if pointing_p_annotated_negatives is not None:
                config.p_annotated_negatives = pointing_p_annotated_negatives
            if pointing_n_easy_samples is not None:
                config.n_easy_samples = pointing_n_easy_samples
        if coord_format != "html-v2" and isinstance(config, pointing_types):
            config.coord_format = coord_format
        if drop_empty_olmocr and isinstance(config, OlmOcrMixDatasetConfig):
            config.drop_empty_transcripts = True
        if filter_pdfa_seo_spam and isinstance(config, PdfaPagesDatasetConfig):
            config.filter_seo_spam = True
            if pdfa_seo_spam_keys_path is not None:
                config.seo_spam_keys_path = pdfa_seo_spam_keys_path
            elif config.seo_spam_keys_path is None and Path(
                DEFAULT_PDFA_SEO_SPAM_KEYS_PATH
            ).is_file():
                config.seo_spam_keys_path = DEFAULT_PDFA_SEO_SPAM_KEYS_PATH
        if (
            fix_sparsetables_html
            and name == "nemotron_sparsetables"
            and isinstance(config, BranchedImageTextDatasetConfig)
        ):
            config.fix_sparsetables_merged_cells = True
        if (
            filter_chartnet_derived_branches
            and name == "chartnet_core"
            and isinstance(config, BranchedImageTextDatasetConfig)
        ):
            config.drop_derived_chart_csv_summary = True
        if (
            filter_babyvision_meta_cot
            and name == "nemotron_babyvision"
            and isinstance(config, NemotronImageDatasetConfig)
        ):
            config.drop_user_meta_reasoning = True


# ---------------------------------------------------------------------------------------------
# Stage-1 v8 vision alignment data (``--recipe.data=stage1_v8``)
# ---------------------------------------------------------------------------------------------

STAGE1_V8_BRIDGE_SOURCES: tuple[str, ...] = (
    "pixmo_caption",
    "pixmo_transcript",
)
"""Caption and transcript sources for the v8 alignment bridge, using ``long_caption:`` /
``transcript:`` prompts and ``loss_token_weighting="none"``."""

STAGE1_V8_BRIDGE_LOSS_TARGETS: dict[str, float] = {
    "pixmo_caption": 0.70,
    "pixmo_transcript": 0.30,
}
"""Default per-source loss-mass shares for the v8 alignment bridge."""

STAGE1_V8_ALIGN_DROPPED_V7_BASE: tuple[str, ...] = (
    "dv_qa",
    "figure_qa",
    "plot_qa",
    "cosyn_chemical_exp",
    "cosyn_music_exp",
    "nemotron_cc3m",
    "nemotron_ecd",
    "nemotron_raven",
    "nemotron_textcaps",
    "nemotron_babyvision",
    "nemotron_deepvision",
    "nemotron_fintabnet",
    "nemotron_hopchain",
)
"""Stage-1 v7 base sources excluded from v8 vision alignment."""

STAGE1_V8_ALIGN_EXTRA_SOURCES: tuple[str, ...] = (
    "lvis_points",
    "pixmo_multi_points_v2",
    "localized_narratives",
    "docci",
    "cosyn_derender",
    "datikz_v4",
    "chartnet_core",
    "omniscience_captions",
    "arxivcap_clean",
    "inaturalist",
    "gldv2",
    "olmocr_synthmix",
    "nemotron_wiki_en",
    "nemotron_sparsetables",
)
"""Extended visual sources included in v8 joint alignment."""

STAGE1_V8_ALIGN_PDFA_SOURCES: tuple[str, ...] = ("pdfa_page_ocr",)
"""Single-page PDFA OCR source included in v8 joint alignment."""


def build_stage1_v8_bridge_sources(
    sequence_length: int,
    artifact_root: str = DEFAULT_ALIGNMENT_ARTIFACT_ROOT,
    *,
    split: str = "train",
) -> dict[str, Config]:
    """Configure v8 bridge caption sources with ``style_tag=True`` and
    ``loss_token_weighting="none"``.

    :param sequence_length: Maximum serialized example length.
    :param artifact_root: Directory with the prepared alignment caption selections.
    :param split: ``"train"`` or ``"validation"``.
    """
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if split == "validation":
        return build_stage1_v8_validation_sources(sequence_length, artifact_root)
    if split != "train":
        raise ValueError(f"Unknown alignment split {split!r}")
    return _build_stage1_caption_sources(sequence_length, artifact_root)


def build_stage1_v8_joint_sources(
    sequence_length: int,
    artifact_root: str = DEFAULT_ALIGNMENT_ARTIFACT_ROOT,
    *,
    sa1b_points_dir: str | None = None,
    extra_data_root: str | None = None,
    shard_sources: dict[str, dict[str, Any]] | None = None,
    nemotron_caption_overrides: dict[str, str] | None = None,
    high_res_share: dict[str, float] | None = None,
    high_res_max_crops: int = 24,
    annotation_sampling: str = "all",
) -> dict[str, Config]:
    """Configure visual sources for v8 joint alignment.

    Combines retained stage-1 v7 base sources, single-page PDFA OCR, SA-1B concept points,
    extended visual sources (:data:`STAGE1_V8_ALIGN_EXTRA_SOURCES`), and optional image-text
    shard sources. Multi-annotation sources use ``annotation_sampling`` (``"all"`` by default).
    """
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    if annotation_sampling not in ("all", "one", "documents", "sequence"):
        raise ValueError(f"Unsupported annotation_sampling: {annotation_sampling!r}")

    dropped = set(STAGE1_V8_ALIGN_DROPPED_V7_BASE)
    sources: dict[str, Config] = {
        name: src
        for name, src in build_stage1_v3_sources(
            "joint", sequence_length, artifact_root, filter_pointing_audit=True
        ).items()
        if name not in dropped
    }
    for name, src in build_stage1_nemotron_sources(sequence_length).items():
        if name not in dropped:
            sources[name] = src
    sources["gui_syn"] = build_stage1_gui_syn_source(sequence_length)

    pdfa = build_stage1_pdfa_sources(sequence_length)
    for name in STAGE1_V8_ALIGN_PDFA_SOURCES:
        sources[name] = pdfa[name]

    sources[SA1B_POINTS_SOURCE_NAME] = build_stage1_sa1b_points_source(
        sequence_length, dataset_path=sa1b_points_dir
    )

    extra = build_stage1_extra_sources(sequence_length, extra_data_root=extra_data_root)
    for name in STAGE1_V8_ALIGN_EXTRA_SOURCES:
        sources[name] = extra[name]

    allowed_shard_keys = frozenset({"dataset", "keep_column", "kinds", "max_crops", "style"})
    for name, spec in (shard_sources or {}).items():
        if name == "native_text_replay" or name in sources:
            raise ValueError(f"Duplicate or reserved shard source name: {name!r}")
        if not isinstance(spec, dict):
            raise ValueError(f"shard_sources.{name} must be a mapping, got {type(spec).__name__}")
        unknown_keys = sorted(set(spec) - allowed_shard_keys)
        if unknown_keys:
            raise ValueError(f"shard_sources.{name} has unknown keys: {unknown_keys}")
        dataset_path = spec.get("dataset")
        if not isinstance(dataset_path, str) or not dataset_path:
            raise ValueError(f"shard_sources.{name} must specify a non-empty 'dataset' path")
        max_crops = spec.get("max_crops", 8)
        if isinstance(max_crops, bool) or not isinstance(max_crops, int) or max_crops < 1:
            raise ValueError(f"shard_sources.{name}.max_crops must be a positive integer")
        sources[name] = build_stage1_shard_source(
            sequence_length,
            dataset_path,
            keep_column=spec.get("keep_column"),
            kinds=parse_shard_kinds(spec.get("kinds")),
            max_crops=max_crops,
            style=spec.get("style"),
        )

    apply_nemotron_caption_overrides(sources, nemotron_caption_overrides or {})
    set_annotation_sampling(sources, annotation_sampling)
    apply_high_res_share(sources, high_res_share or {}, high_res_max_crops)

    return dict(sorted(sources.items()))


def build_stage1_v8_validation_sources(
    sequence_length: int, artifact_root: str = DEFAULT_ALIGNMENT_ARTIFACT_ROOT
) -> dict[str, Config]:
    """Validation sources for v8 alignment (``long_caption:`` / ``transcript:`` prompts with
    ``loss_token_weighting="none"``)."""
    return build_stage1_v3_validation_sources(sequence_length, artifact_root)
