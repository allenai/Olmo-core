"""Registry of audited v9 mid-training dataset sources (Pillars 1-10).

Maps every prepared v9 source under :data:`V9_PREPARED_ROOT` to its reusable ``olmo_core`` dataset
config (:class:`BranchedImageTextDatasetConfig`, :class:`MultiRegionGroundingDatasetConfig`,
:class:`InterleavedImageTextDatasetConfig`, or :class:`VideoMidtrainingDatasetConfig`).

Sources are explicitly partitioned into:
  - :data:`STAGE1_V9_ADOPT_SOURCES` (39 adopted, audited & decontaminated sources)
  - :data:`STAGE1_V9_PILOT_SOURCES` (10 small-weight pilot-first sources)
"""

from __future__ import annotations

import os
from typing import Collection, Optional

from olmo_core.config import Config
from olmo_core.data.multimodal.branched_image_text import BranchedImageTextDatasetConfig
from olmo_core.data.multimodal.grounding import validate_coord_format
from olmo_core.data.multimodal.interleaved_image_text import InterleavedImageTextDatasetConfig
from olmo_core.data.multimodal.multi_region_grounding import MultiRegionGroundingDatasetConfig
from olmo_core.data.multimodal.sft_common import AnnotationSampling, SftMessageFormat
from olmo_core.data.multimodal.video_midtraining import VideoMidtrainingDatasetConfig
from olmo_core.exceptions import OLMoConfigurationError

__all__ = [
    "V9_PREPARED_ROOT",
    "STAGE1_V9_ADOPT_SOURCES",
    "STAGE1_V9_PILOT_SOURCES",
    "STAGE1_V9_ISOLATED_SOURCES",
    "STAGE1_V9_ALL_SOURCES",
    "STAGE1_V9_HARD_REJECTED_SOURCES",
    "build_stage1_v9_sources",
    "build_regenerated_video_source",
]

V9_PREPARED_ROOT = "/weka/oe-training-default/rustin/v7-recipe/v9-data/prepared"

#: Audited v9 sources locked for adoption (Pillars 1-9; 39 sources).
STAGE1_V9_ADOPT_SOURCES: tuple[str, ...] = (
    # Pillar 1 — Docs & Tables
    "doclaynet_layout",
    "fintabnet_otsl",
    # Pillar 2 — Charts, Diagrams & College STEM
    "pubmedvision_clean",
    "rocov2_clean",
    "spiqa_captions",
    "decimer_smiles",
    "libretexts_clean",
    # Pillar 3 — Dense Captions, Entities & Art
    "dci_human",
    "metmuseum_catalogue",
    # Pillar 4 — Multi-FPS Video, Ego & Robotics
    "molmo2_cap",
    "molmo2_videopoint",
    "molmo2_videotrack",
    "plm_sav_rcap",
    "ego4d_clean",
    "egoexo4d_keysteps",
    "ssv2",
    "robovqa_human",
    # Pillar 5 — Pointing
    "cap_region_points",
    "refspatial_vacant",
    "robopoint_clean",
    # Pillar 6 — Web UI-to-Code & GUI Grounding
    "groundcua",
    "os_atlas_amex",
    "widget_cap",
    "uibert",
    "android_world",
    "guiact_web_single",
    "guienv",
    "webcode2m_en",
    "molmoweb2_grounding",
    "molmoweb2_qa",
    # Pillar 7 — 2D Boxes & Regions
    "vg_regions",
    "objects365_boxes",
    "refcoco_clean",
    "vg_phrasecut_attr",
    # Pillar 8 — Interleaved Web Docs
    "obelics_hq",
    # Pillar 9 — Clean Real Scene OCR & Handwriting
    "hiertext_clean",
    "textocr_clean",
    "iam_line",
    "gnhk_handwriting",
)

#: Opt-in pilot-first v9 sources (zero default loss share; require explicit v9_include_pilots=True).
STAGE1_V9_PILOT_SOURCES: tuple[str, ...] = (
    "page_omr_pilot",
    "mmsvg_pilot",
    "vst_si_pilot",
    "vst_mi_pilot",
    "mint_pdf_pilot",
    "mint_arxiv_figcap_pilot",
    "spatialvid_pilot",
    "ego4d_nlq_pilot",
    "academic_3dpoints_pilot",
    "molmo3_3ddet_ordinal_pilot",
    # Track C-1 Programmatic Tier B pilot builds (opt-in only; calibrate after cleanup)
    "synth_multipanel_charts",
    "synth_som_grounding",
    "synth_degraded_pdf_ocr",
    "synth_ui_code",
    "synth_ui_grounding",
    "synth_siglip2_dci_contrastive",
    "synth_siglip2_mirror_contrastive",
)

#: Sources whose sibling turns MUST NEVER be concatenated into a flat causal "sequence".
#: Under ``annotation_sampling="all"`` (branched prefix sharing), siblings attend only to the
#: shared image prefix and are masked from each other; under ``"sequence"`` or ``"documents"``,
#: these sources stay strictly isolated as ``"documents"``.
STAGE1_V9_ISOLATED_SOURCES: frozenset[str] = frozenset(
    {
        "doclaynet_layout",
        "page_omr_pilot",
        "plm_sav_rcap",
        "robovqa_human",
        "widget_cap",
        "vg_regions",
        "refcoco_clean",
        "academic_3dpoints_pilot",
        "molmo3_3ddet_ordinal_pilot",
        "synth_multipanel_charts",
        "synth_som_grounding",
    }
)

STAGE1_V9_ALL_SOURCES: tuple[str, ...] = STAGE1_V9_ADOPT_SOURCES + STAGE1_V9_PILOT_SOURCES

#: Explicitly blocked sources (never admit into v9 training).
STAGE1_V9_HARD_REJECTED_SOURCES: frozenset[str] = frozenset(
    {
        "plm_fgqa",
        "os_atlas_windows",
        "os_atlas_macos",
        "os_atlas_linux",
        "os_atlas_ricosca",
        "pubmedvision_digital_photography",
        "mint_arxiv_paper_text",
        "ubertext",
        "vg_phrasecut_relations",
        "molmo3_3ddet_v3det",
        "spiqa_stock_figure_qa",
        "egoexo4d_val_takes",
    }
)


def build_stage1_v9_sources(
    sequence_length: int,
    prepared_root: str = V9_PREPARED_ROOT,
    *,
    include_pilots: bool = False,
    coord_format: str = "html-v2",
    message_format: SftMessageFormat = "document",
    annotation_sampling: AnnotationSampling = "documents",
    max_regions_per_image: int = 10,
    gui_point_prob: float = 0.7,
    include_sources: Optional[Collection[str]] = None,
) -> dict[str, Config]:
    """Build dataset configs for audited v9 mid-training sources.

    :param sequence_length: Maximum serialized example token length.
    :param prepared_root: Directory containing prepared ``IndexedArrow`` subdirectories.
    :param include_pilots: Whether to include :data:`STAGE1_V9_PILOT_SOURCES` in addition to
        :data:`STAGE1_V9_ADOPT_SOURCES` (ignored if ``include_sources`` is explicitly given).
    :param coord_format: Coordinate encoding propagated to all pointing, 2D-box, GUI, 3D-cue,
        and video grounding sources (``"html-v2"`` | ``"spaced_digits"`` | ``"coord_tokens"``).
    :param message_format: ``"document"`` (default for MT) or ``"qwen3"``.
    :param annotation_sampling: Default multi-branch layout for non-leaking sources. Sources
        whose turns could leak answers across a shared sequence (DocLayNet, RefCOCO, WidgetCap,
        RoboVQA, 3D pilots) always isolate turns with ``"documents"``.
    :param max_regions_per_image: Epoch-seeded region cap per image for multi-region datasets.
    :param gui_point_prob: Per-turn click-point vs box ratio on GUI sources (default ``0.7``;
        the prompt strictly decides ``<points>`` vs ``<boxes>``).
    :param include_sources: Optional explicit subset of source names to build.
    """
    if sequence_length <= 0:
        raise OLMoConfigurationError(f"sequence_length must be positive, got {sequence_length!r}")
    validate_coord_format(coord_format)

    if include_sources is not None:
        wanted = set(include_sources)
        rejected = sorted(wanted & STAGE1_V9_HARD_REJECTED_SOURCES)
        if rejected:
            raise OLMoConfigurationError(f"Refusing to build hard-rejected v9 sources: {rejected}")
        unknown = sorted(wanted - set(STAGE1_V9_ALL_SOURCES))
        if unknown:
            raise OLMoConfigurationError(f"Unknown v9 sources requested: {unknown}")
    else:
        wanted = set(STAGE1_V9_ALL_SOURCES if include_pilots else STAGE1_V9_ADOPT_SOURCES)

    def _p(name: str) -> str:
        return os.path.join(prepared_root, name)

    def _simple_caption(
        name: str, style: str, *, max_crops: int = 8
    ) -> BranchedImageTextDatasetConfig:
        return BranchedImageTextDatasetConfig(
            dataset_path=_p(name),
            caption_column="text",
            style=style,
            max_crops=max_crops,
            max_sequence_length=sequence_length,
            coord_format=coord_format,
            message_format=message_format,
            annotation_sampling="documents",
            loss_token_weighting="none",
        )

    def _resolve_sampling(
        name: str,
        explicit: Optional[AnnotationSampling],
    ) -> AnnotationSampling:
        if explicit is not None:
            return explicit
        if name in STAGE1_V9_ISOLATED_SOURCES:
            # Isolated sources may use branched prefix sharing ("all") where sibling attention is
            # masked, or "documents", NEVER flat causal "sequence".
            if annotation_sampling == "all":
                return "all"
            return "documents"
        return annotation_sampling

    def _branched(
        name: str,
        *,
        max_crops: int = 8,
        sampling: Optional[AnnotationSampling] = None,
        max_branches: Optional[int] = None,
    ) -> BranchedImageTextDatasetConfig:
        eff_sampling = _resolve_sampling(name, sampling)
        return BranchedImageTextDatasetConfig(
            dataset_path=_p(name),
            branches_column="branches",
            max_crops=max_crops,
            max_sequence_length=sequence_length,
            max_branches_per_example=max_branches,
            coord_format=coord_format,
            message_format=message_format,
            annotation_sampling=eff_sampling,
            loss_token_weighting="none",
        )

    def _regions(
        name: str,
        *,
        max_crops: int = 8,
        max_regions: int = max_regions_per_image,
        reverse_cap_prob: float = 0.0,
        gui_pt_prob: float = 0.0,
        sampling: Optional[AnnotationSampling] = None,
    ) -> MultiRegionGroundingDatasetConfig:
        eff_sampling = _resolve_sampling(name, sampling)
        return MultiRegionGroundingDatasetConfig(
            dataset_path=_p(name),
            max_crops=max_crops,
            max_sequence_length=sequence_length,
            max_regions_per_image=max_regions,
            coord_format=coord_format,
            gui_point_prob=gui_pt_prob,
            reverse_region_caption_prob=reverse_cap_prob,
            message_format=message_format,
            annotation_sampling=eff_sampling,
            loss_token_weighting="none",
        )

    def _interleaved(
        name: str, *, max_images: int = 8, max_crops_per_image: int = 4, max_total_crops: int = 24
    ) -> InterleavedImageTextDatasetConfig:
        return InterleavedImageTextDatasetConfig(
            dataset_path=_p(name),
            segments_column="segments",
            branches_column=None,
            max_images=max_images,
            max_crops_per_image=max_crops_per_image,
            max_total_crops=max_total_crops,
            max_sequence_length=sequence_length,
            message_format=message_format,
            annotation_sampling="documents",
            loss_token_weighting="none",
        )

    def _multi_img_branches(
        name: str, *, max_images: int = 4, max_crops_per_image: int = 4, max_total_crops: int = 16
    ) -> InterleavedImageTextDatasetConfig:
        return InterleavedImageTextDatasetConfig(
            dataset_path=_p(name),
            segments_column=None,
            branches_column="branches",
            max_images=max_images,
            max_crops_per_image=max_crops_per_image,
            max_total_crops=max_total_crops,
            max_sequence_length=sequence_length,
            message_format=message_format,
            annotation_sampling=_resolve_sampling(name, None),
            loss_token_weighting="none",
        )

    def _video(
        name: str,
        fps_mode: str,
        *,
        frame_max_crops: int = 0,
        sampling: Optional[AnnotationSampling] = None,
        max_turns_per_doc: Optional[int] = None,
        max_frames_override: Optional[int] = None,
        preserve_required_times_exact: bool = False,
        video_sequence_length: Optional[int] = None,
    ) -> VideoMidtrainingDatasetConfig:
        eff_sampling = _resolve_sampling(name, sampling)
        eff_seq_len = (
            video_sequence_length if video_sequence_length is not None else sequence_length
        )
        return VideoMidtrainingDatasetConfig(
            dataset_path=_p(name),
            default_fps_mode=fps_mode,
            max_frames_override=max_frames_override,
            preserve_required_times_exact=preserve_required_times_exact,
            frame_max_crops=frame_max_crops,
            coord_format=coord_format,
            max_sequence_length=eff_seq_len,
            message_format=message_format,
            annotation_sampling=eff_sampling,
            max_turns_per_doc=max_turns_per_doc if eff_sampling == "documents" else None,
            loss_token_weighting="none",
        )

    all_builders: dict[str, Config] = {
        # Pillar 1 — Docs & Tables
        "doclaynet_layout": _regions("doclaynet_layout", max_crops=12, max_regions=10),
        "fintabnet_otsl": _simple_caption("fintabnet_otsl", "table_html", max_crops=8),
        # Pillar 2 — Charts, Diagrams & College STEM
        "pubmedvision_clean": _simple_caption("pubmedvision_clean", "medical_caption", max_crops=8),
        "rocov2_clean": _simple_caption("rocov2_clean", "medical_caption", max_crops=8),
        "spiqa_captions": _simple_caption("spiqa_captions", "stem_figure_caption", max_crops=8),
        "decimer_smiles": _simple_caption("decimer_smiles", "chemistry_smiles", max_crops=6),
        "libretexts_clean": _simple_caption("libretexts_clean", "stem_figure_caption", max_crops=8),
        "page_omr_pilot": _branched("page_omr_pilot", max_crops=12),
        "mmsvg_pilot": _branched("mmsvg_pilot", max_crops=6),
        # Pillar 3 — Dense Captions, Entities & Art
        "dci_human": _branched("dci_human", max_crops=12, max_branches=8),
        "metmuseum_catalogue": _branched("metmuseum_catalogue", max_crops=8, sampling="one"),
        # Pillar 4 — Multi-FPS Video, Ego & Robotics (overview-only single crop = 198 tok/frame)
        "molmo2_cap": _video("molmo2_cap", "narrative"),
        "molmo2_videopoint": _video("molmo2_videopoint", "narrative"),
        "molmo2_videotrack": _video("molmo2_videotrack", "high_motion"),
        "plm_sav_rcap": _video("plm_sav_rcap", "narrative"),
        "ego4d_clean": _video("ego4d_clean", "long_horizon"),
        "egoexo4d_keysteps": _video("egoexo4d_keysteps", "long_horizon"),
        "ssv2": _video("ssv2", "high_motion"),
        "robovqa_human": _video("robovqa_human", "high_motion"),
        "spatialvid_pilot": _video("spatialvid_pilot", "high_motion"),
        "ego4d_nlq_pilot": _video("ego4d_nlq_pilot", "narrative"),
        # Pillar 5 — Pointing
        "cap_region_points": _regions("cap_region_points", max_crops=8, max_regions=8),
        "refspatial_vacant": _regions("refspatial_vacant", max_crops=8, max_regions=8),
        "robopoint_clean": _regions("robopoint_clean", max_crops=8, max_regions=8),
        # Pillar 6 — Web UI-to-Code & GUI Grounding (70/30 click-vs-box where prompt decides format)
        "groundcua": _regions(
            "groundcua", max_crops=12, max_regions=10, gui_pt_prob=gui_point_prob
        ),
        "os_atlas_amex": _regions(
            "os_atlas_amex", max_crops=8, max_regions=10, gui_pt_prob=gui_point_prob
        ),
        "widget_cap": _regions(
            "widget_cap", max_crops=8, max_regions=8, gui_pt_prob=gui_point_prob
        ),
        "uibert": _regions("uibert", max_crops=8, max_regions=8, gui_pt_prob=gui_point_prob),
        "android_world": _regions(
            "android_world", max_crops=8, max_regions=8, gui_pt_prob=gui_point_prob
        ),
        "guiact_web_single": _regions(
            "guiact_web_single", max_crops=12, max_regions=8, gui_pt_prob=gui_point_prob
        ),
        "guienv": _regions("guienv", max_crops=12, max_regions=10, gui_pt_prob=gui_point_prob),
        "webcode2m_en": _simple_caption("webcode2m_en", "html_code", max_crops=12),
        "molmoweb2_grounding": _regions(
            "molmoweb2_grounding", max_crops=12, max_regions=10, gui_pt_prob=gui_point_prob
        ),
        "molmoweb2_qa": _branched("molmoweb2_qa", max_crops=12),
        # Pillar 7 — 2D Boxes, Regions & Spatial Pilot
        "vg_regions": _regions("vg_regions", max_crops=8, max_regions=10, reverse_cap_prob=0.75),
        "objects365_boxes": _regions("objects365_boxes", max_crops=8, max_regions=10),
        "refcoco_clean": _regions(
            "refcoco_clean", max_crops=8, max_regions=10, reverse_cap_prob=0.2
        ),
        "vg_phrasecut_attr": _regions("vg_phrasecut_attr", max_crops=8, max_regions=10),
        "vst_si_pilot": _branched("vst_si_pilot", max_crops=8),
        "vst_mi_pilot": _multi_img_branches("vst_mi_pilot", max_images=4, max_crops_per_image=4),
        # Pillar 8 — Interleaved Web & PDF Docs
        "obelics_hq": _interleaved(
            "obelics_hq", max_images=8, max_crops_per_image=4, max_total_crops=24
        ),
        "mint_pdf_pilot": _interleaved(
            "mint_pdf_pilot", max_images=8, max_crops_per_image=4, max_total_crops=24
        ),
        "mint_arxiv_figcap_pilot": _simple_caption(
            "mint_arxiv_figcap_pilot", "stem_figure_caption", max_crops=8
        ),
        # Pillar 9 — Clean Real Scene OCR & Handwriting
        "hiertext_clean": _simple_caption("hiertext_clean", "textocr", max_crops=12),
        "textocr_clean": _simple_caption("textocr_clean", "textocr", max_crops=12),
        "iam_line": _simple_caption("iam_line", "handwriting_ocr", max_crops=8),
        "gnhk_handwriting": _simple_caption("gnhk_handwriting", "handwriting_ocr", max_crops=12),
        # Pillar 10 — Plain-Language Real-Sensor 3D Pilots
        "academic_3dpoints_pilot": _branched("academic_3dpoints_pilot", max_crops=8),
        "molmo3_3ddet_ordinal_pilot": _branched("molmo3_3ddet_ordinal_pilot", max_crops=8),
        # Track C-1 Programmatic Tier B Pilots (opt-in only; charts & SoM use branched prefix sharing
        # under branched layout; contrastive builds bounded to 2 images / 8 total crops)
        "synth_multipanel_charts": _branched(
            "synth_multipanel_charts",
            max_crops=8,
            sampling="all" if annotation_sampling == "all" else "documents",
        ),
        "synth_som_grounding": _branched(
            "synth_som_grounding",
            max_crops=8,
            sampling="all" if annotation_sampling == "all" else "documents",
        ),
        "synth_degraded_pdf_ocr": _simple_caption(
            "synth_degraded_pdf_ocr", "document_ocr", max_crops=12
        ),
        "synth_ui_code": _simple_caption("synth_ui_code", "html_code", max_crops=12),
        "synth_ui_grounding": _regions(
            "synth_ui_grounding", max_crops=12, max_regions=10, gui_pt_prob=gui_point_prob
        ),
        "synth_siglip2_dci_contrastive": _multi_img_branches(
            "synth_siglip2_dci_contrastive", max_images=2, max_crops_per_image=4, max_total_crops=8
        ),
        "synth_siglip2_mirror_contrastive": _multi_img_branches(
            "synth_siglip2_mirror_contrastive",
            max_images=2,
            max_crops_per_image=4,
            max_total_crops=8,
        ),
    }
    assert set(all_builders) == set(STAGE1_V9_ALL_SOURCES)
    return {k: all_builders[k] for k in sorted(wanted)}


#: Strict per-frame decoded PTS drift tolerance (seconds) enforced by default for
#: teacher-regenerated video sources (empirically 11x the observed 5.0 ms max drift on
#: exact physical timestamps across 250 real MP4s, while strictly rejecting >= 2-frame drift).
REGENERATED_VIDEO_EXACT_TIME_TOL_SEC: float = 0.055
REGENERATED_VIDEO_MAX_EXACT_TIME_TOL_SEC: float = 0.10


def build_regenerated_video_source(
    dataset_path: str,
    *,
    sequence_length: int = 16384,
    coord_format: str = "html-v2",
    message_format: SftMessageFormat = "document",
    annotation_sampling: AnnotationSampling = "all",
    max_frames_override: Optional[int] = None,
    exact_time_tol_sec: float = REGENERATED_VIDEO_EXACT_TIME_TOL_SEC,
) -> VideoMidtrainingDatasetConfig:
    """Build a production :class:`VideoMidtrainingDatasetConfig` for teacher-regenerated video
    datasets (e.g., Track T2 Koala, Track T3a Action100M).

    Enforces ``preserve_required_times_exact=True``, strict ``exact_time_tol_sec=0.055`` (55 ms,
    capped at 100 ms), ``default_fps_mode='long_horizon'`` (up to 64 exact teacher frames), and
    ``max_sequence_length >= 16384`` so regenerated video training cannot silently drop, clamp,
    or drift off teacher-sampled frames.
    """
    import math

    validate_coord_format(coord_format)
    if sequence_length < 16384:
        raise OLMoConfigurationError(
            f"Regenerated video sources require sequence_length >= 16384 for long-horizon exact "
            f"teacher-frame parity, got {sequence_length}."
        )
    if (
        isinstance(exact_time_tol_sec, bool)
        or not math.isfinite(float(exact_time_tol_sec))
        or not (0.0 < float(exact_time_tol_sec) <= REGENERATED_VIDEO_MAX_EXACT_TIME_TOL_SEC)
    ):
        raise OLMoConfigurationError(
            f"Regenerated video sources require exact_time_tol_sec in "
            f"(0.0, {REGENERATED_VIDEO_MAX_EXACT_TIME_TOL_SEC}], got {exact_time_tol_sec!r}."
        )
    return VideoMidtrainingDatasetConfig(
        dataset_path=dataset_path,
        default_fps_mode="long_horizon",
        max_frames_override=max_frames_override,
        preserve_required_times_exact=True,
        exact_time_tol_sec=float(exact_time_tol_sec),
        frame_max_crops=0,
        coord_format=coord_format,
        max_sequence_length=sequence_length,
        message_format=message_format,
        annotation_sampling=annotation_sampling,
        loss_token_weighting="none",
    )
