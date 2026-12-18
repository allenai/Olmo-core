"""Mixed text-and-vision midtraining through the shared internal experiment runner."""

import json
import logging
from collections.abc import Collection
from dataclasses import dataclass, field, fields
from math import isfinite
from pathlib import Path
from typing import Any

from olmo_core.config import Config, DType, _clean_opts
from olmo_core.data import InstanceFilterConfig, NumpyFSLDatasetConfig, TokenizerConfig
from olmo_core.data.composable import InstanceSourceConfig
from olmo_core.data.multimodal.alignment import MultimodalMixtureConfig
from olmo_core.data.multimodal.mixture_data_loader import MixtureDataLoaderConfig
from olmo_core.data.multimodal.pretraining_replay import (
    ComposableTextReplayConfig,
    PretrainingReplayConfig,
)
from olmo_core.data.multimodal.sft_common import AnnotationSampling
from olmo_core.data.source_mixture import SourceMixtureDatasetConfig, SourceMixtureList
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.io import is_url, normalize_path, resource_path
from olmo_core.launch.beaker import BeakerLaunchConfig
from olmo_core.nn.attention import AttentionConfig
from olmo_core.nn.attention.backend import AttentionBackendName
from olmo_core.nn.attention.kda import KimiDeltaAttentionConfig
from olmo_core.nn.ddp.block import OLMoDDPTransformerBlockConfig
from olmo_core.nn.moe import EmoRouterConfig
from olmo_core.nn.moe.v2.ep_config import ExpertParallelPath, ExpertParallelSchedule
from olmo_core.nn.transformer import OLMoDDPModelConfig
from olmo_core.nn.vision import (
    Molmo2TokenIds,
    MultimodalLMConfig,
    VisionConnectorConfig,
)
from olmo_core.optim import (
    ConstantScheduler,
    CosWithWarmup,
    OptimGroupOverride,
    PerGroupScheduler,
    Scheduler,
    SchedulerUnits,
)
from olmo_core.optim.multimodal_optimizer import MultimodalOLMoDDPOptimizerConfig
from olmo_core.train import CheckpointerConfig, Duration, LoadStrategy, TrainerConfig
from olmo_core.train.callbacks import (
    CheckpointerCallback,
    ConfigSaverCallback,
    GarbageCollectorCallback,
    GPUMemoryMonitorCallback,
)
from olmo_core.train.callbacks.multimodal import (
    InitializeMultimodalModelCallback,
    MultimodalBeakerCallback,
    MultimodalCheckpointerCallback,
    MultimodalMetricSaverCallback,
    MultimodalWandBCallback,
    RestoreMetricsCallback,
)
from olmo_core.train.common import DurationUnit
from olmo_core.train.train_module.transformer.multimodal_train_module import (
    MultimodalOLMoDDPTrainModuleConfig,
)

from .experiment import CliContext, ExperimentConfig
from .vision_alignment import _STAGE1_V3_POST_SETUP, CONNECTOR_WEIGHT_DECAY
from .vision_alignment import _build_launch as _build_alignment_launch
from .vision_alignment import (
    _check_text_lm_matches_checkpoint,
    _checkpoint_lm_config,
    _image_token_rows,
    _load_text_config,
    _restore_pretraining_router_lb,
    _uses_document_mode,
    adapt_text_group_overrides,
    connector_group_overrides,
    parse_cli_args,
    reconcile_connector_group_overrides,
    resolve_hf_datasets_cache_dir,
    run,
    set_hf_datasets_cache,
    text_lm_group_overrides,
    text_train_settings,
)
from .vision_alignment_data import (
    DEFAULT_ALIGNMENT_ARTIFACT_ROOT,
    SA1B_POINTS_SOURCE_NAME,
    STAGE1_EXTRA_SOURCES,
    STAGE1_PDFA_SOURCES,
    STAGE1_V3_DOCUMENTS_FILTERED_POINTING_MEAN_LOSS_WEIGHTS,
    STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS,
    STAGE1_V3_FILTERED_POINTING_MEAN_LOSS_WEIGHTS,
    STAGE1_V3_LOSS_TARGETS,
    STAGE1_V3_MEAN_LOSS_WEIGHTS,
    STAGE1_V4_LOSS_TARGETS,
    STAGE1_V5_LOSS_TARGETS,
    STAGE1_V6_LOSS_TARGETS,
    STAGE1_V7_GUI_SYN_MEAN_LOSS_WEIGHT,
    STAGE1_V7_LOSS_TARGETS,
    STAGE1_V7_NEMOTRON_MEAN_LOSS_WEIGHTS,
    apply_high_res_share,
    apply_nemotron_caption_overrides,
    apply_v9_phase1_cleanups,
    build_stage1_extra_sources,
    build_stage1_gui_syn_source,
    build_stage1_nemotron_sources,
    build_stage1_pdfa_sources,
    build_stage1_sa1b_points_source,
    build_stage1_shard_source,
    build_stage1_v3_sources,
    parse_shard_kinds,
    scale_visual_loss_shares,
    set_annotation_sampling,
    with_added_loss_shares,
)
from .vision_midtraining_data import (
    DEFAULT_MIDTRAINING_ARTIFACT_ROOT,
    DEFAULT_VISUAL_EXAMPLE_WEIGHTS,
    DEFAULT_VISUAL_LOSS_SHARES,
    DEFAULT_VISUAL_MEAN_LOSS_WEIGHTS,
    TEXT_SOURCE_NAME,
    build_visual_sources,
    loss_mass_targets,
)

_DOLMA2_REVISION = "5292e5d6c0f40b67cc765fe41bec991cf4345b5c"
log = logging.getLogger(__name__)
_SOURCE_MIX_PATH = "src/olmo_core/data/source_mixtures/OLMo3-32B-midtraining-modelnamefilter.yaml"
_LEGACY_MAX_TOKENS = 50_000_000_000
_LEGACY_CONNECTOR_LR_SCALE = 2.0
_V8_CONNECTOR_LR_SCALE = 1.0
_VISION_LR_DIVISOR = 10
"""Connector (2.0x LM LR / 0 WD on midtraining and stage1_v3–v6; 1.0x LM LR / 0.01 projection WD
on stage1_v7) and vision (1/10 LM LR, zero weight decay) optimizer scales for mixed midtraining."""
_NUM_NODES = 2
"""Mixed midtraining runs on two eight-GPU nodes, as Rustin ran it, unless the caller passes a node
count (the merged mid-training + long-context stage runs on the text stage's eight)."""
_STAGE1_V3_MEANS = {8192: STAGE1_V3_MEAN_LOSS_WEIGHTS, 65536: STAGE1_V3_MEAN_LOSS_WEIGHTS}
"""Stage-1 v3 means by the sequence lengths they were measured at (identical at both)."""


def _stage1_v3_means_length(sequence_length: int) -> int | None:
    """The calibrated length whose stage-1 v3 means hold at ``sequence_length``: itself, or
    65,536 for longer sequences (the 256K stage). The means were identical at 8,192 and 65,536
    because no sampled example (nor documents-mode draw, at most 26,864 tokens) reached the
    budget, so a longer budget truncates nothing either."""
    if sequence_length in _STAGE1_V3_MEANS:
        return sequence_length
    return 65536 if sequence_length > 65536 else None


@dataclass
class MixedMidtrainingRecipeConfig(Config):
    """Inputs for a multimodal continuation of a joint-alignment checkpoint.

    Component-level overrides are applied after constructing the defaults. The token
    budget sizes both the text mixture and the learning-rate schedule; a shorter trainer
    duration or hard stop does not shorten either of those horizons.
    """

    parent_checkpoint: str | None = None
    """Vision-alignment checkpoint to continue from (model-only handoff): the endpoint of any
    alignment stage (bridge, perception or joint), so stage ablations can feed midtraining.
    Set this or ``pretraining_checkpoint``."""
    pretraining_checkpoint: str | None = None
    """Text LM checkpoint to start from without vision alignment: the vision encoder and the
    connector are initialized as alignment's bridge initializes them (pretrained SigLIP, a fresh
    connector, image-token embedding rows). Set this or ``parent_checkpoint``."""
    vision_model_id: str = "google/siglip2-so400m-patch14-384"
    """Vision encoder loaded when starting from ``pretraining_checkpoint``."""
    vision_revision: str = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"
    text_config: str | None = None
    """Path to the text team's resolved mid-training ``config.json``.

    When set, the text mixture, token budget, global batch, LM learning rate and schedule,
    optimizer and train-module settings, trainer bookkeeping and launch resources are inherited
    from it; the connector and vision learning rates scale with the LM's. Without it, the
    legacy s002 recipe applies (OLMo 3 32B midtraining mix, LM learning rate 1e-5, EP8).
    """
    text_loss_share: float | None = None
    """Target text fraction of expected supervised-token loss mass (default ``0.9``; ``1.0`` is
    text-only)."""
    visual_example_weights: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_VISUAL_EXAMPLE_WEIGHTS)
    )
    """Relative example weights within the unreserved portion of visual loss mass."""
    visual_loss_shares: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_VISUAL_LOSS_SHARES)
    )
    """Reserved shares of aggregate visual loss mass, disjoint from example-weighted sources."""
    sequence_length: int = 8192
    """Training sequence length. With a composable ``text_source`` (see :func:`build_config`) it
    is the text config's ``train_module.max_sequence_length``."""
    max_tokens: int | None = None
    """Token-position budget, rounded up to a whole number of global batches. ``None`` uses the
    text config's budget, else 50B tokens. Required when the text config's duration is in epochs
    (the merged mid-training + long-context stage)."""
    max_crops: int = 8
    text_mean_loss_weight: float | None = None
    """Mean loss weight (``sum(loss_masks)``) per example of a masked text source, such as the
    merged stage's 65K instances with their masked chunk boundaries. Required for masked text
    unless ``dataset.mean_loss_weight.text_midtraining`` is set."""
    pack_max_crops: int | None = None
    """Image crops one packed sequence may hold. ``None``: 64 per 8,192 tokens."""
    pack_buffer_size: int | None = None
    """Examples the packer chooses from when filling a sequence. ``None``: 48 per 8,192 tokens,
    so a 65K sequence fills as fully as an 8K one."""
    source_mix_path: str = _SOURCE_MIX_PATH
    text_dataset: NumpyFSLDatasetConfig | None = None
    """Optional explicit text dataset, required for a non-Dolma2 parent tokenizer."""
    alignment_artifact_root: str = DEFAULT_ALIGNMENT_ARTIFACT_ROOT
    midtraining_artifact_root: str = DEFAULT_MIDTRAINING_ARTIFACT_ROOT
    output_root: str = (
        "/weka/oe-training-default/rustin/experiments/vision-moe/vision-midtraining/checkpoints"
    )
    work_dir: str = "/weka/oe-training-default/rustin/dataset-cache/mixed-midtraining"
    hf_cache_dir: str | None = "/weka/oe-training-default/rustin/hf-cache/hub"
    """The Hugging Face Hub cache (tokenizer and vision-encoder downloads)."""
    hf_datasets_cache_dir: str | None = None
    """The ``HF_DATASETS_CACHE`` of the launched job: where the ``datasets`` library builds the
    Arrow caches of the parquet sources (olmOCR-mix, FineVision, MM-FineReason), once, shared by
    every job, instead of on each node's local disk (the library default, ``~/.cache``, which a
    full node disk turns into ``OSError: Not enough disk space``). Derived from ``hf_cache_dir``
    when the recipe is built, as :class:`~olmo_core.internal.vision_alignment.VisionAlignmentRecipeConfig`
    derives it; an explicit value wins, and an explicit ``null`` leaves the library default in
    place. Set in the launch environment (this recipe's own launch and a launcher-supplied one,
    such as scaling-ladders'), and exported by the training process when the environment lacks
    it."""
    tokenizer_revision: str | None = None
    prefetch_workers: int | None = None
    """Per-rank threads that load and preprocess examples ahead of the GPU step. ``None`` uses the
    text config's ``data_loader.num_workers`` (else 8). A ``recipe`` field so it can be set where
    ``--data_loader.*`` overrides also reach the text team's own loader (scaling-ladders)."""
    document_mode: bool | None = None
    """How packed examples are isolated in the language model. ``None``: document boundaries
    for recurrent (KDA) LMs, with the FLA kernels that support them. ``False``: no boundaries, the
    text team's kernels (``kernel_fun``), packed examples separated only by their tokens as text
    pretraining packs documents."""
    prefetch_max_in_flight: int | None = None
    """Examples the loader may hold preprocessed ahead of consumption per rank. ``None`` is the
    loader's default, ``max(2 * prefetch_workers, 4)``, which is less than one rank batch of
    examples; a deeper queue lets the loader work through the GPU step."""
    prefetch_processes: bool = False
    """Load examples in forked worker processes instead of threads (see
    :attr:`~olmo_core.data.multimodal.mixture_data_loader.MixtureDataLoaderConfig.prefetch_processes`):
    the sources are memory-mapped from Weka, and a loading thread that page-faults holds the
    interpreter lock, so one slow read stalls every loading thread of the rank; same batches and
    checkpoints. Off by default; turn it on, with :attr:`batch_prefetch_process`."""
    batch_prefetch_depth: int = 2
    """Finished rank batches the loader builds ahead on a background thread, so the trainer's
    fetch returns as soon as one is queued (the batch order and the checkpointed cursor are the
    thread-free loader's; see
    :attr:`~olmo_core.data.multimodal.mixture_data_loader.MixtureDataLoaderConfig.batch_prefetch_depth`).
    ``0`` packs and collates on the trainer's thread."""
    batch_prefetch_process: bool = False
    """Build those batches in a forked child process instead of on a thread of the trainer (see
    :attr:`~olmo_core.data.multimodal.mixture_data_loader.MixtureDataLoaderConfig.batch_prefetch_process`),
    whose interpreter lock the batch building otherwise shares with the training step; same
    batches and checkpoints. Off by default; turn it on, with :attr:`prefetch_processes`. The
    queued batches take ``/dev/shm``: about ``batch_prefetch_depth + 1`` batches per rank, 6.4 GB
    each at 8 GPUs on the 90/10 stage and 0.8 GB at 64 (about 150 and 20 GB a node at depth 2),
    so runs on few nodes need a larger ``--launch.shared_memory`` or a lower depth."""
    visual_data: str = "midtraining"
    """Visual sources: ``midtraining`` (Rustin's eight groups), ``stage1_v3`` (the Molmo2
    Stage-1 v3 mixture, as alignment's perception and joint use it: one sampled annotation per
    example, its calibrated means, and its loss shares within the visual share) or ``stage1_v4``
    (the same sources and means with the loss shares of
    :data:`~olmo_core.internal.vision_alignment_data.STAGE1_V4_LOSS_TARGETS`, which set each
    source's passes for the merged mid-training + long-context stage) or ``stage1_v5`` (v3's
    sources with every annotation of a drawn image as its own document, see
    :attr:`annotation_documents`, and the loss shares of
    :data:`~olmo_core.internal.vision_alignment_data.STAGE1_V5_LOSS_TARGETS`) or ``stage1_v6`` (v5
    with the most repeated sources capped at 10 epochs, their loss moved to the large OCR sources;
    :data:`~olmo_core.internal.vision_alignment_data.STAGE1_V6_LOSS_TARGETS`) or ``stage1_v7`` (v6
    plus ten Nemotron-Image-Training caption and reasoning sources and MolmoPoint-GUISyn, with
    PixMo-Points halved and passes set over the 256K hero, see
    :data:`~olmo_core.internal.vision_alignment_data.STAGE1_V7_LOSS_TARGETS`)."""
    compile_loss: bool = True
    """Run the chunked weighted loss's per-chunk math as static-shape ``torch.compile`` graphs
    (see :attr:`~olmo_core.nn.vision.MultimodalLMConfig.compile_loss`) instead of eagerly."""
    skip_nonfinite_grad_steps: bool = True
    """Skip, instead of aborting on, an optimizer step whose total gradient norm is non-finite (see
    :attr:`~olmo_core.optim.multimodal_optimizer.MultimodalOLMoDDPOptimizerConfig.skip_nonfinite_grad_steps`)."""
    balance_vit_crops: bool = True
    """Share each micro-batch's image crops evenly among all ranks for the vision encoder (see
    :attr:`~olmo_core.train.train_module.transformer.multimodal_train_module.MultimodalOLMoDDPTrainModuleConfig.balance_vit_crops`)."""
    text_document_masking: bool = False
    """Isolate the documents of each text instance from one another, as the text team's 256K stage
    does (scaling-ladders ``hero_mt_lc_256k``): segments end after every EOS and, in instances of
    :attr:`text_chunked_source`, at every :attr:`text_chunk_length` boundary; a padding run is
    one segment (see :class:`~olmo_core.data.multimodal.pretraining_replay.ComposableTextReplayConfig`).
    Composable text sources only."""
    text_chunked_source: int | None = None
    """The interleaved text source's child whose instances are concatenated chunks (MT: 0)."""
    text_chunk_length: int | None = None
    """Their chunk length (MT: 8,192)."""
    annotation_documents: bool = False
    """With ``stage1_v3`` or ``stage1_v4`` visual data, keep every annotation of a drawn image, each
    as its own document sharing the image's crops (``annotation_sampling="documents"``), instead
    of one sampled annotation per example: the vision encoder runs once for all of an image's
    documents, and every document is the one-annotation example. The per-source loss shares stay
    (calibrated means :data:`~olmo_core.internal.vision_alignment_data.STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS`,
    65,536 tokens only); images with more annotations weigh more, as in the released Molmo2 v3
    recipe, which trains every annotation of each drawn image."""
    annotation_layout: str = "documents"
    """Layout for multi-annotation sources (``stage1_v5``–``stage1_v7``, or
    :attr:`annotation_documents`): ``"documents"`` emits one document per annotation, ``"sequence"``
    groups up to :attr:`annotation_max_turns_per_doc` annotations behind one image copy, and
    ``"branched"`` shares one image prefix across isolated sibling branches."""
    annotation_max_turns_per_doc: int | None = 4
    """Maximum annotations per document when :attr:`annotation_layout` is ``"sequence"``."""
    visual_loss_share_scale: dict[str, float] = field(default_factory=dict)
    """Per-source visual loss multipliers (``stage1_v3``–``stage1_v7``), renormalized after scaling;
    zero removes the source."""
    nemotron_keep_rows: dict[str, str] = field(default_factory=dict)
    """Per Nemotron source (``stage1_v7``), a keep-rows filter file
    (:attr:`~olmo_core.data.multimodal.nemotron_image.NemotronImageDatasetConfig.keep_rows_path`).
    Supply updated means via ``dataset.mean_loss_weight.<name>``."""
    nemotron_caption_overrides: dict[str, str] = field(default_factory=dict)
    """Per Nemotron caption source (``stage1_v7``), an Arrow recaption overrides file
    (:attr:`~olmo_core.data.multimodal.nemotron_image.NemotronImageDatasetConfig.caption_overrides`).
    Supply updated means via ``dataset.mean_loss_weight.<name>``."""
    pdfa_loss_shares: dict[str, float] = field(default_factory=dict)
    """Visual loss shares for PDFA sources
    (:data:`~olmo_core.internal.vision_alignment_data.STAGE1_PDFA_SOURCES`) on
    ``stage1_v3``–``stage1_v7``. Requires :attr:`pdfa_mean_loss_weights`."""
    pdfa_mean_loss_weights: dict[str, float] = field(default_factory=dict)
    """Calibrated mean loss weight per example for every source in :attr:`pdfa_loss_shares`."""
    sa1b_points_loss_share: float = 0.0
    """Visual loss share for SA-1B concept points on ``stage1_v3``–``stage1_v7``. Requires
    :attr:`sa1b_points_mean_loss_weight` when positive."""
    sa1b_points_mean_loss_weight: float = 0.0
    """Calibrated mean loss weight per example for SA-1B concept points."""
    high_res_share: dict[str, float] = field(default_factory=dict)
    """Per visual source (``stage1_v3``–``stage1_v7``), probability of cropping at
    :attr:`high_res_max_crops` instead of the source's ``max_crops`` (``p_high_res``)."""
    high_res_max_crops: int = 24
    """Crop budget used when high-resolution sampling triggers (:attr:`high_res_share`)."""
    shard_sources: dict[str, str] = field(default_factory=dict)
    """Image-text shard datasets (:mod:`olmo_core.data.multimodal.image_text_shards`) to add to
    ``stage1_v3``–``stage1_v7``, mapping mixture name to dataset directory. Requires
    :attr:`shard_loss_shares` and :attr:`shard_mean_loss_weights`."""
    shard_loss_shares: dict[str, float] = field(default_factory=dict)
    """Visual loss share for each source in :attr:`shard_sources`."""
    shard_mean_loss_weights: dict[str, float] = field(default_factory=dict)
    """Calibrated mean loss weight per example for each source in :attr:`shard_sources`."""
    shard_keep_columns: dict[str, str] = field(default_factory=dict)
    """Optional boolean filter column in the index for each source in :attr:`shard_sources`."""
    shard_kinds: dict[str, str] = field(default_factory=dict)
    """Optional comma-separated row kinds (``equation``, ``table``, ``page``) per shard source."""
    shard_max_crops: dict[str, int] = field(default_factory=dict)
    """Optional per-image crop budget per shard source (default 8)."""
    shard_styles: dict[str, str] = field(default_factory=dict)
    """Optional explicit style tag override per shard source."""
    extra_loss_shares: dict[str, float] = field(default_factory=dict)
    """Visual loss shares for extended stage-1 sources
    (:data:`~olmo_core.internal.vision_alignment_data.STAGE1_EXTRA_SOURCES`) on
    ``stage1_v3``–``stage1_v7``. Requires :attr:`extra_mean_loss_weights`."""
    extra_mean_loss_weights: dict[str, float] = field(default_factory=dict)
    """Calibrated mean loss weight per example for each source in :attr:`extra_loss_shares`."""
    filter_pointing_audit: bool | None = None
    """Filter audit-failed pointing annotations and halve PixMo-Points v2 negatives on
    ``stage1_v3``–``stage1_v7``. ``None`` defaults to ``True`` for ``stage1_v7`` and ``False``
    for ``stage1_v3``–``stage1_v6``."""
    connector_lr_scale: float | None = None
    """Connector learning-rate multiplier relative to the LM LR. ``None`` defaults to ``1.0``
    for ``stage1_v7`` and ``2.0`` for ``midtraining`` and ``stage1_v3``–``stage1_v6``."""
    connector_weight_decay: float | None = None
    """Weight decay on connector projection and pooling weights (biases and pre-norm gains stay
    at ``0.0``). ``None`` defaults to :data:`CONNECTOR_WEIGHT_DECAY` (``0.01``) for ``stage1_v7``
    and ``0.0`` for ``midtraining`` and ``stage1_v3``–``stage1_v6``."""
    pdfa_branched: bool = False
    """v9 Phase 1: enable multi-branch sibling turns on PDFA multi-page sources
    (:data:`~olmo_core.internal.vision_alignment_data.STAGE1_PDFA_BRANCHED_SOURCES`)."""
    text_rich_unlock_code_data: bool = False
    """v9 Phase 1: attach the ``code`` sibling branch on ``text_rich_*`` sources off the same
    shared image crops (skips the 78%-placeholder ``data`` column per the v9 source audit)."""
    textocr_filter_spam: bool = False
    """v9 Phase 1: drop ``textocr`` rows containing ``>= 3`` consecutive repeated 1-4 word phrases."""
    sa1b_clean_v9: bool = False
    """v9 Phase 1: apply :attr:`sa1b_max_points` (default ``60``, keeping stuff labels per audit)
    to ``sa1b_points``."""
    sa1b_max_points: int = 60
    """Point cap applied to ``sa1b_points`` when :attr:`sa1b_clean_v9` is ``True``."""
    sa1b_exclude_stuff: bool = False
    """Optionally drop broad stuff labels from ``sa1b_points`` when :attr:`sa1b_clean_v9` is
    ``True``. Defaults to ``False`` (audit verified 98.4% are valid single-point targets)."""
    olmocr_drop_empty: bool = False
    """v9 hygiene: drop olmOCR-mix rows with null/blank ``natural_text`` instead of training on
    ``"No text found"``."""
    pdfa_filter_seo_spam: bool = False
    """v9 hygiene: drop whole SEO-spam PDFs at index-build time across all PDFA tasks."""
    pdfa_seo_spam_keys_path: str | None = None
    """Optional precomputed JSON key list for :attr:`pdfa_filter_seo_spam`."""
    sparsetables_fix_html: bool = False
    """v9 hygiene: repair ``nemotron_sparsetables`` 2-D merged-cell HTML into rectangular standard
    HTML."""
    chartnet_drop_derived_branches: bool = False
    """v9 hygiene: drop ``chart_csv`` on histogram and pure-KDE ``chartnet_core`` rows, keeping
    ``chart_code`` and ``chart_summary``."""
    babyvision_drop_meta_cot: bool = False
    """v9 hygiene: keep the short grounded half of ``nemotron_babyvision`` (dropping rows
    containing third-person ``"The user"`` meta-CoT traces)."""
    v9_loss_shares: dict[str, float] = field(default_factory=dict)
    """Optional v9 prepared visual sources from :func:`~olmo_core.internal.vision_v9_data.build_stage1_v9_sources`
    with their target visual loss shares."""
    v9_mean_loss_weights: dict[str, float] = field(default_factory=dict)
    """Calibrated mean loss weights for each source in :attr:`v9_loss_shares`."""
    v9_data_root: str | None = None
    """Optional override root directory for prepared v9 datasets."""
    v9_include_pilots: bool = False
    """Whether pilot v9 sources may be selected in :attr:`v9_loss_shares`."""
    pointing_p_annotated_negatives: float | None = None
    """Optional override for ``pixmo_points_v2.p_annotated_negatives`` (e.g. ``0.4``)."""
    pointing_n_easy_samples: int | None = None
    """Optional override for ``pixmo_points_v2.n_easy_samples`` (e.g. ``0``)."""
    pointing_coord_format: str = "html-v2"
    """Coordinate encoding for all pointing sources (``"html-v2"``, ``"spaced_digits"``, or
    ``"coord_tokens"``)."""
    splice_before_embedding_norm: bool | None = None
    """Optional explicit override for ``model.splice_before_embedding_norm`` when loading a
    pre-field v8 parent checkpoint through ``scaling-ladders`` (whose text config rejects
    ``--model.splice_before_embedding_norm``)."""


@dataclass
class MixedMidtrainingExperimentConfig(ExperimentConfig):
    """A mixed-midtraining experiment using the standard model, data, and trainer configs."""

    model: MultimodalLMConfig  # type: ignore[assignment]
    dataset: MultimodalMixtureConfig  # type: ignore[assignment]
    data_loader: MixtureDataLoaderConfig
    train_module: MultimodalOLMoDDPTrainModuleConfig
    recipe: MixedMidtrainingRecipeConfig = field(default_factory=MixedMidtrainingRecipeConfig)
    pretraining_checkpoint: str | None = None
    """Original language-model ancestry, when recorded by the alignment parent."""
    alignment_phase: str | None = None
    """The alignment stage of the parent checkpoint, or ``None`` when midtraining starts from
    the text LM."""


def _read_checkpoint_config(checkpoint: str) -> dict[str, Any]:
    with resource_path(checkpoint, "config.json").open() as stream:
        config = json.load(stream)
    if not isinstance(config, dict):
        raise OLMoConfigurationError("Checkpoint config must be an object")
    return config


_SHARD_OPTIONS = (
    "shard_sources",
    "shard_loss_shares",
    "shard_mean_loss_weights",
    "shard_keep_columns",
    "shard_kinds",
    "shard_max_crops",
    "shard_styles",
)


def _has_shard_options(recipe: "MixedMidtrainingRecipeConfig") -> bool:
    return any(getattr(recipe, option) for option in _SHARD_OPTIONS)


def _collect_added_visual_sources(
    existing_names: set[str],
    combined_shares: dict[str, float],
    combined_means: dict[str, float],
    added_shares: dict[str, float],
    added_means: dict[str, float],
    *,
    shares_field: str,
    means_field: str,
    allowed_sources: Collection[str] | None = None,
    label: str = "Added",
) -> None:
    unknown_means = sorted(set(added_means) - set(added_shares))
    if unknown_means:
        raise OLMoConfigurationError(
            f"recipe.{means_field} names {unknown_means}, which recipe.{shares_field} does not have"
        )
    missing = sorted(set(added_shares) - set(added_means))
    if missing:
        raise OLMoConfigurationError(f"recipe.{means_field} is missing {missing}")
    for name, mean in added_means.items():
        if not isfinite(mean) or mean <= 0:
            raise OLMoConfigurationError(
                f"recipe.{means_field}.{name} must be positive, got {mean}"
            )
    for name, share in added_shares.items():
        if not isfinite(share):
            raise OLMoConfigurationError(
                f"recipe.{shares_field}.{name} must be finite, got {share}"
            )
    if allowed_sources is not None:
        unknown = sorted(set(added_shares) - set(allowed_sources))
        if unknown:
            raise OLMoConfigurationError(
                f"Unknown {label} sources {unknown}; known: {list(allowed_sources)}"
            )
    present = sorted(set(added_shares) & existing_names)
    if present:
        raise OLMoConfigurationError(f"Sources {present} are already in the recipe")
    if any(share <= 0 for share in added_shares.values()) or sum(added_shares.values()) >= 1:
        raise OLMoConfigurationError(
            f"{label} loss shares must be positive and sum to less than one"
        )
    existing_names.update(added_shares)
    combined_shares.update(added_shares)
    combined_means.update({name: float(added_means[name]) for name in added_shares})


def _validate_shard_sources(recipe: "MixedMidtrainingRecipeConfig", existing: set[str]) -> None:
    """Validate ``recipe.shard_*`` options against each other and existing sources."""
    names = set(recipe.shard_sources)
    for option in _SHARD_OPTIONS[1:]:
        unknown = sorted(set(getattr(recipe, option)) - names)
        if unknown:
            raise OLMoConfigurationError(
                f"recipe.{option} names {unknown}, which recipe.shard_sources does not have"
            )
    for option, description in (
        ("shard_sources", "must be a dataset path"),
        ("shard_keep_columns", "must name an index column"),
        ("shard_styles", "must name a style tag"),
    ):
        for name, value in getattr(recipe, option).items():
            if not isinstance(value, str) or not value:
                raise OLMoConfigurationError(f"recipe.{option}.{name} {description}")
    for option in ("shard_loss_shares", "shard_mean_loss_weights"):
        missing = sorted(names - set(getattr(recipe, option)))
        if missing:
            raise OLMoConfigurationError(f"recipe.{option} is missing {missing}")
    taken = sorted(names & (existing | {TEXT_SOURCE_NAME}))
    if taken:
        raise OLMoConfigurationError(
            f"recipe.shard_sources: {taken} are already sources of this recipe"
        )
    for name, crops in recipe.shard_max_crops.items():
        if isinstance(crops, bool) or not isinstance(crops, int) or crops < 1:
            raise OLMoConfigurationError(
                f"recipe.shard_max_crops.{name} must be a positive integer, got {crops}"
            )
    for name, kinds in recipe.shard_kinds.items():
        if not isinstance(kinds, str):
            raise OLMoConfigurationError(
                f"recipe.shard_kinds.{name} must be a comma-separated list of kinds"
            )
        try:
            parse_shard_kinds(kinds)
        except ValueError as exc:
            raise OLMoConfigurationError(
                f"recipe.shard_kinds.{name} must be a comma-separated list of kinds"
            ) from exc


def _build_recipe(
    cli: CliContext, overrides: list[tuple[str, Any]]
) -> MixedMidtrainingRecipeConfig:
    # Dataclass decoding coerces booleans to numbers; reject those before the ordinary merge.
    numeric_fields = {
        "recipe.text_loss_share",
        "recipe.sequence_length",
        "recipe.max_tokens",
        "recipe.max_crops",
        "recipe.text_mean_loss_weight",
        "recipe.sa1b_points_loss_share",
        "recipe.sa1b_points_mean_loss_weight",
        "recipe.pack_max_crops",
        "recipe.pack_buffer_size",
        "recipe.high_res_max_crops",
        "recipe.annotation_max_turns_per_doc",
        "recipe.connector_lr_scale",
        "recipe.connector_weight_decay",
        "recipe.sa1b_max_points",
        "recipe.pointing_p_annotated_negatives",
        "recipe.pointing_n_easy_samples",
    }
    numeric_maps = {
        "recipe.high_res_share",
        "recipe.shard_loss_shares",
        "recipe.shard_mean_loss_weights",
        "recipe.shard_max_crops",
        "recipe.visual_example_weights",
        "recipe.visual_loss_shares",
        "recipe.visual_loss_share_scale",
        "recipe.pdfa_loss_shares",
        "recipe.pdfa_mean_loss_weights",
        "recipe.extra_loss_shares",
        "recipe.extra_mean_loss_weights",
        "dataset.mean_loss_weight",
    }
    for name, parsed in overrides:
        if name == "recipe":
            raise OLMoConfigurationError("Use dotted --recipe.FIELD overrides")
        if name in numeric_fields and isinstance(parsed, bool):
            raise OLMoConfigurationError(f"{name} must be numeric, not a boolean")
        for mapping in numeric_maps:
            values: tuple[Any, ...] = ()
            if name == mapping and isinstance(parsed, dict):
                values = tuple(parsed.values())
            elif name.startswith(mapping + "."):
                values = (parsed,)
            elif (
                name == "dataset"
                and mapping == "dataset.mean_loss_weight"
                and isinstance(parsed, dict)
            ):
                means = parsed.get("mean_loss_weight")
                if isinstance(means, dict):
                    values = tuple(means.values())
            if any(isinstance(item, bool) for item in values):
                raise OLMoConfigurationError(f"{mapping} values must be numeric, not booleans")
    recipe = MixedMidtrainingRecipeConfig().merge(cli.overrides, prefix="recipe")
    if bool(recipe.parent_checkpoint) == bool(recipe.pretraining_checkpoint):
        raise OLMoConfigurationError(
            "Set exactly one of recipe.parent_checkpoint (an alignment checkpoint) and "
            "recipe.pretraining_checkpoint (a text LM checkpoint, without alignment)"
        )
    for name, minimum in (
        ("sequence_length", 2),
        ("max_tokens", 1),
        ("max_crops", 1),
        ("pack_max_crops", 1),
        ("pack_buffer_size", 1),
        ("high_res_max_crops", 1),
        ("annotation_max_turns_per_doc", 1),
    ):
        value = getattr(recipe, name)
        if (
            name
            in ("max_tokens", "pack_max_crops", "pack_buffer_size", "annotation_max_turns_per_doc")
            and value is None
        ):
            continue
        if type(value) is not int or value < minimum:
            raise OLMoConfigurationError(f"recipe.{name} must be an integer of at least {minimum}")
    if recipe.visual_data not in (
        "midtraining",
        "stage1_v3",
        "stage1_v4",
        "stage1_v5",
        "stage1_v6",
        "stage1_v7",
    ):
        raise OLMoConfigurationError(
            "recipe.visual_data must be midtraining, stage1_v3, stage1_v4, stage1_v5, stage1_v6 "
            "or stage1_v7"
        )
    if recipe.annotation_documents and recipe.visual_data not in ("stage1_v3", "stage1_v4"):
        raise OLMoConfigurationError(
            "recipe.annotation_documents needs stage1_v3 or stage1_v4 visual data (stage1_v5, "
            "stage1_v6 and stage1_v7 always train annotations as documents)"
        )
    if recipe.annotation_layout not in ("documents", "sequence", "branched"):
        raise OLMoConfigurationError(
            "recipe.annotation_layout must be documents, sequence, or branched"
        )
    if recipe.text_loss_share is None:
        recipe.text_loss_share = 0.9
    if (
        isinstance(recipe.text_loss_share, bool)
        or not isfinite(recipe.text_loss_share)
        or not 0 < recipe.text_loss_share <= 1
    ):
        raise OLMoConfigurationError("recipe.text_loss_share must be finite and in (0, 1]")
    if recipe.text_mean_loss_weight is not None and (
        not isfinite(recipe.text_mean_loss_weight) or recipe.text_mean_loss_weight <= 0
    ):
        raise OLMoConfigurationError("recipe.text_mean_loss_weight must be finite and positive")
    if recipe.connector_lr_scale is None:
        recipe.connector_lr_scale = (
            _V8_CONNECTOR_LR_SCALE
            if recipe.visual_data == "stage1_v7"
            else _LEGACY_CONNECTOR_LR_SCALE
        )
    if recipe.connector_weight_decay is None:
        recipe.connector_weight_decay = (
            CONNECTOR_WEIGHT_DECAY if recipe.visual_data == "stage1_v7" else 0.0
        )
    for field_name in ("connector_lr_scale", "connector_weight_decay"):
        value = getattr(recipe, field_name)
        if isinstance(value, bool) or not isfinite(value) or value < 0:
            raise OLMoConfigurationError(f"recipe.{field_name} must be finite and nonnegative")
    resolve_hf_datasets_cache_dir(recipe, overrides)
    return recipe


_ALIGNMENT_PHASES = ("bridge", "perception", "joint")


def _text_loss_share(recipe: MixedMidtrainingRecipeConfig) -> float:
    """``recipe.text_loss_share``, which ``_build_recipe`` has resolved from the visual data."""
    assert recipe.text_loss_share is not None
    return recipe.text_loss_share


def _resolve_parent(
    recipe: MixedMidtrainingRecipeConfig,
) -> tuple[dict[str, Any], str | None, str]:
    assert recipe.parent_checkpoint is not None
    parent = _read_checkpoint_config(recipe.parent_checkpoint)
    phase = (parent.get("recipe") or {}).get(
        "phase", (parent.get("vision_alignment") or {}).get("phase", parent.get("phase"))
    )
    if phase not in _ALIGNMENT_PHASES:
        raise OLMoConfigurationError(
            f"recipe.parent_checkpoint must be a vision-alignment checkpoint, got phase {phase!r}"
        )
    if not isinstance(parent.get("model"), dict) or "lm" not in parent["model"]:
        raise OLMoConfigurationError("Alignment parent must record a multimodal model")
    ancestry = parent.get("pretraining_checkpoint") or (parent.get("artifacts") or {}).get(
        "base_checkpoint"
    )
    return parent, ancestry, phase


def _pretrained_lm(text: dict | None, ancestry: str | None) -> OLMoDDPModelConfig:
    """The text LM's own config: the text config's, else the pretraining checkpoint's."""
    if text is not None:
        lm = OLMoDDPModelConfig.from_dict(text["model"])
    elif ancestry:
        lm = OLMoDDPModelConfig.from_dict(_checkpoint_lm_config(ancestry))
    else:
        raise OLMoConfigurationError(
            "Restoring the LM's router settings needs recipe.text_config or a recorded "
            "pretraining checkpoint"
        )
    if not isinstance(lm, OLMoDDPModelConfig):
        raise OLMoConfigurationError("Mixed midtraining requires an OLMoDDP language model")
    return lm


def _lm_tokenizer(text: dict | None, checkpoint: str) -> TokenizerConfig:
    dataset = (text or {}).get("dataset")
    # A composable text config lists instance sources; its loader names the tokenizer.
    holder = dataset if isinstance(dataset, dict) else (text or {}).get("data_loader")
    raw = (holder or {}).get("tokenizer")
    if raw is None:
        raw = (_read_checkpoint_config(checkpoint).get("dataset") or {}).get("tokenizer")
    if raw is None:
        raise OLMoConfigurationError("The text LM checkpoint does not identify its tokenizer")
    return TokenizerConfig.from_dict(raw)


def _apply_document_mode(model: MultimodalLMConfig, document_mode: bool | None) -> None:
    """Force the wrapper's isolation mode and pick the matching KDA kernels: FLA for document
    boundaries, the text team's ``kernel_fun`` without them."""
    if document_mode is None:
        return
    model.document_mode = document_mode
    lm = model.lm
    for block in [lm.block, *(getattr(lm, "block_overrides", None) or {}).values()]:
        mixer = getattr(block, "sequence_mixer", None)
        if isinstance(mixer, KimiDeltaAttentionConfig):
            mixer.use_experimental_kernels = not document_mode


def _build_lm_model(
    recipe: MixedMidtrainingRecipeConfig, text: dict | None, token_ids: Molmo2TokenIds
) -> MultimodalLMConfig:
    """The multimodal model around the text LM, as alignment's bridge builds it."""
    assert recipe.pretraining_checkpoint is not None
    lm_dict = (
        text["model"] if text is not None else _checkpoint_lm_config(recipe.pretraining_checkpoint)
    )
    lm = OLMoDDPModelConfig.from_dict(lm_dict)
    if not isinstance(lm, OLMoDDPModelConfig):
        raise OLMoConfigurationError("Mixed midtraining requires an OLMoDDP language model")
    if text is not None:
        _check_text_lm_matches_checkpoint(lm, recipe.pretraining_checkpoint)
    if _uses_document_mode(lm):
        # As in alignment: kernel_fun's KDA does not support packed documents (cu_seqlens).
        for block in [lm.block, *(lm.block_overrides or {}).values()]:
            mixer = getattr(block, "sequence_mixer", None)
            if isinstance(mixer, KimiDeltaAttentionConfig):
                mixer.use_experimental_kernels = False
    lm.two_batch_overlap = False
    model = MultimodalLMConfig.molmo2_vision_stack(lm, image_patch_token_id=token_ids.im_patch_id)
    _apply_document_mode(model, recipe.document_mode)
    return model


def _parent_tokenizer(parent: dict[str, Any], ancestry: str | None) -> TokenizerConfig:
    dataset = parent.get("dataset") or {}
    raw = dataset.get("tokenizer")
    if raw is None:
        raw = ((parent.get("text_dataset") or {}).get("dataset") or {}).get("tokenizer")
    if raw is None and ancestry:
        raw = (_read_checkpoint_config(ancestry).get("dataset") or {}).get("tokenizer")
    if raw is None:
        raise OLMoConfigurationError("Alignment parent does not identify its text tokenizer")
    tokenizer = TokenizerConfig.from_dict(raw)
    identifier = (parent.get("artifacts") or {}).get("tokenizer_id", tokenizer.identifier)
    if identifier != tokenizer.identifier:
        raise OLMoConfigurationError("Parent tokenizer identity differs from its text ancestry")
    return tokenizer


def _tokenizer_revision(recipe: MixedMidtrainingRecipeConfig, parent: dict[str, Any]) -> str | None:
    dataset, artifacts = parent.get("dataset") or {}, parent.get("artifacts") or {}
    revision = dataset.get("tokenizer_revision", artifacts.get("tokenizer_revision"))
    if revision is not None and recipe.tokenizer_revision not in (None, revision):
        raise OLMoConfigurationError("Requested tokenizer revision differs from alignment parent")
    return revision if revision is not None else recipe.tokenizer_revision


def _build_model(parent: dict[str, Any], text: dict | None = None) -> MultimodalLMConfig:
    model = MultimodalLMConfig.from_dict(parent["model"])
    if not isinstance(model.lm, OLMoDDPModelConfig):
        raise OLMoConfigurationError("Mixed midtraining requires an OLMoDDP language model")
    for block in [model.lm.block, *(model.lm.block_overrides or {}).values()]:
        if not isinstance(block, OLMoDDPTransformerBlockConfig):
            raise OLMoConfigurationError("Mixed midtraining requires OLMoDDP transformer blocks")
        if text is None:
            if isinstance(block.sequence_mixer, AttentionConfig):
                block.sequence_mixer.backend = AttentionBackendName.flex
            if block.ep is not None:
                block.ep.path = ExpertParallelPath.rowwise_nvshmem
                block.ep.schedule = ExpertParallelSchedule.normal
    if text is None:
        model.lm.recompute_each_block = True
        model.lm.recompute_all_blocks_by_chunk = False
    else:
        # The parent's LM carries the runtime of the text config alignment was built from; the
        # stage's own text config decides activation recompute (the 65K merged stage needs it)
        # and, with it, whether expert-parallel dispatch and combine buffers are shared scratch.
        text_lm = text["model"]
        for name in ("recompute_each_block", "recompute_all_blocks_by_chunk"):
            if name in text_lm:
                setattr(model.lm, name, text_lm[name])
        # Override keys are layer indices, strings once the config has been through JSON.
        text_overrides = {str(k): v for k, v in (text_lm.get("block_overrides") or {}).items()}
        blocks = [(model.lm.block, text_lm.get("block"))] + [
            (block, text_overrides.get(str(key)))
            for key, block in (model.lm.block_overrides or {}).items()
        ]
        for block, text_block in blocks:
            ep, text_ep = getattr(block, "ep", None), (text_block or {}).get("ep") or {}
            for name in ("share_dispatch_out", "share_combine_out"):
                if ep is not None and name in text_ep:
                    setattr(ep, name, text_ep[name])
            # EMO is the stage's routing choice, as in the text stage: the parent's routers carry
            # alignment's (EMO off), the text config the one this stage trains with.
            router = getattr(block, "routed_experts_router", None)
            text_router = (text_block or {}).get("routed_experts_router")
            if router is not None and isinstance(text_router, dict) and "emo" in text_router:
                emo = text_router["emo"]
                router.emo = None if emo is None else EmoRouterConfig.from_dict(emo)
    # The wrapper feeds embeddings, which two-batch overlap cannot take.
    model.lm.two_batch_overlap = False
    return model


def _build_text_dataset(
    recipe: MixedMidtrainingRecipeConfig,
    tokenizer: TokenizerConfig,
    budget: int,
    batch_size: int,
    text: dict | None = None,
) -> NumpyFSLDatasetConfig:
    if recipe.text_dataset is not None:
        dataset = recipe.text_dataset.copy()
    elif text is not None:
        # The text team's mid-training mixture; the mixture cache lives in this recipe's own
        # work directory.
        dataset = NumpyFSLDatasetConfig.from_dict(text["dataset"])
        dataset.work_dir = recipe.work_dir
    else:
        if tokenizer != TokenizerConfig.dolma2():
            raise OLMoConfigurationError(
                "The default text mixture uses Dolma2; supply a compatible recipe.text_dataset"
            )
        source_list = SourceMixtureList.from_file(recipe.source_mix_path)
        source_list.validate()
        dataset = NumpyFSLDatasetConfig.from_src_mix(
            SourceMixtureDatasetConfig(
                source_list=source_list,
                requested_tokens=budget,
                global_batch_size=batch_size,
                processes=16,
                seed=1337,
            ),
            tokenizer=tokenizer.copy(),
            sequence_length=recipe.sequence_length,
            max_target_sequence_length=recipe.sequence_length,
            work_dir=recipe.work_dir,
            instance_filter_config=InstanceFilterConfig(
                repetition_min_period=1, repetition_max_period=13, repetition_max_count=32
            ),
        )
    if type(dataset) is not NumpyFSLDatasetConfig or dataset.tokenizer != tokenizer:
        raise OLMoConfigurationError("Midtraining text must use the alignment parent's tokenizer")
    if dataset.sequence_length != recipe.sequence_length:
        raise OLMoConfigurationError("Text and recipe sequence lengths must agree")
    if dataset.source_mixture_config is not None:
        dataset.source_mixture_config.requested_tokens = budget
        dataset.source_mixture_config.global_batch_size = batch_size
    dataset.validate()
    return dataset


def _build_data_loader(
    cli: CliContext, recipe: MixedMidtrainingRecipeConfig, text: dict | None = None
) -> MixtureDataLoaderConfig:
    batch_size, workers = 128 * recipe.sequence_length, 8
    if text is not None:
        batch_size = int(text["data_loader"]["global_batch_size"])
        workers = int(text["data_loader"].get("num_workers", workers))
    if recipe.prefetch_workers is not None:
        workers = recipe.prefetch_workers
    return MixtureDataLoaderConfig(
        global_batch_size=batch_size,
        sequence_length=recipe.sequence_length,
        work_dir=f"{recipe.work_dir}/{cli.run_name}",
        seed=95818,
        pack=True,
        pack_buffer_size=(
            recipe.pack_buffer_size
            if recipe.pack_buffer_size is not None
            else max(48, 48 * recipe.sequence_length // 8192)
        ),
        pack_max_crops=(
            recipe.pack_max_crops
            if recipe.pack_max_crops is not None
            else max(64, 64 * recipe.sequence_length // 8192)
        ),
        pack_image_weight=1.0,
        # Exact resume from the checkpointed cursor and the collator metadata the train module
        # reads, as in alignment.
        continuous_stream=True,
        batch_metadata=True,
        # Half the pixel bytes copied to the device; the bf16 tower sees the same values.
        image_dtype=DType.bfloat16,
        # Only the real crops are collated and copied (no padding to the batch's crop maximum).
        compact_images=True,
        # Packed crops go straight into the collated batch, not through a per-pack copy.
        defer_packed_image_copy=True,
        prefetch_workers=workers,
        prefetch_max_in_flight=recipe.prefetch_max_in_flight,
        prefetch_processes=recipe.prefetch_processes,
        batch_prefetch_depth=recipe.batch_prefetch_depth,
        batch_prefetch_process=recipe.batch_prefetch_process,
        max_consecutive_data_errors=0,
        max_total_data_errors=0,
    ).merge(cli.overrides, prefix="data_loader")


def _build_train_module(
    sequence_length: int,
    budget: int,
    batch_size: int,
    *,
    text_only: bool,
    text: dict | None = None,
    lm: OLMoDDPModelConfig | None = None,
    connector: VisionConnectorConfig | None = None,
    connector_lr_scale: float = _LEGACY_CONNECTOR_LR_SCALE,
    connector_weight_decay: float = 0.0,
    padding_input_token_id: int | None = None,
    balance_vit_crops: bool = True,
    skip_nonfinite_grad_steps: bool = True,
) -> MultimodalOLMoDDPTrainModuleConfig:
    """
    :param padding_input_token_id: With a token id (the merged stage passes EOS), padding slots
        feed that token instead of the pad id, and the input embeddings get their own gradient
        clip group (same LR and schedule as the LM). Rows the LM never trained (the pad id, the
        FIM tokens of the text mix) are near zero, and the embedding norm amplifies their
        gradients by about ``1/sqrt(eps)``; in the LM's clip group they would set the clipping
        of every LM parameter.
    :param balance_vit_crops: See :attr:`MixedMidtrainingRecipeConfig.balance_vit_crops`.
    :param skip_nonfinite_grad_steps: See
        :attr:`MixedMidtrainingRecipeConfig.skip_nonfinite_grad_steps`.
    """
    optim_settings, module_settings = text_train_settings(text)
    # Two sequences per micro-batch for the vision tower's memory, or the text run's own
    # micro-batch when that is smaller (one 65K sequence in the merged stage).
    microbatch = 2 * sequence_length
    if text is not None:
        microbatch = min(microbatch, int(text["train_module"]["rank_microbatch_size"]))
    scheduler: Scheduler
    if text is not None:
        text_optim = text["train_module"]["optim"]
        lm_lr = float(text_optim["lr"])
        connector_lr, vision_lr = connector_lr_scale * lm_lr, lm_lr / _VISION_LR_DIVISOR
        scheduler = Scheduler.from_dict(text["train_module"]["scheduler"])
        lm_groups = text_lm_group_overrides(text)
    else:
        lm_lr, vision_lr = 1e-5, 1e-6
        connector_lr = connector_lr_scale * lm_lr
        scheduler = CosWithWarmup(
            warmup=200 * batch_size, alpha_f=0.1, t_max=budget, units=SchedulerUnits.tokens
        )
        optim_settings.update(eps=1e-8, weight_decay=0.1)
        no_decay_params = ["*lm.embeddings.weight"]
        if lm is None or lm.embedding_norm is not None:
            no_decay_params.append("*lm.embedding_norm.*")
        no_decay_params.append("*lm.blocks.*norm*.weight")
        if lm is None or (lm.lm_head is not None and lm.lm_head.layer_norm is not None):
            no_decay_params.append("*lm.lm_head.norm.*")
        lm_groups = [OptimGroupOverride(params=no_decay_params, opts={"weight_decay": 0.0})]
    connector_groups = (
        connector_group_overrides(connector, connector_lr, weight_decay=connector_weight_decay)
        if connector_weight_decay > 0.0
        else [
            OptimGroupOverride(
                params=["*connector.*"],
                opts={
                    "lr": connector_lr,
                    "weight_decay": 0.0,
                    "scheduler_name": "connector",
                },
            )
        ]
    )
    return MultimodalOLMoDDPTrainModuleConfig(
        rank_microbatch_size=microbatch,
        max_sequence_length=sequence_length,
        optim=MultimodalOLMoDDPOptimizerConfig(
            lr=lm_lr,
            group_overrides=[
                *connector_groups,
                OptimGroupOverride(
                    params=["*vision.*"],
                    opts={
                        "lr": 0.0 if text_only else vision_lr,
                        "weight_decay": 0.0,
                        "scheduler_name": "vision",
                    },
                ),
                *adapt_text_group_overrides(
                    lm_groups, isolate_embeddings=padding_input_token_id is not None
                ),
            ],
            foreach_chunk_size=50_000_000,
            clip_grad_norm_by_scheduler_group=True,
            skip_nonfinite_grad_steps=skip_nonfinite_grad_steps,
            **optim_settings,
        ),
        freeze_params=["vision.*"] if text_only else [],
        train_embedding_rows=None,
        vision_activation_checkpointing=not text_only,
        # Off as in alignment: the checkpoint wrapper breaks the connector's reset_parameters
        # under the OLMoDDP init order, and its activations are a negligible share of memory.
        connector_activation_checkpointing=False,
        response_logits_only=True,
        diagnostics_interval=100,
        scheduler=PerGroupScheduler(
            schedulers={
                "connector": ConstantScheduler() if connector_lr == 0.0 else scheduler.copy(),
                "vision": scheduler.copy(),
                **({"embeddings": scheduler.copy()} if padding_input_token_id is not None else {}),
            },
            default=scheduler,
        ),
        padding_input_token_id=padding_input_token_id,
        balance_vit_crops=balance_vit_crops,
        **module_settings,
    )


def _build_trainer(
    cli: CliContext,
    recipe: MixedMidtrainingRecipeConfig,
    budget: int,
    text: dict | None = None,
    token_ids: Molmo2TokenIds | None = None,
) -> TrainerConfig:
    bookkeeping: dict[str, Any] = dict(
        checkpointer=CheckpointerConfig(load_thread_count=8),
        metrics_collect_interval=5,
        cancel_check_interval=5,
    )
    inherited_callbacks: dict[str, Any] = {
        "gpu_monitor": GPUMemoryMonitorCallback(),
        "config_saver": ConfigSaverCallback(),
        "garbage_collector": GarbageCollectorCallback(),
    }
    checkpointer = MultimodalCheckpointerCallback(
        save_interval=10_000, ephemeral_save_interval=500, save_async=False, max_checkpoints=2
    )
    if text is not None:
        # Bookkeeping, checkpoint cadence and callbacks come from the text run; its W&B, Beaker
        # and notifier callbacks are replaced by the multimodal ones below.
        text_trainer = TrainerConfig.from_dict(text["trainer"])
        bookkeeping = dict(
            checkpointer=text_trainer.checkpointer,
            metrics_collect_interval=text_trainer.metrics_collect_interval,
            cancel_check_interval=text_trainer.cancel_check_interval,
            async_bookkeeping=text_trainer.async_bookkeeping,
            bookkeeping_soft_timeout=text_trainer.bookkeeping_soft_timeout,
        )
        inherited_callbacks = {
            name: callback
            for name, callback in text_trainer.callbacks.items()
            if name not in ("checkpointer", "wandb", "slack_notifier", "beaker")
        }
        text_checkpointer = text_trainer.callbacks.get("checkpointer")
        if isinstance(text_checkpointer, CheckpointerCallback):
            checkpointer = MultimodalCheckpointerCallback(
                **{
                    f.name: getattr(text_checkpointer, f.name)
                    for f in fields(CheckpointerCallback)
                    if f.init and not f.name.startswith("_")
                }
            )
    trainer = TrainerConfig(
        save_folder=f"{recipe.output_root}/{cli.run_name}",
        work_dir=f"{recipe.work_dir}/{cli.run_name}",
        save_overwrite=False,
        # From an alignment checkpoint: model-only handoff. From the text LM: the initialization
        # callback loads it (and the vision encoder); resume uses the run's own checkpoints.
        load_path=recipe.parent_checkpoint,
        load_strategy=LoadStrategy.always
        if recipe.parent_checkpoint
        else LoadStrategy.if_available,
        load_optim_state=False if recipe.parent_checkpoint else None,
        load_trainer_state=False if recipe.parent_checkpoint else None,
        max_duration=Duration.tokens(budget),
        **bookkeeping,
    )
    for name, callback in inherited_callbacks.items():
        trainer = trainer.with_callback(name, callback)
    if recipe.pretraining_checkpoint:
        assert token_ids is not None
        trainer = trainer.with_callback(
            "initialize_multimodal",
            InitializeMultimodalModelCallback(
                language_checkpoint=recipe.pretraining_checkpoint,
                vision_model_id=recipe.vision_model_id,
                vision_revision=recipe.vision_revision,
                cache_dir=recipe.hf_cache_dir,
                image_token_ids=_image_token_rows(token_ids),
                seed=6198,
            ),
        )
    return (
        trainer.with_callback("checkpointer", checkpointer)
        .with_callback("beaker", MultimodalBeakerCallback())
        .with_callback(
            "wandb",
            MultimodalWandBCallback(
                name=cli.run_name, project="mixed-midtraining", auto_resume=True
            ),
        )
        .with_callback(
            "metrics",
            MultimodalMetricSaverCallback(
                save_interval=5, final_metrics_fname="metrics-final.json"
            ),
        )
        .with_callback("restore_metrics", RestoreMetricsCallback(metrics_callback="metrics"))
    )


def _build_launch(
    cli: CliContext,
    *,
    work_dir: str = MixedMidtrainingRecipeConfig.work_dir,
    text: dict | None = None,
    hf_datasets_cache_dir: str | None = None,
    num_nodes: int = _NUM_NODES,
) -> BeakerLaunchConfig | None:
    # The alignment launcher: workspace, budget, secrets, and (with a text config) the text
    # run's image, install step, resources and environment.
    launch = _build_alignment_launch(
        cli, work_dir=work_dir, text=text, hf_datasets_cache_dir=hf_datasets_cache_dir
    )
    if launch is not None:
        launch.num_nodes = num_nodes
    return launch


def _explicit_mean(overrides: list[tuple[str, Any]], name: str) -> bool:
    for key, value in overrides:
        if key in {f"dataset.mean_loss_weight.{name}", "dataset.mean_loss_weight"}:
            return True
        if (
            key == "dataset"
            and isinstance(value, dict)
            and name in (value.get("mean_loss_weight") or {})
        ):
            return True
    return False


def _configure_loss(
    config: MixedMidtrainingExperimentConfig,
    overrides: list[tuple[str, Any]],
    masked_text: bool,
    initial_visual_sources: dict[str, Config],
    reusable_visual_calibration: bool,
) -> None:
    recipe, dataset = config.recipe, config.dataset
    if not masked_text:
        expected_mean = float(recipe.sequence_length - 1)
        if dataset.mean_loss_weight.get(TEXT_SOURCE_NAME, expected_mean) != expected_mean:
            raise OLMoConfigurationError(
                "Unmasked text mean loss weight must equal sequence_length - 1"
            )
        dataset.mean_loss_weight[TEXT_SOURCE_NAME] = expected_mean
    elif recipe.text_loss_share == 1.0:
        # A singleton source needs no relative calibration, including for masked text.
        dataset.mean_loss_weight[TEXT_SOURCE_NAME] = 1.0
    elif recipe.text_mean_loss_weight is not None and not _explicit_mean(
        overrides, TEXT_SOURCE_NAME
    ):
        dataset.mean_loss_weight[TEXT_SOURCE_NAME] = recipe.text_mean_loss_weight
    elif not _explicit_mean(overrides, TEXT_SOURCE_NAME):
        raise OLMoConfigurationError(
            "Masked text requires recipe.text_mean_loss_weight or "
            "dataset.mean_loss_weight.text_midtraining"
        )
    if recipe.text_loss_share == 1.0:
        if set(dataset.sources) != {TEXT_SOURCE_NAME}:
            raise OLMoConfigurationError("Text-only midtraining must not include visual sources")
        dataset.mean_loss_weight = {TEXT_SOURCE_NAME: dataset.mean_loss_weight[TEXT_SOURCE_NAME]}
    else:

        def _calibration_key(source: Config | None) -> Config | None:
            # Changing max_turns_per_doc preserves per-annotation loss weights, so calibrated
            # means remain valid.
            if source is None:
                return None
            if hasattr(source, "max_turns_per_doc"):
                return source.replace(max_turns_per_doc=None)
            inner = getattr(source, "dataset", None)
            if inner is not None and hasattr(inner, "max_turns_per_doc"):
                return source.replace(dataset=inner.replace(max_turns_per_doc=None))
            return source

        changed = [
            name
            for name, source in dataset.sources.items()
            if name != TEXT_SOURCE_NAME
            and (
                not reusable_visual_calibration
                or _calibration_key(source) != _calibration_key(initial_visual_sources.get(name))
            )
            and not _explicit_mean(overrides, name)
        ]
        if changed:
            raise OLMoConfigurationError(
                f"Supply calibrated dataset.mean_loss_weight for changed visual sources: {changed}"
            )

        def validate_length(component: Config):
            if (
                getattr(component, "max_sequence_length", recipe.sequence_length)
                != recipe.sequence_length
            ):
                raise OLMoConfigurationError("Visual and text sequence lengths must agree")

        for name, source in dataset.sources.items():
            if name != TEXT_SOURCE_NAME:
                source.apply(validate_length)
    targets = loss_mass_targets(
        dataset.mean_loss_weight,
        target_text_loss_mass=_text_loss_share(recipe),
        visual_example_weights=recipe.visual_example_weights,
        visual_loss_shares=recipe.visual_loss_shares,
    )
    if (
        any(
            name.startswith("dataset.target_loss_mass")
            or (name == "dataset" and isinstance(value, dict) and "target_loss_mass" in value)
            for name, value in overrides
        )
        and dataset.target_loss_mass != targets
    ):
        raise OLMoConfigurationError(
            "Set recipe.text_loss_share to change the supervised-loss allocation"
        )
    dataset.target_loss_mass = targets
    dataset.sampling_weights()
    config.train_module.source_loss_mass_targets = dict(targets)


def _validate_config(
    config: MixedMidtrainingExperimentConfig,
    overrides: list[tuple[str, Any]],
    tokenizer: TokenizerConfig,
    revision: str | None,
    budget: int,
    ancestry: str | None,
    initial_visual_sources: dict[str, Config],
    reusable_visual_calibration: bool,
) -> None:
    recipe, dataset, loader = config.recipe, config.dataset, config.data_loader
    if dataset.tokenizer != tokenizer or dataset.tokenizer_revision != revision:
        raise OLMoConfigurationError("Training tokenizer and revision must match alignment parent")
    if (
        loader.sequence_length != recipe.sequence_length
        or config.train_module.max_sequence_length != recipe.sequence_length
    ):
        raise OLMoConfigurationError(
            "Recipe, data-loader, and train-module sequence lengths must agree"
        )
    if (
        type(config.train_module.rank_microbatch_size) is not int
        or config.train_module.rank_microbatch_size <= 0
        or config.train_module.rank_microbatch_size % recipe.sequence_length
        or loader.global_batch_size % config.train_module.rank_microbatch_size
    ):
        raise OLMoConfigurationError("Global and microbatches must contain whole sequences")
    if loader.source_groups is not None or loader.group_sequence_quotas is not None:
        raise OLMoConfigurationError(
            "Fixed sequence quotas cannot implement calibrated loss shares"
        )
    replay = dataset.sources.get(TEXT_SOURCE_NAME)
    if isinstance(replay, ComposableTextReplayConfig):
        # The text run's own instance source; its length is checked against the loader's when
        # it is built, and its instances carry label masks.
        if (replay.pad_token_id, replay.eos_token_id) != (
            tokenizer.pad_token_id,
            tokenizer.eos_token_id,
        ):
            raise OLMoConfigurationError("Composable text replay must use the training tokenizer")
        masked_text = True
    else:
        if not isinstance(replay, PretrainingReplayConfig) or replay.split != "all":
            raise OLMoConfigurationError(
                "Mixed midtraining requires the complete explicit text replay"
            )
        text = replay.resolve_dataset()
        if text.tokenizer != tokenizer or text.sequence_length != recipe.sequence_length:
            raise OLMoConfigurationError(
                "Text source tokenizer and sequence length must match training"
            )
        if text.source_mixture_config is not None and (
            text.source_mixture_config.requested_tokens != budget
            or text.source_mixture_config.global_batch_size != loader.global_batch_size
        ):
            raise OLMoConfigurationError(
                "Text allocation must retain the complete recipe token budget"
            )
        masked_text = text.label_mask_paths is not None
    _configure_loss(
        config, overrides, masked_text, initial_visual_sources, reusable_visual_calibration
    )
    if dataset.model_vocab_size != config.model.lm.vocab_size:
        raise OLMoConfigurationError("Dataset and model vocabulary sizes must agree")
    if config.model.connector.output_dim != config.model.lm.d_model:
        raise OLMoConfigurationError("Connector output width must match the language model")
    _, token_ids = dataset.build_tokenizer()
    if config.model.image_patch_token_id != token_ids.im_patch_id:
        raise OLMoConfigurationError("Model image token ID must match the alignment tokenizer")
    if config.trainer.no_checkpoints:
        raise OLMoConfigurationError(
            "Mixed midtraining requires checkpoint loading; trainer.no_checkpoints must be false. "
            "Use trainer.callbacks.checkpointer.enabled=false to disable checkpoint writes."
        )
    if config.trainer.load_path != recipe.parent_checkpoint:
        raise OLMoConfigurationError(
            "Use recipe.parent_checkpoint or recipe.pretraining_checkpoint to select the initial model"
        )
    if recipe.parent_checkpoint and (
        config.trainer.load_strategy != LoadStrategy.always
        or config.trainer.load_optim_state is not False
        or config.trainer.load_trainer_state is not False
    ):
        raise OLMoConfigurationError("The alignment handoff requires model-only checkpoint loading")
    if recipe.pretraining_checkpoint and "initialize_multimodal" not in config.trainer.callbacks:
        raise OLMoConfigurationError(
            "Starting from the text LM requires the initialization callback"
        )
    if config.pretraining_checkpoint != ancestry:
        raise OLMoConfigurationError("Pretraining ancestry must match the starting checkpoint")
    source = recipe.parent_checkpoint or recipe.pretraining_checkpoint
    assert source is not None
    paths = []
    for value in (source, config.trainer.save_folder):
        path = normalize_path(value).rstrip("/")
        paths.append(path if is_url(path) else str(Path(path).resolve()))
    source_path, output_path = paths
    if (
        source_path == output_path
        or source_path.startswith(output_path + "/")
        or output_path.startswith(source_path + "/")
    ):
        raise OLMoConfigurationError("Use a separate output folder for mixed midtraining")


_STAGE1_VISUAL_LOSS_TARGETS: dict[str, dict[str, float]] = {
    "stage1_v3": STAGE1_V3_LOSS_TARGETS,
    "stage1_v4": STAGE1_V4_LOSS_TARGETS,
    "stage1_v5": STAGE1_V5_LOSS_TARGETS,
    "stage1_v6": STAGE1_V6_LOSS_TARGETS,
    "stage1_v7": STAGE1_V7_LOSS_TARGETS,
}


def _check_stage1_only_options(recipe: MixedMidtrainingRecipeConfig) -> None:
    for active, field_name, allowed in (
        (bool(recipe.high_res_share), "recipe.high_res_share", "stage1_v3 to stage1_v7"),
        (
            bool(recipe.nemotron_caption_overrides),
            "recipe.nemotron_caption_overrides",
            "stage1_v7",
        ),
        (bool(recipe.nemotron_keep_rows), "recipe.nemotron_keep_rows", "stage1_v7"),
        (
            bool(recipe.visual_loss_share_scale),
            "recipe.visual_loss_share_scale",
            "stage1_v3 to stage1_v7",
        ),
        (
            bool(recipe.pdfa_loss_shares or recipe.pdfa_mean_loss_weights),
            "recipe.pdfa_loss_shares",
            "stage1_v3 to stage1_v7",
        ),
        (
            bool(recipe.sa1b_points_loss_share or recipe.sa1b_points_mean_loss_weight),
            "recipe.sa1b_points_loss_share",
            "stage1_v3 to stage1_v7",
        ),
        (_has_shard_options(recipe), "recipe.shard_sources", "stage1_v3 to stage1_v7"),
        (
            bool(recipe.extra_loss_shares or recipe.extra_mean_loss_weights),
            "recipe.extra_loss_shares",
            "stage1_v3 to stage1_v7",
        ),
        (
            recipe.filter_pointing_audit is not None,
            "recipe.filter_pointing_audit",
            "stage1_v3 to stage1_v7",
        ),
        (
            recipe.annotation_layout != "documents",
            "recipe.annotation_layout",
            "stage1_v5 to stage1_v7 or recipe.annotation_documents",
        ),
        (recipe.pdfa_branched, "recipe.pdfa_branched", "stage1_v3 to stage1_v7"),
        (
            recipe.text_rich_unlock_code_data,
            "recipe.text_rich_unlock_code_data",
            "stage1_v3 to stage1_v7",
        ),
        (recipe.textocr_filter_spam, "recipe.textocr_filter_spam", "stage1_v3 to stage1_v7"),
        (recipe.sa1b_clean_v9, "recipe.sa1b_clean_v9", "stage1_v3 to stage1_v7"),
        (recipe.sa1b_exclude_stuff, "recipe.sa1b_exclude_stuff", "stage1_v3 to stage1_v7"),
        (recipe.olmocr_drop_empty, "recipe.olmocr_drop_empty", "stage1_v3 to stage1_v7"),
        (recipe.pdfa_filter_seo_spam, "recipe.pdfa_filter_seo_spam", "stage1_v3 to stage1_v7"),
        (
            bool(recipe.v9_loss_shares or recipe.v9_mean_loss_weights),
            "recipe.v9_loss_shares",
            "stage1_v3 to stage1_v7",
        ),
        (recipe.sparsetables_fix_html, "recipe.sparsetables_fix_html", "stage1_v3 to stage1_v7"),
        (
            recipe.chartnet_drop_derived_branches,
            "recipe.chartnet_drop_derived_branches",
            "stage1_v3 to stage1_v7",
        ),
        (
            recipe.babyvision_drop_meta_cot,
            "recipe.babyvision_drop_meta_cot",
            "stage1_v3 to stage1_v7",
        ),
        (
            recipe.pointing_p_annotated_negatives is not None,
            "recipe.pointing_p_annotated_negatives",
            "stage1_v3 to stage1_v7",
        ),
        (
            recipe.pointing_n_easy_samples is not None,
            "recipe.pointing_n_easy_samples",
            "stage1_v3 to stage1_v7",
        ),
        (
            recipe.pointing_coord_format != "html-v2",
            "recipe.pointing_coord_format",
            "stage1_v3 to stage1_v7",
        ),
    ):
        if active:
            raise OLMoConfigurationError(
                f"{field_name} needs {allowed} visual data built by the recipe"
            )


def _build_stage1_visual_sources_and_means(
    recipe: MixedMidtrainingRecipeConfig,
    *,
    documents: bool,
    build_sources: bool,
) -> tuple[dict[str, Config], dict[str, float]]:
    if not documents and recipe.annotation_layout != "documents":
        raise OLMoConfigurationError(
            "recipe.annotation_layout needs stage1_v5 to stage1_v7 or recipe.annotation_documents"
        )
    if documents and recipe.sequence_length < 65536:
        raise OLMoConfigurationError(
            "recipe.annotation_documents is calibrated at 65,536 tokens and longer, not "
            f"{recipe.sequence_length}"
        )
    nemotron = recipe.visual_data == "stage1_v7"
    filter_pointing_audit = (
        nemotron if recipe.filter_pointing_audit is None else recipe.filter_pointing_audit
    )
    means = dict(
        STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS
        if documents
        else _STAGE1_V3_MEANS.get(_stage1_v3_means_length(recipe.sequence_length) or 0, {})
    )
    if filter_pointing_audit and means:
        means.update(
            STAGE1_V3_DOCUMENTS_FILTERED_POINTING_MEAN_LOSS_WEIGHTS
            if documents
            else STAGE1_V3_FILTERED_POINTING_MEAN_LOSS_WEIGHTS
        )
    recipe.visual_example_weights = {}
    recipe.visual_loss_shares = dict(_STAGE1_VISUAL_LOSS_TARGETS[recipe.visual_data])
    if nemotron:
        means.update(STAGE1_V7_NEMOTRON_MEAN_LOSS_WEIGHTS)
        means["gui_syn"] = STAGE1_V7_GUI_SYN_MEAN_LOSS_WEIGHT
    if not build_sources:
        return {}, means

    if recipe.visual_loss_share_scale:
        try:
            recipe.visual_loss_shares = scale_visual_loss_shares(
                recipe.visual_loss_shares, recipe.visual_loss_share_scale
            )
        except ValueError as exc:
            raise OLMoConfigurationError(str(exc)) from exc
        means = {name: mean for name, mean in means.items() if name in recipe.visual_loss_shares}
    existing_names = set(recipe.visual_loss_shares)
    combined_added_shares: dict[str, float] = {}
    combined_added_means: dict[str, float] = {}
    if recipe.pdfa_loss_shares or recipe.pdfa_mean_loss_weights:
        _collect_added_visual_sources(
            existing_names,
            combined_added_shares,
            combined_added_means,
            recipe.pdfa_loss_shares,
            recipe.pdfa_mean_loss_weights,
            shares_field="pdfa_loss_shares",
            means_field="pdfa_mean_loss_weights",
            allowed_sources=STAGE1_PDFA_SOURCES,
            label="PDFA page",
        )
    if recipe.sa1b_points_loss_share or recipe.sa1b_points_mean_loss_weight:
        if not recipe.sa1b_points_loss_share:
            raise OLMoConfigurationError(
                "recipe.sa1b_points_mean_loss_weight requires recipe.sa1b_points_loss_share"
            )
        if (
            not isfinite(recipe.sa1b_points_mean_loss_weight)
            or recipe.sa1b_points_mean_loss_weight <= 0
        ):
            raise OLMoConfigurationError(
                "recipe.sa1b_points_loss_share needs recipe.sa1b_points_mean_loss_weight"
            )
        _collect_added_visual_sources(
            existing_names,
            combined_added_shares,
            combined_added_means,
            {SA1B_POINTS_SOURCE_NAME: recipe.sa1b_points_loss_share},
            {SA1B_POINTS_SOURCE_NAME: recipe.sa1b_points_mean_loss_weight},
            shares_field="sa1b_points_loss_share",
            means_field="sa1b_points_mean_loss_weight",
            label="SA-1B points",
        )
    if _has_shard_options(recipe):
        _validate_shard_sources(recipe, existing_names)
        _collect_added_visual_sources(
            existing_names,
            combined_added_shares,
            combined_added_means,
            recipe.shard_loss_shares,
            recipe.shard_mean_loss_weights,
            shares_field="shard_loss_shares",
            means_field="shard_mean_loss_weights",
            label="Shard",
        )
    if recipe.extra_loss_shares or recipe.extra_mean_loss_weights:
        _collect_added_visual_sources(
            existing_names,
            combined_added_shares,
            combined_added_means,
            recipe.extra_loss_shares,
            recipe.extra_mean_loss_weights,
            shares_field="extra_loss_shares",
            means_field="extra_mean_loss_weights",
            allowed_sources=STAGE1_EXTRA_SOURCES,
            label="Extra visual",
        )
    if recipe.v9_loss_shares or recipe.v9_mean_loss_weights:
        from olmo_core.internal.vision_v9_data import (
            STAGE1_V9_ADOPT_SOURCES,
            STAGE1_V9_PILOT_SOURCES,
        )

        allowed_v9 = (
            STAGE1_V9_ADOPT_SOURCES + STAGE1_V9_PILOT_SOURCES
            if recipe.v9_include_pilots
            else STAGE1_V9_ADOPT_SOURCES
        )
        _collect_added_visual_sources(
            existing_names,
            combined_added_shares,
            combined_added_means,
            recipe.v9_loss_shares,
            recipe.v9_mean_loss_weights,
            shares_field="v9_loss_shares",
            means_field="v9_mean_loss_weights",
            allowed_sources=allowed_v9,
            label="v9 visual",
        )
    if combined_added_shares:
        try:
            recipe.visual_loss_shares = with_added_loss_shares(
                recipe.visual_loss_shares, combined_added_shares, label="Added visual"
            )
        except ValueError as exc:
            raise OLMoConfigurationError(str(exc)) from exc
        means.update(combined_added_means)

    visual_sources = build_stage1_v3_sources(
        "joint",
        recipe.sequence_length,
        recipe.alignment_artifact_root,
        filter_pointing_audit=filter_pointing_audit,
    )
    # KDA's document mode isolates packed documents, not sibling annotation branches.
    set_annotation_sampling(visual_sources, "documents" if documents else "one")
    if nemotron:
        visual_sources.update(build_stage1_nemotron_sources(recipe.sequence_length))
        visual_sources["gui_syn"] = build_stage1_gui_syn_source(recipe.sequence_length)
    for name, path in recipe.nemotron_keep_rows.items():
        if name not in visual_sources or not hasattr(visual_sources[name], "keep_rows_path"):
            raise OLMoConfigurationError(f"recipe.nemotron_keep_rows: no Nemotron source {name!r}")
        if not isinstance(path, str) or not path:
            raise OLMoConfigurationError(
                f"recipe.nemotron_keep_rows.{name}: {path!r} must be a non-empty file path"
            )
        setattr(visual_sources[name], "keep_rows_path", path)
    apply_nemotron_caption_overrides(
        visual_sources,
        recipe.nemotron_caption_overrides,
        verify_files=True,
        error_cls=OLMoConfigurationError,
        prefix="recipe.nemotron_caption_overrides",
    )
    if recipe.visual_loss_share_scale:
        visual_sources = {
            name: source
            for name, source in visual_sources.items()
            if name in recipe.visual_loss_shares
        }
    if recipe.pdfa_loss_shares:
        pdfa = build_stage1_pdfa_sources(recipe.sequence_length, branched=recipe.pdfa_branched)
        visual_sources.update({name: pdfa[name] for name in recipe.pdfa_loss_shares})
    if recipe.sa1b_points_loss_share:
        visual_sources[SA1B_POINTS_SOURCE_NAME] = build_stage1_sa1b_points_source(
            recipe.sequence_length,
            max_points=recipe.sa1b_max_points,
        )
    for name, path in recipe.shard_sources.items():
        visual_sources[name] = build_stage1_shard_source(
            recipe.sequence_length,
            path,
            keep_column=recipe.shard_keep_columns.get(name),
            kinds=parse_shard_kinds(recipe.shard_kinds.get(name)),
            max_crops=recipe.shard_max_crops.get(name, 8),
            style=recipe.shard_styles.get(name),
        )
    if recipe.extra_loss_shares:
        extras = build_stage1_extra_sources(recipe.sequence_length)
        visual_sources.update({name: extras[name] for name in recipe.extra_loss_shares})
    if documents and recipe.annotation_layout in ("sequence", "branched"):
        sampling = "all" if recipe.annotation_layout == "branched" else "sequence"
        kwargs = (
            {"max_turns_per_doc": recipe.annotation_max_turns_per_doc}
            if sampling == "sequence"
            else {}
        )
        set_annotation_sampling(visual_sources, sampling, only_current="documents", **kwargs)
    if recipe.v9_loss_shares:
        from olmo_core.internal.vision_v9_data import V9_PREPARED_ROOT, build_stage1_v9_sources

        v9_sampling: AnnotationSampling = (
            "all"
            if (documents and recipe.annotation_layout == "branched")
            else ("sequence" if (documents and recipe.annotation_layout == "sequence") else "documents")
        )
        v9_sources = build_stage1_v9_sources(
            recipe.sequence_length,
            prepared_root=recipe.v9_data_root or V9_PREPARED_ROOT,
            include_pilots=recipe.v9_include_pilots,
            include_sources=tuple(recipe.v9_loss_shares.keys()),
            coord_format=recipe.pointing_coord_format,
            annotation_sampling=v9_sampling,
        )
        if v9_sampling == "sequence" and recipe.annotation_max_turns_per_doc is not None:
            for src_cfg in v9_sources.values():
                if getattr(src_cfg, "annotation_sampling", None) == "sequence" and hasattr(
                    src_cfg, "max_turns_per_doc"
                ):
                    setattr(src_cfg, "max_turns_per_doc", recipe.annotation_max_turns_per_doc)
        visual_sources.update(v9_sources)
    apply_high_res_share(
        visual_sources,
        recipe.high_res_share,
        recipe.high_res_max_crops,
        error_cls=OLMoConfigurationError,
        prefix="recipe.high_res_share",
    )
    if (
        recipe.text_rich_unlock_code_data
        or recipe.textocr_filter_spam
        or recipe.sa1b_clean_v9
        or recipe.sa1b_max_points != 60
        or recipe.sa1b_exclude_stuff
        or recipe.pointing_p_annotated_negatives is not None
        or recipe.pointing_n_easy_samples is not None
        or recipe.pointing_coord_format != "html-v2"
        or recipe.olmocr_drop_empty
        or recipe.pdfa_filter_seo_spam
        or recipe.sparsetables_fix_html
        or recipe.chartnet_drop_derived_branches
        or recipe.babyvision_drop_meta_cot
    ):
        apply_v9_phase1_cleanups(
            visual_sources,
            unlock_text_rich_code=recipe.text_rich_unlock_code_data,
            unlock_text_rich_data=False,
            filter_textocr_spam=recipe.textocr_filter_spam,
            clean_sa1b=recipe.sa1b_clean_v9,
            sa1b_max_points=recipe.sa1b_max_points,
            exclude_sa1b_stuff=recipe.sa1b_exclude_stuff,
            pointing_p_annotated_negatives=recipe.pointing_p_annotated_negatives,
            pointing_n_easy_samples=recipe.pointing_n_easy_samples,
            coord_format=recipe.pointing_coord_format,
            drop_empty_olmocr=recipe.olmocr_drop_empty,
            filter_pdfa_seo_spam=recipe.pdfa_filter_seo_spam,
            pdfa_seo_spam_keys_path=recipe.pdfa_seo_spam_keys_path,
            fix_sparsetables_html=recipe.sparsetables_fix_html,
            filter_chartnet_derived_branches=recipe.chartnet_drop_derived_branches,
            filter_babyvision_meta_cot=recipe.babyvision_drop_meta_cot,
        )
    log.info(
        "v9 recipe flags: layout=%s coord=%s olmocr_drop_empty=%s pdfa_filter_seo_spam=%s "
        "sparsetables_fix_html=%s chartnet_drop_derived=%s babyvision_drop_meta_cot=%s "
        "text_rich_code=%s textocr_spam=%s sa1b_clean=%s v9_include_pilots=%s v9_sources=%d",
        recipe.annotation_layout,
        recipe.pointing_coord_format,
        recipe.olmocr_drop_empty,
        recipe.pdfa_filter_seo_spam,
        recipe.sparsetables_fix_html,
        recipe.chartnet_drop_derived_branches,
        recipe.babyvision_drop_meta_cot,
        recipe.text_rich_unlock_code_data,
        recipe.textocr_filter_spam,
        recipe.sa1b_clean_v9,
        recipe.v9_include_pilots,
        len(recipe.v9_loss_shares),
    )
    return visual_sources, means


def build_config(
    cli: CliContext,
    text_config: ExperimentConfig | dict[str, Any] | None = None,
    launch: BeakerLaunchConfig | None = None,
    *,
    text_source: InstanceSourceConfig | None = None,
    num_nodes: int | None = None,
) -> MixedMidtrainingExperimentConfig:
    """Build mixed midtraining from checkpoint metadata and ordinary component overrides.

    No token arrays or visual datasets are opened. Dataset preparation and checkpoint
    loading remain the responsibility of the standard experiment runner.

    :param cli: The command line.
    :param text_config: The text team's mid-training config, built by their own launcher (for
        example a scaling-ladders midtraining or microanneal workload), in place of
        ``recipe.text_config``. Either an experiment config or its ``as_config_dict()``.
    :param launch: That launcher's own Beaker launch config (image, secrets, environment), used
        in place of the one this recipe builds.
    :param text_source: The text run's composable instance source, used as the text source in
        place of a NumPy dataset from the text config (the merged mid-training + long-context
        stream of scaling-ladders ``merged_mt_lc.py``). Its indexes are read from the text
        config's ``data_loader.work_dir``; the sequence length is the text config's, and
        ``recipe.max_tokens`` and ``recipe.text_mean_loss_weight`` must be set.
    :param num_nodes: Eight-GPU nodes to launch on (default two).
    """
    overrides = _clean_opts(cli.overrides)
    recipe = _build_recipe(cli, overrides)
    if text_config is not None and recipe.text_config:
        raise OLMoConfigurationError("Pass the text config in memory or as recipe.text_config")
    text: dict[str, Any] | None = None
    if isinstance(text_config, ExperimentConfig):
        text = text_config.as_config_dict()
    elif text_config is not None:
        text = dict(text_config)
    elif recipe.text_config:
        text = _load_text_config(recipe.text_config)
    if text is not None:
        for section in ("model", "train_module", "trainer", "data_loader"):
            if section not in text:
                raise OLMoConfigurationError(f"The text config lacks the {section!r} section")
    if text_source is not None:
        if text is None:
            raise OLMoConfigurationError("A composable text source needs its text config")
        if recipe.text_dataset is not None:
            raise OLMoConfigurationError("Pass a text source or recipe.text_dataset, not both")
        text_length = int(text["train_module"]["max_sequence_length"])
        if (
            any(name == "recipe.sequence_length" for name, _ in overrides)
            and recipe.sequence_length != text_length
        ):
            raise OLMoConfigurationError(
                "recipe.sequence_length must equal the text config's sequence length"
            )
        recipe.sequence_length = text_length
    phase: str | None = None
    if recipe.parent_checkpoint:
        parent, ancestry, phase = _resolve_parent(recipe)
        tokenizer = _parent_tokenizer(parent, ancestry)
        revision = _tokenizer_revision(recipe, parent)
    else:
        ancestry = recipe.pretraining_checkpoint
        assert ancestry is not None
        tokenizer = _lm_tokenizer(text, ancestry)
        revision = recipe.tokenizer_revision
        if revision is None and tokenizer == TokenizerConfig.dolma2():
            revision = _DOLMA2_REVISION
    loader = _build_data_loader(cli, recipe, text)
    if (
        type(loader.global_batch_size) is not int
        or loader.global_batch_size <= 0
        or loader.global_batch_size % recipe.sequence_length
    ):
        raise OLMoConfigurationError(
            "Global batch size must contain a positive whole number of sequences"
        )
    max_tokens = recipe.max_tokens
    if max_tokens is None:
        max_tokens = _LEGACY_MAX_TOKENS
        if text is not None:
            duration = text["trainer"]["max_duration"]
            unit = DurationUnit(duration["unit"])
            if unit == DurationUnit.tokens:
                max_tokens = int(duration["value"])
            elif unit == DurationUnit.steps:
                # As the microanneal workload sizes its mixture: steps x the global batch.
                max_tokens = int(duration["value"]) * loader.global_batch_size
            else:
                raise OLMoConfigurationError(
                    "The text config's duration must be in tokens or steps; set "
                    "recipe.max_tokens for an epoch-based text stage"
                )
    budget = (
        (max_tokens + loader.global_batch_size - 1) // loader.global_batch_size
    ) * loader.global_batch_size
    text_replay: Config
    if text_source is not None:
        assert text is not None
        text_replay = ComposableTextReplayConfig(
            source=text_source.copy(),
            work_dir=str(text["data_loader"]["work_dir"]),
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            document_masking=recipe.text_document_masking,
            chunked_source=recipe.text_chunked_source,
            chunk_length=recipe.text_chunk_length,
        )
        masked_text = True
    else:
        text_data = _build_text_dataset(recipe, tokenizer, budget, loader.global_batch_size, text)
        text_replay = PretrainingReplayConfig(dataset=text_data.copy(), split="all")
        masked_text = text_data.label_mask_paths is not None
    token_ids: Molmo2TokenIds | None = None
    if recipe.parent_checkpoint:
        model = _build_model(parent, text)
        if recipe.splice_before_embedding_norm is not None:
            model.splice_before_embedding_norm = recipe.splice_before_embedding_norm
        elif (
            model.connector.pre_norm
            and "splice_before_embedding_norm" not in parent["model"]
            and not any(name == "model.splice_before_embedding_norm" for name, _ in overrides)
        ):
            raise OLMoConfigurationError(
                "Parent checkpoint enables connector.pre_norm without recording "
                "model.splice_before_embedding_norm (saved before that field existed). "
                "Pass --model.splice_before_embedding_norm=true (for pre-norm-spliced v8 parents) "
                "or --model.splice_before_embedding_norm=false explicitly."
            )
        _apply_document_mode(model, recipe.document_mode)
        if phase != "joint":
            # Bridge and perception freeze the LM and switch router load balancing off; the LM
            # trains here, so the text LM's own coefficients come back.
            assert isinstance(model.lm, OLMoDDPModelConfig)
            _restore_pretraining_router_lb(model.lm, _pretrained_lm(text, ancestry))
    else:
        _, token_ids = MultimodalMixtureConfig(
            tokenizer=tokenizer.copy(),
            tokenizer_revision=revision,
            tokenizer_cache_dir=recipe.hf_cache_dir,
        ).build_tokenizer()
        model = _build_lm_model(recipe, text, token_ids)
    model.compile_loss = recipe.compile_loss
    stage1_v3 = recipe.visual_data in _STAGE1_VISUAL_LOSS_TARGETS and _text_loss_share(recipe) < 1.0
    documents = recipe.annotation_documents or recipe.visual_data in (
        "stage1_v5",
        "stage1_v6",
        "stage1_v7",
    )
    replaced_sources = any(name in {"dataset", "dataset.sources"} for name, _ in overrides)
    if not (stage1_v3 and not replaced_sources):
        _check_stage1_only_options(recipe)
    visual_sources: dict[str, Config] = {}
    if stage1_v3:
        visual_sources, means = _build_stage1_visual_sources_and_means(
            recipe, documents=documents, build_sources=not replaced_sources
        )
    else:
        means = dict(DEFAULT_VISUAL_MEAN_LOSS_WEIGHTS) if _text_loss_share(recipe) < 1.0 else {}
        if _text_loss_share(recipe) < 1.0 and not replaced_sources:
            visual_sources = build_visual_sources(
                sequence_length=recipe.sequence_length,
                max_crops=recipe.max_crops,
                alignment_artifact_root=recipe.alignment_artifact_root,
                midtraining_artifact_root=recipe.midtraining_artifact_root,
            )
    if not masked_text:
        means[TEXT_SOURCE_NAME] = float(recipe.sequence_length - 1)
    elif recipe.text_loss_share == 1.0:
        means[TEXT_SOURCE_NAME] = 1.0
    dataset = MultimodalMixtureConfig(
        tokenizer=tokenizer.copy(),
        sources=dict(sorted({**visual_sources, TEXT_SOURCE_NAME: text_replay}.items())),
        mean_loss_weight=means,
        tokenizer_revision=revision,
        tokenizer_cache_dir=recipe.hf_cache_dir,
        model_vocab_size=model.lm.vocab_size,
        add_coord_tokens=recipe.pointing_coord_format == "coord_tokens",
    )
    assert recipe.connector_lr_scale is not None
    assert recipe.connector_weight_decay is not None
    config = MixedMidtrainingExperimentConfig(
        run_name=cli.run_name,
        launch=(
            _build_launch(
                cli,
                work_dir=recipe.work_dir,
                text=text,
                hf_datasets_cache_dir=recipe.hf_datasets_cache_dir,
                num_nodes=num_nodes or _NUM_NODES,
            )
            if launch is None
            else launch.replace(num_nodes=num_nodes or _NUM_NODES)
        ),
        model=model,
        dataset=dataset,
        data_loader=loader,
        train_module=_build_train_module(
            recipe.sequence_length,
            budget,
            loader.global_batch_size,
            text_only=recipe.text_loss_share == 1.0,
            text=text,
            lm=model.lm if isinstance(model.lm, OLMoDDPModelConfig) else None,
            connector=model.connector,
            connector_lr_scale=recipe.connector_lr_scale,
            connector_weight_decay=recipe.connector_weight_decay,
            padding_input_token_id=tokenizer.eos_token_id if text_source is not None else None,
            balance_vit_crops=recipe.balance_vit_crops,
            skip_nonfinite_grad_steps=recipe.skip_nonfinite_grad_steps,
        ),
        trainer=_build_trainer(cli, recipe, budget, text, token_ids),
        recipe=recipe,
        pretraining_checkpoint=ancestry,
        alignment_phase=phase,
        init_seed=6198,
        **{
            # Process-level settings of the text run, as alignment inherits them.
            name: text[name]
            for name in ("backend", "process_group_timeout_seconds")
            if text is not None
            and name in text
            and name in {f.name for f in fields(MixedMidtrainingExperimentConfig)}
        },
    ).merge(cli.overrides)
    reconcile_connector_group_overrides(
        config.train_module.optim,
        config.model.connector,
        overrides=overrides,
    )
    if launch is not None and config.launch is not None:
        # A launcher-supplied launch config (scaling-ladders) skips the alignment launcher's
        # environment composition; the parquet sources' Arrow caches still go to shared storage.
        set_hf_datasets_cache(config.launch, config.recipe.hf_datasets_cache_dir)
    if stage1_v3 and config.launch is not None:
        # The v3 Stage-1 sources need packages beyond the text image (PDF rendering, HDF5), as
        # alignment installs them for its stage1_v3 data.
        config.launch.post_setup = " && ".join(
            step for step in (config.launch.post_setup, _STAGE1_V3_POST_SETUP) if step
        )
    reusable_visual_calibration = (
        stage1_v3
        and _stage1_v3_means_length(recipe.sequence_length) is not None
        and tokenizer == TokenizerConfig.dolma2()
        and revision == _DOLMA2_REVISION
    ) or (
        recipe.sequence_length == 8192
        and recipe.max_crops == 8
        and recipe.alignment_artifact_root == DEFAULT_ALIGNMENT_ARTIFACT_ROOT
        and recipe.midtraining_artifact_root == DEFAULT_MIDTRAINING_ARTIFACT_ROOT
        and tokenizer == TokenizerConfig.dolma2()
        and revision == _DOLMA2_REVISION
    )

    def _calibrated_baseline_source(name: str, source: Config) -> Config:
        updates: dict[str, Any] = {}
        if name in recipe.nemotron_keep_rows:
            updates["keep_rows_path"] = None
        if name in recipe.nemotron_caption_overrides:
            updates["caption_overrides"] = None
        return source.replace(**updates) if updates else source

    initial_visual_sources = {
        name: _calibrated_baseline_source(name, source) for name, source in visual_sources.items()
    }
    _validate_config(
        config,
        overrides,
        tokenizer,
        revision,
        budget,
        ancestry,
        initial_visual_sources,
        reusable_visual_calibration,
    )
    return config


def main() -> None:
    """Build mixed midtraining from the command line and run ``launch``, ``train`` or ``dry_run``."""
    cli = parse_cli_args()
    config = build_config(cli)
    cli.cmd.prepare_environment(config)
    run(cli.cmd, config)  # type: ignore[arg-type]
