"""Vision-language models with pooled image features in the language-model embedding stream."""

import contextlib
import os
from dataclasses import dataclass, replace
from typing import Any, Dict, Iterator, List, Literal, Optional, Tuple, Union, cast

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint

from olmo_core.config import Config, DType
from olmo_core.distributed.utils import barrier, is_distributed
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.embedding import SplitVocabEmbedding
from olmo_core.nn.functional import weighted_cross_entropy_loss
from olmo_core.nn.lm_head import LMOutputWithLoss, _select_hidden_for_logits
from olmo_core.nn.transformer.config import TransformerBlockConfig, TransformerConfig
from olmo_core.nn.vision.branching import (
    build_emo_branch_metadata,
    build_kda_branch_plan,
    has_sibling_branches,
)
from olmo_core.nn.vision.chunked_loss import chunked_weighted_cross_entropy_loss
from olmo_core.nn.vision.config import VisionEncoderConfig
from olmo_core.nn.vision.connector import (
    ImagePoolingType,
    ImageProjectorType,
    VisionConnectorConfig,
)
from olmo_core.nn.vision.crop_balance import balanced_encode
from olmo_core.nn.vision.molmo2_tokens import IM_PATCH_ID
from olmo_core.utils import move_to_device

__all__ = [
    "MOLMO2_BASE_VOCAB_SIZE",
    "MOLMO2_N_EXTRA_TOKENS",
    "MOLMO2_VOCAB_SIZE",
    "MultimodalLMConfig",
    "MultimodalLM",
    "MultimodalOLMoDDPModel",
]

MOLMO2_BASE_VOCAB_SIZE = 151_936
"""Molmo2's base text vocab (Qwen3's) — the number of IDs the model may *predict*."""

MOLMO2_N_EXTRA_TOKENS = 128
"""Molmo2's inputs-only image-special tokens, held in a separate embedding block."""

MOLMO2_VOCAB_SIZE = MOLMO2_BASE_VOCAB_SIZE + MOLMO2_N_EXTRA_TOKENS
"""Molmo2's total *input* vocab (base + extra); the LM head spans only the base."""


_INPUT_DIAGNOSTIC_NAMES = (
    "text embedding RMS",
    "connector output RMS",
    "spliced image embedding RMS",
)


def _molmo2_attn_backend():
    """Attention backend for the Molmo2 LM, matching the HF loader's rule.

    The multimodal masks (bidirectional image tokens + subsegment branch isolation) only run
    on the dense ``torch`` backend or the fused ``flex`` one; ``OLMO2_FLEX_ATTN=1`` selects
    FlexAttention (much faster for these masks, needs a GPU + ``torch.compile``).
    """
    from olmo_core.nn.attention import AttentionBackendName

    return (
        AttentionBackendName.flex
        if os.environ.get("OLMO2_FLEX_ATTN") == "1"
        else AttentionBackendName.torch
    )


@dataclass
class MultimodalLMConfig(Config):
    """
    Configuration for a multimodal (vision-language) transformer.

    Composes a language model (:class:`~olmo_core.nn.transformer.TransformerConfig`),
    a vision encoder (:class:`~olmo_core.nn.vision.VisionEncoderConfig`), and
    a vision-to-language connector
    (:class:`~olmo_core.nn.vision.VisionConnectorConfig`) into a single module
    that splices projected image features into the LM embedding stream.

    Example::

        lm_cfg = TransformerConfig.olmo2_1M(vocab_size=50000)
        vis_cfg = VisionEncoderConfig()           # CLIP ViT-L/14-336
        conn_cfg = VisionConnectorConfig.from_vision_encoder(vis_cfg, output_dim=lm_cfg.d_model)
        cfg = MultimodalLMConfig(
            lm=lm_cfg, vision=vis_cfg, connector=conn_cfg, image_patch_token_id=49152,
        )
        model = cfg.build()
    """

    lm: TransformerConfig
    """Language model configuration."""

    vision: VisionEncoderConfig
    """Vision encoder configuration."""

    connector: VisionConnectorConfig
    """Vision-to-language connector configuration."""

    image_patch_token_id: int = 0
    """
    LM vocabulary ID of the ``<im_patch>`` placeholder token. Positions in
    ``input_ids`` matching this ID receive projected image features via ``+=``
    during the forward pass. The data preprocessor is responsible for ensuring
    the number of occurrences of this token in the sequence matches the number
    of pooled image features the connector produces.
    """

    low_res_im_start_token_id: Optional[int] = None
    """
    Optional LM vocabulary ID of ``<low_res_im_start>`` (each image's overview start token).
    When set (or inferred for standard Molmo2 / dolma2 image patch IDs), contiguous back-to-back
    images without intervening text split cleanly into separate bidirectional image spans while
    keeping each image's overview and local crops together — matching ``olmo-eval`` inference.
    """

    vit_layers: Tuple[int, ...] = (-1,)
    """
    Indices of the ViT hidden-state layers to extract and concatenate before
    the connector. Negative indices count from the last layer. For example,
    ``(-1,)`` uses only the final layer; a two-layer selection such as ``(-2, -9)``
    requires :attr:`connector.num_input_layers` to be ``2``.
    """

    sync_vit_crops: bool = True
    """
    Pad the crops the vision encoder runs on to the maximum over data-parallel ranks, and
    barrier after it, so every rank issues the same number of encoder forwards. FSDP needs this
    (its all-gathers would otherwise desynchronize); the OLMoDDP train module switches it off,
    since DDP issues no collective in the forward pass.
    """

    document_mode: Optional[bool] = None
    """
    How packed examples are isolated. ``None`` decides from the language model: document
    boundaries (``doc_lens``) for recurrent sequence mixers, attention masks otherwise.
    ``True`` forces boundaries. ``False`` switches boundaries off: a recurrent LM then runs
    each packed sequence as one causal stream, its state carrying across the examples as text
    pretraining carries it across packed documents, with no masks, boundaries or positions;
    an attention LM keeps the mask path.
    """

    bidirectional_image_attention: bool = True
    """
    Allow each contiguous image span to attend bidirectionally within itself in softmax
    attention blocks (including Full-Attention layers of hybrid KDA+Attn models in
    ``document_mode``). Recorded in saved checkpoint configs so evaluation matches the
    checkpoint's training attention pattern.
    """

    splice_before_embedding_norm: bool = False
    """
    When ``True``, splice projected image features into ``<im_patch>`` positions before applying
    ``lm.embed_scale`` and ``lm.embedding_norm``. Defaults to ``False`` so checkpoints saved
    before this field existed retain post-norm splicing; fresh vision stacks
    (:meth:`molmo2_vision_stack`) and v8 recipes set ``True``.
    """

    loss_chunk_size: int = 4096
    """
    Tokens scored per chunk by the OLMoDDP model's weighted loss, so that a micro-batch's
    logits never exist all at once (each chunk's are recomputed in the backward pass).
    ``0`` scores every response token at once.
    """

    compile_loss: bool = False
    """
    Run the per-chunk math of that weighted loss (projection, log-sum-exp and partial sums in
    the forward; recomputed logits, softmax and their gradient in the backward) as static-shape
    :func:`torch.compile` graphs instead of eagerly. The arithmetic is unchanged up to the
    summation order within a chunk. Off by default; the mixed mid-training recipe turns it on.
    """

    @classmethod
    def _molmo2_like(
        cls,
        lm: TransformerConfig,
        *,
        connector_mlp_hidden_size: int,
        response_residual_dropout: float = 0.0,
        image_patch_token_id: int = IM_PATCH_ID,
        connector_pre_norm: bool = False,
        **kwargs,
    ) -> "MultimodalLMConfig":
        """
        Shared Molmo2 body: a SigLIP2-SO400M/14-378 ViT truncated to 25 of its 27 blocks
        and a two-layer attention-pooling connector. Identical across the released
        variants; only the LM and the connector's MLP width differ.

        :param lm: The already-built language-model config.
        :param connector_mlp_hidden_size: HF ``adapter_config.intermediate_size``. Equal to
            the LM's feed-forward hidden size in every released variant, but a distinct
            field, so it is passed explicitly rather than derived from ``lm``.
        :param image_patch_token_id: Token id whose positions receive the image features;
            Molmo2's own ``<im_patch>`` id by default, a spare row of the LM's vocabulary
            when the LM is not a Molmo2 one.
        """
        from olmo_core.nn.vision.config import VisionEncoderType

        # mm_olmo `llm.response_residual_dropout`: drop this fraction of the residual on
        # *response* tokens only (`residual_dropout` stays 0 for prompt and image tokens).
        # Defaults to 0 so the factory keeps matching the HF-derived config, which describes
        # the released weights for inference; training scripts opt in (stage 1 uses 0.1).
        if response_residual_dropout:
            if not isinstance(lm.block, TransformerBlockConfig):
                raise OLMoConfigurationError(
                    "response_residual_dropout needs a single block config, got a per-block dict"
                )
            lm.block.masked_dropout = response_residual_dropout

        # Molmo2 keeps only blocks 0..24 of SigLIP2's 27 — everything past the deepest
        # feature layer (``vit_layers`` max 24) is dropped. ``name`` is a label only (the
        # SigLIP variant is selected by use_cls_token / patch_embedding_bias / use_pre_ln);
        # we use ``siglip`` so this is byte-identical to the HF-derived config.
        vision = replace(
            VisionEncoderConfig.siglip2_so400m_patch14_378(),
            name=VisionEncoderType.siglip,
            image_num_layers=25,
        )
        return cls(
            lm=lm,
            vision=vision,
            connector=VisionConnectorConfig(
                image_emb_dim=vision.image_emb_dim,
                image_num_heads=vision.image_num_heads,
                image_num_key_value_heads=vision.image_num_key_value_heads,
                image_head_dim=vision.image_head_dim,
                output_dim=lm.d_model,
                num_input_layers=2,
                pooling_type=ImagePoolingType.attention_meanq,
                pooling_attention_mask=True,
                projector_type=ImageProjectorType.mlp,
                mlp_hidden_size=connector_mlp_hidden_size,
                pre_norm=connector_pre_norm,
            ),
            image_patch_token_id=image_patch_token_id,
            vit_layers=(24, 18),
            # The head spans the base vocab structurally, so no logit masking is required.
            **kwargs,
        )

    @classmethod
    def molmo2_vision_stack(
        cls,
        lm: TransformerConfig,
        *,
        image_patch_token_id: int,
        connector_pre_norm: bool = True,
        splice_before_embedding_norm: bool = True,
        **kwargs,
    ) -> "MultimodalLMConfig":
        """
        Molmo2's vision tower and connector around an already-built language model.

        The vision encoder and the connector are those of :meth:`molmo2_4B` (SigLIP2-SO400M/14
        truncated to 25 blocks, two-layer attention-pooling connector with a 9,728-wide MLP),
        with connector pre-norm and pre-norm splicing enabled by default and the connector
        projecting into ``lm.d_model``. This is the configuration for aligning a vision tower
        to a language model from another checkpoint; the connector is freshly initialised
        rather than loaded from a Molmo2 checkpoint.

        :param lm: The already-built language-model config.
        :param image_patch_token_id: The token id in ``lm``'s vocabulary that marks image
            patch positions.
        :param connector_pre_norm: Enable RMSNorm pre-norm on the freshly initialised connector
            (default ``True``).
        :param splice_before_embedding_norm: Splice projected image features before
            ``lm.embed_scale`` and ``lm.embedding_norm`` (default ``True``).
        """
        return cls._molmo2_like(
            lm,
            connector_mlp_hidden_size=9728,
            image_patch_token_id=image_patch_token_id,
            connector_pre_norm=connector_pre_norm,
            splice_before_embedding_norm=splice_before_embedding_norm,
            **kwargs,
        )

    @classmethod
    def molmo2_4B(
        cls, *, rope_theta: int = 5_000_000, response_residual_dropout: float = 0.0, **kwargs
    ) -> "MultimodalLMConfig":
        """
        Molmo2-4B architecture: a Qwen3-4B LM plus the shared Molmo2 vision stack.

        Equivalent to
        :func:`~olmo_core.nn.vision.molmo2_loader.molmo2_config_from_hf_config` applied to
        ``allenai/Molmo2-4B``, but without reading anything from the Hugging Face Hub — so
        training from base checkpoints has no dependency on the released Molmo2 repo (whose
        remote code also needs ``trust_remote_code=True``).

        :param rope_theta: RoPE base. Defaults to ``5_000_000``, matching the *released*
            Molmo2-4B weights. When initialising the LM from **base** Qwen3-4B, pass
            ``1_000_000`` instead — that is what those weights were trained with (and what
            mm_olmo's stage-1 ``QWEN3_4B`` config uses). Note Molmo2-4B is the only released
            variant whose base differs from its Qwen3 backbone's.
        """
        return cls._molmo2_like(
            TransformerConfig.qwen3_4B(
                vocab_size=MOLMO2_BASE_VOCAB_SIZE,
                n_extra_vocab=MOLMO2_N_EXTRA_TOKENS,
                rope_theta=rope_theta,
                # The released pretrain configs set `rope_full_precision: true`.
                rope_full_precision=True,
                attn_backend=_molmo2_attn_backend(),
                dtype=DType.float32,
            ),
            connector_mlp_hidden_size=9728,
            response_residual_dropout=response_residual_dropout,
            **kwargs,
        )

    @classmethod
    def molmo2_0_6B(
        cls, *, rope_theta: int = 1_000_000, response_residual_dropout: float = 0.0, **kwargs
    ) -> "MultimodalLMConfig":
        """
        The Molmo2 architecture on a Qwen3-0.6B LM: the shared Molmo2 vision stack, with a
        connector MLP as wide as the LM's feed-forward (3,072), the rule the released 4B
        (9,728) and 8B (12,288) follow. There is no released Molmo2 at this size, so this is
        for training from base weights only.

        :param rope_theta: RoPE base. ``1_000_000``, Qwen3-0.6B's.
        """
        return cls._molmo2_like(
            TransformerConfig.qwen3_0_6B(
                vocab_size=MOLMO2_BASE_VOCAB_SIZE,
                n_extra_vocab=MOLMO2_N_EXTRA_TOKENS,
                rope_theta=rope_theta,
                rope_full_precision=True,
                attn_backend=_molmo2_attn_backend(),
                dtype=DType.float32,
            ),
            connector_mlp_hidden_size=3072,
            response_residual_dropout=response_residual_dropout,
            **kwargs,
        )

    @classmethod
    def molmo2_1_7B(
        cls, *, rope_theta: int = 1_000_000, response_residual_dropout: float = 0.0, **kwargs
    ) -> "MultimodalLMConfig":
        """
        The Molmo2 architecture on a Qwen3-1.7B LM, built like :meth:`molmo2_0_6B` with a
        6,144-wide connector MLP (the LM's feed-forward width). There is no released Molmo2 at
        this size, so this is for training from base weights only.

        :param rope_theta: RoPE base. ``1_000_000``, Qwen3-1.7B's.
        """
        return cls._molmo2_like(
            TransformerConfig.qwen3_1_7B(
                vocab_size=MOLMO2_BASE_VOCAB_SIZE,
                n_extra_vocab=MOLMO2_N_EXTRA_TOKENS,
                rope_theta=rope_theta,
                rope_full_precision=True,
                attn_backend=_molmo2_attn_backend(),
                dtype=DType.float32,
            ),
            connector_mlp_hidden_size=6144,
            response_residual_dropout=response_residual_dropout,
            **kwargs,
        )

    @classmethod
    def molmo2_8B(
        cls, *, rope_theta: int = 1_000_000, response_residual_dropout: float = 0.0, **kwargs
    ) -> "MultimodalLMConfig":
        """
        Molmo2-8B architecture: a Qwen3-8B LM plus the shared Molmo2 vision stack.

        Equivalent to
        :func:`~olmo_core.nn.vision.molmo2_loader.molmo2_config_from_hf_config` applied to
        ``allenai/Molmo2-8B``, without reading from the Hugging Face Hub.

        :param rope_theta: RoPE base. ``1_000_000`` for both the released Molmo2-8B weights
            and base Qwen3-8B, so unlike :meth:`molmo2_4B` the default is correct for either
            weight source. Note this variant is **not** weight-tied (neither is Qwen3-8B).
        """
        return cls._molmo2_like(
            TransformerConfig.qwen3_8B(
                vocab_size=MOLMO2_BASE_VOCAB_SIZE,
                n_extra_vocab=MOLMO2_N_EXTRA_TOKENS,
                rope_theta=rope_theta,
                # The released pretrain configs set `rope_full_precision: true`.
                rope_full_precision=True,
                attn_backend=_molmo2_attn_backend(),
                dtype=DType.float32,
            ),
            connector_mlp_hidden_size=12288,
            response_residual_dropout=response_residual_dropout,
            **kwargs,
        )

    def build(self, init_device: str = "cpu") -> "MultimodalLM":
        """
        Instantiate the multimodal model on ``init_device``.

        :param init_device: Device string (e.g. ``"cpu"``, ``"meta"``).
        :returns: A :class:`MultimodalLM`, or a :class:`MultimodalOLMoDDPModel` when the language
            model is an :class:`~olmo_core.nn.transformer.OLMoDDPModelConfig`.
        """
        from olmo_core.nn.transformer import OLMoDDPModelConfig

        if isinstance(self.lm, OLMoDDPModelConfig):
            return MultimodalOLMoDDPModel(self, init_device=init_device)
        return MultimodalLM(self, init_device=init_device)


class MultimodalLM(nn.Module):
    """
    Vision-language model: vision encoder + connector + language model.

    Forward pass flow:

    1. Look up LM token embeddings for ``input_ids``.
    2. If images are provided, run them through the vision tower, extract the
       configured ViT layers, optionally strip the CLS / register prefix, and
       gather/pool/project via the connector to produce one feature per
       ``<im_patch>`` placeholder token.
    3. Add the projected image features back into the LM embedding sequence
       at every position where ``input_ids == image_patch_token_id``.
    4. Run the LM with the modified embeddings.

    :param cfg: Multimodal model configuration.
    :param init_device: Device on which to initialise parameters.
    """

    def __init__(self, cfg: MultimodalLMConfig, init_device: str = "cpu"):
        super().__init__()
        self.cfg = cfg
        self.lm = cfg.lm.build(init_device=init_device)
        # Cached so `forward` only builds a drop mask when some block will consume it.
        self._masked_residual_dropout = float(getattr(cfg.lm.block, "masked_dropout", 0.0) or 0.0)
        self.vision = cfg.vision.build(init_device=init_device)
        self.connector = cfg.connector.build(init_device=init_device)
        self._collect_input_diagnostics = False
        self._input_diagnostic_sums: Dict[str, torch.Tensor] = {}
        self._input_diagnostic_counts: Dict[str, int] = {}
        # Resolved lazily from the LM's sequence mixers unless the config decides; tests may
        # set it directly.
        self._document_mode: Optional[bool] = cfg.document_mode
        self._recurrent_mixers: Optional[bool] = None
        self._emo_routers: Optional[bool] = None
        self._lm_structure_cache: Optional[Tuple[List[nn.Module], List[str], List[int]]] = None
        self.sync_vit_crops: bool = cfg.sync_vit_crops
        # Set by the train module through `set_crop_balance_group`.
        self._crop_balance_group: Optional[dist.ProcessGroup] = None
        self._crop_balance_counts: List[List[int]] = []

    def set_crop_balance_group(self, group: Optional[dist.ProcessGroup]) -> None:
        """
        Share the vision encoder's crops evenly among the ranks of ``group`` in training forwards
        (see :mod:`olmo_core.nn.vision.crop_balance`), or stop with ``None``.

        Every rank of ``group`` must hold its own replica of the vision encoder and run its
        training forwards together with the others. Balancing takes the place of
        :attr:`sync_vit_crops`' padding and barrier. Evaluation forwards encode their own crops.
        """
        self._crop_balance_group = group
        self._crop_balance_counts = []

    def _active_crop_balance_group(self) -> Optional[dist.ProcessGroup]:
        return self._crop_balance_group if self.training else None

    def pop_crop_balance_counts(self) -> List[List[int]]:
        """
        Return every rank's crop count before balancing for each balanced encoder call since the
        last pop, in call order (empty without balancing). A text-only batch counts its
        placeholder crop.
        """
        counts, self._crop_balance_counts = self._crop_balance_counts, []
        return counts

    def uses_document_boundaries(self) -> bool:
        """
        Whether packed examples are isolated through document boundaries (``doc_lens``) instead
        of attention masks.

        Recurrent sequence mixers such as :class:`~olmo_core.nn.attention.kda.KimiDeltaAttention`
        cannot apply an attention mask; they reset their state at document boundaries instead
        (``cu_doc_lens``), and the attention layers of such language models take the same
        boundaries through their variable-length kernels. When any LM block uses such a mixer,
        :meth:`forward` derives one document per packed example from ``example_ids``; full-attention
        layers still use bidirectional per-image spans (when ``bidirectional_image_attention`` is
        enabled) and prefix-shared sibling-branch masks when present.
        """
        if self._document_mode is None:
            self._document_mode = self.has_recurrent_mixers()
        return self._document_mode

    def has_recurrent_mixers(self) -> bool:
        """Whether any LM block uses a recurrent sequence mixer, which cannot apply masks."""
        if self._recurrent_mixers is None:
            from olmo_core.nn.attention.kda import KimiDeltaAttention

            self._recurrent_mixers = any(
                isinstance(module, KimiDeltaAttention) for module in self.lm.modules()
            )
        return self._recurrent_mixers

    def _has_emo_routers(self) -> bool:
        """Whether any LM block routes with EMO document pools, which need document ids."""
        if self._emo_routers is None:
            self._emo_routers = any(
                getattr(
                    getattr(block, "routed_experts_router", None), "requires_segment_ids", False
                )
                for block in self.lm.blocks.values()
            )
        return self._emo_routers

    # -- input-scale diagnostics ------------------------------------------------------------

    def set_input_diagnostics(self, enabled: bool) -> None:
        """Enable or disable detached embedding-scale diagnostics for the next forwards."""
        self._collect_input_diagnostics = enabled
        self._input_diagnostic_sums.clear()
        self._input_diagnostic_counts.clear()

    @torch.no_grad()
    def _record_input_diagnostic(self, name: str, values: torch.Tensor) -> None:
        if not self._collect_input_diagnostics or values.numel() == 0:
            return
        sum_squares = values.detach().float().square().sum()
        if name in self._input_diagnostic_sums:
            self._input_diagnostic_sums[name] += sum_squares
            self._input_diagnostic_counts[name] += values.numel()
        else:
            self._input_diagnostic_sums[name] = sum_squares
            self._input_diagnostic_counts[name] = values.numel()

    @torch.no_grad()
    def pop_input_diagnostics(
        self,
        *,
        reduce_across_process_group: bool = False,
        process_group: Optional[dist.ProcessGroup] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Return the accumulated RMS values and disable collection.

        :param reduce_across_process_group: Reduce sums and counts before computing each RMS.
        :param process_group: The process group to reduce across. ``None`` uses the default group.
        """
        if reduce_across_process_group:
            if not is_distributed():
                raise RuntimeError("cannot reduce input diagnostics outside distributed training")
            device = next(self.parameters()).device
            n_metrics = len(_INPUT_DIAGNOSTIC_NAMES)
            stats = torch.zeros(2 * n_metrics, dtype=torch.float64, device=device)
            for idx, name in enumerate(_INPUT_DIAGNOSTIC_NAMES):
                if name in self._input_diagnostic_sums:
                    stats[idx] = self._input_diagnostic_sums[name].double()
                    stats[n_metrics + idx] = self._input_diagnostic_counts[name]
            self.set_input_diagnostics(False)
            dist.all_reduce(stats, group=process_group)
            return {
                name: torch.sqrt(stats[idx] / stats[n_metrics + idx])
                for idx, name in enumerate(_INPUT_DIAGNOSTIC_NAMES)
                if stats[n_metrics + idx] > 0
            }

        diagnostics = {
            name: torch.sqrt(sum_squares / self._input_diagnostic_counts[name])
            for name, sum_squares in self._input_diagnostic_sums.items()
        }
        self.set_input_diagnostics(False)
        return diagnostics

    # -- model introspection (mirrors the Transformer API used by the trainer / callbacks) --

    @property
    def num_params(self) -> int:
        """Total number of parameters (LM + vision + connector)."""
        return sum(p.numel() for p in self.parameters())

    @property
    def num_trainable_params(self) -> int:
        """Number of parameters with gradient computation enabled."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @property
    def num_non_embedding_params(self) -> int:
        """All parameters excluding the LM token-embedding table (the vision encoder
        and connector have no token embeddings, so they count in full)."""
        vision_connector = sum(
            p.numel() for m in (self.vision, self.connector) for p in m.parameters()
        )
        return self.lm.num_non_embedding_params + vision_connector

    @property
    def is_moe(self) -> bool:
        """Whether the language model uses mixture-of-experts layers."""
        return self.lm.is_moe

    def num_flops_per_token(self, seq_len: int) -> int:
        """Idealized FLOPs/token for the language model only. The vision encoder /
        connector run per-image (not per-token), so their FLOPs are reported separately
        via :meth:`image_encoder_flops` and added to the throughput/MFU accounting."""
        return self.lm.num_flops_per_token(seq_len)

    @property
    def _n_vision_params(self) -> int:
        if not hasattr(self, "_n_vision_params_cache"):
            self._n_vision_params_cache = sum(p.numel() for p in self.vision.parameters())
        return self._n_vision_params_cache

    @property
    def _n_connector_params(self) -> int:
        if not hasattr(self, "_n_connector_params_cache"):
            self._n_connector_params_cache = sum(p.numel() for p in self.connector.parameters())
        return self._n_connector_params_cache

    def image_encoder_flops(
        self, n_crops: int, n_patches_per_crop: int, n_pooled_tokens: int
    ) -> int:
        """Idealized FLOPs for the vision half of one batch, for MFU accounting.

        The ViT processes every (padded) crop in the batch, so ``n_crops`` should be the
        full ``B * n_crops`` of the images tensor. A frozen encoder is forward-only (2
        FLOPs/param/patch for the linear layers, plus the attention score+context quadratic
        ``4·L·P·d`` per patch); a trainable encoder uses the forward-plus-backward multipliers
        (6 and 12). The connector is **trained** → 6 FLOPs/param (fwd+bwd) per pooled output
        token.

        :param n_crops: total number of image crops processed by the ViT this batch.
        :param n_patches_per_crop: patches per crop fed to the ViT (``P``).
        :param n_pooled_tokens: number of pooled ``<im_patch>`` tokens produced.
        """
        d = self.cfg.vision.image_emb_dim
        n_layers = self.cfg.vision.image_num_layers
        n_raw = n_crops * n_patches_per_crop
        vision_multiplier = (
            6 if any(param.requires_grad for param in self.vision.parameters()) else 2
        )
        attention_multiplier = 12 if vision_multiplier == 6 else 4
        vit = n_raw * (
            vision_multiplier * self._n_vision_params
            + attention_multiplier * n_layers * n_patches_per_crop * d
        )
        connector = n_pooled_tokens * 6 * self._n_connector_params
        return int(vit + connector)

    def _vit_crop_microbatch(self) -> int:
        """Max crops per ViT forward per batch row (default 256; ``0`` disables chunking).

        Controlled by ``VIT_CROP_MICROBATCH``. Chunking bounds working memory and avoids 32-bit
        indexing fallbacks on large crop batches.
        """
        return int(os.environ.get("VIT_CROP_MICROBATCH", "256"))

    _DEFAULT_VIT_UNCHECKPOINTED_CROPS: int = 768

    def _vit_uncheckpointed_crop_limit(self) -> Optional[int]:
        """Maximum cumulative crops kept uncheckpointed before ViT chunks use whole-chunk
        activation checkpointing during training (env: ``VIT_CHECKPOINT_CHUNKS``; unset uses
        ``_DEFAULT_VIT_UNCHECKPOINTED_CROPS``, ``"0"`` disables, ``"1"`` checkpoints all chunks,
        or an integer >= 2 sets a custom cap).
        """
        raw = os.environ.get("VIT_CHECKPOINT_CHUNKS")
        if raw is None or raw == "":
            return self._DEFAULT_VIT_UNCHECKPOINTED_CROPS
        if raw == "0":
            return None
        if raw == "1":
            return 0
        try:
            limit = int(raw)
        except ValueError as e:
            raise ValueError(
                f"Invalid VIT_CHECKPOINT_CHUNKS={raw!r}; expected '0', '1', or a non-negative int"
            ) from e
        if limit < 0:
            raise ValueError(
                f"Invalid VIT_CHECKPOINT_CHUNKS={raw!r}; expected '0', '1', or a non-negative int"
            )
        return limit

    def _vit_chunk_features(self, images: torch.Tensor, *, checkpoint_chunk: bool) -> torch.Tensor:
        """:meth:`_vit_forward_features`, checkpointed as a whole when ``checkpoint_chunk`` is set."""
        if not (checkpoint_chunk and self.training and torch.is_grad_enabled()):
            return self._vit_forward_features(images)
        vision_cfg = getattr(self.vision, "cfg", None)
        # Replay dropout masks on recompute only when the ViT actually uses dropout.
        uses_dropout = (
            getattr(vision_cfg, "attention_dropout", 1.0) != 0.0
            or getattr(vision_cfg, "residual_dropout", 1.0) != 0.0
        )
        return cast(
            torch.Tensor,
            checkpoint(
                self._vit_forward_features,
                images,
                use_reentrant=False,
                preserve_rng_state=uses_dropout,
            ),
        )

    def _vit_forward_features(self, images: torch.Tensor) -> torch.Tensor:
        """Run ViT on ``images`` ``(B*T, N, patch_dim)`` and return ``(B*T, n_patches, dim)``."""
        hidden_states: List[torch.Tensor] = self.vision(images)
        selected = [hidden_states[i] for i in self.cfg.vit_layers]
        features = torch.cat(selected, dim=-1) if len(selected) > 1 else selected[0]
        num_prefix = getattr(self.vision, "num_prefix_tokens", 0)
        if num_prefix > 0:
            features = features[:, num_prefix:]
        return features

    def _encode_images(
        self,
        images: torch.Tensor,
        pooled_patches_idx: torch.Tensor,
        counts: Optional[List[int]] = None,
        compact_pooled_rows: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Encode pre-patchified images into LM-space pooled features.

        Only the crops that ``pooled_patches_idx`` refers to go through the vision encoder. The
        collator pads every example's crop axis to the longest in the batch with zero crops, and
        each of those would otherwise cost a full encoder forward and backward. A batch that
        refers to no crop at all (text only) still runs one crop, so the vision path and its
        parameters take part in every step.

        Compact images, ``(total_crops, n_patches, patch_dim)`` with ``counts`` saying how many
        consecutive crops belong to each example, are the real crops already and go to the
        encoder as they are.

        :param images: Shape ``(B, n_crops, n_patches, patch_dim)``, or compact
            ``(total_crops, n_patches, patch_dim)``.
        :param pooled_patches_idx: Shape ``(B, n_pooled, pool_size)`` —
            indices into the flattened ``(n_crops * n_patches)`` patch axis
            for each pool group, with ``-1`` marking padded slots.
        :param counts: Crops per example as :func:`_crop_counts` derives them; computed here
            from ``pooled_patches_idx`` (one device-to-host sync) when not given. Required with
            compact images, whose crop axis is the sum of the counts.
        :param compact_pooled_rows: With compact images, the rows to pool as
            :func:`_compact_pooled_rows` gives them, ``(n_rows, pool_size)`` indices into the
            encoder's features of all the batch's crops. The connector then pools exactly these
            rows, without placing the features in the padded per-example layout first.
        :returns: Shape ``(B, n_pooled, lm_d_model)``, or ``(n_rows, lm_d_model)`` with
            ``compact_pooled_rows``.
        """
        device = images.device
        microbatch = self._vit_crop_microbatch()
        compact = images.ndim == 3
        if compact:
            if counts is None:
                raise ValueError("Compact images need the crops per example (`counts`)")
            B, N = pooled_patches_idx.shape[0], images.shape[1]
            if len(counts) != B or sum(counts) != images.shape[0]:
                raise ValueError(
                    f"Compact images carry {images.shape[0]} crops but the crop counts of the "
                    f"{len(counts)} examples sum to {sum(counts)} ({B} pooled rows)"
                )
        else:
            B, T, N, _ = images.shape
            if counts is None:
                counts = _crop_counts(pooled_patches_idx, N)
            if max(counts) > T:
                raise ValueError(
                    f"pooled_patches_idx refers to crop {max(counts) - 1} but images has {T} crops"
                )
        n_used = max(max(counts), 1)
        dest = [b * n_used + c for b, n in enumerate(counts) for c in range(n)]
        if compact:
            # One zero crop stands in for a batch without any, as the padded collator's dummy.
            flat = images if dest else images.new_zeros((1, N, images.shape[-1]))
        else:
            rows = [b * T + c for b, n in enumerate(counts) for c in range(n)]
            if not rows:
                rows = [0]
            flat = images.reshape(B * T, N, -1).index_select(0, torch.tensor(rows, device=device))
        if not dest:
            dest = [0]
        n_real = flat.shape[0]

        balance_group = self._active_crop_balance_group()
        if balance_group is None and self.sync_vit_crops and is_distributed():
            # Same number of encoder forwards on every rank (FSDP all-gathers stay in lockstep).
            n_max = torch.tensor([n_real], device=device, dtype=torch.int32)
            dist.all_reduce(n_max, op=dist.ReduceOp.MAX)
            n_pad = int(n_max.item())
            if n_pad > n_real:
                flat = torch.cat([flat, flat.new_zeros((n_pad - n_real, N, flat.shape[-1]))])

        # ``VIT_CROP_MICROBATCH`` counts crops per batch row, as it did on the padded layout.
        chunk = microbatch * B
        uncheckpointed_limit = self._vit_uncheckpointed_crop_limit()

        def encode(crops: torch.Tensor) -> torch.Tensor:
            step = chunk if chunk > 0 else crops.shape[0]
            if crops.shape[0] <= step:
                return self._vit_chunk_features(
                    crops,
                    checkpoint_chunk=(
                        uncheckpointed_limit is not None and crops.shape[0] > uncheckpointed_limit
                    ),
                )
            return torch.cat(
                [
                    self._vit_chunk_features(
                        crops[start : start + step],
                        checkpoint_chunk=(
                            uncheckpointed_limit is not None
                            and min(start + step, crops.shape[0]) > uncheckpointed_limit
                        ),
                    )
                    for start in range(0, crops.shape[0], step)
                ]
            )

        if balance_group is None:
            features = encode(flat)
        else:
            # ``flat`` holds at least one crop on every rank (the zero crop of a batch without
            # any), as balancing requires.
            features, rank_counts = balanced_encode(encode, flat, balance_group)
            self._crop_balance_counts.append(rank_counts)
        features = features[:n_real]
        if features.shape[1] != N:
            raise OLMoConfigurationError(
                f"The vision encoder returned {features.shape[1]} features per crop for {N} "
                "patches; pooled_patches_idx assumes one feature per patch"
            )

        if compact_pooled_rows is not None:
            return self.connector(features.reshape(1, n_real * N, -1), compact_pooled_rows[None])[0]

        # Back to one row of ``n_used * N`` features per example, the layout the indices address.
        placed = features.new_zeros((B * n_used, N, features.shape[-1])).index_copy(
            0, torch.tensor(dest, device=device), features
        )
        return self.connector(placed.reshape(B, n_used * N, -1), pooled_patches_idx)

    def encode_images(
        self,
        images: torch.Tensor,
        pooled_patches_idx: torch.Tensor,
        image_crop_counts: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Encode images into the compact ``(total_valid_pooled_rows, d_model)`` features that
        :meth:`forward` splices at the ``<im_patch>`` positions, so they can be computed once and
        reused across autoregressive forwards (``encoded_image_features``).

        :param images: Shape ``(B, n_crops, n_patches, patch_dim)``, or the batch's real crops
            in example order, ``(total_crops, n_patches, patch_dim)``, with ``image_crop_counts``.
        :param pooled_patches_idx: Shape ``(B, n_pooled, pool_size)``; a row whose indices are
            all ``-1`` is collator padding and is dropped. With compact images its indices still
            address each example's own crop axis.
        :param image_crop_counts: ``(B,)`` crops per example; required with compact images and
            ignored otherwise.
        """
        device = self.lm.device
        # Row bookkeeping runs on the host copy of the indices when the caller hands one over
        # (the trainer does): the crop counts and the valid-row selection then cost no
        # device-to-host sync.
        idx_host = pooled_patches_idx if pooled_patches_idx.device.type == "cpu" else None
        # Pixels arrive in the collator's dtype (float32, or bfloat16 to halve the copy) and are
        # computed in the tower's; the cast is a no-op when they already match.
        images = images.to(device=device, dtype=next(self.vision.parameters()).dtype)
        pooled_patches_idx = pooled_patches_idx.to(device)
        n_patches = images.shape[1] if images.ndim == 3 else images.shape[2]
        referenced = _crop_counts(idx_host, n_patches) if idx_host is not None else None
        counts = referenced
        if images.ndim == 3:
            if image_crop_counts is None:
                raise ValueError("Compact `images` require `image_crop_counts`")
            counts = [int(n) for n in image_crop_counts.tolist()]
            if referenced is not None and any(r > n for r, n in zip(referenced, counts)):
                raise ValueError(
                    "pooled_patches_idx refers to crops beyond image_crop_counts: "
                    f"{referenced} referenced, {counts} given"
                )
        # Keep only valid pooled rows (a row is padding iff *all* its patch indices are -1,
        # e.g. added by a batch collator to equalize ``n_pooled`` across examples). Selecting in
        # row-major order keeps each example's features aligned with its ``<im_patch>``
        # positions, so batches with a variable number of image tokens per example work. For
        # unpadded / B=1 inputs every row is valid and this is a no-op.
        if idx_host is not None and images.ndim == 3:
            assert counts is not None
            # The connector pools the valid rows only: the padding rows (most of a packed text
            # sequence's, whose indices are padded to the batch's longest) would cost a full
            # pooling forward and backward each.
            rows = _compact_pooled_rows(idx_host, counts, n_patches)
            n_rows = rows.shape[0]
            if n_rows == 0:
                # One fully padded row keeps the connector, and its parameters, in the step.
                rows = rows.new_full((1, rows.shape[1]), -1)
            image_features = self._encode_images(
                images,
                pooled_patches_idx,
                counts,
                compact_pooled_rows=rows.to(device, non_blocking=True),
            )[:n_rows]
        else:
            image_features = self._encode_images(images, pooled_patches_idx, counts)
            if idx_host is not None:
                valid = (idx_host >= 0).any(dim=-1).reshape(-1).nonzero().squeeze(1)
                image_features = image_features.reshape(-1, image_features.shape[-1]).index_select(
                    0, valid.to(device)
                )
            else:
                image_features = image_features[(pooled_patches_idx >= 0).any(dim=-1)]
        self._record_input_diagnostic("connector output RMS", image_features)

        # ViT may run extra crop microbatches when ``n_crops`` differs across DP ranks;
        # sync before the LM forward so all-gather collectives stay aligned. Balanced encoding
        # needs no barrier: its exchanges already keep the ranks together.
        if self.sync_vit_crops and is_distributed() and self._active_crop_balance_group() is None:
            barrier()
        return image_features  # (total_valid, d)

    def embed_and_splice(
        self,
        input_ids: torch.Tensor,
        image_features: Optional[torch.Tensor] = None,
        *,
        input_ids_host: Optional[torch.Tensor] = None,
        tie_image_features: bool = False,
    ) -> torch.Tensor:
        """Embed ``input_ids`` and splice projected ``image_features`` at ``<im_patch>`` tokens.

        Applies ``lm.embed_scale`` and ``lm.embedding_norm`` after splicing when
        :attr:`MultimodalLMConfig.splice_before_embedding_norm` is ``True``, or before splicing
        when ``False`` (default).
        """
        assert (
            self.lm.embeddings is not None
        ), "MultimodalLM requires the LM to have an embedding table"
        device = input_ids.device
        emb = self.lm.embeddings

        def _full(weight: torch.Tensor) -> torch.Tensor:
            return weight.full_tensor() if isinstance(weight, DTensor) else weight

        def _apply_scale_and_norm(x: torch.Tensor) -> torch.Tensor:
            if self.lm.embed_scale is not None:
                x = x * self.lm.embed_scale
            if self.lm.embedding_norm is not None:
                x = self.lm.embedding_norm(x)
            return x

        if isinstance(emb, SplitVocabEmbedding):
            # Image-special token IDs live in the *extra* block, so the lookup spans both.
            emb_weight = torch.cat([_full(emb.weight), _full(emb.extra_weight)], dim=0)
        else:
            emb_weight = _full(emb.weight)
        h = F.embedding(input_ids, emb_weight, padding_idx=emb.padding_idx)
        if not self.cfg.splice_before_embedding_norm:
            h = _apply_scale_and_norm(h)

        if image_features is not None:
            if tie_image_features:
                # Keep vision/connector collectives in lockstep on all-text microbatches.
                h = h + 0.0 * image_features.sum().to(h.dtype)
            image_features = image_features.to(device)
            ids = input_ids_host if input_ids_host is not None else input_ids
            positions = (ids.view(-1) == self.cfg.image_patch_token_id).nonzero().squeeze(1)
            n_patches_in_seq = positions.numel()
            n_features = image_features.shape[0]
            if n_patches_in_seq != n_features:
                raise ValueError(
                    f"Number of <im_patch> tokens in input_ids ({n_patches_in_seq}) does not "
                    f"match the number of projected image features ({n_features}). The data "
                    f"preprocessor must insert exactly one <im_patch> per pooled feature."
                )
            if n_features > 0:
                d = h.shape[-1]
                h = h.contiguous()
                flat = h.view(-1, d)
                flat.index_add_(
                    0, positions.to(device), image_features.reshape(-1, d).to(flat.dtype)
                )

        if self.cfg.splice_before_embedding_norm:
            h = _apply_scale_and_norm(h)
        return h

    def _lm_structure(self) -> Tuple[List[nn.Module], List[str], List[int]]:
        """Cache static LM attention modules, unsupported branch mixers, and KDA conv sizes."""
        if self._lm_structure_cache is None:
            from olmo_core.nn.attention import Attention
            from olmo_core.nn.attention.base import SequenceMixer
            from olmo_core.nn.attention.kda import KimiDeltaAttention

            attn_modules: List[nn.Module] = []
            unsupported: set[str] = set()
            conv_sizes: set[int] = set()
            for m in self.lm.modules():
                if isinstance(m, Attention):
                    attn_modules.append(m)
                elif isinstance(m, SequenceMixer):
                    if isinstance(m, KimiDeltaAttention):
                        conv_sizes.add(m.conv_size)
                    else:
                        unsupported.add(type(m).__name__)
            self._lm_structure_cache = (attn_modules, sorted(unsupported), sorted(conv_sizes))
        return self._lm_structure_cache

    def _build_document_branch_plan(
        self,
        subsegment_ids: torch.Tensor,
        example_ids: Optional[torch.Tensor],
        device: torch.device,
    ):
        """Validate recurrent mixers and build a KDA + EMO branch plan when sibling branches exist."""
        _, unsupported, conv_sizes = self._lm_structure()
        if unsupported:
            if has_sibling_branches(subsegment_ids, example_ids):
                raise ValueError(
                    "Sibling-branch packing in document mode is only supported for "
                    f"KimiDeltaAttention recurrent mixers, not {unsupported}"
                )
            return None
        conv_tail_len = (conv_sizes[0] - 1) if len(conv_sizes) == 1 else 0
        plan_result = build_kda_branch_plan(
            subsegment_ids, example_ids, conv_tail_len=conv_tail_len, device=device
        )
        if plan_result is not None and len(conv_sizes) > 1:
            raise ValueError(
                "Prefix-shared sibling branching requires uniform KDA conv_size across "
                f"layers, got {conv_sizes}"
            )
        return plan_result

    def _resolve_attention_plan(
        self,
        *,
        device: torch.device,
        document_mode: bool,
        has_branches: bool,
        token_type_ids: Optional[torch.Tensor],
    ) -> Tuple[bool, bool, bool, bool]:
        """Validate attention backends and determine FlexAttention / dense-mask dispatch flags."""
        from olmo_core.nn.attention import NormalizedAttention
        from olmo_core.nn.attention.backend import (
            FlexAttentionBackend,
            TorchAttentionBackend,
        )

        attn_modules, _, _ = self._lm_structure()
        backends = [m.backend for m in attn_modules if getattr(m, "backend", None) is not None]
        has_normalized_attn = any(isinstance(m, NormalizedAttention) for m in attn_modules)

        # Pure-attention Flex models always use FlexAttention; hybrid document-mode models
        # dual-dispatch attention blocks only when image spans or sibling branches require a mask.
        use_flex_attn = not document_mode and any(
            isinstance(b, FlexAttentionBackend) for b in backends
        )
        if use_flex_attn and has_normalized_attn:
            raise OLMoConfigurationError(
                "NormalizedAttention does not support FlexAttention block masks; "
                "use the 'torch' attention backend for multimodal masking."
            )
        if any(isinstance(b, FlexAttentionBackend) and b.window_size != (-1, -1) for b in backends):
            raise OLMoConfigurationError(
                "MultimodalLM builds one shared FlexAttention block mask without a sliding "
                "window, so LMs with sliding-window flex layers are not supported yet (those "
                "layers would silently attend over the full context)."
            )
        if use_flex_attn and not all(isinstance(b, FlexAttentionBackend) for b in backends):
            raise OLMoConfigurationError(
                "MultimodalLM does not support mixing FlexAttention with other attention "
                "backends across blocks: the flex block mask and the dense or/and masks are "
                "mutually exclusive, so the non-flex blocks would silently lose packed-example "
                "isolation and bidirectional image attention."
            )

        hybrid_bidir_image = False
        hybrid_needs_mask = False
        hybrid_use_dense = False
        has_image_tokens = (
            self.cfg.bidirectional_image_attention
            and token_type_ids is not None
            and bool((token_type_ids != 0).any())
        )
        if document_mode and attn_modules and (has_branches or has_image_tokens):
            shared_compat = all(
                b.window_size == (-1, -1) and not b.dropout_p and not b.cp_enabled for b in backends
            ) and all(
                getattr(m, "sinks", None) is None and getattr(m, "kv_cache_manager", None) is None
                for m in attn_modules
            )
            can_flex = not has_normalized_attn and shared_compat
            can_dense = shared_compat and all(
                isinstance(b, TorchAttentionBackend) for b in backends
            )
            if can_flex:
                # CPU FlexAttention does not support backward; fall back to dense SDPA on CPU.
                hybrid_use_dense = device.type == "cpu" and can_dense
            elif has_normalized_attn and can_dense:
                # NormalizedAttention rejects FlexAttention BlockMasks but supports dense or/and masks.
                hybrid_use_dense = True
            else:
                reason = (
                    "Sibling-branch packing" if has_branches else "Bidirectional image attention"
                )
                raise ValueError(
                    f"{reason} with hybrid attention layers requires attention blocks "
                    "without normalized attention (unless using the 'torch' backend), "
                    "sliding windows, dropout, sinks, KV caching, or context parallelism"
                )
            hybrid_needs_mask = True
            hybrid_bidir_image = has_image_tokens
        return use_flex_attn, hybrid_needs_mask, hybrid_use_dense, hybrid_bidir_image

    @staticmethod
    def _build_dense_masks(
        *,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        image_span_ids: Optional[torch.Tensor],
        subsegment_ids: Optional[torch.Tensor],
        example_ids: Optional[torch.Tensor],
        fallback_all_ones: bool,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Build dense ``(B, 1, S, S)`` ``or_mask`` and ``and_mask`` for Torch SDPA."""
        or_mask: Optional[torch.Tensor] = None
        and_mask: Optional[torch.Tensor] = None
        if image_span_ids is not None:
            or_mask = (
                (image_span_ids[:, :, None] > 0)
                & (image_span_ids[:, :, None] == image_span_ids[:, None, :])
            ).unsqueeze(1)

        seg_rule: Optional[torch.Tensor] = None
        if subsegment_ids is not None:
            seg = subsegment_ids.to(device)
            seg_rule = seg[:, :, None] <= seg[:, None, :]
        if example_ids is not None:
            eid = example_ids.to(device)
            same_example = eid[:, :, None] == eid[:, None, :]
            combined = same_example & seg_rule if seg_rule is not None else same_example
            and_mask = combined.unsqueeze(1)
        elif seg_rule is not None:
            and_mask = seg_rule.unsqueeze(1)
        elif fallback_all_ones:
            and_mask = torch.ones(batch_size, 1, seq_len, seq_len, dtype=torch.bool, device=device)
        return or_mask, and_mask

    def _resolve_emo_kwargs(
        self,
        *,
        document_mode: bool,
        device: torch.device,
        subsegment_ids: Optional[torch.Tensor],
        example_ids: Optional[torch.Tensor],
        branch_emo_seg: Optional[torch.Tensor],
        branch_emo_prefix_end: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        if not self._has_emo_routers():
            return {}
        if branch_emo_seg is not None:
            assert branch_emo_prefix_end is not None
            return {
                "emo_segment_ids": branch_emo_seg,
                "emo_branch_prefix_end": branch_emo_prefix_end,
            }
        if not document_mode and subsegment_ids is not None:
            pure_attn_emo = build_emo_branch_metadata(subsegment_ids, example_ids, device=device)
            if pure_attn_emo is not None:
                return {
                    "emo_segment_ids": pure_attn_emo[0],
                    "emo_branch_prefix_end": pure_attn_emo[1],
                }
        if example_ids is not None:
            # Align EMO pools with attention documents rather than EOS alone.
            return {"emo_segment_ids": segment_ids_from_example_ids(example_ids.to(device))}
        return {}

    def forward(
        self,
        input_ids: torch.Tensor,
        images: Optional[torch.Tensor] = None,
        pooled_patches_idx: Optional[torch.Tensor] = None,
        encoded_image_features: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        subsegment_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        example_ids: Optional[torch.Tensor] = None,
        image_crop_counts: Optional[torch.Tensor] = None,
        document_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[torch.Tensor, LMOutputWithLoss]:
        """
        Run the vision-language forward pass.

        :param input_ids: Token IDs, shape ``(B, seq_len)``. Positions equal to
            :attr:`cfg.image_patch_token_id` receive projected image features via ``+=``.
        :param images: Pre-patchified image patches, shape
            ``(B, n_crops, n_patches, patch_dim)``, or compact
            ``(total_crops, n_patches, patch_dim)`` with ``image_crop_counts``. Pass ``None``
            for text-only batches.
        :param pooled_patches_idx: Per-group patch indices, shape
            ``(B, n_pooled, pool_size)``. Required when ``images`` is not ``None``.
        :param image_crop_counts: ``(B,)`` crops per example, required with compact ``images``
            (see :meth:`encode_images`).
        :param encoded_image_features: Optional output of :meth:`encode_images`, reused across
            autoregressive forwards; mutually exclusive with ``images``.
        :param labels: Target token IDs, shape ``(B, seq_len)``.
        :param token_type_ids: Optional ``(B, seq_len)`` tensor marking image tokens (non-zero)
            vs. text tokens (zero). Contiguous image spans attend bidirectionally within
            themselves while text stays causal (supported with dense Torch SDPA, FlexAttention,
            and hybrid attention blocks).
        :param subsegment_ids: Optional ``(B, seq_len)`` int tensor marking subsegments for
            packed multi-annotation data: a shared prefix (``ATTEND_ALL``) branching into
            mutually isolated response branches. Requires ``position_ids``; supported with dense
            Torch SDPA, FlexAttention, and hybrid KDA+Attention blocks.
        :param position_ids: Optional ``(B, seq_len)`` int tensor of explicit RoPE positions.
            Required with ``subsegment_ids``.
        :param document_ids: Optional ``(B, seq_len)`` per-token document IDs when a packed
            example holds several documents sharing one image's crops.
        :returns: Logits or loss (same as
            :meth:`~olmo_core.nn.transformer.Transformer.forward`).
        """
        if subsegment_ids is not None and position_ids is None:
            raise ValueError("`position_ids` is required when `subsegment_ids` is provided")
        if document_ids is not None:
            example_ids = document_ids

        response_logits_only = kwargs.pop("response_logits_only", False)
        loss_masks = kwargs.pop("loss_masks", None)
        response_mask: Optional[torch.Tensor] = None
        if response_logits_only:
            if loss_masks is None:
                raise ValueError("`loss_masks` is required when `response_logits_only=True`")
            response_mask = loss_masks > 0

        drop_mask: Optional[torch.Tensor] = None
        if self.training and self._masked_residual_dropout > 0.0:
            if loss_masks is None:
                raise ValueError(
                    "`loss_masks` is required when the LM uses `masked_dropout` "
                    "(response_residual_dropout)"
                )
            drop_mask = loss_masks > 0

        device = self.lm.device
        input_ids_host = input_ids if input_ids.device.type == "cpu" else None
        input_ids = input_ids.to(device)
        if drop_mask is not None:
            drop_mask = drop_mask.to(device)
        if labels is not None:
            labels = labels.to(device)

        document_mode = self.uses_document_boundaries()
        has_branches = False
        branch_emo_seg: Optional[torch.Tensor] = None
        branch_emo_prefix_end: Optional[torch.Tensor] = None
        if document_mode:
            branch_result = (
                self._build_document_branch_plan(subsegment_ids, example_ids, device)
                if subsegment_ids is not None
                else None
            )
            if branch_result is not None:
                kda_branch_plan, branch_emo_seg, branch_emo_prefix_end = branch_result
                has_branches = True
                kwargs["kda_branch_plan"] = kda_branch_plan
            else:
                subsegment_ids = None
                position_ids = None
                doc_lens, max_doc_lens = document_lengths_from_example_ids(
                    example_ids if example_ids is not None else torch.zeros_like(input_ids)
                )
                kwargs["doc_lens"] = doc_lens
                kwargs["max_doc_lens"] = max_doc_lens
        elif self.has_recurrent_mixers():
            subsegment_ids = position_ids = example_ids = token_type_ids = None

        (
            use_flex_attn,
            hybrid_needs_mask,
            hybrid_use_dense,
            hybrid_bidir_image,
        ) = self._resolve_attention_plan(
            device=device,
            document_mode=document_mode,
            has_branches=has_branches,
            token_type_ids=token_type_ids,
        )

        image_span_ids: Optional[torch.Tensor] = None
        if (
            self.cfg.bidirectional_image_attention
            and token_type_ids is not None
            and (not document_mode or hybrid_bidir_image)
        ):
            eid_dev = example_ids.to(device) if example_ids is not None else None
            sub_dev = subsegment_ids.to(device) if subsegment_ids is not None else None
            img_start_id = self.cfg.low_res_im_start_token_id
            if img_start_id is None:
                if self.cfg.image_patch_token_id == IM_PATCH_ID:
                    img_start_id = 151940
                elif self.cfg.image_patch_token_id == 100280:
                    img_start_id = 100282
            image_span_ids = image_span_ids_from_token_types(
                token_type_ids.to(device),
                eid_dev,
                sub_dev,
                input_ids=input_ids,
                image_start_token_id=img_start_id,
            )

        flex_mask_kwargs: Optional[dict] = None
        if use_flex_attn or (hybrid_needs_mask and not hybrid_use_dense):
            B, S = input_ids.shape
            flex_mask_kwargs = dict(
                B=B,
                S=S,
                device=device,
                image_span_id=image_span_ids,
                subsegment_ids=subsegment_ids.to(device) if subsegment_ids is not None else None,
                example_id=example_ids.to(device) if example_ids is not None else None,
            )

        if images is not None and encoded_image_features is not None:
            raise ValueError("Pass either `images` or `encoded_image_features`, not both")

        image_features = encoded_image_features
        if images is not None:
            if pooled_patches_idx is None:
                raise ValueError("`pooled_patches_idx` is required when `images` is provided")
            image_features = self.encode_images(images, pooled_patches_idx, image_crop_counts)

        h = self.embed_and_splice(
            input_ids,
            image_features,
            input_ids_host=input_ids_host,
            tie_image_features=images is not None,
        )

        if self._collect_input_diagnostics:
            is_image_patch = (
                input_ids.view(-1) == self.cfg.image_patch_token_id
                if image_features is not None
                else None
            )
            valid_tokens = torch.ones_like(input_ids, dtype=torch.bool)
            if token_type_ids is not None:
                valid_tokens = valid_tokens & (token_type_ids.to(device) == 0)
            elif is_image_patch is not None:
                valid_tokens = (valid_tokens.view(-1) & ~is_image_patch).view_as(input_ids)
            self._record_input_diagnostic("text embedding RMS", h[valid_tokens])
            if is_image_patch is not None:
                self._record_input_diagnostic(
                    "spliced image embedding RMS", h.reshape(-1, h.shape[-1])[is_image_patch]
                )

        # Build flex BlockMask after vision so the mask is not resident during ViT.
        flex_attn_block_mask = None
        if flex_mask_kwargs is not None:
            from olmo_core.nn.attention.backend import FlexAttentionBackend

            flex_attn_block_mask = FlexAttentionBackend.build_block_mask_from_vectors(
                **flex_mask_kwargs
            )

        or_mask: Optional[torch.Tensor] = None
        and_mask: Optional[torch.Tensor] = None
        if (not use_flex_attn and not document_mode) or hybrid_use_dense:
            or_mask, and_mask = self._build_dense_masks(
                batch_size=input_ids.shape[0],
                seq_len=input_ids.shape[1],
                device=device,
                image_span_ids=image_span_ids,
                subsegment_ids=subsegment_ids,
                example_ids=example_ids,
                fallback_all_ones=hybrid_use_dense,
            )

        if position_ids is not None:
            position_ids = position_ids.to(device)

        kwargs.update(
            self._resolve_emo_kwargs(
                document_mode=document_mode,
                device=device,
                subsegment_ids=subsegment_ids,
                example_ids=example_ids,
                branch_emo_seg=branch_emo_seg,
                branch_emo_prefix_end=branch_emo_prefix_end,
            )
        )

        return self.lm(
            input_ids,
            input_embeddings=h,
            labels=labels,
            or_mask=or_mask,
            and_mask=and_mask,
            flex_attn_block_mask=flex_attn_block_mask,
            position_ids=position_ids,
            image_span_ids=image_span_ids,
            response_logits_only=response_logits_only,
            response_mask=response_mask,
            drop_mask=drop_mask,
            **kwargs,
        )


def _compact_pooled_rows(
    pooled_patches_idx: torch.Tensor, counts: List[int], n_patches: int
) -> torch.Tensor:
    """
    The valid pooled rows of ``pooled_patches_idx`` (any index ``>= 0``) in row-major order, with
    each example's indices offset to address the features of all the batch's crops in example
    order, as compact images hold them; ``-1`` stays ``-1``.

    :param pooled_patches_idx: ``(B, n_pooled, pool_size)``, indexing each example's own crops.
    :param counts: Crops per example.
    :param n_patches: Patches per crop.
    :returns: ``(n_valid_rows, pool_size)``.
    """
    example, row = (pooled_patches_idx >= 0).any(dim=-1).nonzero(as_tuple=True)
    offsets = torch.tensor([0, *counts[:-1]], dtype=torch.long).cumsum(0) * n_patches
    rows = pooled_patches_idx[example, row].long()
    return torch.where(rows >= 0, rows + offsets[example, None], -1)


def _crop_counts(pooled_patches_idx: torch.Tensor, n_patches: int) -> List[int]:
    """
    Crops per example: one past the highest crop any pool group refers to, ``0`` for an example
    whose indices are all ``-1``. Crop ``c`` owns patch indices ``[c * n_patches, (c + 1) * n_patches)``.
    """
    max_idx = pooled_patches_idx.reshape(pooled_patches_idx.shape[0], -1).amax(dim=1)
    return torch.where(max_idx >= 0, max_idx // n_patches + 1, torch.zeros_like(max_idx)).tolist()


def image_span_ids_from_token_types(
    token_type_ids: torch.Tensor,
    example_ids: Optional[torch.Tensor] = None,
    subsegment_ids: Optional[torch.Tensor] = None,
    *,
    input_ids: Optional[torch.Tensor] = None,
    image_start_token_id: Optional[int] = None,
) -> torch.Tensor:
    """Number each contiguous non-zero image-token span ``1, 2, ...`` per row; text gets ``0``.

    Isolates bidirectional image attention within each image block (e.g. each page of a multi-page
    PDF, each packed example, or each sibling branch) while keeping global+local crops of the same
    image in one span. When ``input_ids`` and ``image_start_token_id`` (``<low_res_im_start>``)
    are supplied, back-to-back images with no intervening text also start distinct spans, matching
    ``olmo-eval`` inference.
    """
    is_img = token_type_ids != 0
    starts = is_img.clone()
    if is_img.shape[1] > 1:
        same_run = is_img[:, 1:] & is_img[:, :-1]
        if example_ids is not None:
            same_run = same_run & (example_ids[:, 1:] == example_ids[:, :-1])
        if subsegment_ids is not None:
            same_run = same_run & (subsegment_ids[:, 1:] == subsegment_ids[:, :-1])
        starts[:, 1:] = is_img[:, 1:] & (~same_run)
    if input_ids is not None and image_start_token_id is not None:
        starts = starts | (is_img & (input_ids == image_start_token_id))
    span_ids = starts.to(torch.long).cumsum(dim=1)
    return torch.where(is_img, span_ids, torch.zeros_like(span_ids))


def segment_ids_from_example_ids(example_ids: torch.Tensor) -> torch.Tensor:
    """
    Number each run of equal packed-example ids in a row ``0, 1, 2, ...``.

    This is the document numbering :func:`document_lengths_from_example_ids` isolates, in the
    nondecreasing form EMO routing takes; a trailing padding run (``-1``) is one more document.

    :param example_ids: Integer tensor of shape ``(B, seq_len)``.

    :returns: A ``long`` tensor of the same shape.
    """
    starts = torch.zeros_like(example_ids, dtype=torch.long)
    starts[:, 1:] = (example_ids[:, 1:] != example_ids[:, :-1]).to(torch.long)
    return starts.cumsum(dim=1)


def document_lengths_from_example_ids(example_ids: torch.Tensor) -> Tuple[torch.Tensor, List[int]]:
    """
    Turn per-token packed-example ids into per-row document lengths.

    Every run of equal ids in a row is one document, including a trailing padding run
    (``-1``), so the lengths of a row sum to the sequence length and each padded position is
    isolated from every example. Ids are read on the CPU: the result feeds kernel launch
    arguments (``max_doc_lens``) that must be Python integers.

    :param example_ids: Integer tensor of shape ``(B, seq_len)``.

    :returns: ``doc_lens`` of shape ``(B, max_docs)`` (``int32``, zero-padded) as consumed by
        :func:`~olmo_core.data.utils.get_cumulative_document_lengths`, and the longest document
        of each row.

    :raises ValueError: If an id occurs in two separate runs of a row, which is how
        sibling-branch packing interleaves examples; such batches need attention masks.
    """
    if example_ids.dim() != 2:
        raise ValueError(f"example_ids must be (B, seq_len), got shape {tuple(example_ids.shape)}")
    rows = example_ids.detach().cpu().to(torch.long)
    lengths: List[List[int]] = []
    for row in rows:
        if row.numel() == 0:
            lengths.append([])
            continue
        change = torch.ones(row.numel(), dtype=torch.bool)
        change[1:] = row[1:] != row[:-1]
        starts = torch.nonzero(change, as_tuple=False).flatten()
        ends = torch.cat([starts[1:], torch.tensor([row.numel()])])
        if len(starts) != len(torch.unique(row)):
            raise ValueError(
                "example_ids must be contiguous per example (one document each); interleaved "
                "ids indicate sibling-branch packing, which needs attention masks"
            )
        lengths.append((ends - starts).tolist())
    max_docs = max((len(row) for row in lengths), default=0)
    doc_lens = torch.zeros(len(lengths), max_docs, dtype=torch.int32)
    for index, row in enumerate(lengths):
        if row:
            doc_lens[index, : len(row)] = torch.tensor(row, dtype=torch.int32)
    return doc_lens, [max(row) if row else 0 for row in lengths]


class MultimodalOLMoDDPModel(MultimodalLM):
    """
    A :class:`MultimodalLM` whose language model is an
    :class:`~olmo_core.nn.ddp.model.OLMoDDPModel`, trainable by
    :class:`~olmo_core.train.train_module.transformer.multimodal_train_module.MultimodalOLMoDDPTrainModule`.

    The OLMoDDP train module owns data/expert parallelism and its fused optimizer, and only
    talks to the language model through a small runtime surface. This adapter keeps the
    multimodal model compositional and forwards that surface to the LM, wrapping the *whole*
    model (vision encoder, connector and LM) in the LM's multi-group DDP. Pipeline, tensor and
    context parallelism are deliberately not exposed: multimodal masks and image embeddings need
    the full sequence on each rank.

    Given ``labels`` and ``loss_masks``, the forward computes the multimodal objective itself: a
    float-weighted, response-only cross entropy normalized by the global loss weight, plus the
    LM's z-loss over the same positions. Given ``labels`` alone (a text-only batch) it defers to
    the language model's plain per-token loss, and without labels it returns logits like the
    parent.

    ``router_token_mask`` is forwarded to the language model's routed MoE/EMo routers so that
    packed padding tokens are excluded from router load-balancing loss, z-loss, expert load
    metrics, and EMo document expert pools (matching the train module's valid-token divisor).
    """

    _olmo_ddp_compatible = True

    def __init__(self, cfg: MultimodalLMConfig, init_device: str = "cpu"):
        super().__init__(cfg, init_device=init_device)
        from olmo_core.nn.ddp import OLMoDDPModel

        if not isinstance(self.lm, OLMoDDPModel):
            raise TypeError(
                f"{type(self).__name__} requires an OLMoDDPModel language model, "
                f"got {type(self.lm).__name__}"
            )
        if self.lm.lm_head is None:
            raise OLMoConfigurationError(f"{type(self).__name__} requires an LM head")
        # The weighted loss scores the LM head's hidden states a chunk at a time (see
        # ``loss_chunk_size``), so the head must be able to hand them over unprojected.
        self._lm_head_forward = self.lm.lm_head.forward
        self._lm_head_hidden_states_only = False
        self._response_positions: Optional[torch.Tensor] = None
        self.lm.lm_head.forward = self._lm_head_forward_or_hidden_states  # type: ignore[method-assign]

    def _lm_head_forward_or_hidden_states(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        The LM head's own forward or, inside :meth:`_lm_head_hidden_states`, its normed and
        response-selected hidden states ``(N_response, d_model)`` instead of their logits.
        """
        if not self._lm_head_hidden_states_only:
            return self._lm_head_forward(x, **kwargs)
        if kwargs.get("labels") is not None:
            raise ValueError("The LM head computes no loss while handing over hidden states")
        head = self.lm.lm_head
        assert head is not None
        h = head.norm(x) if head.norm is not None else x
        if self._response_positions is not None and kwargs.get("response_logits_only", False):
            if kwargs.get("logits_to_keep", 0) != 0:
                raise ValueError("response_logits_only and logits_to_keep are mutually exclusive")
            # The same rows, in the same row-major order, that the boolean mask would select,
            # but through host-computed positions: no device-to-host sync here or in the backward.
            return h.reshape(-1, h.shape[-1]).index_select(0, self._response_positions)
        h, _ = _select_hidden_for_logits(
            h,
            None,
            logits_to_keep=kwargs.get("logits_to_keep", 0),
            response_logits_only=kwargs.get("response_logits_only", False),
            response_mask=kwargs.get("response_mask"),
            ignore_index=kwargs.get("ignore_index", -100),
        )
        return h

    @contextlib.contextmanager
    def _lm_head_hidden_states(
        self, response_positions: Optional[torch.Tensor] = None
    ) -> Iterator[None]:
        """
        Have the LM head return hidden states instead of logits within the block, selecting the
        response rows by ``response_positions`` (flat row-major indices) when given.
        """
        self._lm_head_hidden_states_only = True
        self._response_positions = response_positions
        try:
            yield
        finally:
            self._lm_head_hidden_states_only = False
            self._response_positions = None

    def encode_images(
        self,
        images: torch.Tensor,
        pooled_patches_idx: torch.Tensor,
        image_crop_counts: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Encode images with the pixels cast to the vision tower's parameter dtype.

        The OLMoDDP train module casts the whole wrapped model (vision encoder, connector and
        LM) to its training dtype, while the collator delivers float32 pixels, so the cast is
        required here; it is a no-op when the tower already runs in the pixels' dtype.
        """
        vision_dtype = next(self.vision.parameters()).dtype
        return super().encode_images(
            images.to(dtype=vision_dtype), pooled_patches_idx, image_crop_counts
        )

    @property
    def _olmo_lm(self):
        from olmo_core.nn.ddp import OLMoDDPModel

        return cast(OLMoDDPModel, self.lm)

    # -- runtime surface the OLMoDDP train module reads ---------------------------------------

    @property
    def tbo(self) -> bool:
        """Whether the language model uses two-batch overlap."""
        return self._olmo_lm.tbo

    @property
    def recompute_all_blocks_by_chunk(self) -> bool:
        """Whether activation recomputation groups LM blocks into chunks."""
        return self._olmo_lm.recompute_all_blocks_by_chunk

    @property
    def recompute_each_block(self) -> bool:
        """Whether each LM block is independently recomputed during backward."""
        return self._olmo_lm.recompute_each_block

    @property
    def has_grad_accum_fp32_buffer(self) -> bool:
        """Whether the language model accumulates gradients in FP32 buffers."""
        return self._olmo_lm.has_grad_accum_fp32_buffer

    @property
    def device(self) -> torch.device:
        """The language model's device."""
        return self._olmo_lm.device

    def train(self, mode: bool = True):
        """Set training mode while keeping a fully frozen vision encoder in evaluation mode."""
        super().train(mode)
        if mode and not any(p.requires_grad for p in self.vision.parameters()):
            self.vision.eval()
        return self

    def purge_cuda_events(self) -> None:
        """Release language-model CUDA event handles before copying or partitioning it."""
        self._olmo_lm.purge_cuda_events()

    def install_cuda_events(self) -> None:
        """Install language-model CUDA event handles for distributed execution."""
        self._olmo_lm.install_cuda_events()

    def count_non_rowwise_ep_no_sync_blocks(self) -> int:
        """Count no-sync expert-parallel blocks that do not use rowwise dispatch."""
        return self._olmo_lm.count_non_rowwise_ep_no_sync_blocks()

    def count_ep_no_sync_blocks(self) -> int:
        """Count language-model blocks using no-sync expert parallelism."""
        return self._olmo_lm.count_ep_no_sync_blocks()

    def iter_ep_no_sync_symm_tensor_infos(self) -> Iterator[Any]:
        """Yield symmetric-buffer metadata from no-sync expert-parallel blocks."""
        yield from self._olmo_lm.iter_ep_no_sync_symm_tensor_infos()

    def apply_fp8(self, *args, **kwargs) -> None:
        """Configure FP8 computation in the language model."""
        self._olmo_lm.apply_fp8(*args, **kwargs)

    def apply_cp(self, *args, **kwargs) -> None:
        """Reject context parallelism, which is unsupported for multimodal batches."""
        raise NotImplementedError("Context parallelism is not supported for multimodal OLMoDDP")

    def apply_pp(self, *args, **kwargs) -> None:
        """Reject pipeline parallelism, which is unsupported for multimodal batches."""
        raise NotImplementedError("Pipeline parallelism is not supported for multimodal OLMoDDP")

    def apply_ep(self, *args, **kwargs):
        """Apply expert parallelism to the language model."""
        return self._olmo_lm.apply_ep(*args, **kwargs)

    def apply_activation_checkpointing(self, *args, **kwargs) -> None:
        """Configure activation checkpointing in the language model."""
        self._olmo_lm.apply_activation_checkpointing(*args, **kwargs)

    def apply_compile(self) -> None:
        """Compile the language-model blocks."""
        self._olmo_lm.apply_compile()

    def apply_dp(self, *args, **kwargs):
        """Wrap the complete multimodal model (not just the LM) in data parallelism."""
        return self._olmo_lm.apply_dp(*args, root_module=self, **kwargs)

    @torch.no_grad()
    def init_weights(self, *args, device: Optional[torch.device] = None, **kwargs):
        """Initialize LM parameters and materialize the vision encoder and connector."""
        device = device or self._olmo_lm.device
        generator = self._olmo_lm.init_weights(*args, device=device, **kwargs)
        for module in (self.vision, self.connector):
            module.to_empty(device=device)
            module.reset_parameters()
        return generator

    def prewarm_deepep_v2_runtimes(self, *args, **kwargs) -> None:
        """Initialize DeepEP runtimes used by the language model."""
        self._olmo_lm.prewarm_deepep_v2_runtimes(*args, **kwargs)

    def prewarm_ep_no_sync_symm_buffers(self, *args, **kwargs) -> None:
        """Prewarm the language model's expert-parallel symmetric buffers."""
        self._olmo_lm.prewarm_ep_no_sync_symm_buffers(*args, **kwargs)

    def refresh_rowwise_fp8_cache(self) -> None:
        """Rebuild language-model FP8 caches from current parameter values."""
        self._olmo_lm.refresh_rowwise_fp8_cache()

    def named_fp8_weight_stores(self) -> Iterator[Tuple[str, object]]:
        """Yield FP8 weight stores with multimodal-model parameter names."""
        for name, weight in self._olmo_lm.named_fp8_weight_stores():
            yield f"lm.{name}", weight

    def named_mxfp8_expert_weights(self) -> Iterator[Tuple[str, object]]:
        """Yield FP8 weight stores using the expert-weight compatibility interface."""
        yield from self.named_fp8_weight_stores()

    def zero_grad(self, *args, **kwargs) -> None:
        """Clear gradients of every component through the language model's buffers."""
        self._olmo_lm.zero_grad(*args, **kwargs)
        for module in (self.vision, self.connector):
            for param in module.parameters():
                param.grad = None

    def post_batch(self, dry_run: bool = False) -> None:
        """Run language-model cleanup after an optimizer batch."""
        self._olmo_lm.post_batch(dry_run=dry_run)

    def post_optim_step(self) -> None:
        """Update language-model state after the optimizer step."""
        self._olmo_lm.post_optim_step()

    def compute_auxiliary_metrics(self, reset: bool = True) -> Dict[str, Tuple[torch.Tensor, Any]]:
        """Return accumulated language-model auxiliary metrics and their reduction types."""
        return self._olmo_lm.compute_auxiliary_metrics(reset=reset)

    def reset_auxiliary_metrics(self) -> None:
        """Clear accumulated language-model auxiliary metrics."""
        self._olmo_lm.reset_auxiliary_metrics()

    # -- forward ------------------------------------------------------------------------------

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor,
        *,
        labels: Optional[torch.Tensor] = None,
        loss_masks: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
        loss_reduction: Literal["mean", "sum", "none"] = "mean",
        z_loss_multiplier: Optional[float] = None,
        loss_div_factor: Optional[Union[torch.Tensor, float]] = None,
        loss_weight_div_factor: Optional[Union[torch.Tensor, float]] = None,
        return_logits: Optional[bool] = None,
        response_logits_only: bool = False,
        router_token_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[torch.Tensor, LMOutputWithLoss]:
        """
        Run the vision-language forward pass.

        Without ``labels`` this returns logits exactly like :meth:`MultimodalLM.forward`. With
        ``labels`` it computes the multimodal training objective from response-position logits:

        .. code-block:: python

            ce = sum_i loss_masks_i * CE(logits_i, labels_i) / loss_weight_div_factor

        so that, after DDP gradient averaging, the objective is normalized by the global loss
        weight (the train module supplies ``loss_weight_div_factor`` as the global weight sum
        divided by the DP world size, matching the LM-only convention for ``loss_div_factor``).
        The z-loss uses the same weights. Router auxiliary losses keep their own divisor
        (``router_loss_div_factor``, forwarded to the LM).

        :param loss_masks: Float per-token loss weights, shape ``(B, seq_len)``, aligned with
            ``labels``. Required with ``labels``; ``0`` marks unsupervised positions.
        :param loss_div_factor: The LM-only divisor (label count). Accepted for interface
            compatibility and used only when ``loss_weight_div_factor`` is not given.
        :param loss_weight_div_factor: Divisor for the weighted CE and z-loss.
        :param response_logits_only: Compute logits only where ``loss_masks > 0``. Always on
            when ``labels`` are given; opt-in otherwise.
        :param router_token_mask: Optional boolean mask of shape ``(B, seq_len)`` marking valid
            (non-padding) tokens, forwarded to the language model's routed MoE/EMo routers so
            pack-padding tokens do not affect auxiliary losses, expert load metrics, or EMo pools.
        """
        if router_token_mask is not None:
            kwargs["router_token_mask"] = router_token_mask
        # The response positions are found on the host copy of the weights when there is one
        # (the trainer hands them over on the host), so the selections below never wait on
        # the device.
        masks_host = (
            loss_masks if loss_masks is not None and loss_masks.device.type == "cpu" else None
        )
        if loss_masks is not None:
            loss_masks = loss_masks.to(device=self.lm.device, dtype=torch.float32)
        if labels is None:
            return super().forward(
                input_ids,
                loss_masks=loss_masks,
                response_logits_only=response_logits_only,
                **kwargs,
            )
        if loss_masks is None:
            # A text-only batch (e.g. a downstream evaluator's): the language model computes
            # the plain per-token cross entropy with the LM-only divisor and reduction.
            return super().forward(
                input_ids,
                labels=labels,
                ignore_index=ignore_index,
                loss_reduction=loss_reduction,
                z_loss_multiplier=z_loss_multiplier,
                loss_div_factor=loss_div_factor,
                return_logits=return_logits,
                response_logits_only=response_logits_only,
                **kwargs,
            )
        if loss_reduction != "sum":
            raise ValueError(
                f"{type(self).__name__} computes a weighted sum loss; got "
                f"loss_reduction={loss_reduction!r}"
            )
        # Skip ignore_index positions from LM-head scoring when logits are not requested.
        filter_ignored = not return_logits
        labels_host = labels if labels.device.type == "cpu" else None
        labels = labels.to(self.lm.device)
        active_masks = (
            loss_masks.masked_fill(labels == ignore_index, 0.0) if filter_ignored else loss_masks
        )
        positions: Optional[torch.Tensor] = None
        if masks_host is not None and (not filter_ignored or labels_host is not None):
            active_host = masks_host.reshape(-1) > 0
            if filter_ignored and labels_host is not None:
                active_host = active_host & (labels_host.reshape(-1) != ignore_index)
            positions = active_host.nonzero().squeeze(1).to(self.lm.device)
            flat_labels = labels.reshape(-1).index_select(0, positions)
            flat_weights = loss_masks.reshape(-1).index_select(0, positions)
        else:
            response_mask = active_masks > 0
            flat_labels = labels.reshape(-1)[response_mask.reshape(-1)]
            flat_weights = loss_masks.reshape(-1)[response_mask.reshape(-1)]
        logits: Optional[torch.Tensor] = None
        if return_logits or self.cfg.loss_chunk_size <= 0:
            # Response logits are ``(N_response, vocab)`` in row-major mask order.
            logits = super().forward(
                input_ids, loss_masks=active_masks, response_logits_only=True, **kwargs
            )
            assert isinstance(logits, torch.Tensor)
            ce_loss, z_loss = weighted_cross_entropy_loss(
                logits,
                flat_labels,
                flat_weights,
                ignore_index=ignore_index,
                compute_z_loss=z_loss_multiplier is not None,
                z_loss_multiplier=z_loss_multiplier or 0.0,
            )
        else:
            # The response hidden states ``(N_response, d_model)`` in the same order, scored a
            # chunk at a time so the micro-batch's logits never exist at once.
            with self._lm_head_hidden_states(positions):
                hidden = super().forward(
                    input_ids, loss_masks=active_masks, response_logits_only=True, **kwargs
                )
            assert isinstance(hidden, torch.Tensor) and self.lm.lm_head is not None
            ce_loss, z_loss = chunked_weighted_cross_entropy_loss(
                self.lm.lm_head.w_out,
                hidden,
                flat_labels,
                flat_weights,
                ignore_index=ignore_index,
                compute_z_loss=z_loss_multiplier is not None,
                z_loss_multiplier=z_loss_multiplier or 0.0,
                chunk_size=self.cfg.loss_chunk_size,
                compile=self.cfg.compile_loss,
            )
        div_factor = (
            loss_weight_div_factor if loss_weight_div_factor is not None else loss_div_factor
        )
        if div_factor is not None:
            div_factor = move_to_device(div_factor, ce_loss.device)
            ce_loss = ce_loss / div_factor
            if z_loss is not None:
                z_loss = z_loss / div_factor
        loss = ce_loss if z_loss is None else ce_loss + z_loss
        return LMOutputWithLoss(
            logits=logits if return_logits else None, loss=loss, ce_loss=ce_loss, z_loss=z_loss
        )
