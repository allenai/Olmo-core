import logging
from dataclasses import dataclass
from typing import Literal, Tuple

import torch
from packaging.version import parse as parse_version
from torch.distributed.device_mesh import DeviceMesh

from olmo_core.distributed.parallel import (
    MeshDimName,
    get_dp_model_mesh,
    get_dp_replicate_mesh,
    get_dp_shard_mesh,
    get_tp_mesh,
    get_world_mesh,
)
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.transformer import Transformer

from .config import MatrixAwareOptimConfig, OptimConfig, OptimGroupOverride
from .muon import MuonAdjustLRStrategy

log = logging.getLogger(__name__)


def _import_dion():
    """Import and return Dion from dion, raising a helpful error if not installed."""
    try:
        from dion import Dion  # type: ignore
    except ImportError as e:
        raise ImportError(
            "The 'dion' package is required for the Dion optimizer. "
            "Install it with: pip install git+https://github.com/microsoft/dion.git"
        ) from e
    return Dion


def _import_dion3():
    """Import and return Dion3 (NorDion2) from dion, raising a helpful error if not installed."""
    try:
        import dion  # type: ignore
    except ImportError as e:
        raise ImportError(
            "The 'dion' package is required for the Dion3 optimizer. "
            "Install it with: pip install git+https://github.com/microsoft/dion.git"
        ) from e
    dion3_cls = getattr(dion, "Dion3", getattr(dion, "NorDion2", None))
    if dion3_cls is None:
        raise ImportError(
            "The installed 'dion' package does not expose Dion3 or NorDion2. "
            "Upgrade it with: pip install --upgrade git+https://github.com/microsoft/dion.git"
        )
    return dion3_cls


@OptimConfig.register("dion")
@dataclass
class DionConfig(MatrixAwareOptimConfig):
    """
    Configuration class for building a :class:`Dion` optimizer.

    Dion is a Muon-like optimizer that is designed to be scalable for DP-replicated, DP-sharded,
    and TP-sharded models. See https://arxiv.org/abs/2504.05295 for more details.

    Dion supports FSDP, HSDP, and TP parallelism strategies. Flattened mesh dimensions (eg. "dp_ep"
    and "dp_cp") can be supported but are currently not implemented.
    """

    lr: float = 0.01
    """
    Base learning rate. For Dion, this will be scaled based on the matrix dimensions. For AdamW,
    this is the actual learning rate and no additional scaling is done.
    """

    mu: float = 0.95
    """Momentum for Dion"""

    betas: Tuple[float, float] = (0.9, 0.95)
    """Betas for AdamW"""

    weight_decay: float = 0.1
    """Weight decay for non-embedding parameters"""

    rank_fraction: float = 1.0
    """Rank fraction for Dion. Set to 1.0 for full-rank optimization."""

    rank_multiple_of: int = 1
    """
    Round up the low-rank dimension to a multiple of this number.
    This may be useful to ensure even sharding.
    """

    @classmethod
    def optimizer(cls) -> type:
        return _import_dion()

    def default_group_overrides(self, model: torch.nn.Module) -> list[OptimGroupOverride]:
        """
        Apply Dion's parameter grouping rules.
        """
        assert isinstance(model, Transformer)
        params = self.categorize_parameters(model)

        # Matrix parameters are optimized with Dion.
        matrix_override = OptimGroupOverride(params=params["matrix"], opts=dict(algorithm="dion"))

        # Vector, embedding, and lm_head parameters are optimized with AdamW.
        # Note: the 1 / sqrt(model_dim) scaling from the Dion paper (App. D.2 / Fig. 14) is
        # Lion-specific and does not apply when using AdamW.
        embed_override = OptimGroupOverride(
            params=params["embed"], opts=dict(algorithm="adamw", weight_decay=0.0)
        )
        vector_override = OptimGroupOverride(params=params["vector"], opts=dict(algorithm="adamw"))
        lm_head_override = OptimGroupOverride(
            params=params["lm_head"], opts=dict(algorithm="adamw")
        )

        return [matrix_override, vector_override, embed_override, lm_head_override]

    def build_parallelism_config(self) -> dict[str, DeviceMesh | None]:
        """
        Prepare device meshes for Dion optimizer based on the parallelism configuration.

        Supports:
        - Single-device: All meshes are None
        - FSDP: outer_shard_mesh = DP mesh, replicate_mesh = None
        - HSDP: replicate_mesh = DP replicate mesh, outer_shard_mesh = DP shard mesh
        - TP: inner_shard_mesh = TP mesh (can be combined with FSDP or HSDP)

        :returns: Dictionary with 'replicate_mesh', 'outer_shard_mesh', and 'inner_shard_mesh' keys.
        """
        world_mesh = get_world_mesh()
        meshes: dict[str, DeviceMesh | None] = {
            "replicate_mesh": None,  # mesh for replicated data parallelism.
            "outer_shard_mesh": None,  # parameter sharding mesh, replicated during orthogonalization
            "inner_shard_mesh": None,  # parameter sharding mesh, remains sharded during orthogonalization
        }
        if world_mesh is None:
            return meshes

        dim_names = world_mesh.mesh_dim_names
        if dim_names is None:
            raise RuntimeError("world mesh has no dimension names")

        # Check for HSDP (has both dp_replicate and dp_shard)
        has_dp_replicate = MeshDimName.dp_replicate in dim_names
        has_dp_shard = MeshDimName.dp_shard in dim_names

        if has_dp_replicate and has_dp_shard:
            # HSDP configuration.
            # TODO(dion torch-2.13): remove once dion is torch-2.13-clean upstream. Dion + HSDP is
            # broken on torch >= 2.13: the replica-only path feeds a CPU tensor into a Triton kernel,
            # and the sharded path can hang on an ALLREDUCE until the NCCL watchdog aborts. Fail fast
            # with a clear message instead of erroring or hanging deep in the optimizer step.
            if parse_version(torch.__version__) >= parse_version("2.13"):
                raise RuntimeError(
                    "Dion with HSDP is not supported on torch >= 2.13 (upstream dion bug: a "
                    "CPU-tensor Triton error in the replica-only path and a flaky ALLREDUCE hang in "
                    "the sharded path). Use a torch < 2.13 image for Dion+HSDP runs, or switch the "
                    "data-parallel strategy (FSDP or DDP)."
                )
            meshes["replicate_mesh"] = get_dp_replicate_mesh(world_mesh)
            meshes["outer_shard_mesh"] = get_dp_shard_mesh(world_mesh)
        elif MeshDimName.dp in dim_names or any(d.startswith("dp") for d in dim_names):
            # FSDP configuration
            log.warning("Cannot determine if model is FSDP or DDP, assuming FSDP.")
            meshes["outer_shard_mesh"] = get_dp_model_mesh(world_mesh)
        if MeshDimName.tp in dim_names:
            # TP configuration
            meshes["inner_shard_mesh"] = get_tp_mesh(world_mesh)

        log.info(f"Dion parallelism_config: {meshes}")
        return meshes

    def create_optimizer(self, model: torch.nn.Module, strict: bool = True, **kwargs):
        # When using Dion, we need to set the recompile limit to 16 to avoid triggering an error
        # due to too many recompile requests. Typically, on the second recompilation, torch attempts
        # to compile a dynamic version of the op, unless dynamic=False is marked. Too many different
        # shapes passed to a compiled op with dynamic=False will trigger this error. Since we have
        # grad matrices with many different shapes, we need to set the recompile limit higher than
        # the default of 8.
        # https://docs.pytorch.org/docs/stable/compile/programming_model.recompilation.html
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 16)

        parallelism_config = self.build_parallelism_config()
        optim = self.optimizer()(
            self.build_groups(model, strict=strict),
            replicate_mesh_grad_sync=False,  # HSDP / FSDP / DDP will handle gradient sync internally
            **parallelism_config,
            **kwargs,
        )
        return optim


@OptimConfig.register("dion3")
@OptimConfig.register("nordion2")
@dataclass
class Dion3Config(MatrixAwareOptimConfig):
    """
    Configuration class for building a :class:`Dion3` (``NorDion2``) optimizer.

    Dion3 combines Dion2's fractional submatrix selection and error feedback with NorMuon's
    neuron-wise adaptive normalization.

    Dion3 supports single-device, DDP, FSDP, and HSDP parallelism strategies. Tensor parallelism
    is not currently supported.
    """

    lr: float = 0.01
    """
    Base learning rate. For Dion3, this will be scaled based on the matrix dimensions according to
    :data:`adjust_lr`. For AdamW, this is the actual learning rate and no additional scaling is done.
    """

    fraction: float = 0.25
    """Fraction of submatrix to orthogonalize per update (must be in ``(0, 1]``)."""

    mu: float = 0.95
    """Momentum factor for Dion3."""

    muon_beta2: float = 0.95
    """Second beta parameter for Dion3's neuron-wise adaptive normalization."""

    betas: Tuple[float, float] = (0.9, 0.95)
    """Betas for AdamW."""

    weight_decay: float = 0.1
    """Weight decay for non-embedding parameters."""

    epsilon: float = 1e-8
    """Small constant to avoid division by zero."""

    adjust_lr: MuonAdjustLRStrategy | None = MuonAdjustLRStrategy.rms_norm
    """How to adjust the learning rate for Dion3 updates."""

    flatten: bool = False
    """Whether to flatten 3D+ tensors to 2D for Dion3 updates. Use this for convolutional layers."""

    use_triton: bool = False
    """Whether to use Triton kernels for orthogonalization."""

    use_polar_express: bool = True
    """Whether to use Polar Express orthogonalization instead of standard Newton-Schulz."""

    use_gram_newton_schulz: bool = False
    """Whether to use Gram Newton-Schulz for orthogonalization."""

    triton_post_ortho: bool = False
    """Whether to use Triton kernels for post-orthogonalization updates."""

    selection_scope: Literal["local", "global"] = "local"
    """
    Submatrix selection scope on FSDP2 row-sharded parameters: ``'local'`` (per-shard top-k,
    lower communication) or ``'global'`` (exact top-k on the assembled matrix).
    """

    def __post_init__(self, *args):
        del args
        if not 0.0 < self.fraction <= 1.0:
            raise OLMoConfigurationError(f"fraction must be in (0, 1], got {self.fraction}")
        if self.selection_scope not in ("local", "global"):
            raise OLMoConfigurationError(
                f"selection_scope must be 'local' or 'global', got {self.selection_scope!r}"
            )

    @classmethod
    def optimizer(cls) -> type:
        return _import_dion3()

    def default_group_overrides(self, model: torch.nn.Module) -> list[OptimGroupOverride]:
        """
        Apply Dion3 (NorDion2) parameter grouping rules.
        """
        assert isinstance(model, Transformer)
        params = self.categorize_parameters(model)

        # Matrix parameters are optimized with NorDion2 (Dion3's internal algorithm identifier).
        matrix_override = OptimGroupOverride(
            params=params["matrix"], opts=dict(algorithm="nordion2")
        )

        # Vector, embedding, and lm_head parameters are optimized with AdamW.
        embed_override = OptimGroupOverride(
            params=params["embed"], opts=dict(algorithm="adamw", weight_decay=0.0)
        )
        vector_override = OptimGroupOverride(params=params["vector"], opts=dict(algorithm="adamw"))
        lm_head_override = OptimGroupOverride(
            params=params["lm_head"], opts=dict(algorithm="adamw")
        )

        return [matrix_override, vector_override, embed_override, lm_head_override]

    def build_parallelism_config(self) -> dict[str, DeviceMesh | None]:
        """
        Prepare device mesh for Dion3 optimizer based on the parallelism configuration.

        Dion3 requires a single 1D DeviceMesh for distributed training:
        - Single-device: Returns None
        - FSDP / DDP: Returns the DP mesh
        - HSDP: Returns the DP shard mesh (the 1D sharded sub-mesh)

        :returns: Dictionary with ``'distributed_mesh'``.
        """
        world_mesh = get_world_mesh()
        if world_mesh is None:
            return {"distributed_mesh": None}

        dim_names = world_mesh.mesh_dim_names
        if dim_names is None:
            raise RuntimeError("world mesh has no dimension names")

        has_dp_replicate = MeshDimName.dp_replicate in dim_names
        has_dp_shard = MeshDimName.dp_shard in dim_names
        if MeshDimName.tp in dim_names and get_tp_mesh(world_mesh).size() > 1:
            raise NotImplementedError("Tensor parallelism is not supported for Dion3")

        parallelism_config: dict[str, DeviceMesh | None] = {}
        if has_dp_replicate and has_dp_shard:
            parallelism_config["distributed_mesh"] = get_dp_shard_mesh(world_mesh)
        elif MeshDimName.dp in dim_names or any(d.startswith("dp") for d in dim_names):
            parallelism_config["distributed_mesh"] = get_dp_model_mesh(world_mesh)

        log.info(f"Dion3 parallelism_config: {parallelism_config}")
        return parallelism_config

    def create_optimizer(self, model: torch.nn.Module, strict: bool = True, **kwargs):
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 16)

        parallelism_config = self.build_parallelism_config()
        optim = self.optimizer()(
            self.build_groups(model, strict=strict),
            **parallelism_config,
            **kwargs,
        )
        return optim
