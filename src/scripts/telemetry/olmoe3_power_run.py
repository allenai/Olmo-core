"""
OLMoE3 (OLMoDDP / fused MoE-v2) training runs instrumented with Schema 5 power & systems telemetry.

Supports battle-tested OLMoE3-dev model shapes on Holmes B300 (1–16+ nodes) with:

* Intra-node NVSHMEM Expert Parallelism (``rowwise_nvshmem``, EP=8)
* Optional inter-node Pipeline Parallelism (``custom_interleaved_1F1B``, PP=2/4, separate NCCL P2P)
* ``MultiGroupDistributedDataParallel`` + ``OLMoDDPOptimizer``
* Local Weka Dolma 3.5 14T data mix (instant startup, cached index)
* Schema 5 sidecar (50 Hz GPU power, 10 Hz HBM power/clocks/throttling, 2 Hz GPM, 20 Hz IB) +
  :class:`~timeline_callback.PowerTimelineCallback` (Tier 1 phase/PP/optim/ckpt markers + Tier 2
  PyTorch NCCL Flight Recorder collectives) + end-of-run ``ProfilerCallback`` kernel trace.

Presets via ``POWER_MOE_PRESET``:

* ``t002`` (default): 1.59B active @ 12.91B total (16L, d=2048, 64E top-4), EP=8, PP=1 (1 or 2+ nodes)
* ``t002-pp2``: 1.59B active @ 12.91B total (16L, d=2048, 64E top-4), EP=8, PP=2 (2 nodes, 4 stages)
* ``s001-pp2``: 4.29B active @ 40.86B total (32L, d=2560, 64E top-4), EP=8, PP=2 (2+ nodes, 4 stages)

Launch on Beaker::

    POWER_MOE_PRESET=t002-pp2 POWER_MOE_NUM_NODES=2 POWER_MOE_MAX_STEPS=80 \\
        python src/scripts/telemetry/olmoe3_power_run.py launch RUN_NAME ai2/holmes
"""

from __future__ import annotations

import json
import math
import os
import socket
import sys
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import List, Tuple

# Per-rank Triton cache and NVTX_DISABLE before importing olmo_core (mirrors OLMoE3-dev-*.py).
def _default_triton_cache_dir() -> None:
    if os.environ.get("TRITON_CACHE_DIR") or os.environ.get("OLMO_DISABLE_PER_RANK_TRITON_CACHE"):
        return
    local_rank = os.environ.get("LOCAL_RANK", "0")
    job_id = os.environ.get("BEAKER_EXPERIMENT_ID", "default")
    host = socket.gethostname().split(".")[0] or "host"
    cache_dir = Path("/tmp/olmo-triton-cache") / str(job_id) / host / f"local_rank_{local_rank}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = str(cache_dir)


_default_triton_cache_dir()
os.environ.setdefault("NVTX_DISABLE", "1")

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import torch  # noqa: E402
from timeline_callback import (  # noqa: E402
    PowerTimelineCallback,
    TuneStatsCallback,
    configure_launch_telemetry,
    telemetry_mode,
)

from olmo_core.config import DType  # noqa: E402
from olmo_core.data import (  # noqa: E402
    DataMixBase,
    InstanceFilterConfig,
    NumpyDataLoaderConfig,
    NumpyFSLDatasetConfig,
    TokenizerName,
)
from olmo_core.distributed.parallel import DataParallelType  # noqa: E402
from olmo_core.distributed.parallel.pipeline_parallel import (  # noqa: E402
    PipelineP2PBackend,
    PipelineScheduleType,
)
from olmo_core.internal.common import get_beaker_username  # noqa: E402
from olmo_core.internal.experiment import (  # noqa: E402
    CommonComponents,
    DataComponents,
    ExperimentConfig,
    build_config,
    main,
)
from olmo_core.launch.beaker import BeakerEnvVar, BeakerWekaBucket  # noqa: E402
from olmo_core.nn.attention import AttentionConfig, AttentionType, KimiDeltaAttentionConfig  # noqa: E402
from olmo_core.nn.attention.backend import AttentionBackendName  # noqa: E402
from olmo_core.nn.attention.recurrent import GatedDeltaNetConfig  # noqa: E402
from olmo_core.nn.ddp.block import OLMoDDPTransformerBlockConfig  # noqa: E402
from olmo_core.nn.layer_norm import LayerNormConfig, LayerNormType  # noqa: E402
from olmo_core.nn.lm_head import LMHeadConfig, LMLossImplementation  # noqa: E402
from olmo_core.nn.moe import (  # noqa: E402
    MoELoadBalancingLossGranularity,
    MoERouterGatingFunction,
)
from olmo_core.nn.moe.v2.ep_config import (  # noqa: E402
    ExpertParallelConfig,
    ExpertParallelPath,
    ExpertParallelSchedule,
)
from olmo_core.nn.moe.v2.fp8 import MoERowwiseFP8Config  # noqa: E402
from olmo_core.nn.moe.v2.qwen import build_qwen3_moe_config  # noqa: E402
from olmo_core.nn.moe.v2.routed_experts import RoutedExpertsConfig  # noqa: E402
from olmo_core.nn.moe.v2.router import MoERouterConfigV2  # noqa: E402
from olmo_core.nn.moe.v2.shared_experts import SharedExpertsConfig  # noqa: E402
from olmo_core.nn.rope import RoPEConfig, RoPEType  # noqa: E402
from olmo_core.nn.transformer import (  # noqa: E402
    OLMoDDPModelConfig,
    TransformerBlockType,
    TransformerType,
)
from olmo_core.optim import (  # noqa: E402
    ConstantWithWarmup,
    OLMoDDPOptimizerConfig,
    OptimGroupOverride,
)
from olmo_core.train import Duration, LoadStrategy, TrainerConfig  # noqa: E402
from olmo_core.train.callbacks import (  # noqa: E402
    CheckpointerCallback,
    ProfilerCallback,
    WandBCallback,
)
from olmo_core.train.checkpoint import CheckpointerConfig  # noqa: E402
from olmo_core.train.train_module import (  # noqa: E402
    OLMoDDPTrainModuleConfig,
    TransformerDataParallelConfig,
    TransformerExpertParallelConfig,
)
from olmo_core.train.train_module.transformer import (  # noqa: E402
    TransformerPipelineParallelConfig,
)

torch.set_float32_matmul_precision("high")

PRESET_ENV = "POWER_MOE_PRESET"
NUM_NODES_ENV = "POWER_MOE_NUM_NODES"
MAX_STEPS_ENV = "POWER_MOE_MAX_STEPS"
SAVE_INTERVAL_ENV = "POWER_MOE_SAVE_INTERVAL"
NO_CHECKPOINTS_ENV = "POWER_MOE_NO_CHECKPOINTS"
SAVE_ASYNC_ENV = "POWER_MOE_SAVE_ASYNC"
LOAD_PATH_ENV = "POWER_MOE_LOAD_PATH"
PROFILER_ENV = "POWER_MOE_PROFILER"
WANDB_ENV = "POWER_MOE_WANDB"
LOSS_IMPL_ENV = "POWER_MOE_LOSS_IMPL"
RANDOM_ROUTING_ENV = "POWER_MOE_RANDOM_ROUTING"
ATTN_BACKEND_ENV = "POWER_MOE_ATTN_BACKEND"
EP_PATH_ENV = "POWER_MOE_EP_PATH"
BEAKER_IMAGE_ENV = "POWER_MOE_BEAKER_IMAGE"
MICRO_BSZ_ENV = "POWER_MOE_MICRO_BSZ"
NUM_MB_ENV = "POWER_MOE_NUM_MB"
RECOMPUTE_ENV = "POWER_MOE_RECOMPUTE"
FP8_ENV = "POWER_MOE_FP8"
TUNE_MODE_ENV = "POWER_MOE_TUNE_MODE"
MIN_RUNTIME_ENV = "POWER_MOE_MIN_RUNTIME"
GLOBAL_BATCH_SEQS_ENV = "POWER_MOE_GLOBAL_BATCH_SEQS"

PRESETS = {
    "t002": dict(
        d_model=2048,
        d_attn=2048,
        n_layers=16,
        num_experts=64,
        top_k=4,
        moe_hidden=2048,
        shared_hidden=2048,
        dense_first_layer=True,
        ep_dim=8,
        pp_dim=1,
        split_points=None,
        micro_bsz=4,
        num_mb=8,
        default_nodes=1,
        lr=1.8e-4,
    ),
    "t002-pp2": dict(
        d_model=2048,
        d_attn=2048,
        n_layers=16,
        num_experts=64,
        top_k=4,
        moe_hidden=2048,
        shared_hidden=2048,
        dense_first_layer=True,
        ep_dim=8,
        pp_dim=2,
        split_points=[4, 8, 12],
        micro_bsz=4,
        num_mb=8,
        default_nodes=2,
        lr=1.8e-4,
    ),
    "s001": dict(
        d_model=2560,
        d_attn=3072,
        n_layers=32,
        num_experts=64,
        top_k=4,
        moe_hidden=2560,
        shared_hidden=2560,
        dense_first_layer=True,
        ep_dim=8,
        pp_dim=1,
        split_points=None,
        micro_bsz=2,
        num_mb=8,
        default_nodes=4,
        lr=1.8e-4,
    ),
    "s001-pp2": dict(
        d_model=2560,
        d_attn=3072,
        n_layers=32,
        num_experts=64,
        top_k=4,
        moe_hidden=2560,
        shared_hidden=2560,
        dense_first_layer=True,
        ep_dim=8,
        pp_dim=2,
        split_points=[8, 16, 24],
        micro_bsz=2,
        num_mb=8,
        default_nodes=4,
        lr=1.8e-4,
    ),
    "qwen3-30b-a3b": dict(
        d_model=2048,
        d_attn=4096,
        n_kv_heads=4,
        n_layers=48,
        num_experts=128,
        top_k=8,
        moe_hidden=768,
        shared_hidden=0,
        vocab_size=151_936,
        dense_first_layer=False,
        ep_dim=8,
        pp_dim=1,
        split_points=None,
        micro_bsz=2,
        num_mb=8,
        default_nodes=4,
        lr=1.8e-4,
    ),
    "qwen35-122b-a10b": dict(
        builder="qwen35_moe",
        vocab_size=248_320,
        d_model=3072,
        n_layers=48,
        num_attention_heads=32,
        num_key_value_heads=2,
        attention_head_dim=256,
        attention_rotary_dim=64,
        linear_num_key_heads=16,
        linear_num_value_heads=64,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=256,
        top_k=8,
        moe_hidden=1024,
        shared_hidden=1024,
        ep_dim=8,
        pp_dim=4,
        split_points=[6, 12, 18, 24, 30, 36, 42],
        micro_bsz=2,
        num_mb=16,
        default_nodes=8,
        lr=1.5e-4,
    ),
    "qwen35-397b-a17b": dict(
        builder="qwen35_moe",
        vocab_size=248_320,
        d_model=4096,
        n_layers=60,
        num_attention_heads=32,
        num_key_value_heads=2,
        attention_head_dim=256,
        attention_rotary_dim=64,
        linear_num_key_heads=16,
        linear_num_value_heads=64,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=512,
        top_k=10,
        moe_hidden=1024,
        shared_hidden=1024,
        ep_dim=16,
        pp_dim=4,
        split_points=[8, 15, 23, 30, 38, 45, 53],
        micro_bsz=1,
        num_mb=32,
        default_nodes=16,
        lr=1.2e-4,
    ),
    "qwen35-397b-pp8": dict(
        builder="qwen35_moe",
        vocab_size=248_320,
        d_model=4096,
        n_layers=60,
        num_attention_heads=32,
        num_key_value_heads=2,
        attention_head_dim=256,
        attention_rotary_dim=64,
        linear_num_key_heads=16,
        linear_num_value_heads=64,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=512,
        top_k=10,
        moe_hidden=1024,
        shared_hidden=1024,
        ep_dim=16,
        pp_dim=8,
        # Balanced interleaved PP=8 (16 virtual stages, 60 layers): 6 layers on Stage 0 (+248k embed)
        # and Stage 7 (+248k LM head), 8 layers on middle Stages 1-6 (avoids Stage-0 1F1B VRAM OOM).
        split_points=[3, 7, 11, 15, 19, 23, 27, 30, 33, 37, 41, 45, 49, 53, 57],
        micro_bsz=1,
        num_mb=64,
        default_nodes=16,
        lr=1.2e-4,
    ),
    "m002-hybrid-pp4": dict(
        d_model=3072,
        d_attn=4096,
        n_layers=39,
        num_experts=128,
        top_k=4,
        moe_hidden=3072,
        shared_hidden=3072,
        dense_first_layers=2,
        hybrid_gdn=True,
        ep_dim=8,
        pp_dim=4,
        split_points=[5, 10, 15, 20, 25, 30, 35],
        micro_bsz=2,
        num_mb=16,
        default_nodes=8,
        lr=1.8e-4,
    ),
    "m002-pp4": dict(
        d_model=3072,
        d_attn=4096,
        n_layers=39,
        num_experts=128,
        top_k=4,
        moe_hidden=3072,
        shared_hidden=3072,
        dense_first_layers=2,
        ep_dim=8,
        pp_dim=4,
        split_points=[5, 10, 15, 20, 25, 30, 35],
        micro_bsz=2,
        num_mb=16,
        default_nodes=8,
        lr=1.8e-4,
    ),
    "l001-pp4": dict(
        d_model=4096,
        d_attn=5120,
        n_layers=47,
        num_experts=128,
        top_k=4,
        moe_hidden=4096,
        shared_hidden=4096,
        dense_first_layers=2,
        ep_dim=8,
        pp_dim=4,
        split_points=[6, 12, 18, 24, 30, 36, 42],
        micro_bsz=1,
        num_mb=32,
        default_nodes=16,
        lr=1.2e-4,
    ),
    "l001-ep16-pp4": dict(
        d_model=4096,
        d_attn=5120,
        n_layers=47,
        num_experts=128,
        top_k=4,
        moe_hidden=4096,
        shared_hidden=4096,
        dense_first_layers=2,
        ep_dim=16,
        pp_dim=4,
        split_points=[6, 12, 18, 24, 30, 36, 42],
        micro_bsz=1,
        num_mb=32,
        default_nodes=16,
        lr=1.2e-4,
    ),
    "l001-ep16-pp2": dict(
        d_model=4096,
        d_attn=5120,
        n_layers=47,
        num_experts=128,
        top_k=4,
        moe_hidden=4096,
        shared_hidden=4096,
        dense_first_layers=2,
        ep_dim=16,
        pp_dim=2,
        split_points=[12, 24, 36],
        micro_bsz=1,
        num_mb=16,
        default_nodes=8,
        lr=1.2e-4,
    ),
    "u001-pp8": dict(
        d_model=6144,
        d_attn=8192,
        n_kv_heads=32,
        n_layers=63,
        num_experts=128,
        top_k=4,
        moe_hidden=8192,
        shared_hidden=8192,
        dense_first_layers=2,
        lb_loss_weight=0.005,
        ep_dim=8,
        pp_dim=8,
        split_points=[4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60],
        micro_bsz=1,
        num_mb=128,
        default_nodes=32,
        lr=2.5e-4,
    ),
}

PRESET_NAME = os.environ.get(PRESET_ENV, "t002").strip().lower()
if PRESET_NAME not in PRESETS:
    raise ValueError(f"Unknown {PRESET_ENV}={PRESET_NAME!r}; choices: {sorted(PRESETS)}")
CFG = PRESETS[PRESET_NAME]

TUNE_MODE = os.environ.get(TUNE_MODE_ENV, "0") == "1"
NUM_NODES = int(os.environ.get(NUM_NODES_ENV, str(CFG["default_nodes"])))
MAX_STEPS = int(os.environ.get(MAX_STEPS_ENV, "20" if TUNE_MODE else "80"))
SAVE_INTERVAL = int(os.environ.get(SAVE_INTERVAL_ENV, "40"))
NO_CHECKPOINTS = True if TUNE_MODE else (os.environ.get(NO_CHECKPOINTS_ENV, "0") == "1")
SAVE_ASYNC = os.environ.get(SAVE_ASYNC_ENV, "1") == "1"
LOAD_PATH = os.environ.get(LOAD_PATH_ENV) or None
PROFILER_ENABLED = False if TUNE_MODE else (os.environ.get(PROFILER_ENV, "1") != "0")
WANDB_ENABLED = False if TUNE_MODE else (os.environ.get(WANDB_ENV, "0") != "0")
LOSS_IMPL = os.environ.get(LOSS_IMPL_ENV, "default").strip().lower()
RANDOM_ROUTING = os.environ.get(RANDOM_ROUTING_ENV, "0") == "1"
ATTN_BACKEND = os.environ.get(ATTN_BACKEND_ENV, "flash_4").strip().lower()
EP_PATH = os.environ.get(EP_PATH_ENV, "rowwise_nvshmem").strip().lower()
MICRO_BSZ = int(os.environ.get(MICRO_BSZ_ENV, str(CFG["micro_bsz"])))
RECOMPUTE_MODE = os.environ.get(RECOMPUTE_ENV, "0").strip().lower()
RECOMPUTE_EACH_BLOCK = RECOMPUTE_MODE in ("1", "true", "full")
RECOMPUTE_ATTN_ONLY = RECOMPUTE_MODE == "attn"
RECOMPUTE_SELECTIVE = RECOMPUTE_MODE in ("selective", "inner", "2")
FP8_MODE = os.environ.get(FP8_ENV, "none").strip().lower()
MIN_RUNTIME = os.environ.get(MIN_RUNTIME_ENV, "30m" if TUNE_MODE else "2h")

SEQUENCE_LENGTH = 8192
DP_WORLD_SIZE = (NUM_NODES * 8) // CFG["pp_dim"]
if os.environ.get(GLOBAL_BATCH_SEQS_ENV):
    gb_seqs = int(os.environ[GLOBAL_BATCH_SEQS_ENV])
    if gb_seqs % (DP_WORLD_SIZE * MICRO_BSZ) != 0:
        raise ValueError(
            f"{GLOBAL_BATCH_SEQS_ENV}={gb_seqs} must be divisible by DP_WORLD_SIZE*MICRO_BSZ={DP_WORLD_SIZE * MICRO_BSZ}"
        )
    NUM_MB = gb_seqs // (DP_WORLD_SIZE * MICRO_BSZ)
else:
    NUM_MB = int(os.environ.get(NUM_MB_ENV, str(CFG["num_mb"])))
GLOBAL_BATCH_SIZE = DP_WORLD_SIZE * MICRO_BSZ * NUM_MB * SEQUENCE_LENGTH
USES_GDN = bool(CFG.get("builder") == "qwen35_moe" or CFG.get("hybrid_gdn"))

OUTPUT_ROOT = "/weka/oe-adapt-default/jacobm/olmo-energy-data"
CKPT_ROOT = os.environ.get("POWER_MOE_CKPT_ROOT", "/weka/oe-training-default/jacobm/olmo-energy-ckpts")
DATA_SEED = 928_543_231
DOLMA_3P5_ROOT = "/weka/dolma-3p5/ai2-llm"
BEAKER_IMAGE = os.environ.get(
    BEAKER_IMAGE_ENV, "akshitab/olmo-core-tch2130cu130-fa4-rma-2026-09-11"
)
WORKSPACE = "ai2/olmo3p5-training"


class Dolma3p5Mix(DataMixBase):
    dolma3p5_14t = "Dolma3p5-14t"

    def build(self, base_dir: str, tokenizer: str) -> Tuple[List[str], List[str]]:
        if tokenizer != TokenizerName.dolma2:
            raise ValueError(f"'{self}' is only materialized for the dolma2 tokenizer")
        base_dir = base_dir.rstrip("/") + "/"
        paths, labels = [], []
        with (Path(__file__).parent / f"{self.value}.txt").open() as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                label, path = line.split(",")
                paths.append(base_dir + path.replace("{TOKENIZER}", tokenizer))
                labels.append(label)
        return paths, labels


def build_model_config(common: CommonComponents) -> OLMoDDPModelConfig:
    ep_path_enum = ExpertParallelPath(EP_PATH)
    rowwise_nblocks = 256 if CFG["ep_dim"] <= 8 else 64
    ep_cfg = (
        ExpertParallelConfig(
            path=ep_path_enum,
            schedule=ExpertParallelSchedule.normal,
        )
        if ep_path_enum == ExpertParallelPath.sync_1d
        else ExpertParallelConfig(
            path=ep_path_enum,
            schedule=ExpertParallelSchedule.normal,
            share_combine_out=RECOMPUTE_EACH_BLOCK,
            share_dispatch_out=RECOMPUTE_EACH_BLOCK,
            shared_slots=1,
            rowwise_get_nblocks=rowwise_nblocks,
            rowwise_put_nblocks=rowwise_nblocks,
            rowwise_weighted_put_nblocks=min(rowwise_nblocks, 128),
            capacity_factor=1.1875,
        )
    )
    use_rowwise_fp8 = FP8_MODE in ("rowwise", "fp8", "1", "true")

    if CFG.get("builder") == "qwen35_moe":
        cfg = build_qwen3_moe_config(
            vocab_size=CFG["vocab_size"],
            d_model=CFG["d_model"],
            n_layers=CFG["n_layers"],
            num_attention_heads=CFG["num_attention_heads"],
            num_key_value_heads=CFG["num_key_value_heads"],
            attention_head_dim=CFG["attention_head_dim"],
            attention_rotary_dim=CFG["attention_rotary_dim"],
            linear_num_key_heads=CFG["linear_num_key_heads"],
            linear_num_value_heads=CFG["linear_num_value_heads"],
            linear_key_head_dim=CFG["linear_key_head_dim"],
            linear_value_head_dim=CFG["linear_value_head_dim"],
            num_experts=CFG["num_experts"],
            num_experts_per_tok=CFG["top_k"],
            moe_intermediate_size=CFG["moe_hidden"],
            shared_expert_intermediate_size=CFG["shared_hidden"],
            dtype=DType.float32,
            attention_backend=AttentionBackendName(ATTN_BACKEND),
            compile_friendly_recompute=RECOMPUTE_EACH_BLOCK,
            ep=ep_cfg,
        )
        blocks_to_patch = cfg.block.values() if isinstance(cfg.block, dict) else [cfg.block]
        if RECOMPUTE_SELECTIVE or RECOMPUTE_ATTN_ONLY:
            cfg.recompute_each_block = False
            for blk in blocks_to_patch:
                blk.checkpoint_attn = True
                blk.checkpoint_permute_moe_unpermute = RECOMPUTE_SELECTIVE
                blk.checkpoint_second_unpermute = RECOMPUTE_SELECTIVE
        cfg.lm_head.loss_implementation = LMLossImplementation(LOSS_IMPL)
        if use_rowwise_fp8:
            for blk in blocks_to_patch:
                blk.rowwise_fp8 = MoERowwiseFP8Config(enabled=True, fused_autograd_recompute_swiglu=False)
        return cfg

    d_model = CFG["d_model"]
    d_attn = CFG["d_attn"]
    head_dim = 128
    n_heads = d_attn // head_dim
    n_kv_heads = CFG.get("n_kv_heads", n_heads // 4)
    dtype = DType.float32
    layer_norm = LayerNormConfig(name=LayerNormType.rms, eps=1e-6, bias=False, dtype=dtype)
    dense_mlp = CFG["top_k"] * CFG["moe_hidden"] + CFG["shared_hidden"]

    attn_cfg = AttentionConfig(
        name=AttentionType.fused_v2,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        bias=False,
        rope=RoPEConfig(name=RoPEType.default, theta=500_000, scaling=None, full_precision=True),
        qk_norm=layer_norm,
        backend=AttentionBackendName(ATTN_BACKEND),
        use_head_qk_norm=True,
        dtype=dtype,
        mxfp8_qkv_projection=use_rowwise_fp8,
        mxfp8_out_projection=use_rowwise_fp8,
        mxfp8_save_qkv_for_backward=False,
        use_recompute_qkv_prep=False,
    )

    shared_experts_cfg = (
        SharedExpertsConfig(
            d_model=d_model,
            hidden_size=CFG["shared_hidden"],
            num_experts=1,
            bias=False,
            dtype=dtype,
        )
        if CFG["shared_hidden"] > 0
        else None
    )

    rowwise_fp8_cfg = MoERowwiseFP8Config(
        enabled=use_rowwise_fp8, fused_autograd_recompute_swiglu=False
    )

    moe_block = OLMoDDPTransformerBlockConfig(
        name=TransformerBlockType.moe_fused_v2,
        use_peri_norm=True,
        ep=ep_cfg,
        checkpoint_permute_moe_unpermute=RECOMPUTE_SELECTIVE,
        checkpoint_attn=RECOMPUTE_SELECTIVE or RECOMPUTE_ATTN_ONLY,
        checkpoint_second_unpermute=RECOMPUTE_SELECTIVE,
        rowwise_fp8=rowwise_fp8_cfg,
        sequence_mixer=attn_cfg,
        layer_norm=layer_norm,
        routed_experts=RoutedExpertsConfig(
            d_model=d_model,
            hidden_size=CFG["moe_hidden"],
            num_experts=CFG["num_experts"],
            bias=False,
            dtype=dtype,
        ),
        routed_experts_router=MoERouterConfigV2(
            d_model=d_model,
            num_experts=CFG["num_experts"],
            top_k=CFG["top_k"],
            gating_function=MoERouterGatingFunction.softmax,
            uniform_expert_assignment=False,
            random_expert_assignment=RANDOM_ROUTING,
            lb_loss_weight=CFG.get("lb_loss_weight", 0.01),
            z_loss_weight=2e-4,
            lb_loss_granularity=MoELoadBalancingLossGranularity.local_batch,
            dtype=dtype,
            normalize_expert_weights=1.0,
            restore_weight_scale=True,
            use_recompute_fp32_cast=False,
        ),
        shared_experts=shared_experts_cfg,
        shared_experts_router=None,
    )

    block_overrides = None
    n_dense_first = CFG.get("dense_first_layers", 1 if CFG.get("dense_first_layer", True) else 0)
    if n_dense_first > 0:
        dense_block = OLMoDDPTransformerBlockConfig(
            name=TransformerBlockType.moe_fused_v2,
            use_peri_norm=True,
            rowwise_fp8=MoERowwiseFP8Config(
                enabled=use_rowwise_fp8, fused_autograd_recompute_swiglu=False
            ),
            sequence_mixer=deepcopy(attn_cfg),
            routed_experts=None,
            routed_experts_router=None,
            shared_experts=SharedExpertsConfig(
                d_model=d_model,
                hidden_size=dense_mlp,
                num_experts=1,
                bias=False,
                dtype=dtype,
            ),
            shared_experts_router=None,
            layer_norm=layer_norm,
        )
        block_overrides = {i: deepcopy(dense_block) for i in range(n_dense_first)}

    if CFG.get("hybrid_gdn"):
        gdn_block = deepcopy(moe_block)
        # Use native OLMo3.5 hybrid MoE KimiDeltaAttention (KDA) — battle-tested on OLMoDDP.
        kda_heads = CFG.get("kda_heads", d_model // 128)
        gdn_block.sequence_mixer = KimiDeltaAttentionConfig(
            n_heads=kda_heads,
            n_v_heads=kda_heads,
            head_dim=128,
            expand_v=1.0,
            allow_neg_eigval=False,
            conv_size=4,
            conv_bias=False,
            norm_eps=1e-6,
            dtype=dtype,
        )
        block_cfg: object = {"gdn": gdn_block, "attn": moe_block}
        n_layers = CFG["n_layers"]
        if n_dense_first > 0 and block_overrides is not None:
            block_cfg["dense"] = block_overrides[0]
            block_overrides = None
            pat_tail = [["gdn", "gdn", "gdn", "attn"][i % 4] for i in range(n_layers - n_dense_first)]
            block_pattern = ["dense"] * n_dense_first + pat_tail
        else:
            block_pattern = ["gdn", "gdn", "gdn", "attn"]
    else:
        block_cfg = moe_block
        block_pattern = None

    cfg = OLMoDDPModelConfig(
        init_seed=2026,
        d_model=d_model,
        two_batch_overlap=False,
        recompute_each_block=RECOMPUTE_EACH_BLOCK,
        recompute_all_blocks_by_chunk=False,
        vocab_size=CFG.get("vocab_size", common.tokenizer.padded_vocab_size()),
        n_layers=CFG["n_layers"],
        embed_scale=math.sqrt(d_model),
        embedding_norm=layer_norm,
        block=block_cfg,
        block_pattern=block_pattern,
        block_overrides=block_overrides,
        lm_head=LMHeadConfig(
            layer_norm=layer_norm,
            bias=False,
            dtype=dtype,
            loss_implementation=LMLossImplementation(LOSS_IMPL),
        ),
        name=TransformerType.moe_fused_v2,
        init_std=0.01,
        dtype=dtype,
    )
    return cfg


def build_train_module_config(common: CommonComponents) -> OLMoDDPTrainModuleConfig:
    pp_cfg = (
        TransformerPipelineParallelConfig(
            degree=CFG["pp_dim"],
            schedule=PipelineScheduleType.custom_interleaved_1F1B,
            use_custom_stage_implementation=True,
            p2p_use_separate_group=True,
            p2p_backend=PipelineP2PBackend.nccl,
            split_points=CFG["split_points"],
        )
        if CFG["pp_dim"] > 1
        else None
    )
    return OLMoDDPTrainModuleConfig(
        rank_microbatch_size=MICRO_BSZ * common.max_sequence_length,
        max_sequence_length=common.max_sequence_length,
        optim=OLMoDDPOptimizerConfig(
            lr=CFG["lr"],
            weight_decay=0.1,
            betas=(0.9, 0.95),
            group_overrides=[
                OptimGroupOverride(
                    params=[
                        "*embeddings.weight",
                        "*embedding_norm.weight",
                        "*q_norm.weight",
                        "*k_norm.weight",
                        "*input_norm.weight",
                        "*lm_head.norm.weight",
                        "*attention_norm.weight",
                        "*feed_forward_norm.weight",
                        "*A_log",
                        "*dt_bias",
                        "*o_norm.weight",
                        "*conv1d.weight",
                    ],
                    opts=dict(weight_decay=0.0),
                )
            ],
            compile=True,
            dtype=DType.float32,
            sigma_factor=12,
            use_distributed=True,
            check_nan_inf_grad=False,
        ),
        compile_model=True,
        ac_config=None,
        dp_config=TransformerDataParallelConfig(
            name=DataParallelType.ddp,
            reduce_grads_in_fp32=True,
            accumulate_grads_in_fp32=True,
        ),
        ep_config=TransformerExpertParallelConfig(degree=CFG["ep_dim"]),
        pp_config=pp_cfg,
        float8_config=None,
        z_loss_multiplier=1e-4,
        max_grad_norm=1.0,
        scheduler=ConstantWithWarmup(warmup=2000),
    )


def build_data_components(common: CommonComponents) -> DataComponents:
    dataset_config = NumpyFSLDatasetConfig.from_data_mix(
        Dolma3p5Mix.dolma3p5_14t,
        tokenizer=common.tokenizer,
        mix_base_dir=DOLMA_3P5_ROOT,
        work_dir=common.work_dir,
        sequence_length=common.max_sequence_length,
        max_target_sequence_length=common.max_sequence_length,
        instance_filter_config=InstanceFilterConfig(
            repetition_max_period=13, repetition_min_period=1, repetition_max_count=32
        ),
    )
    data_loader_config = NumpyDataLoaderConfig(
        global_batch_size=common.global_batch_size, seed=DATA_SEED, num_workers=8
    )
    return DataComponents(dataset=dataset_config, data_loader=data_loader_config)


def build_trainer_config(common: CommonComponents) -> TrainerConfig:
    cancel_check_interval = 10
    run_dir = f"{OUTPUT_ROOT}/runs/{common.run_name}"
    ckpt_dir = f"{CKPT_ROOT}/{common.run_name}/checkpoints"
    trainer = (
        TrainerConfig(
            save_folder=ckpt_dir,
            work_dir=f"{run_dir}/work",
            save_overwrite=True,
            load_path=LOAD_PATH,
            load_strategy=LoadStrategy.always if LOAD_PATH else LoadStrategy.never,
            checkpointer=CheckpointerConfig(
                save_thread_count=3, load_thread_count=2, throttle_uploads=True
            ),
            metrics_collect_interval=10,
            cancel_check_interval=cancel_check_interval,
            max_duration=Duration.steps(MAX_STEPS),
        )
        .with_callback(
            "checkpointer",
            CheckpointerCallback(
                save_interval=SAVE_INTERVAL,
                ephemeral_save_interval=None,
                save_async=SAVE_ASYNC,
                pre_train_checkpoint=False,
                max_checkpoints=1,
                enabled=not NO_CHECKPOINTS,
            ),
        )
        .with_callback(
            "wandb",
            WandBCallback(
                name=common.run_name,
                group=f"olmoe3-{PRESET_NAME}-power-v5",
                entity="ai2-llm",
                project="olmo-energy-poc",
                enabled=WANDB_ENABLED,
                cancel_check_interval=cancel_check_interval,
            ),
        )
    )

    if PROFILER_ENABLED and MAX_STEPS >= 10:
        trainer = trainer.with_callback(
            "profiler",
            ProfilerCallback(
                skip_first=max(5, MAX_STEPS - 5),
                wait=1,
                warmup=1,
                active=2,
                with_stack=False,
                ranks=None,
            ),
        )

    if TUNE_MODE:
        trainer = trainer.with_callback(
            "tune_stats",
            TuneStatsCallback(
                warmup_steps=5,
                model_label=f"{PRESET_NAME}-mb{MICRO_BSZ}-nmb{NUM_MB}-recomp{RECOMPUTE_MODE}-{FP8_MODE}-{LOSS_IMPL}-{EP_PATH}",
            ),
        )
    elif telemetry_mode() != "off":
        model_family = (
            PRESET_NAME.replace("-", "_")
            if PRESET_NAME.startswith("qwen")
            else f"olmoe3_{PRESET_NAME}"
        )
        extra_meta = {
            "model_family": model_family,
            "num_nodes": NUM_NODES,
            "random_routing": RANDOM_ROUTING,
            "no_checkpoints": NO_CHECKPOINTS,
            "save_async": SAVE_ASYNC,
            "ep_path": EP_PATH,
            "attn_backend": ATTN_BACKEND,
            "recompute_each_block": RECOMPUTE_EACH_BLOCK,
            "recompute_mode": RECOMPUTE_MODE,
            "fp8_mode": FP8_MODE,
            "beaker_image": BEAKER_IMAGE,
        }
        trainer = trainer.with_callback(
            "power_timeline",
            PowerTimelineCallback(extra_metadata_json=json.dumps(extra_meta)),
        )
    return trainer


def finalize_config(config: ExperimentConfig):
    # Enrich PowerTimelineCallback metadata with exact model param counts from config.
    cb = config.trainer.callbacks.get("power_timeline")
    if isinstance(cb, PowerTimelineCallback):
        meta = json.loads(cb.extra_metadata_json or "{}")
        meta["total_params"] = config.model.num_params
        meta["active_params"] = config.model.num_active_params
        cb.extra_metadata_json = json.dumps(meta)
    tcb = config.trainer.callbacks.get("tune_stats")
    if isinstance(tcb, TuneStatsCallback):
        tcb.active_params = config.model.num_active_params

    telemetry_dir = f"{OUTPUT_ROOT}/runs/{config.run_name}/telemetry"
    if config.launch is None:
        return
    config.launch.priority = "urgent"
    config.launch.budget = "ai2/oe-other"
    config.launch.min_runtime = MIN_RUNTIME
    config.launch.launch_timeout = None
    config.launch.shared_memory = "64GiB"
    user = get_beaker_username()
    if user is not None:
        upper, lower = f"{user.upper()}_", f"{user.lower()}_"
        for secret in config.launch.env_secrets:
            if secret.secret.startswith(upper):
                secret.secret = lower + secret.secret[len(upper) :]
        for attr in ("aws_config_secret", "aws_credentials_secret"):
            name = getattr(config.launch, attr)
            if name is not None and name.startswith(upper):
                setattr(config.launch, attr, lower + name[len(upper) :])
    dolma = BeakerWekaBucket("dolma-3p5", "/weka/dolma-3p5")
    if dolma not in config.launch.weka_buckets:
        config.launch.weka_buckets.append(dolma)
    for name in ("oe-training-default", "oe-adapt-default"):
        bucket = BeakerWekaBucket(name, f"/weka/{name}")
        if bucket not in config.launch.weka_buckets:
            config.launch.weka_buckets.append(bucket)

    # Required olmo-ddp preset env + optional symm-mem extension build before launching power_sampler.
    env = {e.name: e for e in config.launch.env_vars}
    env_pairs = [
        ("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
        (PRESET_ENV, PRESET_NAME),
        (NUM_NODES_ENV, str(NUM_NODES)),
        (MAX_STEPS_ENV, str(MAX_STEPS)),
        (SAVE_INTERVAL_ENV, str(SAVE_INTERVAL)),
        (NO_CHECKPOINTS_ENV, "1" if NO_CHECKPOINTS else "0"),
        (SAVE_ASYNC_ENV, "1" if SAVE_ASYNC else "0"),
        (LOAD_PATH_ENV, LOAD_PATH or ""),
        (PROFILER_ENV, "1" if PROFILER_ENABLED else "0"),
        (WANDB_ENV, "1" if WANDB_ENABLED else "0"),
        (LOSS_IMPL_ENV, LOSS_IMPL),
        (RANDOM_ROUTING_ENV, "1" if RANDOM_ROUTING else "0"),
        (ATTN_BACKEND_ENV, ATTN_BACKEND),
        (EP_PATH_ENV, EP_PATH),
        (BEAKER_IMAGE_ENV, BEAKER_IMAGE),
        (MICRO_BSZ_ENV, str(MICRO_BSZ)),
        (NUM_MB_ENV, str(NUM_MB)),
        (RECOMPUTE_ENV, RECOMPUTE_MODE),
        (FP8_ENV, FP8_MODE),
        (TUNE_MODE_ENV, "1" if TUNE_MODE else "0"),
        (MIN_RUNTIME_ENV, MIN_RUNTIME),
    ]
    if os.environ.get(GLOBAL_BATCH_SEQS_ENV):
        env_pairs.append((GLOBAL_BATCH_SEQS_ENV, os.environ[GLOBAL_BATCH_SEQS_ENV]))
    if EP_PATH != "sync_1d":
        env_pairs.extend(
            [
                ("OLMO_SYMM_VDEV2D_AUTO_BUILD", "1"),
                ("OLMO_USE_OWN_SYMM_MEM", "1"),
            ]
        )
        if CFG["ep_dim"] <= 8:
            # EP<=8 rowwise_nvshmem only uses intra-node NVLink P2P; disabling ibrc avoids
            # nvshmemx_cumodule_init / ibv_modify_qp failures on nodes with degraded IB HCAs.
            env_pairs.append(("NVSHMEM_REMOTE_TRANSPORT", "none"))
    for k, v in env_pairs:
        env[k] = BeakerEnvVar(name=k, value=v)
    config.launch.env_vars = list(env.values())
    setup_parts = []
    if USES_GDN:
        setup_parts.append(
            '{ python -c "import fla" 2>/dev/null || pip install -q --no-deps "flash-linear-attention==0.5.2"; }'
        )
    if EP_PATH != "sync_1d":
        setup_parts.append(
            "{ python -m olmo_core.kernels.build_symm_mem_vdev2d_ext --inplace --backend cmake && "
            "python -c \"import glob, pathlib, shutil, olmo_core.kernels as k; "
            "d = pathlib.Path(k.__file__).parent; "
            "[shutil.copy2(f, d) for f in glob.glob('src/olmo_core/kernels/_symm_mem_vdev2d_ext_gpu*.so')]\"; }"
        )
    if setup_parts:
        config.launch.post_setup = " && ".join(setup_parts)
    if not TUNE_MODE:
        configure_launch_telemetry(config.launch, telemetry_dir)


if __name__ == "__main__":
    config_builder = partial(
        build_config,
        global_batch_size=GLOBAL_BATCH_SIZE,
        max_sequence_length=SEQUENCE_LENGTH,
        data_config_builder=build_data_components,
        model_config_builder=build_model_config,
        train_module_config_builder=build_train_module_config,
        trainer_config_builder=build_trainer_config,
        finalize_config=finalize_config,
        beaker_image=BEAKER_IMAGE,
        beaker_workspace=WORKSPACE,
        num_nodes=NUM_NODES,
        include_default_evals=False,
    )
    main(config_builder=config_builder)
