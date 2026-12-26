"""
Standalone Qwen3.5-MoE (OLMoDDP / fused MoE-v2) Schema 7 power & systems telemetry runner.

Supports:
1. Real HuggingFace safetensors -> OLMo-core streaming initialization via
   :class:`~qwen_moe_hf_loader.HFInitializedOLMoDDPTrainModuleConfig` (defaulting to
   ``Qwen/Qwen3.5-35B-A3B`` on Weka), OR 1-to-1 matched random initialization
   (``QWEN_MOE_HF_PATH=none``) to isolate pretrained vs random-init MoE routing & power dynamics.
2. Two production workloads via ``QWEN_MOE_WORKLOAD``:
   - ``pretrain`` (default): Continued pretraining on Qwen3.5-tokenized Dolma 3.5 8k shards
     (``seq_len=8192``, ``global_batch=4,194,304`` tokens/step across 4N Holmes = 32 B300 GPUs).
   - ``sft``: Document-packed Thinking SFT on ``dolci-think-clean-v2`` 32k packed windows
     (``seq_len=32768``, ``generate_doc_lengths=True`` for FlashAttention-4 + GatedDeltaNet
     ``cu_seqlens`` intra-document masking, ``label_mask`` masking loss strictly to assistant
     ``<think>...</think>`` + response tokens, ``MICRO_BSZ=1``, ``global_batch=1,048,576`` tokens/step).
3. Live Step-1 cross-entropy loss & router expert load-balance verification callback + automatic
   ephemeral checkpoint cleanup (0 bytes leaked after completion).
"""

from __future__ import annotations

import json
import logging
import os
import socket
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Dict

# Per-rank Triton cache and NVTX_DISABLE before importing olmo_core.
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
from qwen_moe_hf_loader import (  # noqa: E402
    HFInitializedOLMoDDPTrainModuleConfig,
    summarize_router_assignments,
)
from timeline_callback import (  # noqa: E402
    CLEANUP_CKPTS_ENV,
    PowerTimelineCallback,
    TuneStatsCallback,
    configure_launch_telemetry,
    telemetry_mode,
)

from olmo_core.config import DType  # noqa: E402
from olmo_core.data import (  # noqa: E402
    InstanceFilterConfig,
    NumpyDataLoaderConfig,
    NumpyDatasetDType,
    NumpyFSLDatasetConfig,
    TokenizerConfig,
)
from olmo_core.distributed.parallel import DataParallelType  # noqa: E402
from olmo_core.distributed.parallel.pipeline_parallel import (  # noqa: E402
    PipelineP2PBackend,
    PipelineScheduleType,
)
from olmo_core.distributed.utils import get_rank  # noqa: E402
from olmo_core.internal.common import get_beaker_username  # noqa: E402
from olmo_core.internal.experiment import (  # noqa: E402
    CommonComponents,
    DataComponents,
    ExperimentConfig,
    build_config,
    main,
)
from olmo_core.launch.beaker import BeakerEnvVar, BeakerWekaBucket  # noqa: E402
from olmo_core.nn.attention.backend import AttentionBackendName  # noqa: E402
from olmo_core.nn.lm_head import LMLossImplementation  # noqa: E402
from olmo_core.nn.moe.v2.ep_config import (  # noqa: E402
    ExpertParallelConfig,
    ExpertParallelPath,
    ExpertParallelSchedule,
)
from olmo_core.nn.moe.v2.fp8 import MoERowwiseFP8Config  # noqa: E402
from olmo_core.nn.moe.v2.qwen import build_qwen3_moe_config  # noqa: E402
from olmo_core.nn.transformer import OLMoDDPModelConfig  # noqa: E402
from olmo_core.optim import (  # noqa: E402
    ConstantWithWarmup,
    OLMoDDPOptimizerConfig,
    OptimGroupOverride,
)
from olmo_core.train import Duration, LoadStrategy, TrainerConfig  # noqa: E402
from olmo_core.train.callbacks import (  # noqa: E402
    Callback,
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
log = logging.getLogger(__name__)

PRESET_ENV = "QWEN_MOE_PRESET"
WORKLOAD_ENV = "QWEN_MOE_WORKLOAD"
HF_PATH_ENV = "QWEN_MOE_HF_PATH"
DATA_DIR_ENV = "QWEN_MOE_DATA_DIR"
SEQ_LEN_ENV = "QWEN_MOE_SEQ_LEN"
DOC_MASK_ENV = "QWEN_MOE_DOC_MASK"
NUM_NODES_ENV = "QWEN_MOE_NUM_NODES"
GPUS_PER_NODE_ENV = "QWEN_MOE_GPUS_PER_NODE"
EP_DIM_ENV = "QWEN_MOE_EP_DIM"
MAX_STEPS_ENV = "QWEN_MOE_MAX_STEPS"
SAVE_INTERVAL_ENV = "QWEN_MOE_SAVE_INTERVAL"
NO_CHECKPOINTS_ENV = "QWEN_MOE_NO_CHECKPOINTS"
SAVE_ASYNC_ENV = "QWEN_MOE_SAVE_ASYNC"
PROFILER_ENV = "QWEN_MOE_PROFILER"
WANDB_ENV = "QWEN_MOE_WANDB"
LOSS_IMPL_ENV = "QWEN_MOE_LOSS_IMPL"
ATTN_BACKEND_ENV = "QWEN_MOE_ATTN_BACKEND"
EP_PATH_ENV = "QWEN_MOE_EP_PATH"
BEAKER_IMAGE_ENV = "QWEN_MOE_BEAKER_IMAGE"
MICRO_BSZ_ENV = "QWEN_MOE_MICRO_BSZ"
NUM_MB_ENV = "QWEN_MOE_NUM_MB"
GLOBAL_BATCH_SEQS_ENV = "QWEN_MOE_GLOBAL_BATCH_SEQS"
RECOMPUTE_ENV = "QWEN_MOE_RECOMPUTE"
FP8_ENV = "QWEN_MOE_FP8"
COMPILE_ENV = "QWEN_MOE_COMPILE"
LR_ENV = "QWEN_MOE_LR"
WD_ENV = "QWEN_MOE_WD"
WARMUP_ENV = "QWEN_MOE_WARMUP"
TUNE_MODE_ENV = "QWEN_MOE_TUNE_MODE"
MIN_RUNTIME_ENV = "QWEN_MOE_MIN_RUNTIME"

DEFAULT_QWEN35_35B_HF_DIR = (
    "/weka/oe-training-default/donovanc/.cache/huggingface/hub/"
    "models--Qwen--Qwen3.5-35B-A3B/snapshots/59d61f3ce65a6d9863b86d2e96597125219dc754"
)
DEFAULT_PRETRAIN_DATA_DIR = (
    "/weka/oe-training-default/jacobm/olmo-energy-data/pretrain-data/qwen35_dolma3p5_8k"
)
DEFAULT_SFT_DATA_DIR = (
    "/weka/oe-training-default/jacobm/olmo-energy-data/sft-data/qwen35_think_packed32k"
)

PRESETS: Dict[str, Dict[str, Any]] = {
    "qwen35-35b-a3b": dict(
        vocab_size=248_320,
        d_model=2048,
        n_layers=40,
        num_attention_heads=16,
        num_key_value_heads=2,
        attention_head_dim=256,
        attention_rotary_dim=64,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=256,
        top_k=8,
        moe_hidden=512,
        shared_hidden=512,
        ep_dim=8,
        pp_dim=1,
        split_points=None,
        default_nodes=4,
        default_hf_path=DEFAULT_QWEN35_35B_HF_DIR,
    ),
    "qwen35-122b-a10b": dict(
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
        default_nodes=8,
        default_hf_path="",
    ),
}

PRESET_NAME = os.environ.get(PRESET_ENV, "qwen35-35b-a3b").strip().lower()
if PRESET_NAME not in PRESETS:
    raise ValueError(f"Unknown {PRESET_ENV}={PRESET_NAME!r}; choices: {sorted(PRESETS)}")
CFG = PRESETS[PRESET_NAME]

WORKLOAD = os.environ.get(WORKLOAD_ENV, "pretrain").strip().lower()
if WORKLOAD not in ("pretrain", "sft"):
    raise ValueError(f"Unsupported {WORKLOAD_ENV}={WORKLOAD!r}; expected pretrain|sft")

_raw_hf = os.environ.get(HF_PATH_ENV, CFG["default_hf_path"]).strip()
HF_PATH = "" if _raw_hf.lower() in ("", "0", "none", "null", "false", "random") else _raw_hf
PRETRAINED_INIT = bool(HF_PATH)

TUNE_MODE = os.environ.get(TUNE_MODE_ENV, "0") == "1"
NUM_NODES = int(os.environ.get(NUM_NODES_ENV, str(CFG["default_nodes"])))
GPUS_PER_NODE = int(os.environ.get(GPUS_PER_NODE_ENV, "8"))
EP_DIM = int(os.environ.get(EP_DIM_ENV, str(min(CFG["ep_dim"], GPUS_PER_NODE))))
SEQUENCE_LENGTH = int(
    os.environ.get(SEQ_LEN_ENV, "32768" if WORKLOAD == "sft" else "8192")
)
DOC_MASK = os.environ.get(DOC_MASK_ENV, "1" if WORKLOAD == "sft" else "0") == "1"
DATA_DIR = os.environ.get(
    DATA_DIR_ENV,
    DEFAULT_SFT_DATA_DIR if WORKLOAD == "sft" else DEFAULT_PRETRAIN_DATA_DIR,
).strip()

# GatedDeltaNet CausalConv1d + FLA chunk_gated_delta_rule require microbatch B == 1 when cu_seqlens is active!
DEFAULT_MICRO_BSZ = 1 if (WORKLOAD == "sft" or DOC_MASK or SEQUENCE_LENGTH >= 32768) else 2
MICRO_BSZ = int(os.environ.get(MICRO_BSZ_ENV, str(DEFAULT_MICRO_BSZ)))
if DOC_MASK and MICRO_BSZ != 1:
    raise ValueError(
        f"GatedDeltaNet intra-document masking (DOC_MASK=1) requires {MICRO_BSZ_ENV}=1, got {MICRO_BSZ}"
    )

DP_WORLD_SIZE = (NUM_NODES * GPUS_PER_NODE) // CFG["pp_dim"]
DEFAULT_GB_SEQS = 32 if WORKLOAD == "sft" else 512
if os.environ.get(GLOBAL_BATCH_SEQS_ENV):
    GLOBAL_BATCH_SEQS = int(os.environ[GLOBAL_BATCH_SEQS_ENV])
    if GLOBAL_BATCH_SEQS % (DP_WORLD_SIZE * MICRO_BSZ) != 0:
        raise ValueError(
            f"{GLOBAL_BATCH_SEQS_ENV}={GLOBAL_BATCH_SEQS} must be divisible by "
            f"DP_WORLD_SIZE*MICRO_BSZ={DP_WORLD_SIZE * MICRO_BSZ}"
        )
    NUM_MB = GLOBAL_BATCH_SEQS // (DP_WORLD_SIZE * MICRO_BSZ)
elif os.environ.get(NUM_MB_ENV):
    NUM_MB = int(os.environ[NUM_MB_ENV])
    GLOBAL_BATCH_SEQS = DP_WORLD_SIZE * MICRO_BSZ * NUM_MB
else:
    GLOBAL_BATCH_SEQS = max(DP_WORLD_SIZE * MICRO_BSZ, DEFAULT_GB_SEQS)
    NUM_MB = GLOBAL_BATCH_SEQS // (DP_WORLD_SIZE * MICRO_BSZ)

GLOBAL_BATCH_SIZE = DP_WORLD_SIZE * MICRO_BSZ * NUM_MB * SEQUENCE_LENGTH

MAX_STEPS = int(os.environ.get(MAX_STEPS_ENV, "16" if TUNE_MODE else "400"))
SAVE_INTERVAL = int(os.environ.get(SAVE_INTERVAL_ENV, str(max(20, MAX_STEPS // 2))))
NO_CHECKPOINTS = True if TUNE_MODE else (os.environ.get(NO_CHECKPOINTS_ENV, "0") == "1")
SAVE_ASYNC = os.environ.get(SAVE_ASYNC_ENV, "1") == "1"
PROFILER_ENABLED = False if TUNE_MODE else (os.environ.get(PROFILER_ENV, "1") != "0")
WANDB_ENABLED = False if TUNE_MODE else (os.environ.get(WANDB_ENV, "0") != "0")
LOSS_IMPL = os.environ.get(LOSS_IMPL_ENV, "default").strip().lower()
ATTN_BACKEND = os.environ.get(ATTN_BACKEND_ENV, "flash_4").strip().lower()
EP_PATH = os.environ.get(EP_PATH_ENV, "rowwise_nvshmem").strip().lower()
RECOMPUTE_MODE = os.environ.get(
    RECOMPUTE_ENV, "selective" if SEQUENCE_LENGTH >= 32768 else "0"
).strip().lower()
RECOMPUTE_EACH_BLOCK = RECOMPUTE_MODE in ("1", "true", "full")
RECOMPUTE_ATTN_ONLY = RECOMPUTE_MODE == "attn"
RECOMPUTE_SELECTIVE = RECOMPUTE_MODE in ("selective", "inner", "2")
FP8_MODE = os.environ.get(FP8_ENV, "none").strip().lower()
COMPILE_MODEL = os.environ.get(COMPILE_ENV, "1") == "1"
MIN_RUNTIME = os.environ.get(MIN_RUNTIME_ENV, "30m" if TUNE_MODE else "2h")

LR = float(os.environ.get(LR_ENV, "2e-5" if WORKLOAD == "sft" else "5e-5"))
WEIGHT_DECAY = float(os.environ.get(WD_ENV, "0.0" if WORKLOAD == "sft" else "0.1"))
WARMUP_STEPS = int(os.environ.get(WARMUP_ENV, "15" if WORKLOAD == "sft" else "20"))

OUTPUT_ROOT = "/weka/oe-adapt-default/jacobm/olmo-energy-data"
CKPT_ROOT = os.environ.get("POWER_MOE_CKPT_ROOT", "/weka/oe-training-default/jacobm/olmo-energy-ckpts")
DATA_SEED = 928_543_231
BEAKER_IMAGE = os.environ.get(
    BEAKER_IMAGE_ENV, "akshitab/olmo-core-tch2130cu130-fa4-rma-2026-09-11"
)
WORKSPACE = "ai2/olmo3p5-training"

QWEN35_EOS_ID = 248_044
QWEN35_PAD_ID = 248_063


@dataclass
class PretrainedMoEVerifyCallback(Callback):
    """
    Logs Step-1 router load-balance & initial reduced cross-entropy loss on rank 0 to prove
    pretrained HF weight loading & non-degenerate expert routing on live multi-node GPUs.
    Adds zero CUDA syncs during steady-state steps.
    """

    workload: str = "pretrain"
    pretrained_init: bool = True
    _logged_router: bool = False
    _logged_loss: bool = False

    def post_step(self):
        if self._logged_router or self.step != 1:
            return
        self._logged_router = True
        tm = getattr(self.trainer, "train_module", None)
        parts = getattr(tm, "model_parts", None)
        if not parts:
            return
        router_stats = summarize_router_assignments(parts)
        hf_summary = getattr(tm, "hf_load_summary", None)
        if get_rank() == 0:
            payload = {
                "event": "step1_router_verify",
                "step": int(self.step),
                "workload": self.workload,
                "pretrained_init": self.pretrained_init,
                "router_stats": router_stats,
                "hf_load_summary": hf_summary,
            }
            print(f"PRETRAIN_MOE_VERIFY {json.dumps(payload, sort_keys=True)}", flush=True)

    def log_metrics(self, step: int, metrics: Dict[str, float]):
        if self._logged_loss or get_rank() != 0:
            return
        ce = metrics.get("train/CE loss")
        if ce is not None:
            self._logged_loss = True
            payload = {
                "event": "initial_ce_loss_verify",
                "step": int(step),
                "workload": self.workload,
                "pretrained_init": self.pretrained_init,
                "ce_loss": round(float(ce), 5),
                "masked_labels_frac": (
                    round(float(metrics["train/masked labels (%)"]), 5)
                    if "train/masked labels (%)" in metrics
                    else None
                ),
            }
            print(f"PRETRAIN_MOE_VERIFY {json.dumps(payload, sort_keys=True)}", flush=True)


def build_model_config(common: CommonComponents) -> OLMoDDPModelConfig:
    del common
    ep_path_enum = ExpertParallelPath(EP_PATH)
    rowwise_nblocks = 256 if EP_DIM <= 8 else 64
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
            blk.rowwise_fp8 = MoERowwiseFP8Config(
                enabled=True, fused_autograd_recompute_swiglu=False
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
    return HFInitializedOLMoDDPTrainModuleConfig(
        hf_checkpoint_path=HF_PATH or None,
        rank_microbatch_size=MICRO_BSZ * common.max_sequence_length,
        max_sequence_length=common.max_sequence_length,
        optim=OLMoDDPOptimizerConfig(
            lr=LR,
            weight_decay=WEIGHT_DECAY,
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
        compile_model=COMPILE_MODEL,
        ac_config=None,
        dp_config=TransformerDataParallelConfig(
            name=DataParallelType.ddp,
            reduce_grads_in_fp32=True,
            accumulate_grads_in_fp32=True,
        ),
        ep_config=TransformerExpertParallelConfig(degree=EP_DIM),
        pp_config=pp_cfg,
        float8_config=None,
        z_loss_multiplier=1e-5 if WORKLOAD == "sft" else 1e-4,
        max_grad_norm=1.0,
        scheduler=ConstantWithWarmup(warmup=WARMUP_STEPS),
    )


def build_data_components(common: CommonComponents) -> DataComponents:
    data_root = Path(DATA_DIR)
    tok_paths = sorted(str(p) for p in data_root.glob("token_ids_part_*.npy"))
    if not tok_paths:
        raise FileNotFoundError(f"No token_ids_part_*.npy shards found in {data_root}")

    label_mask_paths = None
    if WORKLOAD == "sft":
        label_mask_paths = sorted(str(p) for p in data_root.glob("label_mask_part_*.npy"))
        if len(label_mask_paths) != len(tok_paths):
            raise FileNotFoundError(
                f"SFT workload requires matching label_mask_part_*.npy shards in {data_root}: "
                f"found {len(label_mask_paths)} vs {len(tok_paths)} token shards"
            )

    qwen_tok = TokenizerConfig(
        vocab_size=CFG["vocab_size"],
        eos_token_id=QWEN35_EOS_ID,
        pad_token_id=QWEN35_PAD_ID,
        bos_token_id=None,
    )
    dataset_config = NumpyFSLDatasetConfig(
        paths=tok_paths,
        label_mask_paths=label_mask_paths,
        tokenizer=qwen_tok,
        work_dir=common.work_dir,
        sequence_length=common.max_sequence_length,
        max_target_sequence_length=max(8192, common.max_sequence_length),
        generate_doc_lengths=DOC_MASK,
        dtype=NumpyDatasetDType.uint32,
        instance_filter_config=(
            None
            if WORKLOAD == "sft"
            else InstanceFilterConfig(
                repetition_max_period=13, repetition_min_period=1, repetition_max_count=32
            )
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
            load_path=None,
            load_strategy=LoadStrategy.never,
            checkpointer=CheckpointerConfig(
                save_thread_count=3, load_thread_count=2, throttle_uploads=True
            ),
            metrics_collect_interval=5 if TUNE_MODE else 10,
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
                group=f"qwen-moe-{PRESET_NAME}-{WORKLOAD}-v9",
                entity="ai2-llm",
                project="olmo-energy-poc",
                enabled=WANDB_ENABLED,
                cancel_check_interval=cancel_check_interval,
            ),
        )
        .with_callback(
            "pretrained_verify",
            PretrainedMoEVerifyCallback(
                workload=WORKLOAD,
                pretrained_init=PRETRAINED_INIT,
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
        init_tag = "pretrained" if PRETRAINED_INIT else "randinit"
        trainer = trainer.with_callback(
            "tune_stats",
            TuneStatsCallback(
                warmup_steps=5,
                model_label=(
                    f"{PRESET_NAME}-{WORKLOAD}-{init_tag}-seq{SEQUENCE_LENGTH}-"
                    f"mb{MICRO_BSZ}-nmb{NUM_MB}-recomp{RECOMPUTE_MODE}-comp{int(COMPILE_MODEL)}"
                ),
            ),
        )
    elif telemetry_mode() != "off":
        model_family = PRESET_NAME.replace("-", "_")
        extra_meta = {
            "model_family": model_family,
            "workload_stage": WORKLOAD,
            "pretrained_init": PRETRAINED_INIT,
            "hf_checkpoint_path": HF_PATH or None,
            "data_dir": DATA_DIR,
            "varlen_mode": "docmask_packed_sft" if (WORKLOAD == "sft" and DOC_MASK) else ("docmask" if DOC_MASK else "none"),
            "num_nodes": NUM_NODES,
            "no_checkpoints": NO_CHECKPOINTS,
            "save_async": SAVE_ASYNC,
            "ep_path": EP_PATH,
            "attn_backend": ATTN_BACKEND,
            "recompute_each_block": RECOMPUTE_EACH_BLOCK,
            "recompute_mode": RECOMPUTE_MODE,
            "fp8_mode": FP8_MODE,
            "optim_name": "adamw",
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "beaker_image": BEAKER_IMAGE,
        }
        trainer = trainer.with_callback(
            "power_timeline",
            PowerTimelineCallback(extra_metadata_json=json.dumps(extra_meta)),
        )
    return trainer


def finalize_config(config: ExperimentConfig):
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
    config.launch.allow_dirty = True
    if GPUS_PER_NODE != 8:
        config.launch.num_gpus = GPUS_PER_NODE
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

    env = {e.name: e for e in config.launch.env_vars}
    env_pairs = [
        ("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
        (CLEANUP_CKPTS_ENV, os.environ.get(CLEANUP_CKPTS_ENV, "1")),
        ("POWER_SKIP_FINAL_CKPT", os.environ.get("POWER_SKIP_FINAL_CKPT", "1")),
        (PRESET_ENV, PRESET_NAME),
        (WORKLOAD_ENV, WORKLOAD),
        (HF_PATH_ENV, HF_PATH if PRETRAINED_INIT else "none"),
        (DATA_DIR_ENV, DATA_DIR),
        (SEQ_LEN_ENV, str(SEQUENCE_LENGTH)),
        (DOC_MASK_ENV, "1" if DOC_MASK else "0"),
        (NUM_NODES_ENV, str(NUM_NODES)),
        (GPUS_PER_NODE_ENV, str(GPUS_PER_NODE)),
        (EP_DIM_ENV, str(EP_DIM)),
        (MAX_STEPS_ENV, str(MAX_STEPS)),
        (SAVE_INTERVAL_ENV, str(SAVE_INTERVAL)),
        (NO_CHECKPOINTS_ENV, "1" if NO_CHECKPOINTS else "0"),
        (SAVE_ASYNC_ENV, "1" if SAVE_ASYNC else "0"),
        (PROFILER_ENV, "1" if PROFILER_ENABLED else "0"),
        (WANDB_ENV, "1" if WANDB_ENABLED else "0"),
        (LOSS_IMPL_ENV, LOSS_IMPL),
        (ATTN_BACKEND_ENV, ATTN_BACKEND),
        (EP_PATH_ENV, EP_PATH),
        (BEAKER_IMAGE_ENV, BEAKER_IMAGE),
        (MICRO_BSZ_ENV, str(MICRO_BSZ)),
        (NUM_MB_ENV, str(NUM_MB)),
        (GLOBAL_BATCH_SEQS_ENV, str(GLOBAL_BATCH_SEQS)),
        (RECOMPUTE_ENV, RECOMPUTE_MODE),
        (FP8_ENV, FP8_MODE),
        (COMPILE_ENV, "1" if COMPILE_MODEL else "0"),
        (LR_ENV, str(LR)),
        (WD_ENV, str(WEIGHT_DECAY)),
        (WARMUP_ENV, str(WARMUP_STEPS)),
        (TUNE_MODE_ENV, "1" if TUNE_MODE else "0"),
        (MIN_RUNTIME_ENV, MIN_RUNTIME),
    ]
    if EP_PATH != "sync_1d":
        env_pairs.extend(
            [
                ("OLMO_SYMM_VDEV2D_AUTO_BUILD", "1"),
                ("OLMO_USE_OWN_SYMM_MEM", "1"),
            ]
        )
        if EP_DIM <= 8:
            env_pairs.append(("NVSHMEM_REMOTE_TRANSPORT", "none"))
    for k, v in env_pairs:
        env[k] = BeakerEnvVar(name=k, value=v)
    config.launch.env_vars = list(env.values())

    setup_parts = [
        '{ python -c "import fla" 2>/dev/null || pip install -q --no-deps "flash-linear-attention==0.5.2"; }'
    ]
    if EP_PATH != "sync_1d":
        setup_parts.append(
            "{ python -m olmo_core.kernels.build_symm_mem_vdev2d_ext --inplace --backend cmake && "
            "python -c \"import glob, pathlib, shutil, olmo_core.kernels as k; "
            "d = pathlib.Path(k.__file__).parent; "
            "[shutil.copy2(f, d) for f in glob.glob('src/olmo_core/kernels/_symm_mem_vdev2d_ext_gpu*.so')]\"; }"
        )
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
