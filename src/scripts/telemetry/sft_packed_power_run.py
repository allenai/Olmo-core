"""
Standalone Dense Document-Packed Thinking SFT Schema 7 power & systems telemetry runner
(``OLMo 3 32B`` initialized from real pretrained OLMo-core DCP weights).

Key production Thinking SFT characteristics (matching AI2 ``Dolci-Think-SFT-32B``):
1. Pretrained OLMo 3 32B checkpoint initialization from
   ``/weka/oe-training-default/jacobm/olmo-energy-data/pretrained-init/olmo3-32b``
   (64L, ``d_model=5120``, 3:1 4096-SWA : full-attention with YaRN ``factor=8.0`` on full-attn layers).
2. Document-packed ``32768``-token windows from ``dolci-think-clean-v2``
   (``/weka/oe-training-default/jacobm/olmo-energy-data/sft-data/olmo3_think_packed32k``),
   with ``generate_doc_lengths=True`` so FlashAttention-4 ``cu_seqlens`` masks cross-document
   attention across variable-length long-CoT traces (~3.5 docs/window, mean ~9.4k tok/doc, p90 ~23.6k),
   and ``label_mask`` masking loss strictly to assistant ``<think>...</think>`` + response tokens.
3. Production SFT hyperparameters: ``1,048,576`` tok/step global batch (``32 x 32768`` across 4N = 32 B300s),
   ``SkipStepAdamWConfig(lr=5e-5, weight_decay=0.0, betas=(0.9, 0.95))``, HSDP ``shard_degree=32``,
   tunable activation checkpointing budget, full Schema 7 50 Hz sidecar + Flight Recorder telemetry,
   and automatic post-DONE checkpoint cleanup (0 bytes leaked).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Dict

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from timeline_callback import (
    CLEANUP_CKPTS_ENV,
    PowerTimelineCallback,
    TuneStatsCallback,
    configure_launch_telemetry,
    telemetry_mode,
)

from olmo_core.config import DType
from olmo_core.data import (
    NumpyDataLoaderConfig,
    NumpyDatasetDType,
    NumpyFSLDatasetConfig,
    TokenizerConfig,
)
from olmo_core.distributed.parallel import DataParallelType
from olmo_core.distributed.utils import get_rank
from olmo_core.float8 import Float8Config
from olmo_core.internal.common import get_beaker_username
from olmo_core.internal.experiment import (
    CommonComponents,
    DataComponents,
    ExperimentConfig,
    build_config,
    main,
)
from olmo_core.launch.beaker import BeakerEnvVar, BeakerWekaBucket
from olmo_core.nn.attention import AttentionBackendName
from olmo_core.nn.lm_head import LMLossImplementation
from olmo_core.nn.rope import YaRNRoPEScalingConfig
from olmo_core.nn.transformer import (
    TransformerActivationCheckpointingMode,
    TransformerConfig,
)
from olmo_core.optim import (
    ConstantWithWarmup,
    OptimGroupOverride,
    SkipStepAdamWConfig,
)
from olmo_core.train import Duration, LoadStrategy, TrainerConfig
from olmo_core.train.callbacks import (
    Callback,
    CheckpointerCallback,
    ProfilerCallback,
    WandBCallback,
)
from olmo_core.train.checkpoint import CheckpointerConfig
from olmo_core.train.train_module import (
    TransformerActivationCheckpointingConfig,
    TransformerDataParallelConfig,
    TransformerDataParallelWrappingStrategy,
    TransformerTrainModuleConfig,
)

NUM_NODES_ENV = "SFT_PACKED_NUM_NODES"
GPUS_PER_NODE_ENV = "SFT_PACKED_GPUS_PER_NODE"
MAX_STEPS_ENV = "SFT_PACKED_MAX_STEPS"
SAVE_INTERVAL_ENV = "SFT_PACKED_SAVE_INTERVAL"
SAVE_ASYNC_ENV = "SFT_PACKED_SAVE_ASYNC"
NO_CHECKPOINTS_ENV = "SFT_PACKED_NO_CHECKPOINTS"
LOAD_PATH_ENV = "SFT_PACKED_LOAD_PATH"
DATA_DIR_ENV = "SFT_PACKED_DATA_DIR"
SEQ_LEN_ENV = "SFT_PACKED_SEQ_LEN"
DOC_MASK_ENV = "SFT_PACKED_DOC_MASK"
AC_MODE_ENV = "SFT_PACKED_AC_MODE"
AC_BUDGET_ENV = "SFT_PACKED_AC_BUDGET"
AC_INTERVAL_ENV = "SFT_PACKED_AC_INTERVAL"
SHARD_DEGREE_ENV = "SFT_PACKED_SHARD_DEGREE"
GLOBAL_BATCH_SEQS_ENV = "SFT_PACKED_GLOBAL_BATCH_SEQS"
RANK_MB_SEQS_ENV = "SFT_PACKED_RANK_MB_SEQS"
ATTN_BACKEND_ENV = "SFT_PACKED_ATTN_BACKEND"
LOSS_IMPL_ENV = "SFT_PACKED_LOSS_IMPL"
COMPILE_ENV = "SFT_PACKED_COMPILE"
LR_ENV = "SFT_PACKED_LR"
WD_ENV = "SFT_PACKED_WD"
WARMUP_ENV = "SFT_PACKED_WARMUP"
BEAKER_IMAGE_ENV = "SFT_PACKED_BEAKER_IMAGE"
PROFILER_ENV = "SFT_PACKED_PROFILER"
WANDB_ENV = "SFT_PACKED_WANDB"
TUNE_MODE_ENV = "SFT_PACKED_TUNE_MODE"
MIN_RUNTIME_ENV = "SFT_PACKED_MIN_RUNTIME"

DEFAULT_OLMO3_32B_LOAD_PATH = (
    "/weka/oe-training-default/jacobm/olmo-energy-data/pretrained-init/olmo3-32b"
)
DEFAULT_OLMO3_SFT_DATA_DIR = (
    "/weka/oe-training-default/jacobm/olmo-energy-data/sft-data/olmo3_think_packed32k"
)

TUNE_MODE = os.environ.get(TUNE_MODE_ENV, "0") == "1"
NUM_NODES = int(os.environ.get(NUM_NODES_ENV, "4"))
GPUS_PER_NODE = int(os.environ.get(GPUS_PER_NODE_ENV, "8"))
SEQUENCE_LENGTH = int(os.environ.get(SEQ_LEN_ENV, "32768"))
DOC_MASK = os.environ.get(DOC_MASK_ENV, "1") == "1"

_raw_load = os.environ.get(LOAD_PATH_ENV, DEFAULT_OLMO3_32B_LOAD_PATH).strip()
LOAD_PATH = None if _raw_load.lower() in ("", "0", "none", "null", "false", "random") else _raw_load
PRETRAINED_INIT = LOAD_PATH is not None
DATA_DIR = os.environ.get(DATA_DIR_ENV, DEFAULT_OLMO3_SFT_DATA_DIR).strip()

DP_WORLD_SIZE = NUM_NODES * GPUS_PER_NODE
SHARD_DEGREE = int(os.environ.get(SHARD_DEGREE_ENV, str(min(32, DP_WORLD_SIZE))))
RANK_MB_SEQS = int(os.environ.get(RANK_MB_SEQS_ENV, "1"))
GLOBAL_BATCH_SEQS = int(os.environ.get(GLOBAL_BATCH_SEQS_ENV, str(DP_WORLD_SIZE * RANK_MB_SEQS)))
if GLOBAL_BATCH_SEQS % (DP_WORLD_SIZE * RANK_MB_SEQS) != 0:
    raise ValueError(
        f"{GLOBAL_BATCH_SEQS_ENV}={GLOBAL_BATCH_SEQS} must be divisible by "
        f"DP_WORLD_SIZE*RANK_MB_SEQS={DP_WORLD_SIZE * RANK_MB_SEQS}"
    )
GLOBAL_BATCH_SIZE = GLOBAL_BATCH_SEQS * SEQUENCE_LENGTH

AC_MODE = os.environ.get(AC_MODE_ENV, "budget").strip().lower()
AC_BUDGET = float(os.environ.get(AC_BUDGET_ENV, "0.7"))
AC_INTERVAL = int(os.environ.get(AC_INTERVAL_ENV, "2"))
ATTN_BACKEND = os.environ.get(ATTN_BACKEND_ENV, "flash_4").strip().lower()
LOSS_IMPL = os.environ.get(LOSS_IMPL_ENV, "default").strip().lower()
COMPILE_MODEL = os.environ.get(COMPILE_ENV, "1") == "1"

LR = float(os.environ.get(LR_ENV, "5e-5"))
WEIGHT_DECAY = float(os.environ.get(WD_ENV, "0.0"))
WARMUP_STEPS = int(os.environ.get(WARMUP_ENV, "15"))

MAX_STEPS = int(os.environ.get(MAX_STEPS_ENV, "16" if TUNE_MODE else "400"))
SAVE_INTERVAL = int(os.environ.get(SAVE_INTERVAL_ENV, str(max(20, MAX_STEPS // 2))))
SAVE_ASYNC = os.environ.get(SAVE_ASYNC_ENV, "1") == "1"
NO_CHECKPOINTS = True if TUNE_MODE else (os.environ.get(NO_CHECKPOINTS_ENV, "0") == "1")
PROFILER_ENABLED = False if TUNE_MODE else (os.environ.get(PROFILER_ENV, "1") != "0")
WANDB_ENABLED = False if TUNE_MODE else (os.environ.get(WANDB_ENV, "0") != "0")
MIN_RUNTIME = os.environ.get(MIN_RUNTIME_ENV, "30m" if TUNE_MODE else "2h")

OUTPUT_ROOT = "/weka/oe-adapt-default/jacobm/olmo-energy-data"
CKPT_ROOT = os.environ.get("SFT_PACKED_CKPT_ROOT", "/weka/oe-training-default/jacobm/olmo-energy-ckpts")
DATA_SEED = 928_543_231
BEAKER_IMAGE = os.environ.get(
    BEAKER_IMAGE_ENV, "akshitab/olmo-core-tch2130cu130-fa4-rma-2026-09-11"
)
WORKSPACE = "ai2/olmo3p5-training"

OLMO3_PADDED_VOCAB = 100_352
OLMO3_EOS_ID = 100_257
OLMO3_PAD_ID = 100_277


@dataclass
class DenseSFTVerifyCallback(Callback):
    """Logs initial reduced cross-entropy loss & masked-label fraction on rank 0."""

    pretrained_init: bool = True
    _logged: bool = False

    def log_metrics(self, step: int, metrics: Dict[str, float]):
        if self._logged or get_rank() != 0:
            return
        ce = metrics.get("train/CE loss")
        if ce is not None:
            self._logged = True
            payload = {
                "event": "initial_sft_ce_loss_verify",
                "step": int(step),
                "pretrained_init": self.pretrained_init,
                "ce_loss": round(float(ce), 5),
                "masked_labels_frac": (
                    round(float(metrics["train/masked labels (%)"]), 5)
                    if "train/masked labels (%)" in metrics
                    else None
                ),
            }
            print(f"DENSE_SFT_VERIFY {json.dumps(payload, sort_keys=True)}", flush=True)


def build_model_config(common: CommonComponents) -> TransformerConfig:
    del common
    attn_backend = AttentionBackendName(ATTN_BACKEND)
    cfg = TransformerConfig.olmo3_32B(
        vocab_size=OLMO3_PADDED_VOCAB,
        attn_backend=attn_backend,
    )
    # Match pretrained-init/olmo3-32b/config.json exactly: YaRN factor=8.0 (64k LC base)
    # applied strictly on full-attention layers (layers 3, 7, 11, ..., 63).
    cfg = cfg.with_rope_scaling(
        YaRNRoPEScalingConfig(
            factor=8.0,
            beta_fast=32,
            beta_slow=1,
            old_context_len=8192,
        ),
        full_attn_layers_only=True,
    )
    cfg.lm_head.loss_implementation = LMLossImplementation(LOSS_IMPL)
    return cfg


def build_train_module_config(common: CommonComponents) -> TransformerTrainModuleConfig:
    optim = SkipStepAdamWConfig(
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.95),
        group_overrides=[
            OptimGroupOverride(params=["embeddings.weight"], opts=dict(weight_decay=0.0))
        ],
    )

    if AC_MODE == "full":
        ac_config = TransformerActivationCheckpointingConfig(
            mode=TransformerActivationCheckpointingMode.full,
        )
    elif AC_MODE == "selected_blocks":
        ac_config = TransformerActivationCheckpointingConfig(
            mode=TransformerActivationCheckpointingMode.selected_blocks,
            block_interval=AC_INTERVAL,
        )
    elif AC_MODE == "budget":
        ac_config = (
            TransformerActivationCheckpointingConfig(
                mode=TransformerActivationCheckpointingMode.budget,
                activation_memory_budget=AC_BUDGET,
            )
            if AC_BUDGET < 1.0
            else None
        )
    elif AC_MODE in ("none", "off"):
        ac_config = None
    else:
        raise ValueError(
            f"Unsupported {AC_MODE_ENV}={AC_MODE!r}; expected budget|full|selected_blocks|none"
        )

    return TransformerTrainModuleConfig(
        rank_microbatch_size=RANK_MB_SEQS * common.max_sequence_length,
        max_sequence_length=common.max_sequence_length,
        optim=optim,
        compile_model=COMPILE_MODEL,
        dp_config=TransformerDataParallelConfig(
            name=DataParallelType.hsdp,
            param_dtype=DType.bfloat16,
            reduce_dtype=DType.float32,
            wrapping_strategy=TransformerDataParallelWrappingStrategy.full,
            shard_degree=SHARD_DEGREE,
        ),
        ac_config=ac_config,
        float8_config=Float8Config(enabled=False),
        z_loss_multiplier=1e-5,
        max_grad_norm=1.0,
        scheduler=ConstantWithWarmup(warmup=WARMUP_STEPS),
    )


def build_data_components(common: CommonComponents) -> DataComponents:
    data_root = Path(DATA_DIR)
    tok_paths = sorted(str(p) for p in data_root.glob("token_ids_part_*.npy"))
    msk_paths = sorted(str(p) for p in data_root.glob("label_mask_part_*.npy"))
    if not tok_paths or len(msk_paths) != len(tok_paths):
        raise FileNotFoundError(
            f"Expected matching token_ids_part_*.npy and label_mask_part_*.npy shards in {data_root} "
            f"(found {len(tok_paths)} token vs {len(msk_paths)} mask shards)"
        )

    olmo3_tok = TokenizerConfig(
        vocab_size=OLMO3_PADDED_VOCAB,
        eos_token_id=OLMO3_EOS_ID,
        pad_token_id=OLMO3_PAD_ID,
        bos_token_id=None,
    )
    dataset_config = NumpyFSLDatasetConfig(
        paths=tok_paths,
        label_mask_paths=msk_paths,
        tokenizer=olmo3_tok,
        work_dir=common.work_dir,
        sequence_length=common.max_sequence_length,
        max_target_sequence_length=max(8192, common.max_sequence_length),
        generate_doc_lengths=DOC_MASK,
        dtype=NumpyDatasetDType.uint32,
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
            load_strategy=LoadStrategy.always if PRETRAINED_INIT else LoadStrategy.never,
            load_trainer_state=False,
            load_optim_state=False,
            no_checkpoints=False,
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
                group="olmo3-32b-sft-packed-power-v9",
                entity="ai2-llm",
                project="olmo-energy-poc",
                enabled=WANDB_ENABLED,
                cancel_check_interval=cancel_check_interval,
            ),
        )
        .with_callback(
            "sft_verify",
            DenseSFTVerifyCallback(pretrained_init=PRETRAINED_INIT),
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
        ac_tag = (
            f"ac{AC_BUDGET}"
            if AC_MODE == "budget"
            else f"ac_{AC_MODE}{'' if AC_MODE != 'selected_blocks' else AC_INTERVAL}"
        )
        trainer = trainer.with_callback(
            "tune_stats",
            TuneStatsCallback(
                warmup_steps=5,
                model_label=f"olmo3_32b-sft-seq{SEQUENCE_LENGTH}-{ac_tag}-mb{RANK_MB_SEQS}-gb{GLOBAL_BATCH_SEQS}",
            ),
        )
    elif telemetry_mode() != "off":
        extra_meta = {
            "model_family": "olmo3_32B",
            "workload_stage": "sft",
            "pretrained_init": PRETRAINED_INIT,
            "pretrained_load_path": LOAD_PATH,
            "data_dir": DATA_DIR,
            "num_nodes": NUM_NODES,
            "fp8_mode": "none",
            "optim_name": "adamw",
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "cp_degree": 1,
            "tp_degree": 1,
            "ac_mode": AC_MODE,
            "ac_budget": AC_BUDGET if AC_MODE == "budget" else None,
            "ac_interval": AC_INTERVAL if AC_MODE == "selected_blocks" else None,
            "shard_degree": SHARD_DEGREE,
            "varlen_mode": "docmask_packed_sft" if DOC_MASK else "none",
            "no_checkpoints": NO_CHECKPOINTS,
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
    for k, v in (
        ("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
        (CLEANUP_CKPTS_ENV, os.environ.get(CLEANUP_CKPTS_ENV, "1")),
        ("POWER_SKIP_FINAL_CKPT", os.environ.get("POWER_SKIP_FINAL_CKPT", "1")),
        (NUM_NODES_ENV, str(NUM_NODES)),
        (GPUS_PER_NODE_ENV, str(GPUS_PER_NODE)),
        (MAX_STEPS_ENV, str(MAX_STEPS)),
        (SAVE_INTERVAL_ENV, str(SAVE_INTERVAL)),
        (SAVE_ASYNC_ENV, "1" if SAVE_ASYNC else "0"),
        (NO_CHECKPOINTS_ENV, "1" if NO_CHECKPOINTS else "0"),
        (LOAD_PATH_ENV, LOAD_PATH if PRETRAINED_INIT else "none"),
        (DATA_DIR_ENV, DATA_DIR),
        (SEQ_LEN_ENV, str(SEQUENCE_LENGTH)),
        (DOC_MASK_ENV, "1" if DOC_MASK else "0"),
        (AC_MODE_ENV, AC_MODE),
        (AC_BUDGET_ENV, str(AC_BUDGET)),
        (AC_INTERVAL_ENV, str(AC_INTERVAL)),
        (SHARD_DEGREE_ENV, str(SHARD_DEGREE)),
        (GLOBAL_BATCH_SEQS_ENV, str(GLOBAL_BATCH_SEQS)),
        (RANK_MB_SEQS_ENV, str(RANK_MB_SEQS)),
        (ATTN_BACKEND_ENV, ATTN_BACKEND),
        (LOSS_IMPL_ENV, LOSS_IMPL),
        (COMPILE_ENV, "1" if COMPILE_MODEL else "0"),
        (LR_ENV, str(LR)),
        (WD_ENV, str(WEIGHT_DECAY)),
        (WARMUP_ENV, str(WARMUP_STEPS)),
        (BEAKER_IMAGE_ENV, BEAKER_IMAGE),
        (PROFILER_ENV, "1" if PROFILER_ENABLED else "0"),
        (WANDB_ENV, "1" if WANDB_ENABLED else "0"),
        (TUNE_MODE_ENV, "1" if TUNE_MODE else "0"),
        (MIN_RUNTIME_ENV, MIN_RUNTIME),
    ):
        env[k] = BeakerEnvVar(name=k, value=v)
    config.launch.env_vars = list(env.values())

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
