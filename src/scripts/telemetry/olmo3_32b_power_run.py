"""
OLMo 3 32B pretraining instrumented for Schema 6 sub-second power & systems telemetry.

Supports the full preview & scaling matrix for OLMo 3 32B across Holmes (B300) and Jupiter (H100):
- BF16 baseline (AdamW, HSDP, 8k context)
- FP8 / MXFP8 precision variants (``mxfp8`` on B300 SM100+, ``fp8`` recommended, ``rowwise``)
- Muon matrix-orthogonalization optimizer (``POWER_32B_OPTIM=muon``)
- Long-context 64k with Context Parallelism (``POWER_32B_CP_DEGREE=8 POWER_32B_SEQ_LEN=65536``)
- Sync or async checkpointing + optional in-loop LM validation evals

Launch on Beaker::

    POWER_TELEMETRY_MODE=tier1 POWER_32B_NUM_NODES=4 POWER_32B_MAX_STEPS=100 \\
        python src/scripts/telemetry/olmo3_32b_power_run.py launch RUN_NAME ai2/holmes
"""

from __future__ import annotations

import json
import os
import sys
from functools import partial
from pathlib import Path
from typing import List, Tuple

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from timeline_callback import (
    PowerTimelineCallback,
    TuneStatsCallback,
    configure_launch_telemetry,
    telemetry_mode,
)

from olmo_core.config import DType
from olmo_core.data import (
    DataMix,
    DataMixBase,
    NumpyDataLoaderConfig,
    NumpyFSLDatasetConfig,
    NumpyPaddedFSLDatasetConfig,
    NumpyVSLDatasetConfig,
    TokenizerName,
    VSLCurriculumConfig,
    VSLCurriculumType,
)
from olmo_core.distributed.parallel import DataParallelType
from olmo_core.float8 import (
    AOFloat8LinearConfig,
    AOFloat8LinearRecipe,
    AOMXLinearConfig,
    Float8Config,
)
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
    MuonConfig,
    OptimGroupOverride,
    SkipStepAdamWConfig,
)
from olmo_core.optim.muon import MuonAdjustLRStrategy
from olmo_core.train import Duration, LoadStrategy, TrainerConfig
from olmo_core.train.callbacks import (
    CheckpointerCallback,
    LMEvaluatorCallbackConfig,
    ProfilerCallback,
    WandBCallback,
)
from olmo_core.train.train_module import (
    TransformerActivationCheckpointingConfig,
    TransformerContextParallelConfig,
    TransformerDataParallelConfig,
    TransformerDataParallelWrappingStrategy,
    TransformerTensorParallelConfig,
    TransformerTrainModuleConfig,
)

NUM_NODES_ENV = "POWER_32B_NUM_NODES"
GPUS_PER_NODE_ENV = "POWER_32B_GPUS_PER_NODE"
MAX_STEPS_ENV = "POWER_32B_MAX_STEPS"
SAVE_INTERVAL_ENV = "POWER_32B_SAVE_INTERVAL"
SAVE_ASYNC_ENV = "POWER_32B_SAVE_ASYNC"
NO_CHECKPOINTS_ENV = "POWER_32B_NO_CHECKPOINTS"
EVAL_INTERVAL_ENV = "POWER_32B_EVAL_INTERVAL"
EVAL_BATCHES_ENV = "POWER_32B_EVAL_BATCHES"
FP8_ENV = "POWER_32B_FP8"
OPTIM_ENV = "POWER_32B_OPTIM"
CP_DEGREE_ENV = "POWER_32B_CP_DEGREE"
SEQ_LEN_ENV = "POWER_32B_SEQ_LEN"
AC_BUDGET_ENV = "POWER_32B_AC_BUDGET"
AC_MODE_ENV = "POWER_32B_AC_MODE"
AC_INTERVAL_ENV = "POWER_32B_AC_INTERVAL"
SHARD_DEGREE_ENV = "POWER_32B_SHARD_DEGREE"
GLOBAL_BATCH_SEQS_ENV = "POWER_32B_GLOBAL_BATCH_SEQS"
RANK_MB_SEQS_ENV = "POWER_32B_RANK_MB_SEQS"
ATTN_BACKEND_ENV = "POWER_32B_ATTN_BACKEND"
LOSS_IMPL_ENV = "POWER_32B_LOSS_IMPL"
BEAKER_IMAGE_ENV = "POWER_32B_BEAKER_IMAGE"
PROFILER_ENV = "POWER_32B_PROFILER"
WANDB_ENV = "POWER_32B_WANDB"
MODEL_ENV = "POWER_32B_MODEL"
VARLEN_ENV = "POWER_32B_VARLEN"
TP_DEGREE_ENV = "POWER_32B_TP_DEGREE"
RESUME_ENV = "POWER_32B_RESUME"
LOAD_PATH_ENV = "POWER_32B_LOAD_PATH"
SIDECAR_ENV = "POWER_32B_SIDECAR"
TUNE_MODE_ENV = "POWER_32B_TUNE_MODE"
MIN_RUNTIME_ENV = "POWER_32B_MIN_RUNTIME"

MODEL_NAME = os.environ.get(MODEL_ENV, "olmo3_32b").strip().lower()
TUNE_MODE = os.environ.get(TUNE_MODE_ENV, "0") == "1"
VARLEN_MODE = os.environ.get(VARLEN_ENV, "none").strip().lower()
if VARLEN_MODE in ("1", "true"):
    VARLEN_MODE = "vsl"
elif VARLEN_MODE in ("0", "false", ""):
    VARLEN_MODE = "none"

NUM_NODES = int(os.environ.get(NUM_NODES_ENV, "4"))
GPUS_PER_NODE = int(os.environ.get(GPUS_PER_NODE_ENV, "8"))
MAX_STEPS = int(os.environ.get(MAX_STEPS_ENV, "20" if TUNE_MODE else "100"))
SAVE_INTERVAL = int(os.environ.get(SAVE_INTERVAL_ENV, "40"))
SAVE_ASYNC = os.environ.get(SAVE_ASYNC_ENV, "1") == "1"
NO_CHECKPOINTS = True if TUNE_MODE else (os.environ.get(NO_CHECKPOINTS_ENV, "0") == "1")
EVAL_INTERVAL = 0 if TUNE_MODE else int(os.environ.get(EVAL_INTERVAL_ENV, "0"))
EVAL_BATCHES = int(os.environ.get(EVAL_BATCHES_ENV, "6"))
FP8_MODE = os.environ.get(FP8_ENV, "none").strip().lower()
OPTIM_NAME = os.environ.get(OPTIM_ENV, "adamw").strip().lower()
CP_DEGREE = int(os.environ.get(CP_DEGREE_ENV, "1"))
TP_DEGREE = int(os.environ.get(TP_DEGREE_ENV, "1"))
SEQUENCE_LENGTH = int(os.environ.get(SEQ_LEN_ENV, "65536" if CP_DEGREE > 1 else "8192"))
AC_BUDGET = float(os.environ.get(AC_BUDGET_ENV, "0.3" if (CP_DEGREE > 1 or SEQUENCE_LENGTH >= 65536) else "0.5"))
AC_MODE = os.environ.get(AC_MODE_ENV, "budget").strip().lower()
AC_INTERVAL = int(os.environ.get(AC_INTERVAL_ENV, "2"))
DP_WORLD_SIZE = (NUM_NODES * GPUS_PER_NODE) // (CP_DEGREE * TP_DEGREE)
SHARD_DEGREE = int(os.environ.get(SHARD_DEGREE_ENV, str(min(32, DP_WORLD_SIZE))))
ATTN_BACKEND = os.environ.get(ATTN_BACKEND_ENV, "flash_4").strip().lower()
LOSS_IMPL = os.environ.get(LOSS_IMPL_ENV, "default").strip().lower()
PROFILER_ENABLED = False if TUNE_MODE else (os.environ.get(PROFILER_ENV, "1") != "0")
WANDB_ENABLED = False if TUNE_MODE else (os.environ.get(WANDB_ENV, "0") != "0")
RESUME_ENABLED = os.environ.get(RESUME_ENV, "0") == "1"
LOAD_PATH = (os.environ.get(LOAD_PATH_ENV) or "").strip() or None
SIDECAR_ENABLED = False if TUNE_MODE else (os.environ.get(SIDECAR_ENV, "1") != "0")
MIN_RUNTIME = os.environ.get(MIN_RUNTIME_ENV, "30m" if TUNE_MODE else "2h")

# Default 4M tokens/step on 4N (512 x 8k or 64 x 64k).
DEFAULT_GB_SEQS = (512 // (SEQUENCE_LENGTH // 8192)) * max(1, NUM_NODES // 4)
GLOBAL_BATCH_SEQS = int(os.environ.get(GLOBAL_BATCH_SEQS_ENV, str(max(DP_WORLD_SIZE, DEFAULT_GB_SEQS))))
GLOBAL_BATCH_SIZE = GLOBAL_BATCH_SEQS * SEQUENCE_LENGTH
RANK_MB_SEQS = int(os.environ.get(RANK_MB_SEQS_ENV, "1" if (CP_DEGREE > 1 or SEQUENCE_LENGTH >= 65536) else "2"))

LR = 6e-4 if OPTIM_NAME == "adamw" else 3e-3
WARMUP_STEPS = 20

OUTPUT_ROOT = "/weka/oe-adapt-default/jacobm/olmo-energy-data"
DATA_SEED = 928_543_231
DOLMA_3P5_ROOT = "/weka/dolma-3p5/ai2-llm"
EVAL_DATA_ROOT = "/weka/oe-training-default/ai2-llm"
BEAKER_IMAGE = os.environ.get(
    BEAKER_IMAGE_ENV, "akshitab/olmo-core-tch2130cu130-fa4-rma-2026-09-11"
)
WORKSPACE = "ai2/olmo3p5-training"
DION_GIT_SPEC = "git+https://github.com/microsoft/dion.git@e64832041d8e01989abf609c9550f6307efbff2a"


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


def build_model_config(common: CommonComponents) -> TransformerConfig:
    vocab_size = common.tokenizer.padded_vocab_size()
    attn_backend = AttentionBackendName(ATTN_BACKEND)
    if MODEL_NAME == "olmo3_32b":
        cfg = TransformerConfig.olmo3_32B(vocab_size=vocab_size, attn_backend=attn_backend)
    elif MODEL_NAME == "qwen3_32b":
        # Match official Qwen/Qwen3-32B exactly: vocab_size=151936, n_heads=64, n_kv_heads=8,
        # head_dim=128, intermediate_size=25600, tie_word_embeddings=False.
        cfg = TransformerConfig.qwen3_32B(
            vocab_size=151_936,
            n_heads=64,
            attn_backend=attn_backend,
        )
    elif MODEL_NAME == "qwen3_5_27b":
        # Match official Qwen/Qwen3.5-27B exactly: vocab_size=248320, tie_word_embeddings=False,
        # 64L (3:1 GDN:Attn), d_model=5120, n_heads=24, n_kv_heads=4, head_dim=256,
        # intermediate_size=17408, linear_num_key_heads=16, linear_num_value_heads=48.
        cfg = TransformerConfig.qwen3_5_27B(
            vocab_size=248_320,
            tie_word_embeddings=False,
            attn_backend=attn_backend,
        )
    elif MODEL_NAME == "llama3_70b":
        cfg = TransformerConfig.llama_like(
            d_model=8192,
            vocab_size=128_256,
            n_layers=80,
            n_heads=64,
            n_kv_heads=8,
            rope_theta=500_000,
            hidden_size_multiplier=1.3,
            hidden_size_multiple_of=4096,
            attn_backend=attn_backend,
        )
    else:
        raise ValueError(
            f"Unsupported {MODEL_ENV}={MODEL_NAME!r}; expected olmo3_32b|qwen3_32b|qwen3_5_27b|llama3_70b"
        )
    # Apply YaRN RoPE scaling for long context on standard RoPE models (Qwen3.5-27B natively
    # supports 262k context via rope_theta=10M and uses a dict block map).
    if SEQUENCE_LENGTH > 8192 and not isinstance(cfg.block, dict):
        cfg = cfg.with_rope_scaling(
            YaRNRoPEScalingConfig(
                factor=SEQUENCE_LENGTH // 8192,
                beta_fast=32,
                beta_slow=1,
                old_context_len=8192,
            )
        )
    cfg.lm_head.loss_implementation = LMLossImplementation(LOSS_IMPL)
    if TP_DEGREE > 1:
        cfg.lm_head.fp32_output = False
    return cfg


def _build_float8_config() -> Float8Config:
    if FP8_MODE in ("none", "0", "off", "bf16"):
        return Float8Config(enabled=False)
    if FP8_MODE == "mxfp8":
        return Float8Config(enabled=True, ao_mx=AOMXLinearConfig.mxfp8_cublas_rceil())
    if FP8_MODE in ("fp8", "recommended", "tensorwise"):
        return Float8Config(enabled=True, ao=AOFloat8LinearConfig.recommended())
    if FP8_MODE == "rowwise":
        return Float8Config(enabled=True, ao_recipe=AOFloat8LinearRecipe.rowwise)
    raise ValueError(f"Unsupported {FP8_ENV}={FP8_MODE!r}; expected none|mxfp8|fp8|rowwise")


def build_train_module_config(common: CommonComponents) -> TransformerTrainModuleConfig:
    if OPTIM_NAME == "adamw":
        optim = SkipStepAdamWConfig(
            lr=LR,
            weight_decay=0.1,
            betas=(0.9, 0.95),
            group_overrides=[
                OptimGroupOverride(params=["embeddings.weight"], opts=dict(weight_decay=0.0))
            ],
        )
    elif OPTIM_NAME == "muon":
        optim = MuonConfig(
            lr=LR,
            weight_decay=0.1,
            betas=(0.9, 0.95),
            adjust_lr=MuonAdjustLRStrategy.rms_norm,
        )
    else:
        raise ValueError(f"Unsupported {OPTIM_ENV}={OPTIM_NAME!r}; expected adamw|muon")

    if CP_DEGREE > 1:
        cp_config = (
            TransformerContextParallelConfig.ulysses(degree=CP_DEGREE)
            if ATTN_BACKEND == "flash_4"
            else TransformerContextParallelConfig.llama3(degree=CP_DEGREE, head_stride=4)
        )
    else:
        cp_config = None

    tp_config = TransformerTensorParallelConfig(degree=TP_DEGREE) if TP_DEGREE > 1 else None

    det_check = "none" if MODEL_NAME == "qwen3_5_27b" else "default"
    if AC_MODE == "full":
        ac_config = TransformerActivationCheckpointingConfig(
            mode=TransformerActivationCheckpointingMode.full,
            determinism_check=det_check,
        )
    elif AC_MODE == "selected_blocks":
        ac_config = TransformerActivationCheckpointingConfig(
            mode=TransformerActivationCheckpointingMode.selected_blocks,
            block_interval=AC_INTERVAL,
            determinism_check=det_check,
        )
    elif AC_MODE == "budget":
        ac_config = (
            TransformerActivationCheckpointingConfig(
                mode=TransformerActivationCheckpointingMode.budget,
                activation_memory_budget=AC_BUDGET,
                determinism_check=det_check,
            )
            if AC_BUDGET < 1.0
            else None
        )
    elif AC_MODE in ("none", "off"):
        ac_config = None
    else:
        raise ValueError(f"Unsupported {AC_MODE_ENV}={AC_MODE!r}; expected budget|full|selected_blocks|none")

    return TransformerTrainModuleConfig(
        rank_microbatch_size=RANK_MB_SEQS * common.max_sequence_length,
        max_sequence_length=common.max_sequence_length,
        optim=optim,
        compile_model=True,
        dp_config=TransformerDataParallelConfig(
            name=DataParallelType.hsdp,
            param_dtype=DType.bfloat16,
            reduce_dtype=DType.float32,
            wrapping_strategy=TransformerDataParallelWrappingStrategy.full,
            shard_degree=SHARD_DEGREE,
        ),
        tp_config=tp_config,
        cp_config=cp_config,
        ac_config=ac_config,
        float8_config=_build_float8_config(),
        z_loss_multiplier=1e-5,
        max_grad_norm=1.0,
        scheduler=ConstantWithWarmup(warmup=WARMUP_STEPS),
    )


def build_data_components(common: CommonComponents) -> DataComponents:
    if VARLEN_MODE == "vsl":
        # Use a fast-to-index 8-shard subset of Dolma 3.5 (>10B tokens) so VSL bucket
        # indexing finishes in seconds while still delivering shuffled step-to-step
        # variable sequence lengths (512..8192) at constant global token budget.
        all_paths, _ = Dolma3p5Mix.dolma3p5_14t.build(DOLMA_3P5_ROOT, TokenizerName.dolma2)
        vsl_tok = common.tokenizer.replace(bos_token_id=None)
        dataset_config = NumpyVSLDatasetConfig(
            paths=all_paths[:8],
            tokenizer=vsl_tok,
            work_dir=common.work_dir,
            min_sequence_length=512,
            max_sequence_length=common.max_sequence_length,
            vsl_curriculum=VSLCurriculumConfig(name=VSLCurriculumType.natural),
        )
    elif VARLEN_MODE == "docmask":
        dataset_config = NumpyFSLDatasetConfig.from_data_mix(
            Dolma3p5Mix.dolma3p5_14t,
            tokenizer=common.tokenizer,
            mix_base_dir=DOLMA_3P5_ROOT,
            work_dir=common.work_dir,
            sequence_length=common.max_sequence_length,
            max_target_sequence_length=max(8192, common.max_sequence_length),
            generate_doc_lengths=True,
        )
    elif VARLEN_MODE == "none":
        dataset_config = NumpyFSLDatasetConfig.from_data_mix(
            Dolma3p5Mix.dolma3p5_14t,
            tokenizer=common.tokenizer,
            mix_base_dir=DOLMA_3P5_ROOT,
            work_dir=common.work_dir,
            sequence_length=common.max_sequence_length,
            max_target_sequence_length=max(8192, common.max_sequence_length),
        )
    else:
        raise ValueError(f"Unsupported {VARLEN_ENV}={VARLEN_MODE!r}; expected none|vsl|docmask")
    data_loader_config = NumpyDataLoaderConfig(
        global_batch_size=common.global_batch_size, seed=DATA_SEED, num_workers=8
    )
    return DataComponents(dataset=dataset_config, data_loader=data_loader_config)


def build_trainer_config(common: CommonComponents) -> TrainerConfig:
    cancel_check_interval = 10
    run_dir = f"{OUTPUT_ROOT}/runs/{common.run_name}"
    if RESUME_ENABLED:
        load_path = None
        load_strategy = LoadStrategy.if_available
        load_trainer_state = True
        load_optim_state = True
    elif LOAD_PATH is not None:
        load_path = LOAD_PATH
        load_strategy = LoadStrategy.always
        load_trainer_state = False
        load_optim_state = False
    else:
        load_path = None
        load_strategy = LoadStrategy.never
        load_trainer_state = False
        load_optim_state = False

    trainer = (
        TrainerConfig(
            save_folder=f"{run_dir}/checkpoints",
            work_dir=f"/tmp/olmo-tune-{common.run_name}/work" if TUNE_MODE else f"{run_dir}/work",
            save_overwrite=True,
            load_path=load_path,
            load_strategy=load_strategy,
            load_trainer_state=load_trainer_state,
            load_optim_state=load_optim_state,
            no_checkpoints=False,
            metrics_collect_interval=1 if TUNE_MODE else 10,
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
                group="olmo3-32b-power-v7",
                entity="ai2-llm",
                project="olmo-energy-poc",
                enabled=WANDB_ENABLED,
                cancel_check_interval=cancel_check_interval,
            ),
        )
    )

    if EVAL_INTERVAL > 0 and CP_DEGREE == 1:
        trainer = trainer.with_callback(
            "lm_evaluator",
            LMEvaluatorCallbackConfig(
                eval_dataset=NumpyPaddedFSLDatasetConfig.from_data_mix(
                    DataMix.v3_small_ppl_validation,
                    mix_base_dir=EVAL_DATA_ROOT,
                    sequence_length=common.max_sequence_length,
                    tokenizer=common.tokenizer,
                    work_dir=f"{OUTPUT_ROOT}/dataset-cache",
                ),
                eval_interval=EVAL_INTERVAL,
                eval_duration=Duration.steps(EVAL_BATCHES),
                log_interval=4,
            ),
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
        ac_tag = f"ac{AC_BUDGET}" if AC_MODE == "budget" else f"ac_{AC_MODE}{'' if AC_MODE != 'selected_blocks' else AC_INTERVAL}"
        trainer = trainer.with_callback(
            "tune_stats",
            TuneStatsCallback(
                warmup_steps=5,
                model_label=f"{MODEL_NAME}-seq{SEQUENCE_LENGTH}-cp{CP_DEGREE}-{ac_tag}-mb{RANK_MB_SEQS}-{FP8_MODE}",
            ),
        )
    elif telemetry_mode() != "off":
        family_map = {
            "olmo3_32b": "olmo3_32B",
            "qwen3_32b": "qwen3_32B",
            "qwen3_5_27b": "qwen3_5_27B",
            "llama3_70b": "llama3_70B",
        }
        extra_meta = {
            "model_family": family_map[MODEL_NAME],
            "num_nodes": NUM_NODES,
            "fp8_mode": FP8_MODE,
            "optim_name": OPTIM_NAME,
            "cp_degree": CP_DEGREE,
            "tp_degree": TP_DEGREE,
            "ac_mode": AC_MODE,
            "ac_budget": AC_BUDGET,
            "ac_interval": AC_INTERVAL if AC_MODE == "selected_blocks" else None,
            "shard_degree": SHARD_DEGREE,
            "varlen_mode": VARLEN_MODE,
            "eval_interval": EVAL_INTERVAL,
            "eval_batches": EVAL_BATCHES if EVAL_INTERVAL > 0 else 0,
            "no_checkpoints": NO_CHECKPOINTS,
            "load_path": LOAD_PATH,
            "pretrained_init": bool(LOAD_PATH),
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

    extra_setup_cmds = []
    if OPTIM_NAME == "muon":
        extra_setup_cmds.append(
            f'(python -c "import dion" 2>/dev/null || pip install -q --no-deps "{DION_GIT_SPEC}")'
        )
    if FP8_MODE not in ("none", "0", "off", "bf16"):
        extra_setup_cmds.append(
            '(python -c "import torchao" 2>/dev/null || pip install -q --no-deps "torchao==0.15.0")'
        )
    if MODEL_NAME == "qwen3_5_27b":
        extra_setup_cmds.append(
            '(python -c "import fla" 2>/dev/null || pip install -q --no-deps "flash-linear-attention==0.5.2")'
        )
    if extra_setup_cmds:
        joined = " && ".join(extra_setup_cmds)
        config.launch.post_setup = (
            f"{{ {config.launch.post_setup}; }} && {joined}" if config.launch.post_setup else joined
        )

    env = {e.name: e for e in config.launch.env_vars}
    for k, v in (
        (NUM_NODES_ENV, str(NUM_NODES)),
        (GPUS_PER_NODE_ENV, str(GPUS_PER_NODE)),
        (MAX_STEPS_ENV, str(MAX_STEPS)),
        (SAVE_INTERVAL_ENV, str(SAVE_INTERVAL)),
        (SAVE_ASYNC_ENV, "1" if SAVE_ASYNC else "0"),
        (NO_CHECKPOINTS_ENV, "1" if NO_CHECKPOINTS else "0"),
        (EVAL_INTERVAL_ENV, str(EVAL_INTERVAL)),
        (EVAL_BATCHES_ENV, str(EVAL_BATCHES)),
        (FP8_ENV, FP8_MODE),
        (OPTIM_ENV, OPTIM_NAME),
        (CP_DEGREE_ENV, str(CP_DEGREE)),
        (SEQ_LEN_ENV, str(SEQUENCE_LENGTH)),
        (AC_BUDGET_ENV, str(AC_BUDGET)),
        (AC_MODE_ENV, AC_MODE),
        (AC_INTERVAL_ENV, str(AC_INTERVAL)),
        (SHARD_DEGREE_ENV, str(SHARD_DEGREE)),
        (GLOBAL_BATCH_SEQS_ENV, str(GLOBAL_BATCH_SEQS)),
        (RANK_MB_SEQS_ENV, str(RANK_MB_SEQS)),
        (ATTN_BACKEND_ENV, ATTN_BACKEND),
        (LOSS_IMPL_ENV, LOSS_IMPL),
        (BEAKER_IMAGE_ENV, BEAKER_IMAGE),
        (PROFILER_ENV, "1" if PROFILER_ENABLED else "0"),
        (WANDB_ENV, "1" if WANDB_ENABLED else "0"),
        (MODEL_ENV, MODEL_NAME),
        (VARLEN_ENV, VARLEN_MODE),
        (TP_DEGREE_ENV, str(TP_DEGREE)),
        (RESUME_ENV, "1" if RESUME_ENABLED else "0"),
        (LOAD_PATH_ENV, LOAD_PATH or ""),
        ("POWER_TELEMETRY_CLEANUP_CKPTS", os.environ.get("POWER_TELEMETRY_CLEANUP_CKPTS", "1")),
        (SIDECAR_ENV, "1" if SIDECAR_ENABLED else "0"),
        (TUNE_MODE_ENV, "1" if TUNE_MODE else "0"),
        (MIN_RUNTIME_ENV, MIN_RUNTIME),
    ):
        env[k] = BeakerEnvVar(name=k, value=v)
    config.launch.env_vars = list(env.values())

    if SIDECAR_ENABLED and not TUNE_MODE:
        configure_launch_telemetry(config.launch, telemetry_dir)


if __name__ == "__main__":
    if TP_DEGREE > 1:
        # PyTorch 2.13 Inductor min-cut budget AC partitioner encounters ProcessGroup
        # FakeScriptObject primals inside DTensor TP graphs; treat those non-tensor
        # handles as zero activation footprint.
        import torch

        if hasattr(torch, "_functorch") and hasattr(torch._functorch, "config"):
            torch._functorch.config.unsafe_treat_script_objects_as_zero_size = True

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
