"""
OLMo 3 7B continued pretraining instrumented for Schema 5 sub-second power & systems telemetry.

Starts from a converted OLMo 3 7B stage-1 checkpoint and trains on the Dolma 3.5 14T mix.
Telemetry is wired via :mod:`timeline_callback`:

* ``power_sampler.py`` runs as a separate, pinned, low-priority sidecar process on each node
  (50 Hz GPU power ring buffer, 10 Hz HBM power / clocks / throttling / energy, 2 Hz expanded GPM,
  20 Hz InfiniBand + congestion wait + host counters, 4 Hz procio, 1 Hz temps / IB errors / cpufreq).
* :class:`~timeline_callback.PowerTimelineCallback` records Tier 1 phase markers (steps,
  microbatches, LM head fwd/bwd, optimizer sub-phases, checkpoints, evals, GC, metrics) and
  periodically drains Tier 2 PyTorch NCCL Flight Recorder collectives without adding CUDA syncs
  or ``torch.compile`` graph breaks.

Launch on Beaker::

    python src/scripts/telemetry/olmo3_7b_power_poc.py launch RUN_NAME ai2/holmes [OVERRIDES...]

Environment toggles (forwarded to the job automatically in :func:`finalize_config`):

* ``POWER_TELEMETRY_MODE``: ``full`` (default) | ``tier1`` | ``off``
* ``POWER_POC_SIDECAR``: ``1`` (default) | ``0``
* ``POWER_POC_NUM_NODES``: integer node count (default ``1``)
* ``POWER_POC_SAVE_ASYNC``: ``0`` (default, sync) | ``1`` (async)
* ``POWER_POC_NO_CHECKPOINTS``: ``0`` (default) | ``1`` (disable checkpointing)
* ``POWER_POC_MAX_STEPS``: integer steps (default ``220``)
* ``POWER_POC_SAVE_INTERVAL``: integer steps between checkpoints (default ``75``)
* ``POWER_POC_EVAL_INTERVAL``: integer steps between in-loop LM evals (default ``0``, disabled)
* ``POWER_POC_EVAL_BATCHES``: max batches per in-loop eval (default ``12``)
* ``POWER_POC_LOSS_IMPL``: ``default`` (default) | ``fused_linear``
* ``POWER_POC_DP_TYPE``: ``hsdp`` (default) | ``ddp``
* ``POWER_POC_ATTN_BACKEND``: ``flash_4`` (default for B300) | ``flash_2`` (for H100)
* ``POWER_POC_BEAKER_IMAGE``: override Beaker image (defaults to cu130 FA4 image)
* ``POWER_POC_PROFILER``: ``1`` (default, final 2 active steps) | ``0``
* ``POWER_POC_WANDB``: ``1`` (default) | ``0``
* ``POWER_POC_COMPILE``: ``1`` (default) | ``0`` (disable ``torch.compile``)
"""

from __future__ import annotations

import json
import math
import os
import sys
from functools import partial
from pathlib import Path
from typing import List, Tuple

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from timeline_callback import (
    FR_BUFFER_SIZE_ENV,
    FR_INTERVAL_ENV,
    FR_RANKS_ENV,
    SIDECAR_ENV,
    TELEMETRY_DIR_ENV,
    TELEMETRY_MODE_ENV,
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
    TokenizerName,
)
from olmo_core.distributed.parallel import DataParallelType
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
from olmo_core.nn.attention import (
    AttentionBackendName,
    AttentionConfig,
    AttentionType,
    GateConfig,
    GateGranularity,
)
from olmo_core.nn.attention.recurrent import GatedDeltaNetConfig
from olmo_core.nn.feed_forward import FeedForwardConfig
from olmo_core.nn.layer_norm import LayerNormConfig, LayerNormType
from olmo_core.nn.lm_head import LMHeadConfig, LMLossImplementation
from olmo_core.nn.transformer import (
    TransformerActivationCheckpointingMode,
    TransformerBlockConfig,
    TransformerBlockType,
    TransformerConfig,
)
from olmo_core.optim import ConstantWithWarmup, OptimGroupOverride, SkipStepAdamWConfig
from olmo_core.train import Duration, LoadStrategy, TrainerConfig
from olmo_core.train.callbacks import (
    CheckpointerCallback,
    LMEvaluatorCallbackConfig,
    ProfilerCallback,
    WandBCallback,
)
from olmo_core.train.train_module import (
    TransformerActivationCheckpointingConfig,
    TransformerDataParallelConfig,
    TransformerDataParallelWrappingStrategy,
    TransformerTrainModuleConfig,
)

NUM_NODES_ENV = "POWER_POC_NUM_NODES"
SAVE_ASYNC_ENV = "POWER_POC_SAVE_ASYNC"
NO_CHECKPOINTS_ENV = "POWER_POC_NO_CHECKPOINTS"
MAX_STEPS_ENV = "POWER_POC_MAX_STEPS"
SAVE_INTERVAL_ENV = "POWER_POC_SAVE_INTERVAL"
EVAL_INTERVAL_ENV = "POWER_POC_EVAL_INTERVAL"
EVAL_BATCHES_ENV = "POWER_POC_EVAL_BATCHES"
LOSS_IMPL_ENV = "POWER_POC_LOSS_IMPL"
DP_TYPE_ENV = "POWER_POC_DP_TYPE"
ATTN_BACKEND_ENV = "POWER_POC_ATTN_BACKEND"
BEAKER_IMAGE_ENV = "POWER_POC_BEAKER_IMAGE"
PROFILER_ENV = "POWER_POC_PROFILER"
WANDB_ENV = "POWER_POC_WANDB"
RANK_MB_SEQS_ENV = "POWER_POC_RANK_MB_SEQS"
GLOBAL_BATCH_SEQS_ENV = "POWER_POC_GLOBAL_BATCH_SEQS"
RESUME_ENV = "POWER_POC_RESUME"
LOAD_CHECKPOINT_ENV = "POWER_POC_LOAD_CHECKPOINT"
COMPILE_ENV = "POWER_POC_COMPILE"
MODEL_ENV = "POWER_POC_MODEL"
AC_BUDGET_ENV = "POWER_POC_AC_BUDGET"
TUNE_MODE_ENV = "POWER_POC_TUNE_MODE"
MIN_RUNTIME_ENV = "POWER_POC_MIN_RUNTIME"

MODEL_NAME = os.environ.get(MODEL_ENV, "olmo3_7b").strip().lower()
TUNE_MODE = os.environ.get(TUNE_MODE_ENV, "0") == "1"
NUM_NODES = int(os.environ.get(NUM_NODES_ENV, "1"))
SAVE_ASYNC = os.environ.get(SAVE_ASYNC_ENV, "1") == "1"
NO_CHECKPOINTS = True if TUNE_MODE else (os.environ.get(NO_CHECKPOINTS_ENV, "0") == "1")
MAX_STEPS = int(os.environ.get(MAX_STEPS_ENV, "20" if TUNE_MODE else "220"))
SAVE_INTERVAL = int(os.environ.get(SAVE_INTERVAL_ENV, "75"))
EVAL_INTERVAL = 0 if TUNE_MODE else int(os.environ.get(EVAL_INTERVAL_ENV, "0"))
EVAL_BATCHES = int(os.environ.get(EVAL_BATCHES_ENV, "12"))
LOSS_IMPL = os.environ.get(LOSS_IMPL_ENV, "default").strip().lower()
DP_TYPE = os.environ.get(DP_TYPE_ENV, "hsdp").strip().lower()
ATTN_BACKEND = os.environ.get(ATTN_BACKEND_ENV, "flash_4").strip().lower()
PROFILER_ENABLED = False if TUNE_MODE else (os.environ.get(PROFILER_ENV, "1") != "0")
WANDB_ENABLED = False if TUNE_MODE else (os.environ.get(WANDB_ENV, "0") != "0")
RESUME_RUN = os.environ.get(RESUME_ENV, "0") == "1"
COMPILE_MODEL = os.environ.get(COMPILE_ENV, "1") != "0"
AC_BUDGET = float(os.environ.get(AC_BUDGET_ENV, "1.0"))
MIN_RUNTIME = os.environ.get(MIN_RUNTIME_ENV, "30m" if TUNE_MODE else "2h")

SEQUENCE_LENGTH = 8192
# 16 sequences per GPU per step (128 sequences, ~1M tokens, per 8-GPU node) unless overridden.
GLOBAL_BATCH_SEQS = int(os.environ.get(GLOBAL_BATCH_SEQS_ENV, str(128 * NUM_NODES)))
GLOBAL_BATCH_SIZE = GLOBAL_BATCH_SEQS * SEQUENCE_LENGTH
# 4 sequences per microbatch -> 4 microbatches per step on B300 (override to 2 on H100 if needed).
RANK_MICROBATCH_SEQUENCES = int(os.environ.get(RANK_MB_SEQS_ENV, "4"))
LR = 1e-4
WARMUP_STEPS = 50

PROJECT_DIR = "/weka/oe-training-default/jacobm/olmo-energy-data"
LOAD_PATH = f"{PROJECT_DIR}/checkpoints/olmo-core/Olmo-3-1025-7B-stage1-step1000000/model_and_optim"
OUTPUT_ROOT = "/weka/oe-adapt-default/jacobm/olmo-energy-data"
DATA_SEED = 928_543_231
DOLMA_3P5_ROOT = "/weka/dolma-3p5/ai2-llm"
EVAL_DATA_ROOT = "/weka/oe-training-default/ai2-llm"
BEAKER_IMAGE = os.environ.get(
    BEAKER_IMAGE_ENV, "akshitab/olmo-core-tch2130cu130-fa4-rma-2026-09-11"
)
WORKSPACE = "ai2/olmo3p5-training"


class Dolma3p5Mix(DataMixBase):
    """
    The Dolma 3.5 14T pretraining mix, materialized under the dolma2 tokenizer.
    """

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
    if MODEL_NAME == "olmo3_7b":
        cfg = TransformerConfig.olmo3_7B(
            vocab_size=common.tokenizer.padded_vocab_size(),
            attn_backend=AttentionBackendName(ATTN_BACKEND),
        )
        cfg.lm_head.loss_implementation = LMLossImplementation(LOSS_IMPL)
        return cfg
    if MODEL_NAME == "olmicro_2p7b":
        # Exact public architecture of allenai/olmicro-2.7b-base:
        # 30L peri-norm hybrid (24 GatedDeltaNet + 6 NoPE full attention, 4:1),
        # d_model=1536, intermediate_size=12288, n_heads=16, n_kv_heads=8, head_dim=128,
        # GDN n_heads=16, n_v_heads=16, head_dim=128, expand_v=2.0, allow_neg_eigval=True,
        # conv_size=4, vocab_size=100352, untied embeddings with sqrt(d_model) scale + embedding_norm.
        d_model = 1536
        dtype = DType.float32
        layer_norm = LayerNormConfig(name=LayerNormType.rms, eps=1e-6, bias=False, dtype=dtype)
        gdn_block = TransformerBlockConfig(
            name=TransformerBlockType.peri_norm,
            sequence_mixer=GatedDeltaNetConfig(
                n_heads=16,
                n_v_heads=16,
                head_dim=128,
                expand_v=2.0,
                allow_neg_eigval=True,
                conv_size=4,
                conv_bias=False,
                norm_eps=1e-6,
                dtype=dtype,
            ),
            feed_forward=FeedForwardConfig(hidden_size=12288, bias=False, dtype=dtype),
            layer_norm=layer_norm,
        )
        attn_block = TransformerBlockConfig(
            name=TransformerBlockType.peri_norm,
            sequence_mixer=AttentionConfig(
                name=AttentionType.default,
                n_heads=16,
                n_kv_heads=8,
                head_dim=128,
                bias=False,
                rope=None,
                gate=GateConfig(granularity=GateGranularity.elementwise),
                qk_norm=layer_norm,
                use_head_qk_norm=True,
                backend=AttentionBackendName(ATTN_BACKEND),
                dtype=dtype,
            ),
            feed_forward=FeedForwardConfig(hidden_size=12288, bias=False, dtype=dtype),
            layer_norm=layer_norm,
        )
        return TransformerConfig(
            d_model=d_model,
            vocab_size=100_352,
            n_layers=30,
            block={"gdn": gdn_block, "attn": attn_block},
            block_pattern=["gdn", "gdn", "gdn", "gdn", "attn"],
            embed_scale=math.sqrt(d_model),
            embedding_norm=layer_norm,
            tie_word_embeddings=False,
            lm_head=LMHeadConfig(
                layer_norm=layer_norm,
                bias=False,
                dtype=dtype,
                loss_implementation=LMLossImplementation(LOSS_IMPL),
            ),
            dtype=dtype,
        )
    raise ValueError(f"Unsupported {MODEL_ENV}={MODEL_NAME!r}; expected olmo3_7b|olmicro_2p7b")


def build_train_module_config(common: CommonComponents) -> TransformerTrainModuleConfig:
    if DP_TYPE == "ddp":
        dp_config = TransformerDataParallelConfig(
            name=DataParallelType.ddp,
            param_dtype=DType.bfloat16,
            reduce_dtype=DType.float32,
        )
    elif DP_TYPE == "hsdp":
        dp_config = TransformerDataParallelConfig(
            name=DataParallelType.hsdp,
            param_dtype=DType.bfloat16,
            reduce_dtype=DType.float32,
            wrapping_strategy=TransformerDataParallelWrappingStrategy.blocks,
        )
    else:
        raise ValueError(f"Unsupported {DP_TYPE_ENV}={DP_TYPE!r}; expected 'hsdp' or 'ddp'")
    ac_config = (
        TransformerActivationCheckpointingConfig(
            mode=TransformerActivationCheckpointingMode.budget,
            activation_memory_budget=AC_BUDGET,
            determinism_check="none" if MODEL_NAME == "olmicro_2p7b" else "default",
        )
        if AC_BUDGET < 1.0
        else None
    )
    return TransformerTrainModuleConfig(
        rank_microbatch_size=RANK_MICROBATCH_SEQUENCES * common.max_sequence_length,
        max_sequence_length=common.max_sequence_length,
        optim=SkipStepAdamWConfig(
            lr=LR,
            weight_decay=0.1,
            betas=(0.9, 0.95),
            group_overrides=[
                OptimGroupOverride(params=["embeddings.weight"], opts=dict(weight_decay=0.0))
            ],
        ),
        compile_model=COMPILE_MODEL,
        dp_config=dp_config,
        ac_config=ac_config,
        float8_config=Float8Config(enabled=False),
        z_loss_multiplier=1e-5,
        max_grad_norm=1.0,
        scheduler=ConstantWithWarmup(warmup=WARMUP_STEPS),
    )


def build_data_components(common: CommonComponents) -> DataComponents:
    dataset_config = NumpyFSLDatasetConfig.from_data_mix(
        Dolma3p5Mix.dolma3p5_14t,
        tokenizer=common.tokenizer,
        mix_base_dir=DOLMA_3P5_ROOT,
        work_dir=common.work_dir,
        sequence_length=common.max_sequence_length,
        max_target_sequence_length=common.max_sequence_length,
    )
    data_loader_config = NumpyDataLoaderConfig(
        global_batch_size=common.global_batch_size, seed=DATA_SEED, num_workers=8
    )
    return DataComponents(dataset=dataset_config, data_loader=data_loader_config)


def build_trainer_config(common: CommonComponents) -> TrainerConfig:
    cancel_check_interval = 10
    run_dir = f"{OUTPUT_ROOT}/runs/{common.run_name}"
    if RESUME_RUN:
        load_path = None
        load_strategy = LoadStrategy.if_available
        load_trainer_state = True
        load_optim_state = True
    else:
        default_load = "0" if (MODEL_NAME != "olmo3_7b" or TUNE_MODE) else "1"
        load_path = None if os.environ.get(LOAD_CHECKPOINT_ENV, default_load) == "0" else LOAD_PATH
        load_strategy = LoadStrategy.never if load_path is None else LoadStrategy.always
        load_trainer_state = False
        load_optim_state = False

    trainer = (
        TrainerConfig(
            save_folder=f"{run_dir}/checkpoints",
            work_dir=f"{run_dir}/work",
            save_overwrite=True,
            load_path=load_path,
            load_strategy=load_strategy,
            load_trainer_state=load_trainer_state,
            load_optim_state=load_optim_state,
            no_checkpoints=False,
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
                enabled=not NO_CHECKPOINTS,
            ),
        )
        .with_callback(
            "wandb",
            WandBCallback(
                name=common.run_name,
                group="olmo3-7b-power-v5",
                entity="ai2-llm",
                project="olmo-energy-poc",
                enabled=WANDB_ENABLED,
                cancel_check_interval=cancel_check_interval,
            ),
        )
    )

    if EVAL_INTERVAL > 0:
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

    # Place ProfilerCallback on the final 2 active steps (steps MAX_STEPS-2 and MAX_STEPS-1),
    # triggering trace export on pre_load_batch before the final step so all prior steady-state
    # steps remain completely unpolluted by profiler overhead or Chrome-trace gzip stalls.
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
            TuneStatsCallback(warmup_steps=5, model_label=MODEL_NAME),
        )
    elif telemetry_mode() != "off":
        extra_meta = {
            "model_family": "olmicro_2p7B" if MODEL_NAME == "olmicro_2p7b" else "olmo3_7B",
            "num_nodes": NUM_NODES,
            "ac_budget": AC_BUDGET,
            "eval_interval": EVAL_INTERVAL,
            "eval_batches": EVAL_BATCHES if EVAL_INTERVAL > 0 else 0,
            "no_checkpoints": NO_CHECKPOINTS,
            "compile_model": COMPILE_MODEL,
            "loss_impl": LOSS_IMPL,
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

    if MODEL_NAME == "olmicro_2p7b":
        fla_cmd = (
            'python -c "import fla" 2>/dev/null || '
            'pip install -q --no-deps "flash-linear-attention==0.5.2"'
        )
        config.launch.post_setup = (
            f"{{ {config.launch.post_setup}; }} && {{ {fla_cmd}; }}"
            if config.launch.post_setup
            else f"{{ {fla_cmd}; }}"
        )

    # Forward all script toggles into the remote container.
    env = {e.name: e for e in config.launch.env_vars}
    default_load = "0" if (MODEL_NAME != "olmo3_7b" or TUNE_MODE) else "1"
    for k, v in (
        (NUM_NODES_ENV, str(NUM_NODES)),
        (SAVE_ASYNC_ENV, "1" if SAVE_ASYNC else "0"),
        (NO_CHECKPOINTS_ENV, "1" if NO_CHECKPOINTS else "0"),
        (MAX_STEPS_ENV, str(MAX_STEPS)),
        (SAVE_INTERVAL_ENV, str(SAVE_INTERVAL)),
        (EVAL_INTERVAL_ENV, str(EVAL_INTERVAL)),
        (EVAL_BATCHES_ENV, str(EVAL_BATCHES)),
        (LOSS_IMPL_ENV, LOSS_IMPL),
        (DP_TYPE_ENV, DP_TYPE),
        (ATTN_BACKEND_ENV, ATTN_BACKEND),
        (BEAKER_IMAGE_ENV, BEAKER_IMAGE),
        (PROFILER_ENV, "1" if PROFILER_ENABLED else "0"),
        (WANDB_ENV, "1" if WANDB_ENABLED else "0"),
        (RANK_MB_SEQS_ENV, str(RANK_MICROBATCH_SEQUENCES)),
        (GLOBAL_BATCH_SEQS_ENV, str(GLOBAL_BATCH_SEQS)),
        (RESUME_ENV, "1" if RESUME_RUN else "0"),
        (LOAD_CHECKPOINT_ENV, os.environ.get(LOAD_CHECKPOINT_ENV, default_load)),
        (COMPILE_ENV, "1" if COMPILE_MODEL else "0"),
        (MODEL_ENV, MODEL_NAME),
        (AC_BUDGET_ENV, str(AC_BUDGET)),
        (TUNE_MODE_ENV, "1" if TUNE_MODE else "0"),
        (MIN_RUNTIME_ENV, MIN_RUNTIME),
    ):
        env[k] = BeakerEnvVar(name=k, value=v)
    config.launch.env_vars = list(env.values())

    if not TUNE_MODE:
        configure_launch_telemetry(
            config.launch,
            telemetry_dir,
            exclude_broken_bmc=(NUM_NODES == 1),
        )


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
