"""
OLMo-hybrid 7B (3:1 Gated DeltaNet + Attention) instrumented for Schema 6 power & systems telemetry.

Follows the official OLMo-hybrid-7B architecture (3 GDN layers per 1 attention layer, REMOVE_HEADS=2
to match OLMo3-7B params/TPS), training from fresh init on Dolma 3.5 14T with HSDP and async ckpt.

Launch on Beaker::

    POWER_TELEMETRY_MODE=tier1 POWER_HYB_NUM_NODES=2 POWER_HYB_MAX_STEPS=180 \\
        python src/scripts/telemetry/olmo_hybrid_power_run.py launch RUN_NAME ai2/holmes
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
    configure_launch_telemetry,
    telemetry_mode,
)

from olmo_core.config import DType
from olmo_core.data import (
    DataMixBase,
    NumpyDataLoaderConfig,
    NumpyFSLDatasetConfig,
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
from olmo_core.nn.attention import AttentionBackendName, AttentionConfig
from olmo_core.nn.attention.recurrent import GatedDeltaNetConfig
from olmo_core.nn.lm_head import LMLossImplementation
from olmo_core.nn.transformer import TransformerConfig
from olmo_core.nn.transformer.config import TransformerBlockConfig
from olmo_core.optim import ConstantWithWarmup, OptimGroupOverride, SkipStepAdamWConfig
from olmo_core.train import Duration, LoadStrategy, TrainerConfig
from olmo_core.train.callbacks import (
    CheckpointerCallback,
    ProfilerCallback,
    WandBCallback,
)
from olmo_core.train.train_module import (
    TransformerDataParallelConfig,
    TransformerDataParallelWrappingStrategy,
    TransformerTrainModuleConfig,
)

NUM_NODES_ENV = "POWER_HYB_NUM_NODES"
MAX_STEPS_ENV = "POWER_HYB_MAX_STEPS"
SAVE_INTERVAL_ENV = "POWER_HYB_SAVE_INTERVAL"
SAVE_ASYNC_ENV = "POWER_HYB_SAVE_ASYNC"
NO_CHECKPOINTS_ENV = "POWER_HYB_NO_CHECKPOINTS"
GLOBAL_BATCH_SEQS_ENV = "POWER_HYB_GLOBAL_BATCH_SEQS"
RANK_MB_SEQS_ENV = "POWER_HYB_RANK_MB_SEQS"
ATTN_BACKEND_ENV = "POWER_HYB_ATTN_BACKEND"
LOSS_IMPL_ENV = "POWER_HYB_LOSS_IMPL"
BEAKER_IMAGE_ENV = "POWER_HYB_BEAKER_IMAGE"
PROFILER_ENV = "POWER_HYB_PROFILER"
WANDB_ENV = "POWER_HYB_WANDB"

NUM_NODES = int(os.environ.get(NUM_NODES_ENV, "2"))
MAX_STEPS = int(os.environ.get(MAX_STEPS_ENV, "180"))
SAVE_INTERVAL = int(os.environ.get(SAVE_INTERVAL_ENV, "60"))
SAVE_ASYNC = os.environ.get(SAVE_ASYNC_ENV, "1") == "1"
NO_CHECKPOINTS = os.environ.get(NO_CHECKPOINTS_ENV, "0") == "1"
ATTN_BACKEND = os.environ.get(ATTN_BACKEND_ENV, "flash_4").strip().lower()
LOSS_IMPL = os.environ.get(LOSS_IMPL_ENV, "default").strip().lower()
PROFILER_ENABLED = os.environ.get(PROFILER_ENV, "1") != "0"
WANDB_ENABLED = os.environ.get(WANDB_ENV, "0") != "0"

SEQUENCE_LENGTH = 8192
REMOVE_HEADS = 2
GLOBAL_BATCH_SEQS = int(os.environ.get(GLOBAL_BATCH_SEQS_ENV, str(128 * NUM_NODES)))
GLOBAL_BATCH_SIZE = GLOBAL_BATCH_SEQS * SEQUENCE_LENGTH
RANK_MB_SEQS = int(os.environ.get(RANK_MB_SEQS_ENV, "4"))

LR = 3e-4
WARMUP_STEPS = 20

OUTPUT_ROOT = "/weka/oe-adapt-default/jacobm/olmo-energy-data"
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


def build_model_config(common: CommonComponents) -> TransformerConfig:
    cfg = TransformerConfig.olmo3_7B(
        vocab_size=common.tokenizer.padded_vocab_size(),
        attn_backend=AttentionBackendName(ATTN_BACKEND),
    )
    assert isinstance(cfg.block, TransformerBlockConfig)
    assert isinstance(cfg.block.sequence_mixer, AttentionConfig)

    cfg.d_model -= REMOVE_HEADS * 128
    num_heads = cfg.block.sequence_mixer.n_heads - REMOVE_HEADS
    cfg.block.sequence_mixer.n_heads = num_heads
    assert cfg.d_model / num_heads == 128

    attn_block = cfg.block
    gdn_block = attn_block.replace(
        sequence_mixer=GatedDeltaNetConfig(
            n_heads=num_heads,
            head_dim=int(0.75 * cfg.d_model / num_heads),
            allow_neg_eigval=True,
        ),
    )
    cfg.block = {"gdn": gdn_block, "attn": attn_block}
    cfg.block_pattern = ["gdn", "gdn", "gdn", "attn"]
    assert cfg.n_layers % len(cfg.block_pattern) == 0
    cfg.lm_head.loss_implementation = LMLossImplementation(LOSS_IMPL)
    return cfg


def build_train_module_config(common: CommonComponents) -> TransformerTrainModuleConfig:
    return TransformerTrainModuleConfig(
        rank_microbatch_size=RANK_MB_SEQS * common.max_sequence_length,
        max_sequence_length=common.max_sequence_length,
        optim=SkipStepAdamWConfig(
            lr=LR,
            weight_decay=0.1,
            betas=(0.9, 0.95),
            group_overrides=[
                OptimGroupOverride(params=["embeddings.weight"], opts=dict(weight_decay=0.0))
            ],
        ),
        compile_model=True,
        dp_config=TransformerDataParallelConfig(
            name=DataParallelType.hsdp,
            param_dtype=DType.bfloat16,
            reduce_dtype=DType.float32,
            wrapping_strategy=TransformerDataParallelWrappingStrategy.blocks,
        ),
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

    trainer = (
        TrainerConfig(
            save_folder=f"{run_dir}/checkpoints",
            work_dir=f"{run_dir}/work",
            save_overwrite=True,
            load_path=None,
            load_strategy=LoadStrategy.never,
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
                group="olmo-hybrid-7b-power-v7",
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
                ranks="all",
            ),
        )

    if telemetry_mode() != "off":
        extra_meta = {
            "model_family": "olmo_hybrid_7B",
            "num_nodes": NUM_NODES,
            "block_pattern": "gdn:gdn:gdn:attn",
            "no_checkpoints": NO_CHECKPOINTS,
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

    telemetry_dir = f"{OUTPUT_ROOT}/runs/{config.run_name}/telemetry"
    if config.launch is None:
        return
    config.launch.priority = "urgent"
    config.launch.budget = "ai2/oe-other"
    config.launch.min_runtime = "1h"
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

    fla_cmd = 'python -c "import fla" 2>/dev/null || pip install -q --no-deps "flash-linear-attention==0.5.2"'
    config.launch.post_setup = (
        f"({config.launch.post_setup}) && {fla_cmd}" if config.launch.post_setup else fla_cmd
    )

    env = {e.name: e for e in config.launch.env_vars}
    for k, v in (
        (NUM_NODES_ENV, str(NUM_NODES)),
        (MAX_STEPS_ENV, str(MAX_STEPS)),
        (SAVE_INTERVAL_ENV, str(SAVE_INTERVAL)),
        (SAVE_ASYNC_ENV, "1" if SAVE_ASYNC else "0"),
        (NO_CHECKPOINTS_ENV, "1" if NO_CHECKPOINTS else "0"),
        (GLOBAL_BATCH_SEQS_ENV, str(GLOBAL_BATCH_SEQS)),
        (RANK_MB_SEQS_ENV, str(RANK_MB_SEQS)),
        (ATTN_BACKEND_ENV, ATTN_BACKEND),
        (LOSS_IMPL_ENV, LOSS_IMPL),
        (BEAKER_IMAGE_ENV, BEAKER_IMAGE),
        (PROFILER_ENV, "1" if PROFILER_ENABLED else "0"),
        (WANDB_ENV, "1" if WANDB_ENABLED else "0"),
    ):
        env[k] = BeakerEnvVar(name=k, value=v)
    config.launch.env_vars = list(env.values())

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
