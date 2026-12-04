import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from olmo_core.config import Config
from olmo_core.data import NumpyFSLDatasetConfig, TokenizerConfig
from olmo_core.data.composable import InstanceSourceConfig
from olmo_core.data.multimodal.alignment import MultimodalMixtureConfig
from olmo_core.data.multimodal.mixture_data_loader import MixtureDataLoaderConfig
from olmo_core.data.multimodal.pixmo_cap import PixMoCapDatasetConfig
from olmo_core.data.multimodal.pretraining_replay import PretrainingReplayConfig
from olmo_core.data.source_mixture import (
    SourceMixtureConfig,
    SourceMixtureDatasetConfig,
    SourceMixtureList,
)
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.internal import (
    vision_alignment,
    vision_midtraining,
    vision_midtraining_data,
)
from olmo_core.internal.experiment import CliContext, SubCmd
from olmo_core.internal.vision_midtraining import (
    MixedMidtrainingExperimentConfig,
    build_config,
)
from olmo_core.launch.beaker import BeakerLaunchConfig
from olmo_core.nn.attention import AttentionConfig
from olmo_core.nn.ddp.block import OLMoDDPTransformerBlockConfig
from olmo_core.nn.lm_head import LMHeadConfig
from olmo_core.nn.moe.v2.router import MoERouterConfigV2
from olmo_core.nn.transformer import OLMoDDPModelConfig
from olmo_core.nn.vision import (
    Molmo2TokenIds,
    MultimodalLMConfig,
    VisionConnectorConfig,
    VisionEncoderConfig,
)
from olmo_core.optim import Scheduler
from olmo_core.train import Duration, LoadStrategy

OUR_HUB_CACHE = "/weka/oe-training-default/jasonr/hf-home/hub"
OUR_DATASETS_CACHE = "/weka/oe-training-default/jasonr/hf-home/datasets"
RUSTINS_DATASETS_CACHE = "/weka/oe-training-default/rustin/hf-cache/datasets"


@pytest.fixture
def mixed_recipe(tmp_path, monkeypatch):
    tokenizer = TokenizerConfig.dolma2()
    lm = OLMoDDPModelConfig(
        d_model=64,
        vocab_size=100352,
        n_layers=3,
        block=OLMoDDPTransformerBlockConfig(sequence_mixer=AttentionConfig(n_heads=4)),
        lm_head=LMHeadConfig(),
    )
    vision = VisionEncoderConfig()
    model = MultimodalLMConfig(
        lm=lm,
        vision=vision,
        connector=VisionConnectorConfig.from_vision_encoder(vision, output_dim=lm.d_model),
        image_patch_token_id=100280,
    )
    token_ids = Molmo2TokenIds(
        im_start_id=100278,
        im_end_id=100279,
        im_patch_id=100280,
        im_col_id=100281,
        low_res_im_start_id=100282,
        image_placeholder_id=100283,
        im_end_turn_id=100264,
    )
    revision = "5292e5d6c0f40b67cc765fe41bec991cf4345b5c"
    parent = tmp_path / "joint" / "step12000"
    parent.mkdir(parents=True)
    metadata = {
        "recipe": {"phase": "joint"},
        "model": model.as_config_dict(),
        "dataset": {"tokenizer": tokenizer.as_config_dict(), "tokenizer_revision": revision},
    }
    (parent / "config.json").write_text(json.dumps(metadata))
    monkeypatch.setattr(
        MultimodalMixtureConfig, "build_tokenizer", Mock(return_value=(tokenizer, token_ids))
    )

    def visual_sources(sequence_length=8192, max_crops=8, **kwargs):
        return {
            name: PixMoCapDatasetConfig(
                dataset_path=f"{tmp_path}/{name}",
                max_sequence_length=sequence_length,
                max_crops=max_crops,
            )
            for name in vision_midtraining_data.DEFAULT_VISUAL_MEAN_LOSS_WEIGHTS
        }

    monkeypatch.setattr(vision_midtraining, "build_visual_sources", visual_sources)

    def build(*overrides):
        return build_config(
            CliContext(
                script="src/scripts/train/Mixed-Midtraining.py",
                cmd=SubCmd.dry_run,
                run_name="mixed-test",
                cluster="local",
                overrides=[
                    f"--recipe.parent_checkpoint={parent}",
                    f"--recipe.output_root={tmp_path}/outputs",
                    f"--recipe.work_dir={tmp_path}/cache",
                    *overrides,
                ],
            )
        )

    return SimpleNamespace(
        build=build, parent=parent, metadata=metadata, model=model, tokenizer=tokenizer
    )


def test_mixed_recipe_defaults_and_roundtrip(mixed_recipe):
    config = mixed_recipe.build()
    # ``as_config_dict`` omits the ``None`` launch of a local run; it is restored explicitly.
    restored = MixedMidtrainingExperimentConfig.from_dict(
        {"launch": None, **config.as_config_dict()}
    )
    assert restored == config
    assert config.recipe.text_loss_share == 0.9
    assert config.recipe.hf_datasets_cache_dir == RUSTINS_DATASETS_CACHE
    assert config.launch is None
    assert config.dataset.target_loss_mass["text_midtraining"] == 0.9
    assert len(config.dataset.sources) == 9
    assert config.train_module.source_loss_mass_targets == config.dataset.target_loss_mass
    assert config.data_loader.global_batch_size == 1048576
    assert config.data_loader.sequence_length == config.train_module.max_sequence_length == 8192
    assert config.train_module.rank_microbatch_size == 16384
    assert config.data_loader.global_batch_size // (16 * 16384) == 4
    assert config.data_loader.pack and config.data_loader.pack_buffer_size == 48
    assert config.data_loader.pack_max_crops == 64
    assert config.data_loader.source_groups is None
    assert config.data_loader.group_sequence_quotas is None
    assert config.train_module.loss_group_weights is None
    assert config.data_loader.prefetch_workers == 8
    assert config.data_loader.max_consecutive_data_errors == 0
    assert config.data_loader.max_total_data_errors == 0
    assert config.trainer.max_duration.value == 50000297984
    assert config.trainer.max_duration.unit == "tokens"
    assert config.trainer.load_path == str(mixed_recipe.parent)
    assert config.trainer.load_strategy == LoadStrategy.always
    assert config.trainer.load_optim_state is False
    assert config.trainer.load_trainer_state is False
    assert not config.trainer.save_overwrite


@pytest.mark.parametrize("text_loss_share", [0.9, 1.0])
def test_step_zero_resume_does_not_resave_checkpoint(mixed_recipe, monkeypatch, text_loss_share):
    config = mixed_recipe.build(f"--recipe.text_loss_share={text_loss_share}")
    callback = config.trainer.callbacks["checkpointer"]
    trainer = Mock(global_step=0, checkpoint_loaded=True, save_folder=config.trainer.save_folder)
    path = f"{trainer.save_folder}/step0"
    trainer.checkpointer.find_checkpoints.return_value = [(0, path)]
    callback.trainer = trainer
    monkeypatch.setattr("olmo_core.train.callbacks.checkpointer.is_distributed", lambda: False)
    monkeypatch.setattr("olmo_core.train.callbacks.checkpointer.get_rank", lambda: 0)
    monkeypatch.setattr("olmo_core.train.callbacks.checkpointer.broadcast_object", lambda x: x)

    callback.pre_train()

    trainer.save_checkpoint.assert_not_called()
    trainer.save_checkpoint_async.assert_not_called()
    assert callback._checkpoints == [path]


@pytest.mark.parametrize("text_loss_share", [0.9, 1.0])
def test_checkpoint_loading_cannot_be_disabled(mixed_recipe, text_loss_share):
    with pytest.raises(OLMoConfigurationError, match="trainer.no_checkpoints"):
        mixed_recipe.build(
            f"--recipe.text_loss_share={text_loss_share}", "--trainer.no_checkpoints=true"
        )


@pytest.mark.parametrize("text_loss_share", [0.9, 1.0])
def test_checkpoint_writes_can_be_disabled(mixed_recipe, text_loss_share):
    config = mixed_recipe.build(
        f"--recipe.text_loss_share={text_loss_share}",
        "--trainer.callbacks.checkpointer.enabled=false",
    )
    assert config.trainer.callbacks["checkpointer"].enabled is False
    assert config.trainer.no_checkpoints is False
    assert config.trainer.load_path == str(mixed_recipe.parent)
    assert config.trainer.load_strategy == LoadStrategy.always
    assert config.trainer.load_optim_state is False
    assert config.trainer.load_trainer_state is False


def test_mixed_packing_override_preserves_loss_allocation(mixed_recipe):
    config = mixed_recipe.build()
    smaller_packs = mixed_recipe.build("--data_loader.pack_max_crops=16")
    assert smaller_packs.data_loader.pack_max_crops == 16
    assert smaller_packs.dataset == config.dataset
    assert smaller_packs.train_module == config.train_module


def test_hard_stop_preserves_full_schedule_and_resume_configuration(mixed_recipe):
    first = mixed_recipe.build(
        '--trainer.hard_stop={"value":50,"unit":"steps"}',
        "--trainer.callbacks.checkpointer.fixed_steps=[50]",
    )
    continued = mixed_recipe.build(
        '--trainer.hard_stop={"value":500,"unit":"steps"}',
        "--trainer.callbacks.checkpointer.fixed_steps=[50]",
    )
    assert first.trainer.hard_stop.value == 50
    assert continued.trainer.hard_stop.value == 500
    assert first.trainer.max_duration == continued.trainer.max_duration
    assert continued.trainer.max_duration.value == 50_000_297_984
    assert first.train_module.scheduler == continued.train_module.scheduler
    assert first.dataset == continued.dataset
    assert first.data_loader == continued.data_loader
    assert first.trainer.save_folder == continued.trainer.save_folder
    assert first.trainer.load_path == continued.trainer.load_path
    assert continued.trainer.callbacks["checkpointer"].fixed_steps == [50]


def test_mixed_recipe_keeps_explicit_61_source_text_allocation(mixed_recipe, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Config construction must not allocate sources or open training arrays")

    monkeypatch.setattr(SourceMixtureDatasetConfig, "build", forbidden)
    monkeypatch.setattr(NumpyFSLDatasetConfig, "build", forbidden)
    monkeypatch.setattr(PretrainingReplayConfig, "build", forbidden)
    monkeypatch.setattr(SourceMixtureConfig, "resolved_paths", property(forbidden))
    config = mixed_recipe.build()
    replay = config.dataset.sources["text_midtraining"]
    assert isinstance(replay, PretrainingReplayConfig)
    assert replay.checkpoint is None and replay.split == "all"
    text = replay.dataset
    assert text.tokenizer == mixed_recipe.tokenizer
    assert text.sequence_length == text.max_target_sequence_length == 8192
    assert not text.generate_doc_lengths
    assert text.source_mixture_config.requested_tokens == 50000297984
    assert text.source_mixture_config.global_batch_size == 1048576
    assert text.source_mixture_config.seed == 1337
    source_list = text.source_mixture_config.source_list
    assert len(source_list.sources) == 61
    names = {source.source_name for source in source_list.sources}
    assert {"instruction-new-format", "flan"} <= names
    assert text.instance_filter_config.repetition_min_period == 1
    assert text.instance_filter_config.repetition_max_period == 13
    assert text.instance_filter_config.repetition_max_count == 32
    assert config.dataset.mean_loss_weight["text_midtraining"] == 8191


def test_t100_keeps_text_and_nonvision_optimization_without_visual_access(
    mixed_recipe, monkeypatch
):
    mixed = mixed_recipe.build()

    def forbidden(*args, **kwargs):
        pytest.fail("Text-only recipe must not construct or calibrate visual sources")

    monkeypatch.setattr(vision_midtraining, "build_visual_sources", forbidden)
    text = mixed_recipe.build("--recipe.text_loss_share=1")
    assert list(text.dataset.sources) == ["text_midtraining"]
    assert text.dataset.target_loss_mass == {"text_midtraining": 1.0}
    assert text.dataset.mean_loss_weight == {"text_midtraining": 8191}
    assert text.dataset.sources["text_midtraining"] == mixed.dataset.sources["text_midtraining"]
    assert text.data_loader == mixed.data_loader
    assert text.train_module.rank_microbatch_size == mixed.train_module.rank_microbatch_size
    assert text.model == mixed.model
    expected_optim = mixed.train_module.optim.copy()
    vision_group = next(g for g in expected_optim.group_overrides if g.params == ["*vision.*"])
    vision_group.opts["lr"] = 0.0
    assert text.train_module.optim == expected_optim
    assert text.train_module.scheduler == mixed.train_module.scheduler
    assert text.train_module.freeze_params == ["vision.*"]
    assert not text.train_module.vision_activation_checkpointing
    assert (
        MixedMidtrainingExperimentConfig.from_dict({"launch": None, **text.as_config_dict()})
        == text
    )


def test_mixed_recipe_preserves_parent_architecture_and_router(mixed_recipe):
    mixed_recipe.model.lm.block.routed_experts_router = MoERouterConfigV2(
        d_model=64, num_experts=8, top_k=2, lb_loss_weight=0.005, z_loss_weight=0.0002
    )
    mixed_recipe.metadata["model"] = mixed_recipe.model.as_config_dict()
    (mixed_recipe.parent / "config.json").write_text(json.dumps(mixed_recipe.metadata))
    config = mixed_recipe.build()
    parent = json.loads((mixed_recipe.parent / "config.json").read_text())
    assert parent == json.loads(json.dumps(mixed_recipe.metadata))
    assert config.model.lm.n_layers == mixed_recipe.model.lm.n_layers
    assert config.model.lm.d_model == mixed_recipe.model.lm.d_model
    assert config.model.connector == mixed_recipe.model.connector
    assert config.model.vision == mixed_recipe.model.vision
    assert (
        config.model.lm.block.routed_experts_router
        == mixed_recipe.model.lm.block.routed_experts_router
    )


@pytest.mark.parametrize("text_loss_share", [0.5, 0.9, 1.0])
def test_mixed_recipe_optimizer_contract(mixed_recipe, text_loss_share):
    config = mixed_recipe.build(f"--recipe.text_loss_share={text_loss_share}")
    module = config.train_module
    text_only = text_loss_share == 1.0
    assert module.freeze_params == (["vision.*"] if text_only else [])
    assert module.train_embedding_rows is None
    assert module.vision_activation_checkpointing is not text_only
    assert not module.connector_activation_checkpointing and module.response_logits_only
    assert module.ep_config.degree == 8 and module.compile_model
    assert module.optim.lr == 1e-5 and module.optim.weight_decay == 0.1
    assert module.optim.betas == (0.9, 0.95) and module.optim.eps == 1e-8
    assert module.optim.clip_grad_norm_by_scheduler_group
    assert module.optim.max_grad_norm == module.max_grad_norm == 1.0
    assert module.optim.sigma_factor == 12
    assert module.optim.group_overrides[0].params == ["*connector.*"]
    assert module.optim.group_overrides[0].opts == {
        "lr": 2e-5,
        "weight_decay": 0.0,
        "scheduler_name": "connector",
    }
    assert module.optim.group_overrides[1].opts == {
        "lr": 0.0 if text_only else 1e-6,
        "weight_decay": 0.0,
        "scheduler_name": "vision",
    }
    schedules = [module.scheduler.default, *module.scheduler.schedulers.values()]
    for schedule in schedules:
        assert schedule.units == "tokens"
        assert schedule.warmup == 209715200
        assert schedule.t_max == 50000297984
        assert schedule.alpha_f == 0.1


def test_frozen_vision_control_uses_component_overrides(mixed_recipe):
    config = mixed_recipe.build(
        '--train_module.freeze_params=["vision.*"]',
        "--train_module.vision_activation_checkpointing=false",
    )
    assert config.train_module.freeze_params == ["vision.*"]
    assert not config.train_module.vision_activation_checkpointing
    assert config.recipe.text_loss_share == 0.9


def test_short_stop_does_not_change_data_or_schedule(mixed_recipe):
    baseline = mixed_recipe.build()
    short = mixed_recipe.build(
        "--trainer.max_duration.unit=steps", "--trainer.max_duration.value=2"
    )
    assert short.dataset == baseline.dataset
    assert short.train_module.scheduler == baseline.train_module.scheduler
    assert short.trainer.max_duration.value == 2


@pytest.mark.parametrize("microbatch_sequences", [1, 4])
def test_microbatch_override_preserves_global_batch_and_schedule(
    mixed_recipe, microbatch_sequences
):
    baseline = mixed_recipe.build()
    config = mixed_recipe.build(
        f"--train_module.rank_microbatch_size={microbatch_sequences * 8192}"
    )
    assert config.train_module.rank_microbatch_size == microbatch_sequences * 8192
    assert config.data_loader == baseline.data_loader
    assert config.dataset == baseline.dataset
    assert config.train_module.optim == baseline.train_module.optim
    assert config.train_module.scheduler == baseline.train_module.scheduler
    assert config.trainer.max_duration == baseline.trainer.max_duration


@pytest.mark.parametrize("share", ["true", "-0.1", "1.1", "nan", "inf"])
def test_invalid_text_share_is_rejected(mixed_recipe, share):
    with pytest.raises((OLMoConfigurationError, ValueError, TypeError)):
        mixed_recipe.build(f"--recipe.text_loss_share={share}")


def test_output_cannot_overlap_parent(mixed_recipe):
    with pytest.raises(OLMoConfigurationError, match="output|folder|parent"):
        mixed_recipe.build(f"--trainer.save_folder={mixed_recipe.parent}")


def test_context_override_requires_visual_recalibration(mixed_recipe):
    with pytest.raises(OLMoConfigurationError, match="calibrat|mean_loss_weight"):
        mixed_recipe.build("--recipe.sequence_length=4096")


def test_component_overrides_are_supported_and_update_loss_targets(mixed_recipe):
    config = mixed_recipe.build(
        "--train_module.optim.lr=0.00003",
        "--dataset.mean_loss_weight.pixmo_cap=500",
        "--data_loader.prefetch_workers=4",
    )
    assert config.train_module.optim.lr == 3e-5
    assert config.data_loader.prefetch_workers == 4
    assert config.dataset.mean_loss_weight["pixmo_cap"] == 500
    assert config.train_module.source_loss_mass_targets == config.dataset.target_loss_mass
    assert config.dataset.target_loss_mass["text_midtraining"] == 0.9
    assert sum(config.dataset.target_loss_mass.values()) == pytest.approx(1)


def test_only_native_config_classes_are_serialized(mixed_recipe):
    config = mixed_recipe.build()

    def inspect(value):
        if isinstance(value, Config):
            assert type(value).__module__.startswith("olmo_core.")

    config.apply(inspect)
    checkpointer = config.trainer.callbacks["checkpointer"]
    assert checkpointer.fixed_steps is None
    assert checkpointer.save_interval == 10000
    assert checkpointer.ephemeral_save_interval == 500
    assert checkpointer.max_checkpoints == 2
    assert checkpointer.pre_train_checkpoint is None
    assert not config.train_module.reset_optimizer_states_on_load
    assert not config.train_module.reset_optimizer_states_on_resume
    assert config.trainer.callbacks["wandb"].auto_resume


def test_legacy_alignment_parent_resolves_tokenizer_from_ancestry(mixed_recipe, monkeypatch):
    metadata = mixed_recipe.metadata.copy()
    metadata.pop("recipe")
    dataset = metadata.pop("dataset")
    metadata["vision_alignment"] = {"phase": "joint"}
    metadata["artifacts"] = {
        "base_checkpoint": "/original/pretraining/stepN",
        "tokenizer_id": mixed_recipe.tokenizer.identifier,
        "tokenizer_revision": dataset["tokenizer_revision"],
    }

    def read(checkpoint):
        if checkpoint == str(mixed_recipe.parent):
            return metadata
        assert checkpoint == "/original/pretraining/stepN"
        return {"dataset": {"tokenizer": mixed_recipe.tokenizer.as_config_dict()}}

    monkeypatch.setattr(vision_midtraining, "_read_checkpoint_config", read)
    config = mixed_recipe.build()
    assert config.dataset.tokenizer == mixed_recipe.tokenizer
    assert config.dataset.tokenizer_revision == dataset["tokenizer_revision"]
    assert config.pretraining_checkpoint == "/original/pretraining/stepN"


@pytest.mark.parametrize("override", ["--recipe.text_loss_share", "--recipe.text-loss-share=true"])
def test_boolean_share_cannot_bypass_numeric_validation(mixed_recipe, override):
    with pytest.raises(OLMoConfigurationError, match="boolean"):
        mixed_recipe.build(override)


def test_native_dashed_overrides_and_batch_sizing(mixed_recipe):
    config = mixed_recipe.build(
        "--recipe.text-loss-share=1", "--data-loader.global-batch-size=2097152"
    )
    budget = ((50_000_000_000 + 2097151) // 2097152) * 2097152
    assert config.data_loader.global_batch_size == 2097152
    assert config.trainer.max_duration.value == budget
    source_mix = config.dataset.sources["text_midtraining"].dataset.source_mixture_config
    assert source_mix.requested_tokens == budget
    assert source_mix.global_batch_size == 2097152
    assert config.train_module.scheduler.default.t_max == budget
    assert config.train_module.scheduler.default.warmup == 200 * 2097152


def test_changed_source_requires_explicit_calibration(mixed_recipe):
    change = "--dataset.sources.pixmo_cap.max_crops=4"
    with pytest.raises(OLMoConfigurationError, match="pixmo_cap"):
        mixed_recipe.build(change)
    config = mixed_recipe.build(change, "--dataset.mean-loss-weight.pixmo_cap=400")
    assert config.dataset.sources["pixmo_cap"].max_crops == 4
    assert config.dataset.mean_loss_weight["pixmo_cap"] == 400


def test_visual_groups_support_source_replacement_without_default_artifacts(
    mixed_recipe, monkeypatch
):
    original = mixed_recipe.build()
    sources = {
        "text_midtraining": original.dataset.sources["text_midtraining"].as_config_dict(),
        "caption": original.dataset.sources["pixmo_cap"].as_config_dict(),
        "document": original.dataset.sources["ocr_document"].as_config_dict(),
    }

    def forbidden(*args, **kwargs):
        pytest.fail("A fully supplied source map must not require default visual artifacts")

    monkeypatch.setattr(vision_midtraining, "build_visual_sources", forbidden)
    config = mixed_recipe.build(
        f"--dataset.sources={json.dumps(sources)}",
        '--dataset.mean_loss_weight={"text_midtraining":8191,"caption":100,"document":200}',
        '--recipe.visual_example_weights={"caption":1}',
        '--recipe.visual_loss_shares={"document":0.25}',
    )
    assert config.dataset.target_loss_mass == pytest.approx(
        {"text_midtraining": 0.9, "caption": 0.075, "document": 0.025}
    )
    assert config.train_module.source_loss_mass_targets == config.dataset.target_loss_mass
    assert set(config.dataset.sampling_weights()) == set(sources)


def test_fixed_sequence_quotas_cannot_override_loss_share_policy(mixed_recipe):
    with pytest.raises(OLMoConfigurationError, match="quotas"):
        mixed_recipe.build('--data_loader.group_sequence_quotas={"text":128}')


def test_complete_dataset_override_includes_its_calibration(mixed_recipe, monkeypatch):
    original = mixed_recipe.build()

    def forbidden(*args, **kwargs):
        pytest.fail("A complete dataset override must not require default visual artifacts")

    monkeypatch.setattr(vision_midtraining, "build_visual_sources", forbidden)
    config = mixed_recipe.build(f"--dataset={json.dumps(original.dataset.as_config_dict())}")
    assert config.dataset == original.dataset


def test_complete_dataset_override_rejects_conflicting_loss_targets(mixed_recipe):
    dataset = mixed_recipe.build().dataset.as_config_dict()
    dataset["target_loss_mass"]["text_midtraining"] = 0.5
    with pytest.raises(OLMoConfigurationError, match="recipe.text_loss_share"):
        mixed_recipe.build(f"--dataset={json.dumps(dataset)}")


def test_whole_recipe_override_is_rejected_before_reading_parent(mixed_recipe, monkeypatch):
    recipe = mixed_recipe.build().recipe.as_config_dict()
    recipe["max_tokens"] = 1000
    read = Mock(side_effect=AssertionError("Parent must not be read"))
    monkeypatch.setattr(vision_midtraining, "_read_checkpoint_config", read)
    with pytest.raises(OLMoConfigurationError, match="dotted --recipe.FIELD"):
        mixed_recipe.build(f"--recipe={json.dumps(recipe)}")
    read.assert_not_called()


@pytest.mark.parametrize(
    "mismatch,error",
    [("missing", ValueError), ("extra", ValueError), ("sequence_length", OLMoConfigurationError)],
)
def test_inconsistent_visual_sources_are_rejected(mixed_recipe, mismatch, error):
    dataset = mixed_recipe.build().dataset.as_config_dict()
    if mismatch == "missing":
        dataset["sources"].pop("ocr_document")
    elif mismatch == "extra":
        dataset["sources"]["extra"] = dataset["sources"]["ocr_document"].copy()
        dataset["mean_loss_weight"]["extra"] = dataset["mean_loss_weight"]["ocr_document"]
    else:
        dataset["sources"]["ocr_document"]["max_sequence_length"] = 4096
    with pytest.raises(error):
        mixed_recipe.build(f"--dataset={json.dumps(dataset)}")


@pytest.mark.parametrize("text_loss_share", [0.9, 1.0])
def test_launch_uses_standard_two_node_alignment_settings(
    mixed_recipe, monkeypatch, text_loss_share
):
    from gantry.api import GitRepoState

    factory = Mock(
        return_value=BeakerLaunchConfig(
            name="mixed-test",
            cmd=["train"],
            git=GitRepoState(
                repo="allenai/OLMo-core",
                repo_url="https://github.com/allenai/OLMo-core",
                ref="a" * 40,
                branch="vision-moe",
            ),
        )
    )
    monkeypatch.setattr(vision_alignment, "build_launch_config", factory)
    config = build_config(
        CliContext(
            script="src/scripts/train/Mixed-Midtraining.py",
            cmd=SubCmd.launch,
            run_name="mixed-test",
            cluster="ai2/holmes",
            overrides=[
                f"--recipe.parent_checkpoint={mixed_recipe.parent}",
                f"--recipe.text_loss_share={text_loss_share}",
                "--recipe.work_dir=/tmp/mixed-data-cache",
                f"--recipe.hf_cache_dir={OUR_HUB_CACHE}",
            ],
        )
    )
    assert factory.call_args.kwargs["workspace"] == "ai2/oe-olmo3p5-mt"
    assert factory.call_args.kwargs["budget"] == "ai2/oe-other"
    assert config.launch.num_nodes == 2
    assert factory.call_args.kwargs["num_nodes"] == 2
    assert config.data_loader.sequence_length == 8192
    assert config.data_loader.global_batch_size == 128 * 8192
    assert config.train_module.rank_microbatch_size == 2 * 8192
    assert (
        config.data_loader.global_batch_size // (16 * config.train_module.rank_microbatch_size) == 4
    )
    assert config.data_loader.pack_max_crops == 64
    assert factory.call_args.kwargs["step_soft_timeout"] is None
    assert config.launch.priority == "urgent"
    assert config.launch.min_runtime == "8h"
    assert config.launch.shared_memory == "32GiB"
    assert config.launch.step_timeout is None
    assert config.launch.cmd == ["train"]
    assert config.launch.aws_config_secret is None
    assert config.launch.aws_credentials_secret is None
    env = {item.name: item.value for item in config.launch.env_vars}
    assert env["OLMO_CORE_DATA_VERIFICATION_CACHE_DIR"] == "/tmp/mixed-data-cache/data-verification"
    assert env["HF_DATASETS_CACHE"] == OUR_DATASETS_CACHE
    assert "OLMO_CORE_FS_CACHE_DIR" not in env
    secrets = {item.name: item.secret for item in config.launch.env_secrets}
    assert secrets["BEAKER_TOKEN"] == "jasonr_BEAKER_TOKEN"
    assert secrets["WANDB_API_KEY"] == "jasonr_WANDB_API_KEY"
    assert len(secrets) == len(config.launch.env_secrets)


def _launch_env(config) -> dict[str, str]:
    env = {item.name: item.value for item in config.launch.env_vars}
    assert len(env) == len(config.launch.env_vars)
    return env


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ([], RUSTINS_DATASETS_CACHE),
        ([f"--recipe.hf_cache_dir={OUR_HUB_CACHE}"], OUR_DATASETS_CACHE),
        (
            [f"--recipe.hf_cache_dir={OUR_HUB_CACHE}", "--recipe.hf_datasets_cache_dir=/arrow"],
            "/arrow",
        ),
        ([f"--recipe.hf_cache_dir={OUR_HUB_CACHE}", "--recipe.hf_datasets_cache_dir=null"], None),
        (["--recipe.hf_cache_dir=null"], None),
    ],
)
def test_own_launch_carries_the_recipe_hf_datasets_cache(
    mixed_recipe, monkeypatch, overrides, expected
):
    """The recipe's own (alignment-style) launch: derived from the Hub cache, an explicit value
    wins, ``null`` leaves the library default, the other entries do not change."""
    from gantry.api import GitRepoState

    monkeypatch.setattr(
        vision_alignment,
        "build_launch_config",
        lambda **kwargs: BeakerLaunchConfig(
            name="mixed-test",
            cmd=["train"],
            git=GitRepoState(
                repo="allenai/OLMo-core",
                repo_url="https://github.com/allenai/OLMo-core",
                ref="a" * 40,
                branch="vision",
            ),
        ),
    )

    def build(*extra):
        return build_config(
            CliContext(
                script="src/scripts/train/Mixed-Midtraining.py",
                cmd=SubCmd.launch,
                run_name="mixed-test",
                cluster="ai2/holmes",
                overrides=[f"--recipe.parent_checkpoint={mixed_recipe.parent}", *extra],
            )
        )

    config = build(*overrides)
    assert config.recipe.hf_datasets_cache_dir == expected
    env = _launch_env(config)
    assert env.pop("HF_DATASETS_CACHE", None) == expected
    reference = _launch_env(build("--recipe.hf_datasets_cache_dir=null"))
    assert "HF_DATASETS_CACHE" not in reference and env == reference


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ([], RUSTINS_DATASETS_CACHE),
        ([f"--recipe.hf_cache_dir={OUR_HUB_CACHE}"], OUR_DATASETS_CACHE),
        (
            [f"--recipe.hf_cache_dir={OUR_HUB_CACHE}", "--recipe.hf_datasets_cache_dir=/arrow"],
            "/arrow",
        ),
        ([f"--recipe.hf_cache_dir={OUR_HUB_CACHE}", "--recipe.hf_datasets_cache_dir=null"], None),
    ],
)
def test_a_supplied_launch_carries_the_recipe_hf_datasets_cache(
    mixed_recipe, text_config, overrides, expected
):
    """The scaling-ladders path (text config and launch passed in) skips the alignment launcher's
    environment composition; the ``datasets`` cache still reaches the job, the launcher's own
    entries and its launch config untouched."""
    from gantry.api import GitRepoState

    from olmo_core.launch.beaker import BeakerEnvVar

    theirs = BeakerLaunchConfig(
        name="ladders-mixed",
        cmd=["ladders/olmoe3/workloads/mixed_midtraining.py", "train"],
        num_nodes=1,
        env_vars=[
            BeakerEnvVar(name="PYTHONPATH", value="/gantry-runtime"),
            BeakerEnvVar(name="OLMO_SHARED_FS", value="1"),
        ],
        git=GitRepoState(
            repo="allenai/scaling-ladders",
            repo_url="https://github.com/allenai/scaling-ladders",
            ref="a" * 40,
            branch="main",
        ),
    )
    config = build_config(
        CliContext(
            script="ladders/olmoe3/workloads/mixed_midtraining.py",
            cmd=SubCmd.dry_run,
            run_name="mixed-test",
            cluster="ai2/holmes",
            overrides=[f"--recipe.parent_checkpoint={mixed_recipe.parent}", *overrides],
        ),
        text_config=text_config.config,
        launch=theirs,
    )
    assert config.recipe.hf_datasets_cache_dir == expected
    env = _launch_env(config)
    assert env.pop("HF_DATASETS_CACHE", None) == expected
    assert env == {"PYTHONPATH": "/gantry-runtime", "OLMO_SHARED_FS": "1"}
    assert [entry.name for entry in theirs.env_vars] == ["PYTHONPATH", "OLMO_SHARED_FS"]
    assert config.launch is not None
    assert config.launch.cmd == theirs.cmd and config.launch.num_nodes == 2


def test_hf_datasets_cache_dir_changes_nothing_else(mixed_recipe):
    """Model, train module, data loader, dataset and trainer are untouched by the recipe field:
    the resolved dumps differ only by it (``as_config_dict`` omits the ``None`` of the disabled
    one)."""
    default = mixed_recipe.build()
    disabled = mixed_recipe.build("--recipe.hf_datasets_cache_dir=null")
    default_dump, disabled_dump = default.as_config_dict(), disabled.as_config_dict()
    assert default_dump["recipe"].pop("hf_datasets_cache_dir") == RUSTINS_DATASETS_CACHE
    assert "hf_datasets_cache_dir" not in disabled_dump["recipe"]
    assert default_dump == disabled_dump
    for config in (default, disabled):
        restored = MixedMidtrainingExperimentConfig.from_dict(
            {"launch": None, **config.as_config_dict()}
        )
        assert restored == config


@pytest.mark.parametrize(
    "override",
    [
        "--recipe.visual_example_weights.pixmo_cap=true",
        '--recipe.visual_example_weights={"pixmo_cap":true}',
        "--recipe.visual_loss_shares.ocr_document=true",
        "--dataset.mean_loss_weight.pixmo_cap=true",
        '--dataset.mean_loss_weight={"pixmo_cap":true}',
    ],
)
def test_numeric_visual_weights_reject_boolean_overrides(mixed_recipe, override):
    with pytest.raises(OLMoConfigurationError, match="boolean"):
        mixed_recipe.build(override)


def test_native_parent_with_another_tokenizer_requires_explicit_text(mixed_recipe):
    tokenizer = mixed_recipe.tokenizer.copy()
    tokenizer.identifier = "test/compatible-tokenizer"
    mixed_recipe.metadata["dataset"]["tokenizer"] = tokenizer.as_config_dict()
    (mixed_recipe.parent / "config.json").write_text(json.dumps(mixed_recipe.metadata))
    with pytest.raises(OLMoConfigurationError, match="Dolma2|text_dataset"):
        mixed_recipe.build("--recipe.text_loss_share=1")
    text = NumpyFSLDatasetConfig(
        paths=["/unused/text.npy"], tokenizer=tokenizer, sequence_length=8192
    )
    config = mixed_recipe.build(
        "--recipe.text_loss_share=1",
        f"--recipe.text_dataset={json.dumps(text.as_config_dict())}",
    )
    assert config.dataset.tokenizer == tokenizer
    assert config.dataset.sources["text_midtraining"].dataset == text


def test_masked_text_requires_calibration_only_in_mixed_runs(mixed_recipe):
    text = NumpyFSLDatasetConfig(
        paths=["/unused/text.npy"],
        label_mask_paths=["/unused/masks.npy"],
        tokenizer=mixed_recipe.tokenizer.copy(),
        sequence_length=8192,
    )
    override = f"--recipe.text_dataset={json.dumps(text.as_config_dict())}"
    with pytest.raises(OLMoConfigurationError, match="Masked text"):
        mixed_recipe.build(override)
    mixed = mixed_recipe.build(override, "--dataset.mean_loss_weight.text_midtraining=2048")
    assert mixed.dataset.mean_loss_weight["text_midtraining"] == 2048
    assert mixed.dataset.sources["text_midtraining"].dataset == text
    text_only = mixed_recipe.build(override, "--recipe.text_loss_share=1")
    assert text_only.dataset.mean_loss_weight == {"text_midtraining": 1}
    assert text_only.dataset.sources["text_midtraining"].dataset == text


def test_custom_artifact_roots_do_not_reopen_default_provenance(mixed_recipe, monkeypatch):
    original_factory = vision_midtraining.build_visual_sources
    means = dict(vision_midtraining_data.DEFAULT_VISUAL_MEAN_LOSS_WEIGHTS)
    means["text_midtraining"] = 8191

    def custom_factory(*args, **kwargs):
        assert kwargs["alignment_artifact_root"] == "/custom/alignment"
        assert kwargs["midtraining_artifact_root"] == "/custom/mixed"
        return original_factory(*args, **kwargs)

    monkeypatch.setattr(vision_midtraining, "build_visual_sources", custom_factory)
    config = mixed_recipe.build(
        "--recipe.alignment_artifact_root=/custom/alignment",
        "--recipe.midtraining_artifact_root=/custom/mixed",
        f"--dataset.mean_loss_weight={json.dumps(means)}",
    )
    assert config.dataset.target_loss_mass["text_midtraining"] == 0.9


TEXT_FIXTURE = Path(__file__).parent.parent / "fixtures" / "olmo35_text_midtraining_config.json"


@pytest.fixture
def text_config(tmp_path):
    """The text team's OLMo 3.5 mid-training config, with a small source mixture as its data."""
    text = json.loads(TEXT_FIXTURE.read_text())
    text["dataset"] = NumpyFSLDatasetConfig.from_src_mix(
        SourceMixtureDatasetConfig(
            source_list=SourceMixtureList(
                sources=[
                    SourceMixtureConfig(
                        source_name="web", target_ratio=0.7, paths=["gs://bucket/web/*.npy"]
                    ),
                    SourceMixtureConfig(
                        source_name="code", target_ratio=0.3, paths=["gs://bucket/code/*.npy"]
                    ),
                ]
            ),
            requested_tokens=text["trainer"]["max_duration"]["value"],
            global_batch_size=text["data_loader"]["global_batch_size"],
            processes=16,
            seed=1387822106,
        ),
        tokenizer=TokenizerConfig.dolma2(),
        sequence_length=8192,
        work_dir="/text-team/dataset-cache",
    ).as_config_dict()
    path = tmp_path / "text_config.json"
    path.write_text(json.dumps(text))
    return SimpleNamespace(path=path, config=text)


def test_text_config_inherits_the_text_midtraining_recipe(mixed_recipe, text_config):
    text = text_config.config
    config = mixed_recipe.build(f"--recipe.text_config={text_config.path}")
    text_loader, text_module = text["data_loader"], text["train_module"]
    batch = text_loader["global_batch_size"]
    budget = -(-text["trainer"]["max_duration"]["value"] // batch) * batch

    # Batch, budget and loader workers.
    assert config.data_loader.global_batch_size == batch == 1024 * 8192
    assert config.data_loader.prefetch_workers == text_loader["num_workers"]
    assert config.trainer.max_duration == Duration.tokens(budget)

    # The text mixture, with its cache in this recipe's work directory.
    replay = config.dataset.sources["text_midtraining"]
    expected = NumpyFSLDatasetConfig.from_dict(text["dataset"])
    assert (
        replay.dataset.source_mixture_config.source_list
        == expected.source_mixture_config.source_list
    )
    assert replay.dataset.source_mixture_config.requested_tokens == budget
    assert replay.dataset.work_dir == config.recipe.work_dir != expected.work_dir
    assert config.dataset.target_loss_mass["text_midtraining"] == 0.9

    # LM optimization from the text config; connector and vision scale with the LM rate.
    optim, lr = config.train_module.optim, text_module["optim"]["lr"]
    assert optim.lr == lr
    groups = {tuple(group.params): group.opts for group in optim.group_overrides}
    # Connector at 2x and vision at 1/10 of the LM's LR, no weight decay on either.
    assert groups[("*connector.*",)] == {
        "lr": 2 * lr,
        "weight_decay": 0.0,
        "scheduler_name": "connector",
    }
    assert groups[("*vision.*",)]["lr"] == lr / 10
    assert groups[("*vision.*",)]["weight_decay"] == 0.0
    for group in text_module["optim"]["group_overrides"]:
        expected_params = tuple(vision_alignment.adapt_lm_param_pattern(p) for p in group["params"])
        assert groups[expected_params] == group["opts"]
    for name in ("betas", "eps", "weight_decay", "sigma_factor", "compile"):
        assert getattr(optim, name) == (
            tuple(text_module["optim"][name]) if name == "betas" else text_module["optim"][name]
        )
    scheduler = Scheduler.from_dict(text_module["scheduler"])
    assert config.train_module.scheduler.default == scheduler
    assert all(s == scheduler for s in config.train_module.scheduler.schedulers.values())
    assert config.train_module.ep_config is None
    assert config.train_module.z_loss_multiplier == text_module["z_loss_multiplier"]
    assert config.train_module.compile_model == text_module["compile_model"]

    # Checkpoint cadence from the text run.
    checkpointer = config.trainer.callbacks["checkpointer"]
    text_checkpointer = text["trainer"]["callbacks"]["checkpointer"]
    assert checkpointer.save_interval == text_checkpointer["save_interval"]
    assert checkpointer.ephemeral_save_interval == text_checkpointer["ephemeral_save_interval"]


def test_text_config_launch_keeps_two_nodes(mixed_recipe, text_config, monkeypatch):
    from gantry.api import GitRepoState

    factory = Mock(
        return_value=BeakerLaunchConfig(
            name="mixed-test",
            cmd=["train"],
            git=GitRepoState(
                repo="allenai/OLMo-core",
                repo_url="https://github.com/allenai/OLMo-core",
                ref="a" * 40,
                branch="vision",
            ),
        )
    )
    monkeypatch.setattr(vision_alignment, "build_launch_config", factory)
    config = build_config(
        CliContext(
            script="src/scripts/train/Mixed-Midtraining.py",
            cmd=SubCmd.launch,
            run_name="mixed-test",
            cluster="ai2/holmes",
            overrides=[
                f"--recipe.parent_checkpoint={mixed_recipe.parent}",
                f"--recipe.text_config={text_config.path}",
                "--recipe.work_dir=/tmp/mixed-data-cache",
            ],
        )
    )
    text_launch = text_config.config["launch"]
    assert config.launch.num_nodes == 2
    assert config.launch.beaker_image == text_launch["beaker_image"]
    assert factory.call_args.kwargs["workspace"] == "ai2/oe-olmo3p5-mt"


def _write_text_lm_checkpoint(path, lm):
    path.mkdir(parents=True)
    config = {
        "model": lm.as_config_dict(),
        "dataset": {"tokenizer": TokenizerConfig.dolma2().as_config_dict()},
    }
    (path / "config.json").write_text(json.dumps(config))
    return path


@pytest.mark.parametrize("phase", ["bridge", "perception", "joint"])
def test_parent_can_be_any_alignment_stage(mixed_recipe, tmp_path, phase):
    """Any stage's endpoint can start midtraining (stage ablations). Bridge and perception switch
    router load balancing off while the LM is frozen; midtraining trains the LM, so it restores
    the text LM's coefficients. Joint already restored them."""
    pretrained = mixed_recipe.model.lm.copy()
    pretrained.block.routed_experts_router = MoERouterConfigV2(
        d_model=64, num_experts=8, top_k=2, lb_loss_weight=0.005
    )
    ancestry = _write_text_lm_checkpoint(tmp_path / "text-lm" / "step100", pretrained)
    mixed_recipe.model.lm.block.routed_experts_router = MoERouterConfigV2(
        d_model=64, num_experts=8, top_k=2, lb_loss_weight=0.0
    )
    mixed_recipe.metadata["model"] = mixed_recipe.model.as_config_dict()
    mixed_recipe.metadata["recipe"] = {"phase": phase}
    mixed_recipe.metadata["pretraining_checkpoint"] = str(ancestry)
    (mixed_recipe.parent / "config.json").write_text(json.dumps(mixed_recipe.metadata))

    config = mixed_recipe.build()

    assert config.alignment_phase == phase
    assert config.pretraining_checkpoint == str(ancestry)
    router = config.model.lm.block.routed_experts_router
    assert router.lb_loss_weight == (0.0 if phase == "joint" else 0.005)
    assert config.trainer.load_path == str(mixed_recipe.parent)
    assert "initialize_multimodal" not in config.trainer.callbacks


def test_parent_must_be_an_alignment_checkpoint(mixed_recipe):
    mixed_recipe.metadata["recipe"] = {"phase": "stage1"}
    (mixed_recipe.parent / "config.json").write_text(json.dumps(mixed_recipe.metadata))
    with pytest.raises(OLMoConfigurationError, match="vision-alignment checkpoint"):
        mixed_recipe.build()


def _build_from_text_lm(tmp_path, *overrides):
    return build_config(
        CliContext(
            script="src/scripts/train/Mixed-Midtraining.py",
            cmd=SubCmd.dry_run,
            run_name="mixed-test",
            cluster="local",
            overrides=[
                f"--recipe.output_root={tmp_path}/outputs",
                f"--recipe.work_dir={tmp_path}/cache",
                *overrides,
            ],
        )
    )


def test_midtraining_without_alignment_starts_from_the_text_lm(mixed_recipe, tmp_path):
    lm = mixed_recipe.model.lm
    checkpoint = _write_text_lm_checkpoint(tmp_path / "text-lm" / "step100", lm)

    config = _build_from_text_lm(tmp_path, f"--recipe.pretraining_checkpoint={checkpoint}")

    assert config.alignment_phase is None
    assert config.pretraining_checkpoint == str(checkpoint)
    assert config.model.lm.d_model == lm.d_model and config.model.lm.n_layers == lm.n_layers
    assert config.model.image_patch_token_id == 100280
    expected = MultimodalLMConfig.molmo2_vision_stack(config.model.lm, image_patch_token_id=100280)
    expected.compile_loss = True  # the recipe's default, on top of alignment's stack
    assert config.model == expected
    assert config.model.connector.pre_norm is True
    assert config.model.splice_before_embedding_norm is True
    # The initialization callback loads the LM and the vision encoder; resume uses the run's own
    # checkpoints.
    assert config.trainer.load_path is None
    assert config.trainer.load_strategy == LoadStrategy.if_available
    init = config.trainer.callbacks["initialize_multimodal"]
    assert init.language_checkpoint == str(checkpoint)
    assert init.vision_model_id == config.recipe.vision_model_id
    assert init.image_token_ids == [100278, 100279, 100280, 100281, 100282, 100283]
    # Everything trains, as when starting from an alignment checkpoint.
    assert config.train_module.freeze_params == []
    assert config.dataset.target_loss_mass["text_midtraining"] == 0.9


@pytest.mark.parametrize("both", [True, False])
def test_exactly_one_starting_checkpoint(mixed_recipe, tmp_path, both):
    checkpoint = _write_text_lm_checkpoint(tmp_path / "text-lm" / "step100", mixed_recipe.model.lm)
    overrides = [f"--recipe.parent_checkpoint={mixed_recipe.parent}"] if both else []
    if both:
        overrides.append(f"--recipe.pretraining_checkpoint={checkpoint}")
    with pytest.raises(OLMoConfigurationError, match="exactly one"):
        _build_from_text_lm(tmp_path, *overrides)


def test_text_config_in_memory_matches_the_file(mixed_recipe, text_config):
    """A launcher that builds the text config itself (scaling-ladders) gets the same result as
    the saved config.json."""
    from_file = mixed_recipe.build(f"--recipe.text_config={text_config.path}")
    in_memory = build_config(
        CliContext(
            script="src/scripts/train/Mixed-Midtraining.py",
            cmd=SubCmd.dry_run,
            run_name="mixed-test",
            cluster="local",
            overrides=[
                f"--recipe.parent_checkpoint={mixed_recipe.parent}",
                f"--recipe.output_root={from_file.recipe.output_root}",
                f"--recipe.work_dir={from_file.recipe.work_dir}",
            ],
        ),
        text_config=text_config.config,
    )
    in_memory.recipe.text_config = from_file.recipe.text_config
    assert in_memory == from_file


def test_text_config_cannot_come_from_both(mixed_recipe, text_config):
    with pytest.raises(OLMoConfigurationError, match="in memory or as recipe.text_config"):
        build_config(
            CliContext(
                script="src/scripts/train/Mixed-Midtraining.py",
                cmd=SubCmd.dry_run,
                run_name="mixed-test",
                cluster="local",
                overrides=[
                    f"--recipe.parent_checkpoint={mixed_recipe.parent}",
                    f"--recipe.text_config={text_config.path}",
                ],
            ),
            text_config=text_config.config,
        )


def test_a_launcher_can_supply_its_own_launch_config(mixed_recipe, text_config):
    from gantry.api import GitRepoState

    theirs = BeakerLaunchConfig(
        name="ladders-mixed",
        cmd=["ladders/olmoe3/workloads/mixed_midtraining.py", "train"],
        num_nodes=1,
        git=GitRepoState(
            repo="allenai/scaling-ladders",
            repo_url="https://github.com/allenai/scaling-ladders",
            ref="a" * 40,
            branch="main",
        ),
    )
    config = build_config(
        CliContext(
            script="ladders/olmoe3/workloads/mixed_midtraining.py",
            cmd=SubCmd.dry_run,
            run_name="mixed-test",
            cluster="ai2/holmes",
            overrides=[f"--recipe.parent_checkpoint={mixed_recipe.parent}"],
        ),
        text_config=text_config.config,
        launch=theirs,
    )
    assert config.launch.cmd == theirs.cmd and config.launch.git == theirs.git
    assert config.launch.num_nodes == 2 and theirs.num_nodes == 1


@pytest.mark.parametrize("visual_data", ["stage1_v3", "midtraining"])
def test_stage1_v3_vision_installs_its_packages(
    mixed_recipe, text_config, monkeypatch, visual_data
):
    """The v3 Stage-1 sources render PDFs and read HDF5, which the text image lacks; with them the
    launch installs the packages alignment installs for its stage1_v3 data."""
    from gantry.api import GitRepoState

    from olmo_core.internal.vision_alignment import _STAGE1_V3_POST_SETUP
    from olmo_core.internal.vision_alignment_data import STAGE1_V3_MEAN_LOSS_WEIGHTS

    monkeypatch.setattr(
        vision_midtraining,
        "build_stage1_v3_sources",
        lambda phase, sequence_length, artifact_root, **kwargs: {
            name: PixMoCapDatasetConfig(
                dataset_path=f"/data/{name}", max_sequence_length=sequence_length
            )
            for name in STAGE1_V3_MEAN_LOSS_WEIGHTS
        },
    )
    theirs = BeakerLaunchConfig(
        name="ladders-mixed",
        cmd=["train"],
        post_setup="python -m build_ext",
        git=GitRepoState(
            repo="allenai/scaling-ladders",
            repo_url="https://github.com/allenai/scaling-ladders",
            ref="a" * 40,
            branch="main",
        ),
    )
    cli = CliContext(
        script="ladders/olmoe3/workloads/mixed_midtraining.py",
        cmd=SubCmd.dry_run,
        run_name="mixed-test",
        cluster="ai2/holmes",
        overrides=[
            f"--recipe.parent_checkpoint={mixed_recipe.parent}",
            f"--recipe.visual_data={visual_data}",
        ],
    )
    config = build_config(cli, text_config=text_config.config, launch=theirs)
    if visual_data == "stage1_v3":
        assert config.launch.post_setup == f"python -m build_ext && {_STAGE1_V3_POST_SETUP}"
    else:
        assert config.launch.post_setup == "python -m build_ext"
    assert theirs.post_setup == "python -m build_ext"


def test_prefetch_workers_is_a_recipe_knob(mixed_recipe, text_config):
    default = mixed_recipe.build(f"--recipe.text_config={text_config.path}")
    assert default.data_loader.prefetch_workers == text_config.config["data_loader"]["num_workers"]
    more = mixed_recipe.build(
        f"--recipe.text_config={text_config.path}", "--recipe.prefetch_workers=32"
    )
    assert more.data_loader.prefetch_workers == 32
    assert default.data_loader.prefetch_max_in_flight is None
    deeper = mixed_recipe.build(
        f"--recipe.text_config={text_config.path}", "--recipe.prefetch_max_in_flight=128"
    )
    assert deeper.data_loader.prefetch_max_in_flight == 128
    # Whole-batch prefetching is on by default and a recipe knob; the loader itself defaults off.
    assert default.data_loader.batch_prefetch_depth == 2
    assert (
        MixtureDataLoaderConfig(global_batch_size=8, sequence_length=8, work_dir="x")
    ).batch_prefetch_depth == 0
    sync = mixed_recipe.build(
        f"--recipe.text_config={text_config.path}", "--recipe.batch_prefetch_depth=0"
    )
    assert sync.data_loader.batch_prefetch_depth == 0
    # Processes for batch building and example loading are opt-in.
    assert not default.data_loader.batch_prefetch_process
    assert not default.data_loader.prefetch_processes
    processes = mixed_recipe.build(
        f"--recipe.text_config={text_config.path}",
        "--recipe.batch_prefetch_process=true",
        "--recipe.prefetch_processes=true",
    )
    assert processes.data_loader.batch_prefetch_process
    assert processes.data_loader.prefetch_processes


def test_text_config_from_the_text_lm_scales_the_components_alike(
    mixed_recipe, text_config, tmp_path
):
    """From the text LM the components train as from an alignment checkpoint: connector at 2x the
    LM's LR, vision at 1/10, no weight decay on either; the LM keeps the text config's."""
    # The checkpoint's LM is the text config's (the recipe checks they match).
    lm = OLMoDDPModelConfig.from_dict(text_config.config["model"])
    checkpoint = _write_text_lm_checkpoint(tmp_path / "text-lm" / "step100", lm)
    config = _build_from_text_lm(
        tmp_path,
        f"--recipe.pretraining_checkpoint={checkpoint}",
        f"--recipe.text_config={text_config.path}",
    )
    lr = text_config.config["train_module"]["optim"]["lr"]
    assert config.train_module.optim.lr == lr
    groups = {
        tuple(group.params): group.opts for group in config.train_module.optim.group_overrides
    }
    assert groups[("*connector.*",)] == {
        "lr": 2 * lr,
        "weight_decay": 0.0,
        "scheduler_name": "connector",
    }
    assert groups[("*vision.*",)]["lr"] == lr / 10
    assert groups[("*vision.*",)]["weight_decay"] == 0.0
    assert (
        config.train_module.optim.weight_decay
        == text_config.config["train_module"]["optim"]["weight_decay"]
    )


def test_text_config_duration_in_steps_sizes_the_budget(mixed_recipe, text_config, tmp_path):
    """A step-based text duration (short runs, as microanneal.py accepts) becomes steps x batch."""
    text = json.loads(text_config.path.read_text())
    text["trainer"]["max_duration"] = {
        "value": 150,
        "unit": "steps",
        "_CLASS_": "olmo_core.train.common.Duration",
    }
    path = tmp_path / "text_steps.json"
    path.write_text(json.dumps(text))
    config = mixed_recipe.build(f"--recipe.text_config={path}")
    batch = text["data_loader"]["global_batch_size"]
    assert config.trainer.max_duration == Duration.tokens(150 * batch)
    assert (
        config.dataset.sources["text_midtraining"].dataset.source_mixture_config.requested_tokens
        == 150 * batch
    )


@pytest.mark.parametrize("document_mode", [None, False])
def test_document_mode_off_uses_the_text_teams_kda_kernels(
    mixed_recipe, text_config, tmp_path, document_mode
):
    from olmo_core.nn.attention.kda import KimiDeltaAttentionConfig

    lm = OLMoDDPModelConfig.from_dict(text_config.config["model"])
    checkpoint = _write_text_lm_checkpoint(tmp_path / "text-lm" / "step100", lm)
    overrides = [
        f"--recipe.pretraining_checkpoint={checkpoint}",
        f"--recipe.text_config={text_config.path}",
    ]
    if document_mode is not None:
        overrides.append(f"--recipe.document_mode={document_mode}")
    config = _build_from_text_lm(tmp_path, *overrides)
    mixers = [
        block.sequence_mixer
        for block in [config.model.lm.block, *(config.model.lm.block_overrides or {}).values()]
        if isinstance(block.sequence_mixer, KimiDeltaAttentionConfig)
    ]
    assert mixers, "the OLMo 3.5 fixture has KDA layers"
    if document_mode is None:
        assert config.model.document_mode is None
        assert all(m.use_experimental_kernels is False for m in mixers)  # FLA, boundaries
    else:
        assert config.model.document_mode is False
        assert all(m.use_experimental_kernels is True for m in mixers)  # kernel_fun, no boundaries


@pytest.mark.parametrize("compile_loss", [None, False])
def test_the_chunked_loss_is_compiled_unless_the_recipe_says_otherwise(
    text_config, tmp_path, compile_loss
):
    lm = OLMoDDPModelConfig.from_dict(text_config.config["model"])
    checkpoint = _write_text_lm_checkpoint(tmp_path / "text-lm" / "step100", lm)
    overrides = [
        f"--recipe.pretraining_checkpoint={checkpoint}",
        f"--recipe.text_config={text_config.path}",
    ]
    if compile_loss is not None:
        overrides.append(f"--recipe.compile_loss={compile_loss}")
    config = _build_from_text_lm(tmp_path, *overrides)
    assert config.model.loss_chunk_size > 0
    assert config.model.compile_loss is (compile_loss is None)


@dataclass
class _MergedStreamConfig(InstanceSourceConfig):
    """Stands in for the merged MT + LC stream (scaling-ladders ``merged_mt_lc.py``)."""

    label: str = "midtraining-long-context"

    def build(self, work_dir):
        raise AssertionError("the recipe does not open the text source")


MERGED_LENGTH, MERGED_BATCH, MERGED_STEPS = 65536, 256 * 65536, 8897


@pytest.fixture
def merged_stage(mixed_recipe, text_config, tmp_path, monkeypatch):
    """The merged stage's text config (65K, one sequence per micro-batch, epoch duration, block
    recompute with shared EP scratch, a 2 h process-group timeout) and an alignment parent whose
    LM carries the 8K text runtime."""
    from olmo_core.internal.vision_alignment_data import STAGE1_V3_MEAN_LOSS_WEIGHTS

    monkeypatch.setattr(
        vision_midtraining,
        "build_stage1_v3_sources",
        lambda phase, sequence_length, artifact_root, **kwargs: {
            name: PixMoCapDatasetConfig(
                dataset_path=f"/data/{name}", max_sequence_length=sequence_length
            )
            for name in STAGE1_V3_MEAN_LOSS_WEIGHTS
        },
    )
    text = json.loads(json.dumps(text_config.config))
    text["train_module"]["max_sequence_length"] = MERGED_LENGTH
    text["train_module"]["rank_microbatch_size"] = MERGED_LENGTH
    text["data_loader"] = {
        "global_batch_size": MERGED_BATCH,
        "work_dir": "/text-team/merged-cache",
        "num_workers": 16,
        "tokenizer": TokenizerConfig.dolma2().as_config_dict(),
    }
    text["dataset"] = [_MergedStreamConfig().as_config_dict()]
    text["trainer"]["max_duration"] = {
        "value": 1,
        "unit": "epochs",
        "_CLASS_": "olmo_core.train.common.Duration",
    }
    text["process_group_timeout_seconds"] = 7200.0
    text["model"]["recompute_each_block"] = True
    text_blocks = [text["model"]["block"], *text["model"]["block_overrides"].values()]
    for block in text_blocks:
        if block.get("ep"):
            block["ep"]["share_dispatch_out"] = block["ep"]["share_combine_out"] = True

    # The parent's LM: the text LM with the 8K runtime (no recompute, per-layer EP buffers).
    lm = OLMoDDPModelConfig.from_dict(text_config.config["model"])
    vision = VisionEncoderConfig()
    model = MultimodalLMConfig(
        lm=lm,
        vision=vision,
        connector=VisionConnectorConfig.from_vision_encoder(vision, output_dim=lm.d_model),
        image_patch_token_id=100280,
    )
    parent = tmp_path / "joint-olmo35" / "step1500"
    parent.mkdir(parents=True)
    (parent / "config.json").write_text(
        json.dumps({**mixed_recipe.metadata, "model": model.as_config_dict()})
    )

    from gantry.api import GitRepoState

    launch_factory = Mock(
        return_value=BeakerLaunchConfig(
            name="mixed-merged-test",
            cmd=["train"],
            git=GitRepoState(
                repo="allenai/OLMo-core",
                repo_url="https://github.com/allenai/OLMo-core",
                ref="a" * 40,
                branch="vision",
            ),
        )
    )
    monkeypatch.setattr(vision_alignment, "build_launch_config", launch_factory)

    def build(*overrides, num_nodes=8, defaults=True, launch=None):
        recipe = [
            f"--recipe.max_tokens={MERGED_STEPS * MERGED_BATCH}",
            "--recipe.text_mean_loss_weight=65500.0",
        ]
        return build_config(
            CliContext(
                script="ladders/olmoe3/workloads/mixed_merged_mt_lc.py",
                cmd=SubCmd.dry_run,
                run_name="mixed-merged-test",
                cluster="ai2/holmes",
                overrides=[
                    f"--recipe.parent_checkpoint={parent}",
                    f"--recipe.output_root={tmp_path}/outputs",
                    f"--recipe.work_dir={tmp_path}/cache",
                    "--recipe.visual_data=stage1_v3",
                    *(recipe if defaults else []),
                    *overrides,
                ],
            ),
            text_config=text,
            launch=launch,
            text_source=_MergedStreamConfig(),
            num_nodes=num_nodes,
        )

    return SimpleNamespace(build=build, text=text, lm=lm)


def test_merged_stage_takes_its_shape_from_the_text_config(merged_stage):
    from olmo_core.data.multimodal.pretraining_replay import ComposableTextReplayConfig
    from olmo_core.internal.vision_alignment_data import STAGE1_V3_MEAN_LOSS_WEIGHTS

    config = merged_stage.build()
    assert config.recipe.sequence_length == MERGED_LENGTH
    assert config.data_loader.sequence_length == MERGED_LENGTH
    assert config.train_module.max_sequence_length == MERGED_LENGTH
    assert config.data_loader.global_batch_size == MERGED_BATCH
    # One 65K sequence per micro-batch, as the text stage runs.
    assert config.train_module.rank_microbatch_size == MERGED_LENGTH
    assert config.trainer.max_duration == Duration.tokens(MERGED_STEPS * MERGED_BATCH)
    assert config.process_group_timeout_seconds == 7200.0
    assert config.launch.num_nodes == 8

    # The text stage's own stream, read from its prepared indexes, PAD fed as EOS.
    replay = config.dataset.sources["text_midtraining"]
    assert isinstance(replay, ComposableTextReplayConfig)
    assert replay.source == _MergedStreamConfig()
    assert replay.work_dir == "/text-team/merged-cache"
    tokenizer = TokenizerConfig.dolma2()
    assert (replay.pad_token_id, replay.eos_token_id) == (
        tokenizer.pad_token_id,
        tokenizer.eos_token_id,
    )
    # Loss allocation: the measured text mean, the v3 means (identical at 65K), text 90%.
    assert config.dataset.mean_loss_weight["text_midtraining"] == 65500.0
    assert {
        k: v for k, v in config.dataset.mean_loss_weight.items() if k != "text_midtraining"
    } == STAGE1_V3_MEAN_LOSS_WEIGHTS
    assert config.dataset.target_loss_mass["text_midtraining"] == 0.9
    # Packing scales with the sequence: 64 crops and 48 candidates per 8,192 tokens.
    assert (config.data_loader.pack_max_crops, config.data_loader.pack_buffer_size) == (512, 384)


@dataclass
class _MultiAnnotationConfig(PixMoCapDatasetConfig):
    """A stand-in source with ``annotation_sampling``, as the multi-annotation sources have."""

    annotation_sampling: str = "all"
    max_turns_per_doc: int | None = None


@dataclass
class _HighResConfig(_MultiAnnotationConfig):
    """A stand-in source with the high-resolution option, as the pointing sources have."""

    p_high_res: float = 0.0
    high_res_max_crops: int = 24


def _stub_stage1_v3_sources(
    monkeypatch, cls=_MultiAnnotationConfig, plain_names: tuple[str, ...] = ()
) -> list[str]:
    from olmo_core.internal.vision_alignment_data import STAGE1_V3_MEAN_LOSS_WEIGHTS

    names = list(STAGE1_V3_MEAN_LOSS_WEIGHTS)
    plain = set(plain_names)
    monkeypatch.setattr(
        vision_midtraining,
        "build_stage1_v3_sources",
        lambda phase, sequence_length, artifact_root, **kwargs: {
            name: (_MultiAnnotationConfig if name in plain else cls)(
                dataset_path=f"/data/{name}", max_sequence_length=sequence_length
            )
            for name in names
        },
    )
    return names


@pytest.mark.parametrize("documents", [False, True])
def test_merged_stage_annotation_documents(merged_stage, monkeypatch, documents):
    """``--recipe.annotation_documents`` switches the multi-annotation sources from one sampled
    annotation per example to every annotation as a document, with their calibrated means."""
    from olmo_core.internal.vision_alignment_data import (
        STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS,
        STAGE1_V3_MEAN_LOSS_WEIGHTS,
    )

    _stub_stage1_v3_sources(monkeypatch)
    config = merged_stage.build(*(["--recipe.annotation_documents=true"] if documents else []))
    visual = {k: v for k, v in config.dataset.sources.items() if k != "text_midtraining"}
    assert {source.annotation_sampling for source in visual.values()} == {
        "documents" if documents else "one"
    }
    means = {k: v for k, v in config.dataset.mean_loss_weight.items() if k != "text_midtraining"}
    assert means == (
        STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS if documents else STAGE1_V3_MEAN_LOSS_WEIGHTS
    )
    assert config.dataset.target_loss_mass["text_midtraining"] == 0.9


@pytest.mark.parametrize("layout", ["documents", "sequence", "branched"])
def test_merged_stage_annotation_layout(merged_stage, monkeypatch, layout):
    """``--recipe.annotation_layout`` switches multi-annotation sources between ``documents``,
    chunked ``sequence``, and prefix-shared ``branched`` (``annotation_sampling="all"``); the
    documents means and loss shares hold across all three since every annotation keeps its weight.
    """
    from olmo_core.internal.vision_alignment_data import (
        STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS,
    )

    _stub_stage1_v3_sources(monkeypatch)
    config = merged_stage.build(
        "--recipe.visual_data=stage1_v6", f"--recipe.annotation_layout={layout}"
    )
    visual = {k: v for k, v in config.dataset.sources.items() if k != "text_midtraining"}
    expected_sampling = "all" if layout == "branched" else layout
    assert {source.annotation_sampling for source in visual.values()} == {expected_sampling}
    means = {k: v for k, v in config.dataset.mean_loss_weight.items() if k != "text_midtraining"}
    assert means == STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS


def test_merged_stage_high_res_share(merged_stage, monkeypatch):
    """``--recipe.high_res_share.<source>`` sets the named sources' ``p_high_res`` and crop
    budget and leaves the others, the loss shares and the calibrated means alone."""
    from olmo_core.internal.vision_alignment_data import (
        STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS,
        STAGE1_V3_MEAN_LOSS_WEIGHTS,
    )

    names = list(STAGE1_V3_MEAN_LOSS_WEIGHTS)
    first, plain = names[0], names[-1]
    _stub_stage1_v3_sources(monkeypatch, cls=_HighResConfig, plain_names=(plain,))
    base = merged_stage.build("--recipe.visual_data=stage1_v6")
    config = merged_stage.build(
        "--recipe.visual_data=stage1_v6",
        f"--recipe.high_res_share.{first}=0.3",
        "--recipe.high_res_max_crops=16",
    )
    sources = config.dataset.sources
    assert sources[first].p_high_res == 0.3 and sources[first].high_res_max_crops == 16
    others = [s for n, s in sources.items() if n not in (first, plain, "text_midtraining")]
    assert others and all(s.p_high_res == 0.0 and s.high_res_max_crops == 24 for s in others)
    assert config.dataset.mean_loss_weight == base.dataset.mean_loss_weight
    assert config.dataset.target_loss_mass == base.dataset.target_loss_mass
    means = {k: v for k, v in config.dataset.mean_loss_weight.items() if k != "text_midtraining"}
    assert means == STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS

    for override, message in (
        ("--recipe.high_res_share.no_such_source=0.3", "no visual source"),
        (f"--recipe.high_res_share.{plain}=0.3", "no high-resolution option"),
        (f"--recipe.high_res_share.{first}=1.5", "must be in"),
        (f"--recipe.high_res_share.{first}=true", "numeric"),
    ):
        with pytest.raises(OLMoConfigurationError, match=message):
            merged_stage.build("--recipe.visual_data=stage1_v6", override)
    with pytest.raises(OLMoConfigurationError, match="high_res_max_crops"):
        merged_stage.build("--recipe.visual_data=stage1_v6", "--recipe.high_res_max_crops=0")


def test_merged_stage_shard_sources(merged_stage, monkeypatch):
    """``--recipe.shard_sources`` adds image-text shards datasets at their shares of the visual
    loss, scaling the recipe's other shares, with their means and per-source options."""
    from olmo_core.data.multimodal.image_text_shards import ImageTextShardsDatasetConfig

    names = _stub_stage1_v3_sources(monkeypatch, cls=_HighResConfig)
    v6 = "--recipe.visual_data=stage1_v6"
    eq = [
        "--recipe.shard_sources.docgenome_eq=/data/docgenome",
        "--recipe.shard_loss_shares.docgenome_eq=0.02",
        "--recipe.shard_mean_loss_weights.docgenome_eq=41.5",
    ]
    base = merged_stage.build(v6)
    config = merged_stage.build(
        v6,
        *eq,
        "--recipe.shard_kinds.docgenome_eq=equation",
        "--recipe.shard_keep_columns.docgenome_eq=keep",
        "--recipe.shard_max_crops.docgenome_eq=4",
        "--recipe.shard_sources.pubtables=/data/pubtables",
        "--recipe.shard_loss_shares.pubtables=0.03",
        "--recipe.shard_mean_loss_weights.pubtables=900",
        "--recipe.high_res_share.pubtables=0.3",
    )
    sources = config.dataset.sources
    eq_source, pages = sources["docgenome_eq"], sources["pubtables"]
    assert isinstance(eq_source, ImageTextShardsDatasetConfig)
    assert eq_source.dataset_path == "/data/docgenome" and eq_source.split == "train"
    assert eq_source.kinds == ("equation",) and eq_source.keep_column == "keep"
    assert eq_source.style == "olmocr_eq"
    assert eq_source.max_crops == 4 and eq_source.p_high_res == 0.0
    assert eq_source.message_format == "document" and eq_source.loss_token_weighting == "none"
    assert eq_source.max_sequence_length == config.recipe.sequence_length
    assert (
        pages.kinds is None
        and pages.keep_column is None
        and pages.max_crops == 8
        and pages.style == "olmocr"
    )
    assert pages.p_high_res == 0.3 and pages.high_res_max_crops == 24
    styled = merged_stage.build(
        v6,
        *eq,
        "--recipe.shard_kinds.docgenome_eq=equation",
        "--recipe.shard_styles.docgenome_eq=custom_eq",
    )
    assert styled.dataset.sources["docgenome_eq"].style == "custom_eq"
    assert set(sources) == set(base.dataset.sources) | {"docgenome_eq", "pubtables"}

    # The two sources take 5% of the visual loss; every other visual share is scaled by 0.95.
    mass, base_mass = config.dataset.target_loss_mass, base.dataset.target_loss_mass
    visual = 1.0 - mass["text_midtraining"]
    assert mass["text_midtraining"] == pytest.approx(base_mass["text_midtraining"])
    assert mass["docgenome_eq"] == pytest.approx(0.02 * visual)
    assert mass["pubtables"] == pytest.approx(0.03 * visual)
    for name, share in base_mass.items():
        if name != "text_midtraining":
            assert mass[name] == pytest.approx(0.95 * share)
    assert sum(mass.values()) == pytest.approx(sum(base_mass.values()))
    means = config.dataset.mean_loss_weight
    assert means["docgenome_eq"] == 41.5 and means["pubtables"] == 900.0
    assert {k: v for k, v in means.items() if k not in ("docgenome_eq", "pubtables")} == (
        base.dataset.mean_loss_weight
    )

    for overrides, message in (
        (eq[:2], "shard_mean_loss_weights is missing"),
        ([eq[0], eq[2]], "shard_loss_shares is missing"),
        (eq[1:], "shard_sources does not have"),
        ([*eq, "--recipe.shard_kinds.other=page"], "shard_sources does not have"),
        ([*eq, "--recipe.shard_styles.other=olmocr_table"], "shard_sources does not have"),
        ([*eq, "--recipe.shard_styles.docgenome_eq="], "style tag"),
        ([*eq, "--recipe.shard_max_crops.docgenome_eq=0"], "positive integer"),
        ([*eq, "--recipe.shard_max_crops.docgenome_eq=true"], "numeric"),
        ([*eq, "--recipe.shard_loss_shares.docgenome_eq=1.0"], "less than one"),
        ([*eq, "--recipe.shard_loss_shares.docgenome_eq=true"], "numeric"),
        ([*eq, "--recipe.shard_mean_loss_weights.docgenome_eq=0"], "must be positive"),
        ([*eq, "--recipe.shard_kinds.docgenome_eq=equation,,table"], "comma-separated"),
        ([s.replace("docgenome_eq", names[0]) for s in eq], "already sources"),
        ([s.replace("docgenome_eq", "text_midtraining") for s in eq], "already sources"),
    ):
        with pytest.raises(OLMoConfigurationError, match=message):
            merged_stage.build(v6, *overrides)


def test_shard_sources_need_stage1_visual_data(mixed_recipe):
    with pytest.raises(OLMoConfigurationError, match="stage1_v3 to stage1_v7"):
        mixed_recipe.build(
            "--recipe.shard_sources.docgenome_eq=/data/docgenome",
            "--recipe.shard_loss_shares.docgenome_eq=0.02",
            "--recipe.shard_mean_loss_weights.docgenome_eq=41.5",
        )


def test_annotation_layout_rejects_unknown_value(mixed_recipe):
    with pytest.raises(OLMoConfigurationError, match="annotation_layout"):
        mixed_recipe.build("--recipe.annotation_layout=branches")
    with pytest.raises(OLMoConfigurationError, match="annotation_layout"):
        mixed_recipe.build("--recipe.annotation_layout=branched")


def test_merged_stage_v5_trains_documents_with_its_loss_shares(merged_stage, monkeypatch):
    """``stage1_v5``: v3's sources with every annotation as a document, the documents means, and
    v3's loss shares with PixMo-Points v2 scaled to keep its positions per step."""
    from olmo_core.internal.vision_alignment_data import (
        STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS,
        STAGE1_V3_LOSS_TARGETS,
        STAGE1_V5_LOSS_TARGETS,
        STAGE1_V5_POINTING_SCALE,
    )

    _stub_stage1_v3_sources(monkeypatch)
    config = merged_stage.build("--recipe.visual_data=stage1_v5")
    visual = {k: v for k, v in config.dataset.sources.items() if k != "text_midtraining"}
    assert {source.annotation_sampling for source in visual.values()} == {"documents"}
    means = {k: v for k, v in config.dataset.mean_loss_weight.items() if k != "text_midtraining"}
    assert means == STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS
    assert sum(STAGE1_V5_LOSS_TARGETS.values()) == pytest.approx(1.0)
    ratio = {name: STAGE1_V5_LOSS_TARGETS[name] / STAGE1_V3_LOSS_TARGETS[name] for name in visual}
    others = {r for name, r in ratio.items() if name != "pixmo_points_v2"}
    assert max(others) == pytest.approx(min(others))
    assert ratio["pixmo_points_v2"] / min(others) == pytest.approx(STAGE1_V5_POINTING_SCALE)
    assert config.dataset.target_loss_mass["text_midtraining"] == 0.9


def test_merged_stage_v6_caps_the_repeated_sources(merged_stage, monkeypatch):
    """``stage1_v6``: documents as v5, PixMo-Cap and PixMo-Count down, the large OCR sources up, the
    loss shares still summing to one."""
    from olmo_core.internal.vision_alignment_data import (
        STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS,
        STAGE1_V5_LOSS_TARGETS,
        STAGE1_V6_LOSS_TARGETS,
    )

    _stub_stage1_v3_sources(monkeypatch)
    config = merged_stage.build("--recipe.visual_data=stage1_v6")
    visual = {k: v for k, v in config.dataset.sources.items() if k != "text_midtraining"}
    assert {source.annotation_sampling for source in visual.values()} == {"documents"}
    means = {k: v for k, v in config.dataset.mean_loss_weight.items() if k != "text_midtraining"}
    assert means == STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS
    assert sum(STAGE1_V6_LOSS_TARGETS.values()) == pytest.approx(1.0)
    for name in ("pixmo_caption", "pixmo_transcript", "pixmo_count_v2", "olmocr_documents"):
        assert STAGE1_V6_LOSS_TARGETS[name] < STAGE1_V5_LOSS_TARGETS[name]
    for name in ("text_rich_doc", "text_rich_table", "text_rich_chart", "nvidia_synth_en"):
        assert STAGE1_V6_LOSS_TARGETS[name] > 1.9 * STAGE1_V5_LOSS_TARGETS[name]
    assert config.dataset.target_loss_mass["text_midtraining"] == 0.9


def test_merged_stage_nemotron_caption_overrides(merged_stage, monkeypatch, tmp_path):
    """``--recipe.nemotron_caption_overrides.<source>=<file>`` points the named Nemotron sources
    at a caption overrides file and requires explicit ``dataset.mean_loss_weight.<source>``."""
    from olmo_core.internal.vision_alignment_data import STAGE1_V7_NEMOTRON_EPOCHS

    names = _stub_stage1_v3_sources(monkeypatch)
    store = tmp_path / "nemotron_openimages_1.arrow"
    store.write_bytes(b"")  # the recipe checks that the file is there; the loader reads it
    option = "--recipe.nemotron_caption_overrides"
    base = merged_stage.build("--recipe.visual_data=stage1_v7")
    assert all(
        base.dataset.sources[name].caption_overrides is None for name in STAGE1_V7_NEMOTRON_EPOCHS
    )
    # Recaptioning without supplying an updated mean is refused.
    with pytest.raises(OLMoConfigurationError, match="Supply calibrated dataset.mean_loss_weight"):
        merged_stage.build(
            "--recipe.visual_data=stage1_v7", f"{option}.nemotron_openimages_1={store}"
        )
    config = merged_stage.build(
        "--recipe.visual_data=stage1_v7",
        f"{option}.nemotron_openimages_1={store}",
        "--dataset.mean_loss_weight.nemotron_openimages_1=700.5",
    )
    sources = config.dataset.sources
    assert sources["nemotron_openimages_1"].caption_overrides == str(store)
    assert all(
        sources[name].caption_overrides is None
        for name in STAGE1_V7_NEMOTRON_EPOCHS
        if name != "nemotron_openimages_1"
    )
    assert config.dataset.mean_loss_weight["nemotron_openimages_1"] == 700.5
    assert config.dataset.target_loss_mass == base.dataset.target_loss_mass
    assert set(sources) == set(base.dataset.sources)

    # Pruning the recaptioned source or clearing caption_overrides back to None needs no mean.
    pruned = merged_stage.build(
        "--recipe.visual_data=stage1_v7",
        f"{option}.nemotron_openimages_1={store}",
        "--recipe.visual_loss_share_scale.nemotron_openimages_1=0.0",
    )
    assert "nemotron_openimages_1" not in pruned.dataset.sources
    cleared = merged_stage.build(
        "--recipe.visual_data=stage1_v7",
        f"{option}.nemotron_openimages_1={store}",
        "--dataset.sources.nemotron_openimages_1.caption_overrides=null",
    )
    assert cleared.dataset.sources["nemotron_openimages_1"].caption_overrides is None

    # Combining nemotron_keep_rows and nemotron_caption_overrides on the same source still
    # requires recalibration even if only one override is cleared back to None.
    keep_path = "/data/nemotron_openimages_1.keep_rows.json"
    with pytest.raises(OLMoConfigurationError, match="Supply calibrated dataset.mean_loss_weight"):
        merged_stage.build(
            "--recipe.visual_data=stage1_v7",
            f"{option}.nemotron_openimages_1={store}",
            f"--recipe.nemotron_keep_rows.nemotron_openimages_1={keep_path}",
            "--dataset.sources.nemotron_openimages_1.caption_overrides=null",
        )
    both = merged_stage.build(
        "--recipe.visual_data=stage1_v7",
        f"{option}.nemotron_openimages_1={store}",
        f"--recipe.nemotron_keep_rows.nemotron_openimages_1={keep_path}",
        "--dataset.mean_loss_weight.nemotron_openimages_1=316.05",
    )
    assert both.dataset.sources["nemotron_openimages_1"].caption_overrides == str(store)
    assert both.dataset.sources["nemotron_openimages_1"].keep_rows_path == keep_path
    assert both.dataset.mean_loss_weight["nemotron_openimages_1"] == pytest.approx(316.05)

    first = names[0]
    for override, message in (
        (f"{option}.no_such_source={store}", "no Nemotron source 'no_such_source'"),
        (f"{option}.{first}={store}", f"no Nemotron source '{first}'"),
        (f"{option}.nemotron_openimages_1={tmp_path / 'missing.arrow'}", "is not a file"),
        (f"{option}.nemotron_openimages_1={tmp_path}", "is not a file"),
    ):
        with pytest.raises(OLMoConfigurationError, match=message):
            merged_stage.build("--recipe.visual_data=stage1_v7", override)
    # The Nemotron sources are stage1_v7's.
    with pytest.raises(OLMoConfigurationError, match="no Nemotron source"):
        merged_stage.build(
            "--recipe.visual_data=stage1_v6", f"{option}.nemotron_openimages_1={store}"
        )


def test_merged_stage_v7_adds_the_nemotron_sources(merged_stage, monkeypatch):
    """``stage1_v7``. Its base split: the Nemotron sources funded by the OCR group, the CoSyn and
    olmOCR sets capped at five passes with their loss moved to the Nemotron captions and reasoning
    sets, every other v6 source at its v6 share, and a text loss share that keeps v6's split of
    positions per step. On top of it, MolmoPoint-GUISyn and the passes of the 256K hero set: PixMo-
    Points halved, the base caps restated over the hero, the fresh sources at five, every other
    source at the base split's loss per step, and the positions vision leaves to the text."""
    from olmo_core.internal.vision_alignment_data import (
        STAGE1_POSITIONS_PER_LOSS_TOKEN,
        STAGE1_V3_DOCUMENTS_FILTERED_POINTING_MEAN_LOSS_WEIGHTS,
        STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS,
        STAGE1_V3_GROUPS,
        STAGE1_V3_MEAN_LOSS_WEIGHTS,
        STAGE1_V3_SOURCE_SIZES,
        STAGE1_V6_LOSS_TARGETS,
        STAGE1_V6_REFERENCE_VISUAL_LOSS_MASS,
        STAGE1_V7_BASE_LOSS_TARGETS,
        STAGE1_V7_BASE_TEXT_LOSS_SHARE,
        STAGE1_V7_CAPPED_SOURCES,
        STAGE1_V7_GUI_SYN_MEAN_LOSS_WEIGHT,
        STAGE1_V7_LOSS_TARGETS,
        STAGE1_V7_NEMOTRON_CAPTION_PASSES,
        STAGE1_V7_NEMOTRON_CAPTIONS,
        STAGE1_V7_NEMOTRON_EPOCHS,
        STAGE1_V7_NEMOTRON_MEAN_LOSS_WEIGHTS,
        STAGE1_V7_NEMOTRON_REASONING,
        STAGE1_V7_NEMOTRON_SOURCE_SIZES,
        STAGE1_V7_PASS_CAP,
        STAGE1_V7_PASS_CAPS,
        STAGE1_V7_POINTS_SCALE,
        STAGE1_V7_RUN_PASS_CAPS,
        STAGE1_V7_RUN_PASSES,
        STAGE1_V7_TEXT_LOSS_SHARE,
        stage1_run_passes,
    )

    _stub_stage1_v3_sources(monkeypatch)
    config = merged_stage.build("--recipe.visual_data=stage1_v7")
    visual = {k: v for k, v in config.dataset.sources.items() if k != "text_midtraining"}
    assert set(visual) == (
        set(STAGE1_V3_MEAN_LOSS_WEIGHTS) | set(STAGE1_V7_NEMOTRON_EPOCHS) | {"gui_syn"}
    )
    gui = visual["gui_syn"]
    assert (gui.message_format, gui.annotation_sampling) == ("document", "documents")
    assert gui.max_sequence_length == config.recipe.sequence_length
    for name in STAGE1_V7_NEMOTRON_EPOCHS:
        assert visual[name].subset == name
        assert visual[name].message_format == "document"
    means = {k: v for k, v in config.dataset.mean_loss_weight.items() if k != "text_midtraining"}
    assert means == {
        **STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS,
        **STAGE1_V3_DOCUMENTS_FILTERED_POINTING_MEAN_LOSS_WEIGHTS,
        **STAGE1_V7_NEMOTRON_MEAN_LOSS_WEIGHTS,
        "gui_syn": STAGE1_V7_GUI_SYN_MEAN_LOSS_WEIGHT,
    }
    unfiltered_v7 = merged_stage.build(
        "--recipe.visual_data=stage1_v7", "--recipe.filter_pointing_audit=false"
    )
    assert {
        k: v for k, v in unfiltered_v7.dataset.mean_loss_weight.items() if k != "text_midtraining"
    } == {
        **STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS,
        **STAGE1_V7_NEMOTRON_MEAN_LOSS_WEIGHTS,
        "gui_syn": STAGE1_V7_GUI_SYN_MEAN_LOSS_WEIGHT,
    }
    assert sum(STAGE1_V7_BASE_LOSS_TARGETS.values()) == pytest.approx(1.0)

    sizes = {**STAGE1_V3_SOURCE_SIZES, **STAGE1_V7_NEMOTRON_SOURCE_SIZES}
    weights = {**STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS, **STAGE1_V7_NEMOTRON_MEAN_LOSS_WEIGHTS}

    def passes(name):
        loss = STAGE1_V7_BASE_LOSS_TARGETS[name] * STAGE1_V6_REFERENCE_VISUAL_LOSS_MASS
        return loss / (sizes[name] * weights[name])

    capped = {n for names in STAGE1_V7_CAPPED_SOURCES.values() for n in names}
    assert all(passes(n) <= STAGE1_V7_PASS_CAPS[n] + 1e-9 for n in capped)
    assert passes("cosyn_chemical_exp") == pytest.approx(STAGE1_V7_PASS_CAP)
    assert passes("synth_receipts_en") == pytest.approx(STAGE1_V7_PASS_CAP)
    assert passes("textocr") == pytest.approx(STAGE1_V7_PASS_CAPS["textocr"])
    # olmOCR documents was under the cap; the receipts and TextOCR loss raises it to the cap (with
    # the tokenizer.json-split means; just under it with the earlier split's).
    assert 4.5 < passes("olmocr_documents") <= STAGE1_V7_PASS_CAP + 1e-9
    ocr = set(STAGE1_V3_GROUPS["ocr"])
    untouched = set(STAGE1_V6_LOSS_TARGETS) - ocr - capped
    assert {
        round(STAGE1_V7_BASE_LOSS_TARGETS[n] / STAGE1_V6_LOSS_TARGETS[n], 12) for n in untouched
    } == {1.0}
    text_rich = {n for n in ocr if n.startswith("text_rich_")}
    rich_ratios = [STAGE1_V7_BASE_LOSS_TARGETS[n] / STAGE1_V6_LOSS_TARGETS[n] for n in text_rich]
    synth_ratio = (
        STAGE1_V7_BASE_LOSS_TARGETS["nvidia_synth_en"] / STAGE1_V6_LOSS_TARGETS["nvidia_synth_en"]
    )
    # Both OCR-funded; the text-rich sources also top the captions up, in their ratio.
    assert max(rich_ratios) == pytest.approx(min(rich_ratios))
    assert max(rich_ratios) < synth_ratio < 0.8
    assert all(
        passes(n) == pytest.approx(STAGE1_V7_NEMOTRON_CAPTION_PASSES)
        for n in STAGE1_V7_NEMOTRON_CAPTIONS
    )
    reasoning_passes = {round(passes(n), 9) for n in STAGE1_V7_NEMOTRON_REASONING}
    assert len(reasoning_passes) == 1 and reasoning_passes.pop() > 2.0
    assert passes("nemotron_textcaps") == pytest.approx(
        STAGE1_V7_NEMOTRON_EPOCHS["nemotron_textcaps"]
    )

    def text_position_fraction(text_share, targets):
        visual = sum(s * STAGE1_POSITIONS_PER_LOSS_TOKEN[n] for n, s in targets.items())
        return text_share / (text_share + (1 - text_share) * visual)

    assert text_position_fraction(STAGE1_V7_BASE_TEXT_LOSS_SHARE, STAGE1_V7_BASE_LOSS_TARGETS) == (
        pytest.approx(text_position_fraction(0.9, STAGE1_V6_LOSS_TARGETS))
    )
    assert sum(STAGE1_V7_LOSS_TARGETS.values()) == pytest.approx(1.0)
    assert set(STAGE1_V7_LOSS_TARGETS) == set(STAGE1_V7_BASE_LOSS_TARGETS) | {"gui_syn"}

    def step_loss(targets, text_share):
        # Per-source loss per step at v6's positions per step, in units of v6's visual loss.
        visual_positions = sum(s * STAGE1_POSITIONS_PER_LOSS_TOKEN[n] for n, s in targets.items())
        v6_positions = 9.0 + sum(
            s * STAGE1_POSITIONS_PER_LOSS_TOKEN[n] for n, s in STAGE1_V6_LOSS_TARGETS.items()
        )
        text = text_share / (1 - text_share)
        scale = v6_positions / (text + visual_positions)
        return {n: s * scale for n, s in targets.items()}, text * scale

    base, base_text = step_loss(STAGE1_V7_BASE_LOSS_TARGETS, STAGE1_V7_BASE_TEXT_LOSS_SHARE)
    v7, v7_text = step_loss(STAGE1_V7_LOSS_TARGETS, STAGE1_V7_TEXT_LOSS_SHARE)
    assert base_text == pytest.approx(9.0)  # the base split keeps v6's text per step
    assert 1.05 * base_text < v7_text < 1.2 * base_text
    assert stage1_run_passes("pixmo_points_v2", base["pixmo_points_v2"]) > 24
    assert v7["pixmo_points_v2"] == pytest.approx(STAGE1_V7_POINTS_SCALE * base["pixmo_points_v2"])
    for name, cap in STAGE1_V7_RUN_PASS_CAPS.items():
        assert stage1_run_passes(name, v7[name]) == pytest.approx(cap)
    for name, run_passes in STAGE1_V7_RUN_PASSES.items():
        assert stage1_run_passes(name, v7[name]) == pytest.approx(run_passes)
    untouched = (
        set(base) - set(STAGE1_V7_RUN_PASS_CAPS) - set(STAGE1_V7_RUN_PASSES) - {"pixmo_points_v2"}
    )
    assert {"pixmo_count_v2", "text_rich_doc", "plot_qa", "pixmo_clocks"} <= untouched
    for name in untouched:
        assert v7[name] == pytest.approx(base[name])
    assert config.recipe.text_loss_share == 0.9
    assert config.dataset.target_loss_mass["text_midtraining"] == 0.9
    explicit = merged_stage.build("--recipe.visual_data=stage1_v7", "--recipe.text_loss_share=0.88")
    assert explicit.dataset.target_loss_mass["text_midtraining"] == 0.88


def test_merged_stage_passes_text_document_masking(merged_stage):
    """The 256K text stage's document masking reaches the text replay; off by default."""
    default = merged_stage.build().dataset.sources["text_midtraining"]
    assert default.document_masking is False and default.chunked_source is None
    replay = merged_stage.build(
        "--recipe.text_document_masking=true",
        "--recipe.text_chunked_source=0",
        "--recipe.text_chunk_length=8192",
    ).dataset.sources["text_midtraining"]
    assert (replay.document_masking, replay.chunked_source, replay.chunk_length) == (True, 0, 8192)


def test_annotation_documents_needs_stage1_data(mixed_recipe):
    with pytest.raises(OLMoConfigurationError, match="annotation_documents"):
        mixed_recipe.build("--recipe.annotation_documents=true")


def test_merged_stage_lm_takes_the_text_stage_runtime(merged_stage):
    """The parent's LM was built with the 8K runtime; the 65K stage recomputes every block and
    shares the expert-parallel dispatch and combine scratch, as the text stage does."""
    assert merged_stage.lm.recompute_each_block is False
    config = merged_stage.build()
    lm = config.model.lm
    assert lm.recompute_each_block is True
    eps = [b.ep for b in [lm.block, *(lm.block_overrides or {}).values()] if b.ep is not None]
    assert eps, "the OLMo 3.5 fixture has expert-parallel blocks"
    assert all(ep.share_dispatch_out and ep.share_combine_out for ep in eps)


def test_merged_stage_requires_its_budget_and_text_mean(merged_stage):
    with pytest.raises(OLMoConfigurationError, match="recipe.max_tokens"):
        merged_stage.build("--recipe.text_mean_loss_weight=65500.0", defaults=False)
    with pytest.raises(OLMoConfigurationError, match="text_mean_loss_weight"):
        merged_stage.build(f"--recipe.max_tokens={MERGED_BATCH}", defaults=False)
    with pytest.raises(OLMoConfigurationError, match="sequence length"):
        merged_stage.build("--recipe.sequence_length=8192")
    with pytest.raises(OLMoConfigurationError, match="finite and positive"):
        merged_stage.build("--recipe.text_mean_loss_weight=0")


def test_merged_stage_pack_knobs(merged_stage):
    config = merged_stage.build("--recipe.pack_max_crops=400", "--recipe.pack_buffer_size=128")
    assert (config.data_loader.pack_max_crops, config.data_loader.pack_buffer_size) == (400, 128)


def test_merged_stage_runs_on_the_given_nodes(merged_stage):
    from gantry.api import GitRepoState

    theirs = BeakerLaunchConfig(
        name="ladders-merged",
        cmd=["train"],
        git=GitRepoState(
            repo="allenai/scaling-ladders",
            repo_url="https://github.com/allenai/scaling-ladders",
            ref="a" * 40,
            branch="main",
        ),
    )
    assert merged_stage.build(launch=theirs).launch.num_nodes == 8
    assert merged_stage.build(launch=theirs, num_nodes=None).launch.num_nodes == 2


def test_merged_stage_isolates_dead_embedding_rows(merged_stage, mixed_recipe):
    """Padding feeds EOS and the input embeddings clip on their own with wd=0; the 8K recipe is unchanged."""
    config = merged_stage.build()
    eos = TokenizerConfig.dolma2().eos_token_id
    assert config.train_module.padding_input_token_id == eos
    groups = {tuple(g.params): g.opts for g in config.train_module.optim.group_overrides}
    assert groups[("*lm.embeddings.weight",)] == {
        "weight_decay": 0.0,
        "scheduler_name": "embeddings",
    }
    # Stale bare 'embeddings.weight' must never remain unprefixed.
    assert ("embeddings.weight",) not in groups
    # *lm.embeddings.weight must appear in exactly one override group.
    assert (
        sum("*lm.embeddings.weight" in g.params for g in config.train_module.optim.group_overrides)
        == 1
    )
    schedulers = config.train_module.scheduler.schedulers
    assert schedulers["embeddings"] == config.train_module.scheduler.default
    eight_k = mixed_recipe.build()
    assert eight_k.train_module.padding_input_token_id is None
    assert "embeddings" not in eight_k.train_module.scheduler.schedulers
    assert all(
        g.params != ["*lm.embeddings.weight"] for g in eight_k.train_module.optim.group_overrides
    )


def test_stage1_v4_samples_each_source_by_passes_times_rows(merged_stage):
    """v4 keeps v3's sources and means and samples each source in proportion to its planned
    passes x rows; at its text share the text gets one pass's loss mass."""
    from olmo_core.internal.vision_alignment_data import (
        STAGE1_V3_SOURCE_SIZES,
        STAGE1_V4_EPOCHS,
        STAGE1_V4_LOSS_TARGETS,
        STAGE1_V4_VISUAL_LOSS_MASS,
    )

    text_mass = 2_277_632 * 65_500.0
    share = text_mass / (text_mass + STAGE1_V4_VISUAL_LOSS_MASS)
    config = merged_stage.build(
        "--recipe.visual_data=stage1_v4", f"--recipe.text_loss_share={share}"
    )
    assert config.recipe.visual_loss_shares == STAGE1_V4_LOSS_TARGETS
    weights = config.dataset.sampling_weights()
    planned = {
        name: STAGE1_V4_EPOCHS[name] * STAGE1_V3_SOURCE_SIZES[name] for name in STAGE1_V4_EPOCHS
    }
    visual = {name: weights[name] for name in planned}
    total_weight, total_planned = sum(visual.values()), sum(planned.values())
    for name in planned:
        assert visual[name] / total_weight == pytest.approx(planned[name] / total_planned, rel=1e-9)
    # Per text example, the vision examples drawn match the planned draws per text pass.
    assert sum(visual.values()) / weights["text_midtraining"] == pytest.approx(
        total_planned / 2_277_632, rel=1e-9
    )
    v3 = merged_stage.build()
    assert v3.recipe.visual_loss_shares != STAGE1_V4_LOSS_TARGETS


@pytest.mark.parametrize("text_emo", [None, {"causal_pool": True}])
def test_mixed_stage_routers_take_the_text_stage_emo(text_config, text_emo):
    """The parent's routers carry alignment's EMO choice (off); the stage's text config decides."""
    from olmo_core.internal.vision_midtraining import _build_model
    from olmo_core.nn.moe import EmoRouterConfig

    lm = OLMoDDPModelConfig.from_dict(text_config.config["model"])
    vision = VisionEncoderConfig()
    parent_model = MultimodalLMConfig(
        lm=lm,
        vision=vision,
        connector=VisionConnectorConfig.from_vision_encoder(vision, output_dim=lm.d_model),
        image_patch_token_id=100280,
    )
    text = json.loads(json.dumps(text_config.config))
    blocks = [text["model"]["block"], *text["model"]["block_overrides"].values()]
    routers = [b["routed_experts_router"] for b in blocks if b.get("routed_experts_router")]
    assert routers, "the OLMo 3.5 fixture has routed blocks"
    for router in routers:
        assert router.get("emo") is None
        if text_emo is not None:
            router["emo"] = EmoRouterConfig(
                eos_token_id=100257,
                min_document_expert_pool=router["top_k"],
                max_document_expert_pool=router["num_experts"],
                eval_document_expert_pool=router["num_experts"],
                **text_emo,
            ).as_config_dict()

    model = _build_model({"model": parent_model.as_config_dict()}, text)
    built = [
        b.routed_experts_router
        for b in [model.lm.block, *(model.lm.block_overrides or {}).values()]
        if getattr(b, "routed_experts_router", None) is not None
    ]
    assert len(built) == len(routers)
    for router in built:
        if text_emo is None:
            assert router.emo is None
        else:
            assert router.emo is not None and router.emo.causal_pool is True
            assert router.emo.max_document_expert_pool == router.num_experts


def test_midtraining_group_overrides_pass_strict_validation(text_config):
    """Normalized midtraining overrides validate strictly against DDP-wrapped MultimodalOLMoDDPModel."""
    import torch.nn as nn

    from olmo_core.config import DType
    from olmo_core.internal.vision_midtraining import _build_train_module
    from olmo_core.nn.layer_norm import LayerNormConfig, LayerNormType
    from olmo_core.nn.moe.v2.shared_experts import SharedExpertsConfig
    from olmo_core.nn.transformer import TransformerBlockType, TransformerType

    class _DDPWrapper(nn.Module):
        def __init__(self, module: nn.Module):
            super().__init__()
            self.module = module

        def named_fp8_weight_stores(self):
            return self.module.named_fp8_weight_stores()

    vision = VisionEncoderConfig(
        image_default_input_size=(28, 28),
        image_patch_size=14,
        image_emb_dim=32,
        image_num_heads=2,
        image_num_key_value_heads=2,
        image_num_layers=1,
        image_head_dim=16,
        image_mlp_dim=64,
        image_num_pos=5,
    )

    # 1. Fixture OLMo 3.5 model (has embedding_norm, lm_head.norm, routed experts).
    lm_fixture = OLMoDDPModelConfig.from_dict(text_config.config["model"])
    lm_fixture.n_layers = 2
    lm_fixture.block_overrides = {0: lm_fixture.block_overrides[0]}
    for block in (lm_fixture.block, *lm_fixture.block_overrides.values()):
        if hasattr(block.sequence_mixer, "use_experimental_kernels"):
            block.sequence_mixer.use_experimental_kernels = False
    wrapped_fixture = _DDPWrapper(
        MultimodalLMConfig(
            lm=lm_fixture,
            vision=vision,
            connector=VisionConnectorConfig.from_vision_encoder(
                vision, output_dim=lm_fixture.d_model
            ),
            image_patch_token_id=100280,
        ).build(init_device="meta")
    )

    # Inherited text config with bare 'embeddings.weight' (standard + merged stage).
    for pad_id in (None, 100257):
        tm = _build_train_module(
            8192,
            100_000,
            8192,
            text_only=False,
            text=text_config.config,
            lm=lm_fixture,
            padding_input_token_id=pad_id,
        )
        tm.optim._validate_group_overrides_globally([wrapped_fixture], strict=True)

    # Wildcard-prefixed text config (e.g. OLMoE3-dev '*embeddings.weight') with isolated embeddings.
    wildcard_text = json.loads(json.dumps(text_config.config))
    wildcard_text["train_module"]["optim"]["group_overrides"] = [
        {
            "params": ["*embeddings.weight", "*embedding_norm.weight"],
            "opts": {"weight_decay": 0.0},
            "_CLASS_": "olmo_core.optim.config.OptimGroupOverride",
        }
    ]
    tm_wildcard = _build_train_module(
        8192,
        100_000,
        8192,
        text_only=False,
        text=wildcard_text,
        lm=lm_fixture,
        padding_input_token_id=100257,
    )
    tm_wildcard.optim._validate_group_overrides_globally([wrapped_fixture], strict=True)

    # text=None on fixture model (standard + merged stage).
    for pad_id in (None, 100257):
        tm = _build_train_module(
            8192,
            100_000,
            8192,
            text_only=False,
            text=None,
            lm=lm_fixture,
            padding_input_token_id=pad_id,
        )
        tm.optim._validate_group_overrides_globally([wrapped_fixture], strict=True)

    # 2. Minimal OLMoDDPModel without embedding_norm or lm_head.layer_norm.
    lm_minimal = OLMoDDPModelConfig(
        name=TransformerType.moe_fused_v2,
        d_model=64,
        vocab_size=128,
        n_layers=2,
        block=OLMoDDPTransformerBlockConfig(
            name=TransformerBlockType.moe_fused_v2,
            sequence_mixer=AttentionConfig(n_heads=4),
            layer_norm=LayerNormConfig(name=LayerNormType.rms, bias=False),
            shared_experts=SharedExpertsConfig(
                d_model=64, hidden_size=64, num_experts=1, bias=False, dtype=DType.float32
            ),
        ),
        lm_head=LMHeadConfig(),
    )
    wrapped_minimal = _DDPWrapper(
        MultimodalLMConfig(
            lm=lm_minimal,
            vision=vision,
            connector=VisionConnectorConfig.from_vision_encoder(
                vision, output_dim=lm_minimal.d_model
            ),
            image_patch_token_id=1,
        ).build(init_device="meta")
    )
    for pad_id in (None, 100):
        tm = _build_train_module(
            8192,
            100_000,
            8192,
            text_only=False,
            text=None,
            lm=lm_minimal,
            padding_input_token_id=pad_id,
        )
        tm.optim._validate_group_overrides_globally([wrapped_minimal], strict=True)


def test_midtraining_defaults_and_stage1_source_settings(merged_stage, monkeypatch, tmp_path):
    """Default midtraining config enables non-finite step skipping, disables spike skipping, uses
    0.9 text loss share, caps sequence chunks at 4 turns, omits missing-page PDFA tasks, enables
    connector pre-norm on fresh stacks, and sets grounding audit/negative defaults."""
    from olmo_core.internal.vision_alignment_data import (
        STAGE1_PDFA_SOURCES,
        build_stage1_sa1b_points_source,
        build_stage1_v3_sources,
    )

    from .conftest import write_caption_manifest

    assert "pdfa_missing_page" not in STAGE1_PDFA_SOURCES
    assert "pdfa_missing_page_long" not in STAGE1_PDFA_SOURCES

    write_caption_manifest(tmp_path)
    v6_sources = build_stage1_v3_sources("joint", 65536, str(tmp_path))
    assert (
        v6_sources["pixmo_points_v2"].filter_audit,
        v6_sources["pixmo_points_v2"].n_easy_samples,
        v6_sources["pixmo_points_v2"].p_paired_negatives,
        v6_sources["pixmo_points_v2"].audit_style,
    ) == (False, 2, 0.25, ("aux_point_count", "aux_pointing"))
    v3_sources = build_stage1_v3_sources("joint", 65536, str(tmp_path), filter_pointing_audit=True)
    pts = v3_sources["pixmo_points_v2"]
    assert (pts.filter_audit, pts.n_easy_samples, pts.p_paired_negatives, pts.audit_style) == (
        True,
        1,
        0.125,
        None,
    )
    cnt = v3_sources["pixmo_count_v2"]
    assert (cnt.filter_audit, cnt.audit_style) == (True, None)
    cosyn = v3_sources["cosyn_point_v2"]
    assert (cosyn.filter_audit, cosyn.audit_style) == (True, None)
    assert build_stage1_sa1b_points_source(65536).n_easy_samples == 0
    assert hasattr(v3_sources["text_rich_doc"], "p_high_res")
    assert hasattr(v3_sources["textocr"], "p_high_res")

    _stub_stage1_v3_sources(monkeypatch)
    config = merged_stage.build(
        "--recipe.visual_data=stage1_v7",
        "--recipe.annotation_layout=sequence",
        "--dataset.sources.pixmo_points_v2.max_turns_per_doc=2",
    )
    assert config.train_module.optim.skip_spike_steps is False
    assert config.train_module.optim.skip_nonfinite_grad_steps is True
    assert config.dataset.target_loss_mass["text_midtraining"] == 0.9
    assert config.dataset.sources["dv_qa"].max_turns_per_doc == 4
    assert config.dataset.sources["pixmo_points_v2"].max_turns_per_doc == 2
    assert (
        MultimodalLMConfig.molmo2_vision_stack(
            config.model.lm, image_patch_token_id=100280
        ).connector.pre_norm
        is True
    )
    with pytest.raises(OLMoConfigurationError, match="Unknown PDFA"):
        merged_stage.build(
            "--recipe.visual_data=stage1_v7",
            "--recipe.pdfa_loss_shares.pdfa_missing_page=0.02",
            "--recipe.pdfa_mean_loss_weights.pdfa_missing_page=400.0",
        )


@pytest.mark.parametrize("pre_norm", [False, True])
@pytest.mark.parametrize("pooling_type", ["attention_meanq", "none"])
def test_connector_group_overrides_cover_all_connector_params_disjointly(pre_norm, pooling_type):
    """Connector optimizer groups match every connector parameter disjointly under strict=True."""
    from olmo_core.nn.transformer import TransformerConfig
    from olmo_core.nn.vision.connector import ImagePoolingType
    from olmo_core.optim.multimodal_optimizer import MultimodalOLMoDDPOptimizerConfig

    vision = VisionEncoderConfig(
        image_default_input_size=(28, 28),
        image_patch_size=14,
        image_emb_dim=32,
        image_num_heads=2,
        image_num_key_value_heads=2,
        image_num_layers=1,
        image_head_dim=16,
        image_mlp_dim=64,
        image_num_pos=5,
    )
    lm = TransformerConfig.olmo2_1M(vocab_size=64)
    connector_cfg = VisionConnectorConfig.from_vision_encoder(
        vision,
        output_dim=lm.d_model,
        mlp_hidden_size=32,
        pre_norm=pre_norm,
        pooling_type=ImagePoolingType(pooling_type),
    )
    model = MultimodalLMConfig(
        lm=lm, vision=vision, connector=connector_cfg, image_patch_token_id=1
    ).build(init_device="cpu")
    optim_cfg = MultimodalOLMoDDPOptimizerConfig(
        lr=1e-4,
        weight_decay=0.1,
        group_overrides=vision_alignment.connector_group_overrides(connector_cfg, 1e-4),
    )
    groups = optim_cfg.build_groups([model], strict=True)
    connector_groups = [g for g in groups if g.get("scheduler_name") == "connector"]
    matched = [name for g in connector_groups for name in g["named_params"]]
    expected = {f"connector.{name}" for name, _ in model.connector.named_parameters()}
    assert len(matched) == len(set(matched))  # strictly disjoint
    assert set(matched) == expected  # exhaustive
    by_wd = {g["weight_decay"]: set(g["named_params"]) for g in connector_groups}
    assert all(name.endswith(".weight") and "norm" not in name for name in by_wd[0.01])
    if 0.0 in by_wd:
        assert all(name.endswith(".bias") or "norm" in name for name in by_wd[0.0])
    else:
        assert not pre_norm and pooling_type == "none"


def test_extra_loss_shares_wiring_and_layout(merged_stage, monkeypatch):
    """Extended stage-1 visual sources wire into stage1_v7, honor annotation_layout and
    high_res_share, and reject invalid/missing means or unknown names."""
    from olmo_core.internal.vision_alignment_data import (
        STAGE1_EXTRA_SOURCES,
        build_stage1_extra_sources,
    )

    extras = build_stage1_extra_sources(65536)
    assert tuple(extras) == STAGE1_EXTRA_SOURCES
    assert extras["doclingmatix"].independent_turns is True
    assert extras["doclingmatix"].image_label_prefix == "Page "
    assert extras["pubtables_full_docs"].independent_turns is True
    assert extras["pubtables_full_docs"].image_label_prefix == "Page "
    assert extras["pubtables_full_docs"].style is None
    assert extras["lvis_points"].n_easy_samples == 2
    assert extras["localized_narratives"].style == "localized_narrative"
    assert extras["pixmo_multi_points_v2"].filter_audit is True
    assert extras["cosyn_derender"].branches_column == "branches"
    assert extras["datikz_v4"].branches_column == "branches"
    assert extras["chartnet_core"].branches_column == "branches"
    assert extras["chartnet_core"].dataset_path.endswith("chartnet/core_permissive_1m")
    assert extras["chartnet_multichart"].branches_column == "branches"
    assert "chartnet_human" not in extras
    assert extras["omniscience_captions"].keep_rows_path is not None
    assert extras["inaturalist"].strip_text_tags is False

    _stub_stage1_v3_sources(monkeypatch)
    extras_spec = {
        "doclingmatix": (0.01, 420.0),
        "pubtables_full_docs": (0.02, 1800.0),
        "cosyn_derender": (0.03, 550.0),
        "lvis_points": (0.03, 180.0),
        "olmocr_synthmix": (0.01, 620.0),
    }
    high_res = ("cosyn_derender", "lvis_points", "olmocr_synthmix")
    overrides = [
        "--recipe.visual_data=stage1_v7",
        "--recipe.annotation_layout=branched",
        *(
            flag
            for name, (share, mean) in extras_spec.items()
            for flag in (
                f"--recipe.extra_loss_shares.{name}={share}",
                f"--recipe.extra_mean_loss_weights.{name}={mean}",
            )
        ),
        *(f"--recipe.high_res_share.{name}=0.3" for name in high_res),
    ]
    config = merged_stage.build(*overrides)
    for name in ("doclingmatix", "pubtables_full_docs", "cosyn_derender", "lvis_points"):
        assert config.dataset.sources[name].annotation_sampling == "all"
    for name in high_res:
        assert config.dataset.sources[name].p_high_res == pytest.approx(0.3)
    assert config.dataset.mean_loss_weight["cosyn_derender"] == pytest.approx(550.0)
    assert config.dataset.target_loss_mass["lvis_points"] == pytest.approx(0.1 * 0.03)

    for bad_overrides, match in (
        (
            [
                "--recipe.extra_loss_shares.no_such_source=0.01",
                "--recipe.extra_mean_loss_weights.no_such_source=100.0",
            ],
            "Unknown Extra visual sources",
        ),
        (["--recipe.extra_loss_shares.cosyn_derender=0.01"], "extra_mean_loss_weights is missing"),
        (
            ["--recipe.extra_mean_loss_weights.cosyn_derender=550.0"],
            "extra_loss_shares does not have",
        ),
        (
            [
                "--recipe.extra_loss_shares.cosyn_derender=0.01",
                "--recipe.extra_mean_loss_weights.cosyn_derender=0.0",
            ],
            "must be positive",
        ),
    ):
        with pytest.raises(OLMoConfigurationError, match=match):
            merged_stage.build("--recipe.visual_data=stage1_v7", *bad_overrides)


def test_stage1_v6_hero_run_options(merged_stage, mixed_recipe, monkeypatch, tmp_path):
    """``stage1_v6`` retains v6 pointing defaults and calibrated means while supporting both
    v8 layout/infra options and legacy v6 hero overrides."""
    from olmo_core.internal.vision_alignment_data import (
        STAGE1_V3_DOCUMENTS_FILTERED_POINTING_MEAN_LOSS_WEIGHTS,
        STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS,
        STAGE1_V3_FILTERED_POINTING_MEAN_LOSS_WEIGHTS,
        STAGE1_V3_MEAN_LOSS_WEIGHTS,
        STAGE1_V3_SOURCES,
        STAGE1_V6_LOSS_TARGETS,
        build_stage1_v3_sources,
    )

    from .conftest import write_caption_manifest

    write_caption_manifest(tmp_path)
    monkeypatch.setattr(vision_midtraining, "build_stage1_v3_sources", build_stage1_v3_sources)

    v6 = merged_stage.build(
        "--recipe.visual_data=stage1_v6",
        f"--recipe.alignment_artifact_root={tmp_path}",
    )
    visual = {k: v for k, v in v6.dataset.sources.items() if k != "text_midtraining"}
    assert set(visual) == set(STAGE1_V3_SOURCES)
    pts = visual["pixmo_points_v2"]
    assert (pts.filter_audit, pts.n_easy_samples, pts.p_paired_negatives, pts.audit_style) == (
        False,
        2,
        0.25,
        ("aux_point_count", "aux_pointing"),
    )
    assert pts.annotation_sampling == "documents"
    assert v6.model.splice_before_embedding_norm is False
    assert v6.dataset.target_loss_mass["text_midtraining"] == pytest.approx(0.9)
    for name, share in STAGE1_V6_LOSS_TARGETS.items():
        assert v6.dataset.target_loss_mass[name] == pytest.approx(0.1 * share)
    assert {k: v for k, v in v6.dataset.mean_loss_weight.items() if k != "text_midtraining"} == (
        STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS
    )
    # stage1_v6 retains legacy 2x connector LR / 0.0 WD out of the box.
    v6_lm_lr = v6.train_module.optim.lr
    v6_conn = [
        g
        for g in v6.train_module.optim.group_overrides
        if g.opts.get("scheduler_name") == "connector"
    ]
    assert len(v6_conn) == 1 and v6_conn[0].params == ["*connector.*"]
    assert v6_conn[0].opts == {
        "lr": pytest.approx(2.0 * v6_lm_lr),
        "weight_decay": 0.0,
        "scheduler_name": "connector",
    }

    # stage1_v6 also supports branched layout, opt-in pointing audit filtering, and v8 connector
    # / model / optimizer overrides.
    v6_override = merged_stage.build(
        "--recipe.visual_data=stage1_v6",
        f"--recipe.alignment_artifact_root={tmp_path}",
        "--recipe.annotation_layout=branched",
        "--recipe.filter_pointing_audit=true",
        "--recipe.connector_lr_scale=1.0",
        "--recipe.connector_weight_decay=0.01",
        "--model.bidirectional_image_attention=false",
        "--model.splice_before_embedding_norm=false",
        "--train_module.optim.skip_spike_steps=true",
    )
    assert v6_override.dataset.sources["pixmo_points_v2"].annotation_sampling == "all"
    assert v6_override.dataset.sources["pixmo_points_v2"].filter_audit is True
    assert {
        k: v for k, v in v6_override.dataset.mean_loss_weight.items() if k != "text_midtraining"
    } == {
        **STAGE1_V3_DOCUMENTS_MEAN_LOSS_WEIGHTS,
        **STAGE1_V3_DOCUMENTS_FILTERED_POINTING_MEAN_LOSS_WEIGHTS,
    }
    # One-annotation stage1_v3 with filter_pointing_audit=true installs filtered one-annotation
    # pointing means; dropping a pointing source via visual_loss_share_scale removes its mean.
    v3_filtered = merged_stage.build(
        "--recipe.visual_data=stage1_v3",
        f"--recipe.alignment_artifact_root={tmp_path}",
        "--recipe.filter_pointing_audit=true",
    )
    assert {
        k: v for k, v in v3_filtered.dataset.mean_loss_weight.items() if k != "text_midtraining"
    } == {
        **STAGE1_V3_MEAN_LOSS_WEIGHTS,
        **STAGE1_V3_FILTERED_POINTING_MEAN_LOSS_WEIGHTS,
    }
    v3_pruned = merged_stage.build(
        "--recipe.visual_data=stage1_v3",
        f"--recipe.alignment_artifact_root={tmp_path}",
        "--recipe.filter_pointing_audit=true",
        "--recipe.visual_loss_share_scale.pixmo_points_v2=0.0",
    )
    assert "pixmo_points_v2" not in v3_pruned.dataset.sources
    assert "pixmo_points_v2" not in v3_pruned.dataset.mean_loss_weight
    assert v6_override.model.bidirectional_image_attention is False
    assert v6_override.model.splice_before_embedding_norm is False
    assert v6_override.train_module.optim.skip_spike_steps is True
    override_groups = {
        tuple(g.params): g.opts
        for g in v6_override.train_module.optim.group_overrides
        if g.opts.get("scheduler_name") == "connector"
    }
    assert override_groups[("*connector.pooling.*.weight", "*connector.projector.*")] == {
        "lr": pytest.approx(v6_lm_lr),
        "weight_decay": 0.01,
        "scheduler_name": "connector",
    }
    assert override_groups[("*connector.pooling.*.bias",)] == {
        "lr": pytest.approx(v6_lm_lr),
        "weight_decay": 0.0,
        "scheduler_name": "connector",
    }

    # stage1_v7 defaults filter_pointing_audit=True and v8 connector settings (1x LR, 0.01 WD).
    v7 = merged_stage.build(
        "--recipe.visual_data=stage1_v7",
        f"--recipe.alignment_artifact_root={tmp_path}",
    )
    assert v7.dataset.sources["pixmo_points_v2"].filter_audit is True
    v7_lm_lr = v7.train_module.optim.lr
    v7_groups = {
        tuple(g.params): g.opts
        for g in v7.train_module.optim.group_overrides
        if g.opts.get("scheduler_name") == "connector"
    }
    assert v7_groups[("*connector.pooling.*.weight", "*connector.projector.*")] == {
        "lr": pytest.approx(v7_lm_lr),
        "weight_decay": 0.01,
        "scheduler_name": "connector",
    }
    assert v7_groups[("*connector.pooling.*.bias",)] == {
        "lr": pytest.approx(v7_lm_lr),
        "weight_decay": 0.0,
        "scheduler_name": "connector",
    }

    for override, match in (
        ("--recipe.connector_lr_scale=-1.0", "finite and nonnegative"),
        ("--recipe.connector_lr_scale=true", "numeric"),
        ("--recipe.connector_weight_decay=-0.01", "finite and nonnegative"),
        ("--recipe.connector_weight_decay=false", "numeric"),
        ("--recipe.filter_pointing_audit=true", "stage1_v3 to stage1_v7"),
    ):
        with pytest.raises(OLMoConfigurationError, match=match):
            mixed_recipe.build(override)


def test_parent_pre_norm_without_splice_field_requires_explicit_override(mixed_recipe, tmp_path):
    """A pre-field v8 alignment parent (connector.pre_norm=True, splice_before_embedding_norm
    absent) refuses to silently default to post-norm splicing unless overridden explicitly."""
    parent_dir = tmp_path / "legacy-v8-parent" / "step3500"
    parent_dir.mkdir(parents=True)
    cfg = json.loads((mixed_recipe.parent / "config.json").read_text())
    cfg["model"]["connector"]["pre_norm"] = True
    cfg["model"].pop("splice_before_embedding_norm", None)
    (parent_dir / "config.json").write_text(json.dumps(cfg))

    with pytest.raises(OLMoConfigurationError, match="splice_before_embedding_norm"):
        mixed_recipe.build(f"--recipe.parent_checkpoint={parent_dir}")

    pre_norm = mixed_recipe.build(
        f"--recipe.parent_checkpoint={parent_dir}",
        "--model.splice_before_embedding_norm=true",
    )
    assert pre_norm.model.splice_before_embedding_norm is True

    post_norm = mixed_recipe.build(
        f"--recipe.parent_checkpoint={parent_dir}",
        "--model.splice_before_embedding_norm=false",
    )
    assert post_norm.model.splice_before_embedding_norm is False


def test_combined_added_visual_source_groups_preserve_requested_shares(merged_stage, monkeypatch):
    """Combining PDFA, SA-1B, shard, and extra visual source families preserves every family's
    requested visual loss share verbatim, scales the base mixture once, and rejects over-budget or
    colliding combinations."""
    _stub_stage1_v3_sources(monkeypatch)
    base = merged_stage.build("--recipe.visual_data=stage1_v7")
    combined = merged_stage.build(
        "--recipe.visual_data=stage1_v7",
        "--recipe.pdfa_loss_shares.pdfa_page_ocr=0.10",
        "--recipe.pdfa_mean_loss_weights.pdfa_page_ocr=500.0",
        "--recipe.sa1b_points_loss_share=0.05",
        "--recipe.sa1b_points_mean_loss_weight=120.0",
        "--recipe.shard_sources.docgenome_eq=/data/docgenome",
        "--recipe.shard_loss_shares.docgenome_eq=0.10",
        "--recipe.shard_mean_loss_weights.docgenome_eq=45.0",
        "--recipe.extra_loss_shares.docci=0.15",
        "--recipe.extra_mean_loss_weights.docci=300.0",
    )
    mass, base_mass = combined.dataset.target_loss_mass, base.dataset.target_loss_mass
    visual = 1.0 - mass["text_midtraining"]
    assert mass["text_midtraining"] == pytest.approx(base_mass["text_midtraining"])
    assert mass["pdfa_page_ocr"] == pytest.approx(0.10 * visual)
    assert mass["sa1b_points"] == pytest.approx(0.05 * visual)
    assert mass["docgenome_eq"] == pytest.approx(0.10 * visual)
    assert mass["docci"] == pytest.approx(0.15 * visual)
    # Base sources scale once by 1 - (0.10 + 0.05 + 0.10 + 0.15) = 0.60.
    for name, share in base_mass.items():
        if name != "text_midtraining":
            assert mass[name] == pytest.approx(0.60 * share)
    assert sum(mass.values()) == pytest.approx(1.0)

    # Combined added shares >= 1.0 across families are rejected.
    with pytest.raises(OLMoConfigurationError, match="less than one"):
        merged_stage.build(
            "--recipe.visual_data=stage1_v7",
            "--recipe.pdfa_loss_shares.pdfa_page_ocr=0.60",
            "--recipe.pdfa_mean_loss_weights.pdfa_page_ocr=500.0",
            "--recipe.extra_loss_shares.docci=0.50",
            "--recipe.extra_mean_loss_weights.docci=300.0",
        )

    # Cross-family name collisions (e.g. a shard reusing a PDFA or extra source name) are rejected.
    for colliding, match in (
        (
            [
                "--recipe.pdfa_loss_shares.pdfa_page_ocr=0.05",
                "--recipe.pdfa_mean_loss_weights.pdfa_page_ocr=500.0",
                "--recipe.shard_sources.pdfa_page_ocr=/data/shards",
                "--recipe.shard_loss_shares.pdfa_page_ocr=0.05",
                "--recipe.shard_mean_loss_weights.pdfa_page_ocr=45.0",
            ],
            "already sources",
        ),
        (
            [
                "--recipe.shard_sources.docci=/data/shards",
                "--recipe.shard_loss_shares.docci=0.05",
                "--recipe.shard_mean_loss_weights.docci=45.0",
                "--recipe.extra_loss_shares.docci=0.05",
                "--recipe.extra_mean_loss_weights.docci=300.0",
            ],
            "already in the recipe",
        ),
    ):
        with pytest.raises(OLMoConfigurationError, match=match):
            merged_stage.build("--recipe.visual_data=stage1_v7", *colliding)


def test_merged_stage_nemotron_keep_rows_requires_recalibration(merged_stage, monkeypatch):
    """``--recipe.nemotron_keep_rows.<source>=<path>`` requires explicit updated
    ``dataset.mean_loss_weight.<source>`` for kept filtered sources."""
    names = _stub_stage1_v3_sources(monkeypatch)
    keep_path = "/data/nemotron_babyvision.keep_rows.json"

    # Filtering without supplying an updated mean is refused.
    with pytest.raises(OLMoConfigurationError, match="Supply calibrated dataset.mean_loss_weight"):
        merged_stage.build(
            "--recipe.visual_data=stage1_v7",
            f"--recipe.nemotron_keep_rows.nemotron_babyvision={keep_path}",
        )

    # Supplying the calibrated mean succeeds and wires keep_rows_path.
    cfg = merged_stage.build(
        "--recipe.visual_data=stage1_v7",
        f"--recipe.nemotron_keep_rows.nemotron_babyvision={keep_path}",
        "--dataset.mean_loss_weight.nemotron_babyvision=412.5",
    )
    assert cfg.dataset.sources["nemotron_babyvision"].keep_rows_path == keep_path
    assert cfg.dataset.mean_loss_weight["nemotron_babyvision"] == pytest.approx(412.5)

    # Pruning the filtered source (scale=0) or clearing keep_rows_path back to None needs no mean.
    pruned = merged_stage.build(
        "--recipe.visual_data=stage1_v7",
        f"--recipe.nemotron_keep_rows.nemotron_babyvision={keep_path}",
        "--recipe.visual_loss_share_scale.nemotron_babyvision=0.0",
    )
    assert "nemotron_babyvision" not in pruned.dataset.sources
    cleared = merged_stage.build(
        "--recipe.visual_data=stage1_v7",
        f"--recipe.nemotron_keep_rows.nemotron_babyvision={keep_path}",
        "--dataset.sources.nemotron_babyvision.keep_rows_path=null",
    )
    assert cleared.dataset.sources["nemotron_babyvision"].keep_rows_path is None

    # Invalid source names, non-Nemotron sources, empty paths, and non-stage1_v7 data fail.
    for overrides, match in (
        (
            [
                "--recipe.visual_data=stage1_v7",
                f"--recipe.nemotron_keep_rows.no_such={keep_path}",
            ],
            "no Nemotron source 'no_such'",
        ),
        (
            [
                "--recipe.visual_data=stage1_v7",
                f"--recipe.nemotron_keep_rows.{names[0]}={keep_path}",
            ],
            f"no Nemotron source '{names[0]}'",
        ),
        (
            ["--recipe.visual_data=stage1_v7", "--recipe.nemotron_keep_rows.nemotron_babyvision="],
            "non-empty file path",
        ),
        (
            [
                "--recipe.visual_data=stage1_v6",
                f"--recipe.nemotron_keep_rows.nemotron_babyvision={keep_path}",
            ],
            "no Nemotron source",
        ),
    ):
        with pytest.raises(OLMoConfigurationError, match=match):
            merged_stage.build(*overrides)


def test_midtraining_connector_cli_overrides_reconcile_optimizer_groups(merged_stage, monkeypatch):
    """Component CLI overrides on ``model.connector`` rebuild connector optimizer groups on
    ``stage1_v7``, and ``connector_lr_scale=0`` uses ``ConstantScheduler`` safely."""
    from olmo_core.optim import ConstantScheduler

    _stub_stage1_v3_sources(monkeypatch)
    cfg = merged_stage.build(
        "--recipe.visual_data=stage1_v7",
        "--model.connector.pooling_type=none",
        "--model.connector.pre_norm=true",
    )
    conn_groups = [
        (g.params, g.opts)
        for g in cfg.train_module.optim.group_overrides
        if g.opts.get("scheduler_name") == "connector"
    ]
    assert [params for params, _ in conn_groups] == [
        ["*connector.projector.*"],
        ["*connector.input_norm.*"],
    ]

    zero_conn = merged_stage.build(
        "--recipe.visual_data=stage1_v7",
        "--recipe.connector_lr_scale=0",
    )
    assert isinstance(zero_conn.train_module.scheduler.schedulers["connector"], ConstantScheduler)
    assert zero_conn.train_module.scheduler.schedulers["connector"].get_lr(0.0, 0, 1000) == 0.0
