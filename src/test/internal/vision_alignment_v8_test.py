"""Tests for v8 vision alignment (bridge and joint)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from olmo_core.data.mixes import DataMix
from olmo_core.data.multimodal.pretraining_replay import PretrainingReplayConfig
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.internal.vision_alignment import (
    AlignmentData,
    VisionAlignmentExperimentConfig,
    _apply_causal_emo,
    connector_group_overrides,
)
from olmo_core.internal.vision_alignment_data import (
    STAGE1_V8_ALIGN_DROPPED_V7_BASE,
    STAGE1_V8_ALIGN_EXTRA_SOURCES,
    STAGE1_V8_BRIDGE_SOURCES,
    build_stage1_v8_joint_sources,
)
from olmo_core.nn.moe.emo import EmoRouterConfig
from olmo_core.nn.transformer import OLMoDDPModelConfig
from olmo_core.nn.vision.connector import ImagePoolingType, VisionConnectorConfig
from olmo_core.optim import LinearWithWarmup

from .conftest import write_caption_manifest

FIXTURE = Path(__file__).parent.parent / "fixtures" / "olmo35_text_midtraining_config.json"


def _setup_emo_hero_checkpoint(alignment_recipe) -> Path:
    text_config = json.loads(FIXTURE.read_text())
    saved = json.loads((alignment_recipe.base / "config.json").read_text())
    model = json.loads(json.dumps(text_config["model"]))
    for block in [model["block"], *model["block_overrides"].values()]:
        router = block.get("routed_experts_router")
        if router is not None:
            router["emo"] = EmoRouterConfig(
                eos_token_id=100257,
                min_document_expert_pool=16,
                max_document_expert_pool=512,
                eval_document_expert_pool=512,
                causal_pool=False,
            ).as_config_dict()
    saved["model"] = model
    (alignment_recipe.base / "config.json").write_text(json.dumps(saved))
    return alignment_recipe.base


def _groups_by_scheduler(optim) -> dict[str | None, list[tuple[list[str], dict]]]:
    by_sched: dict[str | None, list[tuple[list[str], dict]]] = {}
    for group in optim.group_overrides:
        by_sched.setdefault(group.opts.get("scheduler_name"), []).append((group.params, group.opts))
    return by_sched


@pytest.fixture
def v8_bridge(alignment_recipe, tmp_path: Path):
    _setup_emo_hero_checkpoint(alignment_recipe)
    write_caption_manifest(tmp_path / "artifacts")
    means = {name: 210.0 for name in STAGE1_V8_BRIDGE_SOURCES}

    def build(*overrides: str) -> VisionAlignmentExperimentConfig:
        return alignment_recipe.build(
            "bridge",
            include_means=False,
            overrides=[
                f"--recipe.data={AlignmentData.stage1_v8}",
                f"--recipe.text_config={FIXTURE}",
                f"--dataset.mean_loss_weight={json.dumps(means)}",
                *overrides,
            ],
        )

    return build


def test_stage1_v8_bridge_config(v8_bridge) -> None:
    config = v8_bridge()

    assert config.model.connector.pre_norm is True
    assert config.model.bidirectional_image_attention is True
    assert config.model.splice_before_embedding_norm is True
    assert config.model.compile_loss is True
    for block in config.model.lm.resolved_block_configs:
        router = block.routed_experts_router
        if router is not None:
            assert router.emo is not None
            assert router.emo.causal_pool is True
            assert router.emo.reuse_routing_in_recompute is True
            assert router.lb_loss_weight == 0.0

    assert (
        list(config.dataset.sources)
        == list(STAGE1_V8_BRIDGE_SOURCES)
        == [
            "pixmo_caption",
            "pixmo_transcript",
        ]
    )
    assert config.dataset.target_loss_mass == {"pixmo_caption": 0.70, "pixmo_transcript": 0.30}
    for name in STAGE1_V8_BRIDGE_SOURCES:
        ds = config.dataset.sources[name].dataset
        assert (
            ds.style_tag is True and ds.fixed_prompt is None and ds.loss_token_weighting == "none"
        )

    tm = config.train_module
    assert tm.padding_input_token_id == config.dataset.tokenizer.eos_token_id
    assert tm.balance_vit_crops is True
    assert tm.optim.skip_nonfinite_grad_steps is True
    assert tm.diagnostics_interval == 25
    by_sched = _groups_by_scheduler(tm.optim)
    assert by_sched["connector"] == [
        (
            ["*connector.pooling.*.weight", "*connector.projector.*"],
            {"lr": 1e-3, "weight_decay": 0.01, "scheduler_name": "connector"},
        ),
        (
            [
                "*connector.pooling.*.bias",
                "*connector.input_norm.*",
                "*connector.projector_input_norm.*",
            ],
            {"lr": 1e-3, "weight_decay": 0.0, "scheduler_name": "connector"},
        ),
    ]
    assert by_sched["embeddings"] == [
        (
            ["*lm.embeddings.weight"],
            {"lr": 1e-3, "weight_decay": 0.0, "scheduler_name": "embeddings"},
        )
    ]
    conn_sched = tm.scheduler.schedulers["connector"]
    assert isinstance(conn_sched, LinearWithWarmup)
    assert conn_sched.warmup == 100 and conn_sched.t_max == 500 and conn_sched.alpha_f == 0.0
    assert conn_sched.get_lr(1e-3, 500, 500) == pytest.approx(0.0)

    dl = config.data_loader
    assert dl.prefetch_processes is True and dl.batch_prefetch_process is True
    assert dl.defer_packed_image_copy is True and dl.pack_max_crops == 96
    assert config.trainer.callbacks["metrics"].save_interval == 25
    ev = config.trainer.callbacks["multimodal_evaluator"]
    assert set(ev.eval_dataset.sources) == {"v3_long_caption", "v3_transcript"}
    assert ev.blank_image_sources == ["v3_long_caption", "v3_transcript"]
    assert ev.matched_image_sources == ["v3_long_caption", "v3_transcript"]

    assert VisionAlignmentExperimentConfig.from_dict(config.as_config_dict()) == config


@pytest.mark.parametrize("text_replay_mix", [None, "pretraining"])
def test_stage1_v8_joint_config(
    alignment_recipe, v8_bridge, tmp_path: Path, text_replay_mix: str | None
) -> None:
    bridge_ckpt = alignment_recipe.save(v8_bridge())

    vis_sources = build_stage1_v8_joint_sources(
        16384, str(tmp_path / "artifacts"), annotation_sampling="all"
    )
    assert not (set(vis_sources) & set(STAGE1_V8_ALIGN_DROPPED_V7_BASE))
    assert set(STAGE1_V8_ALIGN_EXTRA_SOURCES) <= set(vis_sources)
    assert "pdfa_page_ocr" in vis_sources and "sa1b_points" in vis_sources
    assert vis_sources["pixmo_points_v2"].filter_audit is True
    assert vis_sources["pixmo_points_v2"].n_easy_samples == 1
    joint_means = {name: 250.0 for name in vis_sources}
    joint_means["native_text_replay"] = 16382.5

    overrides = [
        f"--recipe.data={AlignmentData.stage1_v8}",
        f"--recipe.text_config={FIXTURE}",
        "--recipe.sequence_length=16384",
        "--recipe.steps=3500",
        f"--dataset.mean_loss_weight={json.dumps(joint_means)}",
    ]
    if text_replay_mix is not None:
        overrides.append(f"--recipe.text_replay_mix={text_replay_mix}")

    config = alignment_recipe.build("joint", bridge_ckpt, include_means=False, overrides=overrides)

    for name, src in config.dataset.sources.items():
        if name == "native_text_replay":
            continue
        cfg = getattr(src, "dataset", src)
        if hasattr(cfg, "annotation_sampling"):
            assert cfg.annotation_sampling == "all", f"{name} was {cfg.annotation_sampling}"

    replay = config.dataset.sources["native_text_replay"]
    assert isinstance(replay, PretrainingReplayConfig)
    assert replay.document_masking is True and replay.pad_as_eos is True
    assert config.dataset.mean_loss_weight["native_text_replay"] == 16382.5
    if text_replay_mix == "pretraining":
        assert replay.checkpoint is not None and replay.dataset is None
    else:
        assert replay.dataset is not None
        assert replay.dataset.mix == DataMix.OLMo_midtraining_mix_0625_100B

    for block in config.model.lm.resolved_block_configs:
        router = block.routed_experts_router
        if router is not None:
            assert router.emo is not None and router.emo.causal_pool is True
            assert router.lb_loss_weight == 0.01

    assert config.data_loader.global_batch_size == 64 * 16384
    assert config.data_loader.pack_max_crops == 192
    assert config.data_loader.source_groups is None
    assert config.data_loader.group_sequence_quotas is None
    assert config.train_module.loss_group_weights is None
    assert config.train_module.rank_microbatch_size == 16384

    tm = config.train_module
    assert tm.optim.lr == pytest.approx(1e-4)
    for sched in (
        tm.scheduler.default,
        tm.scheduler.schedulers["connector"],
        tm.scheduler.schedulers["vision"],
        tm.scheduler.schedulers["embeddings"],
    ):
        assert isinstance(sched, LinearWithWarmup)
        assert sched.warmup == 100 and sched.t_max == 3500 and sched.alpha_f == 0.0
    assert tm.freeze_params == ["lm.lm_head.w_out.weight"]
    assert tm.train_embedding_rows is not None and len(tm.train_embedding_rows) == 6
    by_sched = _groups_by_scheduler(tm.optim)
    assert all(opts["lr"] == pytest.approx(4e-4) for _, opts in by_sched["connector"])
    assert by_sched["vision"][0][1]["lr"] == pytest.approx(4e-5)
    assert by_sched["embeddings"][0][1]["lr"] == pytest.approx(4e-4)

    ev = config.trainer.callbacks["multimodal_evaluator"]
    assert set(ev.eval_dataset.sources) == {
        "v3_long_caption",
        "v3_transcript",
        "native_text_holdout",
    }
    assert ev.eval_dataset.sources["native_text_holdout"].document_masking is True

    assert VisionAlignmentExperimentConfig.from_dict(config.as_config_dict()) == config


def test_stage1_v8_rejects_perception(alignment_recipe, tmp_path: Path) -> None:
    write_caption_manifest(tmp_path / "artifacts")
    with pytest.raises(OLMoConfigurationError, match="supports only the bridge and joint phases"):
        alignment_recipe.build(
            "perception",
            include_means=False,
            overrides=[f"--recipe.data={AlignmentData.stage1_v8}"],
        )


def test_stage1_v8_validation_and_overrides(alignment_recipe, v8_bridge, tmp_path: Path) -> None:
    # Bridge visual_loss_shares normalization and validation.
    custom = v8_bridge(
        "--recipe.visual_loss_shares.pixmo_caption=3.0",
        "--recipe.visual_loss_shares.pixmo_transcript=1.0",
        "--recipe.connector_lr=5e-4",
    )
    assert custom.dataset.target_loss_mass == pytest.approx(
        {"pixmo_caption": 0.75, "pixmo_transcript": 0.25}
    )
    assert all(
        opts["lr"] == pytest.approx(5e-4)
        for _, opts in _groups_by_scheduler(custom.train_module.optim)["connector"]
    )
    for overrides, match in (
        (["--recipe.visual_loss_shares.pixmo_caption=0.5"], "is missing sources"),
        (
            [
                "--recipe.visual_loss_shares.pixmo_caption=0.5",
                "--recipe.visual_loss_shares.pixmo_transcript=0.5",
                "--recipe.visual_loss_shares.extra=0.1",
            ],
            "unknown sources",
        ),
        (
            [
                "--recipe.visual_loss_shares.pixmo_caption=0.0",
                "--recipe.visual_loss_shares.pixmo_transcript=1.0",
            ],
            "finite and positive",
        ),
        (["--recipe.connector_lr=-1e-4"], "finite and nonnegative"),
        (["--recipe.connector_lr=true"], "numeric, not a boolean"),
        (["--recipe.text_loss_share=0.5"], "joint phase of stage1_v8"),
        (["--recipe.extra_data_root=/tmp/data"], "joint phase of stage1_v8"),
    ):
        with pytest.raises(OLMoConfigurationError, match=match):
            v8_bridge(*overrides)

    # v8-only options rejected on default alignment data.
    with pytest.raises(OLMoConfigurationError, match="requires recipe.data=stage1_v8"):
        alignment_recipe.build("bridge", overrides=["--recipe.text_loss_share=0.5"])

    # Joint source options: extra_data_root, shard_sources, caption overrides, high_res_share.
    sources = build_stage1_v8_joint_sources(
        16384,
        str(tmp_path / "artifacts"),
        extra_data_root="/custom/extra",
        shard_sources={
            "custom_eq": {
                "dataset": "/data/shards",
                "kinds": "equation",
                "keep_column": "keep",
                "max_crops": 4,
            }
        },
        nemotron_caption_overrides={"nemotron_openimages_1": "/data/recap.arrow"},
        high_res_share={"pixmo_points_v2": 0.3, "custom_eq": 0.2},
        high_res_max_crops=16,
    )
    assert sources["docci"].dataset_path == "/custom/extra/docci_train"
    assert sources["custom_eq"].style == "olmocr_eq" and sources["custom_eq"].max_crops == 4
    assert sources["custom_eq"].p_high_res == pytest.approx(0.2)
    assert sources["pixmo_points_v2"].p_high_res == pytest.approx(0.3)
    assert sources["pixmo_points_v2"].high_res_max_crops == 16
    assert sources["nemotron_openimages_1"].caption_overrides == "/data/recap.arrow"

    # Colliding shard names (including extra sources and native_text_replay) are rejected.
    for bad_name in ("docci", "native_text_replay"):
        with pytest.raises(ValueError, match="Duplicate or reserved shard source name"):
            build_stage1_v8_joint_sources(
                16384,
                str(tmp_path / "artifacts"),
                shard_sources={bad_name: {"dataset": "/data/shards"}},
            )
    with pytest.raises(ValueError, match="unknown keys"):
        build_stage1_v8_joint_sources(
            16384,
            str(tmp_path / "artifacts"),
            shard_sources={"custom_eq": {"dataset": "/data/shards", "max_crop": 4}},
        )

    # Without pooling, VisionConnector omits projector_input_norm even when pre_norm=True.
    no_pool_groups = connector_group_overrides(
        VisionConnectorConfig(pooling_type=ImagePoolingType.none, pre_norm=True), 1e-3
    )
    assert [g.params for g in no_pool_groups] == [
        ["*connector.projector.*"],
        ["*connector.input_norm.*"],
    ]


def test_apply_causal_emo_splits_shared_block_when_layers_differ(alignment_recipe) -> None:
    text_config = json.loads(FIXTURE.read_text())
    lm = OLMoDDPModelConfig.from_dict(text_config["model"])
    shared_moe = [
        i
        for i, block in enumerate(lm.resolved_block_configs)
        if i not in (lm.block_overrides or {}) and block.routed_experts_router is not None
    ]
    first, second = shared_moe[0], shared_moe[1]

    saved = json.loads((alignment_recipe.base / "config.json").read_text())
    model = json.loads(json.dumps(text_config["model"]))
    emo_a = EmoRouterConfig(
        eos_token_id=100257,
        min_document_expert_pool=16,
        max_document_expert_pool=256,
        eval_document_expert_pool=256,
        causal_pool=False,
    ).as_config_dict()
    emo_b = EmoRouterConfig(
        eos_token_id=100257,
        min_document_expert_pool=32,
        max_document_expert_pool=512,
        eval_document_expert_pool=512,
        causal_pool=False,
    ).as_config_dict()
    model["block"]["routed_experts_router"]["emo"] = emo_a
    model["block_overrides"][str(second)] = json.loads(json.dumps(model["block"]))
    model["block_overrides"][str(second)]["routed_experts_router"]["emo"] = emo_b
    saved["model"] = model
    (alignment_recipe.base / "config.json").write_text(json.dumps(saved))

    _apply_causal_emo(lm, str(alignment_recipe.base))
    blocks = lm.resolved_block_configs
    assert blocks[first].routed_experts_router.emo.max_document_expert_pool == 256
    assert blocks[second].routed_experts_router.emo.max_document_expert_pool == 512
    assert blocks[first].routed_experts_router.emo.causal_pool is True
    assert blocks[second].routed_experts_router.emo.causal_pool is True


def test_explicit_zero_lm_and_component_lrs_preserved(
    alignment_recipe, v8_bridge, tmp_path: Path
) -> None:
    """Explicit ``--recipe.lm_lr=0`` (and zero component LRs) stay zero instead of falling back
    to ``connector_lr``, and use ``ConstantScheduler`` so step 0 does not fail warmup assertions."""
    from olmo_core.optim import ConstantScheduler

    bridge_ckpt = alignment_recipe.save(v8_bridge())
    vis_sources = build_stage1_v8_joint_sources(
        16384, str(tmp_path / "artifacts"), annotation_sampling="all"
    )
    joint_means = {name: 250.0 for name in vis_sources}
    joint_means["native_text_replay"] = 16382.5

    v8_zero_lm = alignment_recipe.build(
        "joint",
        bridge_ckpt,
        include_means=False,
        overrides=[
            f"--recipe.data={AlignmentData.stage1_v8}",
            f"--recipe.text_config={FIXTURE}",
            "--recipe.sequence_length=16384",
            "--recipe.steps=500",
            "--recipe.lm_lr=0",
            f"--dataset.mean_loss_weight={json.dumps(joint_means)}",
        ],
    )
    assert v8_zero_lm.train_module.optim.lr == 0.0
    assert isinstance(v8_zero_lm.train_module.scheduler.default, ConstantScheduler)
    assert v8_zero_lm.train_module.scheduler.default.get_lr(0.0, 0, 500) == 0.0
    assert isinstance(v8_zero_lm.train_module.scheduler.schedulers["connector"], LinearWithWarmup)

    # Also check explicit zero vision and connector LRs in v8 joint.
    v8_zero_all = alignment_recipe.build(
        "joint",
        bridge_ckpt,
        include_means=False,
        overrides=[
            f"--recipe.data={AlignmentData.stage1_v8}",
            f"--recipe.text_config={FIXTURE}",
            "--recipe.sequence_length=16384",
            "--recipe.steps=500",
            "--recipe.lm_lr=0",
            "--recipe.vision_lr=0",
            "--recipe.connector_lr=0",
            f"--dataset.mean_loss_weight={json.dumps(joint_means)}",
        ],
    )
    assert v8_zero_all.train_module.optim.lr == 0.0
    for sched in (
        v8_zero_all.train_module.scheduler.default,
        v8_zero_all.train_module.scheduler.schedulers["connector"],
        v8_zero_all.train_module.scheduler.schedulers["vision"],
        v8_zero_all.train_module.scheduler.schedulers["embeddings"],
    ):
        assert isinstance(sched, ConstantScheduler)
        assert sched.get_lr(0.0, 0, 500) == 0.0

    # Legacy joint with explicit --recipe.lm_lr=0 also preserves 0.0.
    legacy_zero = alignment_recipe.build(
        "joint",
        overrides=["--recipe.lm_lr=0"],
    )
    assert legacy_zero.train_module.optim.lr == 0.0
    assert isinstance(legacy_zero.train_module.scheduler.default, ConstantScheduler)
    assert legacy_zero.train_module.scheduler.default.get_lr(0.0, 0, 1500) == 0.0


@pytest.mark.parametrize(
    ("overrides", "expected_params"),
    [
        (
            ["--model.connector.pooling_type=none"],
            [["*connector.projector.*"], ["*connector.input_norm.*"]],
        ),
        (
            ["--model.connector.pre_norm=false"],
            [
                ["*connector.pooling.*.weight", "*connector.projector.*"],
                ["*connector.pooling.*.bias"],
            ],
        ),
        (
            ["--model.connector.pooling_type=none", "--model.connector.pre_norm=false"],
            [["*connector.projector.*"]],
        ),
    ],
)
def test_connector_cli_overrides_reconcile_optimizer_groups(
    v8_bridge, overrides: list[str], expected_params: list[list[str]]
) -> None:
    """Connector CLI overrides rebuild connector optimizer groups to satisfy strict matching."""
    from olmo_core.nn.transformer import TransformerConfig
    from olmo_core.nn.vision import MultimodalLMConfig, VisionEncoderConfig

    config = v8_bridge(*overrides)
    conn_groups = _groups_by_scheduler(config.train_module.optim)["connector"]
    assert [params for params, _ in conn_groups] == expected_params
    assert conn_groups[0][1]["lr"] == pytest.approx(1e-3)
    assert conn_groups[0][1]["weight_decay"] == pytest.approx(0.01)

    # Verify strict optimizer group matching against a tiny built connector with the final config.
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
    tiny_connector = VisionConnectorConfig.from_vision_encoder(
        vision,
        output_dim=lm.d_model,
        mlp_hidden_size=32,
        pre_norm=config.model.connector.pre_norm,
        pooling_type=config.model.connector.pooling_type,
    )
    tiny_model = MultimodalLMConfig(
        lm=lm, vision=vision, connector=tiny_connector, image_patch_token_id=1
    ).build(init_device="cpu")
    strict_optim = config.train_module.optim.replace(
        group_overrides=[
            g
            for g in config.train_module.optim.group_overrides
            if g.opts.get("scheduler_name") == "connector"
        ]
    )
    strict_optim.build_groups([tiny_model], strict=True)


def test_explicit_group_overrides_not_clobbered_by_connector_reconciliation(v8_bridge) -> None:
    custom_groups = [
        {
            "params": ["*connector.*"],
            "opts": {"lr": 2e-4, "weight_decay": 0.0, "scheduler_name": "connector"},
        }
    ]
    config = v8_bridge(
        "--model.connector.pooling_type=none",
        f"--train_module.optim.group_overrides={json.dumps(custom_groups)}",
    )
    assert [(g.params, g.opts) for g in config.train_module.optim.group_overrides] == [
        (["*connector.*"], {"lr": 2e-4, "weight_decay": 0.0, "scheduler_name": "connector"})
    ]
