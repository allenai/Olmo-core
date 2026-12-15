from typing import Any, cast

import pytest
import torch
from packaging.version import parse as parse_version

from olmo_core.distributed.checkpoint import (
    load_model_and_optim_state,
    save_model_and_optim_state,
)
from olmo_core.distributed.parallel import DataParallelType, build_world_mesh
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.convolution import CausalConv1d
from olmo_core.nn.transformer.config import TransformerConfig
from olmo_core.nn.transformer.model import Transformer
from olmo_core.optim import OptimConfig
from olmo_core.optim.dion import Dion3Config, DionConfig
from olmo_core.optim.scheduler import CosWithWarmup
from olmo_core.testing import DEVICES, requires_multi_gpu, run_distributed_test
from olmo_core.testing.utils import requires_dion
from olmo_core.train import Trainer
from olmo_core.train.train_module.transformer.common import parallelize_model
from olmo_core.train.train_module.transformer.config import (
    TransformerDataParallelConfig,
)
from olmo_core.utils import get_default_device, seed_all


def build_transformer_model() -> Transformer:
    config = TransformerConfig.olmo2_30M(vocab_size=1024, n_layers=2)
    model = config.build()
    return model


def build_hybrid_transformer_model() -> Transformer:
    model = build_transformer_model()
    model.blocks["0"].attention.q_conv1d = CausalConv1d(hidden_size=256, kernel_size=4, bias=False)
    return model


class _FakeTrainer:
    def __init__(self, global_step: int, max_steps: int):
        self.global_step = global_step
        self.max_steps = max_steps
        self.global_train_tokens_seen = None


def _as_trainer(fake: _FakeTrainer) -> Trainer:
    return cast(Trainer, cast(Any, fake))


@requires_dion
def test_dion_config_to_optim():
    from dion import Dion  # type: ignore[reportMissingImports]

    config = DionConfig()

    model = build_transformer_model()
    optim = config.build(model)

    assert isinstance(optim, Dion)
    assert len(optim.param_groups) == 4  # emb, matrix, vector, lm_head

    # AdamW groups (including lm_head) must use the unscaled base lr.
    for group in optim.param_groups:
        assert group["lr"] == pytest.approx(config.lr)
        assert group["initial_lr"] == pytest.approx(config.lr)

    assert config.merge(["lr=1e-1"]).lr == 0.1


@requires_dion
@pytest.mark.parametrize("device", DEVICES)
def test_dion(device: torch.device, tmp_path):
    config = DionConfig()

    model = build_transformer_model().train().to(device)
    optim = config.build(model)

    for group in optim.param_groups:
        assert "initial_lr" in group

    optim.zero_grad(set_to_none=True)
    model(torch.randint(0, 1024, (2, 8), device=device).int()).sum().backward()
    optim.step()

    # Test that initial_lr is a "fixed field" that gets reset on checkpoint load.
    # Corrupt initial_lr, save, then load—initial_lr should be restored to original, not loaded from checkpoint.
    original_initial_lrs = [group["initial_lr"] for group in optim.param_groups]
    for group in optim.param_groups:
        group["initial_lr"] = 1e-8
    save_model_and_optim_state(tmp_path, model, optim)
    load_model_and_optim_state(tmp_path, model, optim)
    for group, original_lr in zip(optim.param_groups, original_initial_lrs):
        assert group["initial_lr"] == original_lr


def _run_hsdp_dion(shard_degree: int, num_replicas: int):
    device = get_default_device()

    # HSDP Transformer
    dp_config = TransformerDataParallelConfig(
        name=DataParallelType.hsdp, shard_degree=shard_degree, num_replicas=num_replicas
    )
    world_mesh = build_world_mesh(dp=dp_config, device_type=device.type)
    config = TransformerConfig.olmo2_30M(vocab_size=1024)
    model = config.build(init_device=device.type)
    model.train()
    model = parallelize_model(model, world_mesh=world_mesh, device=device, dp_config=dp_config)

    # Create the Dion optimizer
    optim_config = DionConfig()
    optim = optim_config.create_optimizer(model)

    # Fwd-bwd
    bs, seq_len = 2, 8
    input_ids = torch.randint(0, 1024, (bs, seq_len), device=device)
    logits = model(input_ids)
    logits.sum().backward()

    # Take optimizer step to test Dion with HSDP
    optim.step()


@requires_dion
@requires_multi_gpu
# TODO(dion torch-2.13): remove once dion is torch-2.13-clean upstream. dion HSDP is broken on
# torch 2.13 in multiple ways: the replica-only path (num_replicas > 1) deterministically feeds a
# CPU tensor into a Triton kernel in its adamw/scalar update ("Pointer argument cannot be accessed
# from Triton"), and the sharded path intermittently hangs on an ALLREDUCE (NCCL watchdog timeout ->
# SIGABRT). It also crashes on A100 under torch 2.13. Skip the whole test rather than xfail, since a
# flaky hang can't be cleanly xfailed (it would burn the 120s NCCL timeout and flip run-to-run).
@pytest.mark.skipif(
    parse_version(torch.__version__) >= parse_version("2.13"),
    reason="dion HSDP is broken on torch>=2.13 (CPU-tensor Triton error + flaky ALLREDUCE hang)",
)
@pytest.mark.parametrize(
    "shard_degree,num_replicas",
    [
        pytest.param(2, 1, id="shard2_replica1"),
        pytest.param(1, 2, id="shard1_replica2"),
    ],
)
def test_hsdp_dion(shard_degree: int, num_replicas: int):
    seed_all(0)
    run_distributed_test(
        _run_hsdp_dion,
        backend="nccl",
        world_size=2,
        func_args=(shard_degree, num_replicas),
    )


@requires_dion
def test_dion3_config_to_optim():
    from dion import Dion3, NorDion2  # type: ignore[reportMissingImports]

    assert OptimConfig.get_registered_class("dion3") is Dion3Config
    assert OptimConfig.get_registered_class("nordion2") is Dion3Config

    with pytest.raises(OLMoConfigurationError, match="fraction must be in"):
        Dion3Config(fraction=0.0)
    with pytest.raises(OLMoConfigurationError, match="selection_scope"):
        Dion3Config(selection_scope="invalid")  # type: ignore[arg-type]

    config = Dion3Config(fraction=0.5, muon_beta2=0.98, selection_scope="global")
    model = build_transformer_model()
    optim = config.build(model)

    assert isinstance(optim, Dion3)
    assert isinstance(optim, NorDion2)
    assert len(optim.param_groups) == 4  # matrix, vector, embed, lm_head
    assert optim.param_groups[0]["algorithm"] == "nordion2"
    for group in optim.param_groups:
        assert group["fraction"] == 0.5
        assert group["muon_beta2"] == 0.98
        assert group["selection_scope"] == "global"
        assert isinstance(group["initial_lr"], float)
        assert group["initial_lr"] == pytest.approx(config.lr)

    assert config.merge(["lr=1e-1"]).lr == 0.1


@requires_dion
@pytest.mark.parametrize("device", DEVICES)
def test_dion3_lr_survives_scheduler_and_checkpoint_recovery(device: torch.device, tmp_path):
    seed_all(0)

    def build():
        model = build_transformer_model().train().to(device)
        optim = Dion3Config().build(model)
        scheduler = CosWithWarmup(warmup=4)
        return model, optim, scheduler

    seed_all(0)
    model_a, optim_a, scheduler_a = build()
    baseline_lrs = []
    for step in range(10):
        optim_a.zero_grad(set_to_none=True)
        model_a(torch.randint(0, 1024, (2, 8), device=device).int()).sum().backward()
        for group in optim_a.param_groups:
            lr = scheduler_a.set_lr(group, _as_trainer(_FakeTrainer(step, 10)))
            baseline_lrs.append(lr.item() if isinstance(lr, torch.Tensor) else float(lr))
        optim_a.step()

    seed_all(0)
    model_b, optim_b, scheduler_b = build()
    resumed_lrs = []
    for step in range(5):
        optim_b.zero_grad(set_to_none=True)
        model_b(torch.randint(0, 1024, (2, 8), device=device).int()).sum().backward()
        for group in optim_b.param_groups:
            lr = scheduler_b.set_lr(group, _as_trainer(_FakeTrainer(step, 10)))
            resumed_lrs.append(lr.item() if isinstance(lr, torch.Tensor) else float(lr))
        optim_b.step()

    save_model_and_optim_state(tmp_path, model_b, optim_b)

    seed_all(0)
    model_c, optim_c, scheduler_c = build()
    load_model_and_optim_state(tmp_path, model_c, optim_c)
    for group in optim_c.param_groups:
        assert isinstance(group["initial_lr"], float)
        assert group["initial_lr"] == pytest.approx(Dion3Config().lr)

    for step in range(5, 10):
        optim_c.zero_grad(set_to_none=True)
        model_c(torch.randint(0, 1024, (2, 8), device=device).int()).sum().backward()
        for group in optim_c.param_groups:
            lr = scheduler_c.set_lr(group, _as_trainer(_FakeTrainer(step, 10)))
            resumed_lrs.append(lr.item() if isinstance(lr, torch.Tensor) else float(lr))
        optim_c.step()

    assert resumed_lrs == pytest.approx(baseline_lrs)


@requires_dion
def test_dion_3d_conv_params():
    hybrid_model = build_hybrid_transformer_model()

    with pytest.raises(OLMoConfigurationError, match="3D\\+ parameters are not supported"):
        DionConfig().build(hybrid_model)

    with pytest.raises(OLMoConfigurationError, match="require flatten=True"):
        Dion3Config(flatten=False).build(hybrid_model)

    config = Dion3Config(flatten=True)
    categorized = config.categorize_parameters(hybrid_model)
    assert any("conv1d.weight" in name for name in categorized["matrix"])

    optim = config.build(hybrid_model)
    for p in hybrid_model.parameters():
        if p.requires_grad:
            p.grad = torch.randn_like(p)
    optim.step()


def _run_hsdp_dion3(shard_degree: int, num_replicas: int):
    device = get_default_device()

    dp_config = TransformerDataParallelConfig(
        name=DataParallelType.hsdp, shard_degree=shard_degree, num_replicas=num_replicas
    )
    world_mesh = build_world_mesh(dp=dp_config, device_type=device.type)
    config = TransformerConfig.olmo2_30M(vocab_size=1024)
    model = config.build(init_device=device.type)
    model.train()
    model = parallelize_model(model, world_mesh=world_mesh, device=device, dp_config=dp_config)

    optim_config = Dion3Config()
    optim = optim_config.create_optimizer(model)

    bs, seq_len = 2, 8
    input_ids = torch.randint(0, 1024, (bs, seq_len), device=device)
    logits = model(input_ids)
    logits.sum().backward()

    optim.step()


@requires_dion
@requires_multi_gpu
@pytest.mark.parametrize(
    "shard_degree,num_replicas",
    [
        pytest.param(2, 1, id="shard2_replica1"),
        pytest.param(1, 2, id="shard1_replica2"),
    ],
)
def test_hsdp_dion3(shard_degree: int, num_replicas: int):
    seed_all(0)
    run_distributed_test(
        _run_hsdp_dion3,
        backend="nccl",
        start_method="spawn",
        world_size=2,
        func_args=(shard_degree, num_replicas),
    )
