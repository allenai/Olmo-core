from typing import Any, cast

import pytest
import torch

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
from olmo_core.optim.muon import MuonConfig, NorMuonConfig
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
def test_muon_config_to_optim():
    from dion import Muon  # type: ignore[reportMissingImports]

    config = MuonConfig()

    model = build_transformer_model()
    optim = config.build(model)

    assert isinstance(optim, Muon)
    assert len(optim.param_groups) == 4  # emb, matrix, vector, lm_head

    assert config.merge(["lr=1e-1"]).lr == 0.1


@requires_dion
@pytest.mark.parametrize("device", DEVICES)
def test_muon(device: torch.device, tmp_path):
    config = MuonConfig()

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


def _run_hsdp_muon(shard_degree: int, num_replicas: int):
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

    # Create the Muon optimizer
    optim_config = MuonConfig()
    optim = optim_config.create_optimizer(model)

    # Fwd-bwd
    bs, seq_len = 2, 8
    input_ids = torch.randint(0, 1024, (bs, seq_len), device=device)
    logits = model(input_ids)
    logits.sum().backward()

    # Take optimizer step to test Muon with HSDP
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
def test_hsdp_muon(shard_degree: int, num_replicas: int):
    seed_all(0)
    run_distributed_test(
        _run_hsdp_muon,
        backend="nccl",
        start_method="spawn",
        world_size=2,
        func_args=(shard_degree, num_replicas),
    )


def _run_fsdp_muon():
    device = get_default_device()

    # FSDP Transformer
    dp_config = TransformerDataParallelConfig(name=DataParallelType.fsdp)
    world_mesh = build_world_mesh(dp=dp_config, device_type=device.type)
    config = TransformerConfig.olmo2_30M(vocab_size=1024)
    model = config.build(init_device=device.type)
    model.train()
    model = parallelize_model(model, world_mesh=world_mesh, device=device, dp_config=dp_config)

    # Create the Muon optimizer
    optim_config = MuonConfig()
    optim = optim_config.create_optimizer(model)

    # Fwd-bwd
    bs, seq_len = 2, 8
    input_ids = torch.randint(0, 1024, (bs, seq_len), device=device)
    logits = model(input_ids)
    logits.sum().backward()

    # Take optimizer step to test Muon with FSDP
    optim.step()


@requires_dion
@requires_multi_gpu
def test_fsdp_muon():
    seed_all(0)
    run_distributed_test(
        _run_fsdp_muon,
        backend="nccl",
        start_method="spawn",
        world_size=2,
    )


@requires_dion
def test_nor_muon_config():
    from dion import NorMuon  # type: ignore[reportMissingImports]

    assert OptimConfig.get_registered_class("nor_muon") is NorMuonConfig

    config = NorMuonConfig(muon_beta2=0.99)
    assert config.as_dict()["muon_beta2"] == 0.99
    assert NorMuonConfig().merge(["muon_beta2=0.99"]).muon_beta2 == 0.99

    model = build_transformer_model()
    optim = config.build(model)
    assert isinstance(optim, NorMuon)
    for group in optim.param_groups:
        assert group["muon_beta2"] == 0.99


@requires_dion
@pytest.mark.parametrize("optim_cls", [MuonConfig, NorMuonConfig])
def test_muon_scheduler_no_initial_lr_aliasing(optim_cls: type[MuonConfig]):
    seed_all(0)
    model = build_transformer_model().train()
    config = optim_cls(lr=0.01)
    optim = config.build(model)
    scheduler = CosWithWarmup(warmup=4)

    for group in optim.param_groups:
        assert isinstance(group["initial_lr"], float)
        assert isinstance(group["lr"], torch.Tensor)
        assert group["initial_lr"] == pytest.approx(0.01)

    expected_lrs = [scheduler.get_lr(0.01, step, 10) for step in range(6)]
    observed_lrs = []
    for step in range(6):
        optim.zero_grad(set_to_none=True)
        model(torch.randint(0, 1024, (2, 8)).int()).sum().backward()
        lr = scheduler.set_lr(optim.param_groups[0], _as_trainer(_FakeTrainer(step, 10)))
        observed_lrs.append(lr.item() if isinstance(lr, torch.Tensor) else float(lr))
        optim.step()

    assert observed_lrs == pytest.approx(expected_lrs, rel=1e-6)
    for group in optim.param_groups:
        assert isinstance(group["initial_lr"], float)
        assert group["initial_lr"] == pytest.approx(0.01)


@requires_dion
@pytest.mark.parametrize("optim_cls", [MuonConfig, NorMuonConfig])
def test_muon_3d_conv_params(optim_cls: type[MuonConfig]):
    hybrid_model = build_hybrid_transformer_model()

    with pytest.raises(OLMoConfigurationError, match="require flatten=True"):
        optim_cls(flatten=False).build(hybrid_model)

    config = optim_cls(flatten=True)
    categorized = config.categorize_parameters(hybrid_model)
    assert any("conv1d.weight" in name for name in categorized["matrix"])

    optim = config.build(hybrid_model)
    for p in hybrid_model.parameters():
        if p.requires_grad:
            p.grad = torch.randn_like(p)
    optim.step()
