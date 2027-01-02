import pytest
import torch

from olmo_core.nn.moe.router import MoELinearRouter, MoERouterGatingFunction
from olmo_core.testing import DEVICES


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "uniform_expert_assignment",
    [
        pytest.param(True, id="uniform"),
        pytest.param(False, id="computed"),
    ],
)
@pytest.mark.parametrize(
    "gating_function",
    [
        pytest.param(MoERouterGatingFunction.softmax, id="softmax"),
        pytest.param(MoERouterGatingFunction.sigmoid, id="sigmoid"),
    ],
)
def test_router(
    device: torch.device, uniform_expert_assignment: bool, gating_function: MoERouterGatingFunction
):
    router = MoELinearRouter(
        d_model=128,
        num_experts=4,
        jitter_eps=0.1,
        top_k=2,
        normalize_expert_weights=True,
        uniform_expert_assignment=uniform_expert_assignment,
        gating_function=gating_function,
    ).to(device)

    x = torch.randn((2, 4, 128), device=device)
    weights, indices, bz_per_expert, _ = router(x)

    assert weights.shape == (2, 4, 2)
    assert indices.shape == (2, 4, 2)
    assert bz_per_expert.shape == (4,)


@pytest.mark.parametrize("device", DEVICES)
def test_router_random_expert_assignment(device: torch.device):
    router = MoELinearRouter(
        d_model=128,
        num_experts=8,
        top_k=2,
        random_expert_assignment=True,
    ).to(device)

    x1 = torch.randn((2, 4, 128), device=device)
    x2 = torch.randn((2, 4, 128), device=device)

    torch.manual_seed(123)
    weights1, indices1, _, _ = router(x1)
    torch.manual_seed(123)
    weights2, indices2, _, _ = router(x2)

    # With the same RNG state, random routing is independent of token values.
    torch.testing.assert_close(weights1, weights2)
    torch.testing.assert_close(indices1, indices2)


@pytest.mark.parametrize("device", DEVICES)
def test_router_with_bias_gamma(device: torch.device):
    router1 = MoELinearRouter(
        d_model=128,
        num_experts=4,
        top_k=2,
        bias_gamma=0.001,
    ).to(device)
    router1.reset_parameters()

    assert router1.score_bias is not None
    assert router1.score_bias.nonzero().sum().item() == 0  # type: ignore
    assert router1.score_bias_batch_size_per_expert is not None
    assert router1.score_bias_batch_size_per_expert.nonzero().sum().item() == 0

    router2 = MoELinearRouter(
        d_model=128,
        num_experts=4,
        top_k=2,
    ).to(device)
    router2.reset_parameters()
    state_dict = router1.state_dict()
    del state_dict["score_bias"]
    router2.load_state_dict(state_dict)

    x = torch.randn((2, 4, 128), device=device)

    # At this point, the output should be exactly the same as it would be without a bias gamma.
    weights1, indices1, bz_per_expert1, _ = router1(x)
    weights2, indices2, bz_per_expert2, _ = router2(x)
    torch.testing.assert_close(weights1, weights2)
    torch.testing.assert_close(indices1, indices2)
    torch.testing.assert_close(bz_per_expert1, bz_per_expert2)

    assert router1.batch_size_per_expert.sum().item() == 8 * 2

    # Update the biases and check.
    router1.post_batch()
    assert router1.score_bias.nonzero().sum().item() > 0  # type: ignore
    assert router1.score_bias_batch_size_per_expert is not None
    assert router1.score_bias_batch_size_per_expert.nonzero().sum().item() == 0


def test_router_compute_metrics_zero_routed_tokens():
    router = MoELinearRouter(
        d_model=16,
        num_experts=4,
        top_k=2,
        lb_loss_weight=0.01,
        z_loss_weight=0.01,
    )

    # Before any training forward pass.
    metrics = router.compute_metrics(reset=False)
    load_imbalance, reduce_type = metrics["load imbalance"]
    assert load_imbalance.shape == torch.Size([])
    assert load_imbalance.dtype == torch.float32
    assert torch.isfinite(load_imbalance)
    torch.testing.assert_close(load_imbalance, torch.tensor(0.0))
    assert reduce_type == "max"

    # Under torch.no_grad() (e.g. evaluation), routing does not accumulate training metrics.
    with torch.no_grad():
        router(torch.randn(2, 4, 16))
    metrics = router.compute_metrics(reset=False)
    load_imbalance, _ = metrics["load imbalance"]
    assert torch.isfinite(load_imbalance)
    torch.testing.assert_close(load_imbalance, torch.tensor(0.0))

    # After a training forward pass and reset_metrics().
    router(torch.randn(2, 4, 16, requires_grad=True))
    router.reset_metrics()
    metrics = router.compute_metrics(reset=False)
    load_imbalance, _ = metrics["load imbalance"]
    assert torch.isfinite(load_imbalance)
    torch.testing.assert_close(load_imbalance, torch.tensor(0.0))


def test_router_load_imbalance_positive_and_max_aggregation():
    zero_router = MoELinearRouter(d_model=16, num_experts=4, top_k=2)
    active_router = MoELinearRouter(d_model=16, num_experts=4, top_k=2)

    with torch.no_grad():
        active_router.batch_size_per_expert.copy_(torch.tensor([8.0, 0.0, 0.0, 0.0]))
    active_imbalance, _ = active_router.compute_metrics(reset=False)["load imbalance"]
    torch.testing.assert_close(active_imbalance, torch.tensor(4.0))

    # Fractional positive means must not be clamped to 1.0.
    with torch.no_grad():
        active_router.batch_size_per_expert.copy_(torch.tensor([0.01, 0.0, 0.0, 0.0]))
    fractional_imbalance, _ = active_router.compute_metrics(reset=False)["load imbalance"]
    torch.testing.assert_close(fractional_imbalance, torch.tensor(4.0))

    # Balanced routing yields 1.0.
    with torch.no_grad():
        active_router.batch_size_per_expert.copy_(torch.tensor([4.0, 4.0, 4.0, 4.0]))
    balanced_imbalance, _ = active_router.compute_metrics(reset=False)["load imbalance"]
    torch.testing.assert_close(balanced_imbalance, torch.tensor(1.0))

    # Aggregating across blocks/ranks with ReduceType.max must not be poisoned by a zero-token router.
    with torch.no_grad():
        active_router.batch_size_per_expert.copy_(torch.tensor([8.0, 0.0, 0.0, 0.0]))
    zero_imbalance, _ = zero_router.compute_metrics(reset=False)["load imbalance"]
    active_imbalance, _ = active_router.compute_metrics(reset=False)["load imbalance"]
    aggregated = torch.max(zero_imbalance, active_imbalance)
    torch.testing.assert_close(aggregated, torch.tensor(4.0))
