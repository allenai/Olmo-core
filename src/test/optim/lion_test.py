import pytest
import torch
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Partial, Replicate, distribute_tensor

from olmo_core.optim import LionConfig
from olmo_core.optim.lion import Lion, SkipStepLion
from olmo_core.testing import DEVICES
from olmo_core.testing.distributed import run_distributed_test


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Linear(8, 16)
        self.w2 = nn.Linear(16, 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.w1(x))


@pytest.mark.parametrize("device", DEVICES)
def test_lion(device: torch.device):
    config = LionConfig()
    model = Model().train().to(device)
    optim = config.build(model)

    for group in optim.param_groups:
        assert "initial_lr" in group

    # Take a step.
    optim.zero_grad(set_to_none=True)
    model(torch.randn(2, 8, device=device)).sum().backward()
    optim.step()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bad_value", [float("inf"), float("-inf"), float("nan")])
def test_skip_step_lion_preserves_state_on_skipped_nonfinite_grad(
    device: torch.device, bad_value: float
):
    torch.manual_seed(0)
    p = nn.Parameter(torch.tensor([1.0, -2.0, 3.0], device=device))
    p_ref = nn.Parameter(p.detach().clone())

    optim = SkipStepLion([p], lr=1e-2, weight_decay=0.1, rolling_interval_length=8, sigma_factor=6)
    ref = SkipStepLion(
        [p_ref], lr=1e-2, weight_decay=0.1, rolling_interval_length=8, sigma_factor=6
    )

    # Warm up rolling history so subsequent spikes are skipped (step_factor == 0).
    for i, loss_val in enumerate((1.00, 1.02, 0.99, 1.01, 1.00)):
        g = torch.tensor([0.1 * (i + 1), -0.2, 0.3], device=device)
        p.grad = g.clone()
        p_ref.grad = g.clone()
        loss = torch.tensor(loss_val, device=device)
        optim.latest_loss = loss
        ref.latest_loss = loss
        optim.step()
        ref.step()
        assert optim.step_skipped.item() == 0.0

    p_before = p.detach().clone()
    exp_avg_before = optim.state[p]["exp_avg"].detach().clone()

    # Trigger a skipped step whose gradient contains Inf/NaN.
    p.grad = torch.tensor([bad_value, 0.5, -bad_value], device=device)
    optim.latest_loss = torch.tensor(100.0, device=device)
    optim.step()
    assert optim.step_skipped.item() == 1.0

    torch.testing.assert_close(p.detach(), p_before, rtol=0, atol=0)
    torch.testing.assert_close(optim.state[p]["exp_avg"], exp_avg_before, rtol=0, atol=0)

    # Verify clean recovery on the next accepted step matches reference.
    next_g = torch.tensor([-0.4, 0.5, -0.6], device=device)
    p.grad = next_g.clone()
    p_ref.grad = next_g.clone()
    next_loss = torch.tensor(1.02, device=device)
    optim.latest_loss = next_loss
    ref.latest_loss = next_loss
    optim.step()
    ref.step()
    assert optim.step_skipped.item() == 0.0

    torch.testing.assert_close(p.detach(), p_ref.detach(), rtol=0, atol=0)
    torch.testing.assert_close(
        optim.state[p]["exp_avg"], ref.state[p_ref]["exp_avg"], rtol=0, atol=0
    )


@pytest.mark.parametrize("device", DEVICES)
def test_skip_step_lion_supports_sparse_gradients(device: torch.device):
    if device.type == "mps":
        pytest.skip("Sparse tensors are not supported on MPS")
    emb = nn.Embedding(4, 3, sparse=True).to(device)
    p = emb.weight
    optim = SkipStepLion([p], lr=1e-2, weight_decay=0.0, rolling_interval_length=8, sigma_factor=6)

    # Warm up with normal sparse COO gradients (step_factor == 1).
    for loss_val in (1.00, 1.02, 0.99, 1.01, 1.00):
        optim.zero_grad(set_to_none=True)
        emb(torch.tensor([0, 2], device=device)).sum().backward()
        assert p.grad is not None and p.grad.is_sparse
        optim.latest_loss = torch.tensor(loss_val, device=device)
        optim.step()
        assert optim.step_skipped.item() == 0.0

    p_before = p.detach().clone()
    exp_avg_before = optim.state[p]["exp_avg"].detach().clone()

    # Trigger a skipped step with non-finite values in a sparse COO gradient.
    nan_values = torch.tensor([[float("nan"), float("inf"), float("-inf")]], device=device)
    p.grad = torch.sparse_coo_tensor(
        torch.tensor([[1]], device=device), nan_values, size=p.shape, device=device
    )
    optim.latest_loss = torch.tensor(100.0, device=device)
    optim.step()
    assert optim.step_skipped.item() == 1.0

    torch.testing.assert_close(p.detach(), p_before, rtol=0, atol=0)
    torch.testing.assert_close(optim.state[p]["exp_avg"], exp_avg_before, rtol=0, atol=0)


def _run_lion_reduces_partial_dtensor_grad():
    mesh = init_device_mesh("cpu", (2,))
    rank = mesh.get_rank()
    p = nn.Parameter(distribute_tensor(torch.tensor([1.0, -2.0, 3.0]), mesh, [Replicate()]))
    local_grad = torch.tensor([1.0, -1.0, 1.0]) if rank == 0 else torch.tensor([-2.0, 3.0, -2.0])
    p.grad = DTensor.from_local(local_grad, mesh, [Partial()])

    optim = Lion([p], lr=1e-2, weight_decay=0.0)
    optim.step()

    p_ref = nn.Parameter(torch.tensor([1.0, -2.0, 3.0]))
    p_ref.grad = torch.tensor([-1.0, 2.0, -1.0])
    Lion([p_ref], lr=1e-2, weight_decay=0.0).step()

    torch.testing.assert_close(p.to_local(), p_ref.detach(), rtol=0, atol=0)
    torch.testing.assert_close(
        optim.state[p]["exp_avg"].to_local(),
        torch.tensor([-1.0, 2.0, -1.0]) * (1 - 0.99),
        rtol=0,
        atol=0,
    )


def test_lion_reduces_partial_dtensor_grad():
    run_distributed_test(
        _run_lion_reduces_partial_dtensor_grad, world_size=2, backend="gloo", start_method="spawn"
    )
