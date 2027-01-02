import numpy as np
import pytest
import torch

from olmo_core.ops import moe as ops
from olmo_core.testing import (
    DEVICES,
    requires_gpu,
    requires_multi_gpu,
    run_distributed_test,
)


@requires_gpu
@pytest.mark.parametrize(
    ("sl", "hs", "ne", "top_k"),
    [
        (4, 2, 2, 1),
        (4, 2, 2, 2),
        (4, 2, 2, 4),
        (1024, 1536, 4, 1),
        (1024, 1536, 4, 2),
        (1024, 1536, 4, 4),
        (1024, 1536, 64, 1),
        (1024, 1536, 64, 2),
        (1024, 1536, 64, 4),
        (1024, 1536, 128, 1),
        (1024, 1536, 128, 2),
        (1024, 1536, 128, 4),
        (16384, 768, 4, 1),
        (16384, 768, 4, 2),
        (16384, 768, 4, 4),
        (16384, 768, 64, 1),
        (16384, 768, 64, 2),
        (16384, 768, 64, 4),
        (16384, 768, 128, 1),
        (16384, 768, 128, 2),
        (16384, 768, 128, 4),
    ],
)
def test_binned_gather(sl: int, hs: int, ne: int, top_k: int):
    # NOTE: Capacity factor == 1.
    ec = (sl * top_k) // ne

    # Create the data and indices.
    x = torch.randn((sl, hs)).cuda().half()

    # Randomly assign tokens to experts.
    top_expert = torch.randint(0, ne, (sl * top_k,)).cuda().int()
    _, indices = torch.sort(top_expert)
    indices = indices.int()
    bins = torch.cumsum(torch.histc(top_expert, ne, min=0, max=ne - 1), 0).int()

    def binned_gather(
        x: torch.Tensor,
        indices: torch.Tensor,
        bins: torch.Tensor,
        ec: int,
        top_k: int,
    ):
        x_np = x.cpu().numpy()
        indices_np = indices.cpu().numpy()
        bins_np = bins.cpu().numpy()
        start = 0
        out = np.zeros((ne, ec, hs))
        for i in range(ne):
            end = bins_np[i]
            for j in range(min(ec, end - start)):
                index = indices_np[start + j] // top_k
                out[i, j, :] = x_np[index, :]
            start = end
        return torch.from_numpy(out).cuda().half()

    out = ops.binned_gather(x, indices, bins, ec, top_k)
    expected_out = binned_gather(x, indices, bins, ec, top_k)
    assert torch.all(torch.eq(out, expected_out))


@requires_gpu
@pytest.mark.parametrize(
    ("sl", "hs", "ne", "top_k"),
    [
        (4, 2, 2, 1),
        (4, 2, 2, 2),
        (4, 2, 2, 4),
        (1024, 1536, 4, 1),
        (1024, 1536, 4, 2),
        (1024, 1536, 4, 4),
        (1024, 1536, 64, 1),
        (1024, 1536, 64, 2),
        (1024, 1536, 64, 4),
        (1024, 1536, 128, 1),
        (1024, 1536, 128, 2),
        (1024, 1536, 128, 4),
        (16384, 768, 4, 1),
        (16384, 768, 4, 2),
        (16384, 768, 4, 4),
        (16384, 768, 64, 1),
        (16384, 768, 64, 2),
        (16384, 768, 64, 4),
        (16384, 768, 128, 1),
        (16384, 768, 128, 2),
        (16384, 768, 128, 4),
    ],
)
def test_binned_scatter(sl: int, hs: int, ne: int, top_k: int):
    # NOTE: Capacity factor == 1.
    ec = (sl * top_k) // ne

    # Create the data and indices.
    x = torch.randn((sl, hs)).cuda().half()

    # Randomly assign tokens to experts.
    top_expert = torch.randint(0, ne, (sl * top_k,)).cuda().int()
    _, indices = torch.sort(top_expert)
    indices = indices.int()
    bins = torch.cumsum(torch.histc(top_expert, ne, min=0, max=ne - 1), 0).int()

    # Sample weights for the scatter reduce.
    weights = torch.rand((sl * top_k,)).cuda().half()

    x = ops.binned_gather(x, indices, bins, ec, top_k)

    def binned_scatter(
        x: torch.Tensor,
        indices: torch.Tensor,
        weights: torch.Tensor,
        bins: torch.Tensor,
        top_k: int,
    ):
        x_np = x.cpu().numpy()
        indices_np = indices.cpu().numpy()
        weights_np = weights.cpu().numpy()
        bins_np = bins.cpu().numpy()
        start = 0
        out = np.zeros((sl, hs))
        for i in range(ne):
            end = bins_np[i]
            for j in range(min(ec, end - start)):
                index = indices_np[start + j]
                scale = weights_np[index]
                index //= top_k

                out[index, :] += scale * x_np[i, j, :]
            start = end
        return torch.from_numpy(out).cuda().half()

    out = ops.binned_scatter(x, indices, weights, bins, top_k)
    expected_out = binned_scatter(x, indices, weights, bins, top_k)

    # NOTE: We need to check approximate equality because the
    # scatter reduce uses atomics.
    assert (
        np.testing.assert_allclose(
            out.cpu(),
            expected_out.cpu(),
            rtol=5e-3,
        )
        is None
    )


@pytest.mark.parametrize("device", DEVICES)
def test_batched_histc(device: torch.device):
    x = torch.tensor([[0, 1, 1], [2, 0, 0]], device=device)
    hist = ops.batched_histc(x, 5)
    torch.testing.assert_close(
        hist, torch.tensor([[1, 2, 0, 0, 0], [2, 0, 1, 0, 0]], device=device)
    )


def _run_all_to_all_async_matches_sync():
    import torch.distributed as dist

    from olmo_core.distributed.utils import get_local_rank

    rank = dist.get_rank()
    local_rank = get_local_rank()
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    # Distinct input per rank; the async path and the synchronous reference run on the
    # same values, so output + gradient must match exactly.
    torch.manual_seed(42 + rank)
    x = torch.randn(8, 16, device=device, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    # Async path: launch, (a real caller overlaps compute here), then wait. The passthrough
    # tensor returned first must feed only the wait, so the backward handle survives.
    x_passthrough, y, handle = ops.all_to_all_async(x)
    y = ops.all_to_all_wait(x_passthrough, y, handle)

    # Synchronous reference.
    out_ref, _ = ops.all_to_all(x_ref, async_op=False)
    torch.testing.assert_close(y, out_ref)

    # Backward parity (the custom autograd does the reverse all-to-all).
    grad = torch.randn_like(y)
    y.backward(grad)
    out_ref.backward(grad)
    assert x.grad is not None and x_ref.grad is not None
    torch.testing.assert_close(x.grad, x_ref.grad)


@requires_multi_gpu
def test_all_to_all_async_matches_sync():
    run_distributed_test(_run_all_to_all_async_matches_sync, world_size=2, backend="nccl")


@pytest.mark.parametrize(
    ("output_split_sizes", "input_split_sizes"),
    [
        pytest.param(None, None, id="even"),
        pytest.param([8], [8], id="explicit-splits"),
    ],
)
def test_all_to_all_non_contiguous_input_and_grad(tmp_path, output_split_sizes, input_split_sizes):
    import torch.distributed as dist

    torch.manual_seed(42)
    base = torch.randn(4, 8, requires_grad=True)
    x = base.transpose(0, 1)
    assert not x.is_contiguous()

    base_ref = base.detach().clone().requires_grad_(True)
    x_ref = base_ref.transpose(0, 1)

    grad = torch.ones(4, 8).t()
    assert grad.shape == x.shape
    assert not grad.is_contiguous()

    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/dist", rank=0, world_size=1)
    try:
        out_ref, _ = ops.all_to_all(
            x_ref.contiguous(),
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
        )
        out_ref.backward(grad.contiguous())

        out, _ = ops.all_to_all(
            x,
            output_split_sizes=output_split_sizes,
            input_split_sizes=input_split_sizes,
        )
        assert out.is_contiguous()
        torch.testing.assert_close(out, out_ref)
        out.backward(grad)
        assert base.grad is not None and base_ref.grad is not None
        torch.testing.assert_close(base.grad, base_ref.grad)
    finally:
        dist.destroy_process_group()


def test_all_to_all_non_contiguous_grad(tmp_path):
    import torch.distributed as dist

    torch.manual_seed(42)
    x = torch.randn(8, 4, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    grad = torch.ones(4, 8).t()
    assert grad.shape == x.shape
    assert not grad.is_contiguous()

    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/dist", rank=0, world_size=1)
    try:
        out_ref, _ = ops.all_to_all(x_ref)
        out_ref.backward(grad.contiguous())

        out, _ = ops.all_to_all(x)
        out.backward(grad)
        assert x.grad is not None and x_ref.grad is not None
        torch.testing.assert_close(x.grad, x_ref.grad)
    finally:
        dist.destroy_process_group()


def test_all_to_all_async_non_contiguous_input(tmp_path):
    import torch.distributed as dist

    torch.manual_seed(42)
    base = torch.randn(4, 8, requires_grad=True)
    x = base.transpose(0, 1)
    assert not x.is_contiguous()

    base_ref = base.detach().clone().requires_grad_(True)
    x_ref = base_ref.transpose(0, 1)

    grad = torch.ones(4, 8).t()
    assert grad.shape == x.shape
    assert not grad.is_contiguous()

    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/dist", rank=0, world_size=1)
    try:
        out_ref, _ = ops.all_to_all(x_ref.contiguous())
        out_ref.backward(grad.contiguous())

        x_passthrough, y, handle = ops.all_to_all_async(x)
        y = ops.all_to_all_wait(x_passthrough, y, handle)
        assert y.is_contiguous()
        torch.testing.assert_close(y, out_ref)
        y.backward(grad)
        assert base.grad is not None and base_ref.grad is not None
        torch.testing.assert_close(base.grad, base_ref.grad)
    finally:
        dist.destroy_process_group()
