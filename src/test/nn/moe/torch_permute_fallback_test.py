import pytest
import torch

from olmo_core.nn.moe import utils as moe_utils


@pytest.mark.parametrize("top_k", [1, 2, 4])
def test_torch_moe_permute_fallback_round_trip(top_k: int):
    torch.manual_seed(0)
    n_tokens, n_experts, d = 11, 6, 8
    x = torch.randn(n_tokens, d)
    routing = torch.stack([torch.randperm(n_experts)[:top_k] for _ in range(n_tokens)])
    probs = torch.rand(n_tokens, top_k)
    w = torch.randn(n_experts, d, d)

    permuted, row_map = moe_utils._torch_moe_permute(
        x, routing, num_out_tokens=n_tokens * top_k, map_type="index"
    )
    # Rows come grouped by expert, in ascending expert order.
    counts = torch.bincount(routing.reshape(-1), minlength=n_experts)
    expert_of_row = torch.repeat_interleave(torch.arange(n_experts), counts)
    out_rows = torch.einsum("rd,rde->re", permuted, w[expert_of_row])
    got = moe_utils._torch_moe_unpermute(
        out_rows, row_map, merging_probs=probs, restore_shape=x.shape, map_type="index"
    )

    want = torch.zeros_like(x)
    for t in range(n_tokens):
        for j in range(top_k):
            want[t] += probs[t, j] * (x[t] @ w[routing[t, j]])
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
