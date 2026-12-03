"""Independent recurrence and cache checks, separate from BF16 HF agreement."""

import json
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("OLMOE3_RUN_GPU_TESTS") != "1",
    reason="Requires the pinned GPU runtime",
)


@pytest.mark.parametrize("key_dim,value_dim", [(64, 128), (128, 256)])
@pytest.mark.parametrize("allow_negative_eigenvalues", [False, True])
def test_indexed_decode_against_fp64_recurrence(
    key_dim, value_dim, allow_negative_eigenvalues, record_property
):
    from fla.modules.l2norm import l2norm_fwd
    from olmoe3_vllm_plugin.kda import fla_kda_decode

    # Three live requests in a larger pool, with nonzero, distinct initial states.
    # Reorder the batch on every step and include inactive metadata padding.
    torch.manual_seed(928)
    heads, requests, slots = 2, 3, 8
    cache = torch.randn(slots, heads, value_dim, key_dim, device="cuda") * 0.01
    oracle = cache.double()
    base_indices = torch.tensor([5, 1, 7], device="cuda", dtype=torch.int32)
    starts = torch.arange(requests + 1, device="cuda", dtype=torch.int32)
    A_log = torch.linspace(-2.0, 1.0, heads, device="cuda")
    dt_bias = torch.linspace(-1.0, 1.0, heads * key_dim, device="cuda")
    max_state_error = max_output_error = 0.0
    with torch.inference_mode():
        for step in range(32):
            active = base_indices.roll(step)
            padded_indices = torch.cat((active, active.new_tensor([-1, -1])))
            q, k, g = [
                torch.randn(1, requests, heads, key_dim, device="cuda", dtype=torch.bfloat16)
                for _ in range(3)
            ]
            # Exercise both strong forgetting and longer-lived state.
            g = g - (4.0 if step % 2 else 0.0)
            v = torch.randn(1, requests, heads, value_dim, device="cuda", dtype=torch.bfloat16)
            beta = torch.randn(1, requests, heads, device="cuda").sigmoid()
            if allow_negative_eigenvalues:
                beta = 2.0 * beta

            # The recurrence oracle starts after the explicitly BF16 Q/K norm.
            # Every state update, decay, contraction, and output below is otherwise
            # independent PyTorch FP64 math; it does not call an FLA recurrence.
            qn, _ = l2norm_fwd(q)
            kn, _ = l2norm_fwd(k)
            q64, k64, v64 = qn[0].double(), kn[0].double(), v[0].double()
            decay = torch.exp(
                -A_log.double().exp()[:, None]
                * torch.nn.functional.softplus(
                    g[0].double() + dt_bias.double().reshape(heads, key_dim)
                )
            )
            state = oracle[active] * decay.unsqueeze(-2)
            residual = v64 - (state * k64.unsqueeze(-2)).sum(-1)
            state += (residual * beta[0].double().unsqueeze(-1)).unsqueeze(-1) * k64.unsqueeze(-2)
            expected_output = (state * q64.unsqueeze(-2)).sum(-1) * key_dim**-0.5
            oracle[active] = state
            before = cache.clone()
            actual = fla_kda_decode(
                q,
                k,
                v,
                g,
                beta,
                A_log=A_log,
                dt_bias=dt_bias,
                recurrent_state=cache,
                state_indices=padded_indices,
                cu_seqlens=starts,
            )
            assert actual.shape == (1, requests, heads, value_dim)
            assert actual.dtype == torch.bfloat16 and cache.dtype == torch.float32
            assert torch.isfinite(actual).all() and torch.isfinite(cache).all()
            inactive = torch.ones(slots, dtype=torch.bool, device="cuda")
            inactive[active] = False
            torch.testing.assert_close(cache[inactive], before[inactive], rtol=0, atol=0)
            torch.testing.assert_close(cache[active].double(), state, atol=1e-6, rtol=2e-5)
            # BF16 machine epsilon in relative error, plus a cancellation floor; this is
            # a kernel-output bound, not the separate 0.03 model logprob bound.
            torch.testing.assert_close(
                actual[0].float(),
                expected_output.bfloat16().float(),
                atol=5e-7,
                rtol=1 / 128,
            )
            max_state_error = max(
                max_state_error, (cache[active].double() - state).abs().max().item()
            )
            max_output_error = max(
                max_output_error,
                (actual[0].double() - expected_output).abs().max().item(),
            )
    record_property(
        "fp64_recurrence",
        json.dumps(
            {
                "key_dim": key_dim,
                "value_dim": value_dim,
                "allow_negative_eigenvalues": allow_negative_eigenvalues,
                "steps_per_request": 32,
                "requests": requests,
                "max_state_abs_error": max_state_error,
                "max_output_abs_error_before_bf16_rounding": max_output_error,
            }
        ),
    )
