import pytest
import torch
import torch.nn as nn

from olmo_core.nn.fp32_linear import FP32OutputLinear
from olmo_core.nn.functional import weighted_cross_entropy_loss
from olmo_core.nn.vision.chunked_loss import chunked_weighted_cross_entropy_loss

N, D, V = 37, 16, 50


def _inputs(dtype, linear_cls, bias, seed=0):
    generator = torch.Generator().manual_seed(seed)
    head = linear_cls(D, V, bias=bias)
    with torch.no_grad():
        head.weight.copy_(torch.randn(V, D, generator=generator) * 3)
        if bias:
            head.bias.copy_(torch.randn(V, generator=generator))
    head = head.to(dtype)
    hidden = (torch.randn(N, D, generator=generator) * 3).to(dtype).requires_grad_(True)
    labels = torch.randint(0, V, (N,), generator=generator)
    labels[::7] = -100
    weights = torch.rand(N, generator=generator) * 2
    return head, hidden, labels, weights


def _run(head, hidden, labels, weights, chunked, chunk_size=8, compile=False):
    hidden = hidden.detach().clone().requires_grad_(True)
    head.zero_grad()
    if chunked:
        ce, z = chunked_weighted_cross_entropy_loss(
            head,
            hidden,
            labels,
            weights,
            compute_z_loss=True,
            chunk_size=chunk_size,
            compile=compile,
        )
    else:
        ce, z = weighted_cross_entropy_loss(head(hidden), labels, weights, compute_z_loss=True)
    (ce + z).backward()
    bias_grad = None if head.bias is None else head.bias.grad.float()
    assert z is not None and hidden.grad is not None and head.weight.grad is not None
    return ce.detach(), z.detach(), hidden.grad.float(), head.weight.grad.float(), bias_grad


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("linear_cls", [nn.Linear, FP32OutputLinear])
def test_chunked_loss_matches_the_one_shot_head(linear_cls, bias):
    """The chunked loss scores the head's own logits: float32-output heads keep them float32."""
    head, hidden, labels, weights = _inputs(torch.bfloat16, linear_cls, bias)
    expected = _run(head, hidden, labels, weights, chunked=False)
    actual = _run(head, hidden, labels, weights, chunked=True)
    # Gradients: the CUDA FP32-output projection rounds the logit gradient to the operand dtype
    # before its GEMMs (as the chunked backward does), while the CPU reference keeps float32, so
    # they agree to bfloat16 precision relative to the gradient's scale.
    for want, got in zip(expected[2:], actual[2:]):
        if want is None:
            assert got is None
        else:
            torch.testing.assert_close(got, want, rtol=0, atol=0.03 * float(want.abs().max()))
    # The scalars are tight: any extra rounding of the logits would show here.
    torch.testing.assert_close(actual[0], expected[0], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(actual[1], expected[1], rtol=1e-4, atol=1e-4)


def test_fp32_output_head_logits_are_not_rounded_to_the_operand_dtype():
    fp32_head, hidden, labels, weights = _inputs(torch.bfloat16, FP32OutputLinear, False)
    plain = nn.Linear(D, V, bias=False).to(torch.bfloat16)
    plain.weight.data.copy_(fp32_head.weight.data)
    chunked_fp32 = _run(fp32_head, hidden, labels, weights, chunked=True)[0]
    chunked_plain = _run(plain, hidden, labels, weights, chunked=True)[0]
    one_shot_fp32 = _run(fp32_head, hidden, labels, weights, chunked=False)[0]
    # The two heads differ on these inputs, and the chunked loss follows the float32 one.
    assert abs(float(one_shot_fp32 - chunked_plain)) > 1e-3
    assert abs(float(one_shot_fp32 - chunked_fp32)) < 1e-4
