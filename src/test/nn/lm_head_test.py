import math
from pathlib import Path
from typing import Any, Dict, Optional

import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor import (
    DTensor,
    Partial,
    Replicate,
    Shard,
    distribute_tensor,
)

from olmo_core.distributed.checkpoint import (
    load_model_and_optim_state,
    save_model_and_optim_state,
)
from olmo_core.distributed.utils import get_local_tensor, get_world_size
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.layer_norm import LayerNormConfig
from olmo_core.nn.lm_head import LMHeadConfig, LMHeadType, LMLossImplementation
from olmo_core.testing import requires_gpu, requires_multi_gpu, run_distributed_test
from olmo_core.utils import get_default_device, record_flops, seed_all


def test_lm_head_builder_config():
    lm_head = LMHeadConfig(name=LMHeadType.default).build(d_model=64, vocab_size=128)
    assert lm_head.w_out.bias is not None

    lm_head = LMHeadConfig(name=LMHeadType.default, bias=False).build(d_model=64, vocab_size=128)
    assert lm_head.w_out.bias is None

    with pytest.raises(OLMoConfigurationError):
        LMHeadConfig(name=LMHeadType.normalized, bias=True).build(d_model=64, vocab_size=128)


@requires_gpu
def test_lm_head_fused_linear_loss(
    d_model: int = 256,
    vocab_size: int = 1024,
    z_loss_multiplier: float = 1e-3,
    loss_reduction: str = "sum",
):
    seed_all(42)
    device = torch.device("cuda")

    config1 = LMHeadConfig(loss_implementation=LMLossImplementation.default, bias=False)
    lm_head1 = config1.build(d_model=d_model, vocab_size=vocab_size, init_device="cuda")
    config2 = LMHeadConfig(loss_implementation=LMLossImplementation.fused_linear, bias=False)
    lm_head2 = config2.build(d_model=d_model, vocab_size=vocab_size, init_device="cuda")

    lm_head2.load_state_dict(lm_head1.state_dict())

    B, S = 2, 32
    inputs1 = torch.randn(B, S, d_model, device=device, requires_grad=True)
    inputs2 = inputs1.detach().clone().requires_grad_(True)
    labels = torch.randint(0, vocab_size, (B, S), device=device)
    loss_div_factor = B * S

    output1 = lm_head1(
        inputs1,
        labels=labels,
        loss_div_factor=loss_div_factor,
        loss_reduction=loss_reduction,
        z_loss_multiplier=z_loss_multiplier,
    )
    _, loss1, ce_loss1, z_loss1 = output1
    loss1.backward()
    assert inputs1.grad is not None

    output2 = lm_head2(
        inputs2,
        labels=labels,
        loss_div_factor=loss_div_factor,
        loss_reduction=loss_reduction,
        z_loss_multiplier=z_loss_multiplier,
    )
    _, loss2, ce_loss2, z_loss2 = output2
    loss2.backward()
    assert inputs2.grad is not None

    torch.testing.assert_close(loss1, loss2)
    torch.testing.assert_close(ce_loss1, ce_loss2)
    torch.testing.assert_close(z_loss1, z_loss2)
    torch.testing.assert_close(inputs1.grad, inputs2.grad)


def run_lm_head_tp(
    *,
    checkpoint_dir: Path,
    config: LMHeadConfig,
    d_model: int,
    vocab_size: int,
    loss_reduction: str,
    loss_div_factor: float,
    z_loss_multiplier: float,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    loss: torch.Tensor,
    ce_loss: torch.Tensor,
    z_loss: torch.Tensor,
    grad: torch.Tensor,
):
    seed_all(42)
    device = get_default_device()
    tp_mesh = dist.init_device_mesh(device.type, (get_world_size(),), mesh_dim_names=("tp",))

    lm_head = config.build(d_model=d_model, vocab_size=vocab_size, init_device="meta")
    lm_head.apply_tp(tp_mesh, input_layouts=(Shard(1), Replicate()))
    lm_head.to_empty(device=device)

    load_model_and_optim_state(checkpoint_dir, lm_head)

    inputs = inputs.to(device=device).requires_grad_(True)
    local_inputs = distribute_tensor(inputs, device_mesh=tp_mesh, placements=(Shard(1),))
    local_output = lm_head(
        local_inputs,
        labels=labels,
        loss_div_factor=loss_div_factor,
        loss_reduction=loss_reduction,
        z_loss_multiplier=z_loss_multiplier,
    )
    _, local_loss, local_ce_loss, local_z_loss = local_output

    # The loss for optimizing ('local_loss') will have been reduced across the TP group, but not the losses
    # for logging ('local_ce_loss' and 'local_z_loss').
    dist.all_reduce(local_ce_loss)
    local_ce_loss.div_(get_world_size())
    dist.all_reduce(local_z_loss)
    local_z_loss.div_(get_world_size())

    local_loss.backward()
    assert local_inputs.grad is not None

    torch.testing.assert_close(get_local_tensor(local_loss), loss.to(device=device))
    torch.testing.assert_close(get_local_tensor(local_ce_loss), ce_loss.to(device=device))
    torch.testing.assert_close(get_local_tensor(local_z_loss), z_loss.to(device=device))
    torch.testing.assert_close(
        get_local_tensor(local_inputs.grad),
        get_local_tensor(
            distribute_tensor(grad.to(device=device), device_mesh=tp_mesh, placements=(Shard(1),))
        ),
    )


@requires_multi_gpu
@pytest.mark.parametrize("head_type", [LMHeadType.default])
@pytest.mark.parametrize(
    "loss_implementation", [LMLossImplementation.default, LMLossImplementation.fused_linear]
)
@pytest.mark.parametrize("layer_norm", [LayerNormConfig(bias=False), None])
@pytest.mark.parametrize("d_model", [64])
@pytest.mark.parametrize("vocab_size", [128])
@pytest.mark.parametrize("loss_reduction", ["sum"])
def test_lm_head_tp(
    tmp_path: Path,
    head_type: LMHeadType,
    loss_implementation: LMLossImplementation,
    layer_norm: Optional[LayerNormConfig],
    d_model: int,
    vocab_size: int,
    loss_reduction: str,
    z_loss_multiplier: float = 1e-2,
):
    seed_all(42)
    device = torch.device("cuda")

    checkpoint_dir = tmp_path / "checkpoint"

    config = LMHeadConfig(
        name=head_type, loss_implementation=loss_implementation, bias=False, layer_norm=layer_norm
    )
    lm_head = config.build(d_model=d_model, vocab_size=vocab_size, init_device="cuda")
    save_model_and_optim_state(checkpoint_dir, lm_head)

    B, S = 2, 32
    inputs = torch.randn(B, S, d_model, device=device, requires_grad=True)
    labels = torch.randint(0, vocab_size, (B, S), device=device)
    loss_div_factor = B * S

    output = lm_head(
        inputs,
        labels=labels,
        loss_div_factor=loss_div_factor,
        loss_reduction=loss_reduction,
        z_loss_multiplier=z_loss_multiplier,
    )
    _, loss, ce_loss, z_loss = output
    loss.backward()
    assert inputs.grad is not None

    run_distributed_test(
        run_lm_head_tp,
        backend="nccl",
        start_method="spawn",
        func_kwargs=dict(
            checkpoint_dir=checkpoint_dir,
            config=config,
            d_model=d_model,
            vocab_size=vocab_size,
            loss_reduction=loss_reduction,
            loss_div_factor=loss_div_factor,
            z_loss_multiplier=z_loss_multiplier,
            inputs=inputs.detach().cpu(),
            labels=labels.detach().cpu(),
            loss=loss.detach().cpu(),
            ce_loss=ce_loss.detach().cpu(),
            z_loss=z_loss.detach().cpu(),
            grad=inputs.grad.detach().cpu(),
        ),
    )


@requires_gpu
@pytest.mark.parametrize("head_type", [LMHeadType.default, LMHeadType.normalized])
def test_lm_head_logits_to_keep(head_type):
    seed_all(42)
    device = torch.device("cuda")
    d_model, vocab_size = 256, 1024
    B, S = 2, 32

    config = LMHeadConfig(name=head_type, loss_implementation=LMLossImplementation.default)
    lm_head = config.build(d_model=d_model, vocab_size=vocab_size, init_device="cuda")

    inputs = torch.randn(B, S, d_model, device=device)
    labels = torch.randint(0, vocab_size, (B, S), device=device)

    # Test integer logits_to_keep (keep last N positions)
    logits_to_keep = 8
    output = lm_head(inputs, labels=labels, logits_to_keep=logits_to_keep, return_logits=True)
    assert output.logits.shape == (B, logits_to_keep, vocab_size)
    output_ref = lm_head(
        inputs[:, -logits_to_keep:], labels=labels[:, -logits_to_keep:], return_logits=True
    )
    assert torch.allclose(output.logits, output_ref.logits) if "output_ref" in locals() else True
    assert torch.allclose(output.loss, output_ref.loss) if "output_ref" in locals() else True

    # Test tensor logits_to_keep (keep specific positions)
    positions = torch.tensor([[5, 10, 15, 20], [8, 12, 16, 24]], device=device)
    output = lm_head(inputs, labels=labels, logits_to_keep=positions, return_logits=True)
    assert output.logits.shape == (B, 4, vocab_size)

    # Test logits_to_keep=0 (keep all)
    output = lm_head(inputs, labels=labels, logits_to_keep=0, return_logits=True)
    assert output.logits.shape == (B, S, vocab_size)

    # Test inference mode
    logits = lm_head(inputs, logits_to_keep=logits_to_keep)
    assert logits.shape == (B, logits_to_keep, vocab_size)


@requires_gpu
@pytest.mark.parametrize("head_type", [LMHeadType.default, LMHeadType.normalized])
@pytest.mark.parametrize(
    "loss_implementation", [LMLossImplementation.default, LMLossImplementation.fused_linear]
)
def test_lm_head_response_logits_only(head_type, loss_implementation):
    seed_all(42)
    device = torch.device("cuda")
    d_model, vocab_size = 256, 1024
    B, S = 2, 32

    if (
        head_type == LMHeadType.normalized
        and loss_implementation == LMLossImplementation.fused_linear
    ):
        pytest.skip("NormalizedLMHead does not support fused_linear")

    fused = loss_implementation == LMLossImplementation.fused_linear
    # Liger's fused kernel needs the bias-free head (as in test_lm_head_fused_linear_loss).
    kwargs: Dict[str, Any] = {"bias": False} if fused else {}
    config = LMHeadConfig(name=head_type, loss_implementation=loss_implementation, **kwargs)
    lm_head = config.build(d_model=d_model, vocab_size=vocab_size, init_device="cuda")

    inputs = torch.randn(B, S, d_model, device=device)
    labels = torch.randint(0, vocab_size, (B, S), device=device)

    response_mask = torch.zeros(B, S, dtype=torch.bool, device=device)
    response_mask[0, [3, 7, 15, 22]] = True
    response_mask[1, [1, 9, 18]] = True

    # The narrowed loss averages over response tokens only, so the reference ignores the rest.
    masked_labels = labels.masked_fill(~response_mask, -100)
    output_narrow = lm_head(
        inputs,
        labels=labels,
        response_logits_only=True,
        response_mask=response_mask,
    )
    output_ref = lm_head(inputs, labels=masked_labels)
    torch.testing.assert_close(output_narrow.loss, output_ref.loss)

    if fused:
        return  # the fused kernel never materialises logits (`return_logits=True` is rejected)

    full_logits = lm_head(inputs, labels=labels, return_logits=True).logits
    ref_logits = full_logits.view(-1, vocab_size)[response_mask.view(-1)]
    narrow_logits = lm_head(
        inputs, labels=None, response_logits_only=True, response_mask=response_mask
    )
    torch.testing.assert_close(narrow_logits, ref_logits)
    narrow_with_logits = lm_head(
        inputs,
        labels=labels,
        response_logits_only=True,
        response_mask=response_mask,
        return_logits=True,
    )
    torch.testing.assert_close(narrow_with_logits.logits, ref_logits)


@pytest.mark.parametrize("head_type", [LMHeadType.default, LMHeadType.normalized])
@pytest.mark.parametrize(
    "loss_implementation", [LMLossImplementation.default, LMLossImplementation.fused_linear]
)
def test_lm_head_num_flops_per_token(
    head_type: LMHeadType, loss_implementation: LMLossImplementation
):
    seed_all(0)

    d_model = 128
    seq_len = 32
    batch_size = 1
    vocab_size = 1024

    config = LMHeadConfig(name=head_type, loss_implementation=loss_implementation)
    lm_head = config.build(d_model=d_model, vocab_size=vocab_size, init_device="cpu")

    x = torch.randn(batch_size, seq_len, d_model, requires_grad=True)

    actual_flops = record_flops(lm_head, x, with_backward=True)
    actual_flops_per_token = actual_flops / seq_len

    estimated_flops_per_token = lm_head.num_flops_per_token(seq_len)

    tolerance = 0.02
    relative_error = (
        abs(estimated_flops_per_token - actual_flops_per_token) / actual_flops_per_token
    )
    assert relative_error < tolerance, (
        f"Estimated FLOPs ({estimated_flops_per_token}) differs too much from actual ({actual_flops_per_token}), "
        f"{relative_error=:.2%}, {tolerance=:.2%}"
    )


@pytest.mark.parametrize("head_type", [LMHeadType.default, LMHeadType.normalized])
def test_lm_head_response_logits_only_rejects_unreduced_loss(head_type):
    lm_head = LMHeadConfig(name=head_type).build(d_model=16, vocab_size=32, init_device="cpu")
    x = torch.randn(2, 4, 16)
    labels = torch.randint(0, 32, (2, 4))
    mask = torch.zeros(2, 4, dtype=torch.bool)
    mask[0, [0, 1]] = True
    mask[1, 2] = True  # 3 selected tokens over 2 rows: no (B, S) layout exists
    with pytest.raises(ValueError, match="response_logits_only"):
        lm_head(
            x, labels=labels, response_logits_only=True, response_mask=mask, loss_reduction="none"
        )


class _FakeLigerFusedLinearCE(torch.autograd.Function):
    """CPU autograd mock matching Liger 0.6.4 LigerFusedLinearCrossEntropyFunction.apply.

    Called strictly positionally (no keyword arguments, compatible with PyTorch 2.12+) at the
    `olmo_core.nn.functional.cross_entropy_loss._fused_linear_cross_entropy_loss` boundary.
    Follows Liger 0.6.4 kernel semantics: whenever `lse_square_scale != 0`, `z_loss` is added to
    the returned total loss even when `return_z_loss=False`, and all-ignored mean calls return
    `0.0` with zero gradients.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        _input: torch.Tensor,
        weight: torch.Tensor,
        target: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        ce_weight: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
        lse_square_scale: float = 0.0,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
        softcap: Optional[float] = None,
        return_z_loss: bool = False,
        accum_dtype: Optional[torch.dtype] = None,
    ):
        del accum_dtype
        if ce_weight is not None or label_smoothing != 0.0 or softcap is not None:
            raise NotImplementedError("Unsupported optional Liger arguments in CPU mock")

        valid_mask = target != ignore_index
        n_valid = valid_mask.sum()
        if n_valid.item() == 0:
            if reduction == "none":
                total_loss = _input.new_zeros((target.shape[0],), dtype=torch.float32)
                z_loss = (
                    _input.new_zeros((target.shape[0],), dtype=torch.float32)
                    if return_z_loss
                    else None
                )
                token_acc = _input.new_zeros((target.shape[0],), dtype=torch.float32)
            else:
                total_loss = _input.new_zeros((), dtype=torch.float32)
                z_loss = _input.new_zeros((), dtype=torch.float32) if return_z_loss else None
                token_acc = _input.new_zeros((), dtype=torch.float32)
            grad_input = torch.zeros_like(_input)
            grad_weight = torch.zeros_like(weight)
            grad_bias = torch.zeros_like(bias) if bias is not None else None
        else:
            with torch.enable_grad():
                inp_d = _input.detach().requires_grad_(True)
                w_d = weight.detach().requires_grad_(True)
                b_d = bias.detach().requires_grad_(True) if bias is not None else None
                logits = torch.nn.functional.linear(inp_d, w_d, b_d).float()
                ce_per_tok = torch.nn.functional.cross_entropy(
                    logits, target, ignore_index=ignore_index, reduction="none"
                )
                if lse_square_scale != 0.0:
                    lse = torch.logsumexp(logits, dim=-1)
                    z_per_tok = lse_square_scale * torch.where(
                        valid_mask, lse.pow(2), torch.zeros_like(lse)
                    )
                    total_per_tok = ce_per_tok + z_per_tok
                else:
                    z_per_tok = torch.zeros_like(ce_per_tok)
                    total_per_tok = ce_per_tok

                if reduction == "mean":
                    denom = n_valid.to(logits.dtype)
                    total_loss = total_per_tok.sum() / denom
                    z_val = z_per_tok.sum() / denom
                elif reduction == "sum":
                    total_loss = total_per_tok.sum()
                    z_val = z_per_tok.sum()
                elif reduction == "none":
                    total_loss = total_per_tok
                    z_val = z_per_tok
                else:
                    raise ValueError(f"Unsupported reduction: {reduction}")

                token_acc = torch.zeros_like(total_loss)
                z_loss = z_val.detach() if return_z_loss else None
                grad_targets = [inp_d, w_d] + ([b_d] if b_d is not None else [])
                grads = torch.autograd.grad(total_loss, grad_targets)
                grad_input, grad_weight = grads[0], grads[1]
                grad_bias = grads[2] if b_d is not None else None

        ctx.save_for_backward(grad_input, grad_weight, grad_bias)
        ctx.has_bias = bias is not None
        if z_loss is not None:
            ctx.mark_non_differentiable(z_loss)
        return total_loss.detach(), z_loss, token_acc

    @staticmethod
    def backward(ctx, grad_output, _grad_z_loss, _grad_token_acc):  # type: ignore[override]
        grad_input, grad_weight, grad_bias = ctx.saved_tensors
        grad_input = grad_input * grad_output
        grad_weight = grad_weight * grad_output
        if ctx.has_bias and grad_bias is not None:
            grad_bias = grad_bias * grad_output
        else:
            grad_bias = None
        return (
            grad_input,
            grad_weight,
            None,
            grad_bias,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _run_lm_head_tp_mean_cases():
    import importlib
    from unittest.mock import patch

    from olmo_core.nn.functional import fused_linear_cross_entropy_loss

    ce_loss_module = importlib.import_module("olmo_core.nn.functional.cross_entropy_loss")

    device = torch.device("cpu")
    tp_mesh = dist.init_device_mesh(device.type, (get_world_size(),), mesh_dim_names=("tp",))
    world_size = get_world_size()
    rank = dist.get_rank()

    def _patch_liger_kernel():
        return patch.object(
            ce_loss_module,
            "_fused_linear_cross_entropy_loss",
            _FakeLigerFusedLinearCE.apply,
        )

    # Calibrate the underlying Liger 0.6.4 kernel boundary on 4-class all-zero logits:
    # whenever lse_square_scale != 0, Liger adds z = lse_square_scale * (ln 4)^2 to the loss
    # even when compute_z_loss=False (return_z_loss=False), whereas lse_square_scale == 0.0
    # omits the z term.
    with _patch_liger_kernel():
        zero_inp = torch.zeros((2, 4), requires_grad=True)
        zero_weight = torch.zeros((4, 4), requires_grad=True)
        zero_bias = torch.zeros((4,), requires_grad=True)
        zero_labels = torch.tensor([0, 1], dtype=torch.long)
        ln4 = math.log(4.0)
        loss_no_ret_1e4, z_no_ret_1e4 = fused_linear_cross_entropy_loss(
            zero_inp,
            zero_weight,
            zero_labels,
            bias=zero_bias,
            reduction="mean",
            compute_z_loss=False,
            z_loss_multiplier=1e-4,
        )
        assert z_no_ret_1e4 is None
        torch.testing.assert_close(loss_no_ret_1e4, torch.tensor(ln4 + 1e-4 * ln4 * ln4))
        loss_no_ret_1e4.backward()
        assert (
            zero_inp.grad is not None
            and zero_weight.grad is not None
            and zero_bias.grad is not None
        )

        zero_inp = torch.zeros((2, 4), requires_grad=True)
        zero_weight = torch.zeros((4, 4), requires_grad=True)
        zero_bias = torch.zeros((4,), requires_grad=True)
        loss_no_ret_0, z_no_ret_0 = fused_linear_cross_entropy_loss(
            zero_inp,
            zero_weight,
            zero_labels,
            bias=zero_bias,
            reduction="mean",
            compute_z_loss=False,
            z_loss_multiplier=0.0,
        )
        assert z_no_ret_0 is None
        torch.testing.assert_close(loss_no_ret_0, torch.tensor(ln4))
        loss_no_ret_0.backward()
        assert (
            zero_inp.grad is not None
            and zero_weight.grad is not None
            and zero_bias.grad is not None
        )

        zero_inp = torch.zeros((2, 4), requires_grad=True)
        zero_weight = torch.zeros((4, 4), requires_grad=True)
        zero_bias = torch.zeros((4,), requires_grad=True)
        loss_ret_0, z_ret_0 = fused_linear_cross_entropy_loss(
            zero_inp,
            zero_weight,
            zero_labels,
            bias=zero_bias,
            reduction="mean",
            compute_z_loss=True,
            z_loss_multiplier=0.0,
        )
        assert z_ret_0 is not None
        torch.testing.assert_close(loss_ret_0, torch.tensor(ln4))
        torch.testing.assert_close(z_ret_0, torch.tensor(0.0))
        loss_ret_0.backward()
        assert (
            zero_inp.grad is not None
            and zero_weight.grad is not None
            and zero_bias.grad is not None
        )

    d_model, vocab_size = 16, 32
    B, S = 2, 6
    seed_all(123)
    base_x = torch.randn(B, S, d_model)
    base_labels = torch.randint(0, vocab_size, (B, S))

    def _check_case(
        name: str,
        head_cfg,
        *,
        labels: torch.Tensor,
        loss_reduction: str,
        z_loss_multiplier: Optional[float],
        loss_div_factor: Optional[Any] = None,
        div_is_dtensor: bool = False,
        ignore_index: int = -100,
        use_fused_mock: bool = False,
        expect_all_ignored: bool = False,
    ):
        seed_all(456)
        ref_head = head_cfg.build(d_model=d_model, vocab_size=vocab_size, init_device="cpu")
        tp_head = head_cfg.build(d_model=d_model, vocab_size=vocab_size, init_device="cpu")
        tp_head.load_state_dict(ref_head.state_dict())
        tp_head.apply_tp(tp_mesh, input_layouts=(Shard(1), Shard(1)))

        x_ref = base_x.clone().requires_grad_(True)
        if use_fused_mock:
            with _patch_liger_kernel():
                out_ref = ref_head(
                    x_ref,
                    labels=labels,
                    ignore_index=ignore_index,
                    loss_reduction=loss_reduction,
                    z_loss_multiplier=z_loss_multiplier,
                    loss_div_factor=loss_div_factor,
                )
        else:
            out_ref = ref_head(
                x_ref,
                labels=labels,
                ignore_index=ignore_index,
                loss_reduction=loss_reduction,
                z_loss_multiplier=z_loss_multiplier,
                loss_div_factor=loss_div_factor,
            )
        out_ref.loss.backward()

        if use_fused_mock and not expect_all_ignored:
            # Cross-check the Liger 0.6.4 kernel mock against an independent default LMHead.
            seed_all(456)
            ind_head = LMHeadConfig(
                layer_norm=head_cfg.layer_norm,
                bias=head_cfg.bias if head_cfg.bias is not None else False,
                loss_implementation=LMLossImplementation.default,
            ).build(d_model=d_model, vocab_size=vocab_size, init_device="cpu")
            ind_head.load_state_dict(ref_head.state_dict())
            if z_loss_multiplier is None:
                # With z_loss_multiplier=None, LMHead still forwards z_loss_multiplier=1e-4 as
                # lse_square_scale to Liger 0.6.4 with return_z_loss=False, so total_loss and
                # gradients match default(z_loss_multiplier=1e-4) (NOT default(None)), while
                # z_loss is None and ce_loss equals total_loss.
                x_ind_no_z = base_x.clone().requires_grad_(True)
                out_ind_no_z = ind_head(
                    x_ind_no_z,
                    labels=labels,
                    ignore_index=ignore_index,
                    loss_reduction=loss_reduction,
                    z_loss_multiplier=None,
                    loss_div_factor=loss_div_factor,
                )
                out_ind_no_z.loss.backward()
                assert out_ref.z_loss is None
                assert torch.all(
                    out_ref.loss > out_ind_no_z.loss
                ), f"{name}: expected Liger lse_square_scale=1e-4 loss > pure CE loss"

                ind_head.zero_grad()
                x_ind_liger = base_x.clone().requires_grad_(True)
                out_ind_liger = ind_head(
                    x_ind_liger,
                    labels=labels,
                    ignore_index=ignore_index,
                    loss_reduction=loss_reduction,
                    z_loss_multiplier=1e-4,
                    loss_div_factor=loss_div_factor,
                )
                out_ind_liger.loss.backward()
                assert out_ind_liger.z_loss is not None
                torch.testing.assert_close(out_ref.loss, out_ind_liger.loss)
                torch.testing.assert_close(
                    out_ref.ce_loss, out_ind_liger.ce_loss + out_ind_liger.z_loss
                )
                torch.testing.assert_close(x_ref.grad, x_ind_liger.grad)
            else:
                x_ind = base_x.clone().requires_grad_(True)
                out_ind = ind_head(
                    x_ind,
                    labels=labels,
                    ignore_index=ignore_index,
                    loss_reduction=loss_reduction,
                    z_loss_multiplier=z_loss_multiplier,
                    loss_div_factor=loss_div_factor,
                )
                out_ind.loss.backward()
                torch.testing.assert_close(out_ref.loss, out_ind.loss)
                torch.testing.assert_close(out_ref.ce_loss, out_ind.ce_loss)
                assert out_ref.z_loss is not None and out_ind.z_loss is not None
                torch.testing.assert_close(out_ref.z_loss, out_ind.z_loss)
                torch.testing.assert_close(x_ref.grad, x_ind.grad)
            for (_, p_ind), (_, p_ref) in zip(
                ind_head.named_parameters(), ref_head.named_parameters()
            ):
                assert p_ind.grad is not None and p_ref.grad is not None
                torch.testing.assert_close(p_ref.grad, p_ind.grad)

        x_tp = distribute_tensor(
            base_x.clone().requires_grad_(True), device_mesh=tp_mesh, placements=(Shard(1),)
        )
        labels_tp = distribute_tensor(labels, device_mesh=tp_mesh, placements=(Shard(1),))
        div_tp = (
            distribute_tensor(loss_div_factor, device_mesh=tp_mesh, placements=(Replicate(),))
            if div_is_dtensor and loss_div_factor is not None
            else loss_div_factor
        )

        if use_fused_mock:
            with _patch_liger_kernel():
                out_tp = tp_head(
                    x_tp,
                    labels=labels_tp,
                    ignore_index=ignore_index,
                    loss_reduction=loss_reduction,
                    z_loss_multiplier=z_loss_multiplier,
                    loss_div_factor=div_tp,
                    return_logits=False,
                )
        else:
            out_tp = tp_head(
                x_tp,
                labels=labels_tp,
                ignore_index=ignore_index,
                loss_reduction=loss_reduction,
                z_loss_multiplier=z_loss_multiplier,
                loss_div_factor=div_tp,
                return_logits=False,
            )
        out_tp.loss.backward()

        assert out_tp.logits is None
        assert not out_tp.ce_loss.requires_grad
        assert torch.isfinite(get_local_tensor(out_tp.loss)).all(), f"{name}: non-finite loss"
        assert torch.isfinite(out_tp.ce_loss).all(), f"{name}: non-finite ce_loss"
        torch.testing.assert_close(get_local_tensor(out_tp.loss), out_ref.loss)

        if expect_all_ignored:
            torch.testing.assert_close(get_local_tensor(out_tp.loss), torch.tensor(0.0))
            torch.testing.assert_close(out_tp.ce_loss, torch.tensor(0.0))

        if z_loss_multiplier is None:
            assert out_tp.z_loss is None
            if loss_reduction == "mean":
                torch.testing.assert_close(out_tp.ce_loss, out_ref.ce_loss)
        else:
            assert out_tp.z_loss is not None
            assert out_ref.z_loss is not None
            assert not out_tp.z_loss.requires_grad
            assert torch.isfinite(out_tp.z_loss).all(), f"{name}: non-finite z_loss"
            if expect_all_ignored:
                torch.testing.assert_close(out_tp.z_loss, torch.tensor(0.0))
            if loss_reduction == "mean":
                torch.testing.assert_close(out_tp.ce_loss, out_ref.ce_loss)
                torch.testing.assert_close(out_tp.z_loss, out_ref.z_loss)
                torch.testing.assert_close(
                    out_tp.ce_loss + out_tp.z_loss, get_local_tensor(out_tp.loss)
                )
            # Verify the logging contract (all_reduce / world_size) also matches.
            ce_reduced = out_tp.ce_loss.clone()
            dist.all_reduce(ce_reduced)
            ce_reduced.div_(world_size)
            torch.testing.assert_close(ce_reduced, out_ref.ce_loss)
            z_reduced = out_tp.z_loss.clone()
            dist.all_reduce(z_reduced)
            z_reduced.div_(world_size)
            torch.testing.assert_close(z_reduced, out_ref.z_loss)

        # Check input gradients on every rank (especially an all-ignored shard).
        x_grad_ref_local = get_local_tensor(
            distribute_tensor(x_ref.grad, device_mesh=tp_mesh, placements=(Shard(1),))
        )
        x_grad_local = get_local_tensor(x_tp.grad)
        assert torch.isfinite(x_grad_local).all(), f"{name}: non-finite x.grad on rank {rank}"
        torch.testing.assert_close(x_grad_local, x_grad_ref_local)

        # Check parameter gradients across TP shards without manual all-reduce compensation.
        for (p_name, p_ref), (_, p_tp) in zip(
            ref_head.named_parameters(), tp_head.named_parameters()
        ):
            assert p_ref.grad is not None and p_tp.grad is not None
            assert isinstance(p_tp.grad, DTensor), f"{name}: expected DTensor grad for {p_name}"
            if use_fused_mock or p_name.startswith("norm."):
                assert p_tp.grad.placements == (
                    Partial(),
                ), f"{name}: unexpected placement {p_tp.grad.placements} for {p_name}"
            else:
                assert p_tp.grad.placements == (
                    Shard(0),
                ), f"{name}: unexpected placement {p_tp.grad.placements} for {p_name}"
            p_grad_full = p_tp.grad.full_tensor()
            assert torch.isfinite(
                p_grad_full
            ).all(), f"{name}: non-finite {p_name}.grad on rank {rank}"
            torch.testing.assert_close(p_grad_full, p_ref.grad)

    def _check_single_proc_default_all_ignored(
        name: str,
        head_cfg,
        *,
        labels: torch.Tensor,
        z_loss_multiplier: Optional[float],
    ):
        # Control case: unparallelized default LMHead behavior on all-ignored batches is unchanged.
        seed_all(456)
        sp_head = head_cfg.build(d_model=d_model, vocab_size=vocab_size, init_device="cpu")
        x_sp = base_x.clone().requires_grad_(True)
        out_sp = sp_head(
            x_sp,
            labels=labels,
            loss_reduction="mean",
            z_loss_multiplier=z_loss_multiplier,
        )
        assert torch.isnan(out_sp.loss), f"{name}: expected NaN single-process loss"
        assert torch.isnan(out_sp.ce_loss), f"{name}: expected NaN single-process ce_loss"
        out_sp.loss.backward()
        if z_loss_multiplier is None:
            assert out_sp.z_loss is None
            assert x_sp.grad is not None and torch.isfinite(x_sp.grad).all()
            torch.testing.assert_close(x_sp.grad, torch.zeros_like(x_sp.grad))
            for p_sp in sp_head.parameters():
                assert p_sp.grad is not None and torch.isfinite(p_sp.grad).all()
                torch.testing.assert_close(p_sp.grad, torch.zeros_like(p_sp.grad))
        else:
            assert out_sp.z_loss is not None and torch.isnan(out_sp.z_loss)
            assert x_sp.grad is not None and torch.isnan(x_sp.grad).all()

    def _check_multi_step_sgd(
        name: str,
        head_cfg,
        *,
        step_cases,
        lr: float = 0.1,
        z_loss_multiplier: Optional[float] = 1e-2,
        use_fused_mock: bool = False,
    ):
        seed_all(789)
        ref_head = head_cfg.build(d_model=d_model, vocab_size=vocab_size, init_device="cpu")
        tp_head = head_cfg.build(d_model=d_model, vocab_size=vocab_size, init_device="cpu")
        tp_head.load_state_dict(ref_head.state_dict())
        tp_head.apply_tp(tp_mesh, input_layouts=(Shard(1), Shard(1)))

        opt_ref = torch.optim.SGD(ref_head.parameters(), lr=lr)
        opt_tp = torch.optim.SGD(tp_head.parameters(), lr=lr)

        for step_idx, (step_x, step_labels, expect_all_ignored) in enumerate(step_cases):
            opt_ref.zero_grad()
            opt_tp.zero_grad()

            x_ref = step_x.clone().requires_grad_(True)
            if use_fused_mock:
                with _patch_liger_kernel():
                    out_ref = ref_head(
                        x_ref,
                        labels=step_labels,
                        loss_reduction="mean",
                        z_loss_multiplier=z_loss_multiplier,
                    )
            else:
                out_ref = ref_head(
                    x_ref,
                    labels=step_labels,
                    loss_reduction="mean",
                    z_loss_multiplier=z_loss_multiplier,
                )
            out_ref.loss.backward()

            x_tp = distribute_tensor(
                step_x.clone().requires_grad_(True), device_mesh=tp_mesh, placements=(Shard(1),)
            )
            labels_tp = distribute_tensor(step_labels, device_mesh=tp_mesh, placements=(Shard(1),))
            if use_fused_mock:
                with _patch_liger_kernel():
                    out_tp = tp_head(
                        x_tp,
                        labels=labels_tp,
                        loss_reduction="mean",
                        z_loss_multiplier=z_loss_multiplier,
                        return_logits=False,
                    )
            else:
                out_tp = tp_head(
                    x_tp,
                    labels=labels_tp,
                    loss_reduction="mean",
                    z_loss_multiplier=z_loss_multiplier,
                    return_logits=False,
                )
            out_tp.loss.backward()

            torch.testing.assert_close(get_local_tensor(out_tp.loss), out_ref.loss)
            if not expect_all_ignored:
                opt_ref.step()
                opt_tp.step()
            else:
                opt_tp.step()
                opt_ref.step()

            for (p_name, p_ref), (_, p_tp) in zip(
                ref_head.named_parameters(), tp_head.named_parameters()
            ):
                assert p_tp.grad is not None
                p_grad_full = (
                    p_tp.grad.full_tensor()
                    if isinstance(p_tp.grad, DTensor)
                    else get_local_tensor(p_tp.grad).clone()
                )
                assert torch.isfinite(
                    p_grad_full
                ).all(), f"{name} step {step_idx}: non-finite {p_name}.grad"
                torch.testing.assert_close(p_grad_full, p_ref.grad)

                if isinstance(p_tp, DTensor):
                    p_full = p_tp.full_tensor()
                    if p_tp.placements == (Replicate(),):
                        p_local = get_local_tensor(p_tp)
                        gathered = [torch.empty_like(p_local) for _ in range(world_size)]
                        dist.all_gather(gathered, p_local)
                        torch.testing.assert_close(
                            gathered[0], gathered[1]
                        ), f"{name} step {step_idx}: {p_name} diverged across TP ranks"
                else:
                    p_full = get_local_tensor(p_tp)
                torch.testing.assert_close(
                    p_full, p_ref
                ), f"{name} step {step_idx}: {p_name} diverged from reference"

    failures = []

    def _run_and_record(name: str, fn, *args, **kwargs):
        try:
            fn(name, *args, **kwargs)
        except AssertionError as exc:
            failures.append(f"[rank {rank}] {name}: {exc}")

    default_head = LMHeadConfig(layer_norm=LayerNormConfig(bias=False), bias=True)
    no_norm_head = LMHeadConfig(layer_norm=None, bias=False)
    fused_head = LMHeadConfig(
        layer_norm=LayerNormConfig(bias=False),
        bias=False,
        loss_implementation=LMLossImplementation.fused_linear,
    )
    fused_bias_head = LMHeadConfig(
        layer_norm=LayerNormConfig(bias=False),
        bias=True,
        loss_implementation=LMLossImplementation.fused_linear,
    )
    fused_no_norm_head = LMHeadConfig(
        layer_norm=None,
        bias=False,
        loss_implementation=LMLossImplementation.fused_linear,
    )

    # 1. Uneven valid token counts without z-loss.
    labels_uneven = base_labels.clone()
    labels_uneven[0, :2] = -100
    labels_uneven[1, 0] = -100
    _run_and_record(
        "mean_uneven_no_z",
        _check_case,
        default_head,
        labels=labels_uneven,
        loss_reduction="mean",
        z_loss_multiplier=None,
    )

    # 2. Uneven valid token counts with z-loss and custom ignore_index.
    labels_custom_ign = base_labels.clone()
    labels_custom_ign[0, :2] = -1
    _run_and_record(
        "mean_uneven_with_z",
        _check_case,
        default_head,
        labels=labels_custom_ign,
        loss_reduction="mean",
        z_loss_multiplier=1e-2,
        ignore_index=-1,
    )

    # 3. Fully ignored TP shards (rank 0 ignored with/without z-loss, and rank 1 ignored).
    labels_rank0_ignored = base_labels.clone()
    labels_rank0_ignored[:, : S // 2] = -100
    labels_rank1_ignored = base_labels.clone()
    labels_rank1_ignored[:, S // 2 :] = -100
    for case_name, case_labels, case_z in [
        ("mean_all_ignored_shard_rank0_with_z", labels_rank0_ignored, 1e-2),
        ("mean_all_ignored_shard_rank0_no_z", labels_rank0_ignored, None),
        ("mean_all_ignored_shard_rank1_with_z", labels_rank1_ignored, 1e-2),
    ]:
        _run_and_record(
            case_name,
            _check_case,
            default_head,
            labels=case_labels,
            loss_reduction="mean",
            z_loss_multiplier=case_z,
        )

    # 4. All valid tokens + float loss_div_factor (checks ce_loss/z_loss scaling).
    _run_and_record(
        "mean_all_valid_div_float",
        _check_case,
        default_head,
        labels=base_labels,
        loss_reduction="mean",
        z_loss_multiplier=1e-2,
        loss_div_factor=4.5,
    )

    # 5. Uneven valid tokens + plain tensor and DTensor loss_div_factor.
    _run_and_record(
        "mean_uneven_div_tensor",
        _check_case,
        default_head,
        labels=labels_uneven,
        loss_reduction="mean",
        z_loss_multiplier=1e-2,
        loss_div_factor=torch.tensor(4.5),
    )
    _run_and_record(
        "mean_uneven_div_dtensor",
        _check_case,
        default_head,
        labels=labels_uneven,
        loss_reduction="mean",
        z_loss_multiplier=1e-2,
        loss_div_factor=torch.tensor(4.5),
        div_is_dtensor=True,
    )

    # 6. No norm, no bias, uneven valid tokens.
    _run_and_record(
        "mean_no_norm_no_bias",
        _check_case,
        no_norm_head,
        labels=labels_uneven,
        loss_reduction="mean",
        z_loss_multiplier=1e-2,
    )

    # 7. Existing sum reduction behavior is preserved (default and fused_linear).
    labels_sum = base_labels.clone()
    labels_sum[0, 1] = -100
    _run_and_record(
        "sum_regression_default",
        _check_case,
        default_head,
        labels=labels_sum,
        loss_reduction="sum",
        z_loss_multiplier=1e-2,
        loss_div_factor=torch.tensor(4.5),
    )
    _run_and_record(
        "sum_regression_fused",
        _check_case,
        fused_head,
        labels=labels_sum,
        loss_reduction="sum",
        z_loss_multiplier=1e-2,
        loss_div_factor=torch.tensor(4.5),
        use_fused_mock=True,
    )

    # 8. Fused linear loss path at the Liger 0.6.4 kernel boundary: uneven, bias=True,
    #    single-shard ignored, fully ignored batches, and explicit z_loss_multiplier=0.0.
    labels_all_ignored = torch.full_like(base_labels, -100)
    for case_name, case_head, case_labels, case_z, case_div, all_ign in [
        ("mean_fused_uneven_with_z", fused_head, labels_uneven, 1e-2, None, False),
        ("mean_fused_uneven_no_z", fused_head, labels_uneven, None, None, False),
        ("mean_fused_zero_z", fused_head, labels_uneven, 0.0, None, False),
        ("mean_fused_bias_rank0_ignored", fused_bias_head, labels_rank0_ignored, 1e-2, None, False),
        ("mean_fused_rank0_ignored_with_z", fused_head, labels_rank0_ignored, 1e-2, None, False),
        ("mean_fused_rank0_ignored_no_z", fused_head, labels_rank0_ignored, None, None, False),
        ("mean_fused_rank1_ignored_with_z", fused_head, labels_rank1_ignored, 1e-2, None, False),
        (
            "mean_fused_no_norm_rank0_ignored",
            fused_no_norm_head,
            labels_rank0_ignored,
            1e-2,
            None,
            False,
        ),
        ("mean_fused_all_ignored_no_z", fused_head, labels_all_ignored, None, None, True),
        ("mean_fused_all_ignored_with_z", fused_head, labels_all_ignored, 1e-2, None, True),
        ("mean_fused_all_ignored_with_z_div", fused_head, labels_all_ignored, 1e-2, 4.5, True),
    ]:
        _run_and_record(
            case_name,
            _check_case,
            case_head,
            labels=case_labels,
            loss_reduction="mean",
            z_loss_multiplier=case_z,
            loss_div_factor=case_div,
            use_fused_mock=True,
            expect_all_ignored=all_ign,
        )

    # 9. Single-process default control cases: all-ignored batch behavior is unchanged.
    _run_and_record(
        "single_proc_default_all_ignored_no_z",
        _check_single_proc_default_all_ignored,
        default_head,
        labels=labels_all_ignored,
        z_loss_multiplier=None,
    )
    _run_and_record(
        "single_proc_default_all_ignored_with_z",
        _check_single_proc_default_all_ignored,
        default_head,
        labels=labels_all_ignored,
        z_loss_multiplier=1e-2,
    )

    # 10. Multi-step SGD parameter update parity (rank-0 all-ignored -> rank-1 all-ignored -> uneven)
    #     for default, fused_linear (bias=False), fused_linear (bias=True), and full-batch ignore.
    seed_all(321)
    multi_steps = [
        (torch.randn(B, S, d_model), labels_rank0_ignored, False),
        (torch.randn(B, S, d_model), labels_rank1_ignored, False),
        (torch.randn(B, S, d_model), labels_uneven, False),
    ]
    _run_and_record(
        "multi_step_sgd_default",
        _check_multi_step_sgd,
        default_head,
        step_cases=multi_steps,
        lr=0.1,
        z_loss_multiplier=1e-2,
        use_fused_mock=False,
    )
    _run_and_record(
        "multi_step_sgd_fused",
        _check_multi_step_sgd,
        fused_head,
        step_cases=multi_steps,
        lr=0.1,
        z_loss_multiplier=1e-2,
        use_fused_mock=True,
    )
    _run_and_record(
        "multi_step_sgd_fused_bias",
        _check_multi_step_sgd,
        fused_bias_head,
        step_cases=multi_steps,
        lr=0.1,
        z_loss_multiplier=1e-2,
        use_fused_mock=True,
    )
    _run_and_record(
        "multi_step_sgd_fused_all_ignored",
        _check_multi_step_sgd,
        fused_head,
        step_cases=[
            (torch.randn(B, S, d_model), labels_rank0_ignored, False),
            (torch.randn(B, S, d_model), labels_all_ignored, True),
            (torch.randn(B, S, d_model), labels_rank1_ignored, False),
        ],
        lr=0.1,
        z_loss_multiplier=1e-2,
        use_fused_mock=True,
    )

    assert not failures, "TP loss reduction mismatches:\n" + "\n".join(failures)


def test_lm_head_tp_mean_reduction():
    run_distributed_test(
        _run_lm_head_tp_mean_cases,
        world_size=2,
        backend="gloo",
        start_method="spawn",
    )
