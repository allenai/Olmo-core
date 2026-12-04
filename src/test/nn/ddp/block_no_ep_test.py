from typing import Optional

import pytest
import torch
import torch.distributed as dist

from olmo_core.config import DType
from olmo_core.nn.attention import AttentionBackendName, AttentionConfig, AttentionType
from olmo_core.nn.ddp.block import (
    OLMoDDPTransformerBlock,
    OLMoDDPTransformerBlockConfig,
)
from olmo_core.nn.layer_norm import LayerNormConfig, LayerNormType
from olmo_core.nn.lm_head import LMHeadConfig
from olmo_core.nn.moe import MoERouterGatingFunction
from olmo_core.nn.moe.v2.ep_config import ExpertParallelConfig, ExpertParallelPath
from olmo_core.nn.moe.v2.fp8 import MoERowwiseFP8Config
from olmo_core.nn.moe.v2.routed_experts import RoutedExpertsConfig
from olmo_core.nn.moe.v2.router import MoERouterConfigV2
from olmo_core.nn.transformer import (
    OLMoDDPModelConfig,
    TransformerBlockType,
    TransformerType,
)
from olmo_core.testing import (
    requires_gpu,
    requires_grouped_gemm,
    requires_multi_gpu,
    run_distributed_test,
)
from olmo_core.testing.utils import requires_compute_capability


def test_v2_no_ep_module_names_importable():
    """The no-EP core ships ``no_ep`` / ``checkpointing``; the EP families land later."""
    from olmo_core.nn.moe.v2 import checkpointing, no_ep

    assert hasattr(no_ep, "combined_forward_no_ep")
    assert hasattr(checkpointing, "checkpoint_recompute_context_fn")


def _build_block(
    *,
    d_model: int = 512,
    hidden_size: int = 1024,
    num_experts: int = 4,
    top_k: int = 1,
    uniform_expert_assignment: bool = True,
    rowwise_fp8: Optional[MoERowwiseFP8Config] = None,
    routed_rowwise_fp8: Optional[MoERowwiseFP8Config] = None,
    init_device: str = "cuda",
) -> OLMoDDPTransformerBlock:
    layer_norm = LayerNormConfig(
        name=LayerNormType.rms,
        eps=1e-6,
        bias=False,
        dtype=DType.float32,
    )
    return OLMoDDPTransformerBlock(
        d_model=d_model,
        block_idx=0,
        n_layers=1,
        sequence_mixer=AttentionConfig(
            name=AttentionType.default,
            n_heads=2,
            n_kv_heads=2,
            bias=False,
            backend=AttentionBackendName.torch,
            dtype=DType.float32,
        ),
        attention_norm=layer_norm,
        routed_experts_router=MoERouterConfigV2(
            d_model=d_model,
            num_experts=num_experts,
            top_k=top_k,
            gating_function=MoERouterGatingFunction.softmax,
            uniform_expert_assignment=uniform_expert_assignment,
            lb_loss_weight=None,
            z_loss_weight=None,
            dtype=DType.float32,
        ),
        shared_experts_router=None,
        shared_experts=None,
        routed_experts=RoutedExpertsConfig(
            d_model=d_model,
            hidden_size=hidden_size,
            num_experts=num_experts,
            bias=False,
            dtype=DType.float32,
            rowwise_fp8=routed_rowwise_fp8,
        ),
        feed_forward_norm=layer_norm,
        ep=ExpertParallelConfig(path=ExpertParallelPath.sync_1d, major_align=1),
        rowwise_fp8=rowwise_fp8,
        init_device=init_device,
    )


def _init_block_params(block: OLMoDDPTransformerBlock):
    torch.manual_seed(1234)
    with torch.no_grad():
        for p in block.parameters():
            if p.is_floating_point():
                p.normal_(mean=0.0, std=0.02)


def _install_forced_router(block: OLMoDDPTransformerBlock):
    """Force all tokens to expert 0 so the forward is deterministic and doesn't depend on routing."""

    def _make_forced_forward(router):
        def _forced_forward(local_x, scores_only, loss_div_factor=None):
            del loss_div_factor
            B, S, _ = local_x.shape
            if scores_only:
                return (
                    torch.ones(
                        B, S, router.num_experts, device=local_x.device, dtype=local_x.dtype
                    ),
                    None,
                    None,
                    None,
                )

            expert_weights = torch.ones(
                B, S, router.top_k, device=local_x.device, dtype=local_x.dtype
            )
            expert_indices = torch.zeros(
                B, S, router.top_k, device=local_x.device, dtype=torch.long
            )
            batch_size_per_expert = torch.zeros(
                router.num_experts, device=local_x.device, dtype=torch.long
            )
            batch_size_per_expert[0] = B * S * router.top_k
            return expert_weights, expert_indices, batch_size_per_expert, None

        return _forced_forward

    assert block.routed_experts_router is not None
    block.routed_experts_router.forward = _make_forced_forward(block.routed_experts_router)  # type: ignore[method-assign]
    if block.shared_experts_router is not None:
        block.shared_experts_router.forward = _make_forced_forward(block.shared_experts_router)  # type: ignore[method-assign]


@requires_gpu
@requires_grouped_gemm
def test_v2_no_ep_forward_backward_smoke():
    block = _build_block(init_device="cuda")
    _init_block_params(block)
    _install_forced_router(block)
    block.train()

    x = torch.randn(1, 8, block.d_model, device="cuda", dtype=torch.float32, requires_grad=True)
    y = block(x)

    assert y.shape == x.shape
    assert torch.isfinite(y).all()

    y.square().mean().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    for p in block.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


@requires_gpu
@requires_compute_capability(min_cc=10)
@pytest.mark.parametrize(
    ("rowwise_fp8", "routed_rowwise_fp8"),
    [
        (MoERowwiseFP8Config(), None),
        (None, MoERowwiseFP8Config()),
    ],
    ids=("inherited-block-config", "direct-routed-config"),
)
def test_v2_no_ep_rowwise_fp8_forward_backward_smoke(
    rowwise_fp8: Optional[MoERowwiseFP8Config],
    routed_rowwise_fp8: Optional[MoERowwiseFP8Config],
):
    block = _build_block(
        d_model=128,
        hidden_size=256,
        num_experts=4,
        top_k=1,
        rowwise_fp8=rowwise_fp8,
        routed_rowwise_fp8=routed_rowwise_fp8,
        init_device="cuda",
    )
    _init_block_params(block)
    _install_forced_router(block)
    block.train()

    # The training optimizer normally refreshes these stores before every
    # forward. Do it explicitly for this direct block-level smoke test.
    block.refresh_rowwise_fp8_cache()
    x = torch.randn(1, 8, block.d_model, device="cuda", dtype=torch.float32, requires_grad=True)
    y = block(x)

    assert y.shape == x.shape
    assert torch.isfinite(y).all()

    y.square().mean().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert block.routed_experts is not None
    assert block.routed_experts._rowwise_fp8_up_gate_weight.grad_bf16 is not None
    assert block.routed_experts._rowwise_fp8_down_weight.grad_bf16 is not None


@requires_gpu
@requires_grouped_gemm
@requires_compute_capability(min_cc=10)
def test_v2_no_ep_routed_rowwise_fp8_explicit_disable_overrides_block_config():
    block = _build_block(
        d_model=128,
        hidden_size=256,
        num_experts=4,
        top_k=1,
        rowwise_fp8=MoERowwiseFP8Config(),
        routed_rowwise_fp8=MoERowwiseFP8Config(enabled=False),
        init_device="cuda",
    )
    _init_block_params(block)
    _install_forced_router(block)
    block.train()

    block.refresh_rowwise_fp8_cache()
    x = torch.randn(1, 8, block.d_model, device="cuda", dtype=torch.float32, requires_grad=True)
    y = block(x)

    assert y.shape == x.shape
    assert torch.isfinite(y).all()

    y.square().mean().backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert block.routed_experts is not None
    assert block.routed_experts.w_up_gate.grad is not None
    assert block.routed_experts.w_down.grad is not None
    assert block.routed_experts._rowwise_fp8_up_gate_weight.grad_bf16 is None
    assert block.routed_experts._rowwise_fp8_down_weight.grad_bf16 is None


@requires_gpu
@requires_grouped_gemm
def test_v2_no_ep_apply_compile_forward_smoke():
    block = _build_block(
        d_model=128,
        hidden_size=256,
        num_experts=4,
        top_k=1,
        init_device="cuda",
    )
    _init_block_params(block)
    block.to(dtype=torch.bfloat16)
    _install_forced_router(block)
    block.train()
    block.apply_compile()

    x = torch.randn(1, 4, block.d_model, device="cuda", dtype=torch.bfloat16)
    y = block(x)

    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def _build_model_config(*, d_model: int = 128, n_layers: int = 2) -> OLMoDDPModelConfig:
    dtype = DType.float32
    layer_norm = LayerNormConfig(name=LayerNormType.rms, eps=1e-6, bias=False, dtype=dtype)
    return OLMoDDPModelConfig(
        init_seed=0,
        d_model=d_model,
        recompute_each_block=False,
        vocab_size=128,
        n_layers=n_layers,
        name=TransformerType.moe_fused_v2,
        block=OLMoDDPTransformerBlockConfig(
            name=TransformerBlockType.moe_fused_v2,
            attention=AttentionConfig(
                name=AttentionType.default,
                n_heads=4,
                bias=False,
                backend=AttentionBackendName.torch,
                dtype=dtype,
            ),
            routed_experts=RoutedExpertsConfig(
                d_model=d_model, hidden_size=256, num_experts=4, bias=False, dtype=dtype
            ),
            routed_experts_router=MoERouterConfigV2(
                d_model=d_model, num_experts=4, top_k=2, dtype=dtype
            ),
            shared_experts=None,
            layer_norm=layer_norm,
        ),
        lm_head=LMHeadConfig(layer_norm=layer_norm, bias=False, dtype=dtype),
    )


@requires_gpu
@requires_grouped_gemm
def test_v2_transformer_config_builds_and_initializes():
    """End-to-end check of the transformer integration: config dispatch + ``init_moe_v2``."""
    config = _build_model_config()
    model = config.build(init_device="cuda")
    assert type(model).__name__ == "OLMoDDPModel"

    model.init_weights(device=torch.device("cuda"))
    for p in model.parameters():
        assert torch.isfinite(p).all()


def _run_compiled_recompute_reuses_forward_counts():
    """Verify compiled per-block recompute reuses reduced global counts without recompiling."""

    def run(reuse: bool, *, orphaned_forward: bool = False):
        torch.manual_seed(0)
        config = _build_model_config(n_layers=2)
        config.recompute_each_block = True
        config.block.routed_experts_router.global_load_balancing = True
        config.block.routed_experts_router.lb_loss_weight = 0.1
        config.block.routed_experts_router.z_loss_weight = 0.01
        model = config.build(init_device="cuda")
        model.init_weights(device=torch.device("cuda"))
        model.to(torch.bfloat16)
        for block in model.routed_blocks():
            router = block.routed_experts_router
            router.set_load_balancing_process_group(dist.group.WORLD)
            router._cache_global_counts_for_recompute = reuse
        model.apply_compile()
        model.train()
        grads = []
        previous = torch._dynamo.config.error_on_recompile
        try:
            if orphaned_forward:
                torch.manual_seed(999 + dist.get_rank())
                orphan_ids = torch.randint(0, 128, (1, 32), device="cuda")
                orphan_labels = torch.roll(orphan_ids, -1, dims=1)
                _ = model(orphan_ids, labels=orphan_labels, loss_div_factor=32.0)
                for block in model.routed_blocks():
                    block.routed_experts_router.reset_metrics()
            for step in range(3):
                # Distinct routing per step catches stale-count reuse.
                torch.manual_seed(100 + 10 * dist.get_rank() + step)
                input_ids = torch.randint(0, 128, (1, 32), device="cuda")
                labels = torch.roll(input_ids, -1, dims=1)
                out = model(input_ids, labels=labels, loss_div_factor=32.0)
                model.zero_grad(set_to_none=True)
                out.loss.backward()
                grads.append(
                    [
                        block.routed_experts_router.weight.grad.detach().float().clone()
                        for block in model.routed_blocks()
                    ]
                )
                if step == 0:
                    torch._dynamo.config.error_on_recompile = True
        finally:
            torch._dynamo.config.error_on_recompile = previous
        for block in model.routed_blocks():
            router = block.routed_experts_router
            assert router._recompute_reused_counts == reuse
            assert router._forward_global_counts is None
            assert int(router.batch_size_per_expert.sum().item()) == 3 * 32 * 2
            torch.testing.assert_close(
                router.recompute_count_mismatches, torch.zeros((), device="cuda")
            )
            assert router._pending_global_counts is None
        return grads

    reused_grads = run(True)
    torch.testing.assert_close(reused_grads, run(False))
    torch.testing.assert_close(run(True, orphaned_forward=True), reused_grads)


@requires_multi_gpu
@requires_grouped_gemm
def test_v2_no_ep_compiled_recompute_reuses_forward_counts():
    run_distributed_test(
        _run_compiled_recompute_reuses_forward_counts,
        world_size=2,
        backend="nccl",
        start_method="spawn",
    )
