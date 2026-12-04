import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.utils.checkpoint import checkpoint, noop_context_fn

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
from olmo_core.nn.moe.v2.routed_experts import RoutedExpertsConfig
from olmo_core.nn.moe.v2.router import MoERouterConfigV2
from olmo_core.nn.transformer import (
    OLMoDDPModelConfig,
    TransformerBlockType,
    TransformerType,
)
from olmo_core.testing import (
    requires_grouped_gemm,
    requires_multi_gpu,
    run_distributed_test,
)


def _build_ep_mesh() -> DeviceMesh:
    world_size = dist.get_world_size()
    mesh = torch.arange(world_size, dtype=torch.int).view(1, world_size)
    return DeviceMesh(device_type="cuda", mesh=mesh, mesh_dim_names=("ep_dp", "ep_mp"))


def _build_block() -> OLMoDDPTransformerBlock:
    layer_norm = LayerNormConfig(name=LayerNormType.rms, eps=1e-6, bias=False, dtype=DType.float32)
    return OLMoDDPTransformerBlock(
        d_model=512,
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
            d_model=512,
            num_experts=8,
            top_k=2,
            gating_function=MoERouterGatingFunction.softmax,
            uniform_expert_assignment=False,
            lb_loss_weight=None,
            z_loss_weight=None,
            dtype=DType.float32,
        ),
        shared_experts_router=None,
        shared_experts=None,
        routed_experts=RoutedExpertsConfig(
            d_model=512, hidden_size=1024, num_experts=8, bias=False, dtype=DType.float32
        ),
        feed_forward_norm=layer_norm,
        # Synchronous (count-synchronized) EP: path=sync_1d. The sync path is dropless,
        # so it should match the no-EP reference exactly (no capacity / no symmetric memory).
        ep=ExpertParallelConfig(path=ExpertParallelPath.sync_1d),
        init_device="cuda",
    )


def _init_block_params(block: OLMoDDPTransformerBlock):
    torch.manual_seed(1234)
    with torch.no_grad():
        for p in block.parameters():
            if p.is_floating_point():
                p.normal_(mean=0.0, std=0.02)


def _install_deterministic_topk_router(block: OLMoDDPTransformerBlock):
    def _make(router):
        def _forward(local_x, scores_only, loss_div_factor=None):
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
            top_k, num_experts = router.top_k, router.num_experts
            token_ids = torch.arange(B * S, device=local_x.device, dtype=torch.long).unsqueeze(1)
            route_offsets = torch.arange(top_k, device=local_x.device, dtype=torch.long).unsqueeze(
                0
            )
            expert_indices = ((token_ids + route_offsets + dist.get_rank() * 3) % num_experts).view(
                B, S, top_k
            )
            weights = torch.arange(1, top_k + 1, device=local_x.device, dtype=local_x.dtype)
            weights = weights / weights.sum().clamp_min(1e-6)
            expert_weights = weights.view(1, 1, top_k).expand(B, S, top_k).contiguous()
            batch_size_per_expert = torch.bincount(
                expert_indices.reshape(-1), minlength=num_experts
            ).to(dtype=torch.long)
            return expert_weights, expert_indices, batch_size_per_expert, None

        return _forward

    assert block.routed_experts_router is not None
    block.routed_experts_router.forward = _make(block.routed_experts_router)  # type: ignore[method-assign]


def _copy_no_ep_weights_to_ep_shard(no_ep_block, ep_block):
    no_ep_params = dict(no_ep_block.named_parameters())
    local_experts = ep_block.routed_experts.num_local_experts
    start = ep_block.routed_experts.ep_rank * local_experts
    end = start + local_experts
    with torch.no_grad():
        for name, param in ep_block.named_parameters():
            if name == "routed_experts.w_up_gate":
                param.copy_(no_ep_block.routed_experts.w_up_gate[start:end])
            elif name == "routed_experts.w_down":
                param.copy_(no_ep_block.routed_experts.w_down[start:end])
            else:
                param.copy_(no_ep_params[name])


def _assert_expert_grad_matches_no_ep_global_sum(no_ep_block, ep_block, *, atol, rtol):
    local_experts = ep_block.routed_experts.num_local_experts
    start = ep_block.routed_experts.ep_rank * local_experts
    end = start + local_experts
    for name in ("w_up_gate", "w_down"):
        no_ep_grad = getattr(no_ep_block.routed_experts, name).grad
        ep_grad = getattr(ep_block.routed_experts, name).grad
        assert no_ep_grad is not None and ep_grad is not None
        no_ep_grad_global = no_ep_grad.detach().clone()
        dist.all_reduce(no_ep_grad_global, op=dist.ReduceOp.SUM)
        torch.testing.assert_close(ep_grad, no_ep_grad_global[start:end], atol=atol, rtol=rtol)


def _run_sync_ep_matches_no_ep():
    ep_mesh = _build_ep_mesh()
    no_ep_block = _build_block()
    ep_block = _build_block()
    # apply_ep with path=sync_1d selects the synchronous all-to-all path
    # (combined_forward_ep_1d). The no-EP block never calls apply_ep, so it runs
    # combined_forward_no_ep as the reference.
    ep_block.apply_ep(ep_mesh)

    _init_block_params(no_ep_block)
    _copy_no_ep_weights_to_ep_shard(no_ep_block, ep_block)
    _install_deterministic_topk_router(no_ep_block)
    _install_deterministic_topk_router(ep_block)
    no_ep_block.train()
    ep_block.train()

    x = torch.randn(
        1, 8, no_ep_block.d_model, device="cuda", dtype=torch.float32, requires_grad=True
    )
    x_ep = x.detach().clone().requires_grad_(True)

    y_no_ep = no_ep_block(x)
    y_ep = ep_block(x_ep)
    torch.testing.assert_close(y_ep, y_no_ep, atol=5e-4, rtol=5e-4)

    (y_no_ep.square().mean() + 0.1 * y_no_ep.sum()).backward()
    (y_ep.square().mean() + 0.1 * y_ep.sum()).backward()
    torch.testing.assert_close(x_ep.grad, x.grad, atol=5e-4, rtol=5e-4)
    _assert_expert_grad_matches_no_ep_global_sum(no_ep_block, ep_block, atol=1e-3, rtol=1e-3)


@requires_multi_gpu
def test_v2_sync_ep_matches_no_ep():
    run_distributed_test(
        _run_sync_ep_matches_no_ep,
        backend="nccl",
        start_method="spawn",
    )


def _run_sync_ep_compiled_recompute_global_lb_and_token_mask():
    """Verify compiled per-block recompute on sync_1d EP with global LB, z-loss, and token_mask."""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    ep_mesh = _build_ep_mesh()
    dp_mesh = DeviceMesh("cuda", torch.arange(world_size, dtype=torch.int), mesh_dim_names=("dp",))

    def _build_sync_ep_model(*, compiled: bool):
        dtype = DType.float32
        layer_norm = LayerNormConfig(name=LayerNormType.rms, eps=1e-6, bias=False, dtype=dtype)
        config = OLMoDDPModelConfig(
            init_seed=0,
            d_model=128,
            recompute_each_block=True,
            vocab_size=128,
            n_layers=2,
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
                    d_model=128, hidden_size=256, num_experts=4, bias=False, dtype=dtype
                ),
                routed_experts_router=MoERouterConfigV2(
                    d_model=128,
                    num_experts=4,
                    top_k=2,
                    dtype=dtype,
                    global_load_balancing=True,
                    lb_loss_weight=0.1,
                    z_loss_weight=0.01,
                ),
                shared_experts=None,
                layer_norm=layer_norm,
                ep=ExpertParallelConfig(path=ExpertParallelPath.sync_1d),
            ),
            lm_head=LMHeadConfig(layer_norm=layer_norm, bias=False, dtype=dtype),
        )
        torch.manual_seed(0)
        model = config.build(init_device="cuda")
        model.apply_ep(dp_mesh, ep_mesh)
        model.init_weights(device=torch.device("cuda"), world_mesh={"moe": ep_mesh})
        with torch.no_grad():
            for idx, block in enumerate(model.routed_blocks()):
                assert block.routed_experts_router is not None
                gen = torch.Generator(device="cuda").manual_seed(42 + idx)
                block.routed_experts_router.weight.normal_(0.0, 0.2, generator=gen)
        model.to(torch.bfloat16)
        for block in model.routed_blocks():
            assert block.routed_experts_router is not None
            block.routed_experts_router.set_load_balancing_process_group(dist.group.WORLD)
        if compiled:
            model.apply_compile()
        model.train()
        return model

    # 1. Full model with recompute_each_block=True and global LB + z-loss.
    def run_model(compiled: bool):
        torch._dynamo.reset()
        model = _build_sync_ep_model(compiled=compiled)
        grads = []
        previous = torch._dynamo.config.error_on_recompile
        try:
            for step in range(3):
                torch.manual_seed(200 + 10 * rank + step)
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
                if compiled and step == 0:
                    torch._dynamo.config.error_on_recompile = True
        finally:
            torch._dynamo.config.error_on_recompile = previous
        metrics = []
        for block in model.routed_blocks():
            router = block.routed_experts_router
            assert router is not None
            assert not router._recompute_reused_counts
            assert router._forward_global_counts is None
            assert router._pending_global_counts is None
            assert int(router.batch_size_per_expert.sum().item()) == 3 * 32 * 2
            metrics.append(
                (
                    router.load_balancing_loss.clone(),
                    router.z_loss.clone(),
                    router.global_batch_size_per_expert.clone(),
                )
            )
        return grads, metrics

    eager_grads, eager_metrics = run_model(False)
    compiled_grads, compiled_metrics = run_model(True)
    for step_grads_c, step_grads_e in zip(compiled_grads, eager_grads):
        for gc, ge in zip(step_grads_c, step_grads_e):
            torch.testing.assert_close(gc, ge, rtol=2e-2, atol=2e-2)
    for mc, me in zip(compiled_metrics, eager_metrics):
        for tc, te in zip(mc, me):
            torch.testing.assert_close(tc, te, rtol=2e-2, atol=2e-2)

    # 2. Checkpointed compiled block with router_token_mask (regresses both the 5-tensor
    # recompute metadata reorder and the accumulate_metrics valid_tokens 38-vs-37 mismatch).
    def run_masked_block(compiled: bool):
        torch._dynamo.reset()
        model = _build_sync_ep_model(compiled=compiled)
        block = next(iter(model.routed_blocks()))
        router = block.routed_experts_router
        assert router is not None
        grads = []
        previous = torch._dynamo.config.error_on_recompile
        try:
            for step in range(4):
                torch.manual_seed(400 + 10 * rank + step)
                h = torch.randn(1, 32, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                token_mask = torch.ones((1, 32), dtype=torch.bool, device="cuda")
                token_mask[:, -4:] = False
                y = checkpoint(
                    lambda x, mask: block(x, loss_div_factor=28.0, router_token_mask=mask),
                    h,
                    token_mask,
                    use_reentrant=False,
                    context_fn=noop_context_fn,
                )
                block.zero_grad(set_to_none=True)
                y.float().square().mean().backward()
                assert router.weight.grad is not None
                grads.append(router.weight.grad.detach().float().clone())
                # Step 1 lets Dynamo promote EP all2all's variable recv count to dynamic;
                # steps 2-3 must not recompile.
                if compiled and step == 1:
                    torch._dynamo.config.error_on_recompile = True
        finally:
            torch._dynamo.config.error_on_recompile = previous
        assert not router._recompute_reused_counts
        assert router._forward_global_counts is None
        assert router._pending_global_counts is None
        assert int(router.batch_size_per_expert.sum().item()) == 4 * 28 * 2
        return grads

    torch.testing.assert_close(
        run_masked_block(True), run_masked_block(False), rtol=2e-2, atol=2e-2
    )


@requires_multi_gpu
@requires_grouped_gemm
def test_v2_sync_ep_compiled_recompute_global_lb_and_token_mask():
    run_distributed_test(
        _run_sync_ep_compiled_recompute_global_lb_and_token_mask,
        world_size=2,
        backend="nccl",
        start_method="spawn",
    )
