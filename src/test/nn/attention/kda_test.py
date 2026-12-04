import pytest
import torch

from olmo_core.nn.attention import KimiDeltaAttentionConfig
from olmo_core.testing import requires_gpu
from olmo_core.testing.utils import requires_fla

# The kernel-fun kernels carry two independent CTA floors and quietly hand the work back to
# FLA below either one: the chain needs B * HV * (V // 64) >= 256, and the MMA intra
# backward needs B * (T / 64) * HV >= 1024 of its own. Every experimental-kernel arm below is sized to
# clear both — B=4, T=1024, HV=16, V=256 gives exactly 256 and 1024 — because a test run
# under a floor measures FLA against FLA and reports it as a pass.
_EXP_B, _EXP_T, _EXP_HEADS, _EXP_DMODEL = 4, 1024, 16, 256


def _skip_unless_experimental_kernels() -> None:
    """Skip unless these kernels would actually engage on this box.

    Asks the kernels' own predicate rather than re-deriving it here: it owns the arch gate
    (sm100 exactly — sm_120 is consumer Blackwell with no tcgen05), the DSL probe and the
    shape floors, and a copy of that logic here would drift from the one that decides.
    """
    import torch

    pytest.importorskip("kernel_fun", reason="requires the kernel-fun package")
    from kernel_fun.kda import is_supported

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    kw = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.empty(_EXP_B, _EXP_T, _EXP_HEADS, 128, **kw)
    v = torch.empty(_EXP_B, _EXP_T, _EXP_HEADS, 256, **kw)
    ok, reason = is_supported(q, v, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True)
    if not ok:
        pytest.skip(f"the experimental KDA kernels decline this box: {reason}")


def _set_use_experimental_kernels(module, use_experimental: bool) -> None:
    """Flip the one experimental-kernels flag on a built layer, convolutions included.

    ``use_experimental_kernels`` is a single switch over both kernel families, so a test that flips
    it after ``build()`` has to reach the three ``CausalConv1d`` children too — otherwise
    the arm labelled "experimental" would still be running FLA's short conv.
    """
    module.use_experimental_kernels = use_experimental
    for conv in (module.q_conv1d, module.k_conv1d, module.v_conv1d):
        conv.use_experimental_kernels = use_experimental


def _init_real_weights(module, d_model: int, seed: int = 777) -> None:
    """Apply the real init: exp(A_log) in [1, 16] gives per-step decays of ~16 log2
    units per channel — the strong-decay regime where unbounded exp2 factorizations
    in the kernels overflow. config.build() alone leaves A_log as torch.empty garbage
    (typically tiny, i.e. weak decay), which masks that whole failure class."""
    from olmo_core.nn.transformer.init import InitMethod

    generator = torch.Generator(device=module.A_log.device).manual_seed(seed)
    with torch.no_grad():
        module.init_weights(
            init_method=InitMethod.normal,
            d_model=d_model,
            block_idx=0,
            num_blocks=12,
            generator=generator,
        )


@requires_fla
@pytest.mark.parametrize(
    "config",
    [
        pytest.param(KimiDeltaAttentionConfig(n_heads=8), id="default"),
        pytest.param(KimiDeltaAttentionConfig(n_heads=8, head_dim=32), id="head_dim=32"),
        pytest.param(KimiDeltaAttentionConfig(n_heads=8, conv_size=8), id="conv_size=8"),
    ],
)
def test_kimi_delta_attention_config_num_params(config: KimiDeltaAttentionConfig):
    d_model = 512
    module = config.build(d_model, layer_idx=0, n_layers=12, init_device="meta")
    assert config.num_params(d_model) == sum(p.numel() for p in module.parameters())


@requires_fla
@requires_gpu
def test_kimi_delta_attention_fwd_bwd():
    device = "cuda"
    dtype = torch.bfloat16
    d_model, seq_len, batch_size = 256, 64, 2
    config = KimiDeltaAttentionConfig(n_heads=2, head_dim=128)
    module = config.build(d_model, layer_idx=0, n_layers=12, init_device=device)
    x = torch.randn(batch_size, seq_len, d_model, device=device, dtype=dtype, requires_grad=True)
    cu_doc_lens = torch.tensor([0, 32, 64, 96, 128], dtype=torch.int32, device=device)

    with torch.autocast(device_type=device, dtype=dtype):
        y = module(x, cu_doc_lens=cu_doc_lens)
        assert y.shape == x.shape
        y.square().mean().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


@requires_fla
@requires_gpu
def test_kimi_delta_attention_experimental_kernels_under_torch_compile():
    """The train module compiles each block; the experimental host path must graph-break cleanly
    (dynamo tracing it used to die on torch.cuda.current_stream().cuda_stream)."""
    _skip_unless_experimental_kernels()

    device = "cuda"
    dtype = torch.bfloat16
    d_model, seq_len, batch_size = _EXP_DMODEL, _EXP_T, _EXP_B
    torch.manual_seed(0)
    config = KimiDeltaAttentionConfig(
        n_heads=_EXP_HEADS, head_dim=128, expand_v=2.0, use_experimental_kernels=True
    )
    module = config.build(d_model, layer_idx=0, n_layers=12, init_device=device)
    _init_real_weights(module, d_model)
    compiled = torch.compile(module)
    x = torch.randn(batch_size, seq_len, d_model, device=device, dtype=dtype, requires_grad=True)

    with torch.autocast(device_type=device, dtype=dtype):
        y = compiled(x)
        assert y.shape == x.shape
        y.square().mean().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


@requires_fla
@requires_gpu
def test_kimi_delta_attention_experimental_kernels_extreme_decay():
    """Deterministic worst case for the gate exponents: A_log at its init maximum
    (log 16) and large softplus inputs give per-step decays of ~90 log2 units per
    channel. Any two-sided exp2 factorization in a kernel overflows fp32 here and
    NaNs — this regime is what the 30m ladder hit on its first optimizer step.

    Sized to clear both CTA floors so the MMA intra backward — the stage whose diagonal
    blocks carry the one-sided-exp2 contract — actually runs. Under a floor this arm would
    exercise the Triton fallback and pass without ever reaching the kernel it guards.
    This now also drives the gate activation through FLA's fused cumsum rather than eager
    fp32 torch ops, which is where the exponent is formed in the first place.
    """
    from olmo_core.nn.attention.flash_linear_attn_api import dispatch_chunk_kda

    _skip_unless_experimental_kernels()

    device, dtype = "cuda", torch.bfloat16
    B, T, H, K, V = _EXP_B, _EXP_T, _EXP_HEADS, 128, 256
    torch.manual_seed(0)
    q = torch.randn(B, T, H, K, device=device, dtype=dtype)
    k = torch.randn(B, T, H, K, device=device, dtype=dtype)
    v = torch.randn(B, T, H, V, device=device, dtype=dtype)
    g_raw = torch.randn(B, T, H, K, device=device, dtype=torch.float32) + 4.0
    beta = torch.rand(B, T, H, device=device, dtype=torch.float32) * 2
    A_log = torch.full((H,), 16.0, device=device).log()
    dt_bias = torch.zeros(H * K, device=device)
    do = torch.randn(B, T, H, V, device=device, dtype=dtype)

    results = {}
    for use_experimental in (False, True):
        leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v, g_raw, beta, A_log)]
        o, _ = dispatch_chunk_kda(
            q=leaves[0],
            k=leaves[1],
            v=leaves[2],
            g=leaves[3],
            beta=leaves[4],
            A_log=leaves[5],
            dt_bias=dt_bias,
            scale=K**-0.5,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_experimental_kernels=use_experimental,
        )
        (o.float() * do.float()).sum().backward()
        grads = [t.grad for t in leaves]
        for gr in [o, *grads]:
            assert gr is not None and torch.isfinite(gr).all()
        results[use_experimental] = (o.detach(), grads)

    o_fla, g_fla = results[False]
    o_exp, g_exp = results[True]
    torch.testing.assert_close(o_exp, o_fla, atol=5e-3, rtol=5e-3)
    for gc, gf in zip(g_exp, g_fla):
        torch.testing.assert_close(gc.float(), gf.float(), atol=2e-2, rtol=2e-2)


@requires_fla
@requires_gpu
def test_kimi_delta_attention_experimental_kernels_match_fla():
    _skip_unless_experimental_kernels()

    device = "cuda"
    dtype = torch.bfloat16
    d_model, seq_len, batch_size = _EXP_DMODEL, _EXP_T, _EXP_B
    torch.manual_seed(0)
    config = KimiDeltaAttentionConfig(
        n_heads=_EXP_HEADS, head_dim=128, expand_v=2.0, allow_neg_eigval=True
    )
    module = config.build(d_model, layer_idx=0, n_layers=12, init_device=device)
    _init_real_weights(module, d_model)
    x = torch.randn(batch_size, seq_len, d_model, device=device, dtype=dtype)

    results = {}
    for use_experimental in (False, True):
        _set_use_experimental_kernels(module, use_experimental)
        module.zero_grad(set_to_none=True)
        xi = x.clone().requires_grad_(True)
        with torch.autocast(device_type=device, dtype=dtype):
            y = module(xi)
            y.square().mean().backward()
        assert xi.grad is not None
        results[use_experimental] = (y.detach(), xi.grad, module.A_log.grad.clone())

    y_fla, dx_fla, dA_fla = results[False]
    y_exp, dx_exp, dA_exp = results[True]
    torch.testing.assert_close(y_exp, y_fla, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(dx_exp, dx_fla, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(dA_exp, dA_fla, atol=1e-2, rtol=1e-2)


@requires_fla
@requires_gpu
def test_experimental_dispatch_routes_cu_seqlens_directly_to_fla(monkeypatch):
    """Packed-document cu_seqlens routes directly to FLA rather than kernel-fun."""
    from olmo_core.nn.attention import flash_linear_attn_api as api

    def _forbidden():
        raise AssertionError("kernel_fun must not be invoked when cu_seqlens is provided")

    monkeypatch.setattr(api, "require_kernel_fun", _forbidden)
    monkeypatch.setattr(api, "has_kernel_fun", lambda: False)

    device, dtype = "cuda", torch.bfloat16
    T, H, K, V = 64, 2, 32, 32
    cu = torch.tensor([0, 32, 64], device=device, dtype=torch.int32)
    x = torch.randn(1, T, H * K, device=device, dtype=dtype)
    w = torch.randn(H * K, 4, device=device, dtype=dtype)
    y = api.dispatch_causal_conv1d(
        x=x, weight=w, bias=None, activation="silu", cu_seqlens=cu, use_experimental_kernels=True
    )[0]
    assert y.shape == x.shape

    q = torch.randn(1, T, H, K, device=device, dtype=dtype)
    k = torch.randn(1, T, H, K, device=device, dtype=dtype)
    v = torch.randn(1, T, H, V, device=device, dtype=dtype)
    g = torch.randn(1, T, H, K, device=device, dtype=dtype)
    beta = torch.rand(1, T, H, device=device, dtype=torch.float32)
    A_log = torch.zeros(H, device=device, dtype=torch.float32)
    dt_bias = torch.zeros(H * K, device=device, dtype=torch.float32)
    o, _ = api.dispatch_chunk_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        cu_seqlens=cu,
        use_experimental_kernels=True,
    )
    assert o.shape == v.shape


@requires_fla
@requires_gpu
def test_varlen_conv_padded_matches_unpadded_fwd_and_bwd():
    """Padding varlen causal_conv1d to a fixed bucket length with an isolated zero segment
    matches the unpadded forward output and input/weight/bias gradients."""
    from olmo_core.nn.attention.kda import KimiDeltaAttention
    from olmo_core.nn.convolution import CausalConv1d

    device, dtype = "cuda", torch.bfloat16
    torch.manual_seed(0)
    conv = CausalConv1d(hidden_size=64, kernel_size=4, bias=True, dtype=dtype, init_device=device)
    x = torch.randn(1, 37, 64, device=device, dtype=dtype)
    cu = torch.tensor([0, 11, 25, 37], device=device, dtype=torch.int32)
    grad_out = torch.randn_like(x)

    x_ref = x.clone().requires_grad_(True)
    conv.zero_grad(set_to_none=True)
    y_ref = conv(x=x_ref, cu_seqlens=cu)
    (y_ref * grad_out).sum().backward()
    dx_ref = x_ref.grad.detach().clone()  # type: ignore[union-attr]
    dw_ref = conv.weight.grad.detach().clone()  # type: ignore[union-attr]
    db_ref = conv.bias.grad.detach().clone()  # type: ignore[union-attr]

    x_pad = x.clone().requires_grad_(True)
    conv.zero_grad(set_to_none=True)
    y_pad = KimiDeltaAttention._varlen_conv_padded(conv, x_pad, cu, target_len=64)
    (y_pad * grad_out).sum().backward()

    torch.testing.assert_close(y_pad, y_ref, atol=0, rtol=0)
    torch.testing.assert_close(x_pad.grad, dx_ref, atol=0, rtol=0)
    torch.testing.assert_close(conv.weight.grad, dw_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(conv.bias.grad, db_ref, atol=1e-2, rtol=1e-2)
