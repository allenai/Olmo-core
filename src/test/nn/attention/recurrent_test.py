import pytest
import torch

from olmo_core.config import DType
from olmo_core.nn.attention import (
    AttentionConfig,
    GatedDeltaNetConfig,
    NemotronMamba2Config,
)
from olmo_core.testing import requires_gpu
from olmo_core.testing.utils import requires_fla
from olmo_core.utils import seed_all


@requires_fla
@pytest.mark.parametrize(
    "recurrent_config",
    [
        pytest.param(GatedDeltaNetConfig(n_heads=8), id="default"),
        pytest.param(GatedDeltaNetConfig(n_heads=8, n_v_heads=16), id="GVA"),
        pytest.param(GatedDeltaNetConfig(n_heads=8, head_dim=32), id="head_dim=32"),
        pytest.param(GatedDeltaNetConfig(n_heads=8, expand_v=1.0), id="expand_v=1.0"),
        pytest.param(GatedDeltaNetConfig(n_heads=8, conv_size=8, conv_bias=True), id="conv_bias"),
        pytest.param(
            GatedDeltaNetConfig(n_heads=8, allow_neg_eigval=False), id="allow_neg_eigval=False"
        ),
    ],
)
def test_gated_delta_net_config_num_params(recurrent_config: GatedDeltaNetConfig):
    d_model = 512
    module = recurrent_config.build(d_model, layer_idx=0, n_layers=12, init_device="meta")

    # Make sure the estimated number of params matches the actual number of params.
    n_params = sum(p.numel() for p in module.parameters())
    assert recurrent_config.num_params(d_model) == n_params


@requires_fla
@requires_gpu
def test_gated_delta_net_fwd_bwd():
    device = "cuda"
    dtype = torch.bfloat16

    d_model, seq_len, batch_size = 256, 32, 2

    config = GatedDeltaNetConfig(n_heads=8)
    module = config.build(d_model, layer_idx=0, n_layers=12, init_device=device)

    x = torch.randn(batch_size, seq_len, d_model, device=device, dtype=dtype, requires_grad=True)

    with torch.autocast(device_type=device, dtype=dtype):
        y = module(x)
        assert y.shape == x.shape

        loss = y.sum()
        loss.backward()
    assert x.grad is not None


@requires_fla
def test_gated_delta_net_num_flops_per_token():
    d_model, n_heads, seq_len = 256, 2, 8192

    gdn = GatedDeltaNetConfig(n_heads=n_heads).build(
        d_model, layer_idx=0, n_layers=1, init_device="meta"
    )
    attn = AttentionConfig(n_heads=n_heads).build(
        d_model, layer_idx=0, n_layers=1, init_device="meta"
    )

    # At long sequence lengths, recurrent layers use fewer FLOPs than quadratic attention.
    gdn_flops = gdn.num_flops_per_token(seq_len)
    attn_flops = attn.num_flops_per_token(seq_len)  # type: ignore
    # Training FLOPs apply a factor of 3 (forward + dgrad + wgrad): the base
    # 2-ops-per-MAC counts become 6, 6, and 24 respectively.
    linear_flops = 6 * sum(
        m.weight.numel() for m in (gdn.w_q, gdn.w_k, gdn.w_v, gdn.w_a, gdn.w_b, gdn.w_g, gdn.w_out)
    )
    conv_flops = 6 * gdn.conv_size * (gdn.key_dim + gdn.key_dim + gdn.value_dim)
    recurrent_flops = 24 * gdn.n_v_heads * gdn.head_k_dim * gdn.head_v_dim

    assert gdn_flops == linear_flops + conv_flops + recurrent_flops
    assert 0 < gdn_flops < attn_flops


def _small_nemotron_mamba2_config() -> NemotronMamba2Config:
    return NemotronMamba2Config(
        mamba_num_heads=4,
        mamba_head_dim=16,
        n_groups=1,
        ssm_state_size=16,
        chunk_size=8,
        dtype=DType.float32,
    )


def test_nemotron_mamba2_num_params():
    d_model = 64
    config = _small_nemotron_mamba2_config()
    module = config.build(d_model, layer_idx=0, n_layers=2, init_device="meta")
    actual = sum(p.numel() for p in module.parameters())
    assert config.num_params(d_model) == actual


def test_nemotron_mamba2_forward_runs_on_cpu():
    seed_all(0)
    d_model = 64
    module = _small_nemotron_mamba2_config().build(d_model, layer_idx=0, n_layers=2)
    x = torch.randn(2, 12, d_model)
    with torch.no_grad():
        out = module(x)
    assert out.shape == (2, 12, d_model)


def test_nemotron_mamba2_dt_bias_initialized_within_configured_range():
    seed_all(0)
    config = NemotronMamba2Config(
        mamba_num_heads=512,
        mamba_head_dim=8,
        n_groups=1,
        ssm_state_size=16,
        time_step_min=0.001,
        time_step_max=0.1,
        time_step_floor=0.0001,
        dtype=DType.float32,
    )
    # init_weights drives the seeded generator; without it the constructor's reset_parameters uses
    # the global RNG (seeded by seed_all above), which is fine for the range check.
    module = config.build(64, layer_idx=0, n_layers=1)
    # softplus(dt_bias) must recover effective timesteps within the configured range, not the
    # softplus(1) == 1.31 that a plain ones-init would give.
    dt = torch.nn.functional.softplus(module.dt_bias.float())
    assert dt.min() >= config.time_step_floor - 1e-6
    assert dt.max() <= config.time_step_max + 1e-4


def test_nemotron_mamba2_dt_bias_uses_supplied_generator_not_global_rng():
    from olmo_core.nn.transformer.init import InitMethod

    config = _small_nemotron_mamba2_config()

    def init_dt_bias(global_seed: int) -> torch.Tensor:
        # Perturb the ambient global RNG differently each time.
        torch.manual_seed(global_seed)
        module = config.build(64, layer_idx=0, n_layers=2)
        generator = torch.Generator()
        generator.manual_seed(2026)
        module.init_weights(
            init_method=InitMethod.normal,
            d_model=64,
            block_idx=0,
            num_blocks=2,
            generator=generator,
        )
        return module.dt_bias.detach().clone()

    # An identical supplied generator must produce identical dt_bias regardless of global RNG state.
    torch.testing.assert_close(init_dt_bias(1), init_dt_bias(999))


def _mamba2_sequential_reference(module, x: torch.Tensor) -> torch.Tensor:
    """The mixer's pre-norm SSM output ``y`` (with the ``D`` skip) by a step-by-step fp64 recurrence."""
    import torch.nn.functional as F

    m = module
    H, P, N, G = m.num_heads, m.head_dim, m.ssm_state_size, m.n_groups
    I = m.intermediate_size  # noqa: E741
    proj = F.linear(x.double(), m.in_proj.weight.double())
    d_mlp = (proj.shape[-1] - 2 * I - 2 * G * N - H) // 2
    _, _, _, xBC, dt = proj.split([d_mlp, d_mlp, I, m.conv_dim, H], dim=-1)
    T = x.shape[1]
    bias = None if m.conv1d.bias is None else m.conv1d.bias.double()
    conv = F.conv1d(
        F.pad(xBC.transpose(1, 2), (m.conv_kernel_size - 1, 0)),
        m.conv1d.weight.double(),
        bias,
        groups=m.conv_dim,
    ).transpose(1, 2)
    xs, B, C = F.silu(conv).split([I, G * N, G * N], dim=-1)
    xs = xs.reshape(x.shape[0], T, H, P)
    B = B.reshape(x.shape[0], T, G, N).repeat_interleave(H // G, dim=2)
    C = C.reshape(x.shape[0], T, G, N).repeat_interleave(H // G, dim=2)
    dt = F.softplus(dt + m.dt_bias.double())
    A = -torch.exp(m.A_log.double())
    state = torch.zeros(x.shape[0], H, P, N, dtype=torch.float64)
    ys = []
    for t in range(T):
        dA = torch.exp(dt[:, t] * A)
        state = (
            state * dA[:, :, None, None]
            + (dt[:, t, :, None] * xs[:, t])[..., None] * B[:, t, :, None, :]
        )
        y = torch.einsum("bhpn,bhn->bhp", state, C[:, t]) + m.D.double()[None, :, None] * xs[:, t]
        ys.append(y)
    return torch.stack(ys, dim=1).reshape(x.shape[0], T, -1)


@pytest.mark.parametrize("seq_len", [8, 21, 40], ids=["one-chunk", "padded", "multi-chunk"])
@pytest.mark.parametrize("n_groups", [1, 2], ids=["g1", "g2"])
def test_nemotron_mamba2_chunked_scan_matches_sequential_recurrence(seq_len, n_groups):
    """
    The chunked SSD scan equals the plain recurrence across chunk boundaries, including heads that
    barely decay (where a wrong inter-chunk state recurrence shows up most).
    """
    seed_all(0)
    d_model = 64
    config = NemotronMamba2Config(
        mamba_num_heads=4,
        mamba_head_dim=16,
        n_groups=n_groups,
        ssm_state_size=16,
        chunk_size=8,
        time_step_limit=(0.0, float("inf")),
        dtype=DType.float32,
    )
    module = config.build(d_model, layer_idx=0, n_layers=2)
    with torch.no_grad():
        # Decay rates from about 1e-3 (nearly no decay) to 4.5, as in a trained checkpoint.
        module.A_log.copy_(torch.tensor([-7.0, -3.0, 0.0, 1.5]))
        module.dt_bias.uniform_(-2.0, 1.0)
        module.D.uniform_(0.0, 0.2)
    x = torch.randn(2, seq_len, d_model)
    captured: dict[str, torch.Tensor] = {}
    hook = module.norm.register_forward_hook(lambda m, a, o: captured.__setitem__("y", a[0]))
    with torch.no_grad():
        module(x)
    hook.remove()
    ref = _mamba2_sequential_reference(module, x)
    rel = ((captured["y"].double() - ref).norm() / ref.norm()).item()
    assert rel < 1e-5, rel
