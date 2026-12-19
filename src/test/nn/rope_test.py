import pytest
import torch

from olmo_core.nn.attention import AttentionConfig
from olmo_core.nn.buffer_cache import BufferCache
from olmo_core.nn.rope import (
    ABFRoPEScalingConfig,
    ComplexRotaryEmbedding,
    FusedRotaryEmbedding,
    PIRoPEScalingConfig,
    RotaryEmbedding,
    StepwiseRoPEScalingConfig,
    YaRNRoPEScalingConfig,
)
from olmo_core.nn.transformer import TransformerBlockConfig, TransformerConfig
from olmo_core.testing import DEVICES, requires_flash_attn_2, requires_gpu


@pytest.mark.parametrize("device", DEVICES)
def test_partial_rotary_embedding(device):
    """Partial RoPE rotates only the leading fraction of each head; trailing dims are unchanged."""
    B, T, n_heads = 2, 8, 4
    head_size = 256
    partial_factor = 0.25
    rotary_dim = int(head_size * partial_factor)

    rope = RotaryEmbedding(head_size=head_size, partial_rotary_factor=partial_factor)

    with torch.no_grad():
        q = torch.rand(B, n_heads, T, head_size, device=device)
        k = torch.rand(B, n_heads, T, head_size, device=device)
        q_orig = q.clone()
        k_orig = k.clone()

        q_out, k_out = rope(q, k)

        # Trailing (non-rotated) dimensions must be identical to the input.
        torch.testing.assert_close(q_out[..., rotary_dim:], q_orig[..., rotary_dim:])
        torch.testing.assert_close(k_out[..., rotary_dim:], k_orig[..., rotary_dim:])

        # Leading rotated dimensions should differ from input (with high probability).
        assert not torch.allclose(q_out[..., :rotary_dim], q_orig[..., :rotary_dim])
        assert not torch.allclose(k_out[..., :rotary_dim], k_orig[..., :rotary_dim])

        # Full RoPE (factor=1.0) should change all dimensions.
        rope_full = RotaryEmbedding(head_size=head_size, partial_rotary_factor=1.0)
        q_full, _ = rope_full(q_orig.clone(), k_orig.clone())
        assert not torch.allclose(q_full, q_orig)


@pytest.mark.parametrize("device", DEVICES)
def test_rope_head_first_vs_seq_first(device):
    B, T, d_model, n_heads = 2, 12, 16, 4
    rope = RotaryEmbedding(head_size=d_model // n_heads)

    with torch.no_grad():
        q = torch.rand(B, n_heads, T, d_model // n_heads, device=device)
        k = torch.rand(B, n_heads, T, d_model // n_heads, device=device)

        q1, k1 = rope(q, k, head_first=True)

        q2, k2 = rope(q.transpose(1, 2), k.transpose(1, 2), head_first=False)
        q2 = q2.transpose(1, 2)
        k2 = k2.transpose(1, 2)

        torch.testing.assert_close(q1, q2)
        torch.testing.assert_close(k1, k2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "head_first",
    [
        pytest.param(True, id="head_first"),
        pytest.param(False, id="seq_first"),
    ],
)
def test_rope_with_past_key_values(device, head_first):
    B, T, d_model, n_heads = 2, 12, 16, 4
    rope = RotaryEmbedding(head_size=d_model // n_heads)

    with torch.no_grad():
        q = torch.rand(B, n_heads, T, d_model // n_heads, device=device)
        k = torch.rand(B, n_heads, T, d_model // n_heads, device=device)
        q_last = q[:, :, -1:, :]

        if not head_first:
            q, k = q.transpose(1, 2), k.transpose(1, 2)
            q_last = q_last.transpose(1, 2)

        q_full, k_full = rope(q, k, head_first=head_first)
        q_part, k_part = rope(q_last, k, head_first=head_first)

        if not head_first:
            q_full, k_full = q_full.transpose(1, 2), k_full.transpose(1, 2)
            q_part, k_part = q_part.transpose(1, 2), k_part.transpose(1, 2)

        torch.testing.assert_close(q_full[:, :, -1:, :], q_part)
        torch.testing.assert_close(k_full, k_part)


@requires_gpu
@requires_flash_attn_2
@pytest.mark.parametrize(
    "dtype",
    [pytest.param(torch.bfloat16, id="bf16"), pytest.param(torch.float32, id="fp32")],
)
def test_fused_rope(dtype):
    B, T, d_model, n_heads = 2, 12, 32, 4
    fused_rope = FusedRotaryEmbedding(head_size=d_model // n_heads)
    rope = RotaryEmbedding(head_size=d_model // n_heads)

    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32),
    ):
        qkv = torch.rand(B, T, 3, n_heads, d_model // n_heads, device="cuda", dtype=dtype)
        q, k, _ = qkv.split(1, dim=2)
        q, k = q.squeeze(2), k.squeeze(2)
        qkv = fused_rope(qkv.clone())
        q, k = rope(q, k, head_first=False)
        torch.testing.assert_close(q, qkv[:, :, 0, :])
        torch.testing.assert_close(k, qkv[:, :, 1, :])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "head_first",
    [
        pytest.param(True, id="head_first"),
        pytest.param(False, id="seq_first"),
    ],
)
def test_rope_with_cu_doc_lens_packed_batch(device, head_first):
    """
    Verify that intra-document RoPE via ``cu_doc_lens`` produces the same outputs
    as applying RoPE independently to each document, for ``B > 1`` packed inputs
    where documents differ across batch elements.
    """
    n_heads, head_size = 4, 8
    doc_lens = [[3, 5, 4], [6, 2, 4]]
    T = sum(doc_lens[0])
    B = len(doc_lens)
    assert all(sum(dl) == T for dl in doc_lens)

    rope = RotaryEmbedding(head_size=head_size)

    flat = []
    for dl in doc_lens:
        flat.extend(dl)
    cu_doc_lens = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(flat), dim=0).tolist()),
        dtype=torch.int32,
        device=device,
    )

    with torch.no_grad():
        q = torch.rand(B, n_heads, T, head_size, device=device)
        k = torch.rand(B, n_heads, T, head_size, device=device)

        if head_first:
            q_in, k_in = q, k
        else:
            q_in, k_in = q.transpose(1, 2), k.transpose(1, 2)

        q_packed, k_packed = rope(q_in, k_in, head_first=head_first, cu_doc_lens=cu_doc_lens)

        if not head_first:
            q_packed = q_packed.transpose(1, 2)
            k_packed = k_packed.transpose(1, 2)

        q_ref = torch.empty_like(q)
        k_ref = torch.empty_like(k)
        for b, dl in enumerate(doc_lens):
            offset = 0
            for length in dl:
                qd = q[b : b + 1, :, offset : offset + length, :]
                kd = k[b : b + 1, :, offset : offset + length, :]
                qd_out, kd_out = rope(qd, kd, head_first=True)
                q_ref[b : b + 1, :, offset : offset + length, :] = qd_out
                k_ref[b : b + 1, :, offset : offset + length, :] = kd_out
                offset += length

        torch.testing.assert_close(q_packed, q_ref)
        torch.testing.assert_close(k_packed, k_ref)


@pytest.mark.parametrize("device", DEVICES)
def test_complex_rope_head_first_vs_seq_first(device):
    B, T, d_model, n_heads = 2, 12, 16, 4
    rope = ComplexRotaryEmbedding(head_size=d_model // n_heads)

    with torch.no_grad():
        q = torch.rand(B, n_heads, T, d_model // n_heads, device=device)
        k = torch.rand(B, n_heads, T, d_model // n_heads, device=device)

        q1, k1 = rope(q, k, head_first=True)

        q2, k2 = rope(q.transpose(1, 2), k.transpose(1, 2), head_first=False)
        q2 = q2.transpose(1, 2)
        k2 = k2.transpose(1, 2)

        torch.testing.assert_close(q1, q2)
        torch.testing.assert_close(k1, k2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "head_first",
    [
        pytest.param(True, id="head_first"),
        pytest.param(False, id="seq_first"),
    ],
)
def test_complex_rope_with_past_key_values(device, head_first):
    B, T, d_model, n_heads = 2, 12, 16, 4
    rope = ComplexRotaryEmbedding(head_size=d_model // n_heads)

    with torch.no_grad():
        q = torch.rand(B, n_heads, T, d_model // n_heads, device=device)
        k = torch.rand(B, n_heads, T, d_model // n_heads, device=device)
        q_last = q[:, :, -1:, :]

        if not head_first:
            q, k = q.transpose(1, 2), k.transpose(1, 2)
            q_last = q_last.transpose(1, 2)

        q_full, k_full = rope(q, k, head_first=head_first)
        q_part, k_part = rope(q_last, k, head_first=head_first)

        if not head_first:
            q_full, k_full = q_full.transpose(1, 2), k_full.transpose(1, 2)
            q_part, k_part = q_part.transpose(1, 2), k_part.transpose(1, 2)

        torch.testing.assert_close(q_full[:, :, -1:, :], q_part)
        torch.testing.assert_close(k_full, k_part)


@pytest.mark.parametrize("device", DEVICES)
def test_abf_rope_scaling(device):
    B, T, d_model, n_heads = 2, 12, 16, 4
    head_size = d_model // n_heads

    # Test case where new_theta == theta, output should be identical
    rope_vanilla = RotaryEmbedding(head_size=head_size, theta=500_000)
    rope_abf = RotaryEmbedding(head_size=head_size, scaling=ABFRoPEScalingConfig(new_theta=500_000))

    with torch.no_grad():
        q = torch.rand(B, n_heads, T, head_size, device=device)
        k = torch.rand(B, n_heads, T, head_size, device=device)

        q1, k1 = rope_vanilla(q, k)
        q2, k2 = rope_abf(q.clone(), k.clone())

        torch.testing.assert_close(q1, q2, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(k1, k2, rtol=1e-5, atol=1e-5)

    # Test case where new_theta != theta, output should be different
    rope_abf_new_theta = RotaryEmbedding(
        head_size=head_size, scaling=ABFRoPEScalingConfig(new_theta=16_000_000)
    )

    with torch.no_grad():
        q3, k3 = rope_abf_new_theta(q.clone(), k.clone())

        assert not torch.allclose(q1, q3, rtol=1e-5, atol=1e-5)
        assert not torch.allclose(k1, k3, rtol=1e-5, atol=1e-5)

        assert q1.shape == q3.shape
        assert k1.shape == k3.shape


@pytest.mark.parametrize("device", DEVICES)
def test_pi_rope_scaling(device):
    B, T, d_model, n_heads = 2, 12, 16, 4
    head_size = d_model // n_heads

    # Test vanilla RoPE vs PI scaling with factor=1 (should be identical)
    rope_vanilla = RotaryEmbedding(head_size=head_size)
    rope_pi_factor1 = RotaryEmbedding(head_size=head_size, scaling=PIRoPEScalingConfig(factor=1.0))

    with torch.no_grad():
        q = torch.rand(B, n_heads, T, head_size, device=device)
        k = torch.rand(B, n_heads, T, head_size, device=device)

        q1, k1 = rope_vanilla(q, k)
        q2, k2 = rope_pi_factor1(q.clone(), k.clone())

        torch.testing.assert_close(q1, q2, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(k1, k2, rtol=1e-5, atol=1e-5)

    # Test PI scaling with factor=2 (should compress positions)
    rope_pi_factor2 = RotaryEmbedding(head_size=head_size, scaling=PIRoPEScalingConfig(factor=2.0))

    with torch.no_grad():
        q3, k3 = rope_pi_factor2(q.clone(), k.clone())

        # With factor=2, the embeddings should be different from vanilla
        assert not torch.allclose(q1, q3, rtol=1e-5, atol=1e-5)
        assert not torch.allclose(k1, k3, rtol=1e-5, atol=1e-5)

        # But the shapes should be the same
        assert q1.shape == q3.shape
        assert k1.shape == k3.shape


@pytest.mark.parametrize("device", DEVICES)
def test_per_frequency_rope_scaling(device):
    B, T, d_model, n_heads = 2, 12, 512, 4  # head_size = 128
    head_size = d_model // n_heads

    rope_vanilla = RotaryEmbedding(head_size=head_size)
    rope_per_freq = RotaryEmbedding(head_size=head_size, scaling=StepwiseRoPEScalingConfig())

    with torch.no_grad():
        q = torch.rand(B, n_heads, T, head_size, device=device)
        k = torch.rand(B, n_heads, T, head_size, device=device)

        q_van, k_van = rope_vanilla(q, k)
        q_pf, k_pf = rope_per_freq(q.clone(), k.clone())

        # Per-freq scaling keeps the very first (highest-frequency) rotary pair unchanged.
        torch.testing.assert_close(
            q_van[..., :1],  # first rotary pair → highest frequency
            q_pf[..., :1],
            rtol=1e-5,
            atol=1e-5,
        )
        torch.testing.assert_close(
            k_van[..., :1],
            k_pf[..., :1],
            rtol=1e-5,
            atol=1e-5,
        )

        # Lower-frequency components *should* differ from vanilla RoPE.
        assert not torch.allclose(q_van[..., -1:], q_pf[..., -1:], rtol=1e-5, atol=1e-5)
        assert not torch.allclose(k_van[..., -1:], k_pf[..., -1:], rtol=1e-5, atol=1e-5)

        # Shapes stay identical.
        assert q_van.shape == q_pf.shape
        assert k_van.shape == k_pf.shape


@pytest.mark.parametrize("device", DEVICES)
def test_yarn_rope_scaling(device):
    B, T, d_model, n_heads = 2, 12, 512, 4  # head_size = 128
    head_size = d_model // n_heads

    rope_vanilla = RotaryEmbedding(head_size=head_size)
    rope_yarn = RotaryEmbedding(head_size=head_size, scaling=YaRNRoPEScalingConfig())

    with torch.no_grad():
        q = torch.rand(B, n_heads, T, head_size, device=device)
        k = torch.rand(B, n_heads, T, head_size, device=device)

        q_van, k_van = rope_vanilla(q, k)
        q_yarn, k_yarn = rope_yarn(q.clone(), k.clone())

        assert not torch.allclose(q_van, q_yarn, rtol=1e-5, atol=1e-5)
        assert not torch.allclose(k_van, k_yarn, rtol=1e-5, atol=1e-5)

        # Shapes stay identical.
        assert q_van.shape == q_yarn.shape
        assert k_van.shape == k_yarn.shape


@pytest.mark.parametrize("seq_len", [4, 8, 16, 32], ids=lambda t: f"T={t}")
def test_rope_scaling_with_different_seq_lengths(seq_len):
    B, d_model, n_heads = 2, 16, 4
    head_size = d_model // n_heads
    device = torch.device("cpu")

    rope = RotaryEmbedding(head_size=head_size, scaling=PIRoPEScalingConfig(factor=2.0))

    with torch.no_grad():
        q = torch.rand(B, n_heads, seq_len, head_size, device=device)
        k = torch.rand(B, n_heads, seq_len, head_size, device=device)

        q_out, k_out = rope(q, k)

        # Shapes must remain unchanged.
        assert q_out.shape == q.shape
        assert k_out.shape == k.shape

        # Ensure no NaN or Inf values are present.
        assert torch.isfinite(q_out).all()
        assert torch.isfinite(k_out).all()


@pytest.mark.parametrize(
    "scaling_config",
    [
        pytest.param(ABFRoPEScalingConfig(new_theta=8_000_000), id="abf"),
        pytest.param(PIRoPEScalingConfig(factor=2.0), id="pi"),
        pytest.param(
            PIRoPEScalingConfig(factor=4.0, attention_rescale_factor=1.2),
            id="pi_rescale",
        ),
        pytest.param(StepwiseRoPEScalingConfig(factor=16.0), id="perfreq"),
        pytest.param(YaRNRoPEScalingConfig(factor=8.0), id="yarn"),
    ],
)
def test_rope_scaling_consistency(scaling_config):
    B, T, d_model, n_heads = 2, 8, 16, 4
    head_size = d_model // n_heads
    device = torch.device("cpu")

    rope = RotaryEmbedding(head_size=head_size, scaling=scaling_config)

    with torch.no_grad():
        q = torch.rand(B, n_heads, T, head_size, device=device)
        k = torch.rand(B, n_heads, T, head_size, device=device)

        # Multiple calls should produce identical results
        # (1st call populates cache and 2nd call uses cache)
        q1, k1 = rope(q.clone(), k.clone())
        q2, k2 = rope(q.clone(), k.clone())

        torch.testing.assert_close(q1, q2)
        torch.testing.assert_close(k1, k2)


def test_rope_scaling_attention_rescale_factor():
    """Test attention rescale factor functionality."""
    B, T, d_model, n_heads = 2, 8, 16, 4
    head_size = d_model // n_heads
    device = torch.device("cpu")

    # Test with custom attention rescale factor
    rope_rescaled = RotaryEmbedding(
        head_size=head_size,
        scaling=PIRoPEScalingConfig(factor=2.0, attention_rescale_factor=1.5),
    )

    rope_normal = RotaryEmbedding(
        head_size=head_size,
        scaling=PIRoPEScalingConfig(factor=2.0, attention_rescale_factor=1.0),
    )

    with torch.no_grad():
        q = torch.rand(B, n_heads, T, head_size, device=device)
        k = torch.rand(B, n_heads, T, head_size, device=device)

        q1, k1 = rope_normal(q.clone(), k.clone())
        q2, k2 = rope_rescaled(q.clone(), k.clone())

        # With attention rescaling, the embeddings should be scaled
        expected_q2 = q1 * 1.5
        expected_k2 = k1 * 1.5

        torch.testing.assert_close(q2, expected_q2, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(k2, expected_k2, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "head_first",
    [pytest.param(True, id="head_first"), pytest.param(False, id="seq_first")],
)
@pytest.mark.parametrize(
    "rope_cls",
    [
        pytest.param(RotaryEmbedding, id="default"),
        pytest.param(ComplexRotaryEmbedding, id="complex"),
    ],
)
def test_rope_start_pos_zero_matches_default(device, head_first, rope_cls):
    B, T, d_model, n_heads = 2, 12, 16, 4
    head_size = d_model // n_heads
    rope = rope_cls(head_size=head_size)

    with torch.no_grad():
        q = torch.rand(B, n_heads, T, head_size, device=device)
        k = torch.rand(B, n_heads, T, head_size, device=device)
        if not head_first:
            q, k = q.transpose(1, 2), k.transpose(1, 2)

        # Default behavior
        q_def, k_def = rope(q.clone(), k.clone(), head_first=head_first)

        # Explicit start_pos = 0 should match default
        q_zero, k_zero = rope(q.clone(), k.clone(), head_first=head_first, start_pos=0)

        torch.testing.assert_close(q_def, q_zero)
        torch.testing.assert_close(k_def, k_zero)


@requires_gpu
@requires_flash_attn_2
def test_fused_rope_start_pos_zero_matches_default():
    B, T, d_model, n_heads = 2, 12, 16, 4
    head_size = d_model // n_heads
    rope = FusedRotaryEmbedding(head_size=head_size)

    with torch.no_grad():
        qkv = torch.rand(B, T, 3, n_heads, head_size, device="cuda")
        qkv_default = rope(qkv.clone())
        qkv_zero = rope(qkv.clone(), start_pos=0)
        torch.testing.assert_close(qkv_default, qkv_zero)

        qkv = torch.rand(B, T, 3, n_heads, head_size, device="cuda")
        _ = rope(qkv.clone(), start_pos=2)  # just check it doesnt break


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "head_first",
    [pytest.param(True, id="head_first"), pytest.param(False, id="seq_first")],
)
def test_rope_tensor_start_pos(device, head_first):
    # Test that passing an int for start_pos works and gives expected offset
    B, T, d_model, n_heads = 2, 8, 16, 4
    head_size = d_model // n_heads
    rope = RotaryEmbedding(head_size=head_size)

    with torch.no_grad():
        q = torch.rand(B, n_heads, T, head_size, device=device)
        k = torch.rand(B, n_heads, T, head_size, device=device)
        if not head_first:
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)

        # Compute with start_pos=0 (should be default)
        q0, k0 = rope(q.clone(), k.clone(), head_first=head_first, start_pos=0)
        q_def, k_def = rope(q.clone(), k.clone(), head_first=head_first)
        torch.testing.assert_close(q0, q_def)
        torch.testing.assert_close(k0, k_def)

        # Compute with start_pos > 0, should be offset in position encoding
        start_pos = 2
        q2, k2 = rope(q.clone(), k.clone(), head_first=head_first, start_pos=start_pos)

        # To check correctness: compare to slicing the buffer
        buffers = rope.get_buffers(T + start_pos, device)
        pos_sin = buffers.pos_sin
        pos_cos = buffers.pos_cos
        assert pos_sin is not None
        assert pos_cos is not None

        if head_first:
            q_expected = rope._apply_rotary_pos_emb(
                pos_sin[start_pos : start_pos + T, :][None, None, :, :],
                pos_cos[start_pos : start_pos + T, :][None, None, :, :],
                q.float(),
            )
            k_expected = rope._apply_rotary_pos_emb(
                pos_sin[start_pos : start_pos + T, :][None, None, :, :],
                pos_cos[start_pos : start_pos + T, :][None, None, :, :],
                k.float(),
            )
        else:
            q_expected = rope._apply_rotary_pos_emb(
                pos_sin[start_pos : start_pos + T, :][None, :, None, :],
                pos_cos[start_pos : start_pos + T, :][None, :, None, :],
                q.float(),
            )
            k_expected = rope._apply_rotary_pos_emb(
                pos_sin[start_pos : start_pos + T, :][None, :, None, :],
                pos_cos[start_pos : start_pos + T, :][None, :, None, :],
                k.float(),
            )

        torch.testing.assert_close(q2, q_expected)
        torch.testing.assert_close(k2, k_expected)


@pytest.mark.parametrize(
    "rope_cls",
    [
        pytest.param(RotaryEmbedding, id="default"),
        pytest.param(ComplexRotaryEmbedding, id="complex"),
    ],
)
@pytest.mark.parametrize(
    "head_sizes",
    [
        pytest.param((16, 32), id="small_then_large"),
        pytest.param((32, 16), id="large_then_small"),
    ],
)
def test_rope_shared_cache_different_head_sizes(rope_cls, head_sizes):
    """Sharing a BufferCache across RoPE modules with different head sizes must not collide."""
    B, n_heads, T = 2, 4, 8
    device = torch.device("cpu")
    first_dim, second_dim = head_sizes

    shared_cache = BufferCache()
    rope_first = rope_cls(head_size=first_dim, cache=shared_cache)
    rope_second = rope_cls(head_size=second_dim, cache=shared_cache)
    rope_second_same = rope_cls(head_size=second_dim, cache=shared_cache)

    rope_first_ref = rope_cls(head_size=first_dim)
    rope_second_ref = rope_cls(head_size=second_dim)

    with torch.no_grad():
        q1 = torch.rand(B, n_heads, T, first_dim, device=device)
        k1 = torch.rand(B, n_heads, T, first_dim, device=device)
        q2 = torch.rand(B, n_heads, T, second_dim, device=device)
        k2 = torch.rand(B, n_heads, T, second_dim, device=device)

        q1_out, k1_out = rope_first(q1, k1)
        q2_out, k2_out = rope_second(q2, k2)

        q1_ref, k1_ref = rope_first_ref(q1, k1)
        q2_ref, k2_ref = rope_second_ref(q2, k2)

        torch.testing.assert_close(q1_out, q1_ref)
        torch.testing.assert_close(k1_out, k1_ref)
        torch.testing.assert_close(q2_out, q2_ref)
        torch.testing.assert_close(k2_out, k2_ref)

        # Two modules with identical class, rotary_dim, theta, and scaling should share buffers.
        buf_a = rope_second.get_buffers(T, device)
        buf_b = rope_second_same.get_buffers(T, device)
        if rope_cls is RotaryEmbedding:
            assert rope_second._cache["rope_pos_sin"] is rope_second_same._cache["rope_pos_sin"]
            assert rope_second._cache["rope_pos_cos"] is rope_second_same._cache["rope_pos_cos"]
            assert buf_a.pos_sin is not None and buf_b.pos_sin is not None
            assert buf_a.pos_sin.data_ptr() == buf_b.pos_sin.data_ptr()
        else:
            assert rope_second._cache["rope_freqs_cis"] is rope_second_same._cache["rope_freqs_cis"]
            assert buf_a.freqs_cis is not None and buf_b.freqs_cis is not None
            assert buf_a.freqs_cis.data_ptr() == buf_b.freqs_cis.data_ptr()


def test_rope_shared_cache_distinct_subclasses():
    """Different RotaryEmbeddingBase subclasses share the underlying cache without colliding."""
    shared_cache = BufferCache()
    rope_default = RotaryEmbedding(head_size=16, cache=shared_cache)
    rope_complex = ComplexRotaryEmbedding(head_size=16, cache=shared_cache)

    assert rope_default._cache._data is shared_cache._data
    assert rope_complex._cache._data is shared_cache._data

    rope_default.warmup_cache(8, torch.device("cpu"))
    assert "rope_pos_sin" in rope_default._cache
    assert "rope_pos_sin" not in rope_complex._cache


@pytest.mark.parametrize(
    "layer_head_dims",
    [
        pytest.param((16, 16), id="same_dim_shared"),
        pytest.param((16, 32), id="small_then_large"),
        pytest.param((32, 16), id="large_then_small"),
    ],
)
def test_transformer_block_overrides_different_head_dim_rope_cache(layer_head_dims):
    """A Transformer shares one BufferCache across blocks without RoPE namespace collisions."""
    dim0, dim1 = layer_head_dims
    base_config = TransformerConfig.llama_like(
        d_model=64,
        n_layers=2,
        n_heads=4,
        head_dim=dim0,
        vocab_size=128,
    )
    assert isinstance(base_config.block, TransformerBlockConfig)
    assert isinstance(base_config.block.sequence_mixer, AttentionConfig)
    if dim1 != dim0:
        override_block = base_config.block.copy()
        assert isinstance(override_block.sequence_mixer, AttentionConfig)
        override_block.sequence_mixer.head_dim = dim1
        base_config.block_overrides = {1: override_block}

    model = base_config.build(init_device="cpu")
    input_ids = torch.randint(0, 128, (2, 8))
    with torch.no_grad():
        logits = model(input_ids)
    assert logits.shape == (2, 8, 128)
    assert torch.isfinite(logits).all()

    rope0 = model.blocks["0"].attention.rope
    rope1 = model.blocks["1"].attention.rope
    assert rope0 is not None and rope1 is not None
    buf0 = rope0.get_buffers(8, torch.device("cpu"))
    buf1 = rope1.get_buffers(8, torch.device("cpu"))
    assert buf0.pos_sin is not None and buf1.pos_sin is not None
    assert buf0.pos_sin.shape == (8, dim0)
    assert buf1.pos_sin.shape == (8, dim1)
    assert rope0._cache._data is rope1._cache._data
    if dim0 == dim1:
        assert rope0._cache["rope_pos_sin"] is rope1._cache["rope_pos_sin"]
        assert rope0._cache["rope_pos_cos"] is rope1._cache["rope_pos_cos"]
        assert buf0.pos_sin.data_ptr() == buf1.pos_sin.data_ptr()
