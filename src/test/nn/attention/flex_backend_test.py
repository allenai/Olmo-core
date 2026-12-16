"""FlexAttention backend equivalence tests.

:class:`~olmo_core.nn.attention.backend.FlexAttentionBackend` must reproduce the dense
:class:`~olmo_core.nn.attention.backend.TorchAttentionBackend` masking semantics
``(causal | or_mask) & and_mask`` exactly, for the multimodal masks (bidirectional image
tokens via ``or_mask``; subsegment branch isolation via ``and_mask``). These run on CPU
(FlexAttention executes eagerly without a GPU), so no ``@requires_gpu``.
"""

import pytest
import torch

from olmo_core.nn.attention import Attention
from olmo_core.nn.attention.backend import FlexAttentionBackend, TorchAttentionBackend


def _make_masks(B: int, S: int, kind: str):
    """Build (or_mask, and_mask) like ``MultimodalLM.forward`` does."""
    or_mask = and_mask = None
    if kind in ("or", "both"):
        is_img = torch.zeros(B, S, dtype=torch.bool)
        is_img[:, 2:6] = True  # a contiguous block of image tokens
        or_mask = (is_img[:, :, None] & is_img[:, None, :]).unsqueeze(1)  # (B,1,S,S)
    if kind in ("and", "both"):
        seg = torch.zeros(B, S, dtype=torch.long)
        seg[:, :4] = 10000  # shared prefix (ATTEND_ALL)
        seg[:, 4:10] = 0  # branch 0
        seg[:, 10:] = 1  # branch 1
        and_mask = (seg[:, :, None] <= seg[:, None, :]).unsqueeze(1)
    return or_mask, and_mask


@pytest.mark.parametrize("n_heads, n_kv_heads", [(4, 4), (4, 2)], ids=["mha", "gqa"])
@pytest.mark.parametrize("kind", ["causal", "or", "and", "both"])
def test_flex_matches_torch_backend(kind, n_heads, n_kv_heads):
    B, S, D = 2, 16, 8
    torch.manual_seed(1)
    q = torch.randn(B, S, n_heads, D)
    k = torch.randn(B, S, n_kv_heads, D)
    v = torch.randn(B, S, n_kv_heads, D)
    or_mask, and_mask = _make_masks(B, S, kind)

    kw = dict(head_dim=D, n_heads=n_heads, n_kv_heads=n_kv_heads, scale=D**-0.5)
    ref = TorchAttentionBackend(**kw)((q, k, v), or_mask=or_mask, and_mask=and_mask)
    out = FlexAttentionBackend(**kw)((q, k, v), or_mask=or_mask, and_mask=and_mask)

    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


def test_flex_per_token_recovery():
    """The per-token vectors recovered from the masks reproduce the originals."""
    B, S = 2, 16
    or_mask, and_mask = _make_masks(B, S, "both")
    is_image, seg_code, example_id = FlexAttentionBackend._per_token_from_masks(or_mask, and_mask)

    # is_image is exactly the diagonal-implied per-token image flag.
    expected_is_image = torch.zeros(B, S, dtype=torch.bool)
    expected_is_image[:, 2:6] = True
    assert torch.equal(is_image, expected_is_image)

    # seg_code preserves the `seg[q] <= seg[kv]` preorder exactly.
    recovered = (seg_code[:, :, None] <= seg_code[:, None, :]).unsqueeze(1)
    assert torch.equal(recovered, and_mask)

    # A single (unpacked) example -> every token is in the same example.
    assert torch.equal(example_id, torch.zeros(B, S, dtype=torch.int64))


@pytest.mark.parametrize("image_arg", ["is_image", "image_span_id"])
def test_flex_block_mask_from_vectors_matches_dense_masks(image_arg: str):
    """Pre-built BlockMask from O(S) vectors reproduces the dense-mask flex path."""
    B, S, D = 2, 16, 8
    torch.manual_seed(1)
    q = torch.randn(B, S, 4, D)
    k = torch.randn(B, S, 2, D)
    v = torch.randn(B, S, 2, D)
    or_mask, and_mask = _make_masks(B, S, "both")

    kw = dict(head_dim=D, n_heads=4, n_kv_heads=2, scale=D**-0.5)
    ref = FlexAttentionBackend(**kw)((q, k, v), or_mask=or_mask, and_mask=and_mask)

    img_vec = torch.zeros(B, S, dtype=torch.bool if image_arg == "is_image" else torch.long)
    img_vec[:, 2:6] = True if image_arg == "is_image" else 1
    seg = torch.zeros(B, S, dtype=torch.long)
    seg[:, :4] = 10000
    seg[:, 4:10] = 0
    seg[:, 10:] = 1
    block_mask = FlexAttentionBackend.build_block_mask_from_vectors(
        B, S, q.device, subsegment_ids=seg, **{image_arg: img_vec}
    )
    out = FlexAttentionBackend(**kw)((q, k, v), flex_attn_block_mask=block_mask)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


def test_flex_per_token_recovery_packed():
    """With a block-diagonal `and_mask` (two packed examples) the recovered example_id
    labels the two contiguous blocks and seg_code stays example-local."""
    B, S = 1, 12
    # Two packed examples: tokens [0:5] and [5:12], each a single causal segment.
    example = torch.zeros(B, S, dtype=torch.long)
    example[:, 5:] = 1
    same = example[:, :, None] == example[:, None, :]
    # within each example a constant subsegment -> seg rule all-true; AND the block-diagonal.
    and_mask = same.unsqueeze(1)
    _, seg_code, example_id = FlexAttentionBackend._per_token_from_masks(None, and_mask)
    assert torch.equal(example_id, example)
    # the recovered (example_eq & seg_rule) must reproduce the block-diagonal and_mask
    recovered = (
        (example_id[:, :, None] == example_id[:, None, :])
        & (seg_code[:, :, None] <= seg_code[:, None, :])
    ).unsqueeze(1)
    assert torch.equal(recovered, and_mask)


def test_flex_image_span_ids_isolate_separate_images():
    """Separate image spans in one example must stay mutually causal (no Page 1 -> Page 2 leak)."""
    B, S, D = 1, 16, 8
    torch.manual_seed(2)
    q = torch.randn(B, S, 4, D)
    k = torch.randn(B, S, 2, D)
    v = torch.randn(B, S, 2, D)

    span = torch.zeros(B, S, dtype=torch.long)
    span[:, 2:5] = 1  # image 1
    span[:, 9:13] = 2  # image 2
    or_mask = ((span[:, :, None] > 0) & (span[:, :, None] == span[:, None, :])).unsqueeze(1)

    kw = {"head_dim": D, "n_heads": 4, "n_kv_heads": 2, "scale": D**-0.5}
    ref = TorchAttentionBackend(**kw)((q, k, v), or_mask=or_mask)
    bm = FlexAttentionBackend.build_block_mask_from_vectors(B, S, q.device, image_span_id=span)
    out = FlexAttentionBackend(**kw)((q, k, v), flex_attn_block_mask=bm)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)

    # Perturbing image 2 keys/values must not affect image 1 outputs.
    v_pert = v.clone()
    v_pert[:, 9:13] += 100.0
    out_pert = FlexAttentionBackend(**kw)((q, k, v_pert), flex_attn_block_mask=bm)
    torch.testing.assert_close(out_pert[:, 2:5], out[:, 2:5], atol=0.0, rtol=0.0)


def test_fast_block_mask_matches_create_block_mask_multiblock():
    """Fast O((S/128)^2) BlockMask builder matches PyTorch create_block_mask on multi-block inputs."""
    from torch.nn.attention.flex_attention import create_block_mask

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, S, D = 2, 300, 16
    eid = torch.full((B, S), -1, dtype=torch.long, device=device)
    eid[0, :140] = 0
    eid[0, 140:275] = 1
    eid[1, :150] = 0
    eid[1, 150:290] = 1

    span = torch.zeros((B, S), dtype=torch.long, device=device)
    span[0, 10:60] = 1
    span[0, 150:210] = 2
    span[1, 5:135] = 1

    sub = torch.full((B, S), 10000, dtype=torch.long, device=device)
    sub[0, 70:105] = 0
    sub[0, 105:140] = 1

    bm_fast = FlexAttentionBackend.build_block_mask_from_vectors(
        B, S, device, image_span_id=span, subsegment_ids=sub, example_id=eid
    )
    bm_ref = create_block_mask(bm_fast.mask_mod, B=B, H=None, Q_LEN=S, KV_LEN=S, device=device)

    torch.manual_seed(3)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    q = torch.randn(B, S, 4, D, device=device, dtype=dtype)
    k = torch.randn(B, S, 2, D, device=device, dtype=dtype)
    v = torch.randn(B, S, 2, D, device=device, dtype=dtype)
    backend = FlexAttentionBackend(head_dim=D, n_heads=4, n_kv_heads=2, scale=D**-0.5)
    out_fast = backend((q, k, v), flex_attn_block_mask=bm_fast)
    out_ref = backend((q, k, v), flex_attn_block_mask=bm_ref)
    torch.testing.assert_close(out_fast, out_ref, atol=0.0, rtol=0.0)


def _ssmax_attention(*, d_model: int = 16, device: torch.device | None = None) -> Attention:
    attn = Attention(
        d_model=d_model, n_heads=2, n_kv_heads=2, scalable_softmax=True, backend="torch"
    )
    if device is not None:
        attn = attn.to(device)
    with torch.no_grad():
        assert attn.ssmax_scale is not None
        attn.ssmax_scale.fill_(1.0)
    return attn


def test_ssmax_visible_lengths_for_bidirectional_image_spans_and_branches():
    attn = _ssmax_attention()
    q = torch.ones(1, 8, 2, 8)
    span = torch.tensor([[1, 1, 1, 1, 0, 0, 0, 0]])
    scaled = attn._apply_scalable_softmax(q, cu_doc_lens=None, image_span_ids=span)
    expected = torch.tensor([4, 4, 4, 4, 5, 6, 7, 8], dtype=torch.float32).log()
    torch.testing.assert_close(scaled[0, :, 0, 0], expected)

    pos = torch.tensor([[0, 1, 2, 3, 4, 5, 4, 5]])
    span_b = torch.tensor([[0, 1, 1, 1, 0, 0, 0, 0]])
    scaled_b = attn._apply_scalable_softmax(
        q, cu_doc_lens=None, position_ids=pos, image_span_ids=span_b
    )
    expected_b = torch.tensor([1, 4, 4, 4, 5, 6, 5, 6], dtype=torch.float32).log()
    torch.testing.assert_close(scaled_b[0, :, 0, 0], expected_b)


def test_ssmax_compiled_cu_doc_lens_and_image_spans():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    attn = _ssmax_attention(d_model=32, device=device)

    def _run(q, cu_doc_lens, image_span_ids):
        return attn._apply_scalable_softmax(
            q, cu_doc_lens=cu_doc_lens, image_span_ids=image_span_ids
        )

    compiled_run = torch.compile(_run)

    q = torch.ones(1, 32, 2, 16, device=device, dtype=torch.float32)
    cu_doc_lens = torch.tensor([0, 16, 32], device=device, dtype=torch.int32)
    span = torch.zeros(1, 32, device=device, dtype=torch.long)
    span[0, 2:6] = 1
    span[0, 18:22] = 2

    eager = _run(q, cu_doc_lens, span)
    compiled = compiled_run(q, cu_doc_lens, span)
    assert torch.isfinite(compiled).all()
    torch.testing.assert_close(compiled, eager, atol=1e-5, rtol=1e-5)

    expected_doc0 = torch.tensor(
        [1, 2, 6, 6, 6, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        device=device,
        dtype=torch.float32,
    ).log()
    torch.testing.assert_close(compiled[0, :16, 0, 0], expected_doc0, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(compiled[0, 16:, 0, 0], expected_doc0, atol=1e-5, rtol=1e-5)


def test_ssmax_mixed_position_ids_and_cu_doc_lens_takes_minimum():
    attn = _ssmax_attention()
    q = torch.ones(1, 8, 2, 8)

    pos_mono = torch.arange(8).unsqueeze(0)
    cu_split = torch.tensor([0, 4, 8], dtype=torch.int32)
    out_split = attn._apply_scalable_softmax(q, cu_doc_lens=cu_split, position_ids=pos_mono)
    torch.testing.assert_close(
        out_split[0, :, 0, 0], torch.tensor([1, 2, 3, 4, 1, 2, 3, 4], dtype=torch.float32).log()
    )

    pos_branch = torch.tensor([[0, 1, 2, 3, 4, 5, 4, 5]])
    cu_whole = torch.tensor([0, 8], dtype=torch.int32)
    out_branch = attn._apply_scalable_softmax(q, cu_doc_lens=cu_whole, position_ids=pos_branch)
    torch.testing.assert_close(
        out_branch[0, :, 0, 0], torch.tensor([1, 2, 3, 4, 5, 6, 5, 6], dtype=torch.float32).log()
    )


def test_per_token_from_masks_recovers_multi_span_or_mask():
    """Dense-mask Flex fallback must preserve distinct adjacent and separated image spans."""
    span_gt = torch.tensor([[0, 1, 1, 2, 2, 2, 0, 3, 3, 0]])
    or_mask = ((span_gt[:, :, None] > 0) & (span_gt[:, :, None] == span_gt[:, None, :])).unsqueeze(
        1
    )
    recovered, seg_code, example_id = FlexAttentionBackend._per_token_from_masks(or_mask, None)
    assert seg_code is None and example_id is None
    assert recovered is not None
    assert torch.equal(recovered, span_gt)
