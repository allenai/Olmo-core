from copy import deepcopy
from dataclasses import replace
from typing import Optional

import pytest
import torch
from torch.utils.checkpoint import checkpoint

import olmo_core.ops.moe as ops
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.moe.emo import EmoRouterConfig
from olmo_core.nn.moe.v2.emo_router import EmoRouterV2
from olmo_core.nn.moe.v2.router import MoERouterConfigV2


def test_segment_ids_from_eos() -> None:
    input_ids = torch.tensor([[1, 2, 0, 3, 0, 4], [0, 1, 0, 0, 2, 3]])
    assert torch.equal(
        ops.segment_ids_from_eos(input_ids, 0),
        torch.tensor([[0, 0, 0, 1, 1, 2], [0, 1, 1, 2, 3, 3]]),
    )


@pytest.mark.parametrize("tokens", [[1, 2, 0, 3, 0, 4], [0, 1, 0, 0, 2, 0], [1, 2, 3], [0]])
def test_routing_segments_match_attention_documents(tokens):
    from olmo_core.data.utils import get_document_lengths

    ids = torch.tensor(tokens)
    lengths = get_document_lengths(ids, eos_token_id=0)
    expected = torch.arange(len(lengths)).repeat_interleave(lengths)
    torch.testing.assert_close(ops.segment_ids_from_eos(ids[None], 0)[0], expected)


def test_emo_config_validates_against_routed_experts() -> None:
    with pytest.raises(OLMoConfigurationError, match="number of routed experts"):
        EmoRouterConfig(
            eos_token_id=0,
            min_document_expert_pool=2,
            max_document_expert_pool=5,
        ).validate_for_router(num_experts=4, top_k=2)


def test_emo_router_uses_document_pool_across_all_routed_experts() -> None:
    router = MoERouterConfigV2(
        d_model=4,
        num_experts=4,
        top_k=1,
        emo=EmoRouterConfig(
            eos_token_id=0,
            min_document_expert_pool=1,
            max_document_expert_pool=1,
            eval_document_expert_pool=1,
        ),
    ).build()
    assert isinstance(router, EmoRouterV2)
    router.eval()
    with torch.no_grad():
        router.weight.copy_(torch.eye(4).reshape(-1))

    x = torch.tensor([[[4.0, 0, 0, 0], [3.0, 0, 0, 0], [0, 0, 4.0, 0], [0, 0, 3.0, 0]]])
    segment_ids = torch.tensor([[0, 0, 1, 1]])
    _, indices, counts, _ = router(x, False, segment_ids=segment_ids)

    assert indices is not None
    assert torch.equal(indices.squeeze(-1), torch.tensor([[0, 0, 2, 2]]))
    assert counts is not None and counts.shape == (4,)


def test_emo_router_requires_segment_ids() -> None:
    router = MoERouterConfigV2(
        d_model=4,
        num_experts=4,
        top_k=1,
        emo=EmoRouterConfig(
            eos_token_id=0,
            min_document_expert_pool=1,
            max_document_expert_pool=2,
        ),
    ).build()
    with pytest.raises(OLMoConfigurationError, match="segment_ids"):
        router(torch.randn(1, 2, 4), False)


def test_emo_recompute_preserves_stochastic_routing_and_gradients():
    from copy import deepcopy

    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(118)
    original = (
        MoERouterConfigV2(
            d_model=8,
            num_experts=8,
            top_k=2,
            emo=EmoRouterConfig(
                eos_token_id=0, min_document_expert_pool=2, max_document_expert_pool=8
            ),
        )
        .build()
        .train()
    )
    reference, recomputed = deepcopy(original), deepcopy(original)
    tokens = torch.tensor([[1, 2, 0, 3, 4, 0, 5, 6]])
    segments = ops.segment_ids_from_eos(tokens, 0)
    source = torch.randn(1, 8, 8)
    results = []
    for router, enabled in ((reference, False), (recomputed, True)):
        x = source.clone().requires_grad_()
        selections = []

        def forward(x):
            weights, indices, _, _ = router(x, False, segment_ids=segments)
            selections.append(indices.detach().clone())
            return weights

        torch.manual_seed(209)
        output = (
            checkpoint(forward, x, use_reentrant=False, preserve_rng_state=True)
            if enabled
            else forward(x)
        )
        output.square().sum().backward()
        for selection in selections:
            torch.testing.assert_close(selection, selections[0], rtol=0, atol=0)
        results.append((output.detach(), x.grad, router.weight.grad, torch.get_rng_state()))
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)


def _brute_prefix_sums(per_token: torch.Tensor, segment_ids: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(per_token)
    for b in range(per_token.shape[0]):
        for t in range(per_token.shape[1]):
            same = (segment_ids[b, : t + 1] == segment_ids[b, t]).nonzero().squeeze(-1)
            out[b, t] = per_token[b, same].sum(dim=0)
    return out


@pytest.mark.parametrize(
    "segments",
    [[0] * 7, [0, 0, 0, 1, 1, 2, 2], [0, 1, 2, 3, 4, 5, 6], [0, 0, 0, 0, 0, 0, 1]],
)
def test_doc_prefix_sum_matches_per_document_cumsum(segments) -> None:
    torch.manual_seed(0)
    segment_ids = torch.tensor([segments, segments])
    per_token = torch.rand(2, len(segments), 5, dtype=torch.float64)
    prefix = ops.doc_prefix_sum(per_token, segment_ids)
    torch.testing.assert_close(prefix, _brute_prefix_sums(per_token, segment_ids))
    # The last token of each document sees its whole document's totals.
    whole = ops.doc_sum_scatter(per_token, segment_ids)
    last = torch.ones_like(segment_ids, dtype=torch.bool)
    last[:, :-1] = segment_ids[:, 1:] != segment_ids[:, :-1]
    torch.testing.assert_close(prefix[last], whole[last])


def _emo_keep_mask(
    monkeypatch, logits: torch.Tensor, segment_ids: torch.Tensor, *, causal: bool, seed: int = 5
) -> torch.Tensor:
    """The EMO pool mask a router with pools in [2, 8] of 8 experts builds for ``logits``.

    Mirrors MaxText's ``EmoEvalPoolsTest._mask``: the router weight is the identity, so its
    expert logits are ``logits``, and pool sizes are sampled with ``seed``.
    """
    router = MoERouterConfigV2(
        d_model=8,
        num_experts=8,
        top_k=2,
        emo=EmoRouterConfig(
            eos_token_id=0,
            min_document_expert_pool=2,
            max_document_expert_pool=8,
            causal_pool=causal,
        ),
    ).build()
    assert isinstance(router, EmoRouterV2)
    with torch.no_grad():
        router.weight.copy_(torch.eye(8).reshape(-1))
    masks = []
    # The causal pool builds its mask with the one-sort variant of the same function.
    name = "pool_keep_mask_inverse_scatter" if causal else "pool_keep_mask"
    pool_keep_mask = getattr(ops, name)

    def capture(document_scores, pool_sizes):
        keep = pool_keep_mask(document_scores, pool_sizes)
        masks.append(keep)
        return keep

    monkeypatch.setattr(ops, name, capture)
    torch.manual_seed(seed)
    router(logits, False, segment_ids=segment_ids)
    (keep,) = masks
    return keep


# Two documents (6 + 10 tokens) in row 0, one 16-token document in row 1, as in MaxText's tests.
# Seed 5 draws pools of 3, 7 and 6 experts for them, so every pool restricts its document.
_SEGMENTS = torch.tensor([[0] * 6 + [1] * 10, [0] * 16])


def test_causal_pool_ignores_later_tokens(monkeypatch) -> None:
    """With ``causal_pool`` a token's pool depends only on its document's tokens up to itself."""
    logits = torch.randn(2, 16, 8, generator=torch.Generator().manual_seed(0))
    later = logits.clone()
    later[:, 9:] += 5.0 * torch.randn(2, 7, 8, generator=torch.Generator().manual_seed(2))
    keep = _emo_keep_mask(monkeypatch, logits, _SEGMENTS, causal=True)
    keep_later = _emo_keep_mask(monkeypatch, later, _SEGMENTS, causal=True)
    assert torch.equal(keep[:, :9], keep_later[:, :9])
    assert not torch.equal(keep[:, 9:], keep_later[:, 9:]), "later pools should follow the changes"


def test_causal_pool_first_token_keeps_its_own_top_experts(monkeypatch) -> None:
    """A document's first token keeps its own top experts; its last token's pool is the whole
    document's."""
    logits = torch.randn(2, 16, 8, generator=torch.Generator().manual_seed(0))
    causal = _emo_keep_mask(monkeypatch, logits, _SEGMENTS, causal=True)
    whole = _emo_keep_mask(monkeypatch, logits, _SEGMENTS, causal=False)
    for b, first, last in ((0, 0, 5), (0, 6, 15), (1, 0, 15)):
        kept = causal[b, first]
        assert 0 < int(kept.sum()) < 8, "pick a seed whose pool restricts the first token"
        assert logits[b, first][kept].min() >= logits[b, first][~kept].max()
        assert torch.equal(causal[b, last], whole[b, last])


def test_multimodal_emo_segments_follow_example_ids() -> None:
    from olmo_core.nn.vision.multimodal import segment_ids_from_example_ids

    example_ids = torch.tensor([[0, 0, 1, 1, 1, 2, -1, -1], [3, 3, 3, 3, 3, 3, 3, 3]])
    assert torch.equal(
        segment_ids_from_example_ids(example_ids),
        torch.tensor([[0, 0, 1, 1, 1, 2, 3, 3], [0, 0, 0, 0, 0, 0, 0, 0]]),
    )


def test_doc_prefix_sum_is_exact_over_long_rows() -> None:
    """Late in a long row, the prefix sums (and the pools they pick) match exact per-document
    sums: the whole-row running sum is accumulated in float64, not float32."""
    gen = torch.Generator().manual_seed(0)
    seq_len, num_experts = 262_144, 32
    scores = torch.randn(1, seq_len, num_experts, generator=gen).softmax(dim=-1)
    # Documents of 1-4096 tokens, so many start deep into the row.
    lengths = torch.randint(1, 4097, (seq_len,), generator=gen)
    boundaries = lengths.cumsum(0)
    boundaries = boundaries[boundaries < seq_len]
    doc_of = torch.zeros(seq_len, dtype=torch.long)
    doc_of[boundaries] = 1
    segment_ids = doc_of.cumsum(0).unsqueeze(0)

    exact = torch.empty_like(scores, dtype=torch.float64)
    starts = [0, *boundaries.tolist(), seq_len]
    for a, b in zip(starts[:-1], starts[1:]):
        exact[0, a:b] = scores[0, a:b].double().cumsum(dim=0)

    prefix = ops.doc_prefix_sum(scores, segment_ids)
    assert prefix.dtype == scores.dtype
    torch.testing.assert_close(prefix.double(), exact, rtol=1e-6, atol=1e-6)
    pool = torch.full_like(segment_ids, 8)
    keep, keep_exact = ops.pool_keep_mask(prefix, pool), ops.pool_keep_mask(exact.float(), pool)
    assert (keep != keep_exact).any(dim=-1).float().mean() < 1e-4


def _emo_router(
    *,
    reuse: bool = False,
    causal: bool = False,
    gating: str = "softmax",
    min_pool: int = 2,
    max_pool: int = 8,
    eval_pool: Optional[int] = None,
    lb_loss_weight: Optional[float] = None,
    z_loss_weight: Optional[float] = None,
    train: bool = True,
) -> EmoRouterV2:
    router = MoERouterConfigV2(
        d_model=8,
        num_experts=8,
        top_k=2,
        gating_function=gating,
        lb_loss_weight=lb_loss_weight,
        z_loss_weight=z_loss_weight,
        emo=EmoRouterConfig(
            eos_token_id=0,
            min_document_expert_pool=min_pool,
            max_document_expert_pool=max_pool,
            eval_document_expert_pool=eval_pool,
            causal_pool=causal,
            reuse_routing_in_recompute=reuse,
        ),
    ).build()
    assert isinstance(router, EmoRouterV2)
    return router.train(train)


def _checkpointed_step(router: EmoRouterV2, source: torch.Tensor, segments: torch.Tensor):
    x = source.clone().requires_grad_()
    seen = []

    def forward(x):
        weights, indices, _, _ = router(x, False, segment_ids=segments)
        # Exercises RNG preservation for downstream ops after routing.
        seen.append((indices.detach().clone(), torch.rand(3)))
        return weights * indices.float().add(1)

    torch.manual_seed(209)
    output = checkpoint(forward, x, use_reentrant=False, preserve_rng_state=True)
    output.square().sum().backward()
    return output.detach(), x.grad, router.weight.grad, torch.get_rng_state(), seen


def _assert_branch_parity(
    w_packed: torch.Tensor,
    idx_packed: torch.Tensor,
    w0: torch.Tensor,
    idx0: torch.Tensor,
    w1: torch.Tensor,
    idx1: torch.Tensor,
    *,
    prefix_len: int,
    b0_len: int,
    check_prefix: bool = False,
) -> None:
    b0_end = prefix_len + b0_len
    if check_prefix:
        assert torch.equal(idx_packed[:, :prefix_len], idx0[:, :prefix_len])
    assert torch.equal(idx_packed[:, prefix_len:b0_end], idx0[:, prefix_len:])
    assert torch.equal(idx_packed[:, b0_end:], idx1[:, prefix_len:])
    torch.testing.assert_close(w_packed[:, prefix_len:b0_end], w0[:, prefix_len:])
    torch.testing.assert_close(w_packed[:, b0_end:], w1[:, prefix_len:])


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("gating", ["softmax", "sigmoid", "topk_softmax"])
def test_emo_recompute_reuse_matches_recomputed(causal: bool, gating: str):
    torch.manual_seed(118)
    choosing_again = _emo_router(reuse=False, causal=causal, gating=gating)
    reusing = deepcopy(choosing_again)
    reusing.emo = replace(choosing_again.emo, reuse_routing_in_recompute=True)
    tokens = torch.tensor([[1, 2, 0, 3, 4, 0, 5, 6], [1, 0, 2, 3, 4, 5, 6, 7]])
    segments = ops.segment_ids_from_eos(tokens, 0)
    source = torch.randn(2, 8, 8)

    expected = _checkpointed_step(choosing_again, source, segments)
    actual = _checkpointed_step(reusing, source, segments)

    assert choosing_again.recompute_routing_reuses == 0
    assert reusing.recompute_routing_reuses == 1
    torch.testing.assert_close(actual[:4], expected[:4], rtol=0, atol=0)
    for seen in (expected[4], actual[4]):
        assert len(seen) == 2
        torch.testing.assert_close(seen[1], seen[0], rtol=0, atol=0)


def test_emo_recompute_reuses_own_forward_routing():
    torch.manual_seed(118)
    choosing_again = _emo_router(reuse=False, causal=True)
    reusing = deepcopy(choosing_again)
    reusing.emo = replace(choosing_again.emo, reuse_routing_in_recompute=True)
    first = ops.segment_ids_from_eos(torch.tensor([[1, 2, 0, 3, 4, 0, 5, 6]]), 0)
    second = ops.segment_ids_from_eos(torch.tensor([[1, 0, 2, 3, 0, 4, 0, 5]]), 0)
    source = torch.randn(1, 8, 8)

    results = []
    for router in (choosing_again, reusing):
        x = source.clone().requires_grad_()
        torch.manual_seed(209)
        outputs = [
            checkpoint(
                lambda x, s=s: router(x, False, segment_ids=s)[0],
                x,
                use_reentrant=False,
                preserve_rng_state=True,
            )
            for s in (first, second)
        ]
        (outputs[0].square().sum() + outputs[1].sum()).backward()
        results.append((outputs[0].detach(), outputs[1].detach(), x.grad, router.weight.grad))

    assert reusing.recompute_routing_reuses <= 1
    assert reusing._forward_routing is None
    torch.testing.assert_close(results[1], results[0], rtol=0, atol=0)


def test_emo_routing_cached_only_in_training():
    router = _emo_router(reuse=True, causal=True)
    segments = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2]])
    x = torch.randn(1, 8, 8)

    router.eval()
    router(x, False, segment_ids=segments)
    assert router._forward_routing is None

    router.train()
    router(x, False, segment_ids=segments)
    assert router._forward_routing is not None
    # A second non-recompute forward replaces the cached entry rather than reusing it.
    _, indices, _, _ = router(x, False, segment_ids=segments)
    assert router.recompute_routing_reuses == 0
    assert router._forward_routing is not None and router._forward_routing[1] is not indices
    torch.testing.assert_close(router._forward_routing[1], indices, rtol=0, atol=0)


@pytest.mark.parametrize("causal_pool", [False, True])
def test_emo_router_token_mask_excludes_padding_from_pools_and_aux_loss(causal_pool):
    torch.manual_seed(13)
    router = _emo_router(
        causal=causal_pool,
        min_pool=4,
        max_pool=4,
        eval_pool=4,
        lb_loss_weight=0.05,
        z_loss_weight=0.01,
    )
    x_valid = torch.randn(1, 5, 8, requires_grad=True)
    x_pad = torch.randn(1, 3, 8) * 15.0
    x_full = torch.cat([x_valid.detach(), x_pad], dim=1).requires_grad_(True)
    # Keep padding in segment 0 to verify pool scores also ignore masked tokens.
    seg_valid = torch.zeros((1, 5), dtype=torch.long)
    seg_full = torch.zeros((1, 8), dtype=torch.long)
    token_mask = torch.tensor([[True, True, True, True, True, False, False, False]])

    w_ref, idx_ref, _, aux_ref = router(x_valid, False, loss_div_factor=5.0, segment_ids=seg_valid)
    loss_ref = router.compute_aux_loss(*aux_ref)
    assert loss_ref is not None
    loss_ref.backward()
    ref_lb = router.load_balancing_loss.clone()
    ref_hist = router.batch_size_per_expert.clone()

    router.reset_metrics()
    router.zero_grad()

    w_full, idx_full, dispatch_counts, aux_full = router(
        x_full, False, loss_div_factor=5.0, segment_ids=seg_full, token_mask=token_mask
    )
    assert dispatch_counts.sum().item() == 8 * 2
    assert aux_full.batch_size_per_expert.sum().item() == 5 * 2
    loss_full = router.compute_aux_loss(*aux_full)
    assert loss_full is not None
    loss_full.backward()

    torch.testing.assert_close(idx_full[:, :5], idx_ref)
    torch.testing.assert_close(w_full[:, :5], w_ref)
    torch.testing.assert_close(loss_full, loss_ref)
    torch.testing.assert_close(router.load_balancing_loss, ref_lb)
    torch.testing.assert_close(router.batch_size_per_expert, ref_hist)
    torch.testing.assert_close(x_full.grad[:, 5:], torch.zeros_like(x_full.grad[:, 5:]))


@pytest.mark.parametrize("causal_pool", [True, False])
def test_emo_router_branch_prefix_end_matches_separate_documents(causal_pool: bool) -> None:
    torch.manual_seed(17)
    router = _emo_router(
        causal=causal_pool,
        min_pool=4,
        max_pool=4,
        eval_pool=4,
        lb_loss_weight=0.0,
        z_loss_weight=0.0,
        train=False,
    )

    x_p = torch.randn(1, 4, 8)
    x_b0 = torch.randn(1, 3, 8)
    x_b1 = torch.randn(1, 5, 8)
    x_packed = torch.cat([x_p, x_b0, x_b1], dim=1)
    seg = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2]])
    prefix_end = torch.tensor([[-1, -1, -1, -1, 3, 3, 3, 3, 3, 3, 3, 3]])

    with torch.no_grad():
        w_packed, idx_packed, _, _ = router(
            x_packed, False, segment_ids=seg, branch_prefix_end=prefix_end
        )
        w0, idx0, _, _ = router(
            torch.cat([x_p, x_b0], dim=1), False, segment_ids=torch.zeros((1, 7), dtype=torch.long)
        )
        w1, idx1, _, _ = router(
            torch.cat([x_p, x_b1], dim=1), False, segment_ids=torch.zeros((1, 9), dtype=torch.long)
        )
    _assert_branch_parity(w_packed, idx_packed, w0, idx0, w1, idx1, prefix_len=4, b0_len=3)


@pytest.mark.parametrize("causal_pool", [True, False])
def test_emo_router_branch_inherits_prefix_pool_size_in_training(causal_pool: bool) -> None:
    torch.manual_seed(31)
    router = _emo_router(
        causal=causal_pool,
        min_pool=2,
        max_pool=8,
        eval_pool=4,
        lb_loss_weight=0.0,
        z_loss_weight=0.0,
    )

    # Row: example 0 = prefix [0..3], branch 0 [4..6], branch 1 [7..11]; example 1 = [12..15].
    seg = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3]])
    prefix_end = torch.tensor([[-1, -1, -1, -1, 3, 3, 3, 3, 3, 3, 3, 3, -1, -1, -1, -1]])

    saw_distinct_examples = False
    for seed in range(20):
        torch.manual_seed(seed)
        pools = router._pool_sizes(seg, prefix_end)
        assert torch.all(pools[:, :12] == pools[:, 0:1])
        assert torch.all(pools[:, 12:] == pools[:, 12:13])
        if pools[0, 0].item() != pools[0, 12].item():
            saw_distinct_examples = True
    assert saw_distinct_examples

    x_p = torch.randn(1, 4, 8)
    x_b0 = torch.randn(1, 3, 8)
    x_b1 = torch.randn(1, 5, 8)
    x_packed = torch.cat([x_p, x_b0, x_b1], dim=1)
    seg_br = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2]])
    pref_br = torch.tensor([[-1, -1, -1, -1, 3, 3, 3, 3, 3, 3, 3, 3]])

    draw_seed = None
    expected_pool = 0
    for candidate in range(100):
        torch.manual_seed(candidate)
        p = int(router._pool_sizes(seg_br, pref_br)[0, 0].item())
        if 2 <= p < router.num_experts:
            draw_seed = candidate
            expected_pool = p
            break
    assert draw_seed is not None and 2 <= expected_pool < router.num_experts

    torch.manual_seed(draw_seed)
    w_packed, idx_packed, _, _ = router(
        x_packed, False, segment_ids=seg_br, branch_prefix_end=pref_br
    )

    ref_router = _emo_router(
        causal=causal_pool,
        min_pool=expected_pool,
        max_pool=expected_pool,
        eval_pool=expected_pool,
        lb_loss_weight=0.0,
        z_loss_weight=0.0,
    )
    ref_router.load_state_dict(router.state_dict())
    w0, idx0, _, _ = ref_router(
        torch.cat([x_p, x_b0], dim=1), False, segment_ids=torch.zeros((1, 7), dtype=torch.long)
    )
    w1, idx1, _, _ = ref_router(
        torch.cat([x_p, x_b1], dim=1), False, segment_ids=torch.zeros((1, 9), dtype=torch.long)
    )
    _assert_branch_parity(
        w_packed, idx_packed, w0, idx0, w1, idx1, prefix_len=4, b0_len=3, check_prefix=True
    )
