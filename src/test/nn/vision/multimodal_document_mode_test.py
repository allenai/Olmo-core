"""
Document mode and hybrid branching of :class:`~olmo_core.nn.vision.MultimodalLM`: recurrent
sequence mixers (KDA) isolate packed examples through ``doc_lens`` boundaries (and two-pass
branch plans for prefix-shared sibling branches), while attention layers dual-dispatch to
FlexAttention / dense SDPA when bidirectional image spans or sibling branches require masks.
"""

from typing import Optional
from unittest.mock import Mock

import pytest
import torch

import olmo_core.nn.attention as attention_mod
from olmo_core.config import DType
from olmo_core.data.multimodal.sequence_builder import (
    ATTEND_ALL_SUBSEGMENT_ID,
    build_branched_sequence,
    build_packed_sequence,
)
from olmo_core.nn.attention import AttentionBackendName, AttentionConfig, AttentionType
from olmo_core.nn.attention.base import SequenceMixer
from olmo_core.nn.attention.kda import KimiDeltaAttentionConfig
from olmo_core.nn.ddp.block import OLMoDDPTransformerBlockConfig
from olmo_core.nn.layer_norm import LayerNormConfig, LayerNormType
from olmo_core.nn.lm_head import LMHeadConfig
from olmo_core.nn.moe.emo import EmoRouterConfig
from olmo_core.nn.moe.v2.routed_experts import RoutedExpertsConfig
from olmo_core.nn.moe.v2.router import MoERouterConfigV2
from olmo_core.nn.moe.v2.shared_experts import SharedExpertsConfig
from olmo_core.nn.transformer import (
    OLMoDDPModelConfig,
    TransformerBlockType,
    TransformerType,
)
from olmo_core.nn.vision import (
    MultimodalLMConfig,
    MultimodalOLMoDDPModel,
    VisionConnectorConfig,
    VisionEncoderConfig,
    VisionEncoderType,
)
from olmo_core.nn.vision.branching import (
    build_emo_branch_metadata,
    build_kda_branch_plan,
    has_sibling_branches,
)
from olmo_core.nn.vision.multimodal import (
    document_lengths_from_example_ids,
    image_span_ids_from_token_types,
)
from olmo_core.testing import requires_gpu

_D_MODEL = 16
_VOCAB = 64


def _block_config(
    mixer,
    *,
    d_model: int = _D_MODEL,
    dtype: DType = DType.float32,
    with_emo: bool = False,
) -> OLMoDDPTransformerBlockConfig:
    layer_norm = LayerNormConfig(name=LayerNormType.rms, eps=1e-6, bias=False, dtype=dtype)
    routed_experts = None
    routed_router = None
    if with_emo:
        routed_experts = RoutedExpertsConfig(
            d_model=d_model, hidden_size=d_model, num_experts=8, bias=False, dtype=dtype
        )
        routed_router = MoERouterConfigV2(
            d_model=d_model,
            num_experts=8,
            top_k=2,
            lb_loss_weight=0.0,
            z_loss_weight=0.0,
            dtype=dtype,
            emo=EmoRouterConfig(
                min_document_expert_pool=4,
                max_document_expert_pool=4,
                eval_document_expert_pool=4,
                causal_pool=True,
                eos_token_id=0,
            ),
        )
    return OLMoDDPTransformerBlockConfig(
        name=TransformerBlockType.moe_fused_v2,
        sequence_mixer=mixer,
        layer_norm=layer_norm,
        routed_experts=routed_experts,
        routed_experts_router=routed_router,
        shared_experts=SharedExpertsConfig(
            d_model=d_model, hidden_size=2 * d_model, num_experts=1, bias=False, dtype=dtype
        ),
        shared_experts_router=None,
    )


def _lm_config(
    mixer,
    *,
    d_model: int = _D_MODEL,
    dtype: DType = DType.float32,
    with_emo: bool = False,
    block_overrides: Optional[dict[int, OLMoDDPTransformerBlockConfig]] = None,
    recompute_each_block: bool = False,
    embedding_norm: bool = False,
) -> OLMoDDPModelConfig:
    emb_norm = (
        LayerNormConfig(name=LayerNormType.rms, eps=1e-6, bias=False, dtype=dtype)
        if embedding_norm
        else None
    )
    return OLMoDDPModelConfig(
        name=TransformerType.moe_fused_v2,
        d_model=d_model,
        vocab_size=_VOCAB,
        n_layers=2,
        lm_head=LMHeadConfig(bias=False, dtype=dtype),
        block=_block_config(mixer, d_model=d_model, dtype=dtype, with_emo=with_emo),
        block_overrides=block_overrides,
        embedding_norm=emb_norm,
        recompute_each_block=recompute_each_block,
        recompute_all_blocks_by_chunk=False,
    )


def _attention_mixer() -> AttentionConfig:
    return AttentionConfig(
        name=AttentionType.default,
        n_heads=2,
        n_kv_heads=2,
        bias=False,
        backend=AttentionBackendName.torch,
        dtype=DType.float32,
    )


def _multimodal_config(
    mixer,
    *,
    d_model: int = _D_MODEL,
    dtype: DType = DType.float32,
    with_emo: bool = False,
    block_overrides: Optional[dict[int, OLMoDDPTransformerBlockConfig]] = None,
    recompute_each_block: bool = False,
    embedding_norm: bool = False,
) -> MultimodalLMConfig:
    vision = VisionEncoderConfig(
        name=VisionEncoderType.openai,
        image_default_input_size=(28, 28),
        image_patch_size=14,
        image_emb_dim=32,
        image_num_heads=2,
        image_num_key_value_heads=2,
        image_num_layers=2,
        image_head_dim=16,
        image_mlp_dim=64,
        image_num_pos=5,
        image_norm_eps=1e-5,
        dtype=dtype,
    )
    return MultimodalLMConfig(
        lm=_lm_config(
            mixer,
            d_model=d_model,
            dtype=dtype,
            with_emo=with_emo,
            block_overrides=block_overrides,
            recompute_each_block=recompute_each_block,
            embedding_norm=embedding_norm,
        ),
        vision=vision,
        connector=VisionConnectorConfig.from_vision_encoder(vision, output_dim=d_model),
        image_patch_token_id=1,
    )


def _pack_branched_and_doc(
    P: torch.Tensor, B0: torch.Tensor, B1: torch.Tensor, D1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    p, b0, b1, d1 = P.shape[1], B0.shape[1], B1.shape[1], D1.shape[1]
    device = P.device
    packed_ids = torch.cat([P, B0, B1, D1], dim=1)
    packed_eid = torch.tensor([[0] * (p + b0 + b1) + [1] * d1], device=device)
    packed_sub = torch.tensor(
        [[ATTEND_ALL_SUBSEGMENT_ID] * p + [0] * b0 + [1] * b1 + [0] * d1], device=device
    )
    packed_pos = torch.tensor(
        [list(range(p)) + list(range(p, p + b0)) + list(range(p, p + b1)) + list(range(d1))],
        device=device,
    )
    return packed_ids, packed_eid, packed_sub, packed_pos


def _assert_branch_outputs_match(
    out_p: torch.Tensor,
    ref_0: torch.Tensor,
    ref_1: torch.Tensor,
    ref_d: torch.Tensor,
    *,
    p: int,
    b0: int,
    b1: int,
    atol: float,
    rtol: float,
) -> None:
    torch.testing.assert_close(out_p[:, :p], ref_0[:, :p], atol=atol, rtol=rtol)
    torch.testing.assert_close(out_p[:, p : p + b0], ref_0[:, p:], atol=atol, rtol=rtol)
    torch.testing.assert_close(out_p[:, p + b0 : p + b0 + b1], ref_1[:, p:], atol=atol, rtol=rtol)
    torch.testing.assert_close(out_p[:, p + b0 + b1 :], ref_d, atol=atol, rtol=rtol)


def _attention_model(init_device: str = "cpu") -> MultimodalOLMoDDPModel:
    torch.manual_seed(0)
    model = MultimodalOLMoDDPModel(_multimodal_config(_attention_mixer()), init_device=init_device)
    model.init_weights(max_seq_len=64, device=torch.device(init_device))
    model.eval()
    return model


def test_document_lengths_follow_contiguous_example_runs():
    example_ids = torch.tensor([[0, 0, 0, 1, 1, -1, -1, -1], [0, 0, 0, 0, 0, 0, 0, 0]])
    doc_lens, max_doc_lens = document_lengths_from_example_ids(example_ids)
    assert doc_lens.tolist() == [[3, 2, 3], [8, 0, 0]]
    assert doc_lens.dtype == torch.int32
    assert max_doc_lens == [3, 8]
    assert doc_lens.sum(dim=1).tolist() == [8, 8]


def test_attention_only_language_models_keep_the_mask_path():
    model = _attention_model()
    assert not model.uses_document_boundaries()
    lm_forward = Mock(wraps=model.lm.forward)
    model.lm.forward = lm_forward  # type: ignore[method-assign]
    input_ids = torch.randint(2, _VOCAB, (1, 8))
    example_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    with torch.no_grad():
        model(input_ids, example_ids=example_ids)
    kwargs = lm_forward.call_args.kwargs
    assert kwargs["and_mask"] is not None and kwargs["and_mask"].shape == (1, 1, 8, 8)
    assert "doc_lens" not in kwargs and "max_doc_lens" not in kwargs


def test_recurrent_language_models_are_detected():
    kda = KimiDeltaAttentionConfig(n_heads=2, head_dim=8, dtype=DType.float32)
    model = MultimodalOLMoDDPModel(_multimodal_config(kda), init_device="meta")
    assert model.uses_document_boundaries()


def test_document_mode_sends_boundaries_and_no_masks_or_positions():
    # The torch attention backend takes no document boundaries, so only the LM call is checked.
    model = _attention_model()
    model._document_mode = True
    lm_forward = Mock(return_value=torch.zeros(2, 8, _VOCAB))
    model.lm.forward = lm_forward  # type: ignore[method-assign]
    input_ids = torch.randint(2, _VOCAB, (2, 8))
    example_ids = torch.tensor([[0, 0, 0, 1, 1, 1, -1, -1], [0, 0, 0, 0, 0, 0, 0, 0]])
    position_ids = torch.arange(8).repeat(2, 1)
    with torch.no_grad():
        model(input_ids, example_ids=example_ids, position_ids=position_ids)
    kwargs = lm_forward.call_args.kwargs
    assert kwargs["and_mask"] is None and kwargs["or_mask"] is None
    assert kwargs["flex_attn_block_mask"] is None and kwargs["position_ids"] is None
    assert kwargs["doc_lens"].tolist() == [[3, 3, 2], [8, 0, 0]]
    assert kwargs["max_doc_lens"] == [3, 8]


def test_document_mode_treats_an_unpacked_batch_as_one_document_per_row():
    model = _attention_model()
    model._document_mode = True
    lm_forward = Mock(return_value=torch.zeros(3, 6, _VOCAB))
    model.lm.forward = lm_forward  # type: ignore[method-assign]
    with torch.no_grad():
        model(torch.randint(2, _VOCAB, (3, 6)))
    kwargs = lm_forward.call_args.kwargs
    assert kwargs["doc_lens"].tolist() == [[6], [6], [6]] and kwargs["max_doc_lens"] == [6, 6, 6]


@pytest.mark.gpu
def test_document_mode_isolates_packed_examples_through_kda():
    pytest.importorskip("fla")
    if not torch.cuda.is_available():
        pytest.skip("KDA kernels need a GPU")
    torch.manual_seed(0)
    kda = KimiDeltaAttentionConfig(n_heads=2, head_dim=8, dtype=DType.float32)
    model = MultimodalOLMoDDPModel(_multimodal_config(kda), init_device="cuda")
    model.init_weights(max_seq_len=64, device=torch.device("cuda"))
    model.eval()
    assert model.uses_document_boundaries()
    a = torch.randint(2, _VOCAB, (1, 40), device="cuda")
    b = torch.randint(2, _VOCAB, (1, 24), device="cuda")
    packed = torch.cat([a, b], dim=1)
    example_ids = torch.tensor([[0] * 40 + [1] * 24], device="cuda")
    with torch.no_grad():
        alone = model(b)
        packed_logits = model(packed, example_ids=example_ids)[:, 40:]
        leaked = model(packed)[:, 40:]  # one document: state carries over from example A
    # The tiny model's logits are about 5e-3 in size and its state carries little over, so the
    # bounds are relative to them: isolation is exact up to rounding, while the unisolated
    # packing measurably leaks (about 0.5% of the logits' scale on a B300).
    scale = float(alone.abs().max())
    isolation_error = float((packed_logits - alone).abs().max())
    leak = float((leaked - alone).abs().max())
    assert isolation_error <= 1e-4 * scale, (isolation_error, scale)
    assert leak > 1e-3 * scale and leak > 10 * isolation_error, (leak, isolation_error, scale)


def test_document_mode_accepts_packer_subsegment_ids_without_branches():
    # The packer always emits ``subsegment_ids``: a constant id per branch-free example (and the
    # ATTEND_ALL prefix id plus one branch id for a single-annotation example), which carries
    # nothing beyond the example boundaries; the first bridge smoke tripped on exactly this.
    assert not has_sibling_branches(
        torch.tensor([[0, 0, 0, 1, 1, 1]]), torch.tensor([[0, 0, 0, 1, 1, 1]])
    )
    assert not has_sibling_branches(torch.tensor([[10000, 10000, 5, 5, 5, 5]]))
    assert has_sibling_branches(torch.tensor([[10000, 10000, 1, 1, 2, 2]]))
    assert has_sibling_branches(
        torch.tensor([[0, 0, 1, 1, 7, 7]]), torch.tensor([[0, 0, 0, 0, 1, 1]])
    )
    model = _attention_model()
    model._document_mode = True
    lm_forward = Mock(return_value=torch.zeros(1, 6, _VOCAB))
    model.lm.forward = lm_forward  # type: ignore[method-assign]
    input_ids = torch.randint(2, _VOCAB, (1, 6))
    with torch.no_grad():
        model(
            input_ids,
            subsegment_ids=torch.tensor([[0, 0, 0, 1, 1, 1]]),
            example_ids=torch.tensor([[0, 0, 0, 1, 1, 1]]),
            position_ids=torch.tensor([[0, 1, 2, 0, 1, 2]]),  # the packer always sends these
        )
    kwargs = lm_forward.call_args.kwargs
    assert kwargs["doc_lens"].tolist() == [[3, 3]] and kwargs["and_mask"] is None
    assert kwargs["position_ids"] is None


def test_document_mode_rejects_sibling_branch_packing():
    class _UnsupportedMixer(SequenceMixer):
        def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
            del kwargs
            return x

    # 1. Non-KDA recurrent mixers reject both prefixed and prefixless sibling branches.
    model = _attention_model()
    model._document_mode = True
    model.lm.blocks["0"].attention = _UnsupportedMixer()  # type: ignore[assignment]
    model._lm_structure_cache = None
    input_ids = torch.randint(2, _VOCAB, (1, 6))
    for sub in (
        torch.tensor([[0, 0, 1, 1, 2, 2]]),
        torch.tensor([[ATTEND_ALL_SUBSEGMENT_ID, ATTEND_ALL_SUBSEGMENT_ID, 0, 0, 1, 1]]),
    ):
        with pytest.raises(ValueError, match="only supported for KimiDeltaAttention"):
            model(input_ids, subsegment_ids=sub, position_ids=torch.tensor([[0, 1, 0, 1, 0, 1]]))

    # 2. Malformed subsegment layouts (non-contiguous, descending, mid-example ATTEND_ALL,
    #    or branch IDs >= ATTEND_ALL_SUBSEGMENT_ID) are rejected.
    attn_model = _attention_model()
    attn_model._document_mode = True
    for bad_sub in (
        torch.tensor([[0, 0, 1, 1, 0, 0]]),
        torch.tensor([[1, 1, 0, 0, 0, 0]]),
        torch.tensor([[0, 0, ATTEND_ALL_SUBSEGMENT_ID, 1, 1, 1]]),
        torch.tensor(
            [
                [
                    ATTEND_ALL_SUBSEGMENT_ID,
                    ATTEND_ALL_SUBSEGMENT_ID + 1,
                    ATTEND_ALL_SUBSEGMENT_ID + 2,
                ]
                * 2
            ]
        ),
    ):
        with pytest.raises(ValueError, match="Sibling-branch packing"):
            attn_model(
                input_ids,
                subsegment_ids=bad_sub,
                position_ids=torch.tensor([[0, 1, 0, 1, 0, 1]]),
            )


def test_boundaries_off_for_a_recurrent_lm_sends_nothing_to_mask():
    # An attention model stands in for the LM; the recurrent check is forced, as the config
    # would do for a KDA LM with ``document_mode=False``.
    model = _attention_model()
    model._document_mode = False
    model._recurrent_mixers = True
    assert not model.uses_document_boundaries()
    lm_forward = Mock(wraps=model.lm.forward)
    model.lm.forward = lm_forward  # type: ignore[method-assign]
    input_ids = torch.randint(2, _VOCAB, (1, 8))
    example_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])
    with torch.no_grad():
        model(input_ids, example_ids=example_ids, position_ids=torch.arange(8)[None])
    kwargs = lm_forward.call_args.kwargs
    assert kwargs["and_mask"] is None and kwargs["or_mask"] is None
    assert kwargs["position_ids"] is None
    assert "doc_lens" not in kwargs and "max_doc_lens" not in kwargs


def test_config_decides_document_mode():
    kda = KimiDeltaAttentionConfig(n_heads=2, head_dim=8, dtype=DType.float32)
    config = _multimodal_config(kda)
    config.document_mode = False
    model = MultimodalOLMoDDPModel(config, init_device="meta")
    assert model.has_recurrent_mixers() and not model.uses_document_boundaries()


def test_build_kda_branch_plan_handles_short_prefix_and_unbranched_mix():
    # Row 0: branched ex 0 with short prefix (len 2 < conv_tail_len=3) + 2 branches + pad
    # Row 1: unbranched ex 0 (len 8)
    sub = torch.tensor(
        [
            [ATTEND_ALL_SUBSEGMENT_ID, ATTEND_ALL_SUBSEGMENT_ID, 0, 0, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ]
    )
    eid = torch.tensor([[0, 0, 0, 0, 0, 0, 0, -1], [0, 0, 0, 0, 0, 0, 0, 0]])
    res = build_kda_branch_plan(sub, eid, conv_tail_len=3, device=torch.device("cpu"))
    assert res is not None
    plan, emo_seg, emo_prefix_end = res
    assert plan.needs_conv_zero_pad is True
    assert plan.root_cu_seqlens.tolist() == [0, 2, 3, 11]
    assert plan.branch_cu_seqlens.tolist() == [0, 2, 5]
    assert plan.branch_parent_root_idx.tolist() == [0, 0]
    # Short prefix (indices 0, 1) left-padded with sentinel T=16 for conv_tail_len=3.
    assert plan.branch_conv_gather_idx.tolist() == [16, 0, 1, 2, 3, 16, 0, 1, 4, 5, 6]
    assert plan.branch_conv_cu_seqlens.tolist() == [0, 5, 11]
    assert plan.branch_conv_keep_idx.tolist() == [3, 4, 8, 9, 10]
    assert emo_prefix_end[0].tolist() == [-1, -1, 1, 1, 1, 1, 1, -1]
    assert emo_prefix_end[1].tolist() == [-1] * 8
    assert emo_seg[0].tolist() == [0, 0, 1, 1, 2, 2, 2, 3]


def test_prefixless_sibling_branches_plan_emo_and_image_spans():
    # Both real sequence_builder edge cases emit multi-branch subsegment_ids with no ATTEND_ALL run.
    seq_packed = build_packed_sequence([5], [[6, 7], [8, 9, 10]], eos_id=0)
    seq_branched = build_branched_sequence([], [([5, 6], [7]), ([8, 9], [10, 11])], eos_id=0)
    for seq, expected_cu, expected_seg in (
        (seq_packed, [0, 3, 7], [0, 0, 0, 1, 1, 1, 1]),
        (seq_branched, [0, 3, 7], [0, 0, 0, 1, 1, 1, 1]),
    ):
        sub = torch.as_tensor(seq["subsegment_ids"])[None]
        assert ATTEND_ALL_SUBSEGMENT_ID not in sub.tolist()[0]
        assert has_sibling_branches(sub)

        res = build_kda_branch_plan(sub, None, conv_tail_len=3, device=torch.device("cpu"))
        assert res is not None
        plan, emo_seg, emo_prefix_end = res
        assert plan.branch_gather_idx.numel() == 0
        assert plan.root_cu_seqlens.tolist() == expected_cu
        assert plan.inv_perm.tolist() == list(range(sub.shape[1]))
        assert emo_seg[0].tolist() == expected_seg
        assert emo_prefix_end[0].tolist() == [-1] * sub.shape[1]

        emo_meta = build_emo_branch_metadata(sub, None, device=torch.device("cpu"))
        assert emo_meta is not None
        assert torch.equal(emo_meta[0], emo_seg)
        assert torch.equal(emo_meta[1], emo_prefix_end)

    # Mixed batch: row 0 has a prefixed branched example + prefixless branched example; row 1 is unbranched.
    sub_mix = torch.tensor(
        [
            [ATTEND_ALL_SUBSEGMENT_ID, ATTEND_ALL_SUBSEGMENT_ID, 0, 0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ]
    )
    eid_mix = torch.tensor(
        [
            [0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ]
    )
    res_mix = build_kda_branch_plan(sub_mix, eid_mix, conv_tail_len=3, device=torch.device("cpu"))
    assert res_mix is not None
    plan_mix, seg_mix, pref_mix = res_mix
    # Roots: ex0 prefix (2), ex1 b0 (2), ex1 b1 (2), row1 unbranched (10).
    assert plan_mix.root_cu_seqlens.tolist() == [0, 2, 4, 6, 16]
    assert plan_mix.branch_cu_seqlens.tolist() == [0, 2, 4]
    assert plan_mix.branch_parent_root_idx.tolist() == [0, 0]
    assert seg_mix[0].tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert pref_mix[0].tolist() == [-1, -1, 1, 1, 1, 1, -1, -1, -1, -1]
    assert seg_mix[1].tolist() == [0] * 10
    assert pref_mix[1].tolist() == [-1] * 10

    # Adjacent image tokens across sibling branches stay in separate bidirectional spans (no leak).
    tt = torch.tensor([[1, 1, 1, 1]])
    eid = torch.tensor([[0, 0, 0, 0]])
    sub_img = torch.tensor([[0, 0, 1, 1]])
    assert image_span_ids_from_token_types(tt, eid, sub_img).tolist() == [[1, 1, 2, 2]]
    model = _attention_model()
    ids = torch.tensor([[2, 3, 4, 5]])
    pos = torch.tensor([[0, 1, 0, 1]])
    with torch.no_grad():
        base = model(
            ids, token_type_ids=tt, subsegment_ids=sub_img, position_ids=pos, example_ids=eid
        )
        ids_pert = ids.clone()
        ids_pert[0, 2:] = torch.tensor([10, 11])
        pert = model(
            ids_pert, token_type_ids=tt, subsegment_ids=sub_img, position_ids=pos, example_ids=eid
        )
    torch.testing.assert_close(pert[:, :2], base[:, :2], atol=0.0, rtol=0.0)


def test_embed_and_splice_matches_forward_embeddings():
    model = _attention_model()
    ids = torch.tensor([[2, 1, 1, 3, 4, 5]])
    feats = torch.randn(2, _D_MODEL)
    h_direct = model.embed_and_splice(ids, feats)
    lm_forward = Mock(wraps=model.lm.forward)
    model.lm.forward = lm_forward  # type: ignore[method-assign]
    with torch.no_grad():
        model(ids, encoded_image_features=feats)
    torch.testing.assert_close(lm_forward.call_args.kwargs["input_embeddings"], h_direct)


@requires_gpu
def test_hybrid_kda_attn_bidirectional_image_and_prefix_shared_branching(monkeypatch):
    """Hybrid KDA + Full-Attention + Causal EMO: verify native FlashAttention on text-only,
    per-image bidirectional attention, and forward/backward parity for prefix-shared branches."""
    pytest.importorskip("fla")
    device = torch.device("cuda")
    D = 64
    kda_mixer = KimiDeltaAttentionConfig(n_heads=2, head_dim=32, dtype=DType.bfloat16)
    attn_mixer = AttentionConfig(
        name=AttentionType.default,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        bias=False,
        backend=AttentionBackendName.flash_2,
        scalable_softmax=True,
        dtype=DType.bfloat16,
    )
    cfg = _multimodal_config(
        kda_mixer,
        d_model=D,
        dtype=DType.bfloat16,
        with_emo=True,
        block_overrides={
            1: _block_config(attn_mixer, d_model=D, dtype=DType.bfloat16, with_emo=True)
        },
        recompute_each_block=True,
        embedding_norm=True,
    )
    torch.manual_seed(0)
    model = MultimodalOLMoDDPModel(cfg, init_device="cuda")
    model.init_weights(max_seq_len=128, device=device)
    model.eval()

    # 1. Text-only batch stays on native FlashAttention (FlexAttention fallback is not called).
    flex_spy = Mock(wraps=attention_mod.run_flex_attention)
    monkeypatch.setattr(attention_mod, "run_flex_attention", flex_spy)
    ids_t = torch.randint(2, _VOCAB, (1, 32), device=device)
    with torch.no_grad():
        model(ids_t, token_type_ids=torch.zeros_like(ids_t))
    assert flex_spy.call_count == 0

    # 2. Per-image bidirectional attention within each page without cross-page leak.
    ids_m = torch.randint(2, _VOCAB, (1, 32), device=device)
    tt_m = torch.zeros_like(ids_m)
    tt_m[0, 2:8] = 1
    tt_m[0, 12:18] = 1
    with torch.no_grad():
        base = model(ids_m, token_type_ids=tt_m)
        assert flex_spy.call_count > 0
        monkeypatch.undo()
        ids_p1 = ids_m.clone()
        ids_p1[0, 7] = (ids_p1[0, 7] + 3) % (_VOCAB - 2) + 2
        assert (model(ids_p1, token_type_ids=tt_m)[0, 2] - base[0, 2]).abs().max() > 1e-4
        ids_p2 = ids_m.clone()
        ids_p2[0, 15] = (ids_p2[0, 15] + 3) % (_VOCAB - 2) + 2
        assert (model(ids_p2, token_type_ids=tt_m)[0, 2:8] - base[0, 2:8]).abs().max() == 0.0

    # 3. Prefix-shared branching matches separate isolated documents in forward & backward.
    P = torch.randint(2, _VOCAB, (1, 10), device=device)
    B0 = torch.randint(2, _VOCAB, (1, 6), device=device)
    B1 = torch.randint(2, _VOCAB, (1, 8), device=device)
    D1 = torch.randint(2, _VOCAB, (1, 8), device=device)
    tt_P = torch.zeros_like(P)
    tt_P[0, 2:7] = 1
    tt_B0, tt_B1 = torch.zeros_like(B0), torch.zeros_like(B1)
    tt_D1 = torch.zeros_like(D1)
    tt_D1[0, 1:4] = 1

    packed_ids, packed_eid, packed_sub, packed_pos = _pack_branched_and_doc(P, B0, B1, D1)
    packed_tt = torch.cat([tt_P, tt_B0, tt_B1, tt_D1], dim=1)
    with torch.no_grad():
        out_p = model(
            packed_ids,
            token_type_ids=packed_tt,
            subsegment_ids=packed_sub,
            position_ids=packed_pos,
            example_ids=packed_eid,
        )
        ref_0 = model(torch.cat([P, B0], dim=1), token_type_ids=torch.cat([tt_P, tt_B0], dim=1))
        ref_1 = model(torch.cat([P, B1], dim=1), token_type_ids=torch.cat([tt_P, tt_B1], dim=1))
        ref_d = model(D1, token_type_ids=tt_D1)
    _assert_branch_outputs_match(out_p, ref_0, ref_1, ref_d, p=10, b0=6, b1=8, atol=5e-3, rtol=5e-3)

    # Backward gradient equivalence (loss only on branches & D1; prefix grad flows through both).
    model.train()
    torch.manual_seed(9)
    w0, w1, wd = (
        torch.randn_like(ref_0[:, 10:]),
        torch.randn_like(ref_1[:, 10:]),
        torch.randn_like(ref_d),
    )
    model.zero_grad()
    out_tr = model(
        packed_ids,
        token_type_ids=packed_tt,
        subsegment_ids=packed_sub,
        position_ids=packed_pos,
        example_ids=packed_eid,
    )
    (
        (out_tr[:, 10:16] * w0).sum() + (out_tr[:, 16:24] * w1).sum() + (out_tr[:, 24:] * wd).sum()
    ).backward()
    grads_b = {
        n: p.grad.detach().clone() for n, p in model.lm.named_parameters() if p.grad is not None
    }

    model.zero_grad()
    for seq_i, tt_i, w_i, st in [
        (torch.cat([P, B0], dim=1), torch.cat([tt_P, tt_B0], dim=1), w0, 10),
        (torch.cat([P, B1], dim=1), torch.cat([tt_P, tt_B1], dim=1), w1, 10),
        (D1, tt_D1, wd, 0),
    ]:
        (model(seq_i, token_type_ids=tt_i)[:, st:] * w_i).sum().backward()
    grads_s = {
        n: p.grad.detach().clone() for n, p in model.lm.named_parameters() if p.grad is not None
    }
    assert set(grads_b) == set(grads_s)
    for name, grad_b in grads_b.items():
        gb, gs = grad_b.float(), grads_s[name].float()
        assert (gb - gs).abs().max().item() <= 2e-2 * max(gs.abs().max().item(), 1e-4), name

    # 4a. All-prefixless sibling branches (1-token prefix in build_packed_sequence & empty prefix
    #     in build_branched_sequence): single-pass KDA + FlexAttention + Causal EMO match separate runs.
    model.eval()
    seq_1tok = build_packed_sequence([3], [[4, 5, 6, 7], [8, 9, 10, 11, 12]], eos_id=0)
    seq_empty = build_branched_sequence([], [([3, 4, 5], [6, 7]), ([8, 9], [10, 11, 12])], eos_id=0)
    for seq_pl, b0_len in ((seq_1tok, 5), (seq_empty, 5)):
        pl_ids = torch.as_tensor(seq_pl["input_ids"], device=device)[None]
        pl_sub = torch.as_tensor(seq_pl["subsegment_ids"], device=device)[None]
        pl_pos = torch.as_tensor(seq_pl["position_ids"], device=device)[None]
        pl_eid = torch.zeros_like(pl_ids)
        # Put image tokens adjacent across the branch boundary to verify span isolation too.
        pl_tt = torch.zeros_like(pl_ids)
        pl_tt[0, b0_len - 2 : b0_len + 2] = 1
        with torch.no_grad():
            out_pl = model(
                pl_ids,
                token_type_ids=pl_tt,
                subsegment_ids=pl_sub,
                position_ids=pl_pos,
                example_ids=pl_eid,
            )
            ref_pl0 = model(pl_ids[:, :b0_len], token_type_ids=pl_tt[:, :b0_len])
            ref_pl1 = model(pl_ids[:, b0_len:], token_type_ids=pl_tt[:, b0_len:])
        torch.testing.assert_close(out_pl[:, :b0_len], ref_pl0, atol=5e-3, rtol=5e-3)
        torch.testing.assert_close(out_pl[:, b0_len:], ref_pl1, atol=5e-3, rtol=5e-3)

    # Backward parity for all-prefixless single-pass KDA path.
    model.train()
    torch.manual_seed(11)
    pl_ids = torch.as_tensor(seq_1tok["input_ids"], device=device)[None]
    pl_sub = torch.as_tensor(seq_1tok["subsegment_ids"], device=device)[None]
    pl_pos = torch.as_tensor(seq_1tok["position_ids"], device=device)[None]
    pl_eid = torch.zeros_like(pl_ids)
    w_pl0 = torch.randn(1, 5, _VOCAB, device=device, dtype=torch.bfloat16)
    w_pl1 = torch.randn(1, 6, _VOCAB, device=device, dtype=torch.bfloat16)
    model.zero_grad()
    out_pl_tr = model(pl_ids, subsegment_ids=pl_sub, position_ids=pl_pos, example_ids=pl_eid)
    ((out_pl_tr[:, :5] * w_pl0).sum() + (out_pl_tr[:, 5:] * w_pl1).sum()).backward()
    grads_pl = {
        n: p.grad.detach().clone() for n, p in model.lm.named_parameters() if p.grad is not None
    }
    model.zero_grad()
    (model(pl_ids[:, :5]) * w_pl0).sum().backward()
    (model(pl_ids[:, 5:]) * w_pl1).sum().backward()
    grads_pl_ref = {
        n: p.grad.detach().clone() for n, p in model.lm.named_parameters() if p.grad is not None
    }
    assert set(grads_pl) == set(grads_pl_ref)
    for name, gp in grads_pl.items():
        g1, g2 = gp.float(), grads_pl_ref[name].float()
        assert (g1 - g2).abs().max().item() <= 2e-2 * max(g2.abs().max().item(), 1e-4), name

    # 4b. Mixed batch combining prefixed sibling branches and prefixless sibling branches.
    model.eval()
    C0 = torch.randint(2, _VOCAB, (1, 5), device=device)
    C1 = torch.randint(2, _VOCAB, (1, 6), device=device)
    mix_ids = torch.cat([P, B0, B1, C0, C1], dim=1)
    mix_eid = torch.tensor([[0] * 24 + [1] * 11], device=device)
    mix_sub = torch.tensor(
        [[ATTEND_ALL_SUBSEGMENT_ID] * 10 + [0] * 6 + [1] * 8 + [0] * 5 + [1] * 6], device=device
    )
    mix_pos = torch.tensor(
        [
            list(range(10))
            + list(range(10, 16))
            + list(range(10, 18))
            + list(range(5))
            + list(range(6))
        ],
        device=device,
    )
    with torch.no_grad():
        out_mix = model(mix_ids, subsegment_ids=mix_sub, position_ids=mix_pos, example_ids=mix_eid)
        ref_m0 = model(torch.cat([P, B0], dim=1))
        ref_m1 = model(torch.cat([P, B1], dim=1))
        ref_c0 = model(C0)
        ref_c1 = model(C1)
    torch.testing.assert_close(out_mix[:, :10], ref_m0[:, :10], atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(out_mix[:, 10:16], ref_m0[:, 10:], atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(out_mix[:, 16:24], ref_m1[:, 10:], atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(out_mix[:, 24:29], ref_c0, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(out_mix[:, 29:], ref_c1, atol=5e-3, rtol=5e-3)


def test_pure_attention_emo_sibling_branch_routing_matches_separate_documents():
    """Pure-attention EMO models route sibling branches via lightweight EMO metadata."""
    torch.manual_seed(7)
    cfg = _multimodal_config(_attention_mixer(), with_emo=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = cfg.build(init_device=str(device))
    model.eval()
    assert not model.uses_document_boundaries()
    assert model._has_emo_routers()

    P = torch.tensor([[1, 2, 3, 4]], device=device)
    B0 = torch.tensor([[5, 6, 7]], device=device)
    B1 = torch.tensor([[8, 9, 10, 11]], device=device)
    D1 = torch.tensor([[12, 13, 14]], device=device)
    packed_ids, packed_eid, packed_sub, packed_pos = _pack_branched_and_doc(P, B0, B1, D1)

    meta = build_emo_branch_metadata(packed_sub, packed_eid, device=device)
    assert meta is not None
    emo_seg, emo_prefix_end = meta
    assert emo_seg.tolist() == [[0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3]]
    assert emo_prefix_end.tolist() == [[-1, -1, -1, -1, 3, 3, 3, 3, 3, 3, 3, -1, -1, -1]]
    assert (
        build_emo_branch_metadata(torch.zeros_like(packed_sub), packed_eid, device=device) is None
    )

    if device.type == "cuda":
        with torch.no_grad():
            out_p = model(
                packed_ids,
                subsegment_ids=packed_sub,
                position_ids=packed_pos,
                example_ids=packed_eid,
            )
            ref_0 = model(torch.cat([P, B0], dim=1))
            ref_1 = model(torch.cat([P, B1], dim=1))
            ref_d = model(D1)
        _assert_branch_outputs_match(
            out_p, ref_0, ref_1, ref_d, p=4, b0=3, b1=4, atol=1e-4, rtol=1e-4
        )
        # Prefixless sibling branches also route independently without error.
        pl_ids = torch.cat([B0, B1], dim=1)
        pl_sub = torch.tensor([[0] * 3 + [1] * 4], device=device)
        pl_pos = torch.tensor([[0, 1, 2, 0, 1, 2, 3]], device=device)
        pl_eid = torch.zeros_like(pl_ids)
        with torch.no_grad():
            out_pl = model(pl_ids, subsegment_ids=pl_sub, position_ids=pl_pos, example_ids=pl_eid)
            ref_b0 = model(B0)
            ref_b1 = model(B1)
        torch.testing.assert_close(out_pl[:, :3], ref_b0, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(out_pl[:, 3:], ref_b1, atol=1e-4, rtol=1e-4)
    else:
        lm_forward = Mock(return_value=torch.zeros(1, packed_ids.shape[1], _VOCAB))
        model.lm.forward = lm_forward  # type: ignore[method-assign]
        model(
            packed_ids,
            subsegment_ids=packed_sub,
            position_ids=packed_pos,
            example_ids=packed_eid,
        )
        kw = lm_forward.call_args.kwargs
        assert "kda_branch_plan" not in kw
        assert torch.equal(kw["emo_segment_ids"], emo_seg)
        assert torch.equal(kw["emo_branch_prefix_end"], emo_prefix_end)


def test_normalized_attention_excluded_from_hybrid_flex_dispatch():
    """NormalizedAttention rejects FlexAttention BlockMasks, so hybrid document-mode dispatch
    uses dense SDPA with the 'torch' backend (even on CUDA) and rejects non-'torch' backends."""
    from olmo_core.exceptions import OLMoConfigurationError

    D = 64
    tt = torch.zeros((1, 16), dtype=torch.long)
    tt[0, 2:6] = 1
    tt[0, 9:13] = 1

    # 1. NormalizedAttention + 'torch' backend selects dense masks on both CPU and CUDA and
    #    preserves per-image bidirectional attention without cross-span leakage.
    norm_torch = AttentionConfig(
        name=AttentionType.normalized,
        n_heads=4,
        backend=AttentionBackendName.torch,
        dtype=DType.float32,
    )
    cfg_torch = _multimodal_config(norm_torch, d_model=D, dtype=DType.float32)
    cfg_torch.document_mode = True
    torch.manual_seed(0)
    model_torch = MultimodalOLMoDDPModel(cfg_torch, init_device="cpu").eval()
    for dev in (torch.device("cpu"), torch.device("cuda")):
        assert model_torch._resolve_attention_plan(
            device=dev, document_mode=True, has_branches=False, token_type_ids=tt
        ) == (False, True, True, True)

    ids = torch.randint(2, _VOCAB, (1, 16))
    with torch.no_grad():
        base = model_torch(ids, token_type_ids=tt)
        ids_s1 = ids.clone()
        ids_s1[0, 5] = (ids_s1[0, 5] + 3) % (_VOCAB - 2) + 2
        assert (model_torch(ids_s1, token_type_ids=tt)[0, 2] - base[0, 2]).abs().max() > 1e-4
        ids_s2 = ids.clone()
        ids_s2[0, 11] = (ids_s2[0, 11] + 3) % (_VOCAB - 2) + 2
        assert (model_torch(ids_s2, token_type_ids=tt)[0, 2:6] - base[0, 2:6]).abs().max() == 0.0

    # 2. NormalizedAttention + non-'torch' backend is rejected upfront in both hybrid and
    #    non-hybrid Flex paths instead of passing a BlockMask into NormalizedAttention.forward.
    norm_flex = AttentionConfig(
        name=AttentionType.normalized,
        n_heads=4,
        backend=AttentionBackendName.flex,
        dtype=DType.float32,
    )
    cfg_flex = _multimodal_config(norm_flex, d_model=D, dtype=DType.float32)
    cfg_flex.document_mode = True
    model_flex = MultimodalOLMoDDPModel(cfg_flex, init_device="cpu").eval()
    with pytest.raises(ValueError, match="normalized attention"):
        model_flex._resolve_attention_plan(
            device=torch.device("cuda"), document_mode=True, has_branches=False, token_type_ids=tt
        )
    with pytest.raises(OLMoConfigurationError, match="NormalizedAttention"):
        model_flex._resolve_attention_plan(
            device=torch.device("cuda"), document_mode=False, has_branches=False, token_type_ids=tt
        )


def test_image_span_ids_groups_contiguous_nonzero_token_types():
    """Any contiguous non-zero token_type_ids run forms one bidirectional image span, split only
    by text tokens (0) or example_ids boundaries."""
    tt = torch.tensor([[0, 1, 2, 2, 0, 3, 1]])
    assert image_span_ids_from_token_types(tt).tolist() == [[0, 1, 1, 1, 0, 2, 2]]

    # Adjacent non-zero runs across packed example boundaries stay in separate spans.
    tt_adj = torch.tensor([[1, 2, 2, 1]])
    eid = torch.tensor([[0, 0, 1, 1]])
    assert image_span_ids_from_token_types(tt_adj, eid).tolist() == [[1, 1, 2, 2]]

    # Edge lengths (0 and 1) and boolean masks.
    assert image_span_ids_from_token_types(torch.empty((1, 0), dtype=torch.long)).shape == (1, 0)
    assert image_span_ids_from_token_types(torch.tensor([[2]])).tolist() == [[1]]
    assert image_span_ids_from_token_types(torch.tensor([[0]])).tolist() == [[0]]
    assert image_span_ids_from_token_types(torch.tensor([[False, True, True, False]])).tolist() == [
        [0, 1, 1, 0]
    ]

    # End-to-end attention check: mixed non-zero image tokens [1, 2, 2] attend bidirectionally.
    model = _attention_model()
    ids = torch.tensor([[2, 3, 4, 5, 6]])
    tt_mix = torch.tensor([[0, 1, 2, 2, 0]])
    with torch.no_grad():
        base = model(ids, token_type_ids=tt_mix)
        ids_pert = ids.clone()
        ids_pert[0, 3] = 20
        pert = model(ids_pert, token_type_ids=tt_mix)
    assert (pert[0, 1] - base[0, 1]).abs().max() > 1e-4
