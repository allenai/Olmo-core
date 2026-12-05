"""
Document mode of :class:`~olmo_core.nn.vision.MultimodalLM`: language models with recurrent
sequence mixers (KDA) cannot take attention masks, so packed examples are isolated through
document boundaries derived from ``example_ids`` and no masks or positions are sent. The mask
path stays in place for attention-only language models.
"""

from typing import Optional
from unittest.mock import Mock

import pytest
import torch

import olmo_core.nn.attention as attention_mod
from olmo_core.config import DType
from olmo_core.nn.attention import AttentionBackendName, AttentionConfig, AttentionType
from olmo_core.nn.attention.kda import KimiDeltaAttentionConfig
from olmo_core.nn.ddp.block import OLMoDDPTransformerBlockConfig
from olmo_core.nn.layer_norm import LayerNormConfig, LayerNormType
from olmo_core.nn.lm_head import LMHeadConfig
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
from olmo_core.nn.vision.multimodal import (
    document_lengths_from_example_ids,
    has_sibling_branches,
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
) -> OLMoDDPTransformerBlockConfig:
    layer_norm = LayerNormConfig(name=LayerNormType.rms, eps=1e-6, bias=False, dtype=dtype)
    return OLMoDDPTransformerBlockConfig(
        name=TransformerBlockType.moe_fused_v2,
        sequence_mixer=mixer,
        layer_norm=layer_norm,
        routed_experts=None,
        routed_experts_router=None,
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
        block=_block_config(mixer, d_model=d_model, dtype=dtype),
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
            block_overrides=block_overrides,
            recompute_each_block=recompute_each_block,
            embedding_norm=embedding_norm,
        ),
        vision=vision,
        connector=VisionConnectorConfig.from_vision_encoder(vision, output_dim=d_model),
        image_patch_token_id=1,
    )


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
    model = _attention_model()
    model._document_mode = True
    input_ids = torch.randint(2, _VOCAB, (1, 6))
    with pytest.raises(ValueError, match="Sibling-branch packing"):
        model(
            input_ids,
            subsegment_ids=torch.tensor([[0, 0, 1, 1, 2, 2]]),
            position_ids=torch.tensor([[0, 1, 2, 3, 2, 3]]),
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
def test_hybrid_kda_attn_bidirectional_image_spans(monkeypatch):
    """Hybrid KDA + Full-Attention: verify native FlashAttention on text-only and
    per-image bidirectional attention without cross-page leaks."""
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
        block_overrides={1: _block_config(attn_mixer, d_model=D, dtype=DType.bfloat16)},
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
