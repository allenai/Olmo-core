"""
Bidirectional per-image attention (:attr:`MultimodalLMConfig.bidirectional_image_attention`)
in document mode, where hybrid language models (recurrent KDA + full attention) isolate packed
examples through document boundaries: the attention layers get dense per-image-span masks,
the recurrent layers keep their boundaries and stay causal, and with the flag off the forward
is unchanged.

The CPU tests stand in a causal, document-bounded prefix-mean mixer for KDA (whose kernels need
a GPU); the GPU test runs the real KDA layers.
"""

from typing import Any, Dict, List, Optional
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

from olmo_core.config import DType
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.attention import (
    Attention,
    AttentionBackendName,
    AttentionConfig,
    AttentionType,
    image_span_tail,
)
from olmo_core.nn.attention.backend import FlexAttentionBackend
from olmo_core.nn.attention.kda import KimiDeltaAttentionConfig
from olmo_core.nn.attention.kv_cache import KVCacheManager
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
    image_span_attention_mask,
    image_span_ids_from_token_types,
)

_D_MODEL = 16
_VOCAB = 64
_N_LAYERS = 4
_ATTENTION_LAYERS = (1, 3)  # the others are recurrent (KDA or its CPU stand-in)


def _attention_mixer():
    # NoPE + Scalable-Softmax, as in the full-attention layers of Olmo 3.5 Small.
    return AttentionConfig(
        name=AttentionType.default,
        n_heads=2,
        n_kv_heads=2,
        bias=False,
        backend=AttentionBackendName.torch,
        scalable_softmax=True,
        dtype=DType.float32,
    )


def _block(mixer) -> OLMoDDPTransformerBlockConfig:
    layer_norm = LayerNormConfig(name=LayerNormType.rms, eps=1e-6, bias=False, dtype=DType.float32)
    return OLMoDDPTransformerBlockConfig(
        name=TransformerBlockType.moe_fused_v2,
        sequence_mixer=mixer,
        layer_norm=layer_norm,
        routed_experts=None,
        routed_experts_router=None,
        shared_experts=SharedExpertsConfig(
            d_model=_D_MODEL, hidden_size=32, num_experts=1, bias=False, dtype=DType.float32
        ),
        shared_experts_router=None,
    )


def _config(*, bidirectional: bool, kda: bool = False) -> MultimodalLMConfig:
    base = (
        KimiDeltaAttentionConfig(n_heads=2, head_dim=8, dtype=DType.float32)
        if kda
        else _attention_mixer()
    )
    lm = OLMoDDPModelConfig(
        name=TransformerType.moe_fused_v2,
        d_model=_D_MODEL,
        vocab_size=_VOCAB,
        n_layers=_N_LAYERS,
        lm_head=LMHeadConfig(bias=False, dtype=DType.float32),
        block=_block(base),
        block_overrides={i: _block(_attention_mixer()) for i in _ATTENTION_LAYERS},
        recompute_each_block=False,
        recompute_all_blocks_by_chunk=False,
    )
    vision = VisionEncoderConfig(
        name=VisionEncoderType.openai,
        image_default_input_size=(28, 28),
        image_patch_size=14,
        image_emb_dim=32,
        image_num_heads=2,
        image_num_key_value_heads=2,
        image_num_layers=1,
        image_head_dim=16,
        image_mlp_dim=64,
        image_num_pos=5,
        image_norm_eps=1e-5,
    )
    return MultimodalLMConfig(
        lm=lm,
        vision=vision,
        connector=VisionConnectorConfig.from_vision_encoder(vision, output_dim=_D_MODEL),
        image_patch_token_id=1,
        bidirectional_image_attention=bidirectional,
    )


class _PrefixMeanMixer(nn.Module):
    """
    CPU stand-in for KDA: a causal recurrence (running mean of a projection) that resets at
    document boundaries, as KDA does through ``cu_doc_lens``. Records every call's kwargs.
    """

    def __init__(self, seed: int):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.proj = nn.Parameter(torch.randn(_D_MODEL, _D_MODEL, generator=generator) * 0.3)
        self.calls: List[Dict[str, Any]] = []

    def forward(self, x: torch.Tensor, cu_doc_lens: Optional[torch.Tensor] = None, **kwargs):
        self.calls.append(dict(x=x.detach().clone(), cu_doc_lens=cu_doc_lens, **kwargs))
        B, S, D = x.shape
        flat = (x.float() @ self.proj).reshape(B * S, D)
        if cu_doc_lens is None:
            cu = torch.arange(0, B * S + 1, S)
        else:
            cu = cu_doc_lens.cpu()
        out = torch.empty_like(flat)
        for start, end in zip(cu[:-1].tolist(), cu[1:].tolist()):
            seg = flat[start:end]
            counts = torch.arange(1, end - start + 1, dtype=seg.dtype)[:, None]
            out[start:end] = seg.cumsum(0) / counts
        return out.view(B, S, D).to(x.dtype)


def _hybrid_model(bidirectional: bool) -> MultimodalOLMoDDPModel:
    torch.manual_seed(0)
    model = MultimodalOLMoDDPModel(_config(bidirectional=bidirectional), init_device="cpu")
    model.init_weights(max_seq_len=64, device=torch.device("cpu"))
    model.float()  # `init_weights` casts the OLMoDDP model to bfloat16
    for i, block in model.lm.blocks.items():
        if int(i) not in _ATTENTION_LAYERS:
            block.attention = _PrefixMeanMixer(seed=int(i))
    model._document_mode = True  # as for a real KDA LM
    model.eval()
    return model


def _reference_allowed(token_type_ids: torch.Tensor, example_ids: torch.Tensor) -> torch.Tensor:
    """``(causal & same document) | (same image span & same document)``, built element-wise."""
    B, S = token_type_ids.shape
    allowed = torch.zeros(B, S, S, dtype=torch.bool)
    for b in range(B):
        span = [0] * S
        next_span = 0
        for t in range(S):
            if token_type_ids[b, t] != 0:
                continues = (
                    t > 0
                    and token_type_ids[b, t - 1] != 0
                    and example_ids[b, t - 1] == example_ids[b, t]
                )
                if not continues:
                    next_span += 1
                span[t] = next_span
        for i in range(S):
            for j in range(S):
                same_doc = bool(example_ids[b, i] == example_ids[b, j])
                same_span = span[i] > 0 and span[i] == span[j]
                allowed[b, i, j] = same_doc and (j <= i or same_span)
    return allowed


def _install_reference_attention(model: MultimodalOLMoDDPModel, allowed: torch.Tensor) -> None:
    """Replace every attention backend by explicit softmax attention under ``allowed``,
    ignoring whatever masks or document lengths the model passes."""
    for module in model.lm.modules():
        if not isinstance(module, Attention):
            continue
        backend = module.backend

        def reference(qkv, *args, _backend=backend, **kwargs):
            del args, kwargs
            q, k, v = (t.transpose(1, 2) for t in qkv)  # (B, H, S, D)
            scale = _backend.scale if _backend.scale is not None else q.shape[-1] ** -0.5
            scores = (q @ k.transpose(-1, -2)) * scale
            scores = scores.masked_fill(~allowed[:, None].to(scores.device), float("-inf"))
            return (scores.softmax(dim=-1) @ v).transpose(1, 2).contiguous()

        backend.forward = reference  # type: ignore[method-assign]


# Row 0 packs two examples and padding: example 0 holds two images separated by text, example 1
# starts with an image directly after example 0's last image token (a span must not cross the
# example boundary). Row 1 is one example with two back-to-back images and trailing text.
_TOKEN_TYPES = torch.tensor(
    [
        [0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
    ]
)
_EXAMPLE_IDS = torch.tensor(
    [
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, -1, -1, -1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ]
)
# Make row 0, position 8 an image token of example 0 too, so the image run 6..11 crosses the
# example boundary at 9 and must split into two spans.
_TOKEN_TYPES_BOUNDARY = _TOKEN_TYPES.clone()
_TOKEN_TYPES_BOUNDARY[0, 8] = 1


def _input_ids(token_type_ids: torch.Tensor) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return torch.randint(2, _VOCAB, token_type_ids.shape, generator=generator)


@pytest.mark.parametrize(
    "token_type_ids, example_ids, expected",
    [
        pytest.param(
            torch.tensor([[0, 1, 1, 0, 1, 1, 1, 0]]),
            None,
            [[0, 1, 1, 0, 2, 2, 2, 0]],
            id="text-separated-images",
        ),
        pytest.param(
            torch.tensor([[1, 1, 1, 1, 0]]),
            torch.tensor([[0, 0, 1, 1, 1]]),
            [[1, 1, 2, 2, 0]],
            id="split-at-example-boundary",
        ),
        pytest.param(torch.tensor([[0, 0, 0]]), None, [[0, 0, 0]], id="text-only"),
        pytest.param(torch.zeros(1, 0, dtype=torch.long), None, [[]], id="empty"),
    ],
)
def test_image_span_ids_from_token_types(token_type_ids, example_ids, expected):
    assert image_span_ids_from_token_types(token_type_ids, example_ids).tolist() == expected


def test_image_span_attention_mask_is_same_span_on_image_tokens():
    spans = torch.tensor([[0, 1, 1, 0, 2, 2]])
    mask = image_span_attention_mask(spans)
    assert mask.shape == (1, 1, 6, 6)
    expected = torch.zeros(6, 6, dtype=torch.bool)
    expected[1:3, 1:3] = True
    expected[4:6, 4:6] = True
    assert torch.equal(mask[0, 0], expected)


@pytest.mark.parametrize(
    "token_types, example_ids",
    [
        pytest.param(_TOKEN_TYPES, _EXAMPLE_IDS, id="packed"),
        pytest.param(_TOKEN_TYPES_BOUNDARY, _EXAMPLE_IDS, id="span-across-examples"),
    ],
)
def test_hybrid_bidirectional_matches_dense_reference(token_types, example_ids):
    input_ids = _input_ids(token_types)
    model = _hybrid_model(bidirectional=True)
    with torch.no_grad():
        logits = model(input_ids, token_type_ids=token_types, example_ids=example_ids)
    reference_model = _hybrid_model(bidirectional=True)
    _install_reference_attention(reference_model, _reference_allowed(token_types, example_ids))
    with torch.no_grad():
        reference = reference_model(input_ids, token_type_ids=token_types, example_ids=example_ids)
    causal_model = _hybrid_model(bidirectional=True)
    causal_allowed = _reference_allowed(torch.zeros_like(token_types), example_ids)
    _install_reference_attention(causal_model, causal_allowed)
    with torch.no_grad():
        causal = causal_model(input_ids, token_type_ids=token_types, example_ids=example_ids)

    error = float((logits - reference).abs().max())
    effect = float((logits - causal).abs().max())
    assert error < 1e-5, error
    # The masks change the outputs (they are not a no-op) ...
    assert effect > 1e-3, effect
    # ... but not before the first image token: a causal prefix of text is unaffected.
    first_image = int(token_types[0].nonzero()[0])
    prefix_error = float((logits[0, :first_image] - causal[0, :first_image]).abs().max())
    assert prefix_error < 1e-5, prefix_error


def test_hybrid_bidirectional_leaves_the_recurrent_layers_alone():
    input_ids = _input_ids(_TOKEN_TYPES)
    on, off = _hybrid_model(bidirectional=True), _hybrid_model(bidirectional=False)
    off_forward = Mock(wraps=off.lm.forward)
    off.lm.forward = off_forward  # type: ignore[method-assign]
    with torch.no_grad():
        on(input_ids, token_type_ids=_TOKEN_TYPES, example_ids=_EXAMPLE_IDS)
        try:
            off(input_ids, token_type_ids=_TOKEN_TYPES, example_ids=_EXAMPLE_IDS)
        except RuntimeError:
            # Off, the torch attention backend has no document-boundary support (real hybrid
            # runs use flash attention); only the recurrent layers before it matter here.
            pass
    on_first = on.lm.blocks["0"].attention.calls[-1]
    off_first = off.lm.blocks["0"].attention.calls[-1]
    # The first recurrent layer sees bitwise the same input and the same document boundaries.
    assert torch.equal(on_first["x"], off_first["x"])
    assert torch.equal(on_first["cu_doc_lens"], off_first["cu_doc_lens"])
    for name in ("max_doc_len",):
        assert on_first.get(name) == off_first.get(name)
    # Off, nothing beyond the boundaries is sent, exactly as before the flag existed.
    kwargs = off_forward.call_args.kwargs
    assert "image_span_ids" not in kwargs
    assert kwargs["or_mask"] is None and kwargs["and_mask"] is None
    assert kwargs["flex_attn_block_mask"] is None and kwargs["position_ids"] is None
    assert kwargs["doc_lens"].tolist() == [[9, 5, 3], [17, 0, 0]]


def test_hybrid_bidirectional_sends_no_masks_for_text_only_batches():
    model = _hybrid_model(bidirectional=True)
    lm_forward = Mock(return_value=torch.zeros(2, 17, _VOCAB))
    model.lm.forward = lm_forward  # type: ignore[method-assign]
    with torch.no_grad():
        model(
            _input_ids(_TOKEN_TYPES),
            token_type_ids=torch.zeros_like(_TOKEN_TYPES),
            example_ids=_EXAMPLE_IDS,
        )
    kwargs = lm_forward.call_args.kwargs
    assert kwargs["or_mask"] is None and kwargs["and_mask"] is None
    assert kwargs["doc_lens"].tolist() == [[9, 5, 3], [17, 0, 0]]


def test_hybrid_bidirectional_sends_span_and_document_masks():
    model = _hybrid_model(bidirectional=True)
    lm_forward = Mock(return_value=torch.zeros(2, 17, _VOCAB))
    model.lm.forward = lm_forward  # type: ignore[method-assign]
    with torch.no_grad():
        model(_input_ids(_TOKEN_TYPES), token_type_ids=_TOKEN_TYPES, example_ids=_EXAMPLE_IDS)
    kwargs = lm_forward.call_args.kwargs
    allowed = _reference_allowed(_TOKEN_TYPES, _EXAMPLE_IDS)
    causal = torch.ones(17, 17, dtype=torch.bool).tril()
    combined = (causal | kwargs["or_mask"][:, 0]) & kwargs["and_mask"][:, 0]
    assert torch.equal(combined, allowed)
    # The recurrent layers still get the document boundaries.
    assert kwargs["doc_lens"].tolist() == [[9, 5, 3], [17, 0, 0]]
    # Scalable-Softmax gets the span ids; with the flag off the LM call has no such kwarg.
    assert torch.equal(
        kwargs["image_span_ids"], image_span_ids_from_token_types(_TOKEN_TYPES, _EXAMPLE_IDS)
    )


def test_attention_only_flag_off_keeps_the_all_image_mask():
    torch.manual_seed(0)
    model = MultimodalOLMoDDPModel(_config(bidirectional=False), init_device="cpu")
    model.init_weights(max_seq_len=64, device=torch.device("cpu"))
    assert not model.uses_document_boundaries()
    lm_forward = Mock(wraps=model.lm.forward)
    model.lm.forward = lm_forward  # type: ignore[method-assign]
    with torch.no_grad():
        model(_input_ids(_TOKEN_TYPES), token_type_ids=_TOKEN_TYPES, example_ids=_EXAMPLE_IDS)
    is_image = _TOKEN_TYPES != 0
    legacy = (is_image[:, :, None] & is_image[:, None, :]).unsqueeze(1)
    assert torch.equal(lm_forward.call_args.kwargs["or_mask"], legacy)


def test_attention_only_flag_on_uses_per_image_spans():
    torch.manual_seed(0)
    model = MultimodalOLMoDDPModel(_config(bidirectional=True), init_device="cpu")
    model.init_weights(max_seq_len=64, device=torch.device("cpu"))
    lm_forward = Mock(wraps=model.lm.forward)
    model.lm.forward = lm_forward  # type: ignore[method-assign]
    with torch.no_grad():
        model(_input_ids(_TOKEN_TYPES), token_type_ids=_TOKEN_TYPES, example_ids=_EXAMPLE_IDS)
    kwargs = lm_forward.call_args.kwargs
    causal = torch.ones(17, 17, dtype=torch.bool).tril()
    combined = (causal | kwargs["or_mask"][:, 0]) & kwargs["and_mask"][:, 0]
    assert torch.equal(combined, _reference_allowed(_TOKEN_TYPES, _EXAMPLE_IDS))


def test_flex_block_mask_with_image_spans_matches_dense():
    from torch.nn.attention.flex_attention import create_mask

    spans = image_span_ids_from_token_types(_TOKEN_TYPES, _EXAMPLE_IDS)
    helper = FlexAttentionBackend(head_dim=1, n_heads=1, n_kv_heads=1, scale=1.0)
    mask_mod = helper._build_mask_mod(None, None, None, _EXAMPLE_IDS, image_span_id=spans)
    mask = create_mask(mask_mod, 2, None, 17, 17, device="cpu")
    assert torch.equal(mask[:, 0], _reference_allowed(_TOKEN_TYPES, _EXAMPLE_IDS))


def test_hybrid_bidirectional_requires_the_torch_backend():
    torch.manual_seed(0)
    model = MultimodalOLMoDDPModel(_config(bidirectional=True), init_device="cpu")
    model.lm.blocks["1"].attention.backend = FlexAttentionBackend(head_dim=8, n_heads=2)
    model._document_mode = True
    with pytest.raises(OLMoConfigurationError, match="'torch' attention backend"):
        model(_input_ids(_TOKEN_TYPES), token_type_ids=_TOKEN_TYPES, example_ids=_EXAMPLE_IDS)


@pytest.mark.gpu
def test_hybrid_bidirectional_with_real_kda_matches_dense_reference():
    pytest.importorskip("fla")
    if not torch.cuda.is_available():
        pytest.skip("KDA kernels need a GPU")

    def build(bidirectional: bool) -> MultimodalOLMoDDPModel:
        torch.manual_seed(0)
        model = MultimodalOLMoDDPModel(
            _config(bidirectional=bidirectional, kda=True), init_device="cuda"
        )
        model.init_weights(max_seq_len=64, device=torch.device("cuda"))
        model.eval()
        assert model.uses_document_boundaries()
        return model

    token_types, example_ids = _TOKEN_TYPES.cuda(), _EXAMPLE_IDS.cuda()
    input_ids = _input_ids(_TOKEN_TYPES).cuda()
    allowed = _reference_allowed(_TOKEN_TYPES, _EXAMPLE_IDS).cuda()
    model, reference_model = build(True), build(True)
    _install_reference_attention(reference_model, allowed)
    with torch.no_grad():
        logits = model(input_ids, token_type_ids=token_types, example_ids=example_ids)
        reference = reference_model(input_ids, token_type_ids=token_types, example_ids=example_ids)
    scale = float(reference.abs().max())
    assert float((logits - reference).abs().max()) <= 1e-4 * max(scale, 1e-3)


def _maxtext_ssmax_lengths(
    token_type_ids: torch.Tensor, example_ids: torch.Tensor
) -> List[List[int]]:
    """MaxText's Scalable-Softmax count (``attentions.py``, ``image_span_tail``), element-wise:
    in-document position + 1, plus, for an image token, the distance to its span's last token."""
    lengths = []
    for types, docs in zip(token_type_ids.tolist(), example_ids.tolist()):
        row = []
        for t in range(len(types)):
            start = t
            while start > 0 and docs[start - 1] == docs[t]:
                start -= 1
            end = t
            if types[t] != 0:
                while end + 1 < len(types) and types[end + 1] != 0 and docs[end + 1] == docs[t]:
                    end += 1
            row.append(t - start + 1 + (end - t))
        lengths.append(row)
    return lengths


def _ssmax_attention() -> Attention:
    attention = _attention_mixer().build(d_model=_D_MODEL, layer_idx=0, n_layers=1)
    assert isinstance(attention, Attention) and attention.ssmax_scale is not None
    return attention


def test_image_span_tail():
    spans = torch.tensor([[0, 1, 1, 1, 0, 2, 2, 3, 0]])
    assert image_span_tail(spans).tolist() == [[0, 2, 1, 0, 0, 1, 0, 0, 0]]


@pytest.mark.parametrize(
    "token_types", [_TOKEN_TYPES, _TOKEN_TYPES_BOUNDARY], ids=["packed", "span-across-examples"]
)
def test_ssmax_lengths_match_maxtext_in_document_mode(token_types):
    """The uncached (training / full-forward) path with packed documents."""
    from olmo_core.data.utils import get_cumulative_document_lengths
    from olmo_core.nn.vision.multimodal import document_lengths_from_example_ids

    attention = _ssmax_attention()
    doc_lens, _ = document_lengths_from_example_ids(_EXAMPLE_IDS)
    cu_doc_lens = get_cumulative_document_lengths(doc_lens)
    spans = image_span_ids_from_token_types(token_types, _EXAMPLE_IDS)
    q = torch.ones(2, 17, 2, 8)
    with torch.no_grad():
        scaled = attention._apply_scalable_softmax(q, cu_doc_lens, image_span_ids=spans)
        plain = attention._apply_scalable_softmax(q, cu_doc_lens)
    expected = torch.tensor(_maxtext_ssmax_lengths(token_types, _EXAMPLE_IDS)).float().log()
    assert torch.allclose(scaled[:, :, 0, 0], expected)
    # Without span ids (flag off) the lengths are the causal ones.
    causal = _maxtext_ssmax_lengths(torch.zeros_like(token_types), _EXAMPLE_IDS)
    assert torch.allclose(plain[:, :, 0, 0], torch.tensor(causal).float().log())


def test_ssmax_lengths_match_maxtext_at_cached_prefill():
    """The eval path: a left-padded cached prefill driven by explicit per-row positions."""
    attention = _ssmax_attention()
    prompts = [[0, 1, 1, 0, 1, 1, 1, 0], [0, 0, 1, 1, 0]]
    S = max(len(p) for p in prompts)
    leftpad = torch.tensor([S - len(p) for p in prompts])
    token_types = torch.zeros(2, S, dtype=torch.long)
    for row, prompt in enumerate(prompts):
        token_types[row, S - len(prompt) :] = torch.tensor(prompt)
    position_ids = (torch.arange(S)[None, :] - leftpad[:, None]).clamp_min(0)
    attention.kv_cache_manager = KVCacheManager(2, 32, 2, 8, torch.device("cpu"))
    q = torch.ones(2, S, 2, 8)
    with torch.no_grad():
        scaled = attention._apply_scalable_softmax(
            q,
            None,
            position_ids=position_ids,
            image_span_ids=image_span_ids_from_token_types(token_types),
        )
    for row, prompt in enumerate(prompts):
        types = torch.tensor([prompt])
        expected = torch.tensor(_maxtext_ssmax_lengths(types, torch.zeros_like(types))).float()
        assert torch.allclose(scaled[row, leftpad[row] :, 0, 0], expected[0].log())
