"""Focused regression and parity tests for the v8 multimodal + SFT unified OLMo-core port."""

from __future__ import annotations

import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional, Tuple, Union

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from olmo_core.config import Config, DType
from olmo_core.data.tokenizer import TokenizerConfig
from olmo_core.data.multimodal.alignment import MultimodalMixtureConfig
from olmo_core.data.multimodal.collator import MultimodalCollator, MultimodalCollatorConfig
from olmo_core.data.multimodal.mixture_data_loader import MixtureDataLoaderConfig
from olmo_core.data.multimodal.multi_image_datasets import (
    PixMoMultiPointsDataset,
    PixMoMultiPointsDatasetConfig,
)
from olmo_core.data.multimodal.packing import (
    DynamicPacker,
    PackingConstraint,
    is_at_token_capacity,
)
from olmo_core.data.multimodal.sft_common import (
    SFT_MESSAGE_FORMATS,
    get_example_with_skip,
    track_row_skips,
)
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.attention import Attention, AttentionBackendName, AttentionConfig
from olmo_core.nn.attention.backend import AttentionBackend, FlexAttentionBackend, _repeat_kv
from olmo_core.nn.attention.kv_cache import KVCacheManager
from olmo_core.nn.ddp.block import OLMoDDPTransformerBlockConfig
from olmo_core.nn.ddp.model import OLMoDDPModel
from olmo_core.nn.layer_norm import LayerNormConfig, LayerNormType, RMSNorm
from olmo_core.nn.lm_head import LMHeadConfig
from olmo_core.nn.moe.emo import EmoRouterConfig
from olmo_core.nn.moe.v2.shared_experts import SharedExpertsConfig
from olmo_core.nn.transformer.config import (
    OLMoDDPModelConfig,
    TransformerBlockType,
    TransformerConfig,
    TransformerType,
)
from olmo_core.nn.vision.config import VisionEncoderConfig
from olmo_core.nn.vision.connector import (
    ImagePoolingType,
    ImageProjectorType,
    VisionConnectorConfig,
)
from olmo_core.nn.vision.molmo2_image_processor import (
    _select_tiling,
    preprocess_image_molmo2,
    to_rgb_white_bg,
)
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds
from olmo_core.nn.vision.multimodal import (
    MultimodalLMConfig,
    image_span_ids_from_token_types,
)
from olmo_core.optim.multimodal_optimizer import MultimodalOLMoDDPOptimizerConfig


def _tiny_vision_cfg() -> VisionEncoderConfig:
    return VisionEncoderConfig(
        image_default_input_size=(16, 16),
        image_patch_size=8,
        image_emb_dim=16,
        image_num_heads=2,
        image_num_key_value_heads=2,
        image_num_layers=2,
        image_head_dim=8,
        image_mlp_dim=32,
        image_num_pos=4,
    )


def _tiny_lm_cfg(*, with_embedding_norm: bool = True, embed_scale: float = 1.5) -> TransformerConfig:
    lm = TransformerConfig.olmo2_1M(vocab_size=64, attn_backend=AttentionBackendName.torch)
    lm.embed_scale = embed_scale
    if with_embedding_norm:
        lm.embedding_norm = LayerNormConfig(name=LayerNormType.rms, eps=1e-6, bias=False)
    return lm


# ---------------------------------------------------------------------------
# 1. Connector pre_norm + MultimodalLM splice_before_embedding_norm
# ---------------------------------------------------------------------------


def test_connector_pre_norm_and_checkpoint_reset():
    torch.manual_seed(0)
    vis_cfg = _tiny_vision_cfg()
    cfg = VisionConnectorConfig(
        image_emb_dim=vis_cfg.image_emb_dim,
        image_num_heads=vis_cfg.image_num_heads,
        image_num_key_value_heads=vis_cfg.image_num_key_value_heads,
        image_head_dim=vis_cfg.image_head_dim,
        output_dim=12,
        num_input_layers=2,
        pooling_type=ImagePoolingType.attention_meanq,
        pooling_attention_mask=True,
        projector_type=ImageProjectorType.mlp,
        mlp_hidden_size=24,
        pre_norm=True,
    )
    conn = cfg.build(init_device="cpu")
    assert isinstance(conn.input_norm, RMSNorm)
    assert isinstance(conn.projector_input_norm, RMSNorm)
    assert conn.input_norm.weight.shape == (2 * vis_cfg.image_emb_dim,)
    assert conn.projector_input_norm.weight.shape == (vis_cfg.image_emb_dim,)

    # Explicit reference: input_norm before pooling, projector_input_norm before projector.
    feats = torch.randn(2, 4, 2 * vis_cfg.image_emb_dim) * 10.0
    pooled_idx = torch.tensor([[[0, 1], [2, 3]], [[0, -1], [1, 2]]], dtype=torch.long)
    out = conn(feats, pooled_idx)

    # Compare against pre-normed input passed through a pre_norm=False clone sharing pooling/proj.
    cfg_raw = VisionConnectorConfig(**{**cfg.as_dict(), "pre_norm": False})
    raw = cfg_raw.build(init_device="cpu")
    assert raw.input_norm is None and raw.projector_input_norm is None
    raw.pooling.load_state_dict(conn.pooling.state_dict())
    raw.projector.load_state_dict(conn.projector.state_dict())

    with torch.no_grad():
        normed_in = conn.input_norm(feats)
        # Re-run pooling via raw's pooling with manual projector_input_norm.
        B, _, dim = normed_in.shape
        n_pooled, pool_size = pooled_idx.shape[1], pooled_idx.shape[2]
        valid = pooled_idx >= 0
        to_pool = torch.stack(
            [normed_in[b, pooled_idx[b].clamp(min=0)] for b in range(B)], dim=0
        ) * valid.unsqueeze(-1).to(normed_in.dtype)
        flat = to_pool.reshape(B * n_pooled, pool_size, dim)
        denom = valid.reshape(B * n_pooled, pool_size).sum(-1).clamp(min=1).unsqueeze(-1)
        query = flat.sum(dim=1, keepdim=True) / denom.unsqueeze(-1).to(flat.dtype)
        attn_mask = valid.reshape(B * n_pooled, 1, 1, pool_size)
        pooled = raw.pooling(query, flat, attn_mask=attn_mask).reshape(B, n_pooled, cfg.image_emb_dim)
        expected = raw.projector(conn.projector_input_norm(pooled))
    torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)

    # reset_parameters() must succeed after activation checkpoint wrapping.
    conn.apply_activation_checkpointing()
    conn.reset_parameters()


@pytest.mark.parametrize("splice_before", [True, False])
def test_embed_and_splice_equivalence_with_pre_norm_connector(splice_before: bool):
    torch.manual_seed(7)
    lm_cfg = _tiny_lm_cfg(with_embedding_norm=True, embed_scale=2.0)
    vis_cfg = _tiny_vision_cfg()
    conn_cfg = VisionConnectorConfig.from_vision_encoder(
        vis_cfg,
        output_dim=lm_cfg.d_model,
        num_input_layers=1,
        mlp_hidden_size=24,
        pre_norm=True,
    )
    mm_cfg = MultimodalLMConfig(
        lm=lm_cfg,
        vision=vis_cfg,
        connector=conn_cfg,
        image_patch_token_id=60,
        vit_layers=(-1,),
        splice_before_embedding_norm=splice_before,
    )
    model = mm_cfg.build(init_device="cpu").eval()
    with torch.no_grad():
        assert model.lm.embedding_norm is not None
        model.lm.embedding_norm.weight.copy_(torch.linspace(0.5, 1.5, lm_cfg.d_model))

    input_ids = torch.tensor([[1, 60, 60, 5, 6], [2, 3, 60, 4, 7]], dtype=torch.long)
    img_feats = torch.randn(3, lm_cfg.d_model) * 5.0

    actual = model.embed_and_splice(input_ids, img_feats)

    raw_emb = F.embedding(input_ids, model.lm.embeddings.weight)
    positions = (input_ids.view(-1) == 60).nonzero().squeeze(1)
    if splice_before:
        spliced = raw_emb.clone()
        spliced.view(-1, lm_cfg.d_model).index_add_(0, positions, img_feats)
        expected = model.lm.embedding_norm(spliced * model.lm.embed_scale)
    else:
        normed = model.lm.embedding_norm(raw_emb * model.lm.embed_scale)
        expected = normed.clone()
        expected.view(-1, lm_cfg.d_model).index_add_(0, positions, img_feats)

    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_molmo2_vision_stack_defaults_enable_connector_pre_norm_and_pre_norm_splice():
    lm = _tiny_lm_cfg()
    cfg = MultimodalLMConfig.molmo2_vision_stack(lm, image_patch_token_id=60)
    assert cfg.connector.pre_norm is True
    assert cfg.splice_before_embedding_norm is True
    assert cfg.bidirectional_image_attention is True


# ---------------------------------------------------------------------------
# 2. #998 KV-cached SSMax prefill WITH image_span_ids + 1-token incremental decode
# ---------------------------------------------------------------------------


class _CPUKVCacheSDPA(AttentionBackend):
    """Minimal CPU SDPA backend supporting KVCacheManager + prefill or_mask for parity tests."""

    SUPPORTS_OR_MASK = True
    SUPPORTS_AND_MASK = True

    @classmethod
    def assert_supported(cls):
        pass

    @classmethod
    def assert_supports_kv_cache(cls):
        pass

    def forward(
        self,
        qkv: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        cu_doc_lens: Optional[torch.Tensor] = None,
        cu_doc_lens_q: Optional[torch.Tensor] = None,
        cu_doc_lens_k: Optional[torch.Tensor] = None,
        max_doc_len: Optional[int] = None,
        max_doc_len_q: Optional[int] = None,
        max_doc_len_k: Optional[int] = None,
        local_k_slice: Optional[slice] = None,
        kv_cache_manager: Optional[KVCacheManager] = None,
        or_mask: Optional[torch.Tensor] = None,
        and_mask: Optional[torch.Tensor] = None,
        sinks: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del (
            cu_doc_lens,
            cu_doc_lens_q,
            cu_doc_lens_k,
            max_doc_len,
            max_doc_len_q,
            max_doc_len_k,
            local_k_slice,
            sinks,
        )
        assert isinstance(qkv, tuple)
        q, k, v = qkv
        B, T_q, _, _ = q.shape

        if kv_cache_manager is not None:
            start = int(kv_cache_manager.current_position().item())
            kv_cache_manager.k_cache[:, start : start + T_q].copy_(k)
            kv_cache_manager.v_cache[:, start : start + T_q].copy_(v)
            k_full = kv_cache_manager.k_cache[:, : start + T_q]
            v_full = kv_cache_manager.v_cache[:, : start + T_q]
            T_kv = start + T_q
            leftpad = kv_cache_manager.cache_leftpad  # (B,)
            q_pos = torch.arange(start, start + T_q, device=q.device)[None, :, None]
            k_pos = torch.arange(T_kv, device=q.device)[None, None, :]
            mask = (k_pos <= q_pos) & (k_pos >= leftpad[:, None, None])
            if or_mask is not None:
                assert start == 0, "or_mask is only used during prefill"
                mask = (mask | or_mask[:, 0].to(torch.bool)) & (k_pos >= leftpad[:, None, None])
            if and_mask is not None:
                mask = mask & and_mask[:, 0].to(torch.bool)
            # Ensure left-padded query rows always have self-attention so softmax isn't NaN.
            diag = q_pos == k_pos
            attn_mask = (mask | diag).unsqueeze(1)  # (B, 1, T_q, T_kv)
        else:
            k_full, v_full = k, v
            base = torch.ones(T_q, T_q, device=q.device, dtype=torch.bool).tril()
            attn_mask = base.unsqueeze(0).unsqueeze(0).expand(B, 1, T_q, T_q)
            if or_mask is not None:
                attn_mask = attn_mask | or_mask.to(torch.bool)
            if and_mask is not None:
                attn_mask = attn_mask & and_mask.to(torch.bool)

        n_rep = self.n_heads // self.n_kv_heads
        k_rep = _repeat_kv(k_full, n_rep).transpose(1, 2)
        v_rep = _repeat_kv(v_full, n_rep).transpose(1, 2)
        q_t = q.transpose(1, 2)
        att = F.scaled_dot_product_attention(q_t, k_rep, v_rep, attn_mask=attn_mask, scale=self.scale)
        return att.transpose(1, 2).contiguous()


@pytest.mark.parametrize("use_explicit_position_ids", [True, False])
def test_kv_cached_ssmax_with_image_span_ids_prefill_and_incremental_decode_parity(
    use_explicit_position_ids: bool,
):
    """#998 KV-cached SSMax prefill WITH image_span_ids matches uncached prefill (<1e-5),
    and 1-token incremental decode matches uncached decode (<1e-5)."""
    torch.manual_seed(42)
    B, d_model, n_heads, n_kv_heads = 2, 32, 4, 2
    T_prefill = 10
    n_decode = 4
    T_total = T_prefill + n_decode

    attn = Attention(
        d_model=d_model,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        scalable_softmax=True,
        backend="torch",
    )
    # Swap to our CPU KV-cache-capable SDPA backend with identical math.
    attn.backend = _CPUKVCacheSDPA(
        head_dim=attn.head_dim,
        n_heads=attn.n_heads,
        n_kv_heads=attn.n_kv_heads,
        scale=attn.backend.scale,
    )
    with torch.no_grad():
        assert attn.ssmax_scale is not None
        attn.ssmax_scale.copy_(torch.tensor([0.7, 1.1, 0.9, 1.3]))

    # Row 0: no left-pad, two separate image spans [1..4) and [6..8).
    # Row 1: left-pad = 2, one image span [4..7).
    leftpad = torch.tensor([0, 2], dtype=torch.int32)
    token_types_full = torch.zeros(B, T_total, dtype=torch.long)
    token_types_full[0, 1:4] = 1
    token_types_full[0, 6:8] = 1
    token_types_full[1, 4:7] = 1
    span_full = image_span_ids_from_token_types(token_types_full)
    assert span_full[0, :T_prefill].tolist() == [0, 1, 1, 1, 0, 0, 2, 2, 0, 0]
    assert span_full[1, :T_prefill].tolist() == [0, 0, 0, 0, 1, 1, 1, 0, 0, 0]

    x_full = torch.randn(B, T_total, d_model)

    # Uncached reference: run each row independently without left padding.
    ref_rows = []
    for b in range(B):
        lp = int(leftpad[b].item())
        xb = x_full[b : b + 1, lp:]
        span_b = span_full[b : b + 1, lp:]
        or_mask_b = (
            (span_b[:, :, None] > 0) & (span_b[:, :, None] == span_b[:, None, :])
        ).unsqueeze(1)
        out_b = attn(xb, or_mask=or_mask_b, image_span_ids=span_b)
        ref_rows.append(out_b)

    # Cached path: init_kv_cache_manager MUST allow scalable_softmax=True (#998).
    attn.init_kv_cache_manager(batch_size=B, max_seq_len=T_total)
    assert attn.kv_cache_manager is not None
    # Use float32 cache buffers for tight <1e-5 parity check.
    attn.kv_cache_manager.k_cache = attn.kv_cache_manager.k_cache.float()
    attn.kv_cache_manager.v_cache = attn.kv_cache_manager.v_cache.float()
    # Record leftpad before prefill when relying on the start_pos - leftpad fallback path.
    attn.kv_cache_manager.record_leftpad(leftpad)

    pos_full = (
        torch.arange(T_total, dtype=torch.long)[None, :] - leftpad[:, None].long()
    ).clamp_min(0)
    span_prefill = span_full[:, :T_prefill]
    or_mask_prefill = (
        (span_prefill[:, :, None] > 0) & (span_prefill[:, :, None] == span_prefill[:, None, :])
    ).unsqueeze(1)

    prefill_out = attn(
        x_full[:, :T_prefill],
        cache_leftpad=leftpad,
        or_mask=or_mask_prefill,
        position_ids=pos_full[:, :T_prefill] if use_explicit_position_ids else None,
        image_span_ids=span_prefill,
    )
    for b in range(B):
        lp = int(leftpad[b].item())
        torch.testing.assert_close(
            prefill_out[b, lp:],
            ref_rows[b][0, : T_prefill - lp],
            atol=1e-5,
            rtol=1e-5,
        )

    # Verify bidirectional image tokens got span-max SSMax scaling (not causal position scaling!).
    # Token 1 in row 0 is inside span [1..4) whose rightmost visible length is 4 (not 2).
    q_prefill = torch.ones(1, T_prefill, n_heads, attn.head_dim)
    q_scaled_cached = attn._apply_scalable_softmax(
        q_prefill,
        cu_doc_lens=None,
        position_ids=pos_full[0:1, :T_prefill],
        image_span_ids=span_prefill[0:1],
    )
    expected_lengths_row0 = torch.tensor([1, 4, 4, 4, 5, 6, 8, 8, 9, 10], dtype=torch.float32)
    torch.testing.assert_close(
        q_scaled_cached[0, :, 0, 0],
        expected_lengths_row0.log() * attn.ssmax_scale[0],
        atol=1e-6,
        rtol=1e-6,
    )

    # Incremental 1-token decode steps: compare each step against uncached full-sequence output.
    for step in range(n_decode):
        t = T_prefill + step
        dec_out = attn(
            x_full[:, t : t + 1],
            position_ids=pos_full[:, t : t + 1] if use_explicit_position_ids else None,
        )
        for b in range(B):
            lp = int(leftpad[b].item())
            torch.testing.assert_close(
                dec_out[b, 0],
                ref_rows[b][0, t - lp],
                atol=1e-5,
                rtol=1e-5,
            )


# ---------------------------------------------------------------------------
# 3. OLMoDDPModel.forward regression test for #997 (must forward image_span_ids!)
# ---------------------------------------------------------------------------


def test_olmo_ddp_model_forwards_image_span_ids_and_attention_kwargs_to_blocks():
    """Regression test for #997: OLMoDDPModel.forward must forward image_span_ids,
    flex_attn_block_mask, position_ids, or_mask, and_mask to every block via _prepare_inputs."""
    torch.manual_seed(0)
    d_model = 16
    block_cfg = OLMoDDPTransformerBlockConfig(
        name=TransformerBlockType.moe_fused_v2,
        sequence_mixer=AttentionConfig(
            n_heads=2,
            n_kv_heads=2,
            head_dim=8,
            scalable_softmax=True,
            backend=AttentionBackendName.torch,
        ),
        layer_norm=LayerNormConfig(name=LayerNormType.rms, eps=1e-6, bias=False),
        shared_experts=SharedExpertsConfig(
            d_model=d_model, hidden_size=32, num_experts=1, bias=False, dtype=DType.float32
        ),
        use_peri_norm=True,
        use_pre_norm=False,
        checkpoint_attn=False,
    )
    lm_cfg = OLMoDDPModelConfig(
        d_model=d_model,
        vocab_size=32,
        n_layers=2,
        name=TransformerType.moe_fused_v2,
        block=block_cfg,
        lm_head=LMHeadConfig(
            layer_norm=LayerNormConfig(name=LayerNormType.rms, eps=1e-6, bias=False),
            bias=False,
        ),
    )
    model = lm_cfg.build(init_device="cpu").eval()
    assert isinstance(model, OLMoDDPModel)

    captured = []
    orig_forwards = {}
    for key, blk in model.blocks.items():
        orig = blk.forward
        orig_forwards[key] = orig

        def _wrap(orig_fn=orig, blk_key=key):
            def _fwd(x, **kw):
                captured.append((blk_key, dict(kw)))
                return orig_fn(x, **kw)

            return _fwd

        blk.forward = _wrap()  # type: ignore[method-assign]

    B, S = 1, 6
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    position_ids = torch.arange(S, dtype=torch.long).unsqueeze(0)
    image_span_ids = torch.tensor([[0, 1, 1, 1, 0, 0]], dtype=torch.long)
    or_mask = (
        (image_span_ids[:, :, None] > 0) & (image_span_ids[:, :, None] == image_span_ids[:, None, :])
    ).unsqueeze(1)
    and_mask = torch.ones(B, 1, S, S, dtype=torch.bool)

    with torch.no_grad():
        logits_with_span = model(
            input_ids,
            position_ids=position_ids,
            image_span_ids=image_span_ids,
            or_mask=or_mask,
            and_mask=and_mask,
        )
        logits_without_span = model(
            input_ids,
            position_ids=position_ids,
            or_mask=or_mask,
            and_mask=and_mask,
        )

    assert len(captured) == 4  # 2 layers x 2 forwards
    for _, kw in captured[:2]:
        assert "image_span_ids" in kw and torch.equal(kw["image_span_ids"], image_span_ids)
        assert "position_ids" in kw and torch.equal(kw["position_ids"], position_ids)
        assert "or_mask" in kw and torch.equal(kw["or_mask"], or_mask)
        assert "and_mask" in kw and torch.equal(kw["and_mask"], and_mask)

    # Because SSMax scales image queries by span max when image_span_ids is received, outputs differ.
    assert not torch.allclose(logits_with_span, logits_without_span, atol=1e-4)

    # Also verify non-Tensor flex_attn_block_mask passes through without failing move_to_device.
    bm = FlexAttentionBackend.build_block_mask_from_vectors(
        B, S, torch.device("cpu"), image_span_id=image_span_ids
    )
    captured.clear()
    with torch.no_grad():
        _ = model(input_ids, flex_attn_block_mask=bm, image_span_ids=image_span_ids)
    assert len(captured) == 2
    assert captured[0][1]["flex_attn_block_mask"] is bm


# ---------------------------------------------------------------------------
# 4. White-background alpha compositing + narrow-strip tiling clamp
# ---------------------------------------------------------------------------


def test_to_rgb_white_bg_composites_transparent_images_onto_white():
    # Fully transparent black pixels (0,0,0,0) become black with .convert("RGB"), white with ours!
    rgba = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    rgba.putpixel((0, 0), (10, 20, 30, 255))
    rgb = to_rgb_white_bg(rgba)
    assert rgb.mode == "RGB"
    arr = np.array(rgb)
    assert tuple(arr[0, 0]) == (10, 20, 30)
    assert tuple(arr[4, 4]) == (255, 255, 255)

    # Grayscale + alpha (LA)
    la = Image.new("LA", (4, 4), (0, 0))
    assert tuple(np.array(to_rgb_white_bg(la))[2, 2]) == (255, 255, 255)

    # Palette PNG with transparency info
    pal = Image.new("P", (4, 4), 0)
    pal.putpalette([0, 0, 0, 200, 100, 50] + [0] * (254 * 3))
    pal.info["transparency"] = 0
    assert tuple(np.array(to_rgb_white_bg(pal))[1, 1]) == (255, 255, 255)

    # End-to-end preprocess_image_molmo2 on a narrow transparent strip doesn't crash or turn black.
    strip = Image.new("RGBA", (600, 40), (0, 0, 0, 0))
    imgs, pool_idx, grid = preprocess_image_molmo2(
        strip, dtype=torch.float32, device=torch.device("cpu"), max_crops=8
    )
    # White (1.0) normalized with mean=0.5, std=0.5 -> +1.0 (black would be -1.0!).
    assert float(imgs.mean()) > 0.99
    assert pool_idx.numel() > 0
    assert grid.shape == (4,)


def test_select_tiling_clamps_non_positive_dimensions():
    # Previously h <= 0 produced negative scale ratios and collapsed tiling to (1, 1).
    t_zero = _select_tiling(0, 1000, 266, 8)
    t_neg = _select_tiling(-50, 1000, 266, 8)
    assert t_zero[0] == 1 and t_zero[1] > 1
    assert np.array_equal(t_zero, t_neg)


# ---------------------------------------------------------------------------
# 5. Configurable collator image_patch_token_id + PixMoMultiPoints slicing + PR2 data fixes
# ---------------------------------------------------------------------------


def _dummy_example(input_ids: list[int], labels: Optional[list[int]] = None) -> dict:
    n = len(input_ids)
    return {
        "input_ids": np.asarray(input_ids, dtype=np.int64),
        "labels": np.asarray(labels if labels is not None else input_ids, dtype=np.int64),
        "loss_masks": np.ones(n, dtype=np.float32),
        "position_ids": np.arange(n, dtype=np.int64),
        "token_type_ids": np.zeros(n, dtype=np.int64),
        "images": np.zeros((1, 4, 8), dtype=np.float32),
        "pooled_patches_idx": np.zeros((1, 4), dtype=np.int64),
    }


def test_collator_configurable_image_patch_token_id_and_loader_wiring(tmp_path):
    coll = MultimodalCollator(
        pad_token_id=0, pad_sequence_length=4, image_patch_token_id=100280
    )
    # Truncating token 100280 at index >= 4 MUST raise.
    with pytest.raises(ValueError, match="id=100280"):
        coll([_dummy_example([1, 2, 3, 4, 100280, 5])])

    # Truncating default Molmo2 IM_PATCH_ID (151938) does NOT raise when configured for 100280.
    batch = coll([_dummy_example([1, 2, 3, 4, 151938, 5])])
    assert batch["input_ids"].shape == (1, 4)

    # Config round-trip
    cfg = MultimodalCollatorConfig(
        pad_token_id=0, pad_sequence_length=4, image_patch_token_id=100280
    )
    assert cfg.build().image_patch_token_id == 100280

    # MixtureDataLoaderConfig.build() wires dataset.token_ids.im_patch_id to collator.
    tok = SimpleNamespace(pad_token_id=0, eos_token_id=1)
    token_ids = Molmo2TokenIds(
        im_start_id=100278,
        im_end_id=100279,
        im_patch_id=100280,
        im_col_id=100281,
    )
    fake_mixture = SimpleNamespace(
        datasets=[[_dummy_example([1, 2, 3])]],
        weights=[1.0],
        names=["toy"],
        tokenizer=tok,
        token_ids=token_ids,
    )
    loader = MixtureDataLoaderConfig(
        global_batch_size=16,
        sequence_length=16,
        work_dir=str(tmp_path),
    ).build(fake_mixture)
    assert loader.collator.image_patch_token_id == 100280


def test_pixmo_multi_points_format_row_slices_to_max_images():
    ds = object.__new__(PixMoMultiPointsDataset)
    ds.config = PixMoMultiPointsDatasetConfig(max_images=2, styles=("multi_image_pointing",))
    ds._data = [
        {
            "images": ["a.png", "b.png", "c.png", "d.png"],
            "labels": ["cat", "dog", "bird", "fish"],
            "normalized_labels": ["cat", "dog", "bird", "fish"],
            "points": [[(10, 20)], [(30, 40)], [(50, 60)], [(70, 80)]],
            "counts": [1, 1, 1, 1],
            "masks": [None, None, None, None],
        }
    ]
    out = ds._format_row(0, np.random.RandomState(0))
    assert out["image"] == ["a.png", "b.png"]
    assert out["labels"] == ["cat", "dog"]
    assert out["normalized_labels"] == ["cat", "dog"]
    assert len(out["points"]) == 2
    assert len(out["counts"]) == 2
    assert len(out["masks"]) == 2
    assert out["metadata"]["image_paths"] == ["a.png", "b.png"]


def test_packing_floor_div_sft_telemetry_and_sft_features_preserved():
    # Floor-div quantized max_len prevents exceeding exact max_len.
    c = PackingConstraint("input_ids", max_len=1000, allow_shortcut=True, weight=1.0, granularity=3)
    assert c.get_quantized_max_len() == 333  # floor(1000 / 3), not ceil (334 -> 1002!)
    assert is_at_token_capacity(1024, 1024) is True
    assert is_at_token_capacity(500, 1024) is False

    packer = DynamicPacker(
        4,
        [
            PackingConstraint("input_ids", 10, True, 1.0, 3),
            PackingConstraint("images", 10, False, 1.0, 1),
        ],
    )
    packs = []
    for length in [4, 4, 2, 4, 2, 4]:
        res = packer(_dummy_example(list(range(length))))
        if res is not None:
            packs.append(res)
    packs.extend(packer.flush())
    assert all(len(p["input_ids"]) <= 10 for p in packs)

    # sft_common: track_row_skips + OLMoConfigurationError fail-fast + SFT olmo35 preserved.
    assert "olmo35" in SFT_MESSAGE_FORMATS

    class _FlakyDS:
        _warned = 0

        def _build(self, i: int):
            if i == 0:
                raise ValueError("corrupt image")
            return {"ok": i}

    ds = _FlakyDS()
    with track_row_skips() as get_skips:
        row = get_example_with_skip(ds, 0, 3)
        assert row == {"ok": 1}
        assert get_skips() == 1
    assert ds._row_skip_count == 1
    assert ds._row_skip_by_error == {"ValueError": 1}

    class _FatalDS:
        def _build(self, i: int):
            raise OLMoConfigurationError("bad config")

    with pytest.raises(OLMoConfigurationError, match="bad config"):
        get_example_with_skip(_FatalDS(), 0, 5)

    # alignment: active-label mask ignores -100 while reserved_slot_tokens field stays present.
    assert hasattr(MultimodalMixtureConfig, "reserved_slot_tokens")

    @dataclass
    class _ToyMixture(MultimodalMixtureConfig):
        def build_tokenizer(self):
            return SimpleNamespace(pad_token_id=0, eos_token_id=1), Molmo2TokenIds(10, 11, 12, 13)

        def build_sources(self, tokenizer, token_ids):
            del tokenizer, token_ids
            # 3 tokens with loss_mask=1, but 1 token has label=-100 -> active weight = 2.0!
            return {"toy": [_dummy_example([1, 2, 3], labels=[-100, 2, 3])]}

    means = _ToyMixture(tokenizer=TokenizerConfig.dolma2()).estimate_mean_loss_weights(
        samples_per_source=1, seed=0
    )
    assert means == {"toy": 2.0}


def test_v8_schema_configs_round_trip():
    emo = EmoRouterConfig.from_dict(
        {
            "eos_token_id": 100257,
            "min_document_expert_pool": 8,
            "max_document_expert_pool": 256,
            "eval_document_expert_pool": 256,
            "causal_pool": True,
            "reuse_routing_in_recompute": True,
        }
    )
    assert emo.reuse_routing_in_recompute is True

    opt = MultimodalOLMoDDPOptimizerConfig.from_dict(
        {"lr": 1.3e-4, "skip_spike_steps": False, "skip_nonfinite_grad_steps": True}
    )
    assert opt.skip_spike_steps is False

    # Verify v8 config file loads cleanly when available on Weka.
    v8_cfg_path = "/weka/oe-training-default/rustin/small-v8/tpu-ckpts/tpu-v8-3k-mt-a3-emofixf-r9text/v8_multimodal_olmo_core_config.json"
    if os.path.exists(v8_cfg_path):
        import json

        with open(v8_cfg_path) as f:
            raw = json.load(f)
        mm_cfg = MultimodalLMConfig.from_dict(raw["model"])
        assert mm_cfg.connector.pre_norm is True
        assert mm_cfg.splice_before_embedding_norm is True
        assert mm_cfg.bidirectional_image_attention is True
        conn = mm_cfg.connector.build(init_device="meta")
        names = {n for n, _ in conn.named_parameters()}
        assert {"input_norm.weight", "projector_input_norm.weight"} <= names
