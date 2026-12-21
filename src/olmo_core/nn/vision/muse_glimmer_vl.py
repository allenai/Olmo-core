"""
Native **Muse Glimmer** (HF ``MuseGlimmerForConditionalGeneration``, ``model_type: muse_glimmer``,
e.g. ``meta-models/Muse-Glimmer-1.5-30B``) for image + text inference, ported 1:1 from the
transformers implementation (5.15+).

Text decoder (:class:`MuseGlimmerTextModel`, HF ``muse_glimmer_text``), per block:

.. code-block:: text

    h   = x + post_attention_norm(attention(attention_norm(x)))
    out = h + post_feed_forward_norm(swiglu(feed_forward_norm(h)))

- the four block norms are "centered" RMSNorms (``x * rsqrt(mean(x^2) + eps) * (1 + w)``); the
  two post-norms use ``post_norm_eps``;
- attention: GQA with weightless q/k RMSNorm, queries then scaled by ``qk_scale_factor`` (on top of
  the usual ``1 / sqrt(head_dim)``), RoPE only on layers with a non-zero ``layer_rope_theta``
  (the global layers are NoPE), a ``sliding_window`` on the ``sliding_attention`` layers, and the
  output gated by ``sigmoid(gate_proj(x))`` before ``o_proj``;
- token embeddings go through a weightless RMSNorm; the final norm is a weighted RMSNorm; the
  logits are ``cap * tanh(logits * output_multiplier / cap)`` (``cap = final_logit_softcapping``).

Vision (:class:`MuseGlimmerVisionModel`, HF ``muse_glimmer_vision``): linear patch embedding of
``temporal x 3 x patch x patch`` pixels plus a learned 32x32 position table resampled bilinearly
to the image grid, pre-LN ViT blocks (bias q/k/v, GELU MLP) with an axial 2D RoPE, window
attention (32x32-patch windows) on ``window_attention`` layers and per-image attention on the
others, a final LayerNorm and a 2x2 pixel shuffle. :class:`MuseGlimmerProjector` maps the
shuffled features to the LM width (two GELU linears, a projection, a weightless RMSNorm).

:func:`load_muse_glimmer_vl_from_hf` reads the safetensors shards and returns the model with the
checkpoint's HF ``AutoProcessor``. Video inputs are not supported.
"""

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from olmo_core.nn.feed_forward import ActivationFunction, FeedForward
from olmo_core.nn.transformer.gemma4 import (
    _apply_rope,
    _rope_cos_sin,
    gemma4_rope_inv_freq,
)
from olmo_core.nn.vision.qwen3_5_vl import _MixerCache

__all__ = [
    "MuseGlimmerTextConfig",
    "MuseGlimmerTextModel",
    "MuseGlimmerVisionConfig",
    "MuseGlimmerVisionModel",
    "MuseGlimmerProjector",
    "MuseGlimmerVL",
    "load_muse_glimmer_vl_from_hf",
]

SLIDING = "sliding_attention"
FULL = "full_attention"
WINDOW = "window_attention"

Prompt = Union[
    Mapping[str, Any],
    Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
]


# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------


@dataclass
class MuseGlimmerTextConfig:
    """Architecture of the Muse Glimmer text decoder, read from an HF ``text_config``."""

    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    intermediate_size: int
    layer_types: List[str]
    layer_rope_theta: List[float]
    sliding_window: int
    rms_norm_eps: float
    post_norm_eps: float
    qk_scale_factor: float
    output_multiplier: float
    final_logit_softcapping: float
    tie_word_embeddings: bool

    @classmethod
    def from_hf(cls, tc: Mapping[str, Any]) -> "MuseGlimmerTextConfig":
        """
        Build from an HF ``text_config`` mapping.

        :raises NotImplementedError: For options the released checkpoints do not use.
        """
        if tc.get("attention_bias"):
            raise NotImplementedError("Muse Glimmer attention bias is not supported")
        if tc.get("hidden_activation", "silu") != "silu":
            raise NotImplementedError(f"activation {tc.get('hidden_activation')}")
        rope = tc.get("rope_parameters") or {}
        if rope.get("rope_type", "default") != "default":
            raise NotImplementedError(f"RoPE type {rope.get('rope_type')}")
        n_layers = tc["num_hidden_layers"]
        layer_types = list(tc["layer_types"])
        if set(layer_types) - {SLIDING, FULL}:
            raise NotImplementedError(f"layer types {sorted(set(layer_types))}")
        theta = float(rope.get("rope_theta", 500_000.0))
        layer_theta = tc.get("layer_rope_theta")
        if layer_theta is None:  # HF default: every 4th layer from the end is NoPE
            layer_theta = [0.0 if (n_layers - 1 - i) % 4 == 0 else theta for i in range(n_layers)]
        return cls(
            vocab_size=tc["vocab_size"],
            d_model=tc["hidden_size"],
            n_layers=n_layers,
            n_heads=tc["num_attention_heads"],
            n_kv_heads=tc["num_key_value_heads"],
            head_dim=tc.get("head_dim") or tc["hidden_size"] // tc["num_attention_heads"],
            intermediate_size=tc["intermediate_size"],
            layer_types=layer_types,
            layer_rope_theta=[float(t) for t in layer_theta],
            sliding_window=tc["sliding_window"],
            rms_norm_eps=tc.get("rms_norm_eps", 1e-5),
            post_norm_eps=tc.get("post_norm_eps", 1e-8),
            qk_scale_factor=float(tc.get("qk_scale_factor", 1.0)),
            output_multiplier=float(tc.get("output_multiplier", 1.0)),
            final_logit_softcapping=float(tc["final_logit_softcapping"]),
            tie_word_embeddings=bool(tc.get("tie_word_embeddings", False)),
        )


@dataclass
class MuseGlimmerVisionConfig:
    """Architecture of the Muse Glimmer vision encoder, read from an HF ``vision_config``."""

    hidden_size: int
    intermediate_size: int
    n_layers: int
    n_heads: int
    patch_size: int
    patch_temporal: int
    pos_emb_side: int
    merge_size: int
    layer_types: List[str]
    rope_theta: float
    layer_norm_eps: float

    @classmethod
    def from_hf(cls, vc: Mapping[str, Any]) -> "MuseGlimmerVisionConfig":
        """
        :raises NotImplementedError: For a non-square position table or another activation.
        """
        if vc.get("hidden_act", "gelu") != "gelu":
            raise NotImplementedError(f"activation {vc.get('hidden_act')}")
        side = vc.get("pos_emb_height", 32)
        if vc.get("pos_emb_width", 32) != side:
            raise NotImplementedError("non-square position embedding tables")
        n_layers = vc.get("num_hidden_layers", 50)
        layer_types = vc.get("layer_types") or [
            FULL if (i + 1) % 4 == 0 or i == n_layers - 1 else WINDOW for i in range(n_layers)
        ]
        if set(layer_types) - {WINDOW, FULL}:
            raise NotImplementedError(f"layer types {sorted(set(layer_types))}")
        rope = vc.get("rope_parameters") or {}
        return cls(
            hidden_size=vc.get("hidden_size", 1536),
            intermediate_size=vc.get("intermediate_size", 8960),
            n_layers=n_layers,
            n_heads=vc.get("num_attention_heads", 16),
            patch_size=vc.get("patch_size", 14),
            patch_temporal=vc.get("patch_temporal", 2),
            pos_emb_side=side,
            merge_size=vc.get("merge_size", 2),
            layer_types=list(layer_types),
            rope_theta=float(rope.get("rope_theta", 10_000.0)),
            layer_norm_eps=vc.get("layer_norm_eps", 1e-5),
        )


# ---------------------------------------------------------------------------
# Norms (HF numerics: fp32 compute, cast back)
# ---------------------------------------------------------------------------


class _PlainRMSNorm(nn.Module):
    """HF ``MuseGlimmerRMSNorm``: ``x * (mean(x^2) + eps) ** -0.5``, optionally times ``w``."""

    def __init__(
        self, size: int, eps: float, *, weight: bool, dtype: torch.dtype, init_device: str
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = (
            nn.Parameter(torch.ones(size, dtype=dtype, device=init_device)) if weight else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + self.eps, -0.5)
        if self.weight is not None:
            out = out * self.weight.float()
        return out.type_as(x)


class _CenteredRMSNorm(nn.Module):
    """HF ``MuseGlimmerTextCenteredRMSNorm``: ``x * rsqrt(mean(x^2) + eps) * (1 + w)``."""

    def __init__(self, size: int, eps: float, *, dtype: torch.dtype, init_device: str) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(size, dtype=dtype, device=init_device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * (1.0 + self.weight.float())).type_as(x)


# ---------------------------------------------------------------------------
# Text decoder
# ---------------------------------------------------------------------------


class MuseGlimmerAttention(nn.Module):
    """
    Muse Glimmer self-attention (see the module docstring).

    Takes an optional decode cache (a :class:`~olmo_core.nn.vision.qwen3_5_vl._MixerCache`):
    while prefilling one prompt it stores the keys/values; while decoding (one token per row,
    left-padded cache) it appends to them and attends to the unmasked columns, within the last
    ``sliding_window`` columns for sliding layers.
    """

    def __init__(
        self,
        cfg: MuseGlimmerTextConfig,
        layer_idx: int,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ) -> None:
        super().__init__()
        d, hd = cfg.d_model, cfg.head_dim
        self.n_heads, self.n_kv_heads, self.head_dim = cfg.n_heads, cfg.n_kv_heads, hd
        self.sliding_window = cfg.sliding_window if cfg.layer_types[layer_idx] == SLIDING else None
        self.qk_scale_factor = cfg.qk_scale_factor
        kw: Any = dict(bias=False, dtype=dtype, device=init_device)
        self.w_q = nn.Linear(d, cfg.n_heads * hd, **kw)
        self.w_k = nn.Linear(d, cfg.n_kv_heads * hd, **kw)
        self.w_v = nn.Linear(d, cfg.n_kv_heads * hd, **kw)
        self.w_gate = nn.Linear(d, cfg.n_heads * hd, **kw)
        self.w_out = nn.Linear(cfg.n_heads * hd, d, **kw)
        self.qk_norm = _PlainRMSNorm(
            hd, cfg.rms_norm_eps, weight=False, dtype=dtype, init_device=init_device
        )

    def forward(
        self,
        x: torch.Tensor,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]],
        cache: Optional[_MixerCache] = None,
    ) -> torch.Tensor:
        """
        :param x: ``(B, T, d_model)``, unpadded (prefill) or one token per row (decoding).
        :param rope: ``(cos, sin)`` of shape ``(B, T, 1, head_dim)``, ``None`` for NoPE layers.
        :param cache: Optional decode cache.
        """
        B, T, _ = x.shape
        q = self.qk_norm(self.w_q(x).view(B, T, -1, self.head_dim)) * self.qk_scale_factor
        k = self.qk_norm(self.w_k(x).view(B, T, -1, self.head_dim))
        v = self.w_v(x).view(B, T, -1, self.head_dim)
        if rope is not None:
            q, k = _apply_rope(q, *rope), _apply_rope(k, *rope)

        attn_mask: Optional[torch.Tensor] = None
        if cache is not None and cache.decoding:
            if T != 1:
                raise RuntimeError("cached decoding feeds one token per step after the prompt")
            assert cache.k is not None and cache.v is not None and cache.mask is not None
            t = cache.length
            cache.k[:, t] = k[:, 0]
            cache.v[:, t] = v[:, 0]
            cache.mask[:, t] = True
            cache.length = t + 1
            keys, values = cache.k[:, : t + 1], cache.v[:, : t + 1]
            attn_mask = cache.mask[:, None, None, : t + 1]
            if self.sliding_window is not None:
                cols = torch.arange(t + 1, device=x.device)
                attn_mask = attn_mask & (cols > t - self.sliding_window)
        else:
            if cache is not None:
                if cache.k is not None:
                    raise RuntimeError("a prompt is prefilled in one call")
                cache.k, cache.v = k, v
            keys, values = k, v
            if self.sliding_window is not None and T > self.sliding_window:
                pos = torch.arange(T, device=x.device)
                rel = pos[:, None] - pos[None, :]
                attn_mask = ((rel >= 0) & (rel < self.sliding_window))[None, None]
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            keys.transpose(1, 2),
            values.transpose(1, 2),
            attn_mask=attn_mask,
            is_causal=attn_mask is None and T > 1,
            scale=self.head_dim**-0.5,
            enable_gqa=self.n_kv_heads != self.n_heads,
        )
        out = out.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(self.w_gate(x))
        return self.w_out(out)


class MuseGlimmerBlock(nn.Module):
    """One Muse Glimmer decoder layer (see the module docstring)."""

    def __init__(
        self,
        cfg: MuseGlimmerTextConfig,
        layer_idx: int,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ) -> None:
        super().__init__()
        d = cfg.d_model
        kw: Any = dict(dtype=dtype, init_device=init_device)
        self.rope_theta = cfg.layer_rope_theta[layer_idx]
        self.attention_norm = _CenteredRMSNorm(d, cfg.rms_norm_eps, **kw)
        self.attention = MuseGlimmerAttention(cfg, layer_idx, dtype, init_device)
        self.post_attention_norm = _CenteredRMSNorm(d, cfg.post_norm_eps, **kw)
        self.feed_forward_norm = _CenteredRMSNorm(d, cfg.rms_norm_eps, **kw)
        self.feed_forward = FeedForward(
            d_model=d,
            hidden_size=cfg.intermediate_size,
            bias=False,
            activation=ActivationFunction.silu,
            dtype=dtype,
            init_device=init_device,
        )
        self.post_feed_forward_norm = _CenteredRMSNorm(d, cfg.post_norm_eps, **kw)

    def forward(
        self,
        x: torch.Tensor,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]],
        cache: Optional[_MixerCache] = None,
    ) -> torch.Tensor:
        h = x + self.post_attention_norm(self.attention(self.attention_norm(x), rope, cache))
        return h + self.post_feed_forward_norm(self.feed_forward(self.feed_forward_norm(h)))


class MuseGlimmerTextModel(nn.Module):
    """
    The Muse Glimmer decoder: normed embeddings, :class:`MuseGlimmerBlock` s, final norm, LM head
    and the scaled logit soft-cap.
    """

    def __init__(
        self,
        cfg: MuseGlimmerTextConfig,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.embeddings = nn.Embedding(cfg.vocab_size, cfg.d_model, dtype=dtype, device=init_device)
        self.embed_norm = _PlainRMSNorm(
            cfg.d_model, cfg.rms_norm_eps, weight=False, dtype=dtype, init_device=init_device
        )
        self.blocks = nn.ModuleDict(
            {str(i): MuseGlimmerBlock(cfg, i, dtype, init_device) for i in range(cfg.n_layers)}
        )
        self.norm = _PlainRMSNorm(
            cfg.d_model, cfg.rms_norm_eps, weight=True, dtype=dtype, init_device=init_device
        )
        self.w_out: Optional[nn.Linear] = None
        if not cfg.tie_word_embeddings:
            self.w_out = nn.Linear(
                cfg.d_model, cfg.vocab_size, bias=False, dtype=dtype, device=init_device
            )

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Token embeddings through the weightless embedding RMSNorm."""
        return self.embed_norm(self.embeddings(input_ids))

    def forward(
        self,
        h: torch.Tensor,
        position_ids: torch.Tensor,
        caches: Optional[Sequence[_MixerCache]] = None,
        logits_to_keep: int = 0,
    ) -> torch.Tensor:
        """
        :param h: Input embeddings ``(B, T, d_model)`` (see :meth:`embed`), unpadded.
        :param position_ids: ``(B, T)`` RoPE positions.
        :param caches: One decode cache per block, or ``None``.
        :param logits_to_keep: Return logits for only the last ``logits_to_keep`` positions
            (``0``: all).

        :returns: Soft-capped logits.
        """
        ropes: Dict[float, Tuple[torch.Tensor, torch.Tensor]] = {}
        for theta in set(self.cfg.layer_rope_theta):
            if theta:
                inv = gemma4_rope_inv_freq(self.cfg.head_dim, theta, device=h.device)
                ropes[theta] = _rope_cos_sin(position_ids, inv, h.dtype)
        for i, block in enumerate(self.blocks.values()):
            rope = ropes[block.rope_theta] if block.rope_theta else None
            h = block(h, rope, None if caches is None else caches[i])
        if logits_to_keep:
            h = h[:, -logits_to_keep:]
        h = self.norm(h)
        w = self.embeddings.weight if self.w_out is None else self.w_out.weight
        logits = F.linear(h, w)
        cap = self.cfg.final_logit_softcapping
        return torch.tanh(logits * self.cfg.output_multiplier / cap) * cap


# ---------------------------------------------------------------------------
# Vision encoder
# ---------------------------------------------------------------------------


def _interp_taps(
    index: torch.Tensor, size: torch.Tensor, side: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bilinear taps (``align_corners=False``, zero padding) on one axis of a ``side`` table."""
    src = (index.float() + 0.5) * side / size - 0.5
    floor = torch.floor(src)
    offsets = torch.arange(0, 2, device=index.device)
    raw = floor.long()[:, None] + offsets
    weights = (1 - (src[:, None] - floor[:, None] - offsets).abs()).clamp(min=0)
    weights = weights * ((raw >= 0) & (raw <= side - 1))
    return raw.clamp(0, side - 1), weights


def _pos_interp(grid_thw: torch.Tensor, side: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Indices/weights ``(n_patches, 4)`` into the flattened ``side x side`` position table.

    As HF (``grid_thw[:, [0, 2, 1]]`` into ``get_vision_interpolation_indices_and_weights``), each
    frame's raster patch index is decoded on a ``(w, h)`` grid: the reference reads the table
    with x first.
    """
    grid = grid_thw[:, [0, 2, 1]]
    counts = grid[:, 0] * grid[:, 1] * grid[:, 2]
    rows_n = torch.repeat_interleave(grid[:, 1], counts)
    cols_n = torch.repeat_interleave(grid[:, 2], counts)
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    within = (torch.arange(int(counts.sum()), device=grid.device) - starts) % (rows_n * cols_n)
    r_taps, r_w = _interp_taps(within // cols_n, rows_n, side)
    c_taps, c_w = _interp_taps(within % cols_n, cols_n, side)
    idx = (r_taps[:, :, None] * side + c_taps[:, None, :]).reshape(-1, 4)
    return idx, (r_w[:, :, None] * c_w[:, None, :]).reshape(-1, 4)


def _window_index(grid_thw: torch.Tensor, window: int) -> Tuple[torch.Tensor, List[int]]:
    """Patch order grouping ``window x window`` blocks, and the window lengths (HF's helper)."""
    index_out: List[torch.Tensor] = []
    lengths: List[int] = []
    offset = 0
    for t, h, w in grid_thw.tolist():
        index = torch.arange(t * h * w, device=grid_thw.device).reshape(t, h, w)
        pad_h, pad_w = window - h % window, window - w % window
        nh, nw = (h + pad_h) // window, (w + pad_w) // window
        padded = F.pad(index, (0, pad_w, 0, pad_h), "constant", -100)
        padded = padded.reshape(t, nh, window, nw, window).permute(0, 1, 3, 2, 4)
        padded = padded.reshape(t, nh * nw, window * window)
        lengths.extend(n for n in (padded != -100).sum(-1).reshape(-1).tolist() if n)
        flat = padded.reshape(-1)
        index_out.append(flat[flat != -100] + offset)
        offset += t * h * w
    return torch.cat(index_out), lengths


def _shuffle_index(grid_thw: torch.Tensor, merge: int) -> torch.Tensor:
    """HF ``get_vision_pixel_shuffle_index``: each ``merge x merge`` block as consecutive rows."""
    out: List[torch.Tensor] = []
    offset = 0
    for t, h, w in grid_thw.tolist():
        perm = torch.arange(h * w, device=grid_thw.device)
        perm = perm.view(h // merge, merge, w // merge, merge).permute(0, 2, 1, 3).reshape(-1)
        frames = (torch.arange(t, device=grid_thw.device) * h * w).view(t, 1)
        out.append((perm[None] + frames).reshape(-1) + offset)
        offset += t * h * w
    return torch.cat(out)


class _VisionAttention(nn.Module):
    def __init__(self, cfg: MuseGlimmerVisionConfig, dtype: torch.dtype, init_device: str) -> None:
        super().__init__()
        d = cfg.hidden_size
        self.n_heads, self.head_dim = cfg.n_heads, d // cfg.n_heads
        kw: Any = dict(bias=True, dtype=dtype, device=init_device)
        self.w_q = nn.Linear(d, d, **kw)
        self.w_k = nn.Linear(d, d, **kw)
        self.w_v = nn.Linear(d, d, **kw)
        self.w_out = nn.Linear(d, d, **kw)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, lengths: List[int]
    ) -> torch.Tensor:
        N = x.shape[0]
        q = self.w_q(x).view(N, self.n_heads, self.head_dim)
        k = self.w_k(x).view(N, self.n_heads, self.head_dim)
        v = self.w_v(x).view(N, self.n_heads, self.head_dim)
        # HF ``apply_rotary_pos_emb_vision``: rotate in fp32, cast back.
        cf, sf = cos[:, None].float(), sin[:, None].float()
        q = _apply_rope(q.float(), cf, sf).to(x.dtype)
        k = _apply_rope(k.float(), cf, sf).to(x.dtype)
        q, k, v = (t.transpose(0, 1) for t in (q, k, v))  # (H, N, D)
        outs = [
            F.scaled_dot_product_attention(qc, kc, vc)
            for qc, kc, vc in zip(
                q.split(lengths, dim=1), k.split(lengths, dim=1), v.split(lengths, dim=1)
            )
        ]
        return self.w_out(torch.cat(outs, dim=1).transpose(0, 1).reshape(N, -1))


class _VisionBlock(nn.Module):
    def __init__(self, cfg: MuseGlimmerVisionConfig, dtype: torch.dtype, init_device: str) -> None:
        super().__init__()
        d = cfg.hidden_size
        kw: Any = dict(dtype=dtype, device=init_device)
        self.norm1 = nn.LayerNorm(d, eps=1e-5, **kw)
        self.attention = _VisionAttention(cfg, dtype, init_device)
        self.norm2 = nn.LayerNorm(d, eps=1e-5, **kw)
        self.fc1 = nn.Linear(d, cfg.intermediate_size, **kw)
        self.fc2 = nn.Linear(cfg.intermediate_size, d, **kw)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, lengths: List[int]
    ) -> torch.Tensor:
        x = x + self.attention(self.norm1(x), cos, sin, lengths)
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class MuseGlimmerVisionModel(nn.Module):
    """The Muse Glimmer vision encoder (HF ``MuseGlimmerVisionModel``), ported 1:1."""

    def __init__(
        self,
        cfg: MuseGlimmerVisionConfig,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_size
        kw: Any = dict(dtype=dtype, device=init_device)
        self.patch_embedding = nn.Linear(
            cfg.patch_temporal * 3 * cfg.patch_size**2, d, bias=False, **kw
        )
        self.position_embedding = nn.Embedding(cfg.pos_emb_side**2, d, **kw)
        self.ln_pre = nn.LayerNorm(d, eps=cfg.layer_norm_eps, **kw)
        self.blocks = nn.ModuleList(
            [_VisionBlock(cfg, dtype, init_device) for _ in range(cfg.n_layers)]
        )
        self.ln_post = nn.LayerNorm(d, eps=cfg.layer_norm_eps, **kw)

    def _rope(self, pos: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        spatial = (self.cfg.hidden_size // self.cfg.n_heads) // 2
        exps = torch.arange(0, spatial, 2, dtype=torch.float, device=pos.device) / spatial
        inv_freq = 1.0 / (self.cfg.rope_theta**exps)
        freqs = pos[..., None].float() * inv_freq  # (N, 2, head_dim // 4)
        out = []
        for f in (freqs.cos(), freqs.sin()):
            f = f.flatten(1)
            out.append(torch.cat([f, f], dim=-1).to(dtype))
        return out[0], out[1]

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        """
        :param pixel_values: ``(n_patches, temporal * 3 * patch**2)`` (the processor's
            ``pixel_values``).
        :param grid_thw: ``(n_images, 3)`` patch grids (the processor's ``image_grid_thw``).

        :returns: Pixel-shuffled features ``(n_patches / merge**2, hidden * merge**2)``.
        """
        cfg = self.cfg
        dtype = self.patch_embedding.weight.dtype
        grid_thw = grid_thw.to(pixel_values.device)
        h = self.patch_embedding(pixel_values.to(dtype))
        idx, w = _pos_interp(grid_thw, cfg.pos_emb_side)
        pe = (self.position_embedding(idx) * w[:, :, None]).sum(1)
        h = self.ln_pre(h + pe.to(h.dtype))

        window_index, window_lengths = _window_index(grid_thw, cfg.pos_emb_side)
        image_lengths = torch.repeat_interleave(
            grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
        ).tolist()
        h = h[window_index]
        pos = []
        for t, gh, gw in grid_thw.tolist():
            ys, xs = torch.meshgrid(
                torch.arange(gh, device=h.device), torch.arange(gw, device=h.device), indexing="ij"
            )
            pos.append(torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1).repeat(t, 1))
        cos, sin = self._rope((torch.cat(pos) + 1)[window_index], h.dtype)

        for block, lt in zip(self.blocks, cfg.layer_types):
            h = block(h, cos, sin, window_lengths if lt == WINDOW else image_lengths)

        h = self.ln_post(h[torch.argsort(window_index)])
        m, d = cfg.merge_size, h.shape[-1]
        h = h[_shuffle_index(grid_thw, m)]
        return h.view(-1, m * m, d).permute(0, 2, 1).reshape(-1, d * m * m)


class MuseGlimmerProjector(nn.Module):
    """HF ``vision_adapter`` + ``vision_projection`` + ``perception_emb_norm``."""

    def __init__(
        self,
        in_dim: int,
        hidden: int,
        out_dim: int,
        eps: float,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ) -> None:
        super().__init__()
        kw: Any = dict(bias=False, dtype=dtype, device=init_device)
        self.fc1 = nn.Linear(in_dim, hidden, **kw)
        self.fc2 = nn.Linear(hidden, hidden, **kw)
        self.projection = nn.Linear(hidden, out_dim, **kw)
        self.norm = _PlainRMSNorm(out_dim, eps, weight=False, dtype=dtype, init_device=init_device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.projection(F.gelu(self.fc2(F.gelu(self.fc1(x))))))


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------


def _unpack(prompt: Prompt) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    if isinstance(prompt, Mapping):
        return prompt["input_ids"], prompt.get("pixel_values"), prompt.get("image_grid_thw")
    return prompt[0], prompt[1], prompt[2]


class MuseGlimmerVL(nn.Module):
    """Native multimodal Muse Glimmer: vision encoder + projector + text decoder."""

    def __init__(
        self,
        vision: MuseGlimmerVisionModel,
        projector: MuseGlimmerProjector,
        lm: MuseGlimmerTextModel,
        *,
        image_token_id: int,
    ) -> None:
        super().__init__()
        self.vision = vision
        self.projector = projector
        self.lm = lm
        self.image_token_id = image_token_id

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def image_features(
        self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor
    ) -> torch.Tensor:
        """Image tokens in LM space, ``(n_tokens, d_model)``, for the processor's tensors."""
        dtype = self.vision.patch_embedding.weight.dtype
        feats = self.vision(pixel_values.to(self.device, dtype), image_grid_thw.to(self.device))
        return self.projector(feats)

    def _embed(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor],
        image_grid_thw: Optional[torch.Tensor],
    ) -> torch.Tensor:
        is_img = input_ids == self.image_token_id
        h = self.lm.embed(torch.where(is_img, 0, input_ids))
        if pixel_values is not None:
            if image_grid_thw is None:
                raise ValueError("pixel_values need image_grid_thw")
            img = self.image_features(pixel_values, image_grid_thw)
            if img.shape[0] != int(is_img.sum()):
                raise ValueError(f"{img.shape[0]} image tokens for {int(is_img.sum())} image slots")
            h = h.clone()
            h[is_img] = img.to(h.dtype)
        return h

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        logits_to_keep: int = 0,
    ) -> torch.Tensor:
        """
        Logits for unpadded ``input_ids`` ``(B, T)`` with the processor's ``pixel_values`` and
        ``image_grid_thw`` for the images in it (in order).
        """
        input_ids = input_ids.to(self.device)
        h = self._embed(input_ids, pixel_values, image_grid_thw)
        pos = torch.arange(input_ids.shape[1], device=self.device).expand_as(input_ids)
        return self.lm(h, pos, logits_to_keep=logits_to_keep)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        *,
        max_new_tokens: int = 40,
        eos_token_ids: Sequence[int] = (),
        use_cache: bool = True,
    ) -> List[int]:
        """
        Greedy decoding for one ``(1, T)`` prompt.

        :param use_cache: Keep keys/values between steps (the prompt and its images run once).
            With ``False`` every step re-runs the whole sequence.

        :returns: The generated ids, without the prompt and without the EOS token.
        """
        if use_cache:
            return self.generate_batch(
                [(input_ids, pixel_values, image_grid_thw)],
                max_new_tokens=max_new_tokens,
                eos_token_ids=eos_token_ids,
            )[0]
        gen = input_ids.to(self.device)
        start = gen.shape[1]
        for _ in range(max_new_tokens):
            logits = self.forward(gen, pixel_values, image_grid_thw, logits_to_keep=1)
            nxt = int(logits[0, -1].argmax().item())
            if nxt in eos_token_ids:
                break
            gen = torch.cat([gen, torch.tensor([[nxt]], device=gen.device)], dim=1)
        return gen[0, start:].tolist()

    @torch.inference_mode()
    def generate_batch(
        self,
        prompts: Sequence[Prompt],
        *,
        max_new_tokens: Union[int, Sequence[int]] = 40,
        eos_token_ids: Sequence[int] = (),
    ) -> List[List[int]]:
        """
        Greedy cached decoding for several prompts at once.

        Each prompt is either the processor output for one example (a mapping with
        ``input_ids`` ``(1, T)`` and, with images, ``pixel_values`` and ``image_grid_thw``; other
        keys are ignored) or a tuple ``(input_ids, pixel_values, image_grid_thw)``. Prompts are
        prefilled one at a time; their key/value caches are then left-padded to a common length
        (with a key mask) and every step decodes one token for all unfinished prompts. A prompt
        finishes when it emits an EOS token or reaches its budget.

        :param max_new_tokens: Generation budget, one for all prompts or one per prompt.
        :param eos_token_ids: Tokens that end a prompt (not included in the output).

        :returns: Generated ids per prompt (prompt and EOS token excluded), in order.
        """
        n = len(prompts)
        if n == 0:
            return []
        budgets = (
            [int(max_new_tokens)] * n
            if isinstance(max_new_tokens, int)
            else [int(b) for b in max_new_tokens]
        )
        if len(budgets) != n:
            raise ValueError(f"got {len(budgets)} budgets for {n} prompts")
        eos = set(int(t) for t in eos_token_ids)
        outs: List[List[int]] = [[] for _ in range(n)]
        n_blocks = len(self.lm.blocks)

        per_prompt: List[List[_MixerCache]] = []
        first: List[int] = []
        next_pos: List[int] = []
        for prompt in prompts:
            input_ids, pixel_values, image_grid_thw = _unpack(prompt)
            input_ids = input_ids.to(self.device)
            if input_ids.shape[0] != 1:
                raise ValueError("each prompt must have batch size 1")
            caches = [_MixerCache() for _ in range(n_blocks)]
            T = input_ids.shape[1]
            h = self._embed(input_ids, pixel_values, image_grid_thw)
            pos = torch.arange(T, device=self.device)[None]
            logits = self.lm(h, pos, caches, logits_to_keep=1)
            first.append(int(logits[0, -1].argmax().item()))
            next_pos.append(T)
            per_prompt.append(caches)

        active: List[int] = []
        tokens: List[int] = []
        for i, tok in enumerate(first):
            if tok in eos or budgets[i] <= 0:
                continue
            outs[i].append(tok)
            if len(outs[i]) < budgets[i]:
                active.append(i)
                tokens.append(tok)
        if not active:
            return outs

        capacity = max(budgets[i] for i in active)
        caches = [
            _MixerCache.stack([per_prompt[i][j] for i in active], capacity) for j in range(n_blocks)
        ]
        del per_prompt
        pos_t = torch.tensor([next_pos[i] for i in active], device=self.device)
        while active:
            ids = torch.tensor(tokens, device=self.device).view(-1, 1)
            logits = self.lm(self.lm.embed(ids), pos_t.view(-1, 1), caches, 1)
            nxt = logits[:, -1].argmax(dim=-1).tolist()
            pos_t = pos_t + 1
            keep: List[int] = []
            tokens = []
            for row, (i, tok) in enumerate(zip(active, nxt)):
                if tok in eos:
                    continue
                outs[i].append(tok)
                if len(outs[i]) < budgets[i]:
                    keep.append(row)
                    tokens.append(tok)
            if len(keep) < len(active):
                if not keep:
                    break
                idx = torch.tensor(keep, device=self.device)
                for c in caches:
                    c.select(idx)
                pos_t = pos_t.index_select(0, idx)
                active = [active[r] for r in keep]
        return outs


# ---------------------------------------------------------------------------
# HF loading
# ---------------------------------------------------------------------------


def _iter_safetensors(model_id: str) -> Iterator[Tuple[str, torch.Tensor]]:
    from safetensors import safe_open

    from olmo_core.nn.vision.qwen4_vl import _hf_file, _read_hf_json

    try:
        shards = sorted(
            set(_read_hf_json(model_id, "model.safetensors.index.json")["weight_map"].values())
        )
    except FileNotFoundError:
        shards = ["model.safetensors"]
    for shard in shards:
        with safe_open(_hf_file(model_id, shard), framework="pt") as f:
            for key in f.keys():
                yield key, f.get_tensor(key)


def load_muse_glimmer_vl_from_hf(
    model_id: str = "meta-models/Muse-Glimmer-1.5-30B",
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    hf_state: Optional[Dict[str, torch.Tensor]] = None,
    load_processor: bool = True,
) -> Tuple[MuseGlimmerVL, Any]:
    """
    Load an HF Muse Glimmer checkpoint (``model_type: muse_glimmer``) into :class:`MuseGlimmerVL`.

    Weights are read straight from the safetensors shards, converted with
    :func:`~olmo_core.nn.hf.convert.convert_muse_glimmer_state_from_hf`, and copied into a model
    built on ``meta`` and materialized on ``device`` in ``dtype``. The model is returned in eval
    mode.

    :param model_id: An HF hub id or a local checkpoint directory.
    :param hf_state: An already-loaded checkpoint state dict to convert instead of the shards.
    :param load_processor: Also load the checkpoint's HF ``AutoProcessor`` (``None`` otherwise).

    :returns: ``(model, processor)``.
    """
    from olmo_core.nn.hf.convert import convert_muse_glimmer_state_from_hf
    from olmo_core.nn.vision.qwen4_vl import _materialize, _read_hf_json

    config = _read_hf_json(model_id, "config.json")
    if config.get("model_type") != "muse_glimmer":
        raise ValueError(
            f"{model_id} is not a muse_glimmer checkpoint ({config.get('model_type')})"
        )
    tc = dict(config["text_config"])
    if "tie_word_embeddings" in config:
        tc["tie_word_embeddings"] = config["tie_word_embeddings"]
    text_cfg = MuseGlimmerTextConfig.from_hf(tc)
    vis_cfg = MuseGlimmerVisionConfig.from_hf(config["vision_config"])
    if hf_state is None:
        hf_state = dict(_iter_safetensors(model_id))
    lm_state, vision_state, projector_state = convert_muse_glimmer_state_from_hf(config, hf_state)
    del hf_state

    m = vis_cfg.merge_size
    model = MuseGlimmerVL(
        MuseGlimmerVisionModel(vis_cfg, dtype=dtype, init_device="meta"),
        MuseGlimmerProjector(
            config.get("out_hidden_size", vis_cfg.hidden_size * m * m),
            config["projector_hidden_size"],
            text_cfg.d_model,
            text_cfg.rms_norm_eps,
            dtype=dtype,
            init_device="meta",
        ),
        MuseGlimmerTextModel(text_cfg, dtype=dtype, init_device="meta"),
        image_token_id=config["image_token_id"],
    )
    model = _materialize(model, device)
    with torch.no_grad():
        parts: List[Tuple[nn.Module, Dict[str, Any]]] = [
            (model.lm, lm_state),
            (model.vision, vision_state),
            (model.projector, projector_state),
        ]
        for part, state in parts:
            part.load_state_dict(state, strict=True)
            state.clear()
    model = model.to(device=device, dtype=dtype).eval()
    processor = None
    if load_processor:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(model_id)
    return model, processor
