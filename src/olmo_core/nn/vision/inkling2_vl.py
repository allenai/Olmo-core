"""
Native **Inkling 2 Mini** (``thinkingmachines/Inkling-2-Mini``, HF ``model_type`` ``inkling2_loop``,
architecture ``Inkling2LoopForConditionalGeneration``) for image + text inference.

The model has two parts:

1. A **ViT** (:class:`Inkling2VisionModel`, 23 pre-norm layers with layer scale, 1024 wide, 16
   heads) over native 20 x 20 patches with a class token per image, a learned 32 x 32
   position-embedding grid bilinearly resized to each image's patch grid, and 2D axial RoPE. The HF
   processor does not resize: it pads each image to a multiple of 40 px and cuts it into 40 x 40
   tiles, one LM token each (the tile's 2 x 2 native patches are concatenated and projected by
   ``Linear -> GELU -> Linear``). An ``H x W`` image therefore costs
   ``ceil(H / 40) * ceil(W / 40)`` tokens.

2. A **looped MoE LM** (:class:`Inkling2LoopTextModel`, 24 layers, 2304 wide). Each layer is
   attention + a 128-expert top-8 MoE (sigmoid router with a score-correction bias, softcapped
   SwiGLU experts) followed by depthwise causal short convolutions. Its unusual parts, all ported
   from the HF reference (``transformers`` 5.27 ``modeling_inkling2_loop.py``):

   * **Block attention residuals**: layers are grouped in blocks of 6; instead of a plain residual
     stream, each layer's attention / MLP input is a softmax mix (one learned query per input) over
     the RMS-normalized states at the block boundaries and the current partial block.
   * **Attention**: every 6th layer is global, the rest use a 1024-token sliding window. Queries and
     keys are L2-clipped, values are RMS-normalized, keys / values go through a short causal
     convolution (input-dependent taps in the global layers), each token has its own attention-sink
     logit, positions enter only as a learned relative bias over the last 1024 distances (no RoPE),
     the output is sigmoid-gated, and the global layers' queries are log-scaled past 8192 tokens.
   * **Looping**: layers 6-17 run three times with shared weights (own KV / conv caches per pass).
     Passes after the first restart from the pre-loop state and receive "messages" (an attention
     residual over the previous pass's states) through low-rank gates.
   * Output logits are softcapped at 30.

The checkpoint stores the routed experts of layers 0-19 in NVFP4 (FP4 E2M1 codes, two per byte with
the even element in the low nibble, one FP8 E4M3 scale per 16 values and a per-expert fp32 factor
``amax / outer_scale_denominator``) and of layers 20-23 in MXFP8 (FP8 E4M3 values, one E8M0 scale
``2 ** (s - 127)`` per 32 values). They are dequantized to the model dtype at load exactly as the
HF loader does (``Inkling2LoopDequantizeExperts``); every other tensor is stored in bf16 / fp32.
The multi-token-prediction head (``mtp.safetensors``) is not used.

:meth:`Inkling2VL.generate_batch` runs cached, batched greedy decoding. Preprocessing and the chat
template are the checkpoint's own HF processor (``transformers >= 5.27``).
"""

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from typing_extensions import Self

__all__ = [
    "Inkling2TextConfig",
    "Inkling2VisionConfig",
    "Inkling2VisionModel",
    "Inkling2LoopTextModel",
    "Inkling2VL",
    "dequantize_inkling2_experts",
    "convert_inkling2_state_from_hf",
    "load_inkling2_vl_from_hf",
]

#: A prompt for :meth:`Inkling2VL.generate_batch`: ``(input_ids, pixel_values, image_grid_thw)``
#: or the dict / ``BatchFeature`` the HF processor returned.
Prompt = Union[
    Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]], Mapping[str, Any]
]


# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------


@dataclass
class Inkling2TextConfig:
    """The LM part of a HF ``inkling2_loop`` config (``text_config``)."""

    vocab_size: int = 201024
    unpadded_vocab_size: int = 200058
    hidden_size: int = 2304
    num_hidden_layers: int = 24
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    swa_num_attention_heads: int = 24
    swa_num_key_value_heads: int = 8
    swa_head_dim: int = 128
    sliding_window_size: int = 1024
    d_rel: int = 16
    rel_extent: int = 1024
    log_scaling_n_floor: int = 8192
    log_scaling_alpha: float = 0.1
    rms_norm_eps: float = 1e-6
    conv_kernel_size: int = 4
    moe_intermediate_size: int = 1152
    n_routed_experts: int = 128
    num_experts_per_tok: int = 8
    route_scale: float = 8.0
    qk_l2_clip_threshold: float = 22.627416997969522
    rel_l2_clip_threshold: float = 8.0
    n_layers_per_attn_res_block: int = 6
    mlp_gate_softcap: float = 4.0
    mlp_up_softcap: float = 25.0
    final_logit_softcapping: float = 30.0
    loop_layer_index_start: int = 6
    loop_layer_index_end: int = 18
    loop_num_passes: int = 3
    loop_gate_rank: int = 64

    def is_full(self, layer_idx: int) -> bool:
        """Whether ``layer_idx`` is a global (non-sliding) attention layer."""
        return (layer_idx + 1) % 6 == 0

    def is_loop(self, layer_idx: int) -> bool:
        """Whether ``layer_idx`` is one of the looped layers."""
        return self.loop_layer_index_start <= layer_idx < self.loop_layer_index_end

    @property
    def num_loop_layers(self) -> int:
        return self.loop_layer_index_end - self.loop_layer_index_start

    @property
    def num_layer_calls(self) -> int:
        """Decoder-layer applications per forward pass (the looped layers count once per pass)."""
        return self.num_hidden_layers + (self.loop_num_passes - 1) * self.num_loop_layers

    @classmethod
    def from_hf(cls, text_config: Mapping[str, Any]) -> Self:
        """Build from a HF ``text_config`` dict (``config.json``)."""
        cfg = dict(text_config)
        if cfg.get("model_type", "inkling2_loop_text") != "inkling2_loop_text":
            raise ValueError(f"unsupported text model_type {cfg.get('model_type')!r}")
        renames = {
            "intermediate_size": "moe_intermediate_size",
            "sconv_kernel_size": "conv_kernel_size",
        }
        for old, new in renames.items():
            if old in cfg:
                cfg[new] = cfg.pop(old)
        loop = cfg.pop("loop_config", None) or {}
        cfg["loop_layer_index_start"] = loop.get("core_start", cls.loop_layer_index_start)
        cfg["loop_layer_index_end"] = loop.get("core_end", cls.loop_layer_index_end)
        cfg["loop_num_passes"] = loop.get("num_passes", cls.loop_num_passes)
        cfg["loop_gate_rank"] = loop.get("gate_rank", cls.loop_gate_rank)
        if loop.get("is_varloop", False):
            raise NotImplementedError("variable-depth looping is not supported")
        if int(cfg.get("n_shared_experts", 0) or 0) != 0:
            raise NotImplementedError("shared experts are not supported")
        for flag, want in (
            ("use_value_norm_no_gamma", True),
            ("attn_res_normalize_values", True),
            ("use_gate_bias", True),
            ("q_bias", False),
            ("o_bias", False),
        ):
            if flag in cfg and bool(cfg[flag]) != want:
                raise NotImplementedError(f"{flag}={cfg[flag]} is not supported")
        names = set(cls.__dataclass_fields__)
        out = cls(**{k: v for k, v in cfg.items() if k in names})
        if "local_layer_ids" in cfg:
            local = [i for i in range(out.num_hidden_layers) if not out.is_full(i)]
            if sorted(cfg["local_layer_ids"]) != local:
                raise NotImplementedError(f"unsupported local_layer_ids {cfg['local_layer_ids']}")
        if (
            out.loop_layer_index_start % out.n_layers_per_attn_res_block
            or out.loop_layer_index_end % out.n_layers_per_attn_res_block
            or out.loop_layer_index_start <= 0
        ):
            raise ValueError("loop bounds must be positive multiples of the block size")
        return out


@dataclass
class Inkling2VisionConfig:
    """The vision part of a HF ``inkling2_loop`` config (``vision_config``)."""

    hidden_size: int = 1024
    num_hidden_layers: int = 23
    num_attention_heads: int = 16
    mlp_ratio: float = 4.0
    patch_size: int = 20
    spatial_merge_size: int = 2
    posemb_grid_size: int = 32
    projection_hidden_dim: int = 4096
    text_hidden_size: int = 2304
    layer_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    num_channels: int = 3

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def intermediate_size(self) -> int:
        return int(self.hidden_size * self.mlp_ratio)

    @classmethod
    def from_hf(cls, vision_config: Mapping[str, Any]) -> Self:
        """Build from a HF ``vision_config`` dict (``config.json``)."""
        cfg = dict(vision_config)
        if cfg.get("model_type", "inkling2_vision") != "inkling2_vision":
            raise ValueError(f"unsupported vision model_type {cfg.get('model_type')!r}")
        if cfg.get("projector_bias", False):
            raise NotImplementedError("projector biases are not supported")
        if cfg.get("hidden_act", "gelu") != "gelu":
            raise NotImplementedError(f"vision hidden_act {cfg['hidden_act']!r}")
        if int(cfg.get("temporal_patch_size", 2)) != 2:
            raise NotImplementedError("unsupported temporal_patch_size")
        if "native_patch_size" in cfg:
            cfg["patch_size"] = cfg.pop("native_patch_size")
        if "adapter_merge_size" in cfg:
            cfg["spatial_merge_size"] = cfg.pop("adapter_merge_size")
        rope = cfg.get("rope_parameters") or {}
        if rope.get("rope_type", "axial") != "axial":
            raise NotImplementedError(f"vision rope_type {rope.get('rope_type')!r}")
        if "rope_theta" in rope:
            cfg["rope_theta"] = rope["rope_theta"]
        names = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in cfg.items() if k in names})


# ---------------------------------------------------------------------------
# Vision tower
# ---------------------------------------------------------------------------


def _interp_taps(
    index: torch.Tensor, size: torch.Tensor, side: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bilinear (``align_corners=False``, border-clamped) taps of ``index`` on an axis of ``size``
    into a ``side``-long table."""
    src = (index.float() + 0.5) * side / size - 0.5
    floor = torch.floor(src)
    offsets = torch.arange(0, 2, device=index.device)
    taps = (floor.long()[:, None] + offsets).clamp(0, side - 1)
    weights = (1 - (src[:, None] - floor[:, None] - offsets).abs()).clamp(min=0)
    return taps, weights


def _merge_order_rows_cols(
    patch_grid: torch.Tensor, merge: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(row, col, height, width)`` of every native patch, images concatenated, each image's
    patches in spatial-merge-block order (``merge x merge`` blocks in raster order, raster inside).
    """
    rows, cols, hs, ws = [], [], [], []
    for h, w in patch_grid.tolist():
        r, c = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        shape = (h // merge, merge, w // merge, merge)
        rows.append(r.reshape(shape).transpose(1, 2).flatten())
        cols.append(c.reshape(shape).transpose(1, 2).flatten())
        hs.append(torch.full((h * w,), h))
        ws.append(torch.full((h * w,), w))
    return torch.cat(rows), torch.cat(cols), torch.cat(hs), torch.cat(ws)


def _rotate_pairwise(x: torch.Tensor) -> torch.Tensor:
    x = x.view(*x.shape[:-1], -1, 2)
    x1, x2 = x.unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(start_dim=-2)


class _VisionBlock(nn.Module):
    def __init__(self, cfg: Inkling2VisionConfig, dtype: torch.dtype, device: str) -> None:
        super().__init__()
        d = cfg.hidden_size
        kw: Dict[str, Any] = dict(dtype=dtype, device=device)
        self.cfg = cfg
        self.ln1 = nn.LayerNorm(d, eps=cfg.layer_norm_eps, **kw)
        self.ln2 = nn.LayerNorm(d, eps=cfg.layer_norm_eps, **kw)
        self.q = nn.Linear(d, d, **kw)
        self.k = nn.Linear(d, d, **kw)
        self.v = nn.Linear(d, d, **kw)
        self.o = nn.Linear(d, d, **kw)
        self.fc1 = nn.Linear(d, cfg.intermediate_size, **kw)
        self.fc2 = nn.Linear(cfg.intermediate_size, d, **kw)
        self.ls1 = nn.Parameter(torch.empty(d, **kw))
        self.ls2 = nn.Parameter(torch.empty(d, **kw))

    def _attn(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, lengths: List[int]):
        n, heads, hd = x.shape[0], self.cfg.num_attention_heads, self.cfg.head_dim
        q = self.q(x).view(n, heads, hd)
        k = self.k(x).view(n, heads, hd)
        v = self.v(x).view(n, heads, hd)
        cos_, sin_ = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
        qf, kf = q.float(), k.float()
        q = (qf * cos_ + _rotate_pairwise(qf) * sin_).to(v.dtype)
        k = (kf * cos_ + _rotate_pairwise(kf) * sin_).to(v.dtype)
        outs = []
        start = 0
        for length in lengths:
            sl = slice(start, start + length)
            outs.append(
                F.scaled_dot_product_attention(
                    q[sl].transpose(0, 1)[None],
                    k[sl].transpose(0, 1)[None],
                    v[sl].transpose(0, 1)[None],
                )[0].transpose(0, 1)
            )
            start += length
        return self.o(torch.cat(outs).reshape(n, -1))

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, lengths: List[int]
    ) -> torch.Tensor:
        x = x + self.ls1 * self._attn(self.ln1(x), cos, sin, lengths)
        return x + self.ls2 * self.fc2(F.gelu(self.fc1(self.ln2(x))))


class Inkling2VisionModel(nn.Module):
    """The Inkling 2 ViT plus its 2 x 2 merge projector; returns one LM-width row per LM token."""

    def __init__(
        self, cfg: Inkling2VisionConfig, *, dtype: torch.dtype = torch.float32, device: str = "cpu"
    ) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_size
        kw: Dict[str, Any] = dict(dtype=dtype, device=device)
        self.patch_embed = nn.Linear(cfg.num_channels * cfg.patch_size**2, d, bias=False, **kw)
        self.pos_embed = nn.Parameter(torch.empty(cfg.posemb_grid_size**2, d, **kw))
        self.cls = nn.Parameter(torch.empty(d, **kw))
        self.cls_pos = nn.Parameter(torch.empty(d, **kw))
        self.ln_pre = nn.LayerNorm(d, eps=cfg.layer_norm_eps, **kw)
        self.blocks = nn.ModuleList(
            [_VisionBlock(cfg, dtype, device) for _ in range(cfg.num_hidden_layers)]
        )
        merged = cfg.spatial_merge_size**2 * d
        self.proj_in = nn.Linear(merged, cfg.projection_hidden_dim, bias=False, **kw)
        self.proj_out = nn.Linear(cfg.projection_hidden_dim, cfg.text_hidden_size, bias=False, **kw)

    def forward(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> torch.Tensor:
        """
        :param pixel_values: ``(num_lm_tokens, 40, 40, 3)`` tiles in ``[-1, 1]`` as the HF processor
            returns them (images concatenated, each in raster order).
        :param image_grid_thw: ``(num_images, 3)``: ``(1, rows, cols)`` in LM tokens per image.

        :returns: ``(num_lm_tokens, text_hidden_size)``.
        """
        cfg = self.cfg
        merge, patch, side = cfg.spatial_merge_size, cfg.patch_size, cfg.posemb_grid_size
        device = self.patch_embed.weight.device
        grid = image_grid_thw.cpu().long()
        if bool((grid[:, 0] != 1).any()):
            raise NotImplementedError("video inputs are not supported")
        patch_grid = grid[:, 1:] * merge
        per_image = patch_grid.prod(-1)
        num_patches = int(per_image.sum())
        if pixel_values.shape[0] * merge**2 != num_patches:
            raise ValueError("pixel_values do not match image_grid_thw")

        x = pixel_values.to(device, self.patch_embed.weight.dtype)
        x = x.reshape(-1, merge, patch, merge, patch, x.shape[-1]).transpose(2, 3)
        emb = self.patch_embed(x.reshape(-1, self.patch_embed.in_features))

        row, col, hs, ws = _merge_order_rows_cols(patch_grid, merge)
        h_taps, h_w = _interp_taps(row, hs, side)
        w_taps, w_w = _interp_taps(col, ws, side)
        idx = (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, 4).to(device)
        wts = (h_w[:, :, None] * w_w[:, None, :]).reshape(-1, 4).to(device)
        pos = (F.embedding(idx, self.pos_embed) * wts[:, :, None]).sum(1)
        emb = emb + pos.to(emb.dtype)

        # Each image's sequence is its class token, then its patches.
        image_ids = torch.arange(1, grid.shape[0] + 1)
        patch_index = torch.arange(num_patches) + torch.repeat_interleave(image_ids, per_image)
        patch_index = patch_index.to(device)
        cls = (self.cls + self.cls_pos).to(emb.dtype)
        h = cls.repeat(num_patches + grid.shape[0], 1)
        h[patch_index] = emb
        h = self.ln_pre(h)

        # Axial RoPE: class tokens at (0, 0), patches at (row + 1, col + 1).
        pos_ids = torch.zeros(h.shape[0], 2, dtype=torch.long, device=device)
        pos_ids[patch_index] = torch.stack([row, col], -1).to(device) + 1
        hd = cfg.head_dim // 2
        inv_freq = 1.0 / (
            cfg.rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float, device=device) / hd)
        )
        freqs = pos_ids[..., None].float() * inv_freq
        cos, sin = freqs.cos(), freqs.sin()
        cos = torch.cat([cos[:, 1], cos[:, 0]], -1).repeat_interleave(2, -1)
        sin = torch.cat([sin[:, 1], sin[:, 0]], -1).repeat_interleave(2, -1)

        lengths = (per_image + 1).tolist()
        for block in self.blocks:
            h = block(h, cos, sin, lengths)
        feats = h[patch_index].reshape(-1, merge**2 * h.shape[-1])
        return self.proj_out(F.gelu(self.proj_in(feats)))


# ---------------------------------------------------------------------------
# LM building blocks
# ---------------------------------------------------------------------------


def _unweighted_rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dtype = x.dtype
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)).to(dtype)


def _l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    """Scale each last-dim vector (fp32) down to L2 norm ``threshold`` when longer."""
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (threshold / (norm + 1e-6)).clamp(max=1.0)


def _softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


class _RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float, dtype: torch.dtype, device: str) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d, dtype=dtype, device=device))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * x).to(dtype)


class _LayerCache:
    """
    Decoding state of one decoder-layer application: attention keys / values (after their
    convolution and norm) with each key's absolute position (``-1`` marks left padding), and the
    last ``kernel_size - 1`` inputs of each short convolution.
    """

    def __init__(self) -> None:
        self.k: Optional[torch.Tensor] = None  # (B, H_kv, S, d)
        self.v: Optional[torch.Tensor] = None
        self.kpos: Optional[torch.Tensor] = None  # (B, S)
        self.tails: Dict[str, torch.Tensor] = {}  # name -> (B, C, kernel - 1), fp32

    def append(
        self, k: torch.Tensor, v: torch.Tensor, kpos: torch.Tensor, window: Optional[int]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.k is not None:
            assert self.v is not None and self.kpos is not None
            k = torch.cat([self.k, k], dim=2)
            v = torch.cat([self.v, v], dim=2)
            kpos = torch.cat([self.kpos, kpos], dim=1)
        self.k, self.v, self.kpos = k, v, kpos
        if window is not None and k.shape[2] > window:
            # Later queries of a sliding layer never look further back than ``window`` keys;
            # every row's keys are right-aligned, so the last ``window`` columns hold all of them.
            # (This call's own queries still see every key.)
            self.k, self.v = k[:, :, -window:], v[:, :, -window:]
            self.kpos = kpos[:, -window:]
        return k, v, kpos

    def select(self, idx: torch.Tensor) -> None:
        """Keep only batch rows ``idx``."""
        assert self.k is not None and self.v is not None and self.kpos is not None
        self.k, self.v, self.kpos = self.k[idx], self.v[idx], self.kpos[idx]
        self.tails = {name: t[idx] for name, t in self.tails.items()}

    @staticmethod
    def stack(caches: Sequence["_LayerCache"]) -> "_LayerCache":
        """Stack single-row caches along the batch, left-padding the keys / values."""
        out = _LayerCache()
        length = max(c.k.shape[2] for c in caches if c.k is not None)
        ks, vs, ps = [], [], []
        for c in caches:
            assert c.k is not None and c.v is not None and c.kpos is not None
            pad = length - c.k.shape[2]
            ks.append(F.pad(c.k, (0, 0, pad, 0)))
            vs.append(F.pad(c.v, (0, 0, pad, 0)))
            ps.append(F.pad(c.kpos, (pad, 0), value=-1))
        out.k, out.v, out.kpos = torch.cat(ks), torch.cat(vs), torch.cat(ps)
        out.tails = {name: torch.cat([c.tails[name] for c in caches]) for name in caches[0].tails}
        return out


def _conv_input(x: torch.Tensor, cache: Optional[_LayerCache], name: str, k: int) -> torch.Tensor:
    """``(B, C, k - 1 + T)`` conv input: the cached tail (zeros at sequence start), then ``x``
    ``(B, C, T)`` (fp32); updates the cache's tail."""
    tail = None if cache is None else cache.tails.get(name)
    if tail is None:
        tail = x.new_zeros(x.shape[0], x.shape[1], k - 1)
    full = torch.cat([tail, x], dim=-1)
    if cache is not None:
        cache.tails[name] = full[:, :, -(k - 1) :].clone()
    return full


class _ShortConv(nn.Module):
    """Depthwise causal conv over time with a scaled residual, computed in fp32."""

    def __init__(self, channels: int, kernel: int, name: str, device: str) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, 1, kernel, device=device))
        self.kernel = kernel
        self.name = name

    def forward(self, x: torch.Tensor, cache: Optional[_LayerCache]) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        full = _conv_input(xf.transpose(1, 2), cache, self.name, self.kernel)
        out = F.conv1d(full.to(self.weight.dtype), self.weight, groups=x.shape[-1])
        out = out.transpose(1, 2).to(xf.dtype)
        return ((out + xf) / math.sqrt(self.kernel + 1)).to(dtype)


class _DynamicConv(nn.Module):
    """Short causal conv whose taps are static per-channel weights plus per-token, per-head weights
    projected from ``dynamic_input`` (keys / values of the global layers)."""

    def __init__(
        self,
        channels: int,
        input_size: int,
        heads: int,
        kernel: int,
        name: str,
        dtype: torch.dtype,
        device: str,
    ) -> None:
        super().__init__()
        self.static_weight = nn.Parameter(torch.empty(kernel, channels, dtype=dtype, device=device))
        self.weight_proj = nn.Linear(
            input_size, heads * kernel, bias=False, dtype=dtype, device=device
        )
        self.heads = heads
        self.kernel = kernel
        self.name = name

    def forward(
        self, x: torch.Tensor, dynamic_input: torch.Tensor, cache: Optional[_LayerCache]
    ) -> torch.Tensor:
        dtype = x.dtype
        B, T, C = x.shape
        k = self.kernel
        dyn = self.weight_proj(dynamic_input).view(B, T, self.heads, k)
        xf = x.float()
        weights = self.static_weight.float().T.view(self.heads, -1, k) + dyn.float().unsqueeze(-2)
        full = _conv_input(xf.transpose(1, 2), cache, self.name, k)  # (B, C, k - 1 + T)
        windows = full.unfold(-1, k, 1).flip(-1).transpose(1, 2).reshape(*weights.shape)
        out = (windows * weights).sum(-1).reshape(B, T, C)
        return ((out + xf) / math.sqrt(2 * k + 1)).to(dtype)


class _Attention(nn.Module):
    def __init__(
        self, cfg: Inkling2TextConfig, layer_idx: int, dtype: torch.dtype, device: str
    ) -> None:
        super().__init__()
        self.full = cfg.is_full(layer_idx)
        if self.full:
            heads, kv_heads, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        else:
            heads, kv_heads, hd = (
                cfg.swa_num_attention_heads,
                cfg.swa_num_key_value_heads,
                cfg.swa_head_dim,
            )
        self.heads, self.kv_heads, self.hd = heads, kv_heads, hd
        self.window = None if self.full else cfg.sliding_window_size
        self.rel_extent = cfg.rel_extent if self.full else cfg.sliding_window_size
        self.cfg = cfg
        d = cfg.hidden_size
        kw: Dict[str, Any] = dict(dtype=dtype, device=device)
        self.q_proj = nn.Linear(d, heads * hd, bias=False, **kw)
        self.q_scale = nn.Parameter(torch.empty(heads, hd, **kw))
        self.k_proj = nn.Linear(d, kv_heads * hd, bias=False, **kw)
        self.v_proj = nn.Linear(d, kv_heads * hd, bias=False, **kw)
        kernel = cfg.conv_kernel_size
        self.k_conv: nn.Module
        self.v_conv: nn.Module
        if self.full:
            self.k_conv = _DynamicConv(kv_heads * hd, d, kv_heads, kernel, "k", dtype, device)
            self.v_conv = _DynamicConv(kv_heads * hd, d, kv_heads, kernel, "v", dtype, device)
        else:
            self.k_conv = _ShortConv(kv_heads * hd, kernel, "k", device)
            self.v_conv = _ShortConv(kv_heads * hd, kernel, "v", device)
        self.gate_proj = nn.Linear(d, heads * hd, bias=False, **kw)
        self.o_proj = nn.Linear(heads * hd, d, bias=False, **kw)
        self.sink_proj = nn.Linear(d, heads, bias=False, **kw)
        self.rel_proj_in = nn.Linear(d, heads * cfg.d_rel, bias=False, **kw)
        self.rel_scale = nn.Parameter(torch.empty(heads, cfg.d_rel, **kw))
        self.rel_table = nn.Parameter(torch.empty(cfg.d_rel, self.rel_extent, **kw))

    def _log_scale(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        scale = 1.0 + self.cfg.log_scaling_alpha * torch.log(
            ((positions + 1).float() / self.cfg.log_scaling_n_floor).clamp(min=1.0)
        )
        return (x.float() * scale[..., None, None]).to(x.dtype)

    def _scaled_clip(
        self, x: torch.Tensor, scale: torch.Tensor, threshold: float, positions: torch.Tensor
    ) -> torch.Tensor:
        dtype = x.dtype
        x = _l2_clip(x.float() * scale.float(), threshold).to(dtype)
        return self._log_scale(x, positions) if self.full else x

    def _kv(
        self,
        x: torch.Tensor,
        proj: nn.Linear,
        conv: nn.Module,
        is_key: bool,
        cache: Optional[_LayerCache],
    ) -> torch.Tensor:
        states = proj(x)
        states = conv(states, x, cache) if self.full else conv(states, cache)
        states = states.view(*states.shape[:-1], -1, self.hd)
        if is_key:
            states = _l2_clip(states.float(), self.cfg.qk_l2_clip_threshold).to(states.dtype)
        else:
            states = _unweighted_rms(states, self.cfg.rms_norm_eps)
        return states.transpose(1, 2)

    def forward(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        xv: torch.Tensor,
        positions: torch.Tensor,
        cache: Optional[_LayerCache],
    ) -> torch.Tensor:
        """
        :param xq: Query input ``(B, T, d)``; also the input of the sinks, the relative bias and
            the output gate.
        :param xk: Key input (also the dynamic key-conv weights' input).
        :param xv: Value input.
        :param positions: ``(B, T)`` absolute positions.
        """
        B, T, _ = xq.shape
        cfg = self.cfg
        q = self.q_proj(xq).view(B, T, -1, self.hd)
        q = self._scaled_clip(q, self.q_scale, cfg.qk_l2_clip_threshold, positions).transpose(1, 2)
        k = self._kv(xk, self.k_proj, self.k_conv, True, cache)
        v = self._kv(xv, self.v_proj, self.v_conv, False, cache)
        kpos = positions
        if cache is not None:
            k, v, kpos = cache.append(k, v, positions, self.window)

        rel = self.rel_proj_in(xq).view(B, T, self.heads, -1)
        rel = self._scaled_clip(rel, self.rel_scale, cfg.rel_l2_clip_threshold, positions)
        rel_logits = (rel @ self.rel_table).transpose(1, 2)  # (B, heads, T, extent)
        sinks = self.sink_proj(xq).transpose(1, 2).unsqueeze(-1)  # (B, heads, T, 1)

        groups = self.heads // self.kv_heads
        S = k.shape[2]
        k = k[:, :, None].expand(B, self.kv_heads, groups, S, self.hd).reshape(B, -1, S, self.hd)
        v = v[:, :, None].expand(B, self.kv_heads, groups, S, self.hd).reshape(B, -1, S, self.hd)
        min_val = torch.finfo(q.dtype).min
        scaling = self.hd**-0.5
        outs = []
        # Query chunks bound the (T, S) score memory of long prompts; rows are independent.
        chunk = T if T <= 4096 else 2048
        for s in range(0, T, chunk):
            e = min(T, s + chunk)
            dist = positions[:, s:e, None] - kpos[:, None, :]  # (B, t, S)
            allowed = (dist >= 0) & (kpos[:, None, :] >= 0)
            if self.window is not None:
                allowed &= dist < self.window
            gather = dist.clamp(0, self.rel_extent - 1)[:, None].expand(B, self.heads, -1, -1)
            bias = rel_logits[:, :, s:e].gather(-1, gather)
            bias = bias.masked_fill(((dist < 0) | (dist >= self.rel_extent))[:, None], 0.0)
            mask = torch.zeros(dist.shape, dtype=q.dtype, device=q.device).masked_fill(
                ~allowed, min_val
            )[:, None]
            scores = torch.matmul(q[:, :, s:e], k.transpose(2, 3)) * scaling
            scores = scores + bias
            scores = scores + mask
            probs = F.softmax(torch.cat([scores, sinks[:, :, s:e]], dim=-1).float(), dim=-1)
            outs.append(torch.matmul(probs[..., :-1].to(q.dtype), v))
        attn = torch.cat(outs, dim=2).transpose(1, 2).reshape(B, T, -1)
        gate = torch.sigmoid(self.gate_proj(xq).float())
        return self.o_proj((attn.float() * gate).to(attn.dtype))


class _MoE(nn.Module):
    """Sigmoid-routed top-k experts with softcapped SwiGLU, accumulated in fp32 like the HF
    reference."""

    def __init__(self, cfg: Inkling2TextConfig, dtype: torch.dtype, device: str) -> None:
        super().__init__()
        d, i, e = cfg.hidden_size, cfg.moe_intermediate_size, cfg.n_routed_experts
        self.cfg = cfg
        self.router = nn.Parameter(torch.empty(e, d, device=device))
        self.router_bias = nn.Parameter(torch.empty(e, device=device))
        #: ``(E, 2 * I, d)``: gate rows, then up rows.
        self.gate_up = nn.Parameter(torch.empty(e, 2 * i, d, dtype=dtype, device=device))
        self.down = nn.Parameter(torch.empty(e, d, i, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        B, T, d = x.shape
        flat = x.reshape(-1, d)
        scores = torch.sigmoid(F.linear(flat.float(), self.router))
        top = torch.topk(
            scores + self.router_bias, cfg.num_experts_per_tok, dim=-1, sorted=False
        ).indices
        w = scores.gather(1, top)
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-20) * cfg.route_scale
        out = torch.zeros_like(flat, dtype=torch.float32)
        num_experts = cfg.n_routed_experts
        with torch.no_grad():
            expert_mask = F.one_hot(top, num_classes=num_experts + 1).permute(2, 1, 0)
            hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit[:, 0].tolist():
            if e == num_experts:
                continue
            k_pos, tok = torch.where(expert_mask[e])
            h = F.linear(flat[tok], self.gate_up[e])
            gate, up = h.chunk(2, dim=-1)
            gate, up = gate.float(), up.float()
            h = (
                _softcap(gate, cfg.mlp_gate_softcap)
                * torch.sigmoid(gate)
                * _softcap(up, cfg.mlp_up_softcap)
            ).to(flat.dtype)
            h = F.linear(h, self.down[e]) * w[tok, k_pos, None]
            out.index_add_(0, tok, h.to(out.dtype))
        return out.to(x.dtype).reshape(B, T, d)


class _BlockAttnRes(nn.Module):
    """Softmax mix of the RMS-normalized block states and partial block, one learned query per
    output (fp32)."""

    def __init__(self, d: int, num_queries: int, device: str) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.empty(num_queries, d, device=device))

    @staticmethod
    def mix(queries: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """``queries`` ``(Q, d)`` over ``states`` ``(B, T, S, d)`` (normalized here) ->
        ``(B, T, Q, d)``."""
        states = _unweighted_rms(states.float())
        d = states.shape[-1]
        q = queries.float().expand(*states.shape[:-2], -1, -1)
        probs = F.softmax(torch.matmul(q, states.transpose(-1, -2)) * d**-0.5, dim=-1)
        return torch.matmul(probs.to(torch.float32), states)

    def forward(self, block_states: torch.Tensor, partial: torch.Tensor) -> List[torch.Tensor]:
        stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2)
        return list(self.mix(self.query, stacked).unbind(-2))


class _MessageGate(nn.Module):
    """``(1 - forget) * h + gain * message`` with low-rank tanh gates of both (fp32)."""

    def __init__(self, cfg: Inkling2TextConfig, dtype: torch.dtype, device: str) -> None:
        super().__init__()
        d, r = cfg.hidden_size, cfg.loop_gate_rank
        self.down = nn.Linear(2 * d, r, bias=False, dtype=dtype, device=device)
        self.forget = nn.Linear(r, d, bias=False, device=device)
        self.gain = nn.Linear(r, d, bias=False, device=device)
        self.eps = cfg.rms_norm_eps

    def forward(self, h: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        h, message = h.float(), message.float()
        g = torch.cat([_unweighted_rms(h, self.eps), _unweighted_rms(message, self.eps)], dim=-1)
        g = self.down(g.to(self.down.weight.dtype)).float()
        return (1 - torch.tanh(self.forget(g))) * h + torch.tanh(self.gain(g)) * message


class _DecoderLayer(nn.Module):
    def __init__(
        self, cfg: Inkling2TextConfig, layer_idx: int, dtype: torch.dtype, device: str
    ) -> None:
        super().__init__()
        d = cfg.hidden_size
        self.full = cfg.is_full(layer_idx)
        self.loop = cfg.is_loop(layer_idx)
        self.is_block_boundary = layer_idx % cfg.n_layers_per_attn_res_block == 0
        self.attn_input: Optional[_BlockAttnRes] = (
            _BlockAttnRes(d, 3 if self.full else 1, device) if layer_idx > 0 else None
        )
        self.mlp_input = _BlockAttnRes(d, 1, device)
        self.attn = _Attention(cfg, layer_idx, dtype, device)
        self.mlp = _MoE(cfg, dtype, device)
        eps = cfg.rms_norm_eps
        if self.full:
            self.q_norm = _RMSNorm(d, eps, dtype, device)
            self.k_norm = _RMSNorm(d, eps, dtype, device)
            self.v_norm = _RMSNorm(d, eps, dtype, device)
        else:
            self.attn_norm = _RMSNorm(d, eps, dtype, device)
        self.mlp_norm = _RMSNorm(d, eps, dtype, device)
        self.attn_conv = _ShortConv(d, cfg.conv_kernel_size, "attn", device)
        self.mlp_conv = _ShortConv(d, cfg.conv_kernel_size, "mlp", device)
        if self.loop:
            self.gates = nn.ModuleDict({n: _MessageGate(cfg, dtype, device) for n in "qkvm"})

    def forward(
        self,
        h: torch.Tensor,
        block_states: torch.Tensor,
        positions: torch.Tensor,
        cache: Optional[_LayerCache],
        messages: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dtype = h.dtype
        block_residual = h
        if self.full:
            if self.attn_input is None:
                xq = xk = xv = h
            else:
                xq, xk, xv = self.attn_input(block_states, h)
            if messages is not None:
                mq, mk, mv, _ = messages.unbind(-2)
                xq, xk, xv = (
                    self.gates["q"](xq, mq),
                    self.gates["k"](xk, mk),
                    self.gates["v"](xv, mv),
                )
            xq = self.q_norm(xq).to(dtype)
            xk = self.k_norm(xk).to(dtype)
            xv = self.v_norm(xv).to(dtype)
        else:
            x = h if self.attn_input is None else self.attn_input(block_states, h)[0]
            if messages is None:
                xq = xk = xv = self.attn_norm(x).to(dtype)
            else:
                mq, mk, mv, _ = messages.unbind(-2)
                xq = self.attn_norm(self.gates["q"](x, mq)).to(dtype)
                xk = self.attn_norm(self.gates["k"](x, mk)).to(dtype)
                xv = self.attn_norm(self.gates["v"](x, mv)).to(dtype)
        a = self.attn(xq, xk, xv, positions, cache)
        a = self.attn_conv(a, cache)

        residual = a = a.float()
        if self.is_block_boundary:
            block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
        else:
            residual = a = block_residual.float() + a
        m = self.mlp_input(block_states, a)[0]
        if messages is not None:
            m = self.gates["m"](m, messages[..., 3, :])
        m = self.mlp(self.mlp_norm(m).to(dtype))
        m = self.mlp_conv(m, cache)
        return (residual + m).to(dtype)


class Inkling2LoopTextModel(nn.Module):
    """The looped Inkling 2 LM: embeddings (with an RMSNorm) -> decoder -> softcapped logits."""

    def __init__(
        self, cfg: Inkling2TextConfig, *, dtype: torch.dtype = torch.float32, device: str = "cpu"
    ) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_size
        self.embeddings = nn.Embedding(cfg.vocab_size, d, dtype=dtype, device=device)
        self.embed_norm = _RMSNorm(d, cfg.rms_norm_eps, dtype, device)
        self.layers = nn.ModuleList(
            [_DecoderLayer(cfg, i, dtype, device) for i in range(cfg.num_hidden_layers)]
        )
        self.norm = _RMSNorm(d, cfg.rms_norm_eps, dtype, device)
        self.final_input = _BlockAttnRes(d, 1, device)
        #: ``(num_loop_layers, 4, d)``: query, key, value and MLP message queries per loop layer.
        self.message_query = nn.Parameter(torch.empty(cfg.num_loop_layers, 4, d, device=device))
        self.lm_head = nn.Linear(d, cfg.unpadded_vocab_size, bias=False, dtype=dtype, device=device)

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Normalized token embeddings."""
        return self.embed_norm(self.embeddings(input_ids))

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        positions: torch.Tensor,
        caches: Optional[Sequence[_LayerCache]] = None,
        logits_to_keep: int = 0,
    ) -> torch.Tensor:
        """
        :param inputs_embeds: ``(B, T, d)``.
        :param positions: ``(B, T)`` absolute positions.
        :param caches: One :class:`_LayerCache` per layer application (``cfg.num_layer_calls``),
            read and updated in place; ``None`` for a single uncached pass.
        :param logits_to_keep: Only the last this many positions (``0``: all).

        :returns: fp32 logits ``(B, T or logits_to_keep, unpadded_vocab_size)``.
        """
        cfg = self.cfg
        start, end = cfg.loop_layer_index_start, cfg.loop_layer_index_end
        calls = iter(range(cfg.num_layer_calls))

        def run(layer: _DecoderLayer, h, block_states, messages=None):
            c = next(calls)
            new_h = layer(
                h, block_states, positions, None if caches is None else caches[c], messages
            )
            if layer.is_block_boundary:
                block_states = torch.cat([block_states, h.unsqueeze(-2)], dim=-2)
            return new_h, block_states

        h = inputs_embeds
        block_states = h.new_zeros(*h.shape[:-1], 0, h.shape[-1])
        for layer in self.layers[:start]:
            h, block_states = run(layer, h, block_states)
        pre_h, pre_blocks = h, block_states
        num_pre_blocks = pre_blocks.shape[-2]
        for layer in self.layers[start:end]:
            h, block_states = run(layer, h, block_states)
        for _ in range(1, cfg.loop_num_passes):
            prev_blocks, prev_h = block_states[..., num_pre_blocks + 1 :, :], h
            h, block_states = pre_h, pre_blocks
            stacked = torch.cat([prev_blocks, prev_h.unsqueeze(-2)], dim=-2)
            for j, layer in enumerate(self.layers[start:end]):
                messages = _BlockAttnRes.mix(self.message_query[j], stacked)
                h, block_states = run(layer, h, block_states, messages)
        for layer in self.layers[end:]:
            h, block_states = run(layer, h, block_states)

        h = self.final_input(block_states, h)[0]
        h = self.norm(h).to(inputs_embeds.dtype)
        if logits_to_keep:
            h = h[:, -logits_to_keep:]
        return _softcap(self.lm_head(h).float(), cfg.final_logit_softcapping)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------


class Inkling2VL(nn.Module):
    """Native Inkling 2 (looped) for image + text: ViT + merge projector + looped MoE LM."""

    def __init__(
        self, vision: Inkling2VisionModel, lm: Inkling2LoopTextModel, *, image_token_id: int
    ) -> None:
        super().__init__()
        self.vision = vision
        self.lm = lm
        self.image_token_id = image_token_id

    @property
    def device(self) -> torch.device:
        return self.lm.embeddings.weight.device

    def encode_images(
        self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor
    ) -> torch.Tensor:
        """Image embeddings in LM space, one row per image placeholder token, in prompt order."""
        return self.vision(pixel_values.to(self.device), image_grid_thw)

    def _embed(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor],
        image_grid_thw: Optional[torch.Tensor],
    ) -> torch.Tensor:
        h = self.lm.embed(input_ids)
        if pixel_values is None:
            return h
        if image_grid_thw is None:
            raise ValueError("image_grid_thw is required with pixel_values")
        mask = input_ids == self.image_token_id
        img = self.encode_images(pixel_values, image_grid_thw)
        if int(mask.sum()) != img.shape[0]:
            raise ValueError(
                f"{int(mask.sum())} image placeholder tokens but {img.shape[0]} image embeddings"
            )
        h = h.clone()
        h[mask] = img.to(h.dtype)
        return h

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        logits_to_keep: int = 0,
    ) -> torch.Tensor:
        """
        :param input_ids: ``(B, T)`` unpadded prompt ids with the image placeholders already
            expanded (by the HF processor).
        :param pixel_values: The images of all ``B`` rows, as the processor returns them.
        :param image_grid_thw: ``(num_images, 3)`` from the processor.
        :param logits_to_keep: Only compute the logits of the last this many positions (``0``: all).

        :returns: fp32 logits ``(B, T or logits_to_keep, unpadded_vocab_size)``.
        """
        input_ids = input_ids.to(self.device)
        h = self._embed(input_ids, pixel_values, image_grid_thw)
        positions = torch.arange(input_ids.shape[1], device=self.device).expand_as(input_ids)
        return self.lm(h, positions, logits_to_keep=logits_to_keep)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        *,
        max_new_tokens: int = 40,
        eos_token_ids: Tuple[int, ...] = (),
        use_cache: bool = True,
    ) -> List[int]:
        """
        Greedy decoding for a single ``B == 1`` prompt.

        :param use_cache: Keep each layer application's keys / values and convolution tails between
            steps. With ``False`` every step re-runs the whole sequence.

        :returns: The generated token ids, without the prompt and without the EOS token.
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
            nxt = int(
                self.forward(gen, pixel_values, image_grid_thw, logits_to_keep=1)[0, -1].argmax()
            )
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
        eos_token_ids: Tuple[int, ...] = (),
    ) -> List[List[int]]:
        """
        Greedy cached decoding for several prompts at once.

        Each prompt is either an ``(input_ids, pixel_values, image_grid_thw)`` tuple or the dict /
        ``BatchFeature`` the HF processor returned for that one example (``attention_mask`` must be
        all ones). ``input_ids`` has shape ``(1, T_i)``. Each prompt is prefilled on its own; the
        caches are then stacked (keys / values left-padded and masked, each row keeping its own
        positions) and every decode step runs one token for all unfinished prompts. A prompt drops
        out when it emits an EOS token or reaches its budget.

        :param max_new_tokens: Generation budget, one for all prompts or one per prompt.
        :param eos_token_ids: Tokens that end a prompt's generation (not included in the output).

        :returns: The generated token ids for each prompt, in order.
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
        outs: List[List[int]] = [[] for _ in range(n)]
        num_calls = self.lm.cfg.num_layer_calls

        per_prompt: List[List[_LayerCache]] = []
        lengths: List[int] = []
        first: List[int] = []
        for prompt in prompts:
            input_ids, pixel_values, grid = _unpack_prompt(prompt)
            input_ids = input_ids.to(self.device)
            if input_ids.shape[0] != 1:
                raise ValueError("each prompt must have batch size 1")
            caches = [_LayerCache() for _ in range(num_calls)]
            h = self._embed(input_ids, pixel_values, grid)
            positions = torch.arange(input_ids.shape[1], device=self.device)[None]
            logits = self.lm(h, positions, caches, logits_to_keep=1)
            first.append(int(logits[0, -1].argmax().item()))
            per_prompt.append(caches)
            lengths.append(input_ids.shape[1])

        active: List[int] = []
        tokens: List[int] = []
        for i, tok in enumerate(first):
            if tok in eos_token_ids or budgets[i] <= 0:
                per_prompt[i] = []
                continue
            outs[i].append(tok)
            if len(outs[i]) < budgets[i]:
                active.append(i)
                tokens.append(tok)
        if not active:
            return outs
        caches = [_LayerCache.stack([per_prompt[i][j] for i in active]) for j in range(num_calls)]
        del per_prompt
        pos = torch.tensor([lengths[i] for i in active], device=self.device)

        while active:
            ids = torch.tensor(tokens, device=self.device).view(-1, 1)
            logits = self.lm(self.lm.embed(ids), pos[:, None], caches, logits_to_keep=1)
            nxt = logits[:, -1].argmax(dim=-1).tolist()
            pos = pos + 1
            keep: List[int] = []
            tokens = []
            for row, (i, tok) in enumerate(zip(active, nxt)):
                if tok in eos_token_ids:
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
                pos = pos[idx]
                active = [active[r] for r in keep]
        return outs


def _unpack_prompt(
    prompt: Prompt,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    if isinstance(prompt, tuple):
        if len(prompt) != 3:
            raise ValueError("tuple prompts are (input_ids, pixel_values, image_grid_thw)")
        return prompt
    feats: Any = prompt
    mask = feats.get("attention_mask")
    if mask is not None and not bool(torch.as_tensor(mask).all()):
        raise ValueError("prompts must be unpadded (attention_mask all ones)")
    input_ids = torch.as_tensor(feats["input_ids"])
    if input_ids.ndim == 1:
        input_ids = input_ids[None]
    return input_ids, feats.get("pixel_values"), feats.get("image_grid_thw")


# ---------------------------------------------------------------------------
# HF loading
# ---------------------------------------------------------------------------

_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


@torch.no_grad()
def dequantize_inkling2_experts(
    weight: torch.Tensor,
    scale: torch.Tensor,
    amax: Optional[torch.Tensor] = None,
    denominator: Optional[torch.Tensor] = None,
    *,
    dtype: torch.dtype = torch.bfloat16,
    chunk: int = 8,
) -> torch.Tensor:
    """
    Dequantize a stacked expert weight of the Inkling 2 checkpoint, exactly as the HF loader
    (``Inkling2LoopDequantizeExperts``) does.

    - **NVFP4** (``amax`` given): ``weight`` is ``uint8`` ``(E, rows, cols / 2)`` holding two FP4 E2M1
      codes per byte (even element in the low nibble); ``scale`` is FP8 E4M3 ``(E, rows, cols / 16)``,
      one per 16 values; each expert is further multiplied by ``amax / denominator`` (fp32).
    - **MXFP8**: ``weight`` is FP8 E4M3 ``(E, rows, cols)``; ``scale`` is E8M0 (``uint8``)
      ``(E, rows, cols / 32)``, i.e. a factor ``2 ** (scale - 127)`` per 32 values.

    :returns: ``(E, rows, cols)`` in ``dtype``.
    """
    num_experts, rows = weight.shape[:2]
    nvfp4 = amax is not None
    if nvfp4 and denominator is None:
        raise ValueError("NVFP4 weights need the outer scale denominator")
    columns = weight.shape[2] * 2 if nvfp4 else weight.shape[2]
    out = torch.empty(num_experts, rows, columns, dtype=dtype, device=weight.device)
    if nvfp4:
        assert amax is not None and denominator is not None
        e2m1 = torch.tensor(_E2M1_VALUES, device=weight.device)
        byte = torch.arange(256, device=weight.device)
        byte_to_values = torch.stack((e2m1[byte & 0xF], e2m1[byte >> 4]), dim=-1)
        expert_factor = amax.float() / denominator.float()
    for start in range(0, num_experts, chunk):
        sl = slice(start, start + chunk)
        block_scale = scale[sl].float()
        if not nvfp4:
            values = weight[sl].float().view(*block_scale.shape, 32)
            # pow, not exp2: exp2 is a jiterator kernel and NVRTC in some images rejects sm_103.
            values = values * torch.pow(2.0, block_scale - 127)[..., None]
        else:
            codes = weight[sl].to(torch.uint8).long()
            values = byte_to_values[codes].view(*block_scale.shape, 16) * block_scale[..., None]
            values = values * expert_factor[sl, None, None, None]
        out[sl] = values.reshape(-1, rows, columns).to(dtype)
    return out


def _deinterleave_rows(t: torch.Tensor) -> torch.Tensor:
    """``(E, 2 * I, d)`` with gate / up rows interleaved -> gate rows, then up rows."""
    shape = list(t.shape)
    return t.reshape(shape[0], shape[1] // 2, 2, *shape[2:]).transpose(1, 2).reshape(shape)


def convert_inkling2_state_from_hf(
    hf_state: Mapping[str, torch.Tensor],
    text_cfg: Inkling2TextConfig,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """
    Map an Inkling 2 (``inkling2_loop``) checkpoint onto ``(lm_state, vision_state)`` for
    :class:`Inkling2LoopTextModel` and :class:`Inkling2VisionModel`. Routed experts are dequantized
    (:func:`dequantize_inkling2_experts`) to ``dtype`` and their interleaved gate / up rows split;
    the padded unembedding rows are dropped.

    Consumes (pops) the tensors of ``hf_state`` if it is a mutable dict, to bound memory.
    """
    state: Any = hf_state
    pop = state.pop if isinstance(state, dict) else state.__getitem__
    lm: Dict[str, torch.Tensor] = {}
    vis: Dict[str, torch.Tensor] = {}
    keys = list(hf_state.keys())

    # --- LM ---
    p = "model.llm."
    lm["embeddings.weight"] = pop(f"{p}embed.weight")
    lm["embed_norm.weight"] = pop(f"{p}embed_norm.weight")
    lm["norm.weight"] = pop(f"{p}norm.weight")
    lm["lm_head.weight"] = pop(f"{p}unembed.weight")[: text_cfg.unpadded_vocab_size]
    lm["final_input.query"] = pop(f"{p}attn_res.output_query").view(1, -1)
    queries = pop(f"{p}middle_cycle_cross_pass_queries").unflatten(0, (-1, 2))
    kv_queries = pop(f"{p}middle_cycle_cross_pass_kv_queries").unflatten(0, (-1, 2))
    lm["message_query"] = torch.cat([queries[:, :1], kv_queries, queries[:, 1:]], dim=1)
    d = text_cfg.hidden_size
    for i in range(text_cfg.num_hidden_layers):
        lp, op = f"{p}layers.{i}.", f"layers.{i}."
        full = text_cfg.is_full(i)
        if i > 0:
            lm[f"{op}attn_input.query"] = pop(f"{p}attn_res.attn_queries.{i - 1}").view(-1, d)
        lm[f"{op}mlp_input.query"] = pop(f"{p}attn_res.mlp_queries.{i}").view(-1, d)
        a, oa = f"{lp}attn.", f"{op}attn."
        for src, dst in (
            ("wq_du.weight", "q_proj.weight"),
            ("wk_dv.weight", "k_proj.weight"),
            ("wv_dv.weight", "v_proj.weight"),
            ("wo_ud.weight", "o_proj.weight"),
            ("gate_attn.weight", "gate_proj.weight"),
            ("attn_sink_proj.weight", "sink_proj.weight"),
            ("wr_du.weight", "rel_proj_in.weight"),
            ("q_l2_clip.scale", "q_scale"),
            ("rel_l2_clip.scale", "rel_scale"),
            ("rel_logits_proj.proj", "rel_table"),
        ):
            lm[oa + dst] = pop(a + src)
        for kv in "kv":
            if full:
                lm[f"{oa}{kv}_conv.static_weight"] = pop(f"{a}{kv}_sconv.static_w")
                lm[f"{oa}{kv}_conv.weight_proj.weight"] = pop(f"{a}{kv}_sconv.weight_proj")
            else:
                lm[f"{oa}{kv}_conv.weight"] = pop(f"{a}{kv}_sconv.weight")
        if full:
            for n in "qkv":
                lm[f"{op}{n}_norm.weight"] = pop(f"{lp}{n}_input_norm.weight")
        else:
            lm[f"{op}attn_norm.weight"] = pop(f"{lp}attn_norm.weight")
        lm[f"{op}mlp_norm.weight"] = pop(f"{lp}mlp_norm.weight")
        lm[f"{op}attn_conv.weight"] = pop(f"{lp}attn_sconv.weight")
        lm[f"{op}mlp_conv.weight"] = pop(f"{lp}mlp_sconv.weight")
        lm[f"{op}mlp.router"] = pop(f"{lp}mlp.gate.weight")
        lm[f"{op}mlp.router_bias"] = pop(f"{lp}mlp.gate.bias")
        ex = f"{lp}mlp.experts."
        for src, dst in (("w13", "gate_up"), ("w2", "down")):
            amax_key = f"{ex}{src}_weight_amax"
            nvfp4 = amax_key in hf_state
            if f"{ex}{src}_weight_scale" not in hf_state:  # unquantized (e.g. re-saved by HF)
                w = pop(f"{ex}{src}_weight")
            else:
                w = dequantize_inkling2_experts(
                    pop(f"{ex}{src}_weight"),
                    pop(f"{ex}{src}_weight_scale"),
                    pop(amax_key) if nvfp4 else None,
                    pop(f"{ex}{src}_weight_outer_scale_denominator") if nvfp4 else None,
                    dtype=dtype,
                )
            lm[f"{op}mlp.{dst}"] = _deinterleave_rows(w) if src == "w13" else w
        if text_cfg.is_loop(i):
            for src, dst in (("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "m")):
                c = f"{lp}controllers.{src}."
                g = f"{op}gates.{dst}."
                lm[g + "down.weight"] = pop(c + "down_weight")
                lm[g + "forget.weight"] = pop(c + "forget_weight")
                lm[g + "gain.weight"] = pop(c + "gain_weight")

    # --- Vision ---
    v = "model.visual."
    b = f"{v}backbone."
    vis["patch_embed.weight"] = pop(f"{b}embeddings.patch_embedding.weight")
    vis["pos_embed"] = pop(f"{b}embeddings.position_embedding")
    vis["cls"] = pop(f"{b}embeddings.class_embedding")
    vis["cls_pos"] = pop(f"{b}embeddings.cls_position_embedding")
    vis["ln_pre.weight"] = pop(f"{b}ln_pre.weight")
    vis["ln_pre.bias"] = pop(f"{b}ln_pre.bias")
    vis["proj_in.weight"] = pop(f"{v}proj_in.weight")
    vis["proj_out.weight"] = pop(f"{v}proj_out.weight")
    names = {
        "ln_1": "ln1",
        "ln_2": "ln2",
        "self_attn.q_proj": "q",
        "self_attn.k_proj": "k",
        "self_attn.v_proj": "v",
        "self_attn.out_proj": "o",
        "mlp.c_fc": "fc1",
        "mlp.c_proj": "fc2",
    }
    n_blocks = len({k.split(".")[4] for k in keys if k.startswith(f"{b}layers.")})
    for i in range(n_blocks):
        src, dst = f"{b}layers.{i}.", f"blocks.{i}."
        for s, t in names.items():
            vis[f"{dst}{t}.weight"] = pop(f"{src}{s}.weight")
            vis[f"{dst}{t}.bias"] = pop(f"{src}{s}.bias")
        vis[f"{dst}ls1"] = pop(f"{src}ls_1.gamma")
        vis[f"{dst}ls2"] = pop(f"{src}ls_2.gamma")
    return lm, vis


def _hf_file(model_id: str, filename: str) -> str:
    if os.path.isdir(model_id):
        return os.path.join(model_id, filename)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(model_id, filename)


def _read_hf_json(model_id: str, filename: str) -> Dict[str, Any]:
    with open(_hf_file(model_id, filename)) as f:
        return json.load(f)


def _iter_hf_safetensors(model_id: str, device: str = "cpu") -> Iterator[Tuple[str, torch.Tensor]]:
    """The checkpoint's tensors (``mtp.safetensors`` is a separate file and is not read)."""
    from safetensors import safe_open

    try:
        index = _read_hf_json(model_id, "model.safetensors.index.json")
        shards = sorted(set(index["weight_map"].values()))
    except FileNotFoundError:
        shards = ["model.safetensors"]
    for shard in shards:
        with safe_open(_hf_file(model_id, shard), framework="pt", device=device) as f:
            for key in f.keys():
                yield key, f.get_tensor(key)


def _materialize(module: nn.Module, device: str) -> nn.Module:
    module.to_empty(device=device)
    return module


def build_inkling2_vl(
    config: Mapping[str, Any], *, dtype: torch.dtype = torch.bfloat16, init_device: str = "cpu"
) -> Inkling2VL:
    """
    Build an (uninitialized) :class:`Inkling2VL` from a HF ``inkling2_loop`` ``config.json`` dict.

    :param dtype: Parameter dtype. As in HF, the router, the block / message attention-residual
        queries, the message gates' output projections and the static short convolutions stay fp32.
    :param init_device: Device to build on (``"meta"`` to fill in from a checkpoint afterwards).
    """
    if config.get("model_type") != "inkling2_loop":
        raise ValueError(f"not an inkling2_loop config ({config.get('model_type')})")
    text_cfg = Inkling2TextConfig.from_hf(config["text_config"])
    vis_cfg = Inkling2VisionConfig.from_hf(config["vision_config"])
    if vis_cfg.text_hidden_size != text_cfg.hidden_size:
        raise ValueError("vision text_hidden_size does not match the LM width")
    lm = Inkling2LoopTextModel(text_cfg, dtype=dtype, device=init_device)
    vision = Inkling2VisionModel(vis_cfg, dtype=dtype, device=init_device)
    return Inkling2VL(vision, lm, image_token_id=int(config.get("image_token_id", 200054)))


def load_inkling2_vl_from_hf(
    model_id: str = "thinkingmachines/Inkling-2-Mini",
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    hf_state: Optional[Mapping[str, torch.Tensor]] = None,
    load_processor: bool = True,
) -> Tuple[Inkling2VL, Any]:
    """
    Load a HF Inkling 2 Mini checkpoint into :class:`Inkling2VL`.

    Weights are read from the safetensors file (on ``device`` when it is a GPU, so the NVFP4 /
    MXFP8 experts are dequantized there), the model is built on ``meta`` and materialized on
    ``device``. In bf16 the dequantized model takes about 53 GB.

    :param model_id: A HF hub id or a local checkpoint directory.
    :param hf_state: An already-loaded checkpoint state dict to convert instead of reading shards.
    :param load_processor: Also load the checkpoint's HF processor (``None`` is returned
        otherwise); needs ``transformers >= 5.27``.

    :returns: ``(model, processor)``.
    """
    config = _read_hf_json(model_id, "config.json")
    model = build_inkling2_vl(config, dtype=dtype, init_device="meta")
    _materialize(model, device)
    read_device = device if str(device).startswith("cuda") else "cpu"
    state: Dict[str, torch.Tensor] = (
        dict(_iter_hf_safetensors(model_id, read_device)) if hf_state is None else dict(hf_state)
    )
    lm_state, vis_state = convert_inkling2_state_from_hf(state, model.lm.cfg, dtype=dtype)
    if state:
        raise KeyError(f"unconverted checkpoint tensors: {sorted(state)[:10]}")
    _load_casting(model.lm, lm_state)
    del lm_state
    _load_casting(model.vision, vis_state)
    del vis_state
    model.eval()
    processor = None
    if load_processor:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(model_id)
    return model, processor


def _load_casting(module: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    """``load_state_dict(strict=True)`` that casts each tensor to its parameter's dtype."""
    params = dict(module.named_parameters())
    missing = set(params) - set(state)
    unexpected = set(state) - set(params)
    if missing or unexpected:
        raise KeyError(f"missing {sorted(missing)[:10]}, unexpected {sorted(unexpected)[:10]}")
    with torch.no_grad():
        for name, value in state.items():
            param = params[name]
            if tuple(param.shape) != tuple(value.shape):
                raise ValueError(f"{name}: shape {tuple(value.shape)} != {tuple(param.shape)}")
            param.copy_(value.to(param.device, param.dtype))
