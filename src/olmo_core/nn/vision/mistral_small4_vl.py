"""
Native **Mistral Small 4** (``mistralai/Mistral-Small-4-119B-2603``, HF architecture
``Mistral3ForConditionalGeneration`` with a ``mistral4`` text model) for image + text inference.

The model has three parts:

1. A **Pixtral vision tower** (:class:`PixtralVision`): a 24-layer, 1024-wide ViT with 14 x 14
   patches, a pre-norm (RMSNorm), SwiGLU MLPs and 2D axial RoPE. Each image keeps its own aspect
   ratio (longest edge up to 1540 px); images attend only to themselves.

2. A **projector** (:class:`Mistral3Projector`): RMSNorm, a learned 2 x 2 patch merger
   (``unfold`` + linear), then ``Linear -> GELU -> Linear`` into the LM width. Each merged patch
   replaces one ``[IMG]`` placeholder; the HF processor lays the placeholders out row by row with
   ``[IMG_BREAK]`` / ``[IMG_END]`` markers.

3. The **Mistral 4 LM** (:class:`Mistral4LM`): 36 layers of DeepSeek-V2-style multi-head latent
   attention (MLA: LoRA'd queries, a 256-d shared KV latent plus a 64-d shared RoPE key, YaRN with
   interleaved rotary pairs and Llama-4 position-dependent query scaling) and a DeepSeek-style MoE
   (128 routed experts, top-4 softmax routing with normalized weights, one shared expert).
   About 119B parameters in total, about 6B active per token.

The checkpoint stores most LM linear weights as FP8 (E4M3) with one scale per tensor (per expert
for the stacked expert weights) and static activation scales. :func:`load_mistral_small4_vl_from_hf`
dequantizes the weights to ``dtype`` at load (``weight * weight_scale_inv``) and ignores the
activation scales, i.e. the model runs as a plain bf16 (or fp32) model, like HF transformers with
``FineGrainedFP8Config(dequantize=True)``. In bf16 the weights take about 238 GB, which fits on one
288 GB B300.

:meth:`MistralSmall4VL.generate_batch` runs cached, batched greedy decoding. The cache keeps the
compressed MLA latents (``kv_lora_rank + qk_rope_head_dim`` = 320 values per token and layer) and
decode steps use the "absorbed" form of MLA (queries are mapped into the latent space through the
key half of ``kv_b_proj``, values are read from the latent and mapped out through the value half),
so the cache stays small at batch 32. Prompts are prefilled one at a time with the expanded form.

The MoE runs one matmul per expert that has tokens (OLMo-core's grouped-matmul loop fallback): no
``grouped_gemm`` and no ``torch.nn.functional.grouped_mm``, which crashes on B300.
"""

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

__all__ = [
    "PixtralVisionConfig",
    "Mistral4TextConfig",
    "PixtralVision",
    "Mistral3Projector",
    "Mistral4LM",
    "MistralSmall4VL",
    "build_mistral_small4_vl",
    "load_mistral_small4_vl_from_hf",
]

#: Images as the HF processor returns them: a padded ``(N, 3, H, W)`` tensor (with ``image_sizes``
#: giving each image's real size) or a list of ``(3, H, W)`` / ``(1, 3, H, W)`` tensors.
PixelValues = Union[torch.Tensor, Sequence[torch.Tensor]]


# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------


@dataclass
class PixtralVisionConfig:
    """The Pixtral vision tower's shape (HF ``vision_config``)."""

    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    patch_size: int = 14
    num_channels: int = 3
    rope_theta: float = 10_000.0

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_hf(cls, vc: Mapping[str, Any]) -> "PixtralVisionConfig":
        """Build from a HF ``vision_config`` dict."""
        if vc.get("hidden_act", "silu") != "silu":
            raise NotImplementedError(f"Pixtral hidden_act {vc.get('hidden_act')!r}")
        rope = vc.get("rope_parameters") or {}
        return cls(
            hidden_size=int(vc["hidden_size"]),
            intermediate_size=int(vc["intermediate_size"]),
            num_hidden_layers=int(vc["num_hidden_layers"]),
            num_attention_heads=int(vc["num_attention_heads"]),
            patch_size=int(vc["patch_size"]),
            num_channels=int(vc.get("num_channels", 3)),
            rope_theta=float(rope.get("rope_theta", vc.get("rope_theta", 10_000.0))),
        )


@dataclass
class Mistral4TextConfig:
    """The Mistral 4 LM's shape (HF ``text_config``, ``model_type`` ``mistral4``)."""

    vocab_size: int = 131072
    hidden_size: int = 4096
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    q_lora_rank: Optional[int] = 1024
    kv_lora_rank: int = 256
    qk_nope_head_dim: int = 64
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    intermediate_size: int = 12288
    moe_intermediate_size: int = 2048
    n_routed_experts: int = 128
    n_shared_experts: int = 1
    num_experts_per_tok: int = 4
    first_k_dense_replace: int = 0
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.0
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    rope_interleave: bool = True
    #: YaRN parameters (``None`` factor: plain RoPE).
    yarn_factor: Optional[float] = 128.0
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0
    yarn_mscale: float = 1.0
    yarn_mscale_all_dim: float = 1.0
    yarn_truncate: bool = True
    #: Explicit cos/sin scale (``None``: derived from ``mscale`` / ``mscale_all_dim``).
    yarn_attention_factor: Optional[float] = None
    original_max_position_embeddings: int = 8192
    #: Llama-4 query scaling ``1 + beta * log(1 + floor(pos / original_max_position_embeddings))``.
    llama_4_scaling_beta: Optional[float] = 0.1

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @classmethod
    def from_hf(cls, tc: Mapping[str, Any]) -> "Mistral4TextConfig":
        """Build from a HF ``text_config`` dict."""
        if tc.get("hidden_act", "silu") != "silu":
            raise NotImplementedError(f"Mistral 4 hidden_act {tc.get('hidden_act')!r}")
        if int(tc.get("n_group", 1)) != 1 or int(tc.get("topk_group", 1)) != 1:
            raise NotImplementedError("grouped expert routing (n_group > 1) is not supported")
        if int(tc.get("num_key_value_heads", tc["num_attention_heads"])) != int(
            tc["num_attention_heads"]
        ):
            raise NotImplementedError("MLA with num_key_value_heads != num_attention_heads")
        if tc.get("attention_bias", False):
            raise NotImplementedError("attention_bias=True is not supported")
        rope = dict(tc.get("rope_parameters") or tc.get("rope_scaling") or {})
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        if rope_type not in ("default", "yarn"):
            raise NotImplementedError(f"rope_type {rope_type!r}")
        yarn = rope_type == "yarn"
        q_lora = tc.get("q_lora_rank")
        return cls(
            vocab_size=int(tc["vocab_size"]),
            hidden_size=int(tc["hidden_size"]),
            num_hidden_layers=int(tc["num_hidden_layers"]),
            num_attention_heads=int(tc["num_attention_heads"]),
            q_lora_rank=None if q_lora is None else int(q_lora),
            kv_lora_rank=int(tc["kv_lora_rank"]),
            qk_nope_head_dim=int(tc["qk_nope_head_dim"]),
            qk_rope_head_dim=int(tc["qk_rope_head_dim"]),
            v_head_dim=int(tc["v_head_dim"]),
            intermediate_size=int(tc["intermediate_size"]),
            moe_intermediate_size=int(tc["moe_intermediate_size"]),
            n_routed_experts=int(tc["n_routed_experts"]),
            n_shared_experts=int(tc.get("n_shared_experts", 1)),
            num_experts_per_tok=int(tc["num_experts_per_tok"]),
            first_k_dense_replace=int(tc.get("first_k_dense_replace", 0)),
            norm_topk_prob=bool(tc.get("norm_topk_prob", True)),
            routed_scaling_factor=float(tc.get("routed_scaling_factor", 1.0)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            rope_theta=float(rope.get("rope_theta", tc.get("rope_theta", 10_000.0))),
            rope_interleave=bool(tc.get("rope_interleave", True)),
            yarn_factor=float(rope["factor"]) if yarn else None,
            yarn_beta_fast=float(rope.get("beta_fast") or 32.0),
            yarn_beta_slow=float(rope.get("beta_slow") or 1.0),
            yarn_mscale=float(rope.get("mscale") or 0.0),
            yarn_mscale_all_dim=float(rope.get("mscale_all_dim") or 0.0),
            yarn_truncate=bool(rope.get("truncate", True)),
            yarn_attention_factor=(
                None if rope.get("attention_factor") is None else float(rope["attention_factor"])
            ),
            original_max_position_embeddings=int(
                rope.get("original_max_position_embeddings")
                or tc.get("max_position_embeddings")
                or 8192
            ),
            llama_4_scaling_beta=rope.get("llama_4_scaling_beta"),
        )


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------


class _RMSNorm(nn.Module):
    """RMSNorm computed in fp32, cast back, then scaled (HF ``T5LayerNorm`` order)."""

    def __init__(self, size: int, eps: float, dtype: torch.dtype, device: str) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size, dtype=dtype, device=device))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(dt)


def _linear(i: int, o: int, dtype: torch.dtype, device: str) -> nn.Linear:
    return nn.Linear(i, o, bias=False, dtype=dtype, device=device)


class _SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int, dtype: torch.dtype, device: str) -> None:
        super().__init__()
        self.gate_proj = _linear(d, hidden, dtype, device)
        self.up_proj = _linear(d, hidden, dtype, device)
        self.down_proj = _linear(hidden, d, dtype, device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


# ---------------------------------------------------------------------------
# Vision tower
# ---------------------------------------------------------------------------


class _PixtralAttention(nn.Module):
    def __init__(self, cfg: PixtralVisionConfig, dtype: torch.dtype, device: str) -> None:
        super().__init__()
        d = cfg.hidden_size
        self.n_heads = cfg.num_attention_heads
        self.q_proj = _linear(d, d, dtype, device)
        self.k_proj = _linear(d, d, dtype, device)
        self.v_proj = _linear(d, d, dtype, device)
        self.o_proj = _linear(d, d, dtype, device)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        P, d = x.shape
        q = self.q_proj(x).view(P, self.n_heads, -1).transpose(0, 1)
        k = self.k_proj(x).view(P, self.n_heads, -1).transpose(0, 1)
        v = self.v_proj(x).view(P, self.n_heads, -1).transpose(0, 1)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        o = F.scaled_dot_product_attention(q[None], k[None], v[None])[0]
        return self.o_proj(o.transpose(0, 1).reshape(P, d))


class _PixtralLayer(nn.Module):
    def __init__(self, cfg: PixtralVisionConfig, dtype: torch.dtype, device: str) -> None:
        super().__init__()
        self.attention_norm = _RMSNorm(cfg.hidden_size, 1e-5, dtype, device)
        self.attention = _PixtralAttention(cfg, dtype, device)
        self.ffn_norm = _RMSNorm(cfg.hidden_size, 1e-5, dtype, device)
        self.feed_forward = _SwiGLU(cfg.hidden_size, cfg.intermediate_size, dtype, device)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x), cos, sin)
        return x + self.feed_forward(self.ffn_norm(x))


class PixtralVision(nn.Module):
    """
    The Pixtral ViT. Parameter names follow the HF checkpoint's ``vision_tower.*`` minus the
    ``transformer.`` level (``layers.{i}.attention.q_proj.weight`` etc.).
    """

    def __init__(
        self, cfg: PixtralVisionConfig, *, dtype: torch.dtype = torch.bfloat16, init_device: str
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.patch_conv = nn.Conv2d(
            cfg.num_channels,
            cfg.hidden_size,
            kernel_size=cfg.patch_size,
            stride=cfg.patch_size,
            bias=False,
            dtype=dtype,
            device=init_device,
        )
        self.ln_pre = _RMSNorm(cfg.hidden_size, 1e-5, dtype, init_device)
        self.layers = nn.ModuleList(
            [_PixtralLayer(cfg, dtype, init_device) for _ in range(cfg.num_hidden_layers)]
        )

    def _rope(
        self, h: int, w: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dim = self.cfg.head_dim
        inv = 1.0 / (
            self.cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float, device=device) / dim)
        )
        inv_h, inv_w = inv[0::2], inv[1::2]
        hh, ww = torch.meshgrid(
            torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
        )
        fh = hh.flatten()[:, None].float() * inv_h
        fw = ww.flatten()[:, None].float() * inv_w
        f = torch.cat([fh, fw], dim=-1)
        f = torch.cat([f, f], dim=-1)  # (P, head_dim)
        return f.cos().to(dtype), f.sin().to(dtype)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        :param image: One unpadded ``(3, H, W)`` image (``H``, ``W`` multiples of the patch size).

        :returns: The last layer's patch features ``(H/p * W/p, hidden)``, row-major.
        """
        x = self.patch_conv(image[None].to(self.patch_conv.weight.dtype))[0]  # (C, h, w)
        _, h, w = x.shape
        x = self.ln_pre(x.flatten(1).t())
        cos, sin = self._rope(h, w, x.device, x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin)
        return x


class _PatchMerger(nn.Module):
    def __init__(self, d: int, merge: int, dtype: torch.dtype, device: str) -> None:
        super().__init__()
        self.merge = merge
        self.merging_layer = _linear(d * merge * merge, d, dtype, device)

    def forward(self, feats: torch.Tensor, h: int, w: int) -> torch.Tensor:
        d = feats.shape[-1]
        grid = feats.view(h, w, d).permute(2, 0, 1)[None]
        grid = F.unfold(grid, kernel_size=self.merge, stride=self.merge)
        return self.merging_layer(grid.view(d * self.merge**2, -1).t())


class Mistral3Projector(nn.Module):
    """RMSNorm, 2 x 2 patch merger, then ``Linear -> GELU -> Linear`` (HF ``multi_modal_projector``)."""

    def __init__(
        self,
        vision_dim: int,
        text_dim: int,
        *,
        spatial_merge_size: int = 2,
        eps: float = 1e-6,
        dtype: torch.dtype = torch.bfloat16,
        init_device: str,
    ) -> None:
        super().__init__()
        self.norm = _RMSNorm(vision_dim, eps, dtype, init_device)
        self.patch_merger = _PatchMerger(vision_dim, spatial_merge_size, dtype, init_device)
        self.linear_1 = _linear(vision_dim, text_dim, dtype, init_device)
        self.linear_2 = _linear(text_dim, text_dim, dtype, init_device)

    def forward(self, feats: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """
        :param feats: One image's vision features ``(h * w, vision_dim)``.
        :param h: Patch rows.
        :param w: Patch columns.

        :returns: ``(h/2 * w/2, text_dim)``.
        """
        x = self.patch_merger(self.norm(feats), h, w)
        return self.linear_2(F.gelu(self.linear_1(x)))


# ---------------------------------------------------------------------------
# Mistral 4 LM
# ---------------------------------------------------------------------------


def _yarn_get_mscale(scale: float, mscale: float = 1.0) -> float:
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _rope_inv_freq(cfg: Mistral4TextConfig) -> Tuple[torch.Tensor, float]:
    """Inverse frequencies of the rotary dims and the cos/sin scale (HF ``_compute_yarn_parameters``)."""
    dim = cfg.qk_rope_head_dim
    base = cfg.rope_theta
    pos_freqs = base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim)
    if cfg.yarn_factor is None:
        return 1.0 / pos_freqs, 1.0
    factor = cfg.yarn_factor
    if cfg.yarn_attention_factor is not None:
        attention_factor = cfg.yarn_attention_factor
    elif cfg.yarn_mscale and cfg.yarn_mscale_all_dim:
        attention_factor = _yarn_get_mscale(factor, cfg.yarn_mscale) / _yarn_get_mscale(
            factor, cfg.yarn_mscale_all_dim
        )
    else:
        attention_factor = _yarn_get_mscale(factor)
    omax = cfg.original_max_position_embeddings

    def corr_dim(rot: float) -> float:
        return (dim * math.log(omax / (rot * 2 * math.pi))) / (2 * math.log(base))

    low, high = corr_dim(cfg.yarn_beta_fast), corr_dim(cfg.yarn_beta_slow)
    if cfg.yarn_truncate:
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, dim - 1)
    if low == high:
        high += 0.001
    ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
    extra = 1 - ramp
    inv = (1.0 / (factor * pos_freqs)) * (1 - extra) + (1.0 / pos_freqs) * extra
    return inv, float(attention_factor)


class _MLA(nn.Module):
    """Multi-head latent attention with an expanded (prefill) and an absorbed (decode) path."""

    def __init__(self, cfg: Mistral4TextConfig, dtype: torch.dtype, device: str) -> None:
        super().__init__()
        self.cfg = cfg
        d, H = cfg.hidden_size, cfg.num_attention_heads
        self.n_heads = H
        if cfg.q_lora_rank is None:
            self.q_proj = _linear(d, H * cfg.qk_head_dim, dtype, device)
        else:
            self.q_a_proj = _linear(d, cfg.q_lora_rank, dtype, device)
            self.q_a_layernorm = _RMSNorm(cfg.q_lora_rank, 1e-6, dtype, device)
            self.q_b_proj = _linear(cfg.q_lora_rank, H * cfg.qk_head_dim, dtype, device)
        self.kv_a_proj_with_mqa = _linear(d, cfg.kv_lora_rank + cfg.qk_rope_head_dim, dtype, device)
        self.kv_a_layernorm = _RMSNorm(cfg.kv_lora_rank, 1e-6, dtype, device)
        self.kv_b_proj = _linear(
            cfg.kv_lora_rank, H * (cfg.qk_nope_head_dim + cfg.v_head_dim), dtype, device
        )
        self.o_proj = _linear(H * cfg.v_head_dim, d, dtype, device)
        # YaRN's mscale(factor, mscale_all_dim)^2 folds into the softmax scale of all head dims, as
        # in DeepSeek's reference, vLLM and transformers >= 5.2x (``yarn_apply_mscale``); older
        # transformers (e.g. 5.4) leave it out, which changes Mistral Small 4's outputs.
        scale = cfg.qk_head_dim**-0.5
        if cfg.yarn_factor is not None and cfg.yarn_mscale_all_dim:
            m = _yarn_get_mscale(cfg.yarn_factor, cfg.yarn_mscale_all_dim)
            scale = scale * m * m
        self.scaling = scale

    def _rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # cos/sin: (B, 1, T, rope_dim / 2), the per-pair angles.
        if self.cfg.rope_interleave:
            x1, x2 = x[..., 0::2], x[..., 1::2]
            return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
        c, s = torch.cat([cos, cos], dim=-1), torch.cat([sin, sin], dim=-1)
        return x * c + _rotate_half(x) * s

    def _q_and_latent(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, qscale: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        B, T, _ = x.shape
        if cfg.q_lora_rank is None:
            q = self.q_proj(x)
        else:
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))
        q = q.view(B, T, self.n_heads, cfg.qk_head_dim).transpose(1, 2)
        q_nope, q_rot = q.split([cfg.qk_nope_head_dim, cfg.qk_rope_head_dim], dim=-1)
        ckv, k_rot = self.kv_a_proj_with_mqa(x).split(
            [cfg.kv_lora_rank, cfg.qk_rope_head_dim], dim=-1
        )
        ckv = self.kv_a_layernorm(ckv)  # (B, T, r)
        q_rot = self._rope(q_rot, cos, sin)
        k_rot = self._rope(k_rot[:, None], cos, sin)[:, 0]  # (B, T, rope)
        qs = qscale.to(q.dtype)
        return q_nope * qs, q_rot * qs, ckv, k_rot

    def forward_full(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, qscale: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Causal attention over ``x`` alone (no padding). Returns ``(out, latent, rope_key)``."""
        cfg = self.cfg
        B, T, _ = x.shape
        q_nope, q_rot, ckv, k_rot = self._q_and_latent(x, cos, sin, qscale)
        kv = self.kv_b_proj(ckv).view(B, T, self.n_heads, -1).transpose(1, 2)
        k_nope, v = kv.split([cfg.qk_nope_head_dim, cfg.v_head_dim], dim=-1)
        k = torch.cat([k_nope, k_rot[:, None].expand(-1, self.n_heads, -1, -1)], dim=-1)
        q = torch.cat([q_nope, q_rot], dim=-1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1, scale=self.scaling)
        o = o.transpose(1, 2).reshape(B, T, -1)
        return self.o_proj(o), ckv, k_rot

    def forward_absorbed(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        qscale: torch.Tensor,
        cache: "_LatentCache",
    ) -> torch.Tensor:
        """One decode step per row over the cached latents plus this token (appended in place)."""
        cfg = self.cfg
        B = x.shape[0]
        q_nope, q_rot, ckv, k_rot = self._q_and_latent(x, cos, sin, qscale)
        cache.append(ckv, k_rot)
        w = self.kv_b_proj.weight.view(self.n_heads, cfg.qk_nope_head_dim + cfg.v_head_dim, -1)
        w_uk, w_uv = w[:, : cfg.qk_nope_head_dim], w[:, cfg.qk_nope_head_dim :]
        q_lat = torch.einsum("bhqd,hdr->bhqr", q_nope, w_uk)  # (B, H, 1, r)
        c, kr = cache.view()  # (B, L, r), (B, L, rope)
        scores = torch.matmul(q_lat, c[:, None].transpose(-1, -2)) + torch.matmul(
            q_rot, kr[:, None].transpose(-1, -2)
        )
        scores = scores.float() * self.scaling
        scores = scores.masked_fill(~cache.mask()[:, None, None, :], float("-inf"))
        p = scores.softmax(-1).to(c.dtype)
        o_lat = torch.matmul(p, c[:, None])  # (B, H, 1, r)
        o = torch.einsum("bhqr,hvr->bhqv", o_lat, w_uv)
        return self.o_proj(o.transpose(1, 2).reshape(B, 1, -1))


class _MoE(nn.Module):
    """Softmax top-k routed experts plus shared expert(s) (HF ``Mistral4MoE``)."""

    def __init__(self, cfg: Mistral4TextConfig, dtype: torch.dtype, device: str) -> None:
        super().__init__()
        self.cfg = cfg
        E, d, inter = cfg.n_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size
        self.gate = _linear(d, E, dtype, device)
        self.w_gate_up = nn.Parameter(torch.empty(E, 2 * inter, d, dtype=dtype, device=device))
        self.w_down = nn.Parameter(torch.empty(E, d, inter, dtype=dtype, device=device))
        self.shared_experts = _SwiGLU(d, inter * cfg.n_shared_experts, dtype, device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from olmo_core.nn.moe.v2.routed_experts import _gmm_loop

        cfg = self.cfg
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        scores = self.gate(flat).softmax(-1)
        topk_idx = torch.topk(scores, k=cfg.num_experts_per_tok, dim=-1, sorted=False)[1]
        topk_w = scores.gather(1, topk_idx)
        if cfg.norm_topk_prob:
            topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
        topk_w = topk_w * cfg.routed_scaling_factor

        idx = topk_idx.reshape(-1)
        order = torch.argsort(idx, stable=True)
        token_of = order // cfg.num_experts_per_tok
        counts = torch.bincount(idx, minlength=cfg.n_routed_experts)
        h = flat[token_of]
        gate, up = _gmm_loop(h, self.w_gate_up, counts, trans_b=True).chunk(2, dim=-1)
        h = _gmm_loop(F.silu(gate) * up, self.w_down, counts, trans_b=True)
        h = h * topk_w.reshape(-1)[order, None]
        out = torch.zeros_like(flat).index_add_(0, token_of, h.to(flat.dtype))
        return out.view(shape) + self.shared_experts(x)


class _Layer(nn.Module):
    def __init__(
        self, cfg: Mistral4TextConfig, layer_idx: int, dtype: torch.dtype, device: str
    ) -> None:
        super().__init__()
        self.input_layernorm = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype, device)
        self.self_attn = _MLA(cfg, dtype, device)
        self.post_attention_layernorm = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype, device)
        self.mlp: nn.Module = (
            _MoE(cfg, dtype, device)
            if layer_idx >= cfg.first_k_dense_replace
            else _SwiGLU(cfg.hidden_size, cfg.intermediate_size, dtype, device)
        )


class _LatentCache:
    """
    One layer's cached MLA latents for a batch of rows, left-padded to a common length, with a
    preallocated capacity for the decode steps.
    """

    def __init__(self, ckv: torch.Tensor, kr: torch.Tensor, valid: torch.Tensor) -> None:
        self.ckv, self.kr, self.valid = ckv, kr, valid
        self.length = 0

    @classmethod
    def stack(
        cls, latents: Sequence[Tuple[torch.Tensor, torch.Tensor]], capacity: int
    ) -> "_LatentCache":
        """Left-pad ``(T_i, r)`` / ``(T_i, rope)`` latents and leave ``capacity`` free slots."""
        n = len(latents)
        T = max(c.shape[0] for c, _ in latents)
        c0, k0 = latents[0]
        ckv = c0.new_zeros(n, T + capacity, c0.shape[-1])
        kr = k0.new_zeros(n, T + capacity, k0.shape[-1])
        valid = torch.zeros(n, T + capacity, dtype=torch.bool, device=c0.device)
        for i, (c, k) in enumerate(latents):
            t = c.shape[0]
            ckv[i, T - t : T] = c
            kr[i, T - t : T] = k
            valid[i, T - t : T] = True
        out = cls(ckv, kr, valid)
        out.length = T
        return out

    def append(self, ckv: torch.Tensor, kr: torch.Tensor) -> None:
        if self.length >= self.ckv.shape[1]:
            raise RuntimeError("latent cache is full")
        self.ckv[:, self.length] = ckv[:, 0]
        self.kr[:, self.length] = kr[:, 0]
        self.valid[:, self.length] = True
        self.length += 1

    def view(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.ckv[:, : self.length], self.kr[:, : self.length]

    def mask(self) -> torch.Tensor:
        return self.valid[:, : self.length]

    def select(self, rows: torch.Tensor) -> None:
        self.ckv, self.kr, self.valid = self.ckv[rows], self.kr[rows], self.valid[rows]


class Mistral4LM(nn.Module):
    """The Mistral 4 decoder (MLA + MoE). Parameter names follow HF's ``model.*`` / ``lm_head``."""

    def __init__(
        self, cfg: Mistral4TextConfig, *, dtype: torch.dtype = torch.bfloat16, init_device: str
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(
            cfg.vocab_size, cfg.hidden_size, dtype=dtype, device=init_device
        )
        self.layers = nn.ModuleList(
            [_Layer(cfg, i, dtype, init_device) for i in range(cfg.num_hidden_layers)]
        )
        self.norm = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype, init_device)
        self.lm_head = _linear(cfg.hidden_size, cfg.vocab_size, dtype, init_device)
        inv, attn_factor = _rope_inv_freq(cfg)
        # Plain attributes (not buffers): they stay real when the module is built on ``meta``.
        self._inv_freq = inv
        self._attn_factor = attn_factor

    def _positional(
        self, pos: torch.Tensor, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``pos`` ``(B, T)`` -> cos/sin ``(B, 1, T, rope/2)`` in ``dtype`` and query scale ``(B, 1, T, 1)``."""
        inv = self._inv_freq.to(pos.device)
        f = pos[..., None].float() * inv
        # HF casts cos/sin (of cat(freqs, freqs)) to the activation dtype; the first half is used.
        cos = (f.cos() * self._attn_factor).to(dtype)[:, None]
        sin = (f.sin() * self._attn_factor).to(dtype)[:, None]
        beta = self.cfg.llama_4_scaling_beta
        if beta is None:
            qscale = torch.ones_like(pos, dtype=torch.float)
        else:
            omax = self.cfg.original_max_position_embeddings
            qscale = 1 + beta * torch.log(1 + torch.floor(pos.float() / omax))
        return cos, sin, qscale[:, None, :, None]

    def forward(
        self,
        h: torch.Tensor,
        *,
        logits_to_keep: int = 0,
        collect_latents: bool = False,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Full causal forward over unpadded rows starting at position 0.

        :param h: Input embeddings ``(B, T, d)``.
        :param logits_to_keep: Only compute the logits of the last this many positions (``0``: all).
        :param collect_latents: Also return each layer's ``(latent, rope_key)`` for the cache.

        :returns: ``(logits, latents)``.
        """
        B, T, _ = h.shape
        pos = torch.arange(T, device=h.device)[None].expand(B, -1)
        cos, sin, qscale = self._positional(pos, h.dtype)
        latents: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.layers:
            a, ckv, kr = layer.self_attn.forward_full(layer.input_layernorm(h), cos, sin, qscale)
            if collect_latents:
                latents.append((ckv, kr))
            h = h + a
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        if logits_to_keep:
            h = h[:, -logits_to_keep:]
        return self.lm_head(self.norm(h)), latents

    def decode_step(
        self, h: torch.Tensor, pos: torch.Tensor, caches: Sequence[_LatentCache]
    ) -> torch.Tensor:
        """
        One token per row with the latent caches (updated in place).

        :param h: ``(B, 1, d)`` embeddings of the newest tokens.
        :param pos: ``(B,)`` their positions.

        :returns: Logits ``(B, 1, vocab)``.
        """
        cos, sin, qscale = self._positional(pos[:, None], h.dtype)
        for layer, cache in zip(self.layers, caches):
            h = h + layer.self_attn.forward_absorbed(
                layer.input_layernorm(h), cos, sin, qscale, cache
            )
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return self.lm_head(self.norm(h))


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------


Prompt = Union[
    Tuple[torch.Tensor, Optional[PixelValues]],
    Tuple[torch.Tensor, Optional[PixelValues], Optional[Any]],
    Mapping[str, Any],
]


def _unpack_prompt(prompt: Prompt) -> Tuple[torch.Tensor, Optional[PixelValues], Optional[Any]]:
    if isinstance(prompt, tuple):
        parts: Tuple[Any, ...] = prompt
        return parts[0], parts[1], parts[2] if len(parts) > 2 else None
    feats: Any = prompt
    mask = feats.get("attention_mask")
    if mask is not None and not bool(torch.as_tensor(mask).all()):
        raise ValueError("prompts must be unpadded (attention_mask all ones)")
    input_ids = torch.as_tensor(feats["input_ids"])
    if input_ids.ndim == 1:
        input_ids = input_ids[None]
    return input_ids, feats.get("pixel_values"), feats.get("image_sizes")


class MistralSmall4VL(nn.Module):
    """Native Mistral Small 4 for image + text: Pixtral tower + projector + Mistral 4 LM."""

    def __init__(
        self,
        vision: PixtralVision,
        projector: Mistral3Projector,
        lm: Mistral4LM,
        *,
        image_token_id: int,
        spatial_merge_size: int = 2,
    ) -> None:
        super().__init__()
        self.vision = vision
        self.projector = projector
        self.lm = lm
        self.image_token_id = image_token_id
        self.spatial_merge_size = spatial_merge_size

    @property
    def device(self) -> torch.device:
        return self.lm.embed_tokens.weight.device

    def _images(self, pixel_values: PixelValues, image_sizes: Optional[Any]) -> List[torch.Tensor]:
        imgs: List[torch.Tensor]
        if isinstance(pixel_values, torch.Tensor) and pixel_values.ndim == 3:
            imgs = [pixel_values]
        elif isinstance(pixel_values, torch.Tensor):
            imgs = list(pixel_values.unbind(0))
        else:
            imgs = [t[0] if t.ndim == 4 else t for t in pixel_values]
        if image_sizes is not None:
            sizes = torch.as_tensor(image_sizes).view(-1, 2).tolist()
            if len(sizes) != len(imgs):
                raise ValueError(f"{len(sizes)} image sizes for {len(imgs)} images")
            imgs = [im[:, : int(hh), : int(ww)] for im, (hh, ww) in zip(imgs, sizes)]
        return imgs

    def image_features(
        self, pixel_values: PixelValues, image_sizes: Optional[Any] = None
    ) -> List[torch.Tensor]:
        """
        Projected image embeddings, one ``(tokens_i, d_model)`` tensor per image.

        :param pixel_values: As returned by the HF processor (see :data:`PixelValues`).
        :param image_sizes: ``(N, 2)`` real ``(height, width)`` of each (padded) image.
        """
        p = self.vision.cfg.patch_size
        out = []
        for img in self._images(pixel_values, image_sizes):
            img = img.to(self.device)
            h, w = img.shape[-2] // p, img.shape[-1] // p
            img = img[:, : h * p, : w * p]
            feats = self.vision(img)
            out.append(self.projector(feats.to(self.projector.linear_1.weight.dtype), h, w))
        return out

    def embed(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[PixelValues] = None,
        image_sizes: Optional[Any] = None,
    ) -> torch.Tensor:
        """Token embeddings with the ``[IMG]`` placeholders replaced by image embeddings."""
        h = self.lm.embed_tokens(input_ids)
        if pixel_values is None:
            return h
        mask = input_ids == self.image_token_id
        img = torch.cat(self.image_features(pixel_values, image_sizes), dim=0)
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
        pixel_values: Optional[PixelValues] = None,
        image_sizes: Optional[Any] = None,
        logits_to_keep: int = 0,
    ) -> torch.Tensor:
        """
        :param input_ids: ``(B, T)`` unpadded prompt ids, placeholders already expanded.
        :param pixel_values: The images of all ``B`` rows, in order.
        :param image_sizes: Real sizes of the images (from the HF processor).
        :param logits_to_keep: Only compute the logits of the last this many positions (``0``: all).

        :returns: Logits ``(B, T or logits_to_keep, vocab)``.
        """
        input_ids = input_ids.to(self.device)
        h = self.embed(input_ids, pixel_values, image_sizes)
        return self.lm(h, logits_to_keep=logits_to_keep)[0]

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[PixelValues] = None,
        image_sizes: Optional[Any] = None,
        *,
        max_new_tokens: int = 40,
        eos_token_ids: Tuple[int, ...] = (),
        use_cache: bool = True,
    ) -> List[int]:
        """
        Greedy decoding for a single ``B == 1`` prompt.

        :param use_cache: Keep the MLA latents between steps. With ``False`` every step re-runs the
            whole sequence (slow; a reference for the cached path).

        :returns: The generated token ids, without the prompt and without the EOS token.
        """
        if use_cache:
            return self.generate_batch(
                [(input_ids, pixel_values, image_sizes)],
                max_new_tokens=max_new_tokens,
                eos_token_ids=eos_token_ids,
            )[0]
        ids = input_ids.to(self.device)
        h = self.embed(ids, pixel_values, image_sizes)
        out: List[int] = []
        for _ in range(max_new_tokens):
            nxt = int(self.lm(h, logits_to_keep=1)[0][0, -1].argmax().item())
            if nxt in eos_token_ids:
                break
            out.append(nxt)
            tok = torch.tensor([[nxt]], device=self.device)
            h = torch.cat([h, self.lm.embed_tokens(tok)], dim=1)
        return out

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

        Each prompt is an ``(input_ids, pixel_values[, image_sizes])`` tuple or the dict /
        ``BatchFeature`` the HF processor returned for that one example (``input_ids`` of shape
        ``(1, T_i)``, unpadded). Prompts are prefilled one at a time; their MLA latents are then
        left-padded into one cache and every decode step runs one token for all unfinished
        prompts. Finished rows (EOS or budget reached) are dropped from the batch.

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

        latents: List[List[Tuple[torch.Tensor, torch.Tensor]]] = []
        lengths: List[int] = []
        first: List[int] = []
        for prompt in prompts:
            input_ids, pixel_values, image_sizes = _unpack_prompt(prompt)
            input_ids = input_ids.to(self.device)
            if input_ids.shape[0] != 1:
                raise ValueError("each prompt must have batch size 1")
            h = self.embed(input_ids, pixel_values, image_sizes)
            logits, lat = self.lm(h, logits_to_keep=1, collect_latents=True)
            first.append(int(logits[0, -1].argmax().item()))
            latents.append([(c[0], k[0]) for c, k in lat])
            lengths.append(input_ids.shape[1])

        active: List[int] = []
        tokens: List[int] = []
        for i, tok in enumerate(first):
            if tok in eos_token_ids or budgets[i] <= 0:
                continue
            outs[i].append(tok)
            if len(outs[i]) < budgets[i]:
                active.append(i)
                tokens.append(tok)
        if not active:
            return outs

        capacity = max(budgets[i] for i in active)
        caches = [
            _LatentCache.stack([latents[i][j] for i in active], capacity)
            for j in range(len(self.lm.layers))
        ]
        del latents
        pos = torch.tensor([lengths[i] for i in active], device=self.device)

        while active:
            ids = torch.tensor(tokens, device=self.device).view(-1, 1)
            logits = self.lm.decode_step(self.lm.embed_tokens(ids), pos, caches)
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
                for cache in caches:
                    cache.select(idx)
                pos = pos[idx]
                active = [active[r] for r in keep]
        return outs


# ---------------------------------------------------------------------------
# HF loading
# ---------------------------------------------------------------------------


def _hf_file(model_id: str, filename: str) -> str:
    if os.path.isdir(model_id):
        return os.path.join(model_id, filename)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(model_id, filename)


def _read_hf_json(model_id: str, filename: str) -> Dict[str, Any]:
    with open(_hf_file(model_id, filename)) as f:
        return json.load(f)


def _hf_shards(model_id: str) -> List[str]:
    try:
        index = _read_hf_json(model_id, "model.safetensors.index.json")
        return sorted(set(index["weight_map"].values()))
    except FileNotFoundError:
        return ["model.safetensors"]


def _normalize_key(key: str) -> str:
    """Map both the on-disk (``language_model.model.*``) and HF in-memory names to one layout."""
    for old, new in (
        # Some transformers versions save the LM as ``model.language_model.model.*``.
        ("model.language_model.model.", "language_model.model."),
        ("model.language_model.", "language_model.model."),
        ("model.vision_tower.", "vision_tower."),
        ("model.multi_modal_projector.", "multi_modal_projector."),
    ):
        if key.startswith(old):
            return new + key[len(old) :]
    if key.startswith("lm_head."):
        return "language_model." + key
    return key


def _target_name(key: str) -> Optional[str]:
    """The :class:`MistralSmall4VL` parameter a (normalized) checkpoint weight goes to."""
    if key.startswith("vision_tower."):
        rest = key[len("vision_tower.") :]
        return "vision." + rest.replace("transformer.layers.", "layers.")
    if key.startswith("multi_modal_projector."):
        return "projector." + key[len("multi_modal_projector.") :]
    if key == "language_model.lm_head.weight":
        return "lm.lm_head.weight"
    if key.startswith("language_model.model."):
        rest = key[len("language_model.model.") :]
        rest = rest.replace("mlp.experts.gate_up_proj", "mlp.w_gate_up").replace(
            "mlp.experts.down_proj", "mlp.w_down"
        )
        return "lm." + rest
    return None


def _scale_key(key: str) -> str:
    """
    The checkpoint name of an FP8 weight's (inverse) scale: ``*.weight_scale_inv``, or for the
    stacked experts ``*.experts.down_proj_scale_inv``.
    """
    return key + "_scale_inv"


def _is_aux(key: str) -> bool:
    return key.endswith(("_scale_inv", "activation_scale"))


def _dequantize(w: torch.Tensor, scale: Optional[torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
    """FP8 ``w * scale_inv`` (per tensor, or per expert for stacked ``(E, ...)`` weights)."""
    if scale is None:
        return w.to(dtype)
    s = scale.float()
    if w.ndim == 3 and s.numel() == w.shape[0]:
        s = s.view(-1, 1, 1)
    elif s.numel() != 1:
        raise NotImplementedError(f"block-wise FP8 scales {tuple(scale.shape)} are not supported")
    return (w.float() * s).to(dtype)


def _iter_hf_state(
    model_id: str, device: str
) -> Iterator[Tuple[str, torch.Tensor, Optional[torch.Tensor]]]:
    """``(normalized key, tensor, fp8 scale or None)`` for each weight, shard by shard."""
    from safetensors import safe_open

    for shard in _hf_shards(model_id):
        with safe_open(_hf_file(model_id, shard), framework="pt", device=device) as f:
            keys = list(f.keys())
            norm = {_normalize_key(k): k for k in keys}
            for nk, k in norm.items():
                if _is_aux(nk):
                    continue
                t = f.get_tensor(k)
                scale = None
                if t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                    sk = _scale_key(nk)
                    if sk not in norm:
                        raise KeyError(f"no scale for FP8 weight {k}")
                    scale = f.get_tensor(norm[sk])
                yield nk, t, scale


def build_mistral_small4_vl(
    config: Mapping[str, Any],
    *,
    dtype: torch.dtype = torch.bfloat16,
    init_device: str = "cpu",
) -> MistralSmall4VL:
    """
    Build an (uninitialized) :class:`MistralSmall4VL` from a HF ``Mistral3ForConditionalGeneration``
    ``config.json`` dict with a ``mistral4`` text config.

    :param dtype: Parameter dtype.
    :param init_device: Device to build on (``"meta"`` to fill in from a checkpoint afterwards).
    """
    tc, vc = config["text_config"], config["vision_config"]
    if tc.get("model_type") != "mistral4":
        raise ValueError(f"text model {tc.get('model_type')!r} is not mistral4")
    if config.get("vision_feature_layer", -1) != -1:
        raise NotImplementedError("only vision_feature_layer=-1 is supported")
    if config.get("multimodal_projector_bias", False):
        raise NotImplementedError("multimodal_projector_bias=True is not supported")
    if config.get("projector_hidden_act", "gelu") != "gelu":
        raise NotImplementedError(f"projector act {config.get('projector_hidden_act')!r}")
    text_cfg = Mistral4TextConfig.from_hf(tc)
    vis_cfg = PixtralVisionConfig.from_hf(vc)
    merge = int(config.get("spatial_merge_size", 2))
    return MistralSmall4VL(
        PixtralVision(vis_cfg, dtype=dtype, init_device=init_device),
        Mistral3Projector(
            vis_cfg.hidden_size,
            text_cfg.hidden_size,
            spatial_merge_size=merge,
            eps=text_cfg.rms_norm_eps,
            dtype=dtype,
            init_device=init_device,
        ),
        Mistral4LM(text_cfg, dtype=dtype, init_device=init_device),
        image_token_id=int(config.get("image_token_index", config.get("image_token_id", 10))),
        spatial_merge_size=merge,
    )


def _materialize(module: nn.Module, device: str) -> nn.Module:
    """
    Allocate a ``meta``-built module on ``device`` without initializing it. Random init on GPU
    JIT-compiles ``erfinv`` through NVRTC, which crashes on B300 with torch 2.10 + cu128.
    """
    module.to_empty(device=device)
    return module


def load_mistral_small4_vl_from_hf(
    model_id: str = "mistralai/Mistral-Small-4-119B-2603",
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    num_layers: Optional[int] = None,
    hf_state: Optional[Mapping[str, torch.Tensor]] = None,
    load_processor: bool = True,
) -> Tuple[MistralSmall4VL, Any]:
    """
    Load a HF Mistral Small 4 checkpoint into :class:`MistralSmall4VL`.

    The model is built on ``meta``, materialized (uninitialized) on ``device`` and filled shard by
    shard; FP8 weights are read onto ``device`` and dequantized there, so host memory never holds
    the full model. In bf16 the model takes about 238 GB.

    :param model_id: A HF hub id or a local checkpoint directory.
    :param num_layers: Keep only the first this many LM layers (for parity tests that cannot hold
        the full model, e.g. in fp32).
    :param hf_state: An already-loaded state dict (HF on-disk or in-memory names, FP8 weights with
        their ``*_scale_inv``) to convert instead of reading shards.
    :param load_processor: Also load the HF ``PixtralProcessor`` (``None`` is returned otherwise).

    :returns: ``(model, processor)``.
    """
    config = dict(_read_hf_json(model_id, "config.json"))
    if num_layers is not None:
        config["text_config"] = dict(config["text_config"], num_hidden_layers=num_layers)
    model = build_mistral_small4_vl(config, dtype=dtype, init_device="meta")
    _materialize(model, device)
    params = dict(model.named_parameters())
    seen = set()

    if hf_state is None:
        items: Iterator[Tuple[str, torch.Tensor, Optional[torch.Tensor]]] = _iter_hf_state(
            model_id, device if device != "meta" else "cpu"
        )
    else:
        norm = {_normalize_key(k): v for k, v in hf_state.items()}

        def _from_state() -> Iterator[Tuple[str, torch.Tensor, Optional[torch.Tensor]]]:
            for nk, t in norm.items():
                if _is_aux(nk):
                    continue
                scale = norm.get(_scale_key(nk)) if t.dtype == torch.float8_e4m3fn else None
                yield nk, t, scale

        items = _from_state()

    n_layers = model.lm.cfg.num_hidden_layers
    with torch.no_grad():
        for key, tensor, scale in items:
            name = _target_name(key)
            if name is None:
                raise KeyError(f"unexpected checkpoint weight {key}")
            if name.startswith("lm.layers."):
                if int(name.split(".")[2]) >= n_layers:
                    continue
            if name not in params:
                raise KeyError(f"{key} -> {name} is not a model parameter")
            p = params[name]
            if scale is not None:
                scale = scale.to(p.device)
            value = _dequantize(tensor.to(p.device), scale, dtype)
            if value.shape != p.shape:
                raise ValueError(f"{key}: shape {tuple(value.shape)} != {tuple(p.shape)}")
            p.copy_(value)
            seen.add(name)
            del value, tensor
    missing = sorted(set(params) - seen)
    if missing:
        raise KeyError(f"checkpoint is missing {len(missing)} weights, e.g. {missing[:5]}")
    model.eval()
    processor = None
    if load_processor:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(model_id)
    return model, processor
