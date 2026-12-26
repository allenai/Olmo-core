"""
Native **Gemma 4** text decoder (HF ``Gemma4TextModel``, ``model_type: gemma4_text``), as used by
``google/gemma-4-26B-A4B-it``.

Each block is

.. code-block:: text

    h = x + post_attention_norm(attention(attention_norm(x)))
    f = feed_forward(feed_forward_norm(h))                        # dense GeGLU MLP
    f = post_feed_forward_norm_1(f) + post_moe_norm(moe(h))       # MoE layers only
    out = layer_scalar * (h + post_feed_forward_norm(f))

with

- **two attention kinds** (``layer_types``): sliding-window layers (``sliding_window`` keys,
  ``head_dim``, ``n_kv_heads``, default RoPE) and global layers (``global_head_dim``,
  ``n_global_kv_heads``, "proportional" RoPE: only the first ``partial_rotary_factor`` of the
  frequencies rotate, the rest have frequency 0);
- **q/k/v norms** (q and k RMSNorm with a weight, v RMSNorm without one) and softmax scale 1;
- **keys as values** (``attention_k_eq_v``) on the global layers: the raw key projection is also
  the value, before the k-norm/RoPE (keys) and v-norm (values);
- a **parallel MoE** next to the dense MLP. Its router reads the block's residual stream
  ``h`` through an unweighted RMSNorm, a learned per-channel ``router_scale`` and
  ``1 / sqrt(d_model)``; the top-k softmax weights are renormalized and multiplied by a learned
  ``per_expert_scale``. The experts (GeGLU) read ``moe_norm(h)``;
- **bidirectional image attention** (``use_bidirectional_attention="vision"``): in the
  sliding-window layers the tokens of one image attend to each other in both directions; the
  global layers stay causal;
- embeddings scaled by ``sqrt(d_model)`` (rounded to the weight dtype, as in HF), tied LM head
  and a final ``tanh`` soft-cap on the logits.

Gemma 4's RMSNorm multiplies by its weight directly (HF ``Gemma4RMSNorm``; unlike Gemma 3 there
is no ``1 + weight``), so the checkpoint's norm weights load unchanged into
:class:`~olmo_core.nn.layer_norm.RMSNorm`, which computes in fp32 like HF.

Per-layer embeddings (PLE), shared KV layers and the double-wide MLP of the small Gemma 4
models are not implemented; :meth:`Gemma4TextConfig.from_hf` refuses such configs.
"""

import math
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from olmo_core.nn.feed_forward import ActivationFunction, FeedForward
from olmo_core.nn.layer_norm import RMSNorm

__all__ = [
    "Gemma4TextConfig",
    "Gemma4Attention",
    "Gemma4MoE",
    "Gemma4Block",
    "Gemma4TextModel",
    "gemma4_rope_inv_freq",
    "gemma4_attention_masks",
]

SLIDING = "sliding_attention"
FULL = "full_attention"


@dataclass
class Gemma4TextConfig:
    """Architecture of a Gemma 4 text decoder, read from an HF ``text_config``."""

    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    n_global_kv_heads: int
    global_head_dim: int
    intermediate_size: int
    layer_types: List[str]
    sliding_window: int
    local_rope_theta: float
    global_rope_theta: float
    global_rope_type: str
    global_partial_rotary_factor: float
    global_rope_factor: float
    rms_norm_eps: float
    final_logit_softcapping: Optional[float]
    attention_k_eq_v: bool
    enable_moe: bool
    num_experts: int
    top_k: int
    moe_intermediate_size: int
    pad_token_id: int
    bidirectional_vision: bool
    tie_word_embeddings: bool

    @classmethod
    def from_hf(cls, tc: Mapping[str, Any], tie_word_embeddings: Optional[bool] = None):
        """
        Build from an HF Gemma 4 ``text_config`` (a ``config.json`` mapping or
        ``Gemma4TextConfig.to_dict()``).

        :param tie_word_embeddings: The top-level config's flag, if it overrides the text config.

        :raises NotImplementedError: For features of the small Gemma 4 models this port does not
            have (per-layer embeddings, shared KV layers, double-wide MLP) and for options other
            than the ones Gemma 4 checkpoints use.
        """
        if tc.get("hidden_size_per_layer_input"):
            raise NotImplementedError("Gemma 4 per-layer embeddings (PLE) are not supported")
        if tc.get("num_kv_shared_layers"):
            raise NotImplementedError("Gemma 4 KV-shared layers are not supported")
        if tc.get("use_double_wide_mlp") and tc.get("num_kv_shared_layers"):
            raise NotImplementedError("Gemma 4 double-wide MLP is not supported")
        if tc.get("attention_bias"):
            raise NotImplementedError("Gemma 4 attention bias is not supported")
        if tc.get("hidden_activation", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
            raise NotImplementedError(f"activation {tc.get('hidden_activation')}")
        bidir = tc.get("use_bidirectional_attention")
        if bidir not in (None, "vision"):
            raise NotImplementedError(f"use_bidirectional_attention={bidir!r}")

        n_layers = tc["num_hidden_layers"]
        layer_types = list(tc.get("layer_types") or [])
        if not layer_types:
            layer_types = [SLIDING if (i + 1) % 6 else FULL for i in range(n_layers)]
        layer_types[-1] = FULL  # as HF: the last layer is always global
        if set(layer_types) - {SLIDING, FULL}:
            raise NotImplementedError(f"layer types {sorted(set(layer_types))}")

        k_eq_v = bool(tc.get("attention_k_eq_v", False))
        # HF pops ``global_head_dim`` / ``num_global_key_value_heads`` into ``per_layer_config``;
        # read whichever form this mapping has.
        global_head_dim = tc.get("global_head_dim")
        n_global_kv = tc.get("num_global_key_value_heads")
        per_layer = tc.get("per_layer_config") or {}
        for idx, overrides in per_layer.items():
            if layer_types[int(idx)] == FULL and overrides:
                global_head_dim = overrides.get("head_dim", global_head_dim)
                n_global_kv = overrides.get("num_key_value_heads", n_global_kv)
                break
        if global_head_dim is None:
            global_head_dim = 512
        if n_global_kv is None or not k_eq_v:
            n_global_kv = tc["num_key_value_heads"]

        rope = tc.get("rope_parameters") or {}
        local = rope.get(SLIDING) or {"rope_type": "default", "rope_theta": 10_000.0}
        glob = rope.get(FULL) or {
            "rope_type": "proportional",
            "partial_rotary_factor": 0.25,
            "rope_theta": 1_000_000.0,
        }
        if local.get("rope_type", "default") != "default":
            raise NotImplementedError(f"sliding-layer RoPE type {local.get('rope_type')}")
        if glob.get("rope_type", "default") not in ("default", "proportional"):
            raise NotImplementedError(f"global-layer RoPE type {glob.get('rope_type')}")

        enable_moe = bool(tc.get("enable_moe_block", False))
        tie = tc.get("tie_word_embeddings", True)
        return cls(
            vocab_size=tc["vocab_size"],
            d_model=tc["hidden_size"],
            n_layers=n_layers,
            n_heads=tc["num_attention_heads"],
            n_kv_heads=tc["num_key_value_heads"],
            head_dim=tc.get("head_dim", 256),
            n_global_kv_heads=n_global_kv,
            global_head_dim=global_head_dim,
            intermediate_size=tc["intermediate_size"],
            layer_types=layer_types,
            sliding_window=tc.get("sliding_window", 512),
            local_rope_theta=float(local.get("rope_theta", 10_000.0)),
            global_rope_theta=float(glob.get("rope_theta", 1_000_000.0)),
            global_rope_type=glob.get("rope_type", "default"),
            global_partial_rotary_factor=float(glob.get("partial_rotary_factor", 1.0)),
            global_rope_factor=float(glob.get("factor", 1.0)),
            rms_norm_eps=tc.get("rms_norm_eps", 1e-6),
            final_logit_softcapping=tc.get("final_logit_softcapping"),
            attention_k_eq_v=k_eq_v,
            enable_moe=enable_moe,
            num_experts=tc.get("num_experts") or 0 if enable_moe else 0,
            top_k=tc.get("top_k_experts") or 0 if enable_moe else 0,
            moe_intermediate_size=tc.get("moe_intermediate_size") or 0 if enable_moe else 0,
            pad_token_id=tc.get("pad_token_id", 0) or 0,
            bidirectional_vision=bidir == "vision",
            tie_word_embeddings=tie if tie_word_embeddings is None else tie_word_embeddings,
        )


def gemma4_rope_inv_freq(
    head_dim: int,
    theta: float,
    *,
    rope_type: str = "default",
    partial_rotary_factor: float = 1.0,
    factor: float = 1.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    RoPE inverse frequencies (``head_dim // 2`` of them) as HF computes them for Gemma 4.

    ``"proportional"`` keeps the default exponents ``2i / head_dim`` for the first
    ``partial_rotary_factor * head_dim / 2`` frequencies and sets the rest to 0 (no rotation),
    then divides by ``factor``.
    """
    if rope_type == "default":
        exps = torch.arange(0, head_dim, 2, dtype=torch.int64, device=device).float() / head_dim
        return 1.0 / (theta**exps)
    if rope_type != "proportional":
        raise NotImplementedError(rope_type)
    angles = int(partial_rotary_factor * head_dim // 2)
    exps = torch.arange(0, 2 * angles, 2, dtype=torch.int64, device=device).float() / head_dim
    inv = torch.cat(
        [1.0 / (theta**exps), torch.zeros(head_dim // 2 - angles, device=device)], dim=0
    )
    return inv / factor


def _rope_cos_sin(
    position_ids: torch.Tensor, inv_freq: torch.Tensor, dtype: torch.dtype
) -> "tuple[torch.Tensor, torch.Tensor]":
    """``(B, T)`` positions -> ``cos``/``sin`` of shape ``(B, T, 1, head_dim)`` in ``dtype``."""
    freqs = position_ids[..., None].float() * inv_freq.to(position_ids.device)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype)[:, :, None], emb.sin().to(dtype)[:, :, None]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + _rotate_half(x) * sin


def gemma4_attention_masks(
    input_ids: torch.Tensor,
    *,
    image_token_id: Optional[int],
    sliding_window: int,
    bidirectional_vision: bool,
) -> "dict[str, torch.Tensor]":
    """
    Boolean prefill masks ``(B, 1, T, T)`` (``True`` = attend) for unpadded sequences.

    ``full_attention`` is causal. ``sliding_attention`` is ``(causal OR same image) AND (key
    within the last sliding_window positions)``, where "same image" means both tokens belong to
    one contiguous run of ``image_token_id`` tokens (only with ``bidirectional_vision``), as HF's
    ``create_masks_for_vision_model``.
    """
    B, T = input_ids.shape
    q = torch.arange(T, device=input_ids.device)
    causal = (q[None, :] <= q[:, None])[None].expand(B, T, T)
    window = q[None, :] > q[:, None] - sliding_window
    sliding = causal
    if bidirectional_vision and image_token_id is not None:
        is_img = input_ids == image_token_id
        prev = torch.zeros_like(is_img)
        prev[:, 1:] = is_img[:, :-1]
        group = torch.cumsum((is_img & ~prev).int(), dim=1) - 1
        group = torch.where(is_img, group, torch.full_like(group, -1))
        same = (group[:, :, None] == group[:, None, :]) & (group[:, :, None] >= 0)
        sliding = causal | same
    sliding = sliding & window[None]
    return {FULL: causal[:, None], SLIDING: sliding[:, None]}


class Gemma4Attention(nn.Module):
    """
    Gemma 4 self-attention: per-head q/k RMSNorm (weighted) and v RMSNorm (unweighted), RoPE
    on q/k, softmax scale 1, GQA, optional keys-as-values and optional sliding window.

    Takes an optional decode cache (a :class:`~olmo_core.nn.vision.qwen3_5_vl._MixerCache`):
    while prefilling one prompt it stores the keys/values; while decoding (one token per row,
    left-padded cache) it appends to them and attends to the unmasked columns, within the last
    ``sliding_window`` columns for sliding layers.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        *,
        k_eq_v: bool,
        eps: float,
        sliding_window: Optional[int],
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ) -> None:
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_dim = n_heads, n_kv_heads, head_dim
        self.sliding_window = sliding_window
        kw: Any = dict(bias=False, dtype=dtype, device=init_device)
        self.w_q = nn.Linear(d_model, n_heads * head_dim, **kw)
        self.w_k = nn.Linear(d_model, n_kv_heads * head_dim, **kw)
        self.w_v = None if k_eq_v else nn.Linear(d_model, n_kv_heads * head_dim, **kw)
        self.w_out = nn.Linear(n_heads * head_dim, d_model, **kw)
        nkw: Any = dict(size=head_dim, eps=eps, bias=False, dtype=dtype, init_device=init_device)
        self.q_norm = RMSNorm(**nkw)
        self.k_norm = RMSNorm(**nkw)
        self.v_norm = RMSNorm(elementwise_affine=False, **nkw)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: Optional[torch.Tensor],
        cache: Optional[Any] = None,
    ) -> torch.Tensor:
        """
        :param x: ``(B, T, d_model)``.
        :param cos: RoPE ``(B, T, 1, head_dim)``; ``sin`` likewise.
        :param mask: Boolean prefill mask ``(B, 1, T, T)`` (``None``: causal). Ignored while
            decoding from a cache.
        :param cache: Optional decode cache.
        """
        B, T, _ = x.shape
        q = _apply_rope(self.q_norm(self.w_q(x).view(B, T, -1, self.head_dim)), cos, sin)
        k_raw = self.w_k(x).view(B, T, -1, self.head_dim)
        v = k_raw if self.w_v is None else self.w_v(x).view(B, T, -1, self.head_dim)
        k = _apply_rope(self.k_norm(k_raw), cos, sin)
        v = self.v_norm(v)

        if cache is not None and cache.decoding:
            if T != 1:
                raise RuntimeError("cached decoding feeds one token per step after the prompt")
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
            keys, values, attn_mask = k, v, mask
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            keys.transpose(1, 2),
            values.transpose(1, 2),
            attn_mask=attn_mask,
            is_causal=attn_mask is None and T > 1,
            scale=1.0,
            enable_gqa=self.n_kv_heads != self.n_heads,
        )
        return self.w_out(out.transpose(1, 2).reshape(B, T, -1))


def _grouped_matmul(a: torch.Tensor, b: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """
    ``a`` rows grouped by expert (``counts`` per expert) times ``b`` ``(E, K, N)``.

    bf16 on GPU uses the MoE-v2 grouped GEMM (:func:`~olmo_core.nn.moe.v2.routed_experts.gmm`,
    torch ``grouped_mm`` or ``grouped_gemm``; ``OLMO_USE_TORCH_GROUPED_MM=0`` selects the latter
    or, without it, one matmul per expert). Other dtypes/devices run one matmul per expert.
    """
    from olmo_core.nn.moe.v2 import routed_experts as routed

    if a.is_cuda and a.dtype == torch.bfloat16:
        if routed.use_torch_grouped_mm():
            return routed.gmm(a, b, counts)
        return routed.gmm(a, b, counts.cpu())
    return routed._gmm_loop(a, b, counts)


class Gemma4MoE(nn.Module):
    """
    Gemma 4's MoE branch: router (unweighted RMSNorm, per-channel scale, ``1/sqrt(d)``, softmax,
    top-k renormalized, per-expert scale) and GeGLU experts.

    Expert weights are stored for grouped GEMMs: ``w_gate_up`` ``(E, d_model, 2 * hidden)``
    (gate columns first, as HF's ``gate_up_proj``) and ``w_down`` ``(E, hidden, d_model)``.
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        *,
        eps: float,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ) -> None:
        super().__init__()
        self.d_model, self.num_experts, self.top_k = d_model, num_experts, top_k
        self.router_norm = RMSNorm(
            size=d_model,
            eps=eps,
            elementwise_affine=False,
            bias=False,
            dtype=dtype,
            init_device=init_device,
        )
        self.router_scale = nn.Parameter(torch.ones(d_model, dtype=dtype, device=init_device))
        self.router = nn.Linear(d_model, num_experts, bias=False, dtype=dtype, device=init_device)
        self.per_expert_scale = nn.Parameter(
            torch.ones(num_experts, dtype=dtype, device=init_device)
        )
        self.w_gate_up = nn.Parameter(
            torch.empty(num_experts, d_model, 2 * hidden_size, dtype=dtype, device=init_device)
        )
        self.w_down = nn.Parameter(
            torch.empty(num_experts, hidden_size, d_model, dtype=dtype, device=init_device)
        )
        if init_device != "meta":
            nn.init.normal_(self.w_gate_up, std=0.02)
            nn.init.normal_(self.w_down, std=0.02)

    def route(self, h: torch.Tensor) -> "tuple[torch.Tensor, torch.Tensor]":
        """``(N, d_model)`` residual stream -> top-k ``(weights fp32, expert ids)``, ``(N, k)``."""
        x = self.router_norm(h) * self.router_scale * self.d_model**-0.5
        probs = F.softmax(self.router(x), dim=-1, dtype=torch.float32)
        weights, idx = torch.topk(probs, k=self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights * self.per_expert_scale[idx], idx

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        :param h: The residual stream ``(..., d_model)`` (router input).
        :param x: The normed expert input, same shape.
        """
        shape = x.shape
        h, x = h.reshape(-1, shape[-1]), x.reshape(-1, shape[-1])
        weights, idx = self.route(h)
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        token = order // self.top_k
        counts = torch.bincount(flat, minlength=self.num_experts)
        gate_up = _grouped_matmul(x[token], self.w_gate_up, counts)
        gate, up = gate_up.chunk(2, dim=-1)
        y = _grouped_matmul(F.gelu(gate, approximate="tanh") * up, self.w_down, counts)
        y = y * weights.reshape(-1)[order, None]
        out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        out.index_add_(0, token, y.float())
        return out.to(x.dtype).view(shape)


class Gemma4Block(nn.Module):
    """One Gemma 4 decoder layer (see the module docstring)."""

    def __init__(
        self,
        cfg: Gemma4TextConfig,
        layer_idx: int,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ) -> None:
        super().__init__()
        self.layer_type = cfg.layer_types[layer_idx]
        sliding = self.layer_type == SLIDING
        d, eps = cfg.d_model, cfg.rms_norm_eps

        def norm() -> RMSNorm:
            return RMSNorm(size=d, eps=eps, bias=False, dtype=dtype, init_device=init_device)

        self.attention_norm = norm()
        self.attention = Gemma4Attention(
            d,
            cfg.n_heads,
            cfg.n_kv_heads if sliding else cfg.n_global_kv_heads,
            cfg.head_dim if sliding else cfg.global_head_dim,
            k_eq_v=cfg.attention_k_eq_v and not sliding,
            eps=eps,
            sliding_window=cfg.sliding_window if sliding else None,
            dtype=dtype,
            init_device=init_device,
        )
        self.post_attention_norm = norm()
        self.feed_forward_norm = norm()
        self.feed_forward = FeedForward(
            d_model=d,
            hidden_size=cfg.intermediate_size,
            bias=False,
            activation=ActivationFunction.gelu_tanh,
            dtype=dtype,
            init_device=init_device,
        )
        self.post_feed_forward_norm = norm()
        self.moe: Optional[Gemma4MoE] = None
        if cfg.enable_moe:
            self.post_feed_forward_norm_1 = norm()
            self.moe_norm = norm()
            self.post_moe_norm = norm()
            self.moe = Gemma4MoE(
                d,
                cfg.num_experts,
                cfg.top_k,
                cfg.moe_intermediate_size,
                eps=eps,
                dtype=dtype,
                init_device=init_device,
            )
        self.register_buffer("layer_scalar", torch.ones(1, dtype=dtype, device=init_device))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: Optional[torch.Tensor],
        cache: Optional[Any] = None,
    ) -> torch.Tensor:
        h = x + self.post_attention_norm(
            self.attention(self.attention_norm(x), cos, sin, mask, cache)
        )
        f = self.feed_forward(self.feed_forward_norm(h))
        if self.moe is not None:
            f = self.post_feed_forward_norm_1(f) + self.post_moe_norm(self.moe(h, self.moe_norm(h)))
        out = h + self.post_feed_forward_norm(f)
        return out * self.layer_scalar


class Gemma4TextModel(nn.Module):
    """
    The Gemma 4 decoder: scaled embeddings, :class:`Gemma4Block` s, final norm, (tied) LM head
    and logit soft-cap.
    """

    def __init__(
        self,
        cfg: Gemma4TextConfig,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.embeddings = nn.Embedding(cfg.vocab_size, cfg.d_model, dtype=dtype, device=init_device)
        self.blocks = nn.ModuleDict(
            {str(i): Gemma4Block(cfg, i, dtype, init_device) for i in range(cfg.n_layers)}
        )
        self.norm = RMSNorm(
            size=cfg.d_model, eps=cfg.rms_norm_eps, bias=False, dtype=dtype, init_device=init_device
        )
        self.w_out: Optional[nn.Linear] = None
        if not cfg.tie_word_embeddings:
            self.w_out = nn.Linear(
                cfg.d_model, cfg.vocab_size, bias=False, dtype=dtype, device=init_device
            )

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Token embeddings times ``sqrt(d_model)`` (rounded to the weight dtype, as HF)."""
        w = self.embeddings.weight
        scale = torch.tensor(math.sqrt(self.cfg.d_model), dtype=w.dtype, device=w.device)
        return self.embeddings(input_ids) * scale

    def inv_freq(self, layer_type: str, device: torch.device) -> torch.Tensor:
        cfg = self.cfg
        if layer_type == SLIDING:
            return gemma4_rope_inv_freq(cfg.head_dim, cfg.local_rope_theta, device=device)
        return gemma4_rope_inv_freq(
            cfg.global_head_dim,
            cfg.global_rope_theta,
            rope_type=cfg.global_rope_type,
            partial_rotary_factor=cfg.global_partial_rotary_factor,
            factor=cfg.global_rope_factor,
            device=device,
        )

    def forward(
        self,
        h: torch.Tensor,
        position_ids: torch.Tensor,
        masks: Optional[Mapping[str, Optional[torch.Tensor]]] = None,
        caches: Optional[Sequence[Any]] = None,
        logits_to_keep: int = 0,
    ) -> torch.Tensor:
        """
        :param h: Input embeddings ``(B, T, d_model)`` (see :meth:`embed`).
        :param position_ids: ``(B, T)`` RoPE positions.
        :param masks: Boolean ``(B, 1, T, T)`` prefill masks per layer type
            (:func:`gemma4_attention_masks`); ``None`` for plain causal attention (no sliding
            window, so only valid for sequences no longer than ``sliding_window``) or while
            decoding from caches.
        :param caches: One decode cache per block, or ``None``.
        :param logits_to_keep: Return logits for only the last ``logits_to_keep`` positions
            (``0``: all).

        :returns: Soft-capped logits.
        """
        rope = {}
        for lt in set(self.cfg.layer_types):
            rope[lt] = _rope_cos_sin(position_ids, self.inv_freq(lt, h.device), h.dtype)
        for i, block in enumerate(self.blocks.values()):
            lt = block.layer_type
            cos, sin = rope[lt]
            mask = None if masks is None else masks[lt]
            h = block(h, cos, sin, mask, None if caches is None else caches[i])
        if logits_to_keep:
            h = h[:, -logits_to_keep:]
        h = self.norm(h)
        w = self.embeddings.weight if self.w_out is None else self.w_out.weight
        logits = F.linear(h, w)
        cap = self.cfg.final_logit_softcapping
        if cap is not None:
            logits = torch.tanh(logits / cap) * cap
        return logits
