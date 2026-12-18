"""
Native multimodal **Gemma 4** (HF ``Gemma4ForConditionalGeneration``, ``model_type: gemma4``,
e.g. ``google/gemma-4-26B-A4B-it``) for image + text inference.

- :class:`Gemma4VisionModel`: the HF vision encoder ported 1:1. Patches (``16 x 16 x 3``, pixels
  in ``[0, 1]`` mapped to ``[-1, 1]``) are linearly embedded plus learned x/y position
  embeddings; the ViT blocks use q/k/v norms, softmax scale 1, an axial 2D RoPE and the Gemma
  "sandwich" norms; patch features are average-pooled over ``k x k`` neighbourhoods
  (``pooling_kernel_size``), scaled by ``sqrt(hidden)`` and standardized (``std_bias``/
  ``std_scale``) in fp32.
- :class:`Gemma4MultimodalEmbedder`: unweighted RMSNorm + linear projection to the LM width.
- :class:`Gemma4VL`: merges the image soft tokens into the scaled token embeddings and runs the
  :class:`~olmo_core.nn.transformer.gemma4.Gemma4TextModel` (bidirectional attention within each
  image in the sliding-window layers). Cached and batched greedy decoding as for
  :class:`~olmo_core.nn.vision.qwen3_5_vl.Qwen3_5VL`.
- :func:`load_gemma4_vl_from_hf`: reads the safetensors shards (audio weights skipped), builds the
  model and returns it with the checkpoint's HF ``AutoProcessor``.

The audio tower is not ported.
"""

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from olmo_core.nn.feed_forward import ActivationFunction, FeedForward
from olmo_core.nn.layer_norm import RMSNorm
from olmo_core.nn.transformer.gemma4 import (
    Gemma4TextConfig,
    Gemma4TextModel,
    _apply_rope,
    gemma4_attention_masks,
)
from olmo_core.nn.vision.qwen3_5_vl import _MixerCache

__all__ = [
    "Gemma4VisionConfig",
    "Gemma4VisionModel",
    "Gemma4MultimodalEmbedder",
    "Gemma4VL",
    "load_gemma4_vl_from_hf",
]

Prompt = Union[
    Mapping[str, Any],
    Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]],
]


@dataclass
class Gemma4VisionConfig:
    """Architecture of the Gemma 4 vision encoder, read from an HF ``vision_config``."""

    hidden_size: int
    intermediate_size: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    patch_size: int
    pooling_kernel_size: int
    position_embedding_size: int
    rope_theta: float
    rms_norm_eps: float
    standardize: bool

    @classmethod
    def from_hf(cls, vc: Mapping[str, Any]) -> "Gemma4VisionConfig":
        """
        :raises NotImplementedError: For clipped linears (``use_clipped_linears``), which the
            Gemma 4 checkpoints with a vision tower this port targets do not use.
        """
        if vc.get("use_clipped_linears"):
            raise NotImplementedError("Gemma 4 vision clipped linears are not supported")
        if vc.get("hidden_activation", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
            raise NotImplementedError(f"activation {vc.get('hidden_activation')}")
        rope = vc.get("rope_parameters") or {}
        return cls(
            hidden_size=vc["hidden_size"],
            intermediate_size=vc["intermediate_size"],
            n_layers=vc["num_hidden_layers"],
            n_heads=vc["num_attention_heads"],
            n_kv_heads=vc.get("num_key_value_heads", vc["num_attention_heads"]),
            head_dim=vc.get("head_dim") or vc["hidden_size"] // vc["num_attention_heads"],
            patch_size=vc.get("patch_size", 16),
            pooling_kernel_size=vc.get("pooling_kernel_size", 3),
            position_embedding_size=vc.get("position_embedding_size", 10 * 1024),
            rope_theta=float(rope.get("rope_theta", 100.0)),
            rms_norm_eps=vc.get("rms_norm_eps", 1e-6),
            standardize=bool(vc.get("standardize", False)),
        )


def _norm(size: int, eps: float, dtype: torch.dtype, init_device: str, affine: bool = True):
    return RMSNorm(
        size=size,
        eps=eps,
        elementwise_affine=affine,
        bias=False,
        dtype=dtype,
        init_device=init_device,
    )


class _VisionAttention(nn.Module):
    def __init__(self, cfg: Gemma4VisionConfig, dtype: torch.dtype, init_device: str) -> None:
        super().__init__()
        d, hd = cfg.hidden_size, cfg.head_dim
        kw: Any = dict(bias=False, dtype=dtype, device=init_device)
        self.head_dim = hd
        self.gqa = cfg.n_kv_heads != cfg.n_heads
        self.w_q = nn.Linear(d, cfg.n_heads * hd, **kw)
        self.w_k = nn.Linear(d, cfg.n_kv_heads * hd, **kw)
        self.w_v = nn.Linear(d, cfg.n_kv_heads * hd, **kw)
        self.w_out = nn.Linear(cfg.n_heads * hd, d, **kw)
        self.q_norm = _norm(hd, cfg.rms_norm_eps, dtype, init_device)
        self.k_norm = _norm(hd, cfg.rms_norm_eps, dtype, init_device)
        self.v_norm = _norm(hd, cfg.rms_norm_eps, dtype, init_device, affine=False)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        B, N, _ = x.shape
        q = _rope_2d(self.q_norm(self.w_q(x).view(B, N, -1, self.head_dim)), cos, sin)
        k = _rope_2d(self.k_norm(self.w_k(x).view(B, N, -1, self.head_dim)), cos, sin)
        v = self.v_norm(self.w_v(x).view(B, N, -1, self.head_dim))
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=mask,
            scale=1.0,
            enable_gqa=self.gqa,
        )
        return self.w_out(out.transpose(1, 2).reshape(B, N, -1))


def _rope_2d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """HF ``apply_multidimensional_rope`` with 2 axes: each half of the head rotates alone."""
    half = x.shape[-1] // 2
    parts = [
        _apply_rope(x[..., s : s + half], cos[..., s : s + half], sin[..., s : s + half])
        for s in (0, half)
    ]
    return torch.cat(parts, dim=-1)


class _VisionBlock(nn.Module):
    def __init__(self, cfg: Gemma4VisionConfig, dtype: torch.dtype, init_device: str) -> None:
        super().__init__()
        d, eps = cfg.hidden_size, cfg.rms_norm_eps
        self.attention_norm = _norm(d, eps, dtype, init_device)
        self.attention = _VisionAttention(cfg, dtype, init_device)
        self.post_attention_norm = _norm(d, eps, dtype, init_device)
        self.feed_forward_norm = _norm(d, eps, dtype, init_device)
        self.feed_forward = FeedForward(
            d_model=d,
            hidden_size=cfg.intermediate_size,
            bias=False,
            activation=ActivationFunction.gelu_tanh,
            dtype=dtype,
            init_device=init_device,
        )
        self.post_feed_forward_norm = _norm(d, eps, dtype, init_device)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.post_attention_norm(self.attention(self.attention_norm(x), cos, sin, mask))
        return x + self.post_feed_forward_norm(self.feed_forward(self.feed_forward_norm(x)))


class Gemma4VisionModel(nn.Module):
    """The Gemma 4 vision encoder (HF ``Gemma4VisionModel``), ported 1:1."""

    def __init__(
        self,
        cfg: Gemma4VisionConfig,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_size
        self.input_proj = nn.Linear(
            3 * cfg.patch_size**2, d, bias=False, dtype=dtype, device=init_device
        )
        self.position_embedding_table = nn.Parameter(
            torch.ones(2, cfg.position_embedding_size, d, dtype=dtype, device=init_device)
        )
        self.blocks = nn.ModuleList(
            [_VisionBlock(cfg, dtype, init_device) for _ in range(cfg.n_layers)]
        )
        if cfg.standardize:
            self.register_buffer("std_bias", torch.zeros(d, dtype=dtype, device=init_device))
            self.register_buffer("std_scale", torch.ones(d, dtype=dtype, device=init_device))

    def _rope(
        self, position_ids: torch.Tensor, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        spatial = self.cfg.head_dim // 2
        exps = torch.arange(0, spatial, 2, dtype=torch.float, device=position_ids.device) / spatial
        inv_freq = 1.0 / (self.cfg.rope_theta**exps)
        freqs = position_ids[..., None].float() * inv_freq  # (B, N, 2, head_dim // 4)
        out = []
        for f in (freqs.cos(), freqs.sin()):
            fx, fy = f[:, :, 0], f[:, :, 1]
            out.append(torch.cat([fx, fx, fy, fy], dim=-1).to(dtype)[:, :, None])
        return out[0], out[1]

    def _pool(
        self, h: torch.Tensor, position_ids: torch.Tensor, length: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = h.shape[1]
        k = int((n // length) ** 0.5)
        if k * k * length != n:
            raise ValueError(f"cannot pool {n} patches to {length} tokens")
        pos = position_ids.clamp(min=0)
        max_x = pos[..., 0].max(dim=-1, keepdim=True)[0] + 1
        kidx = torch.div(pos, k, rounding_mode="floor")
        kidx = kidx[..., 0] + (max_x // k) * kidx[..., 1]
        weights = F.one_hot(kidx.long(), length).float() / (k * k)
        out = weights.transpose(1, 2) @ h.float()
        mask = torch.logical_not((weights == 0).all(dim=1))
        return out.to(h.dtype), mask

    def forward(self, pixel_values: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        """
        :param pixel_values: ``(n_images, max_patches, 3 * patch_size**2)`` patches in ``[0, 1]``
            (the HF processor's ``pixel_values``).
        :param position_ids: ``(n_images, max_patches, 2)`` patch ``(x, y)``, ``-1`` for padding
            (the processor's ``image_position_ids``).

        :returns: The images' soft tokens, concatenated in image order, ``(n_tokens, hidden)``.
        """
        dtype = self.input_proj.weight.dtype
        length = pixel_values.shape[-2] // self.cfg.pooling_kernel_size**2
        padding = (position_ids == -1).all(dim=-1)
        h = self.input_proj((2 * (pixel_values - 0.5)).to(dtype))
        pos = position_ids.clamp(min=0)
        table = self.position_embedding_table
        pe = F.embedding(pos[..., 0], table[0]) + F.embedding(pos[..., 1], table[1])
        h = h + torch.where(padding[..., None], 0.0, pe)

        cos, sin = self._rope(position_ids, h.dtype)
        mask = (~padding)[:, None, None, :]
        for block in self.blocks:
            h = block(h, cos, sin, mask)

        h = h.masked_fill(padding[..., None], 0.0)
        valid = ~padding
        if h.shape[1] != length:
            h, valid = self._pool(h, position_ids, length)
        h = h.float() * self.cfg.hidden_size**0.5
        h = h[valid]
        if self.cfg.standardize:
            h = (h - self.std_bias.float()) * self.std_scale.float()
        return h.to(dtype)


class Gemma4MultimodalEmbedder(nn.Module):
    """Unweighted RMSNorm then a linear projection from the vision to the LM width."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        eps: float,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ) -> None:
        super().__init__()
        self.norm = _norm(in_dim, eps, dtype, init_device, affine=False)
        self.projection = nn.Linear(in_dim, out_dim, bias=False, dtype=dtype, device=init_device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(self.norm(x))


def _unpack(prompt: Prompt) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    if isinstance(prompt, Mapping):
        return (
            prompt["input_ids"],
            prompt.get("pixel_values"),
            prompt.get("image_position_ids"),
        )
    return prompt[0], prompt[1], prompt[2]


class Gemma4VL(nn.Module):
    """Native multimodal Gemma 4: vision encoder + embedder + Gemma 4 text decoder."""

    def __init__(
        self,
        vision: Gemma4VisionModel,
        embed_vision: Gemma4MultimodalEmbedder,
        lm: Gemma4TextModel,
        *,
        image_token_id: int,
    ) -> None:
        super().__init__()
        self.vision = vision
        self.embed_vision = embed_vision
        self.lm = lm
        self.image_token_id = image_token_id

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def image_features(
        self, pixel_values: torch.Tensor, image_position_ids: torch.Tensor
    ) -> torch.Tensor:
        """Soft tokens in LM space, ``(n_tokens, d_model)``, for the processor's image tensors."""
        dtype = self.vision.input_proj.weight.dtype
        feats = self.vision(pixel_values.to(self.device, dtype), image_position_ids.to(self.device))
        return self.embed_vision(feats)

    def _embed(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor],
        image_position_ids: Optional[torch.Tensor],
    ) -> torch.Tensor:
        is_img = input_ids == self.image_token_id
        ids = torch.where(is_img, self.lm.cfg.pad_token_id, input_ids)
        h = self.lm.embed(ids)
        if pixel_values is not None:
            if image_position_ids is None:
                raise ValueError("pixel_values need image_position_ids")
            img = self.image_features(pixel_values, image_position_ids)
            if img.shape[0] != int(is_img.sum()):
                raise ValueError(
                    f"{img.shape[0]} image soft tokens for {int(is_img.sum())} image slots"
                )
            h = h.clone()
            h[is_img] = img.to(h.dtype)
        return h

    def _masks(self, input_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        cfg = self.lm.cfg
        return gemma4_attention_masks(
            input_ids,
            image_token_id=self.image_token_id,
            sliding_window=cfg.sliding_window,
            bidirectional_vision=cfg.bidirectional_vision,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_position_ids: Optional[torch.Tensor] = None,
        logits_to_keep: int = 0,
    ) -> torch.Tensor:
        """
        Logits for unpadded ``input_ids`` ``(B, T)`` with the processor's ``pixel_values`` and
        ``image_position_ids`` for the images in it (in order).
        """
        input_ids = input_ids.to(self.device)
        h = self._embed(input_ids, pixel_values, image_position_ids)
        pos = torch.arange(input_ids.shape[1], device=self.device).expand_as(input_ids)
        return self.lm(h, pos, self._masks(input_ids), logits_to_keep=logits_to_keep)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_position_ids: Optional[torch.Tensor] = None,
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
                [(input_ids, pixel_values, image_position_ids)],
                max_new_tokens=max_new_tokens,
                eos_token_ids=eos_token_ids,
            )[0]
        gen = input_ids.to(self.device)
        start = gen.shape[1]
        for _ in range(max_new_tokens):
            logits = self.forward(gen, pixel_values, image_position_ids, logits_to_keep=1)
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
        ``input_ids`` ``(1, T)`` and, with images, ``pixel_values`` and ``image_position_ids``;
        other keys are ignored) or a tuple ``(input_ids, pixel_values, image_position_ids)``.
        Prompts are prefilled one at a time; their key/value caches are then left-padded to a
        common length (with a key mask) and every step decodes one token for all unfinished
        prompts. A prompt finishes when it emits an EOS token or reaches its budget.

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
            input_ids, pixel_values, image_position_ids = _unpack(prompt)
            input_ids = input_ids.to(self.device)
            if input_ids.shape[0] != 1:
                raise ValueError("each prompt must have batch size 1")
            caches = [_MixerCache() for _ in range(n_blocks)]
            T = input_ids.shape[1]
            h = self._embed(input_ids, pixel_values, image_position_ids)
            pos = torch.arange(T, device=self.device)[None]
            logits = self.lm(h, pos, self._masks(input_ids), caches, logits_to_keep=1)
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
            logits = self.lm(self.lm.embed(ids), pos_t.view(-1, 1), None, caches, 1)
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


def _iter_gemma4_safetensors(model_id: str) -> Iterator[Tuple[str, torch.Tensor]]:
    """The checkpoint's tensors, without the audio tower/embedder."""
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
                if "audio_tower." in key or "embed_audio." in key:
                    continue
                yield key, f.get_tensor(key)


def load_gemma4_vl_from_hf(
    model_id: str = "google/gemma-4-26B-A4B-it",
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    hf_state: Optional[Dict[str, torch.Tensor]] = None,
    load_processor: bool = True,
) -> Tuple[Gemma4VL, Any]:
    """
    Load an HF Gemma 4 checkpoint (``model_type: gemma4``) into :class:`Gemma4VL`.

    Weights are read straight from the safetensors shards (audio tower and audio embedder
    skipped), converted with :func:`~olmo_core.nn.hf.convert.convert_gemma4_state_from_hf`, and
    copied into a model built on ``meta`` and materialized on ``device`` in ``dtype``. The model
    is returned in eval mode.

    :param model_id: An HF hub id or a local checkpoint directory.
    :param hf_state: An already-loaded checkpoint state dict to convert instead of the shards.
    :param load_processor: Also load the checkpoint's HF ``AutoProcessor`` (``None`` otherwise).

    :returns: ``(model, processor)``.
    """
    from olmo_core.nn.hf.convert import convert_gemma4_state_from_hf
    from olmo_core.nn.vision.qwen4_vl import _materialize, _read_hf_json

    config = _read_hf_json(model_id, "config.json")
    if config.get("model_type") != "gemma4":
        raise ValueError(f"{model_id} is not a gemma4 checkpoint ({config.get('model_type')})")
    if config.get("vision_config") is None:
        raise ValueError(f"{model_id} has no vision tower")
    text_cfg = Gemma4TextConfig.from_hf(
        config["text_config"], tie_word_embeddings=config.get("tie_word_embeddings")
    )
    vis_cfg = Gemma4VisionConfig.from_hf(config["vision_config"])
    if hf_state is None:
        hf_state = dict(_iter_gemma4_safetensors(model_id))
    lm_state, vision_state, embedder_state = convert_gemma4_state_from_hf(config, hf_state)
    del hf_state

    model = Gemma4VL(
        Gemma4VisionModel(vis_cfg, dtype=dtype, init_device="meta"),
        Gemma4MultimodalEmbedder(
            vis_cfg.hidden_size,
            text_cfg.d_model,
            vis_cfg.rms_norm_eps,
            dtype=dtype,
            init_device="meta",
        ),
        Gemma4TextModel(text_cfg, dtype=dtype, init_device="meta"),
        image_token_id=config["image_token_id"],
    )
    model = _materialize(model, device)
    with torch.no_grad():
        parts: List[Tuple[nn.Module, Dict[str, Any]]] = [
            (model.lm, lm_state),
            (model.vision, vision_state),
            (model.embed_vision, embedder_state),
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
