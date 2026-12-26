"""
Native **Nemotron-3 Nano Omni** (``nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16``, HF
architecture ``NemotronH_Nano_Omni_Reasoning_V3``) for image + text inference. Audio and video are
not supported: the sound encoder/projection and the video patch embedder are skipped at load time.

The model has three parts:

1. A **C-RADIO vision tower** (:class:`RadioVisionModel`): a ViT-H/16 (timm layout) with a linear
   patch embedder, a learned 128 x 128 position-embedding grid that is bilinearly resized to each
   image's patch grid ("CPE", eval mode), and 10 prefix tokens (4 per-teacher CLS tokens + 6
   registers) that are dropped from the output. Each image is one dynamic-resolution tile (no
   tiling, no thumbnail); its patch grid comes from the HF image processor.

2. A **projector** (:class:`NemotronOmniProjector`): 2 x 2 pixel shuffle (``ps_version`` v2), then
   RMSNorm, ``Linear -> ReLU^2 -> Linear`` into the LM width. Each projected token replaces one
   ``<image>`` placeholder (``img_context_token_id``) of the prompt, which the processor wraps as
   ``<img><image>...<image></img>``.

3. The **Nemotron-3 Nano LM** (hybrid Mamba2 / attention / MoE, no RoPE), built by
   :func:`~olmo_core.nn.moe.v2.nemotron.build_nemotron3_nano_config_from_hf_config` and converted
   by :func:`~olmo_core.nn.hf.convert.convert_nemotron_h_state_from_hf`.

:meth:`NemotronOmniVL.generate_batch` runs cached, batched greedy decoding: the attention layers
keep keys/values (left-padded across prompts, with a key mask) and the Mamba2 layers keep their SSM
state and short-convolution tail. Preprocessing and the chat template are the checkpoint's own
(remote-code) HF processor.
"""

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from typing_extensions import Self

from olmo_core.config import DType
from olmo_core.nn.attention import AttentionBackendName
from olmo_core.nn.transformer import Transformer

__all__ = [
    "RadioVisionConfig",
    "RadioVisionModel",
    "NemotronOmniProjector",
    "NemotronOmniVL",
    "load_nemotron_omni_vl_from_hf",
]

#: Image tensors as the HF processor returns them: one ``(N, 3, H, W)`` tensor when every image has
#: the same size, else a list of ``(3, H, W)`` (or ``(1, 3, H, W)``) tensors.
PixelValues = Union[torch.Tensor, Sequence[torch.Tensor]]

# timm model name -> (embed_dim, depth, num_heads).
_RADIO_VIT_ARCHS: Dict[str, Tuple[int, int, int]] = {
    "vit_tiny_patch16_224": (192, 12, 3),
    "vit_base_patch16_224": (768, 12, 12),
    "vit_large_patch16_224": (1024, 24, 16),
    "vit_huge_patch16_224": (1280, 32, 16),
}


# ---------------------------------------------------------------------------
# Vision tower
# ---------------------------------------------------------------------------


@dataclass
class RadioVisionConfig:
    """Configuration for the C-RADIO ViT used by Nemotron Omni."""

    embed_dim: int = 1280
    depth: int = 32
    num_heads: int = 16
    mlp_ratio: float = 4.0
    patch_size: int = 16
    in_channels: int = 3
    max_grid: int = 128
    """Side of the learned position-embedding grid (``cpe_max_size // patch_size``)."""
    num_cls_tokens: int = 4
    num_registers: int = 6
    layer_norm_eps: float = 1e-6

    @property
    def num_prefix_tokens(self) -> int:
        return self.num_cls_tokens + self.num_registers

    @property
    def mlp_hidden_size(self) -> int:
        return int(self.embed_dim * self.mlp_ratio)

    @classmethod
    def from_hf(cls, vision_config: Mapping[str, Any]) -> Self:
        """
        Build from the HF ``vision_config`` (a ``RADIOConfig`` dict).

        :raises NotImplementedError: For a RADIO backbone other than a plain timm ViT.
        """
        args = vision_config["args"]
        model = args["model"]
        if model not in _RADIO_VIT_ARCHS:
            raise NotImplementedError(f"RADIO backbone {model!r} is not supported")
        embed_dim, depth, num_heads = _RADIO_VIT_ARCHS[model]
        # timm merges ``model_kwargs`` over the architecture's defaults.
        kw = args.get("model_kwargs") or {}
        unsupported = set(kw) - {"embed_dim", "depth", "num_heads", "mlp_ratio", "weight_init"}
        if unsupported:
            raise NotImplementedError(f"RADIO model_kwargs {sorted(unsupported)} not supported")
        embed_dim = int(kw.get("embed_dim", embed_dim))
        depth = int(kw.get("depth", depth))
        num_heads = int(kw.get("num_heads", num_heads))
        patch_size = int(vision_config.get("patch_size", 16))
        teachers = args.get("teachers") or []
        num_cls = len({t["name"] for t in teachers}) if args.get("cls_token_per_teacher") else 1
        num_registers = args.get("cpe_num_registers")
        if not num_registers:
            multiple = args.get("register_multiple")
            num_registers = multiple - (num_cls % multiple) if multiple else 0
        cpe_max = int(args["cpe_max_size"])
        return cls(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=float(kw.get("mlp_ratio", 4.0)),
            patch_size=patch_size,
            max_grid=int(round(cpe_max / patch_size)),
            num_cls_tokens=num_cls,
            num_registers=int(num_registers),
        )


class _RadioAttention(nn.Module):
    def __init__(self, cfg: RadioVisionConfig, dtype: torch.dtype, device: str) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.qkv = nn.Linear(cfg.embed_dim, 3 * cfg.embed_dim, dtype=dtype, device=device)
        self.proj = nn.Linear(cfg.embed_dim, cfg.embed_dim, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(B, N, C))


class _RadioMLP(nn.Module):
    def __init__(self, cfg: RadioVisionConfig, dtype: torch.dtype, device: str) -> None:
        super().__init__()
        self.fc1 = nn.Linear(cfg.embed_dim, cfg.mlp_hidden_size, dtype=dtype, device=device)
        self.fc2 = nn.Linear(cfg.mlp_hidden_size, cfg.embed_dim, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _RadioBlock(nn.Module):
    def __init__(self, cfg: RadioVisionConfig, dtype: torch.dtype, device: str) -> None:
        super().__init__()
        eps = cfg.layer_norm_eps
        self.norm1 = nn.LayerNorm(cfg.embed_dim, eps=eps, dtype=dtype, device=device)
        self.attn = _RadioAttention(cfg, dtype, device)
        self.norm2 = nn.LayerNorm(cfg.embed_dim, eps=eps, dtype=dtype, device=device)
        self.mlp = _RadioMLP(cfg, dtype, device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class RadioVisionModel(nn.Module):
    """
    The C-RADIO ViT (eval mode, preprocessing external): pixel values normalized by the HF image
    processor in, one feature per 16 x 16 patch out (prefix tokens dropped).
    """

    def __init__(
        self,
        cfg: RadioVisionConfig,
        *,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        p, d = cfg.patch_size, cfg.embed_dim
        self.embedder = nn.Linear(
            cfg.in_channels * p * p, d, bias=False, dtype=dtype, device=init_device
        )
        self.pos_embed = nn.Parameter(
            torch.zeros(1, cfg.max_grid * cfg.max_grid, d, dtype=dtype, device=init_device)
        )
        self.cls_token = nn.Parameter(
            torch.zeros(cfg.num_prefix_tokens, d, dtype=dtype, device=init_device)
        )
        self.blocks = nn.ModuleList(
            [_RadioBlock(cfg, dtype, init_device) for _ in range(cfg.depth)]
        )

    def _pos_embed(self, h: int, w: int, dtype: torch.dtype) -> torch.Tensor:
        g = self.cfg.max_grid
        pe = self.pos_embed
        if (h, w) != (g, g):
            # RADIO's eval-mode CPE: resize the grid to a square of the longer side, keep the
            # top-left ``h x w`` window.
            grid = pe.reshape(1, g, g, -1).permute(0, 3, 1, 2)
            side = max(h, w)
            grid = F.interpolate(
                grid.float(), size=(side, side), mode="bilinear", align_corners=False
            ).to(pe.dtype)
            pe = grid[..., :h, :w].flatten(2).transpose(1, 2)
        return pe.to(dtype)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        :param pixel_values: ``(B, 3, H, W)`` with ``H`` and ``W`` multiples of the patch size.

        :returns: Patch features ``(B, (H / p) * (W / p), embed_dim)`` in row-major patch order.
        """
        p = self.cfg.patch_size
        B, C, H, W = pixel_values.shape
        if H % p or W % p:
            raise ValueError(f"image size {(H, W)} is not a multiple of the patch size {p}")
        h, w = H // p, W // p
        x = pixel_values.to(self.embedder.weight.dtype)
        x = x.reshape(B, C, h, p, w, p).permute(0, 2, 4, 1, 3, 5).reshape(B, h * w, C * p * p)
        x = self.embedder(x)
        x = x + self._pos_embed(h, w, x.dtype)
        x = torch.cat([self.cls_token[None].expand(B, -1, -1).to(x.dtype), x], dim=1)
        for block in self.blocks:
            x = block(x)
        return x[:, self.cfg.num_prefix_tokens :]


# ---------------------------------------------------------------------------
# Projector
# ---------------------------------------------------------------------------


def _pixel_shuffle(x: torch.Tensor, scale: float) -> torch.Tensor:
    """InternVL pixel shuffle (``ps_version`` v2), as in the HF model, including its dim naming."""
    n, w, h, c = x.size()
    x = x.view(n, w, int(h * scale), int(c / scale))
    x = x.permute(0, 2, 1, 3).contiguous()
    x = x.view(n, int(h * scale), int(w * scale), int(c / (scale * scale)))
    return x.permute(0, 2, 1, 3).contiguous()


class NemotronOmniProjector(nn.Module):
    """``RMSNorm -> Linear -> ReLU^2 -> Linear`` from pixel-shuffled ViT features to the LM width."""

    def __init__(
        self,
        in_dim: int,
        hidden_size: int,
        out_dim: int,
        *,
        eps: float = 1e-5,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ) -> None:
        super().__init__()
        self.eps = eps
        self.norm_weight = nn.Parameter(torch.ones(in_dim, dtype=dtype, device=init_device))
        self.fc1 = nn.Linear(in_dim, hidden_size, bias=False, dtype=dtype, device=init_device)
        self.fc2 = nn.Linear(hidden_size, out_dim, bias=False, dtype=dtype, device=init_device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        y = (self.norm_weight.float() * y).to(dtype)
        return self.fc2(F.relu(self.fc1(y)).square())


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------


class NemotronOmniVL(nn.Module):
    """Native Nemotron-3 Nano Omni for image + text: RADIO tower + projector + Nemotron-3 Nano LM."""

    def __init__(
        self,
        vision: RadioVisionModel,
        projector: NemotronOmniProjector,
        lm: Transformer,
        *,
        image_token_id: int,
        downsample_ratio: float = 0.5,
    ) -> None:
        super().__init__()
        self.vision = vision
        self.projector = projector
        self.lm = lm
        self.image_token_id = image_token_id
        self.downsample_ratio = downsample_ratio

    @property
    def device(self) -> torch.device:
        return self.lm.embeddings.weight.device

    def encode_images(self, pixel_values: PixelValues) -> torch.Tensor:
        """
        Image embeddings in LM space, one row per ``<image>`` placeholder, in prompt order.

        :param pixel_values: As returned by the HF processor (see :data:`PixelValues`).

        :returns: ``(num_image_tokens, d_model)``.
        """
        images: List[torch.Tensor]
        if isinstance(pixel_values, torch.Tensor) and pixel_values.ndim == 4:
            images = [pixel_values]
        else:
            images = [t if t.ndim == 4 else t[None] for t in pixel_values]
        out = []
        dtype = self.projector.fc1.weight.dtype
        for img in images:
            feats = self.vision(img.to(self.device))  # (B, h*w, C)
            B, _, H, W = img.shape
            p = self.vision.cfg.patch_size
            feats = feats.to(dtype).reshape(B, H // p, W // p, -1)
            feats = _pixel_shuffle(feats, self.downsample_ratio)
            emb = self.projector(feats.reshape(B, -1, feats.shape[-1]))
            out.append(emb.reshape(-1, emb.shape[-1]))
        return torch.cat(out, dim=0)

    def _embed(self, input_ids: torch.Tensor, pixel_values: Optional[PixelValues]) -> torch.Tensor:
        h = self.lm.embeddings(input_ids)
        if pixel_values is None:
            return h
        mask = input_ids == self.image_token_id
        img = self.encode_images(pixel_values)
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
        logits_to_keep: int = 0,
    ) -> torch.Tensor:
        """
        :param input_ids: ``(B, T)`` prompt ids with the ``<image>`` placeholders already expanded
            (by the HF processor).
        :param pixel_values: The images of all ``B`` rows, in order.
        :param logits_to_keep: Only compute the logits of the last this many positions (``0``: all).

        :returns: Logits ``(B, T or logits_to_keep, vocab)``.
        """
        input_ids = input_ids.to(self.device)
        h = self._embed(input_ids, pixel_values)
        return self.lm(input_ids, input_embeddings=h, logits_to_keep=logits_to_keep)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[PixelValues],
        *,
        max_new_tokens: int = 40,
        eos_token_ids: Tuple[int, ...] = (),
        use_cache: bool = True,
    ) -> List[int]:
        """
        Greedy decoding for a single ``B == 1`` prompt.

        :param use_cache: Keep each layer's state between steps (attention keys/values, Mamba2 SSM
            state and convolution tail), so the prompt and its image run once. With ``False`` every
            step re-runs the whole sequence.

        :returns: The generated token ids, without the prompt and without the EOS token.
        """
        if use_cache:
            return self.generate_batch(
                [(input_ids, pixel_values)],
                max_new_tokens=max_new_tokens,
                eos_token_ids=eos_token_ids,
            )[0]
        gen = input_ids.to(self.device)
        start = gen.shape[1]
        for _ in range(max_new_tokens):
            nxt = int(self.forward(gen, pixel_values, logits_to_keep=1)[0, -1].argmax().item())
            if nxt in eos_token_ids:
                break
            gen = torch.cat([gen, torch.tensor([[nxt]], device=gen.device)], dim=1)
        return gen[0, start:].tolist()

    @torch.inference_mode()
    def generate_batch(
        self,
        prompts: Sequence[Union[Tuple[torch.Tensor, Optional[PixelValues]], Mapping[str, Any]]],
        *,
        max_new_tokens: Union[int, Sequence[int]] = 40,
        eos_token_ids: Tuple[int, ...] = (),
    ) -> List[List[int]]:
        """
        Greedy cached decoding for several prompts at once.

        Each prompt is either an ``(input_ids, pixel_values)`` pair or the dict / ``BatchFeature`` the
        HF processor returned for that one example (its ``input_ids`` and ``pixel_values`` are used;
        ``attention_mask`` must be all ones, i.e. no padding). ``input_ids`` has shape ``(1, T_i)``.

        Each prompt is prefilled on its
        own, so prompts never share padding inside a forward pass. Their caches are then stacked and
        every decode step runs one token for all unfinished prompts: the Mamba2 SSM states and
        convolution tails stack along the batch, and the attention keys/values are left-padded to a
        common length with a key mask. A prompt drops out when it emits an EOS token or reaches its
        budget. Each prompt's tokens equal what :meth:`generate` produces for it alone, up to
        floating-point differences between batched and unbatched kernels.

        :param max_new_tokens: Generation budget, one for all prompts or one per prompt.
        :param eos_token_ids: Tokens that end a prompt's generation (not included in the output).

        :returns: The generated token ids for each prompt, in order.
        """
        from olmo_core.nn.vision.qwen3_5_vl import _decode_cache, _MixerCache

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

        with _decode_cache(self.lm) as slots:
            per_prompt: List[List[_MixerCache]] = []
            first: List[int] = []
            for prompt in prompts:
                input_ids, pixel_values = _unpack_prompt(prompt)
                input_ids = input_ids.to(self.device)
                if input_ids.shape[0] != 1:
                    raise ValueError("each prompt must have batch size 1")
                for slot in slots:
                    slot.cache = _MixerCache()
                h = self._embed(input_ids, pixel_values)
                logits = self.lm(input_ids, input_embeddings=h, logits_to_keep=1)
                first.append(int(logits[0, -1].argmax().item()))
                per_prompt.append([slot.cache for slot in slots])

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
            for j, slot in enumerate(slots):
                slot.cache = _MixerCache.stack([per_prompt[i][j] for i in active], capacity)
            del per_prompt

            while active:
                ids = torch.tensor(tokens, device=self.device).view(-1, 1)
                logits = self.lm(ids, logits_to_keep=1)
                nxt = logits[:, -1].argmax(dim=-1).tolist()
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
                    for slot in slots:
                        slot.cache.select(idx)
                    active = [active[r] for r in keep]
        return outs


def _unpack_prompt(
    prompt: Union[Tuple[torch.Tensor, Optional[PixelValues]], Mapping[str, Any]],
) -> Tuple[torch.Tensor, Optional[PixelValues]]:
    if isinstance(prompt, tuple):
        return prompt
    # A dict or a ``BatchFeature`` (a ``UserDict``) from the HF processor.
    feats: Any = prompt
    mask = feats.get("attention_mask")
    if mask is not None and not bool(torch.as_tensor(mask).all()):
        raise ValueError("prompts must be unpadded (attention_mask all ones)")
    input_ids = torch.as_tensor(feats["input_ids"])
    if input_ids.ndim == 1:
        input_ids = input_ids[None]
    return input_ids, feats.get("pixel_values")


# ---------------------------------------------------------------------------
# HF loading
# ---------------------------------------------------------------------------

_VISION_PREFIX = "vision_model.radio_model.model."
# Weights of the checkpoint that image + text inference does not use.
_SKIPPED_PREFIXES = (
    "sound_encoder.",
    "sound_projection.",
    "mtp.",
    "language_model.mtp.",
    "vision_model.radio_model.input_conditioner.",  # preprocessing is done by the HF processor
    f"{_VISION_PREFIX}patch_generator.video_embedder.",  # video only
)


def _hf_file(model_id: str, filename: str) -> str:
    if os.path.isdir(model_id):
        return os.path.join(model_id, filename)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(model_id, filename)


def _read_hf_json(model_id: str, filename: str) -> Dict[str, Any]:
    with open(_hf_file(model_id, filename)) as f:
        return json.load(f)


def _iter_hf_safetensors(model_id: str) -> Iterator[Tuple[str, torch.Tensor]]:
    """The checkpoint's tensors, minus the ones in ``_SKIPPED_PREFIXES``."""
    from safetensors import safe_open

    try:
        index = _read_hf_json(model_id, "model.safetensors.index.json")
        shards = sorted(set(index["weight_map"].values()))
    except FileNotFoundError:
        shards = ["model.safetensors"]
    for shard in shards:
        with safe_open(_hf_file(model_id, shard), framework="pt") as f:
            for key in f.keys():
                if key.startswith(_SKIPPED_PREFIXES):
                    continue
                yield key, f.get_tensor(key)


def convert_radio_state_from_hf(hf_state: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Map the checkpoint's ``vision_model.radio_model.model.*`` weights onto
    :class:`RadioVisionModel` (block weights keep their timm names).
    """
    out: Dict[str, torch.Tensor] = {}
    pg = f"{_VISION_PREFIX}patch_generator."
    for key, value in hf_state.items():
        if not key.startswith(_VISION_PREFIX) or key.startswith(f"{pg}video_embedder."):
            continue
        if key == f"{pg}embedder.weight":
            out["embedder.weight"] = value
        elif key == f"{pg}pos_embed":
            out["pos_embed"] = value
        elif key == f"{pg}cls_token.token":
            out["cls_token"] = value
        elif key.startswith(f"{_VISION_PREFIX}blocks."):
            out[key[len(_VISION_PREFIX) :]] = value
        else:
            raise KeyError(f"unexpected vision weight {key}")
    return out


def convert_projector_state_from_hf(
    hf_state: Mapping[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Map the checkpoint's ``mlp1.{0,1,3}`` (RMSNorm, Linear, ReLU^2, Linear) weights."""
    return {
        "norm_weight": hf_state["mlp1.0.weight"],
        "fc1.weight": hf_state["mlp1.1.weight"],
        "fc2.weight": hf_state["mlp1.3.weight"],
    }


def _materialize(module: nn.Module, device: str) -> nn.Module:
    """Allocate a ``meta``-built module on ``device`` (uninitialized), keeping real buffers."""
    kept = {name: buf for name, buf in module.named_buffers() if not buf.is_meta}
    module.to_empty(device=device)
    for name, buf in kept.items():
        owner, _, attr = name.rpartition(".")
        module.get_submodule(owner)._buffers[attr] = buf.to(device)
    return module


def build_nemotron_omni_vl(
    config: Mapping[str, Any],
    *,
    dtype: torch.dtype = torch.bfloat16,
    init_device: str = "cpu",
) -> NemotronOmniVL:
    """
    Build an (uninitialized) :class:`NemotronOmniVL` from a HF ``NemotronH_Nano_Omni_Reasoning_V3``
    ``config.json`` dict.

    :param dtype: Parameter dtype. The MoE router's score-correction bias stays fp32.
    :param init_device: Device to build on (``"meta"`` to fill in from a checkpoint afterwards).
    """
    from olmo_core.nn.moe.v2.nemotron import build_nemotron3_nano_config_from_hf_config

    if config.get("ps_version", "v2") != "v2":
        raise NotImplementedError(f"ps_version {config.get('ps_version')!r} is not supported")
    llm = config["llm_config"]
    lm_cfg = build_nemotron3_nano_config_from_hf_config(
        llm,
        dtype=DType.bfloat16 if dtype == torch.bfloat16 else DType.float32,
        attention_backend=AttentionBackendName.torch,
    )
    lm = lm_cfg.build(init_device=init_device)
    vis_cfg = RadioVisionConfig.from_hf(config["vision_config"])
    vision = RadioVisionModel(vis_cfg, dtype=dtype, init_device=init_device)
    ratio = float(config.get("downsample_ratio", 0.5))
    in_dim = config.get("vit_hidden_size", vis_cfg.embed_dim) * int(round(1 / ratio)) ** 2
    projector = NemotronOmniProjector(
        in_dim,
        int(config["projector_hidden_size"]),
        int(llm["hidden_size"]),
        dtype=dtype,
        init_device=init_device,
    )
    return NemotronOmniVL(
        vision,
        projector,
        lm,
        image_token_id=int(config["img_context_token_id"]),
        downsample_ratio=ratio,
    )


def load_nemotron_omni_vl_from_hf(
    model_id: str = "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16",
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    hf_state: Optional[Mapping[str, torch.Tensor]] = None,
    load_processor: bool = True,
) -> Tuple[NemotronOmniVL, Any]:
    """
    Load a HF Nemotron-3 Nano Omni checkpoint into :class:`NemotronOmniVL` for image + text.

    Weights are read straight from the safetensors shards; the sound encoder/projection, the video
    patch embedder, RADIO's (unused, external) input conditioner and any ``mtp.*`` weights are
    skipped. The model is built on ``meta`` and materialized on ``device`` in ``dtype``, so host
    memory holds one copy of the (image + text) weights, about 62 GB in bf16.

    :param model_id: A HF hub id or a local checkpoint directory.
    :param hf_state: An already-loaded checkpoint state dict to convert instead of reading shards.
    :param load_processor: Also load the checkpoint's remote-code HF processor (``None`` is
        returned otherwise).

    :returns: ``(model, processor)``.
    """
    from olmo_core.nn.hf.convert import convert_nemotron_h_state_from_hf

    config = _read_hf_json(model_id, "config.json")
    if config.get("model_type") != "NemotronH_Nano_Omni_Reasoning_V3":
        raise ValueError(
            f"{model_id} is not a Nemotron Omni checkpoint ({config.get('model_type')})"
        )
    state: Mapping[str, torch.Tensor] = (
        dict(_iter_hf_safetensors(model_id))
        if hf_state is None
        else {k: v for k, v in hf_state.items() if not k.startswith(_SKIPPED_PREFIXES)}
    )

    model = build_nemotron_omni_vl(config, dtype=dtype, init_device="meta")
    _materialize(model, device)
    lm_state = convert_nemotron_h_state_from_hf(
        config["llm_config"], state, prefix="language_model."
    )
    model.lm.load_state_dict(lm_state, strict=True)
    del lm_state
    model.vision.load_state_dict(convert_radio_state_from_hf(state), strict=True)
    model.projector.load_state_dict(convert_projector_state_from_hf(state), strict=True)
    del state
    model.eval()
    processor = None
    if load_processor:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    return model, processor
