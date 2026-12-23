"""
Native **MiniCPM-V 4.7** support for OLMo-core.

Loads a HuggingFace ``MiniCPMV4_7ForConditionalGeneration`` checkpoint
(``openbmb/MiniCPM-V-4.7-35B-A3B``, or the dense ``openbmb/MiniCPM-V-4.7-1B``) into an OLMo-core
model and runs image→text inference.

The architecture has four parts:

1. A **SigLIP-400M vision tower** (27 layers, width 1152, patch 14, NaViT-packed crops with a
   learned 70x70 position table looked up by nearest bucket). After encoder layer
   ``insert_layer_id`` (6) a **window-attention merger** attends inside each 2x2 patch window and
   folds the window into one token, so the remaining 20 layers run on 4x fewer tokens.
2. A **merger** MLP that folds another 2x2 block into one LLM token (16x fewer tokens than
   patches in total, the default ``"16x"`` mode; ``"4x"`` skips the window merger).
3. The existing OLMo-core **Qwen3.5 LM**: the 35B-A3B checkpoint's text model is
   ``qwen3_5_moe_text`` (Qwen3.5-35B-A3B: Gated DeltaNet + gated full attention, 256 experts, 8
   active, a shared expert), built as the MoE-v2 :class:`~olmo_core.nn.ddp.model.OLMoDDPModel`;
   the 1B checkpoint's is the dense ``qwen3_5_text``. Weights convert with the Qwen3.5 converters.
4. **Canvas M-RoPE** — interleaved 3D RoPE as in Qwen3.5, but an image's thumbnail and its
   high-resolution slices share one 2D canvas: the thumbnail is stretched over the full canvas,
   each slice is placed at its tile offset, and the ``<image>``/``</image>``/``<slice>``/
   ``</slice>``/newline markers are pinned to canvas corners (:func:`minicpm_v_get_rope_index`).

Decoding (prefill, stacked caches, finished rows dropped each step) is
:meth:`~olmo_core.nn.vision.qwen3_5_vl.Qwen3_5VL.generate_batch`, unchanged: only the image
embedding and the position ids differ. Preprocessing (slicing, ``pixel_values``,
``target_sizes``, placeholder expansion) reuses the HF processor (``transformers >= 5.18``).
"""

import itertools
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from typing_extensions import Self

from olmo_core.config import DType
from olmo_core.nn.attention import AttentionBackendName
from olmo_core.nn.transformer.config import _qwen3_5_partial_rotary_factor
from olmo_core.nn.vision.qwen3_5_vl import Qwen3_5VL

__all__ = [
    "MiniCPMVVisionConfig",
    "MiniCPMVVision",
    "MiniCPMVVL",
    "minicpm_v_get_rope_index",
    "load_minicpm_v_vl_from_hf",
]


# ---------------------------------------------------------------------------
# Vision
# ---------------------------------------------------------------------------


@dataclass
class MiniCPMVVisionConfig:
    """Vision tower + merger hyperparameters (HF ``vision_config`` plus top-level merge fields)."""

    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_layers: int = 27
    num_heads: int = 16
    patch_size: int = 14
    image_size: int = 980
    num_channels: int = 3
    layer_norm_eps: float = 1e-6
    insert_layer_id: int = 6
    window_kernel_size: int = 2
    merge_kernel_size: int = 2
    merger_times: int = 1
    text_hidden_size: int = 2048

    @classmethod
    def from_hf(cls, config: Mapping[str, Any]) -> Self:
        """Build from a HF ``minicpmv4_7`` ``config.json`` dict."""
        vc = config["vision_config"]
        win = vc.get("window_kernel_size", (2, 2))
        merge = config.get("merge_kernel_size", (2, 2))
        if win[0] != win[1] or merge[0] != merge[1]:
            raise ValueError("only square window / merge kernels are supported")
        if vc.get("hidden_act", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
            raise ValueError(f"unsupported vision activation {vc.get('hidden_act')}")
        return cls(
            hidden_size=vc["hidden_size"],
            intermediate_size=vc["intermediate_size"],
            num_layers=vc["num_hidden_layers"],
            num_heads=vc["num_attention_heads"],
            patch_size=vc["patch_size"],
            image_size=vc["image_size"],
            num_channels=vc.get("num_channels", 3),
            layer_norm_eps=vc.get("layer_norm_eps", 1e-6),
            insert_layer_id=config.get("insert_layer_id", vc.get("insert_layer_id", 6)),
            window_kernel_size=win[0],
            merge_kernel_size=merge[0],
            merger_times=config.get("merger_times", 1),
            text_hidden_size=config["text_config"]["hidden_size"],
        )


def _gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


class _Attention(nn.Module):
    """Bidirectional multi-head attention with biases (SigLIP)."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, seq_lens: Optional[Sequence[int]] = None) -> torch.Tensor:
        """
        :param x: ``(B, L, D)``.
        :param seq_lens: Split the ``L`` axis into independent sequences (``B`` must be 1);
            ``None`` attends over the whole axis.
        """
        B, L, D = x.shape
        q, k, v = (
            p(x).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
            for p in (self.q_proj, self.k_proj, self.v_proj)
        )
        if seq_lens is None or len(seq_lens) == 1:
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            outs = [
                F.scaled_dot_product_attention(qi, ki, vi)
                for qi, ki, vi in zip(
                    q.split(list(seq_lens), dim=2),
                    k.split(list(seq_lens), dim=2),
                    v.split(list(seq_lens), dim=2),
                )
            ]
            out = torch.cat(outs, dim=2)
        return self.out_proj(out.transpose(1, 2).reshape(B, L, D))


class _MLP(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(_gelu_tanh(self.fc1(x)))


class _EncoderLayer(nn.Module):
    def __init__(self, cfg: MiniCPMVVisionConfig) -> None:
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.self_attn = _Attention(cfg.hidden_size, cfg.num_heads)
        self.layer_norm2 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.mlp = _MLP(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, x: torch.Tensor, seq_lens: Sequence[int]) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x), seq_lens)
        return x + self.mlp(self.layer_norm2(x))


class _Encoder(nn.Module):
    def __init__(self, cfg: MiniCPMVVisionConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_EncoderLayer(cfg) for _ in range(cfg.num_layers)])


class _Embeddings(nn.Module):
    def __init__(self, cfg: MiniCPMVVisionConfig) -> None:
        super().__init__()
        self.patch_embedding = nn.Conv2d(
            cfg.num_channels, cfg.hidden_size, kernel_size=cfg.patch_size, stride=cfg.patch_size
        )
        self.num_patches_per_side = cfg.image_size // cfg.patch_size
        self.position_embedding = nn.Embedding(self.num_patches_per_side**2, cfg.hidden_size)

    def position_ids(self, target_sizes: List[List[int]], device: torch.device) -> torch.Tensor:
        """Nearest-bucket indices into the square position table, crop after crop."""
        side = self.num_patches_per_side
        boundaries = torch.arange(1 / side, 1.0, 1 / side, device=device)
        out = []
        for h, w in target_sizes:
            bh = torch.bucketize(torch.arange(h, device=device) / h, boundaries, right=True)
            bw = torch.bucketize(torch.arange(w, device=device) / w, boundaries, right=True)
            out.append((bh[:, None] * side + bw).flatten())
        return torch.cat(out)

    def forward(self, pixel_values: torch.Tensor, target_sizes: List[List[int]]) -> torch.Tensor:
        # ``pixel_values``: (1, C, patch, num_patches * patch), the NaViT-packed crops.
        x = self.patch_embedding(pixel_values.to(self.patch_embedding.weight.dtype))
        x = x.flatten(2).transpose(1, 2)  # (1, num_patches, D)
        return x + self.position_embedding(self.position_ids(target_sizes, x.device))[None]


def _window_order(target_sizes: List[List[int]], k: int, device: torch.device) -> torch.Tensor:
    """Permutation that groups each crop's raster patches into ``k x k`` windows, windows in
    raster order (HF ``get_vision_window_index`` with ``spatial_merge_size=1``)."""
    out, offset = [], 0
    for h, w in target_sizes:
        if h % k or w % k:
            raise ValueError(f"patch grid {(h, w)} is not divisible by the window size {k}")
        idx = torch.arange(h * w, device=device).view(h // k, k, w // k, k)
        out.append(idx.permute(0, 2, 1, 3).reshape(-1) + offset)
        offset += h * w
    return torch.cat(out)


class _WindowAttentionMerger(nn.Module):
    """Attention inside each ``k x k`` window, then an MLP folds the window into one token
    (plus the window mean as a residual)."""

    def __init__(self, cfg: MiniCPMVVisionConfig) -> None:
        super().__init__()
        self.k = cfg.window_kernel_size
        win = self.k * self.k
        self.layer_norm1 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.self_attn = _Attention(cfg.hidden_size, cfg.num_heads)
        self.pre_norm = nn.LayerNorm(cfg.hidden_size * win, eps=cfg.layer_norm_eps)
        self.linear_1 = nn.Linear(cfg.hidden_size * win, cfg.intermediate_size * win)
        self.linear_2 = nn.Linear(cfg.intermediate_size * win, cfg.hidden_size)

    def forward(self, x: torch.Tensor, target_sizes: List[List[int]]) -> torch.Tensor:
        win = self.k * self.k
        order = _window_order(target_sizes, self.k, x.device)
        x = x[:, order]  # (1, L, D), windows contiguous
        D = x.shape[-1]
        windows = x.view(-1, win, D)
        windows = windows + self.self_attn(self.layer_norm1(windows))
        flat = self.pre_norm(windows.flatten(1))
        out = self.linear_2(_gelu_tanh(self.linear_1(flat))) + windows.mean(dim=1)
        return out[None]


class _DownsampleMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.pre_norm = nn.LayerNorm(in_dim, eps=1e-6)
        self.linear_1 = nn.Linear(in_dim, in_dim)
        self.linear_2 = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Exact (erf) GELU here, unlike the tanh approximation inside the ViT.
        return self.linear_2(F.gelu(self.linear_1(self.pre_norm(x))))


class _Merger(nn.Module):
    """Folds each crop's ``merge x merge`` blocks into one LLM token."""

    def __init__(self, cfg: MiniCPMVVisionConfig) -> None:
        super().__init__()
        if cfg.merger_times != 1:
            raise NotImplementedError("merger_times != 1")
        self.m = cfg.merge_kernel_size
        self.mlp = nn.ModuleList(
            [_DownsampleMLP(cfg.hidden_size * self.m * self.m, cfg.text_hidden_size)]
        )

    def forward(self, x: torch.Tensor, target_sizes: List[List[int]]) -> torch.Tensor:
        m, D = self.m, x.shape[-1]
        out, start = [], 0
        for h, w in target_sizes:
            if h % m or w % m:
                raise ValueError(f"patch grid {(h, w)} is not divisible by the merge size {m}")
            y = x[0, start : start + h * w].view(h // m, m, w // m, m, D)
            out.append(y.permute(0, 2, 1, 3, 4).reshape(-1, m * m * D))
            start += h * w
        return self.mlp[0](torch.cat(out))


class _VisionTower(nn.Module):
    def __init__(self, cfg: MiniCPMVVisionConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embeddings = _Embeddings(cfg)
        self.encoder = _Encoder(cfg)
        self.post_layernorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.vit_merger = _WindowAttentionMerger(cfg)

    def forward(
        self, pixel_values: torch.Tensor, target_sizes: List[List[int]], use_vit_merger: bool
    ) -> Tuple[torch.Tensor, List[List[int]]]:
        x = self.embeddings(pixel_values, target_sizes)
        sizes = [list(s) for s in target_sizes]
        seq_lens = [h * w for h, w in sizes]
        insert = self.cfg.insert_layer_id if use_vit_merger else -1
        for i, layer in enumerate(self.encoder.layers):
            x = layer(x, seq_lens)
            if i == insert:
                x = self.vit_merger(x, sizes)
                k = self.cfg.window_kernel_size
                sizes = [[h // k, w // k] for h, w in sizes]
                seq_lens = [h * w for h, w in sizes]
        return self.post_layernorm(x), sizes


class MiniCPMVVision(nn.Module):
    """Vision tower + merger: ``(pixel_values, target_sizes)`` → one embedding per
    ``<|image_pad|>`` token. Submodule names match HF's ``model.vision_tower`` /
    ``model.merger`` so weights load 1:1."""

    def __init__(self, cfg: MiniCPMVVisionConfig, downsample_mode: str = "16x") -> None:
        super().__init__()
        if downsample_mode not in ("16x", "4x"):
            raise ValueError(f"unknown downsample_mode {downsample_mode!r}")
        self.cfg = cfg
        self.downsample_mode = downsample_mode
        self.vision_tower = _VisionTower(cfg)
        self.merger = _Merger(cfg)

    def forward(self, pixel_values: torch.Tensor, target_sizes: torch.Tensor) -> torch.Tensor:
        sizes = [[int(h), int(w)] for h, w in target_sizes.tolist()]
        x, sizes = self.vision_tower(
            pixel_values.to(self.merger.mlp[0].linear_1.weight.device),
            sizes,
            use_vit_merger=self.downsample_mode != "4x",
        )
        return self.merger(x, sizes)


# ---------------------------------------------------------------------------
# Canvas M-RoPE
# ---------------------------------------------------------------------------


def _group_visual_frames(
    ids: List[int], is_image: List[int], markers: Tuple[int, ...]
) -> List[Tuple[int, int, List[Tuple[int, int, int, List[Tuple[int, int]]]]]]:
    """Group crops into frames (thumbnail + slices) and frames into marker-adjacent groups
    (HF ``MiniCPMV4_7Model._group_visual_frames``, images only)."""
    slice_start_id = markers[0]
    groups: List[Tuple[int, List[Any]]] = []
    open_slices: Optional[List[Tuple[int, int]]] = None
    previous_end = 0
    for kind, run in itertools.groupby(enumerate(is_image), lambda item: item[1]):
        if kind == 0:
            continue
        run_l = list(run)
        crop = (run_l[0][0], run_l[-1][0] + 1)
        if open_slices is not None and ids[crop[0] - 1] == slice_start_id:
            open_slices.append(crop)
        else:
            open_slices = []
            frame = (crop[0], crop[1], open_slices)
            gap = ids[previous_end : crop[0] - 1]
            if groups and all(t in markers for t in gap):
                groups[-1][1].append(frame)
            else:
                groups.append((crop[0] - 1, [frame]))
        previous_end = crop[1]

    def frame_end(last: int) -> int:
        while last < len(ids) and ids[last] in markers:
            last += 1
        return last

    out = []
    for start, frames in groups:
        done = [
            (t0, t1, frame_end(sl[-1][1] if sl else t1), sl) for t0, t1, sl in frames  # type: ignore
        ]
        out.append((start, done[-1][2], done))
    return out


def _grid_positions(
    origin: int,
    h: int,
    w: int,
    canvas_h: int = 0,
    canvas_w: int = 0,
    h_off: int = 0,
    w_off: int = 0,
) -> torch.Tensor:
    canvas_h = canvas_h or h
    canvas_w = canvas_w or w
    hs = torch.linspace(0, canvas_h - 1, h).round().long() + h_off
    ws = torch.linspace(0, canvas_w - 1, w).round().long() + w_off
    H, W = torch.meshgrid(hs, ws, indexing="ij")
    return torch.stack([torch.zeros_like(H), H, W]).reshape(3, -1) + origin


def minicpm_v_get_rope_index(
    input_ids: torch.Tensor,
    target_sizes: Optional[torch.Tensor],
    *,
    image_token_id: int,
    markers: Tuple[int, int, int, int, int],
    merge_factor: int = 4,
) -> torch.Tensor:
    """Canvas M-RoPE ``(3, 1, seq)`` position ids for one ``B == 1`` prompt.

    Ported from ``MiniCPMV4_7Model.get_rope_index`` (images only, no padding).

    :param markers: ``(slice_start, slice_end, image_start, image_end, newline)`` token ids.
    :param merge_factor: Patches per LLM token along each axis (4 for ``"16x"``, 2 for ``"4x"``).
    """
    if input_ids.shape[0] != 1:
        raise ValueError("only B == 1 is supported")
    ids = input_ids[0].tolist()
    n = len(ids)
    is_image = [int(t == image_token_id) for t in ids]
    pos = torch.arange(n).expand(3, -1).clone()
    grids = iter(target_sizes.tolist() if target_sizes is not None else [])

    cur_pos, cur_idx = 0, 0
    for g_start, g_end, frames in _group_visual_frames(ids, is_image, markers):
        if g_start > cur_idx:
            pos[:, cur_idx:g_start] = torch.arange(g_start - cur_idx) + cur_pos
            cur_pos += g_start - cur_idx
        cursor = g_start
        for t0, t1, f_end, slices in frames:
            thumb = next(grids)
            f_start = t0 - 1
            if f_start > cursor:
                pos[:, cursor:f_start] = torch.arange(f_start - cursor) + cur_pos
                cur_pos += f_start - cursor + 1
            f_end = min(f_end, g_end)
            origin = cur_pos
            halo = max(origin - 1, 0)
            sl_h = sl_w = 0
            n_rows = n_cols = 0
            canvas_h, canvas_w = thumb[0] // merge_factor, thumb[1] // merge_factor
            first: List[int] = []
            if slices:
                n_cols = len(slices)
                for k in range(len(slices) - 1):
                    if slices[k + 1][0] - slices[k][1] > 2:
                        n_cols = k + 1
                        break
                n_rows = len(slices) // n_cols if n_cols > 0 else 1
                if n_rows * n_cols != len(slices):
                    n_rows, n_cols = 1, len(slices)
                first = next(grids)
                sl_h, sl_w = first[0] // merge_factor, first[1] // merge_factor
                canvas_h, canvas_w = n_rows * sl_h, n_cols * sl_w

            pos[:, f_start:f_end] = origin
            pos[1:, f_start] = halo
            if t1 < f_end:
                pos[1, t1] = origin + canvas_h
                pos[2, t1] = origin + canvas_w
            pos[:, t0:t1] = _grid_positions(
                origin, thumb[0] // merge_factor, thumb[1] // merge_factor, canvas_h, canvas_w
            )
            for k, (s0, s1) in enumerate(slices):
                h_off = (k // n_cols) * sl_h
                w_off = (k % n_cols) * sl_w
                size = first if k == 0 else next(grids)
                s_h, s_w = size[0] // merge_factor, size[1] // merge_factor
                if s0 - 1 >= f_start:
                    pos[1, s0 - 1] = origin + h_off
                    pos[2, s0 - 1] = origin + w_off
                if s1 < f_end:
                    pos[1, s1] = origin + h_off + s_h - 1
                    pos[2, s1] = origin + w_off + s_w - 1
                pos[:, s0:s1] = _grid_positions(origin, s_h, s_w, h_off=h_off, w_off=w_off)
            for k in range(len(slices) - 1):
                gap0, gap1 = slices[k][1], slices[k + 1][0]
                if gap1 - gap0 <= 2:
                    continue
                boundary_h = (k // n_cols + 1) * sl_h - 1
                for j in range(gap0 + 1, gap1 - 1):
                    pos[1, j] = origin + boundary_h
                    pos[2, j] = origin + n_cols * sl_w
            cur_pos = origin + max(canvas_h, canvas_w) + 1
            cursor = f_end
        if cursor < g_end:
            pos[:, cursor:g_end] = torch.arange(g_end - cursor) + cur_pos
            cur_pos += g_end - cursor
        cur_idx = g_end
    if cur_idx < n:
        pos[:, cur_idx:] = torch.arange(n - cur_idx) + cur_pos
    return pos[:, None, :].to(input_ids.device)


# ---------------------------------------------------------------------------
# Top-level model
# ---------------------------------------------------------------------------


class MiniCPMVVL(Qwen3_5VL):
    """Native MiniCPM-V 4.7: SigLIP tower + mergers + OLMo-core Qwen3.5 (MoE or dense) LM.

    The ``(input_ids, pixel_values, image_grid_thw)`` arguments of :meth:`forward`,
    :meth:`generate` and :meth:`generate_batch` take the HF processor's ``target_sizes`` (one
    ``(h, w)`` patch grid per crop) in place of ``image_grid_thw``.
    """

    def __init__(
        self,
        vision: MiniCPMVVision,
        lm: nn.Module,
        *,
        image_token_id: int,
        markers: Tuple[int, int, int, int, int],
        head_dim: int,
        partial_rotary_factor: float,
        rope_theta: int,
        mrope_section: List[int],
    ) -> None:
        merge_factor = 2 if vision.downsample_mode == "4x" else 4
        super().__init__(
            vision,  # type: ignore[arg-type]
            lm,  # type: ignore[arg-type]
            image_token_id=image_token_id,
            vision_start_token_id=markers[2],
            spatial_merge_size=merge_factor,
            head_dim=head_dim,
            partial_rotary_factor=partial_rotary_factor,
            rope_theta=rope_theta,
            mrope_section=mrope_section,
        )
        self.markers = markers

    def encode_images(self, pixel_values: torch.Tensor, target_sizes: torch.Tensor) -> torch.Tensor:
        """Embeddings for every image token, crop after crop: ``(num_tokens, d_model)``."""
        return self.vision(pixel_values.to(self.device), target_sizes)

    def _embed(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor],
        image_grid_thw: Optional[torch.Tensor],
    ) -> torch.Tensor:
        h = self.lm.embeddings(input_ids)
        if pixel_values is not None and image_grid_thw is not None:
            img = self.encode_images(pixel_values, image_grid_thw)
            mask = input_ids == self.image_token_id
            if int(mask.sum()) != img.shape[0]:
                raise ValueError(
                    f"{int(mask.sum())} image tokens but {img.shape[0]} image features"
                )
            h = h.clone()
            h[mask] = img.to(h.dtype)
        return h

    def _position_ids(
        self, input_ids: torch.Tensor, image_grid_thw: Optional[torch.Tensor]
    ) -> torch.Tensor:
        return minicpm_v_get_rope_index(
            input_ids,
            image_grid_thw,
            image_token_id=self.image_token_id,
            markers=self.markers,
            merge_factor=self.spatial_merge_size,
        )


# ---------------------------------------------------------------------------
# HF loading
# ---------------------------------------------------------------------------


def _hf_file(model_id: str, filename: str) -> str:
    if os.path.isdir(model_id):
        path = os.path.join(model_id, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        return path
    from huggingface_hub import hf_hub_download

    return hf_hub_download(model_id, filename)


def _read_hf_json(model_id: str, filename: str) -> Dict[str, Any]:
    with open(_hf_file(model_id, filename)) as f:
        return json.load(f)


def _iter_hf_safetensors(model_id: str, device: str) -> Iterator[Tuple[str, torch.Tensor]]:
    from safetensors import safe_open

    try:
        shards = sorted(
            set(_read_hf_json(model_id, "model.safetensors.index.json")["weight_map"].values())
        )
    except FileNotFoundError:
        shards = ["model.safetensors"]
    for shard in shards:
        with safe_open(_hf_file(model_id, shard), framework="pt", device=device) as f:
            for key in f.keys():
                yield key, f.get_tensor(key)


def _hf_text_config(text: Mapping[str, Any]) -> Any:
    import transformers

    cls = (
        transformers.Qwen3_5MoeTextConfig
        if text.get("model_type") == "qwen3_5_moe_text"
        else transformers.Qwen3_5TextConfig
    )
    return cls(**{k: v for k, v in text.items() if k != "model_type"})


def build_minicpm_v_vl(
    config: Mapping[str, Any],
    *,
    dtype: torch.dtype = torch.bfloat16,
    init_device: str = "cpu",
    downsample_mode: Optional[str] = None,
) -> MiniCPMVVL:
    """Build an (uninitialized) :class:`MiniCPMVVL` from a HF ``minicpmv4_7`` config dict."""
    from olmo_core.nn.moe.v2.qwen import build_qwen3_moe_config_from_hf_config
    from olmo_core.nn.transformer import TransformerConfig

    if config.get("model_type") != "minicpmv4_7":
        raise ValueError(f"not a minicpmv4_7 config ({config.get('model_type')})")
    if config.get("mrope_mode", "canvas") != "canvas":
        raise ValueError(f"unsupported mrope_mode {config.get('mrope_mode')}")
    text = dict(config["text_config"])
    text_cfg = _hf_text_config(text)
    olmo_dtype = DType.float32 if dtype == torch.float32 else DType.bfloat16
    lm_cfg: Any
    if text.get("model_type") == "qwen3_5_moe_text":
        lm_cfg = build_qwen3_moe_config_from_hf_config(
            text,
            attention_backend=AttentionBackendName.torch,
            dtype=olmo_dtype,
            router_aux_loss_weight=None,
        )
    else:
        lm_cfg = TransformerConfig.qwen3_5_from_hf_config(
            text_cfg, attn_backend=AttentionBackendName.torch, dtype=olmo_dtype
        )
    # Built on ``meta`` and allocated uninitialized: random init on the GPU would JIT ``erfinv``
    # through NVRTC, which fails on GPUs newer than the torch build's CUDA (e.g. B300).
    # Every parameter is overwritten from the checkpoint afterwards.
    lm = _materialize(lm_cfg.build(init_device="meta"), str(init_device))
    vision = MiniCPMVVision(
        MiniCPMVVisionConfig.from_hf(config),
        downsample_mode=str(downsample_mode or config.get("downsample_mode", "16x")),
    ).to(device=init_device, dtype=dtype)
    rp = text.get("rope_parameters") or {}
    model = MiniCPMVVL(
        vision,
        lm,
        image_token_id=int(config["image_token_id"]),
        markers=(
            int(config["slice_start_id"]),
            int(config["slice_end_id"]),
            int(config["image_start_id"]),
            int(config["image_end_id"]),
            int(config["newline_id"]),
        ),
        head_dim=text["head_dim"],
        partial_rotary_factor=_qwen3_5_partial_rotary_factor(text_cfg),
        rope_theta=rp.get("rope_theta", text.get("rope_theta", 10_000_000)),
        mrope_section=list(rp.get("mrope_section", [11, 11, 10])),
    )
    return model.to(dtype=dtype)


def _materialize(module: nn.Module, device: str) -> nn.Module:
    """Allocate a ``meta``-built module on ``device``, keeping buffers computed at build time."""
    kept = {name: buf for name, buf in module.named_buffers() if not buf.is_meta}
    module.to_empty(device=device)
    for name, buf in kept.items():
        owner, _, attr = name.rpartition(".")
        module.get_submodule(owner)._buffers[attr] = buf.to(device)
    return module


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


def load_minicpm_v_vl_from_hf(
    model_id: str = "openbmb/MiniCPM-V-4.7-35B-A3B",
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    hf_state: Optional[Mapping[str, torch.Tensor]] = None,
    load_processor: bool = True,
    downsample_mode: Optional[str] = None,
) -> Tuple[MiniCPMVVL, Any]:
    """
    Load a HF MiniCPM-V 4.7 checkpoint into :class:`MiniCPMVVL`.

    The model is built directly on ``device`` in ``dtype`` and filled from the safetensors shards
    (read onto ``device``). The 35B-A3B model takes about 70 GB in bf16.

    :param model_id: A HF hub id or a local checkpoint directory.
    :param hf_state: An already-loaded checkpoint state dict to convert instead of reading shards.
    :param load_processor: Also load the HF processor (``None`` is returned otherwise); needs
        ``transformers >= 5.18``.
    :param downsample_mode: ``"16x"`` (default) or ``"4x"``; the processor must be called with the
        same mode.

    :returns: ``(model, processor)``.
    """
    from olmo_core.nn.hf.convert import (
        convert_qwen3_5_moe_state_from_hf,
        convert_qwen3_5_state_from_hf,
    )

    config = _read_hf_json(model_id, "config.json")
    model = build_minicpm_v_vl(
        config, dtype=dtype, init_device=device, downsample_mode=downsample_mode
    )
    read_device = device if str(device).startswith("cuda") else "cpu"
    state = dict(_iter_hf_safetensors(model_id, read_device)) if hf_state is None else hf_state
    vis_state = {
        k[len("model.") :]: v
        for k, v in state.items()
        if k.startswith(("model.vision_tower.", "model.merger."))
    }
    _load_casting(model.vision, vis_state)
    del vis_state
    text_cfg = _hf_text_config(config["text_config"])
    convert = (
        convert_qwen3_5_moe_state_from_hf
        if config["text_config"].get("model_type") == "qwen3_5_moe_text"
        else convert_qwen3_5_state_from_hf
    )
    # Only the text model's keys: the Qwen3.5 key normalization would otherwise read e.g. the
    # merger's ``pre_norm.weight`` as the final norm.
    lm_state = convert(
        text_cfg,
        {k: v for k, v in state.items() if k.startswith(("model.language_model.", "lm_head."))},
    )
    del state
    _load_casting(model.lm, lm_state)
    del lm_state
    model.eval()
    processor = None
    if load_processor:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(model_id)
    return model, processor
