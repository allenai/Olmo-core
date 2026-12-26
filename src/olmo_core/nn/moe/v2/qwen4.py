"""
Qwen4-MoE (``model_type: qwen4_moe``, e.g. ``Qwen/Qwen4-35B-A3B``) on the MoE-v2 block.

Qwen4 keeps Qwen3.5-MoE's sequence mixers (Gated DeltaNet on three of every four layers, gated
softmax attention on the fourth) and its routed + shared experts, and changes how they are wired:

* **Hyper-connections.** The residual stream is ``hc_count`` copies wide
  (``hc_count * d_model``). Before each sub-layer a :class:`Qwen4HyperConnection` normalizes every
  copy, mixes them into one ``d_model`` input with learned sigmoid weights, and afterwards adds the
  sub-layer output back into every copy with its own learned weight. It replaces the per-sub-layer
  pre-norms, and a final mixer (no ``block_inject`` weights) replaces the final norm.
* **QSA (query-selected sparse attention).** In each softmax-attention layer a
  :class:`Qwen4QSAIndexer` scores blocks of ``compress_ratio`` keys and every query attends only to
  the tokens of its ``budget // compress_ratio`` best complete blocks plus its own unfinished block.
  For sequences up to ``budget`` tokens that is every earlier token, i.e. plain causal attention.
* **PLE (per-layer embeddings).** Listed layers (one-indexed ``ple_layer_ids``) add hashed 2- and
  3-gram token embeddings, gated per hyper-connection copy and passed through a dilated depthwise
  convolution, to the residual stream before the layer (:class:`Qwen4PLE`).
* The Gated DeltaNet output gate is a sigmoid instead of SiLU.

:class:`Qwen4TransformerBlock` subclasses :class:`~olmo_core.nn.ddp.block.OLMoDDPTransformerBlock`
and overrides only its residual hooks, so attention, Gated DeltaNet, routing and the experts run
the existing code. Ported from ``transformers`` 5.27 ``models/qwen4_exp``.
"""

import math
from dataclasses import dataclass, field
from typing import Any, List, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from olmo_core.config import Config, DType
from olmo_core.nn.attention import Attention
from olmo_core.nn.attention.recurrent import GatedDeltaNetConfig
from olmo_core.nn.ddp.block import (
    OLMoDDPTransformerBlock,
    OLMoDDPTransformerBlockConfig,
)
from olmo_core.nn.transformer.config import OLMoDDPModelConfig, TransformerBlockConfig

__all__ = [
    "Qwen4Options",
    "Qwen4RMSNorm",
    "Qwen4HyperConnection",
    "Qwen4QSAIndexer",
    "Qwen4NGramEmbedding",
    "Qwen4PLE",
    "Qwen4TransformerBlock",
    "Qwen4TransformerBlockConfig",
    "build_qwen4_moe_config_from_hf_config",
    "qsa_causal_selection",
]


@dataclass
class Qwen4Options(Config):
    """The Qwen4-specific hyperparameters a :class:`Qwen4TransformerBlock` needs."""

    hc_count: int = 4
    hc_lowrank: int = 256
    rms_norm_eps: float = 1e-6
    rotary_dim: int = 64
    indexer_n_heads: int = 4
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4
    ple_layer_ids: List[int] = field(default_factory=list)
    """One-indexed ids of the layers with a :class:`Qwen4PLE` module."""
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000
    make_ngram_vocab_size_divisible_by: int = 512
    seed: int = 1234
    vocab_size: int = 248_320
    eos_token_id: int = 248_044
    dtype: DType = DType.float32


# ---------------------------------------------------------------------------
# Norm and hyper-connections
# ---------------------------------------------------------------------------


class Qwen4RMSNorm(nn.Module):
    """RMSNorm with a ``1 + weight`` scale, optionally applied per ``group_size`` slice."""

    def __init__(
        self,
        size: int,
        *,
        group_size: Optional[int] = None,
        eps: float = 1e-6,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ) -> None:
        super().__init__()
        if group_size is not None and size % group_size != 0:
            raise ValueError(f"size ({size}) must be divisible by group_size ({group_size})")
        self.group_size = group_size
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(size, dtype=dtype, device=init_device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.float()
        if self.group_size is not None:
            h = h.unflatten(-1, (-1, self.group_size))
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.group_size is not None:
            h = h.flatten(-2)
        return (h * (1.0 + self.weight.float())).to(x.dtype)


class Qwen4HyperConnection(nn.Module):
    """
    Read a ``d_model`` sub-layer input out of the ``hc_count * d_model`` residual stream.

    Returns ``(mixed_input, residual, inject_weights)``: the sub-layer output ``y`` goes back as
    ``residual + (y[..., None, :] * inject_weights[..., None]).flatten(-2)``. Without
    ``inject`` (the final mixer) only ``mixed_input`` is returned.
    """

    def __init__(
        self,
        d_model: int,
        *,
        hc_count: int,
        hc_lowrank: int,
        eps: float,
        inject: bool = True,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.hc_count = hc_count
        width = hc_count * d_model
        self.hc_norm = Qwen4RMSNorm(
            width, group_size=d_model, eps=eps, dtype=dtype, init_device=init_device
        )
        self.w_mix_down = nn.Linear(width, hc_lowrank, bias=False, dtype=dtype, device=init_device)
        self.w_mix_up = nn.Linear(hc_lowrank, width, bias=False, dtype=dtype, device=init_device)
        self.w_inject = (
            nn.Linear(width, hc_count, bias=False, dtype=dtype, device=init_device)
            if inject
            else None
        )

    def forward(self, x: torch.Tensor) -> Any:
        normed = self.hc_norm(x)
        mix = torch.sigmoid(self.w_mix_up(F.silu(self.w_mix_down(normed) / self.hc_count)))
        streams = (self.hc_count, self.d_model)
        mixed = (mix.unflatten(-1, streams) * normed.unflatten(-1, streams)).mean(dim=-2)
        if self.w_inject is None:
            return mixed
        inject = 2 * torch.sigmoid(self.w_inject(normed) / self.hc_count)
        return mixed, x, inject


def _inject(residual: torch.Tensor, out: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return residual + (out.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


# ---------------------------------------------------------------------------
# QSA indexer
# ---------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _rope_leading(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    """Rotate the leading ``sin.shape[-1]`` dims of ``x``; ``sin``/``cos`` broadcast over heads."""
    rot = sin.shape[-1]
    x_rot, x_pass = x[..., :rot], x[..., rot:]
    x_rot = x_rot * cos + _rotate_half(x_rot) * sin
    return torch.cat((x_rot, x_pass), dim=-1)


def qsa_causal_selection(
    scores: torch.Tensor, counts: torch.Tensor, *, budget: int, group_size: int, kv_len: int
) -> torch.Tensor:
    """
    QSA's key selection as a boolean mask.

    A query whose sequence holds ``count`` tokens so far (itself included) may use the complete
    blocks ``g < count // group_size``; it attends to the tokens of the top
    ``budget // group_size`` of those by ``scores`` and to its own unfinished block
    (tokens ``count // group_size * group_size .. count - 1``). Equal scores go to the earlier
    block. HF uses ``topk``, whose order among equal scores is unspecified, so the two can pick
    different blocks when a query's ``k``-th and ``k+1``-th scores tie (in practice both 0).

    :param scores: ``(..., Q, G)`` block scores.
    :param counts: ``(..., Q)`` tokens per query, in the same logical positions as the keys.
    :param kv_len: Number of key positions in the returned mask (logical positions
        ``0 .. kv_len - 1``).

    :returns: ``(..., Q, kv_len)`` boolean mask.
    """
    n_groups = scores.shape[-1]
    complete = counts // group_size
    groups = torch.arange(n_groups, device=scores.device)
    valid = groups < complete.unsqueeze(-1)
    k = min(budget // group_size, n_groups)
    if k == 0:
        selected = torch.zeros_like(valid)
    elif k >= n_groups:
        selected = valid
    else:
        # Stable sort, not topk: ReLU scores tie (often at 0), and topk's order among ties changes
        # with the number of candidate blocks, so cached decode would disagree with a full pass.
        top_scores, top = scores.masked_fill(~valid, float("-inf")).sort(
            dim=-1, descending=True, stable=True
        )
        top_scores, top = top_scores[..., :k], top[..., :k]
        selected = torch.zeros_like(valid).scatter(-1, top, top_scores > float("-inf"))
    tokens = torch.arange(kv_len, device=scores.device)
    token_group = (tokens // group_size).clamp_max(max(n_groups - 1, 0))
    in_selected = selected.gather(-1, token_group.expand(*selected.shape[:-1], kv_len)) & (
        tokens < n_groups * group_size
    )
    tail_start = (complete * group_size).unsqueeze(-1)
    in_tail = (tokens >= tail_start) & (tokens < counts.unsqueeze(-1))
    return in_selected | in_tail


class Qwen4QSAIndexer(nn.Module):
    """
    Chooses the keys each query of a QSA attention layer may attend to.

    Queries get ``n_heads`` normalized, rotary-embedded index heads; keys are averaged over blocks
    of ``compress_ratio`` tokens, normalized and rotary-embedded at the block's first position.
    A block's score is ``sum_heads relu(q . k) / sqrt(head_dim)``.
    """

    def __init__(
        self,
        d_model: int,
        *,
        n_heads: int,
        head_dim: int,
        budget: int,
        compress_ratio: int,
        eps: float,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
    ) -> None:
        super().__init__()
        if budget % compress_ratio != 0:
            raise ValueError("budget must be divisible by compress_ratio")
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.budget = budget
        self.compress_ratio = compress_ratio
        self.w_qk = nn.Linear(
            d_model, (n_heads + 1) * head_dim, bias=False, dtype=dtype, device=init_device
        )
        self.q_norm = Qwen4RMSNorm(head_dim, eps=eps, dtype=dtype, init_device=init_device)
        self.k_norm = Qwen4RMSNorm(head_dim, eps=eps, dtype=dtype, init_device=init_device)

    def project(
        self, x: torch.Tensor, pos_sin: torch.Tensor, pos_cos: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Index queries ``(B, T, H, D)`` (normed, rotated) and raw keys ``(B, T, D)``."""
        B, T, _ = x.shape
        q, k = self.w_qk(x).split([self.n_heads * self.head_dim, self.head_dim], dim=-1)
        q = self.q_norm(q.view(B, T, self.n_heads, self.head_dim))
        q = _rope_leading(q, pos_sin.unsqueeze(-2), pos_cos.unsqueeze(-2))
        return q, k

    def compress(self, keys: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
        """Block keys from ``(B, G, compress_ratio, D)`` raw keys and the blocks' first-position
        ``sin``/``cos`` (``(B, G, rot)``)."""
        k = self.k_norm(keys.float().mean(dim=-2).to(keys.dtype))
        return _rope_leading(k, sin, cos)

    def scores(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """``(B, T, G)`` block scores for queries ``(B, T, H, D)`` and block keys ``(B, G, D)``."""
        s = torch.einsum("bthd,bgd->bthg", q.float(), k.float())
        return s.relu().sum(dim=-2) / math.sqrt(self.head_dim)

    def forward(
        self, x: torch.Tensor, pos_sin: torch.Tensor, pos_cos: torch.Tensor
    ) -> torch.Tensor:
        """
        The ``(B, 1, T, T)`` selection mask for unpadded sequences ``x`` (``(B, T, d_model)``)
        that start at position 0, with ``pos_sin``/``pos_cos`` of shape ``(T, rot)``.
        """
        B, T, _ = x.shape
        g = self.compress_ratio
        if T // g <= self.budget // g:
            # Every complete block fits the budget: each query sees all earlier tokens.
            causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            return causal.expand(B, 1, T, T)
        return self.prefill(x, pos_sin, pos_cos)[0]

    def prefill(
        self, x: torch.Tensor, pos_sin: torch.Tensor, pos_cos: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """:meth:`forward`'s mask (always computed) and the raw index keys ``(B, T, D)``."""
        B, T, _ = x.shape
        g = self.compress_ratio
        q, k = self.project(x, pos_sin, pos_cos)
        n_groups = T // g  # only complete blocks can be selected
        keys = k[:, : n_groups * g].unflatten(1, (n_groups, g))
        starts = torch.arange(n_groups, device=x.device) * g
        block_k = self.compress(keys, pos_sin[starts].unsqueeze(0), pos_cos[starts].unsqueeze(0))
        counts = torch.arange(1, T + 1, device=x.device).expand(B, T)
        mask = qsa_causal_selection(
            self.scores(q, block_k), counts, budget=self.budget, group_size=g, kv_len=T
        )
        return mask.unsqueeze(1), k


# ---------------------------------------------------------------------------
# PLE (hashed n-gram per-layer embeddings)
# ---------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _layer_multipliers(vocab_size: int, ngram_size: int, ple_index: int, seed: int) -> List[int]:
    half_bound = max(1, ((1 << 63) - 1) // max(vocab_size, 1) // 2)
    base_seed = seed + _PRIME_1 * ple_index
    return [
        2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half_bound) + 1
        for i in range(ngram_size)
    ]


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _primes_after(start: int, count: int) -> List[int]:
    primes, p = [], start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
        primes.append(p)
    return primes


class Qwen4NGramEmbedding(nn.Module):
    """
    Hashed embeddings of each token's preceding 2- and 3-grams (``(ngram_size - 1) *
    heads_per_ngram`` heads, each with its own prime-sized table slice). Context does not cross an
    EOS token: positions before a sequence's first token (or right after an EOS) read as EOS.
    """

    def __init__(self, opts: Qwen4Options, embedding_dim: int, ple_index: int, init_device: str):
        super().__init__()
        self.ngram_size = opts.ngram_size
        self.heads_per_ngram = opts.heads_per_ngram
        self.n_heads = (opts.ngram_size - 1) * opts.heads_per_ngram
        self.eos_token_id = opts.eos_token_id
        sizes = _primes_after(opts.ngram_vocab_size_base - 1, (ple_index + 1) * self.n_heads)[
            ple_index * self.n_heads :
        ]
        offsets = [sum(sizes[:i]) for i in range(len(sizes))]
        multipliers = _layer_multipliers(opts.vocab_size, opts.ngram_size, ple_index, opts.seed)
        self.register_buffer(
            "multipliers", torch.tensor(multipliers, dtype=torch.long), persistent=False
        )
        self.register_buffer("head_sizes", torch.tensor(sizes, dtype=torch.long), persistent=False)
        self.register_buffer(
            "head_offsets", torch.tensor(offsets, dtype=torch.long), persistent=False
        )
        div = opts.make_ngram_vocab_size_divisible_by
        padded = math.ceil(sum(sizes) / div) * div
        self.embedding = nn.Embedding(
            padded,
            embedding_dim // self.n_heads,
            dtype=opts.dtype.as_pt(),
            device=init_device,
        )

    def _shifted(self, history: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return history
        B, L = history.shape
        positions = torch.arange(L, device=history.device)
        eos_at = torch.where(history == self.eos_token_id, positions, -1)
        last_eos = torch.cummax(eos_at, dim=1).values
        start = torch.cat([last_eos.new_full((B, 1), -1), last_eos[:, :-1]], dim=1) + 1
        source = positions - shift
        shifted = history.gather(1, source.clamp_min(0).expand(B, -1))
        valid = (positions - start >= shift) & (source >= 0)
        return torch.where(valid, shifted, history.new_full((), self.eos_token_id))

    def forward(
        self, input_ids: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        :param input_ids: ``(B, T)`` token ids.
        :param context: ``(B, ngram_size - 1)`` ids before ``input_ids`` (``None``: sequence start).

        :returns: ``(B, T, embedding_dim)``.
        """
        B, T = input_ids.shape
        input_ids = input_ids.long()
        if context is None:
            context = input_ids.new_full((B, self.ngram_size - 1), self.eos_token_id)
        history = torch.cat([context.long(), input_ids], dim=1)
        shifted = [self._shifted(history, s) for s in range(self.ngram_size)]
        blocks = []
        for n in range(2, self.ngram_size + 1):
            mixed = shifted[0] * self.multipliers[0]
            for pos in range(1, n):
                mixed = torch.bitwise_xor(mixed, shifted[pos] * self.multipliers[pos])
            lo = (n - 2) * self.heads_per_ngram
            hi = lo + self.heads_per_ngram
            ids = torch.remainder(mixed.unsqueeze(-1), self.head_sizes[lo:hi])
            blocks.append(ids + self.head_offsets[lo:hi])
        ids = torch.cat(blocks, dim=-1)[:, -T:]
        return self.embedding(ids).flatten(-2)


class Qwen4PLE(nn.Module):
    """
    Adds gated n-gram features to every hyper-connection copy of the residual stream: one shared
    value and a key per copy are projected from :class:`Qwen4NGramEmbedding`; a copy's normalized
    activations gate the value (signed-sqrt dot product, sigmoid); a causal dilated depthwise
    convolution (SiLU) of the normalized gated values is added on top.
    """

    def __init__(self, d_model: int, opts: Qwen4Options, ple_index: int, init_device: str = "cpu"):
        super().__init__()
        dtype = opts.dtype.as_pt()
        self.d_model = d_model
        self.hc_count = opts.hc_count
        width = opts.hc_count * d_model
        self.ngram = Qwen4NGramEmbedding(opts, opts.ple_embed_dim, ple_index, init_device)
        self.w_key = nn.Linear(
            opts.ple_embed_dim, width, bias=False, dtype=dtype, device=init_device
        )
        self.w_value = nn.Linear(
            opts.ple_embed_dim, d_model, bias=False, dtype=dtype, device=init_device
        )
        norm = dict(group_size=d_model, eps=opts.rms_norm_eps, dtype=dtype, init_device=init_device)
        self.key_norm = Qwen4RMSNorm(width, **norm)  # type: ignore[arg-type]
        self.query_norm = Qwen4RMSNorm(width, **norm)  # type: ignore[arg-type]
        self.conv_norm = Qwen4RMSNorm(width, **norm)  # type: ignore[arg-type]
        self.conv_kernel_size = opts.ple_conv_kernel_size
        self.conv_dilation = opts.ngram_size
        self.conv_weight = nn.Parameter(
            torch.zeros(width, opts.ple_conv_kernel_size, dtype=dtype, device=init_device)
        )

    @property
    def conv_context(self) -> int:
        """Previous conv inputs a step needs: ``(kernel_size - 1) * dilation``."""
        return (self.conv_kernel_size - 1) * self.conv_dilation

    def features(self, x: torch.Tensor, input_ids: torch.Tensor, context: Optional[torch.Tensor]):
        """The gated values and their normalized copies (the convolution's input)."""
        emb = self.ngram(input_ids, context)
        streams = (self.hc_count, self.d_model)
        key = self.key_norm(self.w_key(emb)).unflatten(-1, streams)
        query = self.query_norm(x).unflatten(-1, streams)
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(self.d_model)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (torch.sigmoid(gate) * self.w_value(emb).unsqueeze(-2)).flatten(-2)
        return gated, self.conv_norm(gated)

    def conv(self, window: torch.Tensor, steps: int) -> torch.Tensor:
        """Causal dilated depthwise convolution outputs for the last ``steps`` rows of
        ``window`` (``(B, L, width)``, already left-padded or prefixed with history)."""
        out = F.conv1d(
            window.transpose(1, 2),
            self.conv_weight.to(window.dtype).unsqueeze(1),
            groups=window.shape[-1],
            dilation=self.conv_dilation,
        )
        return F.silu(out.transpose(1, 2)[:, -steps:])

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        gated, normed = self.features(x, input_ids, None)
        window = F.pad(normed, (0, 0, self.conv_context, 0))
        return gated + self.conv(window, T)


# ---------------------------------------------------------------------------
# Cached decoding state
# ---------------------------------------------------------------------------


class Qwen4DecodeState:
    """
    Per-block decode state beyond the mixer's own (keys/values, Gated DeltaNet state) for cached
    generation with :class:`~olmo_core.nn.vision.qwen4_vl.Qwen4VL`.

    - PLE blocks keep the last ``ngram_size - 1`` token ids (``ple_ctx``) and the last
      ``conv_context`` normalized gated values (``ple_conv``).
    - QSA attention blocks keep, per row and in the row's own token positions, the raw index
      keys and their ``sin``/``cos`` (``keys``/``sin``/``cos``), the compressed block keys
      (``blocks``) and the token count (``counts``). The softmax-attention cache is left-padded;
      ``offset`` is each row's padding, so token ``p`` of a row sits in cache column
      ``offset + p``.

    Prefill (one prompt) fills it; :meth:`stack` batches prefilled states for decoding with room
    for ``capacity`` more tokens.
    """

    def __init__(self) -> None:
        self.decoding = False
        self.ple_ctx: Optional[torch.Tensor] = None
        self.ple_conv: Optional[torch.Tensor] = None
        self.keys: Optional[torch.Tensor] = None
        self.sin: Optional[torch.Tensor] = None
        self.cos: Optional[torch.Tensor] = None
        self.blocks: Optional[torch.Tensor] = None
        self.counts: Optional[torch.Tensor] = None
        self.offset: Optional[torch.Tensor] = None
        self.group_size = 1

    @classmethod
    def stack(cls, states: List["Qwen4DecodeState"], capacity: int) -> "Qwen4DecodeState":
        out = cls()
        out.decoding = True
        if states[0].ple_ctx is not None:
            out.ple_ctx = torch.cat([st.ple_ctx for st in states], dim=0)  # type: ignore[misc]
            out.ple_conv = torch.cat([st.ple_conv for st in states], dim=0)  # type: ignore[misc]
        if states[0].keys is not None:
            lens = [st.keys.shape[1] for st in states]  # type: ignore[union-attr]
            longest = max(lens)
            size = longest + capacity
            b = len(states)

            def right_pad(name: str) -> torch.Tensor:
                first = getattr(states[0], name)
                buf = first.new_zeros((b, size) + tuple(first.shape[2:]))
                for row, (st, n) in enumerate(zip(states, lens)):
                    buf[row, :n] = getattr(st, name)[0]
                return buf

            out.keys, out.sin, out.cos = right_pad("keys"), right_pad("sin"), right_pad("cos")
            first = states[0].blocks
            assert first is not None
            # One slot per block of the whole buffer (block g covers tokens g*G .. g*G + G - 1).
            out.group_size = states[0].group_size
            out.blocks = first.new_zeros((b, size // out.group_size + 1, first.shape[-1]))
            for row, st in enumerate(states):
                n_blocks = st.blocks.shape[1]  # type: ignore[union-attr]
                out.blocks[row, :n_blocks] = st.blocks[0]  # type: ignore[index]
            device = out.keys.device
            out.counts = torch.tensor(lens, device=device)
            out.offset = longest - out.counts
        return out

    def select(self, rows: torch.Tensor) -> None:
        for name in ("ple_ctx", "ple_conv", "keys", "sin", "cos", "blocks", "counts", "offset"):
            t = getattr(self, name)
            if t is not None:
                setattr(self, name, t.index_select(0, rows))


def _ple_prefill_state(ple: "Qwen4PLE", st: Qwen4DecodeState, ids: torch.Tensor, normed):
    n = ple.ngram.ngram_size - 1
    st.ple_ctx = F.pad(ids.long(), (n, 0), value=ple.ngram.eos_token_id)[:, -n:]
    st.ple_conv = F.pad(normed, (0, 0, ple.conv_context, 0))[:, -ple.conv_context :]


def _qsa_decode_mask(
    indexer: Qwen4QSAIndexer, st: Qwen4DecodeState, x: torch.Tensor, sin: torch.Tensor, cos
) -> Optional[torch.Tensor]:
    """Append this step's index key to every row and return the ``(B, 1, 1, S)`` keep-mask over
    the left-padded attention cache columns (``None`` while every row's history fits the budget).
    """
    assert st.keys is not None and st.counts is not None and st.offset is not None
    assert st.sin is not None and st.cos is not None
    B = x.shape[0]
    g = indexer.compress_ratio
    rows = torch.arange(B, device=x.device)
    # One position per row: row b's rotary table row is row b of sin/cos.
    q, k = indexer.project(x, sin.unsqueeze(1), cos.unsqueeze(1))
    pos = st.counts
    st.keys[rows, pos] = k[:, 0]
    st.sin[rows, pos] = sin.to(st.sin.dtype)
    st.cos[rows, pos] = cos.to(st.cos.dtype)
    counts = pos + 1
    st.counts = counts
    assert st.blocks is not None
    # A row whose count reached a multiple of g just completed block counts // g - 1.
    done = counts % g == 0
    if bool(done.any()):
        gi = (counts // g - 1).clamp_min(0)
        idx = (gi * g).view(B, 1) + torch.arange(g, device=x.device)
        raw = st.keys.gather(1, idx.unsqueeze(-1).expand(-1, -1, st.keys.shape[-1]))
        start = gi * g
        new = indexer.compress(
            raw.unsqueeze(1), st.sin[rows, start].unsqueeze(1), st.cos[rows, start].unsqueeze(1)  # type: ignore[index]
        )[:, 0]
        old = st.blocks[rows, gi]
        st.blocks[rows, gi] = torch.where(done.view(B, 1), new.to(old.dtype), old)
    if int(counts.max()) // g <= indexer.budget // g:
        return None
    n_groups = int(counts.max()) // g
    scores = indexer.scores(q, st.blocks[:, :n_groups])  # (B, 1, G)
    kv_len = n_groups * g + g
    logical = qsa_causal_selection(
        scores, counts.view(B, 1), budget=indexer.budget, group_size=g, kv_len=kv_len
    )[:, 0]
    # Map to cache columns: column c holds token c - offset of its row.
    n_cols = int(st.offset[0] + counts[0])
    cols = torch.arange(n_cols, device=x.device).view(1, -1) - st.offset.view(B, 1)
    inside = (cols >= 0) & (cols < kv_len)
    mask = logical.gather(1, cols.clamp(0, kv_len - 1)) & inside
    return mask.view(B, 1, 1, n_cols)


# ---------------------------------------------------------------------------
# Block
# ---------------------------------------------------------------------------


class Qwen4TransformerBlock(OLMoDDPTransformerBlock):
    """
    An :class:`~olmo_core.nn.ddp.block.OLMoDDPTransformerBlock` whose residual stream is
    ``hc_count * d_model`` wide (see the module docstring). Its input and output are that wide
    stream; the extra block kwarg ``qwen4_input_ids`` (``(B, T)`` token ids) feeds PLE.
    """

    def __init__(self, *, qwen4: Qwen4Options, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        init_device = kwargs.get("init_device", "cpu")
        dtype = qwen4.dtype.as_pt()
        # The hyper-connection norms replace the pre-norms.
        self.attention_norm = None  # type: ignore[assignment]
        self.feed_forward_norm = None  # type: ignore[assignment]
        hc = dict(
            hc_count=qwen4.hc_count,
            hc_lowrank=qwen4.hc_lowrank,
            eps=qwen4.rms_norm_eps,
            dtype=dtype,
            init_device=init_device,
        )
        self.attn_hc = Qwen4HyperConnection(self.d_model, **hc)  # type: ignore[arg-type]
        self.mlp_hc = Qwen4HyperConnection(self.d_model, **hc)  # type: ignore[arg-type]
        self.indexer: Optional[Qwen4QSAIndexer] = None
        if isinstance(self.attention, Attention):
            self.indexer = Qwen4QSAIndexer(
                self.d_model,
                n_heads=qwen4.indexer_n_heads,
                head_dim=qwen4.indexer_head_dim,
                budget=qwen4.indexer_budget,
                compress_ratio=qwen4.indexer_compress_ratio,
                eps=qwen4.rms_norm_eps,
                dtype=dtype,
                init_device=init_device,
            )
        self.ple: Optional[Qwen4PLE] = None
        if self.block_idx + 1 in qwen4.ple_layer_ids:
            if self.indexer is not None:
                raise ValueError("Qwen4 PLE is only supported on linear-attention layers")
            ple_index = sorted(qwen4.ple_layer_ids).index(self.block_idx + 1)
            self.ple = Qwen4PLE(self.d_model, qwen4, ple_index, init_device=init_device)
        self._mlp_hc_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._decode_slot: Optional[Any] = None

    def bind_decode_slot(self, slot: Optional[Any]) -> None:
        """
        Attach (or with ``None`` detach) a cached-decoding slot of
        :func:`~olmo_core.nn.vision.qwen3_5_vl._decode_cache`; the block then keeps its
        :class:`Qwen4DecodeState` in ``slot.cache.aux``.
        """
        self._decode_slot = slot

    def _decode_state(self) -> Optional[Qwen4DecodeState]:
        if self._decode_slot is None or (self.ple is None and self.indexer is None):
            return None
        cache = self._decode_slot.cache
        if cache.aux is None:
            if cache.decoding:
                raise RuntimeError("Qwen4 decode state missing for a decoding cache")
            cache.aux = Qwen4DecodeState()
        return cache.aux

    def forward(  # type: ignore[override]
        self, x: torch.Tensor, *, qwen4_input_ids: Optional[torch.Tensor] = None, **kwargs: Any
    ) -> torch.Tensor:
        if self.ple is not None:
            if qwen4_input_ids is None:
                raise ValueError("Qwen4 PLE layers need the `qwen4_input_ids` block kwarg")
            st = self._decode_state()
            if st is None:
                x = x + self.ple(x, qwen4_input_ids)
            elif not st.decoding:
                gated, normed = self.ple.features(x, qwen4_input_ids, None)
                window = F.pad(normed, (0, 0, self.ple.conv_context, 0))
                _ple_prefill_state(self.ple, st, qwen4_input_ids, normed)
                x = x + gated + self.ple.conv(window, x.shape[1])
            else:
                assert st.ple_ctx is not None and st.ple_conv is not None
                gated, normed = self.ple.features(x, qwen4_input_ids, st.ple_ctx)
                window = torch.cat([st.ple_conv.to(normed.dtype), normed], dim=1)
                n = st.ple_ctx.shape[1]
                st.ple_ctx = torch.cat([st.ple_ctx, qwen4_input_ids.long()], dim=1)[:, -n:]
                st.ple_conv = window[:, -self.ple.conv_context :]
                x = x + gated + self.ple.conv(window, x.shape[1])
        return super().forward(x, **kwargs)

    def qsa_mask(self, mixed: torch.Tensor, **kwargs: Any) -> Optional[torch.Tensor]:
        """The attention keep-mask for this layer's QSA selection (``None`` for linear layers)."""
        if self.indexer is None:
            return None
        sin, cos = kwargs["pos_sin"], kwargs["pos_cos"]
        st = self._decode_state()
        if st is None:
            return self.indexer(mixed, sin, cos)
        if not st.decoding:
            mask, keys = self.indexer.prefill(mixed, sin, cos)
            T = mixed.shape[1]
            st.keys, st.sin, st.cos = keys, sin[:T].unsqueeze(0), cos[:T].unsqueeze(0)
            g = self.indexer.compress_ratio
            st.group_size = g
            n_groups = T // g
            starts = torch.arange(n_groups, device=mixed.device) * g
            st.blocks = self.indexer.compress(
                keys[:, : n_groups * g].unflatten(1, (n_groups, g)),
                sin[starts].unsqueeze(0),
                cos[starts].unsqueeze(0),
            )
            return mask
        return _qsa_decode_mask(self.indexer, st, mixed, sin, cos)

    def _res_norm_attn(self, block_inp: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        mixed, residual, weights = self.attn_hc(block_inp)
        mask = self.qsa_mask(mixed, **kwargs)
        if mask is not None:
            kwargs["and_mask"] = mask
        return _inject(residual, self.attention(mixed, **kwargs), weights)

    def _prepare_moe_input(self, x: torch.Tensor) -> torch.Tensor:
        mixed, residual, weights = self.mlp_hc(x)
        self._mlp_hc_state = (residual, weights)
        return mixed

    def _res_norm_mlp(self, residual: torch.Tensor, mlp_out: torch.Tensor) -> torch.Tensor:
        del residual  # the wide stream saved by _prepare_moe_input
        assert self._mlp_hc_state is not None
        wide, weights = self._mlp_hc_state
        self._mlp_hc_state = None
        return _inject(wide, mlp_out, weights)

    def _mix_shared_out(
        self,
        shared_out: torch.Tensor,
        shared_expert_weights: Optional[torch.Tensor],
        output_shape: torch.Size,
    ) -> torch.Tensor:
        # The caller passes the wide stream's shape; the experts work at d_model.
        B, S = output_shape[0], output_shape[1]
        return super()._mix_shared_out(
            shared_out, shared_expert_weights, torch.Size((B, S, self.d_model))
        )


@dataclass
class Qwen4TransformerBlockConfig(OLMoDDPTransformerBlockConfig):
    """Builds a :class:`Qwen4TransformerBlock`."""

    qwen4: Qwen4Options = field(default_factory=Qwen4Options)

    def _build_block(self, **kwargs: Any) -> OLMoDDPTransformerBlock:
        return Qwen4TransformerBlock(**kwargs)


def build_qwen4_moe_config_from_hf_config(
    hf_config: Mapping[str, Any], **overrides: Any
) -> Tuple[OLMoDDPModelConfig, Qwen4Options]:
    """
    Build the LM config for a HuggingFace Qwen4-MoE config (``model_type: qwen4_moe``, or its
    ``text_config``).

    The returned :class:`~olmo_core.nn.transformer.config.OLMoDDPModelConfig` builds the blocks; the
    embedding repeat into the wide stream and the final :class:`Qwen4HyperConnection` mixer live
    outside it (see :class:`~olmo_core.nn.vision.qwen4_vl.Qwen4VL`). Its LM head has no norm.

    :returns: ``(lm_config, qwen4_options)``.
    """
    from olmo_core.nn.moe.v2.qwen import (
        build_qwen3_moe_config,
        get_qwen3_moe_text_config_overrides,
    )

    text = dict(hf_config.get("text_config", hf_config))
    if text.get("layer_types") is not None:
        # Saved configs name the QSA layers "indexed_attention"; their attention is full softmax
        # attention restricted by the indexer's selection mask.
        text["layer_types"] = [
            "full_attention" if t == "indexed_attention" else t for t in text["layer_types"]
        ]
    kwargs = get_qwen3_moe_text_config_overrides({"text_config": text})
    kwargs.update(overrides)
    config = build_qwen3_moe_config(**kwargs)
    dtype = kwargs.get("dtype", DType.bfloat16)
    eos = text.get("eos_token_id")
    opts = Qwen4Options(
        hc_count=text["hc_count"],
        hc_lowrank=text["hc_lowrank"],
        rms_norm_eps=text["rms_norm_eps"],
        rotary_dim=kwargs["attention_rotary_dim"],
        indexer_n_heads=text["indexer_n_heads"],
        indexer_head_dim=text["indexer_head_dim"],
        indexer_budget=text["indexer_budget"],
        indexer_compress_ratio=text["indexer_compress_ratio"],
        ple_layer_ids=sorted(set(text.get("ple_layer_ids") or [])),
        ple_embed_dim=text.get("ple_embed_dim") or text["hidden_size"],
        ple_conv_kernel_size=text.get("ple_conv_kernel_size", 4),
        ngram_size=text.get("ngram_size", 3),
        heads_per_ngram=text.get("heads_per_ngram", 8),
        ngram_vocab_size_base=text.get("ngram_vocab_size_base", 20_000_000),
        make_ngram_vocab_size_divisible_by=text.get("make_ngram_vocab_size_divisible_by", 128),
        seed=text.get("seed", 1234),
        vocab_size=text["vocab_size"],
        eos_token_id=eos[0] if isinstance(eos, list) else eos,
        dtype=dtype,
    )
    if opts.indexer_head_dim < opts.rotary_dim:
        raise ValueError("Qwen4 rotary dims must fit the QSA index head")

    def convert(block: TransformerBlockConfig) -> Qwen4TransformerBlockConfig:
        if not isinstance(block, OLMoDDPTransformerBlockConfig):
            raise TypeError(f"expected an OLMoDDP block config, got {type(block).__name__}")
        fields = block.as_dict(exclude_none=False, recurse=False)
        if isinstance(block.sequence_mixer, GatedDeltaNetConfig):
            mixer = block.sequence_mixer.copy()  # type: ignore[attr-defined]
            mixer.gate_activation = str(
                text.get("output_gate_type") or text.get("hidden_act") or "silu"
            )
            if mixer.gate_activation == "silu":
                mixer.gate_activation = "swish"
            fields["sequence_mixer"] = mixer
        return Qwen4TransformerBlockConfig(qwen4=opts, **fields)

    if isinstance(config.block, dict):
        config.block = {name: convert(b) for name, b in config.block.items()}
    else:
        config.block = convert(config.block)
    config.lm_head.layer_norm = None
    return config, opts
