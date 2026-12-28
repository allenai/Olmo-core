"""
Streaming HuggingFace safetensors -> OLMo-core (OLMoDDP / fused MoE-v2) weight converter & loader
for Qwen3.5-MoE (GatedDeltaNet + GQA + routed experts + gated shared expert + (1+w) RMSNorm) and
Qwen3-MoE (GQA + routed experts + RMSNorm).

Key capabilities:
1. Rank-local streaming via ``safetensors.safe_open`` slice reads: under Expert Parallelism (EP=8/16)
   and/or Pipeline Parallelism (PP>=1), each rank reads ONLY its local layers and its local expert
   slice ``[ep_rank * num_local_experts : (ep_rank + 1) * num_local_experts]`` directly from Weka
   without materializing a full unsharded 70B-400B CPU state dict or writing duplicate checkpoints.
2. Exact mathematical transformations verified against ``transformers`` ``Qwen3_5MoeForConditionalGeneration``:
   - Multimodal/text prefix normalization (``model.language_model.layers.*`` or ``model.layers.*``),
     ignoring ``visual.*`` and ``mtp.*`` keys.
   - ``Qwen3_5MoeRMSNorm`` zero-centered ``(1.0 + weight)`` affine conversion in FP32 for
     ``attention_norm``, ``feed_forward_norm``, ``lm_head.norm``, ``q_norm``, and ``k_norm``
     (while preserving ``GatedDeltaNet.o_norm`` ``FusedRMSNormGated`` unit-centered weights as-is).
   - ``Qwen3.5`` interleaved per-head ``q_proj`` ``[q_0, g_0, q_1, g_1, ...]`` split into separate
     ``OLMo-core`` ``attention.w_q`` and ``attention.w_g`` projections.
   - ``GatedDeltaNet`` ``in_proj_qkv`` / ``conv1d`` split into ``w_q, w_k, w_v`` and
     ``q_conv1d, k_conv1d, v_conv1d``, plus ``in_proj_z -> w_g``, ``in_proj_a -> w_a``,
     ``in_proj_b -> w_b``, ``out_proj -> w_out``, ``A_log``, ``dt_bias``, and ``norm -> o_norm``.
   - Fused 3D ``mlp.experts.gate_up_proj`` ``(E, 2H, D)`` (HF ``[gate, up]``) reordered to
     ``OLMo-core`` ``routed_experts.w_up_gate`` ``(E_local, 2H, D)`` (``[up, gate]``), and
     ``mlp.experts.down_proj`` ``(E, D, H)`` transposed to ``routed_experts.w_down``
     ``(E_local, H, D)`` (also supports unfused per-expert 2D ``experts.{e}.{gate,up,down}_proj``).
   - ``shared_expert.{up,gate,down}_proj`` packed into ``shared_experts.w_up_gate`` ``(D, 2H_s)``
     (``[up.T, gate.T]``) and ``shared_experts.w_down`` ``(1, H_s, D)`` (``down.T.unsqueeze(0)``),
     plus ``shared_expert_gate.weight`` ``(1, D)`` -> ``shared_experts_router.weight`` ``(D,)``.
3. Strict completeness check: asserts 100% parameter coverage on every rank, exact tensor shapes,
   and finite values, then refreshes any rowwise-FP8 weight caches before DDP/optimizer init.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from safetensors import safe_open

from olmo_core.distributed.utils import get_rank, is_distributed
from olmo_core.nn.ddp import OLMoDDPModel
from olmo_core.train.train_module import OLMoDDPTrainModule, OLMoDDPTrainModuleConfig

log = logging.getLogger(__name__)


def _split_interleaved_q_gate(
    q_proj: torch.Tensor, n_heads: int, head_dim: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Split HF Qwen3.5 interleaved ``q_proj`` ``[q_0, g_0, q_1, g_1, ...]`` of shape
    ``(2 * n_heads * head_dim, d_model)`` into ``(w_q, w_g)`` each ``(n_heads * head_dim, d_model)``.
    """
    hidden_size = q_proj.shape[1]
    q_gate = q_proj.view(n_heads, 2, head_dim, hidden_size)
    w_q = q_gate[:, 0].reshape(n_heads * head_dim, hidden_size).contiguous()
    w_g = q_gate[:, 1].reshape(n_heads * head_dim, hidden_size).contiguous()
    return w_q, w_g


class QwenMoESafetensorsIndex:
    """Lazy, slice-capable reader over single or sharded HuggingFace safetensors checkpoints."""

    def __init__(self, checkpoint_dir: str | Path):
        self.root = Path(checkpoint_dir)
        if not self.root.is_dir():
            raise FileNotFoundError(f"HF checkpoint directory does not exist: {self.root}")

        cfg_path = self.root / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing config.json in HF checkpoint directory: {self.root}")
        with cfg_path.open("r") as f:
            self.raw_config: Dict[str, Any] = json.load(f)

        self.text_config: Dict[str, Any] = self.raw_config.get("text_config", self.raw_config)
        self.model_type: str = str(
            self.text_config.get("model_type") or self.raw_config.get("model_type") or ""
        )
        self.is_qwen3_5: bool = (
            "linear_num_key_heads" in self.text_config
            or "qwen3_5" in self.model_type
            or "qwen3_6" in self.model_type
        )

        index_path = self.root / "model.safetensors.index.json"
        single_path = self.root / "model.safetensors"
        if index_path.is_file():
            with index_path.open("r") as f:
                raw_wm: Dict[str, str] = json.load(f)["weight_map"]
        elif single_path.is_file():
            with safe_open(str(single_path), framework="pt", device="cpu") as sf:
                raw_wm = {k: "model.safetensors" for k in sf.keys()}
        else:
            shards = sorted(self.root.glob("*.safetensors"))
            if not shards:
                raise FileNotFoundError(f"No .safetensors files found in {self.root}")
            raw_wm = {}
            for shard in shards:
                with safe_open(str(shard), framework="pt", device="cpu") as sf:
                    for k in sf.keys():
                        raw_wm[k] = shard.name

        # Map normalized text-decoder keys ("model.layers.<i>...", "model.embed_tokens.weight",
        # "model.norm.weight", "lm_head.weight") -> (shard_filename, raw_safetensors_key).
        self.key_to_location: Dict[str, Tuple[str, str]] = {}
        for raw_key, shard_name in raw_wm.items():
            if any(
                skip in raw_key
                for skip in ("visual.", "vision_tower", "multi_modal", "mtp.")
            ):
                continue
            norm_key: Optional[str] = None
            if ".layers." in raw_key:
                idx = raw_key.index(".layers.")
                norm_key = "model" + raw_key[idx:]
            elif raw_key.endswith("embed_tokens.weight"):
                norm_key = "model.embed_tokens.weight"
            elif raw_key.endswith("norm.weight") and "layers." not in raw_key:
                norm_key = "model.norm.weight"
            elif raw_key == "lm_head.weight" or raw_key.endswith(".lm_head.weight"):
                norm_key = "lm_head.weight"
            if norm_key is not None:
                self.key_to_location[norm_key] = (shard_name, raw_key)

        self._handles: Dict[str, Any] = {}

    def close(self) -> None:
        self._handles.clear()

    def __enter__(self) -> "QwenMoESafetensorsIndex":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _get_handle(self, shard_name: str):
        handle = self._handles.get(shard_name)
        if handle is None:
            shard_path = self.root / shard_name
            handle = safe_open(str(shard_path), framework="pt", device="cpu")
            self._handles[shard_name] = handle
        return handle

    def has_key(self, norm_key: str) -> bool:
        return norm_key in self.key_to_location

    def get_tensor(self, *candidate_norm_keys: str) -> torch.Tensor:
        for key in candidate_norm_keys:
            loc = self.key_to_location.get(key)
            if loc is not None:
                shard_name, raw_key = loc
                return self._get_handle(shard_name).get_tensor(raw_key)
        raise KeyError(f"None of candidate HF keys found: {candidate_norm_keys}")

    def get_leading_slice(self, norm_key: str, start: int, end: int) -> torch.Tensor:
        loc = self.key_to_location.get(norm_key)
        if loc is None:
            raise KeyError(f"HF key not found: {norm_key}")
        shard_name, raw_key = loc
        sl = self._get_handle(shard_name).get_slice(raw_key)
        return sl[start:end]


def _copy_checked(
    target: nn.Parameter,
    source: torch.Tensor,
    *,
    param_name: str,
    add_one_norm: bool = False,
) -> None:
    if tuple(source.shape) != tuple(target.shape):
        raise RuntimeError(
            f"Qwen MoE HF load shape mismatch for '{param_name}': "
            f"source={tuple(source.shape)} vs target={tuple(target.shape)}"
        )
    if add_one_norm:
        src_cast = (source.float() + 1.0).to(dtype=target.dtype)
    else:
        src_cast = source.to(dtype=target.dtype)
    if not torch.isfinite(src_cast).all():
        raise RuntimeError(f"Non-finite values encountered while loading '{param_name}'")
    target.data.copy_(src_cast.to(device=target.device))


def load_qwen_moe_hf_weights_into_part(
    model_part: nn.Module,
    reader: QwenMoESafetensorsIndex,
) -> Dict[str, Any]:
    """
    Stream converted HuggingFace Qwen3 / Qwen3.5 MoE weights directly into one ``OLMoDDPModel``
    (or unsharded ``Transformer``) part, respecting EP expert slicing and PP layer subsets.
    """
    wrapped = getattr(model_part, "module", None)
    model = wrapped if isinstance(wrapped, nn.Module) else model_part

    tc = reader.text_config
    is_q35 = reader.is_qwen3_5
    n_layers_total = int(tc["num_hidden_layers"])
    n_experts_total = int(
        tc.get("num_experts")
        or tc.get("num_local_experts")
        or tc.get("num_routed_experts")
        or tc["n_routed_experts"]
    )
    moe_hidden = int(tc["moe_intermediate_size"])
    n_heads = int(tc["num_attention_heads"])
    head_dim = int(tc.get("head_dim", int(tc["hidden_size"]) // n_heads))
    attn_output_gate = bool(tc.get("attn_output_gate", True)) if is_q35 else False
    layer_types: Sequence[str] = tuple(
        tc.get("layer_types") or ("full_attention",) * n_layers_total
    )

    key_dim = (
        int(tc["linear_num_key_heads"]) * int(tc["linear_key_head_dim"]) if is_q35 else 0
    )
    value_dim = (
        int(tc["linear_num_value_heads"]) * int(tc["linear_value_head_dim"]) if is_q35 else 0
    )

    params: Dict[str, nn.Parameter] = dict(model.named_parameters(remove_duplicate=False))
    loaded_keys: set[str] = set()
    loaded_tensors = 0
    loaded_numel = 0

    def assign(name: str, tensor: torch.Tensor, *, add_one_norm: bool = False) -> None:
        nonlocal loaded_tensors, loaded_numel
        if name not in params:
            raise KeyError(f"Converted parameter '{name}' does not exist in target OLMo-core model")
        _copy_checked(params[name], tensor, param_name=name, add_one_norm=add_one_norm)
        loaded_keys.add(name)
        loaded_tensors += 1
        loaded_numel += params[name].numel()

    with torch.no_grad():
        # 1. Top-level embeddings & LM head (present on single-stage or respective PP stages)
        if "embeddings.weight" in params and getattr(model, "embeddings", None) is not None:
            emb = reader.get_tensor("model.embed_tokens.weight")
            assign("embeddings.weight", emb)

        if "lm_head.norm.weight" in params and getattr(model, "lm_head", None) is not None:
            norm_w = reader.get_tensor("model.norm.weight")
            assign("lm_head.norm.weight", norm_w, add_one_norm=is_q35)

        if "lm_head.w_out.weight" in params and getattr(model, "lm_head", None) is not None:
            tie = bool(
                tc.get("tie_word_embeddings", reader.raw_config.get("tie_word_embeddings", False))
            )
            if reader.has_key("lm_head.weight"):
                lm_w = reader.get_tensor("lm_head.weight")
            elif tie:
                lm_w = reader.get_tensor("model.embed_tokens.weight")
            else:
                raise KeyError("lm_head.weight missing from HF checkpoint and tie_word_embeddings is False")
            # Avoid double-copying if tied in target model
            if "embeddings.weight" in loaded_keys and params["lm_head.w_out.weight"] is params["embeddings.weight"]:
                loaded_keys.add("lm_head.w_out.weight")
            else:
                assign("lm_head.w_out.weight", lm_w)

        # 2. Transformer blocks present on this model part
        blocks_module = getattr(model, "blocks", {})
        for block_key, block in blocks_module.items():
            layer_idx = int(block_key)
            if not getattr(block, "use_pre_norm", False) or getattr(block, "use_peri_norm", False):
                raise RuntimeError(
                    f"Block {layer_idx} must have use_pre_norm=True and use_peri_norm=False "
                    f"for Qwen MoE HF weight loading."
                )
            hf_p = f"model.layers.{layer_idx}."
            oc_p = f"blocks.{layer_idx}."
            ltype = layer_types[layer_idx]

            # Pre-attention & pre-MLP RMSNorms
            assign(
                f"{oc_p}attention_norm.weight",
                reader.get_tensor(f"{hf_p}input_layernorm.weight"),
                add_one_norm=is_q35,
            )
            assign(
                f"{oc_p}feed_forward_norm.weight",
                reader.get_tensor(f"{hf_p}post_attention_layernorm.weight"),
                add_one_norm=is_q35,
            )

            # Sequence mixer: GatedDeltaNet vs Full Attention
            if ltype == "linear_attention":
                in_qkv = reader.get_tensor(f"{hf_p}linear_attn.in_proj_qkv.weight")
                if in_qkv.shape[0] != 2 * key_dim + value_dim:
                    raise RuntimeError(
                        f"Layer {layer_idx} linear_attn.in_proj_qkv rows={in_qkv.shape[0]} "
                        f"!= 2*key_dim+value_dim={2 * key_dim + value_dim}"
                    )
                assign(f"{oc_p}attention.w_q.weight", in_qkv[:key_dim].contiguous())
                assign(f"{oc_p}attention.w_k.weight", in_qkv[key_dim : 2 * key_dim].contiguous())
                assign(
                    f"{oc_p}attention.w_v.weight",
                    in_qkv[2 * key_dim : 2 * key_dim + value_dim].contiguous(),
                )
                del in_qkv

                assign(
                    f"{oc_p}attention.w_g.weight",
                    reader.get_tensor(f"{hf_p}linear_attn.in_proj_z.weight"),
                )
                assign(
                    f"{oc_p}attention.w_a.weight",
                    reader.get_tensor(f"{hf_p}linear_attn.in_proj_a.weight"),
                )
                assign(
                    f"{oc_p}attention.w_b.weight",
                    reader.get_tensor(f"{hf_p}linear_attn.in_proj_b.weight"),
                )
                assign(
                    f"{oc_p}attention.w_out.weight",
                    reader.get_tensor(
                        f"{hf_p}linear_attn.out_proj.weight",
                        f"{hf_p}linear_attn.o_proj.weight",
                    ),
                )

                conv_w = reader.get_tensor(f"{hf_p}linear_attn.conv1d.weight")
                for cname, cslice in (
                    ("q_conv1d", conv_w[:key_dim]),
                    ("k_conv1d", conv_w[key_dim : 2 * key_dim]),
                    ("v_conv1d", conv_w[2 * key_dim : 2 * key_dim + value_dim]),
                ):
                    t_key = f"{oc_p}attention.{cname}.weight"
                    if params[t_key].ndim == 2 and cslice.ndim == 3:
                        cslice = cslice.squeeze(1)
                    elif params[t_key].ndim == 3 and cslice.ndim == 2:
                        cslice = cslice.unsqueeze(1)
                    assign(t_key, cslice.contiguous())
                del conv_w

                # FusedRMSNormGated uses direct weight multiplication (NOT 1 + weight)
                assign(
                    f"{oc_p}attention.o_norm.weight",
                    reader.get_tensor(
                        f"{hf_p}linear_attn.norm.weight",
                        f"{hf_p}linear_attn.o_norm.weight",
                    ),
                    add_one_norm=False,
                )
                assign(f"{oc_p}attention.A_log", reader.get_tensor(f"{hf_p}linear_attn.A_log"))
                assign(f"{oc_p}attention.dt_bias", reader.get_tensor(f"{hf_p}linear_attn.dt_bias"))

            elif ltype == "full_attention":
                q_proj = reader.get_tensor(f"{hf_p}self_attn.q_proj.weight")
                if attn_output_gate:
                    w_q, w_g = _split_interleaved_q_gate(q_proj, n_heads=n_heads, head_dim=head_dim)
                    assign(f"{oc_p}attention.w_g.weight", w_g)
                else:
                    w_q = q_proj
                w_k = reader.get_tensor(f"{hf_p}self_attn.k_proj.weight")
                w_v = reader.get_tensor(f"{hf_p}self_attn.v_proj.weight")

                if f"{oc_p}attention.w_qkv.weight" in params:
                    assign(
                        f"{oc_p}attention.w_qkv.weight",
                        torch.cat([w_q, w_k, w_v], dim=0).contiguous(),
                    )
                else:
                    assign(f"{oc_p}attention.w_q.weight", w_q)
                    assign(f"{oc_p}attention.w_k.weight", w_k)
                    assign(f"{oc_p}attention.w_v.weight", w_v)
                del q_proj, w_q, w_k, w_v

                assign(
                    f"{oc_p}attention.w_out.weight",
                    reader.get_tensor(f"{hf_p}self_attn.o_proj.weight"),
                )
                if f"{oc_p}attention.q_norm.weight" in params:
                    assign(
                        f"{oc_p}attention.q_norm.weight",
                        reader.get_tensor(f"{hf_p}self_attn.q_norm.weight"),
                        add_one_norm=is_q35,
                    )
                if f"{oc_p}attention.k_norm.weight" in params:
                    assign(
                        f"{oc_p}attention.k_norm.weight",
                        reader.get_tensor(f"{hf_p}self_attn.k_norm.weight"),
                        add_one_norm=is_q35,
                    )
            else:
                raise ValueError(f"Unsupported Qwen MoE layer_type={ltype!r} at layer {layer_idx}")

            # Routed experts + router
            if getattr(block, "routed_experts", None) is not None:
                routed_mod = block.routed_experts
                router_w = reader.get_tensor(
                    f"{hf_p}mlp.gate.weight", f"{hf_p}mlp.router.gate.weight"
                )
                assign(f"{oc_p}routed_experts_router.weight", router_w.reshape(-1).contiguous())

                if getattr(routed_mod, "_ep_sharded", False):
                    local_e = int(routed_mod.num_local_experts)
                    ep_start = int(routed_mod.ep_rank) * local_e
                    ep_end = ep_start + local_e
                else:
                    ep_start = 0
                    ep_end = n_experts_total

                fused_gu_key = f"{hf_p}mlp.experts.gate_up_proj"
                fused_gu_w_key = f"{hf_p}mlp.experts.gate_up_proj.weight"
                if reader.has_key(fused_gu_key) or reader.has_key(fused_gu_w_key):
                    gu_key = fused_gu_key if reader.has_key(fused_gu_key) else fused_gu_w_key
                    dn_key = (
                        f"{hf_p}mlp.experts.down_proj"
                        if reader.has_key(f"{hf_p}mlp.experts.down_proj")
                        else f"{hf_p}mlp.experts.down_proj.weight"
                    )
                    # HF gate_up_proj is (E, 2*H, D) with [gate, up]; OLMo-core w_up_gate is [up, gate].
                    gate_up = reader.get_leading_slice(gu_key, ep_start, ep_end)
                    w_gate = gate_up[:, :moe_hidden, :]
                    w_up = gate_up[:, moe_hidden:, :]
                    w_up_gate = torch.cat([w_up, w_gate], dim=1).contiguous()
                    assign(f"{oc_p}routed_experts.w_up_gate", w_up_gate)
                    del gate_up, w_gate, w_up, w_up_gate

                    # HF down_proj is (E, D, H); OLMo-core w_down is (E, H, D).
                    down = reader.get_leading_slice(dn_key, ep_start, ep_end)
                    w_down = down.transpose(1, 2).contiguous()
                    assign(f"{oc_p}routed_experts.w_down", w_down)
                    del down, w_down
                else:
                    # Unfused per-expert 2D weights (e.g. Qwen3-30B-A3B)
                    up_list = [
                        reader.get_tensor(f"{hf_p}mlp.experts.{e}.up_proj.weight")
                        for e in range(ep_start, ep_end)
                    ]
                    gate_list = [
                        reader.get_tensor(f"{hf_p}mlp.experts.{e}.gate_proj.weight")
                        for e in range(ep_start, ep_end)
                    ]
                    down_list = [
                        reader.get_tensor(f"{hf_p}mlp.experts.{e}.down_proj.weight").T
                        for e in range(ep_start, ep_end)
                    ]
                    w_up_gate = torch.cat(
                        [torch.stack(up_list, dim=0), torch.stack(gate_list, dim=0)], dim=1
                    ).contiguous()
                    assign(f"{oc_p}routed_experts.w_up_gate", w_up_gate)
                    w_down = torch.stack(down_list, dim=0).contiguous()
                    assign(f"{oc_p}routed_experts.w_down", w_down)
                    del up_list, gate_list, down_list, w_up_gate, w_down

            # Shared experts + optional shared expert sigmoid gate
            if getattr(block, "shared_experts", None) is not None:
                sh_up = reader.get_tensor(f"{hf_p}mlp.shared_expert.up_proj.weight")
                sh_gate = reader.get_tensor(f"{hf_p}mlp.shared_expert.gate_proj.weight")
                sh_down = reader.get_tensor(f"{hf_p}mlp.shared_expert.down_proj.weight")
                # OLMo-core SharedExperts.w_up_gate is (D, 2*H_s) with [up.T, gate.T]
                assign(
                    f"{oc_p}shared_experts.w_up_gate",
                    torch.cat([sh_up.T, sh_gate.T], dim=1).contiguous(),
                )
                # OLMo-core SharedExperts.w_down is (1, H_s, D)
                assign(
                    f"{oc_p}shared_experts.w_down",
                    sh_down.T.unsqueeze(0).contiguous(),
                )
                del sh_up, sh_gate, sh_down

                if getattr(block, "shared_experts_router", None) is not None:
                    sh_router_w = reader.get_tensor(f"{hf_p}mlp.shared_expert_gate.weight")
                    assign(
                        f"{oc_p}shared_experts_router.weight",
                        sh_router_w.reshape(-1).contiguous(),
                    )

    missing = sorted(set(params.keys()) - loaded_keys)
    if missing:
        raise RuntimeError(
            f"Qwen MoE HF weight loader left {len(missing)} parameters uninitialized: {missing[:20]}"
        )

    return {
        "loaded_tensors": loaded_tensors,
        "loaded_numel": loaded_numel,
        "is_qwen3_5": is_q35,
        "model_type": reader.model_type,
    }


def load_qwen_moe_hf_weights(
    model_parts: Sequence[nn.Module],
    hf_checkpoint_dir: str | Path,
) -> Dict[str, Any]:
    """Load converted HuggingFace Qwen MoE weights across all local ``OLMoDDPModel`` parts."""
    t0 = time.perf_counter()
    total_tensors = 0
    total_numel = 0
    with QwenMoESafetensorsIndex(hf_checkpoint_dir) as reader:
        is_q35 = reader.is_qwen3_5
        mtype = reader.model_type
        for part in model_parts:
            stats = load_qwen_moe_hf_weights_into_part(part, reader)
            total_tensors += int(stats["loaded_tensors"])
            total_numel += int(stats["loaded_numel"])
            if hasattr(part, "refresh_rowwise_fp8_cache"):
                part.refresh_rowwise_fp8_cache()

    elapsed = time.perf_counter() - t0
    if not is_distributed() or get_rank() == 0:
        log.info(
            "Loaded HuggingFace Qwen MoE checkpoint from '%s' (model_type=%s, qwen3_5=%s): "
            "%d tensors, %.3fB rank-local params in %.2fs",
            str(hf_checkpoint_dir),
            mtype,
            is_q35,
            total_tensors,
            total_numel / 1e9,
            elapsed,
        )
    return {
        "hf_checkpoint_dir": str(hf_checkpoint_dir),
        "model_type": mtype,
        "is_qwen3_5": is_q35,
        "rank_loaded_tensors": total_tensors,
        "rank_loaded_numel": total_numel,
        "elapsed_s": round(elapsed, 3),
    }


def summarize_router_assignments(model_parts: Sequence[nn.Module]) -> Dict[str, Any]:
    """Inspect ``MoERouterV2.batch_size_per_expert`` across local blocks to verify non-degenerate routing."""
    active_fracs: List[float] = []
    imbalances: List[float] = []
    top1_shares: List[float] = []
    for part in model_parts:
        wrapped = getattr(part, "module", None)
        model = wrapped if isinstance(wrapped, nn.Module) else part
        for _, block in getattr(model, "blocks", {}).items():
            router = getattr(block, "routed_experts_router", None)
            if router is None:
                continue
            counts = router.batch_size_per_expert.detach().float()
            total = float(counts.sum().item())
            if total <= 0:
                continue
            n_exp = counts.numel()
            active = int((counts > 0).sum().item())
            mean_c = total / n_exp
            max_c = float(counts.max().item())
            active_fracs.append(active / n_exp)
            imbalances.append(max_c / max(mean_c, 1e-9))
            top1_shares.append(max_c / total)

    if not active_fracs:
        return {"num_routed_layers": 0}
    return {
        "num_routed_layers": len(active_fracs),
        "mean_active_expert_frac": round(sum(active_fracs) / len(active_fracs), 4),
        "min_active_expert_frac": round(min(active_fracs), 4),
        "mean_load_imbalance": round(sum(imbalances) / len(imbalances), 3),
        "max_load_imbalance": round(max(imbalances), 3),
        "mean_top1_expert_share": round(sum(top1_shares) / len(top1_shares), 4),
    }


class HFInitializedOLMoDDPTrainModule(OLMoDDPTrainModule):
    """
    ``OLMoDDPTrainModule`` subclass that streams HuggingFace safetensors weights into EP/PP-sharded
    ``OLMoDDPModel`` parts inside ``init_model_weights`` (before DDP wrapping and FP32 master-weight
    snapshot in ``OLMoDDPOptimizer``).
    """

    def __init__(self, *, hf_checkpoint_path: Optional[str] = None, **kwargs: Any):
        self._hf_checkpoint_path = hf_checkpoint_path
        self.hf_load_summary: Optional[Dict[str, Any]] = None
        super().__init__(**kwargs)

    def init_model_weights(
        self,
        model_parts: List[OLMoDDPModel],
        max_sequence_length: int,
        rank_microbatch_size: int,
    ) -> None:
        super().init_model_weights(
            model_parts=model_parts,
            max_sequence_length=max_sequence_length,
            rank_microbatch_size=rank_microbatch_size,
        )
        if self._hf_checkpoint_path:
            self.hf_load_summary = load_qwen_moe_hf_weights(model_parts, self._hf_checkpoint_path)


@dataclass
class HFInitializedOLMoDDPTrainModuleConfig(OLMoDDPTrainModuleConfig):
    """Config builder for :class:`HFInitializedOLMoDDPTrainModule`."""

    hf_checkpoint_path: Optional[str] = None

    def build(
        self,
        model: nn.Module,
        device: Optional[torch.device] = None,
        eval_only: bool = False,
    ) -> OLMoDDPTrainModule:
        if not isinstance(model, OLMoDDPModel):
            raise TypeError(f"Expected OLMoDDPModel, got {type(model)}")
        if not self.hf_checkpoint_path:
            return super().build(model, device=device, eval_only=eval_only)
        from dataclasses import replace
        from functools import partial
        from unittest.mock import patch
        import olmo_core.train.train_module.transformer.ddp_train_module as ddp_mod

        base_cfg = replace(self, hf_checkpoint_path=None)
        with patch.object(
            ddp_mod,
            "OLMoDDPTrainModule",
            partial(HFInitializedOLMoDDPTrainModule, hf_checkpoint_path=self.hf_checkpoint_path),
        ):
            return OLMoDDPTrainModuleConfig.build(
                base_cfg, model, device=device, eval_only=eval_only
            )
