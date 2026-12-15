"""
Native multimodal **Qwen4-MoE** (``model_type: qwen4_moe``, e.g. ``Qwen/Qwen4-35B-A3B``).

The vision tower and M-RoPE are Qwen3.5-MoE's (:mod:`olmo_core.nn.vision.qwen3_5_vl`); the LM is
the MoE-v2 model with :class:`~olmo_core.nn.moe.v2.qwen4.Qwen4TransformerBlock` blocks, whose
residual stream is ``hc_count`` copies wide. :class:`Qwen4VL` repeats the (image-merged) token
embeddings into that stream, runs the blocks, mixes the copies back with the final
:class:`~olmo_core.nn.moe.v2.qwen4.Qwen4HyperConnection` and applies the (norm-free) LM head.
"""

import json
import os
from typing import Any, Dict, Iterator, Optional, Tuple, TypeVar

import torch

from olmo_core.config import DType
from olmo_core.nn.attention import AttentionBackendName
from olmo_core.nn.ddp.model import OLMoDDPModel
from olmo_core.nn.moe.v2.qwen4 import Qwen4HyperConnection
from olmo_core.nn.rope import build_mrope_sin_cos
from olmo_core.nn.vision.qwen3_5_vl import (
    Qwen3_5VisionConfig,
    Qwen3_5VisionModel,
    Qwen3_5VL,
    _load_vision_from_hf,
)

__all__ = ["Qwen4VL", "load_qwen4_vl_from_hf"]

M = TypeVar("M", bound=torch.nn.Module)


class Qwen4VL(Qwen3_5VL):
    """Native multimodal Qwen4-MoE: Qwen3.5 vision tower + hyper-connection MoE-v2 LM."""

    def __init__(
        self,
        vision: Qwen3_5VisionModel,
        lm: OLMoDDPModel,
        hc_mixer: Qwen4HyperConnection,
        **kwargs: Any,
    ) -> None:
        super().__init__(vision, lm, **kwargs)  # type: ignore[arg-type]
        self.hc_mixer = hc_mixer

    def _run_lm(
        self,
        input_ids: torch.Tensor,
        h: torch.Tensor,
        position_ids: torch.Tensor,
        logits_to_keep: int,
        rope_rows: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pos_sin, pos_cos = build_mrope_sin_cos(
            position_ids,
            head_dim=self.head_dim,
            partial_rotary_factor=self.partial_rotary_factor,
            theta=self.rope_theta,
            mrope_section=self.mrope_section,
            device=h.device,
            dtype=h.dtype,
        )
        lm = self.lm
        assert isinstance(lm, OLMoDDPModel)
        _, _, block_kwargs, per_block_kwargs, lm_head_kwargs = lm._prepare_inputs(
            input_ids, None, logits_to_keep=logits_to_keep
        )
        block_kwargs.update(pos_sin=pos_sin, pos_cos=pos_cos, qwen4_input_ids=input_ids)
        if rope_rows is not None:
            block_kwargs["position_ids"] = rope_rows
        h = h.repeat(1, 1, self.hc_mixer.hc_count)
        h = lm._forward_blocks(h, block_kwargs, per_block_kwargs)
        return lm.lm_head(self.hc_mixer(h), **lm_head_kwargs)


def _hf_file(model_id: str, filename: str) -> str:
    """``filename`` from a local checkpoint directory or the HF hub."""
    if os.path.isdir(model_id):
        return os.path.join(model_id, filename)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(model_id, filename)


def _read_hf_json(model_id: str, filename: str) -> Dict[str, Any]:
    with open(_hf_file(model_id, filename)) as f:
        return json.load(f)


def _iter_hf_safetensors(model_id: str) -> Iterator[Tuple[str, torch.Tensor]]:
    from safetensors import safe_open

    try:
        shards = sorted(
            set(_read_hf_json(model_id, "model.safetensors.index.json")["weight_map"].values())
        )
    except FileNotFoundError:
        shards = ["model.safetensors"]
    for shard in shards:
        with safe_open(_hf_file(model_id, shard), framework="pt") as f:
            for key in f.keys():
                if key.startswith("mtp."):
                    continue
                yield key, f.get_tensor(key)


def _materialize(module: M, device: str) -> M:
    """
    Allocate a ``meta``-built module's parameters on ``device`` (uninitialized), keeping the
    buffers that were computed at construction time (e.g. the n-gram hash tables' multipliers).
    """
    kept = {name: buf for name, buf in module.named_buffers() if not buf.is_meta}
    module.to_empty(device=device)
    for name, buf in kept.items():
        owner, _, attr = name.rpartition(".")
        module.get_submodule(owner)._buffers[attr] = buf.to(device)
    return module


def load_qwen4_vl_from_hf(
    model_id: str = "Qwen/Qwen4-35B-A3B",
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    hf_state: Optional[Dict[str, torch.Tensor]] = None,
    load_processor: bool = True,
) -> Tuple["Qwen4VL", Any]:
    """
    Load a HF Qwen4-MoE VL checkpoint into :class:`Qwen4VL`.

    Weights are read straight from the checkpoint's safetensors shards (``mtp.*`` skipped), so no
    ``transformers`` model class is needed; the processor is the checkpoint's remote-code
    ``Qwen4VLProcessor`` (needs ``trust_remote_code`` and ``tiktoken``). The model is built on
    ``device`` in ``dtype`` and the weights are copied in, so host memory holds one copy of the
    checkpoint (about 114 GB for ``Qwen4-35B-A3B``, including the ~43 GB PLE n-gram table).

    :param model_id: A HF hub id or a local checkpoint directory.
    :param hf_state: An already-loaded checkpoint state dict to convert instead of reading the
        shards.
    :param load_processor: Also load the HF processor (``None`` is returned otherwise).

    :returns: ``(model, processor)``.
    """
    from olmo_core.nn.hf.convert import convert_qwen4_moe_state_from_hf
    from olmo_core.nn.moe.v2.qwen4 import build_qwen4_moe_config_from_hf_config

    config = _read_hf_json(model_id, "config.json")
    if config.get("model_type") != "qwen4_moe":
        raise ValueError(f"{model_id} is not a qwen4_moe checkpoint ({config.get('model_type')})")
    text = config["text_config"]
    if hf_state is None:
        hf_state = dict(_iter_hf_safetensors(model_id))

    lm_cfg, opts = build_qwen4_moe_config_from_hf_config(
        text,
        attention_backend=AttentionBackendName.torch,
        dtype=DType.bfloat16 if dtype == torch.bfloat16 else DType.float32,
        router_aux_loss_weight=None,
    )
    lm_state, mixer_state = convert_qwen4_moe_state_from_hf(text, hf_state)
    # Built on ``meta`` and filled from the checkpoint: random init on the GPU would JIT
    # ``erfinv`` through NVRTC, which fails on GPUs newer than the torch build's CUDA.
    lm = _materialize(lm_cfg.build(init_device="meta"), device)
    lm.load_state_dict(lm_state, strict=True)
    del lm_state
    hc_mixer = Qwen4HyperConnection(
        text["hidden_size"],
        hc_count=opts.hc_count,
        hc_lowrank=opts.hc_lowrank,
        eps=opts.rms_norm_eps,
        inject=False,
        dtype=dtype,
        init_device="meta",
    )
    hc_mixer = _materialize(hc_mixer, device)
    hc_mixer.load_state_dict(mixer_state, strict=True)

    vis_cfg = Qwen3_5VisionConfig.from_hf(config["vision_config"])
    vision = Qwen3_5VisionModel(vis_cfg, init_device="cpu")
    _load_vision_from_hf(vision, hf_state)
    del hf_state

    rp = text.get("rope_parameters") or {}
    model = Qwen4VL(
        vision,
        lm,  # type: ignore[arg-type]
        hc_mixer,
        image_token_id=config["image_token_id"],
        vision_start_token_id=config["vision_start_token_id"],
        spatial_merge_size=vis_cfg.spatial_merge_size,
        head_dim=text["head_dim"],
        partial_rotary_factor=float(
            text.get("partial_rotary_factor") or rp.get("partial_rotary_factor") or 0.25
        ),
        rope_theta=rp.get("rope_theta", text.get("rope_theta", 10_000_000)),
        mrope_section=rp.get("mrope_section", [11, 11, 10]),
    )
    model = model.to(device=device, dtype=dtype).eval()
    processor = None
    if load_processor:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    return model, processor
