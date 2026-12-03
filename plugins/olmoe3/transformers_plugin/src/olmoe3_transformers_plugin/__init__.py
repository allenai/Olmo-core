"""Transformers registration for the OLMoE3 KDA + LatentMoE ladder."""

from __future__ import annotations

from typing import TYPE_CHECKING

MODEL_TYPE = "olmo3moe"
_REGISTERED = False


def _safe_register(register_fn, *args) -> None:
    try:
        register_fn(*args, exist_ok=True)
        return
    except TypeError:
        pass
    except ValueError as exc:
        if "already" in str(exc).lower() and "register" in str(exc).lower():
            return
        raise
    try:
        register_fn(*args)
    except ValueError as exc:
        if "already" not in str(exc).lower() or "register" not in str(exc).lower():
            raise


def register() -> None:
    """Register config, base model, and causal LM with Transformers Auto classes."""

    global _REGISTERED
    if _REGISTERED:
        return
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

    from olmo_core.nn.moe.v2.hf.configuration_olmo3moe import Olmo3MoeConfig
    from olmo_core.nn.moe.v2.hf.modeling_olmo3moe import (
        Olmo3MoeForCausalLM,
        Olmo3MoeModel,
    )

    _safe_register(AutoConfig.register, MODEL_TYPE, Olmo3MoeConfig)
    _safe_register(AutoModel.register, Olmo3MoeConfig, Olmo3MoeModel)
    _safe_register(AutoModelForCausalLM.register, Olmo3MoeConfig, Olmo3MoeForCausalLM)
    _REGISTERED = True


def set_current_device_per_layer(model) -> None:
    """Run each decoder layer with its own GPU as the current CUDA device.

    Under accelerate's ``device_map`` a layer's inputs move to its device, but the current
    device stays put. The Triton kernels (FLA linear attention, grouped experts) launch on the
    current device, so a layer on GPU 1 run while GPU 0 is current computes garbage without
    raising (a 2-GPU run failed parity by 3.6 nats before this hook, 2026-11-06).
    """
    import torch

    base = getattr(model, "model", model)
    for layer in getattr(base, "layers", ()):
        device = next(layer.parameters()).device
        if device.type == "cuda":
            layer.register_forward_pre_hook(
                lambda _module, _args, device=device: torch.cuda.set_device(device)
            )


def input_device(model):
    """Where token ids go: the input embedding's device (the first GPU under a device map)."""
    return model.get_input_embeddings().weight.device


if TYPE_CHECKING:
    from olmo_core.nn.moe.v2.hf.configuration_olmo3moe import Olmo3MoeConfig
    from olmo_core.nn.moe.v2.hf.modeling_olmo3moe import (
        Olmo3MoeForCausalLM,
        Olmo3MoeModel,
        Olmo3MoePreTrainedModel,
    )


def __getattr__(name: str):
    if name == "Olmo3MoeConfig":
        from olmo_core.nn.moe.v2.hf.configuration_olmo3moe import Olmo3MoeConfig

        return Olmo3MoeConfig
    if name in ("Olmo3MoeForCausalLM", "Olmo3MoeModel", "Olmo3MoePreTrainedModel"):
        from olmo_core.nn.moe.v2.hf import modeling_olmo3moe

        return getattr(modeling_olmo3moe, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MODEL_TYPE",
    "Olmo3MoeConfig",
    "Olmo3MoeForCausalLM",
    "Olmo3MoeModel",
    "Olmo3MoePreTrainedModel",
    "register",
]
