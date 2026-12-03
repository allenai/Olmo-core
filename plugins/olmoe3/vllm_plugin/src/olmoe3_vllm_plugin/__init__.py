"""vLLM registration hook for OLMoE3."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def register() -> None:
    """Register the HF config and lazy vLLM executor."""
    # Not a declared dependency: the package isn't on PyPI, and eval jobs install each
    # plugin separately from this repo at the evaluated ref.
    try:
        import olmoe3_transformers_plugin
    except ModuleNotFoundError as exc:
        if exc.name != "olmoe3_transformers_plugin":
            raise
        raise ImportError(
            "olmoe3-vllm-plugin requires olmoe3-transformers-plugin. Install it from the same "
            "OLMo-core ref: #subdirectory=plugins/olmoe3/transformers_plugin"
        ) from exc

    olmoe3_transformers_plugin.register()

    from vllm import ModelRegistry

    architecture = "Olmo3MoeForCausalLM"
    ModelRegistry.register_model(
        architecture,
        "olmoe3_vllm_plugin.model:Olmo3MoeForCausalLM",
    )
    logger.warning("Registered %s with the OLMoE3 vLLM plugin", architecture)


__all__ = ["register"]
