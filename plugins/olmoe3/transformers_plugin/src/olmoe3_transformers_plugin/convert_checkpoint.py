"""Convert an OLMoE3 KDA + EMo OLMo Core checkpoint to Hugging Face format."""

from __future__ import annotations

import copy
import logging
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import torch
import torch.distributed.checkpoint as dcp

from olmo_core.config import DType
from olmo_core.distributed.checkpoint.filesystem import RemoteFileSystemReader
from olmo_core.nn.hf import convert_checkpoint_to_hf, load_config
from olmo_core.nn.transformer import CompletedPConfig
from olmo_core.nn.transformer.config import (
    TransformerConfig,
    normalize_legacy_config_dict,
)
from olmo_core.utils import prepare_cli_environment

log = logging.getLogger(__name__)


def parse_args():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--checkpoint-input-path", required=True)
    parser.add_argument("-o", "--huggingface-output-dir", required=True)
    parser.add_argument("-s", "--max-sequence-length", type=int)
    parser.add_argument(
        "-t",
        "--tokenizer",
        required=True,
        help="Explicit tokenizer used to create the training data; never inferred.",
    )
    parser.add_argument("--tokenizer-revision", help="Immutable HF tokenizer revision.")
    parser.add_argument("--skip-validation", dest="validate", action="store_false")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--device", type=torch.device)
    parser.add_argument("--validation-device", type=torch.device)
    parser.add_argument("--dtype", type=DType, default=DType.bfloat16)
    return parser.parse_args()


def _use_fla_kda_kernels(value: Any) -> None:
    """Build KDA with FLA's kernels instead of kernel-fun's experimental ones.

    Kernel choice doesn't change the parameters. The exported HF model runs FLA, so this also
    makes validation compare like with like, and conversion doesn't need kernel-fun.
    """

    if isinstance(value, dict):
        if value.get("use_experimental_kernels"):
            log.info("Using FLA KDA kernels (not experimental kernels) for conversion")
            value["use_experimental_kernels"] = False
        for child in value.values():
            _use_fla_kda_kernels(child)
    elif isinstance(value, list):
        for child in value:
            _use_fla_kda_kernels(child)


def _use_torch_attention(value: Any) -> None:
    """Build full attention with the torch backend instead of the training one (e.g. FA4).

    The backend doesn't change the parameters, so conversion doesn't need FlashAttention
    installed. olmo-core only does this itself when validating.
    """

    if isinstance(value, dict):
        if str(value.get("_CLASS_", "")).endswith(".AttentionConfig") and value.get(
            "backend"
        ) not in (None, "torch"):
            log.info(f"Using torch attention (not {value['backend']}) for conversion")
            value["backend"] = "torch"
            if "use_flash" in value:
                value["use_flash"] = False
        for child in value.values():
            _use_torch_attention(child)
    elif isinstance(value, list):
        for child in value:
            _use_torch_attention(child)


def _resolve_main_param_key(name: str, checkpoint_keys: set[str]) -> str | None:
    """Match OLMoDDPTrainModule's resolution of a parameter's fp32 master copy."""

    for key in (f"module.{name}.main", f"{name}.main"):
        if key in checkpoint_keys:
            return key
    return None


def load_ddp_main_param_state_dict(
    checkpoint_input_path: str, model_config: dict[str, Any]
) -> dict[str, torch.Tensor] | None:
    """Rebuild the model state dict from an OLMoDDP optimizer-only checkpoint.

    OLMoDDP checkpoints store each parameter only as its optimizer's flattened fp32 master
    copy (``module.<param>.main``), with no ``model.*`` entries, which olmo-core's generic
    loader expects. Returns ``None`` for checkpoints that do carry model entries.
    """

    model_and_optim = Path(checkpoint_input_path) / "model_and_optim"
    # olmo-core's reader also handles metadata written by older torch versions.
    reader = RemoteFileSystemReader(str(model_and_optim))
    checkpoint_keys = set(reader.read_metadata().state_dict_metadata)
    if any(key.startswith("model.") for key in checkpoint_keys):
        return None
    if not any(key.endswith(".main") for key in checkpoint_keys):
        raise RuntimeError(f"{model_and_optim} has neither model.* nor .main entries")

    config = TransformerConfig.from_dict(copy.deepcopy(model_config))
    model = config.build(init_device="meta")
    model.to_empty(device=torch.device("cpu"))

    to_load: dict[str, torch.Tensor] = {}
    missing = []
    for name, param in model.named_parameters():
        key = _resolve_main_param_key(name, checkpoint_keys)
        if key is None:
            missing.append(name)
            continue
        # DCP loads in place, so the flattened view fills the parameter itself.
        to_load[key] = param.data.view(-1)
    if missing:
        raise RuntimeError(f"No .main master copy for parameters: {missing[:10]}")

    log.info(f"Loading {len(to_load)} fp32 master parameters from '{model_and_optim}'")
    dcp.load(to_load, storage_reader=reader)
    return {key: value.detach() for key, value in model.state_dict().items()}


def pop_completedp_residual_multiplier(model_config: dict[str, Any]) -> float:
    """Remove CompletedP from ``model_config`` and return its residual-branch multiplier.

    olmo-core applies the multiplier in the forward pass, not in the weights, and the HF model
    has no such multiplier. Returns 1.0 for a model trained without CompletedP.
    """

    completedp = model_config.pop("completedp", None)
    if completedp is None:
        return 1.0
    blocks = [model_config["block"], *(model_config.get("block_overrides") or {}).values()]
    if any(block.get("use_pre_norm", False) for block in blocks):
        raise NotImplementedError(
            "Folding the CompletedP residual multiplier needs every block's branch to end in a "
            "norm (use_pre_norm=False)"
        )
    return CompletedPConfig.from_dict(completedp).residual_multiplier(model_config["n_layers"])


def fold_residual_multiplier(
    state_dict: dict[str, torch.Tensor], n_layers: int, residual_multiplier: float
) -> None:
    """Fold the residual multiplier into each block's post-branch RMSNorm gains.

    ``x + c * (g * norm(branch)) == x + (c * g) * norm(branch)``, so the plain model with folded
    gains computes exactly what the CompletedP model did.
    """

    if residual_multiplier == 1.0:
        return
    for layer_i in range(n_layers):
        for norm in ("attention_norm", "feed_forward_norm"):
            key = f"blocks.{layer_i}.{norm}.weight"
            state_dict[key] = state_dict[key] * residual_multiplier


def main() -> None:
    args = parse_args()
    experiment_config = load_config(args.checkpoint_input_path)
    if experiment_config is None:
        raise RuntimeError("Experiment config not found; cannot convert checkpoint")
    model_config = experiment_config.get("model")
    tokenizer_config = experiment_config.get("dataset", {}).get("tokenizer")
    if model_config is None or tokenizer_config is None:
        raise RuntimeError("Checkpoint config must contain model and dataset.tokenizer")
    normalize_legacy_config_dict(model_config)
    _use_fla_kda_kernels(model_config)
    _use_torch_attention(model_config)
    residual_multiplier = pop_completedp_residual_multiplier(model_config)

    model_state_dict = load_ddp_main_param_state_dict(args.checkpoint_input_path, model_config)
    if residual_multiplier != 1.0:
        if model_state_dict is None:
            raise NotImplementedError(
                "Folding the CompletedP residual multiplier needs an OLMoDDP checkpoint "
                "(fp32 .main master copies)"
            )
        log.info(
            f"Folding CompletedP residual multiplier {residual_multiplier:.6g} into "
            "post-branch norm gains"
        )
        fold_residual_multiplier(model_state_dict, model_config["n_layers"], residual_multiplier)

    convert_checkpoint_to_hf(
        original_checkpoint_path=args.checkpoint_input_path,
        output_path=args.huggingface_output_dir,
        transformer_config_dict=model_config,
        tokenizer_config_dict=tokenizer_config,
        model_state_dict=model_state_dict,
        dtype=args.dtype,
        max_sequence_length=args.max_sequence_length,
        tokenizer_id=args.tokenizer,
        tokenizer_revision=args.tokenizer_revision,
        validate=args.validate,
        debug=args.debug,
        device=args.device,
        validation_device=args.validation_device or args.device,
    )


if __name__ == "__main__":
    prepare_cli_environment()
    main()
