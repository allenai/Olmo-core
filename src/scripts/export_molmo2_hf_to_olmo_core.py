"""
Export a released Hugging Face Molmo2 checkpoint (``allenai/Molmo2-4B``, ``-8B``, ``-O-7B``)
to a consolidated OLMo-core :class:`~olmo_core.nn.vision.MultimodalLM` checkpoint.

The output directory has the layout that
:class:`~olmo_core.train.callbacks.UnshardedExportCallback` writes, which olmo-eval's
``olmo_core_vlm`` provider reads:

* ``model.safetensors``: the full ``MultimodalLM.state_dict()`` (``lm.*``, ``vision.*``,
  ``connector.*``).
* ``olmo_core_config.json``: ``{"model": <MultimodalLMConfig>, "model_id": <HF repo>,
  "dataset": {"max_crops": ...}}``. ``model_id`` tells the provider which tokenizer to load
  (the HF repo's own, so its image-token IDs match the checkpoint's) and ``max_crops`` comes
  from the repo's ``preprocessor_config.json``.
* The HF tokenizer and chat-template files, so the directory is self-contained.

The weights are read straight from the repo's safetensors shards; the HF modeling code is
never imported, only its config class.

Usage::

    python src/scripts/export_molmo2_hf_to_olmo_core.py allenai/Molmo2-O-7B \\
        /path/to/molmo2-o-7b-olmo-core
"""

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Dict

import torch

from olmo_core.nn.vision import MultimodalLM
from olmo_core.nn.vision.molmo2_loader import (
    ensure_default_rope_registered,
    molmo2_config_from_hf_config,
    molmo2_hf_state_dict_to_multimodal_lm,
    retie_word_embeddings,
)
from olmo_core.utils import prepare_cli_environment

log = logging.getLogger(__name__)

#: Tokenizer and chat-format files copied next to the weights when the repo has them.
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "generation_config.json",
    "preprocessor_config.json",
)


def load_hf_state_dict(snapshot_dir: Path) -> Dict[str, torch.Tensor]:
    """
    Read every safetensors shard of an HF snapshot into one state dict.

    :param snapshot_dir: The local snapshot directory.

    :returns: The HF state dict, keyed as in ``model.safetensors.index.json``.
    """
    from safetensors.torch import load_file

    state_dict: Dict[str, torch.Tensor] = {}
    for shard in sorted(snapshot_dir.glob("*.safetensors")):
        state_dict.update(load_file(str(shard)))
    if not state_dict:
        raise FileNotFoundError(f"No safetensors shards in {snapshot_dir}")
    return state_dict


def export(model_id: str, output_dir: Path, revision: str = "main") -> None:
    """
    Convert ``model_id`` and write the OLMo-core export to ``output_dir``.

    :param model_id: The HF repo ID (or a local snapshot directory).
    :param output_dir: Where to write the export. Created if missing.
    :param revision: The HF revision to download.
    """
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file
    from transformers import AutoConfig

    ensure_default_rope_registered()
    snapshot_dir = Path(
        model_id if Path(model_id).is_dir() else snapshot_download(model_id, revision=revision)
    )
    hf_config = AutoConfig.from_pretrained(str(snapshot_dir), trust_remote_code=True)
    cfg = molmo2_config_from_hf_config(hf_config)

    log.info("Converting %s weights", model_id)
    converted = molmo2_hf_state_dict_to_multimodal_lm(load_hf_state_dict(snapshot_dir), cfg)
    model = MultimodalLM(cfg, init_device="meta")
    model.to_empty(device=torch.device("cpu"))
    missing, unexpected = model.load_state_dict(converted, strict=False)
    del converted
    retie_word_embeddings(model)
    param_keys = {name for name, _ in model.named_parameters()}
    if set(missing) & param_keys or set(unexpected):
        raise RuntimeError(
            f"Converted state dict does not fit the model: missing parameters "
            f"{sorted(set(missing) & param_keys)[:5]}, unexpected keys {sorted(unexpected)[:5]}"
        )

    max_crops = None
    preprocessor_config = snapshot_dir / "preprocessor_config.json"
    if preprocessor_config.is_file():
        max_crops = json.loads(preprocessor_config.read_text()).get("max_crops")

    output_dir.mkdir(parents=True, exist_ok=True)
    # safetensors refuses tensors that share storage (the tied head of Molmo2-4B).
    state_dict = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    save_file(state_dict, str(output_dir / "model.safetensors"))
    config = {
        "model": cfg.as_config_dict(),
        "model_id": model_id,
        "dataset": {"max_crops": max_crops} if max_crops else {},
    }
    (output_dir / "olmo_core_config.json").write_text(json.dumps(config, indent=2))
    for name in TOKENIZER_FILES:
        if (snapshot_dir / name).is_file():
            shutil.copyfile(snapshot_dir / name, output_dir / name)
    log.info("Wrote %d tensors to %s", len(state_dict), output_dir)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_id", help="HF repo ID, e.g. allenai/Molmo2-O-7B")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--revision", default="main")
    args = parser.parse_args()
    prepare_cli_environment()
    export(args.model_id, args.output_dir, revision=args.revision)


if __name__ == "__main__":
    main()
