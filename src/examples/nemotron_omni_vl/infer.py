"""
Native **Nemotron-3 Nano Omni** image→text inference with OLMo-core.

Loads ``nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16`` into
:class:`~olmo_core.nn.vision.nemotron_omni_vl.NemotronOmniVL` (RADIO tower + projector + hybrid
Mamba2/MoE LM) and greedily decodes an answer. Preprocessing and the chat template are the
checkpoint's own HF processor (remote code). Reasoning is off by default here
(``enable_thinking=False`` renders ``<think></think>`` into the prompt); pass ``--think`` to let
the model reason first (its output then starts with the reasoning and ``</think>``).

Usage::

    python src/examples/nemotron_omni_vl/infer.py --image path/to/img.jpg \\
        --prompt "Describe this image in detail."
"""

import argparse

import torch
from PIL import Image

from olmo_core.nn.vision.nemotron_omni_vl import load_nemotron_omni_vl_from_hf

MODEL_ID = "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID, help="HF model id / path.")
    parser.add_argument("--image", required=True, help="Image path.")
    parser.add_argument("--prompt", default="Describe this image in detail.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--think", action="store_true", help="Enable reasoning mode.")
    args = parser.parse_args()

    model, processor = load_nemotron_omni_vl_from_hf(args.model, device="cuda")
    tok = processor.tokenizer
    image = Image.open(args.image).convert("RGB")
    chat = [
        {
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": args.prompt}],
        }
    ]
    inputs = processor.apply_chat_template(
        chat,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=args.think,
    )
    eos = (tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("</s>"))
    out = model.generate_batch([inputs], max_new_tokens=args.max_new_tokens, eos_token_ids=eos)
    print(tok.decode(out[0], skip_special_tokens=False))


if __name__ == "__main__":
    main()
