"""
Parity tests for native **Mistral Small 4** (:mod:`olmo_core.nn.vision.mistral_small4_vl`).

1. A tiny random HF ``Mistral3ForConditionalGeneration`` with a ``mistral4`` LM (CPU, fp32):
   vision/projector features and logits match HF on a prompt with two differently sized images;
   greedy tokens match HF ``generate``; cached (absorbed-MLA) decoding == uncached; batched ==
   single-prompt.
2. The FP8 load path: a tiny checkpoint whose LM linears are stored as FP8 + per-tensor (and
   per-expert) ``*_scale_inv`` loads to the dequantized weights.
3. ``mistralai/Mistral-Small-4-119B-2603`` (GPU, if in the local HF cache): see
   ``MISTRAL_SMALL4_PARITY_SCRIPT`` usage in the docstring of :func:`test_real_checkpoint`.

Needs ``transformers`` with ``mistral4`` and ``yarn_apply_mscale`` (parity-tested on 5.27.1);
tests skip otherwise.
"""

import os

import pytest
import torch

transformers = pytest.importorskip("transformers")
pytest.importorskip("transformers.models.mistral4")
if not hasattr(pytest.importorskip("transformers.modeling_rope_utils"), "yarn_apply_mscale"):
    # Older mistral4 code leaves YaRN's mscale^2 out of the MLA softmax scale (fixed upstream).
    pytest.skip("transformers without yarn_apply_mscale", allow_module_level=True)

from olmo_core.nn.vision.mistral_small4_vl import (  # noqa: E402
    _dequantize,
    load_mistral_small4_vl_from_hf,
)

MODEL_ID = os.environ.get("MISTRAL_SMALL4_MODEL_ID", "mistralai/Mistral-Small-4-119B-2603")
IMG = 10
PATCH = 2


def _tiny_config():
    from transformers import Mistral3Config

    return Mistral3Config(
        text_config=dict(
            model_type="mistral4",
            vocab_size=64,
            hidden_size=64,
            intermediate_size=96,
            moe_intermediate_size=32,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=4,
            q_lora_rank=48,
            kv_lora_rank=32,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=24,
            n_routed_experts=8,
            n_shared_experts=1,
            num_experts_per_tok=2,
            first_k_dense_replace=1,
            n_group=1,
            topk_group=1,
            norm_topk_prob=True,
            routed_scaling_factor=1.5,
            max_position_embeddings=4096,
            rope_interleave=True,
            rope_parameters=dict(
                rope_type="yarn",
                rope_theta=10000.0,
                factor=8.0,
                original_max_position_embeddings=8,  # small, so Llama-4 query scaling kicks in
                beta_fast=32.0,
                beta_slow=1.0,
                mscale=1.0,
                mscale_all_dim=1.0,
                llama_4_scaling_beta=0.1,
            ),
            tie_word_embeddings=False,
            pad_token_id=11,
        ),
        vision_config=dict(
            model_type="pixtral",
            hidden_act="silu",
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            head_dim=8,
            patch_size=PATCH,
            image_size=32,
        ),
        image_token_index=IMG,
        spatial_merge_size=2,
        multimodal_projector_bias=False,
        vision_feature_layer=-1,
        tie_word_embeddings=False,
    )


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from transformers import Mistral3ForConditionalGeneration

    torch.manual_seed(0)
    hf = Mistral3ForConditionalGeneration(_tiny_config()).eval()
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "norm" in name:
                p.normal_(1.0, 0.1)
            else:
                p.normal_(0.0, 0.08)
    path = str(tmp_path_factory.mktemp("tiny_mistral4"))
    hf.save_pretrained(path)
    ours, _ = load_mistral_small4_vl_from_hf(
        path, device="cpu", dtype=torch.float32, load_processor=False
    )
    return hf, ours


def _prompt():
    """Two images (8x12 and 4x4 px -> 2x3 and 1x1 merged tokens) inside text."""
    g = torch.Generator().manual_seed(1)
    pv = torch.zeros(2, 3, 8, 12)
    pv[0] = torch.randn(3, 8, 12, generator=g)
    pv[1, :, :4, :4] = torch.randn(3, 4, 4, generator=g)
    sizes = torch.tensor([[8, 12], [4, 4]])
    ids = [1, 3, 4] + [IMG] * 6 + [5] + [IMG] * 1 + [6, 7, 8, 9]
    return torch.tensor([ids]), pv, sizes


def test_tiny_logits_match_hf(tiny):
    hf, ours = tiny
    ids, pv, sizes = _prompt()
    with torch.no_grad():
        ref = hf(input_ids=ids, pixel_values=pv, image_sizes=sizes).logits
        feats_ref = torch.cat(hf.model.get_image_features(pv, sizes).pooler_output)
        feats = torch.cat(ours.image_features(pv, sizes))
        out = ours(ids, pv, sizes)
    torch.testing.assert_close(feats, feats_ref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)


def test_tiny_greedy_matches_hf_and_cache(tiny):
    hf, ours = tiny
    ids, pv, sizes = _prompt()
    n = 12
    with torch.no_grad():
        ref = hf.generate(
            input_ids=ids,
            pixel_values=pv,
            image_sizes=sizes,
            max_new_tokens=n,
            do_sample=False,
            eos_token_id=None,
            pad_token_id=0,
        )[0, ids.shape[1] :].tolist()
    cached = ours.generate(ids, pv, sizes, max_new_tokens=n)
    uncached = ours.generate(ids, pv, sizes, max_new_tokens=n, use_cache=False)
    assert uncached == ref
    assert cached == ref


def test_tiny_batched_matches_single(tiny):
    _, ours = tiny
    ids, pv, sizes = _prompt()
    text = torch.tensor([[1, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]])
    single = [
        ours.generate(ids, pv, sizes, max_new_tokens=10),
        ours.generate(text, None, max_new_tokens=6),
    ]
    batched = ours.generate_batch([(ids, pv, sizes), {"input_ids": text}], max_new_tokens=[10, 6])
    assert batched == single


def test_fp8_dequantize_per_tensor_and_per_expert():
    w = torch.randn(3, 4, 5)
    scale = torch.tensor([0.5, 2.0, 4.0]).view(3, 1, 1)
    q = (w / scale).to(torch.float8_e4m3fn)
    out = _dequantize(q, scale, torch.float32)
    torch.testing.assert_close(out, q.float() * scale)
    w2 = torch.randn(4, 5)
    q2 = (w2 / 0.25).to(torch.float8_e4m3fn)
    torch.testing.assert_close(
        _dequantize(q2, torch.tensor(0.25), torch.float32), q2.float() * 0.25
    )


def test_fp8_checkpoint_loads(tiny, tmp_path):
    """Quantize the tiny LM's linears as the real checkpoint does and check the load dequantizes."""
    from safetensors.torch import save_file

    hf, ours = tiny
    state = {}
    expected = {}
    for k, v in hf.state_dict().items():
        disk = k.replace("model.language_model.", "language_model.model.").replace(
            "model.vision_tower.", "vision_tower."
        )
        disk = disk.replace("model.multi_modal_projector.", "multi_modal_projector.")
        if k == "lm_head.weight":
            disk = "language_model.lm_head.weight"
        quant = (
            disk.startswith("language_model.model.layers.")
            and "layernorm" not in disk
            and not disk.endswith("mlp.gate.weight")
        )
        if quant:
            v = v.contiguous()
            if v.ndim == 3:
                s = v.abs().amax(dim=(1, 2), keepdim=True) / 448
                state[disk] = (v / s).to(torch.float8_e4m3fn)
                state[disk + "_scale_inv"] = s.to(torch.bfloat16)
                expected[disk] = state[disk].float() * s.to(torch.bfloat16).float()
            else:
                s = v.abs().max() / 448
                state[disk] = (v / s).to(torch.float8_e4m3fn)
                state[disk + "_scale_inv"] = s.to(torch.bfloat16)
                state[disk.replace(".weight", ".activation_scale")] = torch.tensor(1.0)
                expected[disk] = state[disk].float() * s.to(torch.bfloat16).float()
        else:
            state[disk] = v.contiguous()
    path = tmp_path / "ckpt"
    path.mkdir()
    save_file(state, str(path / "model.safetensors"))
    hf.config.save_pretrained(str(path))
    model, _ = load_mistral_small4_vl_from_hf(
        str(path), device="cpu", dtype=torch.float32, load_processor=False
    )
    got = model.lm.layers[1].mlp.w_gate_up
    torch.testing.assert_close(
        got, expected["language_model.model.layers.1.mlp.experts.gate_up_proj"]
    )
    got = model.lm.layers[0].self_attn.kv_b_proj.weight
    torch.testing.assert_close(
        got, expected["language_model.model.layers.0.self_attn.kv_b_proj.weight"]
    )


def _hf_cache_has_weights() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        path = try_to_load_from_cache(MODEL_ID, "model.safetensors.index.json")
        return isinstance(path, str)
    except Exception:
        return False


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.skipif(not _hf_cache_has_weights(), reason=f"{MODEL_ID} not in the HF cache")
def test_real_checkpoint_greedy_matches_hf():
    """
    The real checkpoint (bf16, ~238 GB: needs a B300 for ours and a second one for HF) vs HF with
    ``FineGrainedFP8Config(dequantize=True)``: 24 greedy tokens on one image prompt.
    The full parity / throughput report is ``src/scripts/vlm/mistral_small4_parity.py``.
    """
    if torch.cuda.device_count() < 2:
        pytest.skip("needs 2 GPUs (HF reference + ours)")
    from PIL import Image
    from transformers import FineGrainedFP8Config, Mistral3ForConditionalGeneration

    model, processor = load_mistral_small4_vl_from_hf(MODEL_ID, device="cuda:1")
    image = Image.new("RGB", (448, 336), (200, 30, 30))
    msgs = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": "What color is this image?"}],
        }
    ]
    text = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=text, images=[image], return_tensors="pt")
    ours = model.generate(
        inputs["input_ids"],
        inputs["pixel_values"],
        inputs["image_sizes"],
        max_new_tokens=24,
        eos_token_ids=(2,),
    )
    del model
    torch.cuda.empty_cache()
    hf = Mistral3ForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        quantization_config=FineGrainedFP8Config(dequantize=True),
    ).eval()
    out = hf.generate(**inputs.to("cuda:0"), max_new_tokens=24, do_sample=False)
    ref = out[0, inputs["input_ids"].shape[1] :].tolist()
    if ref and ref[-1] == 2:
        ref = ref[:-1]
    assert ours == ref
