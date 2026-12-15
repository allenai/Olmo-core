"""
Parity tests for native multimodal **Qwen4-MoE** (:class:`~olmo_core.nn.vision.qwen4_vl.Qwen4VL`).

1. A tiny random HF ``Qwen4MoeForConditionalGeneration`` (hyper-connections, QSA indexer with a
   budget small enough that the selection is active, a PLE layer with an EOS in context, MoE, an
   image) converted through :func:`~olmo_core.nn.vision.qwen4_vl.load_qwen4_vl_from_hf`: logits
   must match HF's.
2. On the same tiny model, cached and batched greedy decoding must reproduce uncached decoding.
3. ``Qwen/Qwen4-35B-A3B`` (if in the local HF cache): prefill logits and greedy generation on a
   synthetic image prompt against HF.

All need a GPU, the FLA kernels and transformers with Qwen4-MoE (5.27+).
"""

import os
import tempfile

import pytest
import torch

from olmo_core.testing.utils import requires_fla, requires_gpu

transformers = pytest.importorskip("transformers")

IMAGE_TOKEN, VISION_START, VISION_END = 200, 202, 203
EOS = 7


def _has_qwen4() -> bool:
    try:
        from transformers.models.qwen4_moe import modeling_qwen4_moe  # noqa: F401
    except ImportError:
        return False
    return True


requires_qwen4 = pytest.mark.skipif(not _has_qwen4(), reason="transformers without Qwen4-MoE")


def _tiny(gate: str, device: torch.device):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as hfm

    from olmo_core.nn.vision.qwen4_vl import load_qwen4_vl_from_hf

    text = dict(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_num_value_heads=4,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        heads_per_ngram=4,
        ngram_vocab_size_base=1000,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=4,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=4,
        output_gate_type=gate,
        eos_token_id=EOS,
        rope_parameters=dict(
            rope_type="default",
            rope_theta=10_000_000,
            partial_rotary_factor=0.25,
            mrope_section=[1, 1, 0],
            mrope_interleaved=True,
        ),
        tie_word_embeddings=False,
    )
    vision = dict(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        out_hidden_size=64,
        patch_size=16,
        num_position_embeddings=64,
    )
    cfg = hfm.Qwen4MoeConfig(
        text_config=text,
        vision_config=vision,
        image_token_id=IMAGE_TOKEN,
        video_token_id=201,
        vision_start_token_id=VISION_START,
        vision_end_token_id=VISION_END,
    )
    torch.manual_seed(0)
    hf = hfm.Qwen4MoeForConditionalGeneration(cfg).eval()
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "A_log" not in name and "dt_bias" not in name:
                p.normal_(0.0, 0.1 if "norm" in name else 0.08)
    with tempfile.TemporaryDirectory() as tmp:
        hf.save_pretrained(tmp)  # config.json for the loader
        model, _ = load_qwen4_vl_from_hf(
            tmp,
            device=str(device),
            dtype=torch.float32,
            hf_state=dict(hf.state_dict()),
            load_processor=False,
        )
    return hf.to(device), model


def _image_prompt(device: torch.device):
    torch.manual_seed(1)
    ids = torch.randint(8, 190, (1, 30))
    ids[0, 5] = EOS  # PLE n-gram context restarts after an EOS
    ids = torch.cat(
        [
            ids[:, :10],
            torch.tensor([[VISION_START] + [IMAGE_TOKEN] * 4 + [VISION_END]]),
            ids[:, 10:],
        ],
        dim=1,
    )
    grid = torch.tensor([[1, 4, 4]])
    pix = torch.randn(16, 3 * 2 * 16 * 16)
    return ids.to(device), pix.to(device), grid.to(device)


@requires_gpu
@requires_fla
@requires_qwen4
@pytest.mark.parametrize("gate", ["sigmoid", "silu"])
def test_qwen4_vl_tiny_logit_parity(gate: str):
    device = torch.device("cuda")
    hf, model = _tiny(gate, device)
    ids, pix, grid = _image_prompt(device)
    with torch.no_grad():
        ref = hf(
            input_ids=ids,
            pixel_values=pix,
            image_grid_thw=grid,
            mm_token_type_ids=(ids == IMAGE_TOKEN).long(),
        ).logits.float()
        out = model(ids, pix, grid).float()
        ref_text = hf(input_ids=ids[:, 16:]).logits.float()
        out_text = model(ids[:, 16:]).float()
    torch.testing.assert_close(out, ref, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(out_text, ref_text, rtol=1e-3, atol=1e-3)

    # The QSA selection is active: without it the logits differ.
    for block in model.lm.blocks.values():
        if getattr(block, "indexer", None) is not None:
            block.indexer.budget = 10_000
    with torch.no_grad():
        full = model(ids, pix, grid).float()
    assert (full - ref).abs().max() > 1e-2


@requires_gpu
@requires_fla
@requires_qwen4
def test_qwen4_vl_batched_generation_matches_uncached():
    device = torch.device("cuda")
    _, model = _tiny("sigmoid", device)
    ids, pix, grid = _image_prompt(device)
    prompts = [
        (ids, pix, grid),
        (ids[:, 16:], None, None),
        (torch.randint(8, 190, (1, 9), device=device), None, None),
    ]
    budgets = [24, 20, 28]
    with torch.no_grad():
        batched = model.generate_batch(prompts, max_new_tokens=budgets)
        for (p, pv, g), budget, got in zip(prompts, budgets, batched):
            want = model.generate(p, pv, g, max_new_tokens=budget, use_cache=False)
            assert got == want


def _hf_cache_has(model_id: str) -> bool:
    suffix = "models--" + model_id.replace("/", "--")
    roots = [os.path.expanduser("~/.cache/huggingface/hub")]
    if (hf_home := os.environ.get("HF_HOME")) is not None:
        roots.append(os.path.join(hf_home, "hub"))
    return any(os.path.isdir(os.path.join(r, suffix)) for r in roots if r)


@requires_gpu
@requires_fla
@requires_qwen4
def test_qwen4_35b_a3b_parity():
    model_id = "Qwen/Qwen4-35B-A3B"
    if not _hf_cache_has(model_id):
        pytest.skip(f"{model_id} not in the local HF cache")
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs (HF reference on one, OLMo-core on the other)")
    from PIL import Image, ImageDraw
    from transformers import AutoProcessor
    from transformers.models.qwen4_moe import modeling_qwen4_moe as hfm

    from olmo_core.nn.vision.qwen4_vl import load_qwen4_vl_from_hf

    img = Image.new("RGB", (448, 448), "white")
    draw = ImageDraw.Draw(img)
    draw.ellipse([120, 120, 330, 330], fill="red")
    draw.rectangle([40, 40, 120, 120], fill="blue")
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": "Describe this image in one sentence."},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, return_dict=True, add_generation_prompt=True, return_tensors="pt"
    )
    n_new = 32

    hf = hfm.Qwen4MoeForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map={"": 0}
    ).eval()
    with torch.no_grad():
        hf_in = {k: v.to("cuda:0") for k, v in inputs.items() if torch.is_tensor(v)}
        ref = hf(**hf_in).logits[0, -1].float().cpu()
        hf_gen = hf.generate(**hf_in, max_new_tokens=n_new, do_sample=False)[
            0, hf_in["input_ids"].shape[1] :
        ].tolist()
    del hf
    torch.cuda.empty_cache()

    model, _ = load_qwen4_vl_from_hf(
        model_id, device="cuda:1", dtype=torch.bfloat16, load_processor=False
    )
    ids = inputs["input_ids"]
    with torch.no_grad():
        out = model(ids, inputs["pixel_values"], inputs["image_grid_thw"], logits_to_keep=1)
        out = out[0, -1].float().cpu()
        gen = model.generate(
            ids,
            inputs["pixel_values"],
            inputs["image_grid_thw"],
            max_new_tokens=n_new,
            eos_token_ids=(248044, 248046),
        )
    print(f"{model_id}: last-token max|diff| {(out - ref).abs().max().item():.3f}")
    assert out.argmax() == ref.argmax()
    hf_gen = [t for t in hf_gen if t not in (248044, 248046)]
    n = min(len(gen), len(hf_gen))
    first = next((i for i in range(n) if gen[i] != hf_gen[i]), n)
    print(f"{model_id}: generation agrees on {first}/{max(len(gen), len(hf_gen))} tokens")
    assert first >= min(16, n), (gen, hf_gen)
