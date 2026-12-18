"""
Parity tests for native multimodal **Gemma 4** (:class:`~olmo_core.nn.vision.gemma4_vl.Gemma4VL`).

1. A tiny random HF ``Gemma4ForConditionalGeneration`` with every feature of
   ``google/gemma-4-26B-A4B-it`` (sliding + global layers with their own head dims and KV heads,
   proportional RoPE, keys-as-values, parallel MoE, soft-capping, bidirectional image attention
   in the sliding layers, a vision tower with pooling and standardization) converted through
   :func:`~olmo_core.nn.vision.gemma4_vl.load_gemma4_vl_from_hf`: logits must match HF's.
2. On the same tiny model, cached and batched greedy decoding must reproduce uncached decoding.
3. ``google/gemma-4-26B-A4B-it`` (if in the local HF cache, GPU): fp32 vision features,
   teacher-forced logits over HF's greedy continuation of an image prompt, and our cached greedy
   decode against HF's.

Needs transformers with Gemma 4 (5.5+).
"""

import os
import tempfile

import pytest
import torch

from olmo_core.testing.utils import requires_gpu

transformers = pytest.importorskip("transformers")

IMAGE_TOKEN, BOI, EOI = 250, 251, 252
EOS = 1


def _has_gemma4() -> bool:
    try:
        from transformers.models.gemma4 import modeling_gemma4  # noqa: F401
    except ImportError:
        return False
    return True


requires_gemma4 = pytest.mark.skipif(not _has_gemma4(), reason="transformers without Gemma 4")


def _tiny(device: torch.device, top_k: int = 2, sliding_window: int = 16):
    from transformers.models.gemma4 import configuration_gemma4 as hfc
    from transformers.models.gemma4 import modeling_gemma4 as hfm

    from olmo_core.nn.vision.gemma4_vl import load_gemma4_vl_from_hf

    text = dict(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        num_global_key_value_heads=1,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        sliding_window=sliding_window,
        rope_parameters={
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1_000_000.0,
                "rope_type": "proportional",
            },
            "sliding_attention": {"rope_theta": 10_000.0, "rope_type": "default"},
        },
        attention_k_eq_v=True,
        enable_moe_block=True,
        num_experts=8,
        top_k_experts=top_k,
        moe_intermediate_size=24,
        final_logit_softcapping=30.0,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        use_bidirectional_attention="vision",
        pad_token_id=0,
        eos_token_id=EOS,
        bos_token_id=2,
        tie_word_embeddings=True,
    )
    vision = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        patch_size=4,
        pooling_kernel_size=2,
        position_embedding_size=64,
        rope_parameters={"rope_theta": 100.0, "rope_type": "default"},
        standardize=True,
    )
    cfg = hfc.Gemma4Config(
        text_config=text,
        vision_config=vision,
        audio_config=None,
        image_token_id=IMAGE_TOKEN,
        boi_token_id=BOI,
        eoi_token_id=EOI,
        video_token_id=253,
        audio_token_id=254,
        boa_token_id=255,
        eoa_token_index=249,
        eos_token_id=[EOS],
    )
    torch.manual_seed(0)
    hf = hfm.Gemma4ForConditionalGeneration(cfg).eval()
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "norm" in name or "scale" in name:
                p.normal_(1.0, 0.2)
            elif "position_embedding_table" in name:
                p.normal_(0.0, 0.5)
            else:
                p.normal_(0.0, 0.1)
            # bf16-representable, and handed to the loader as bf16 like a real checkpoint.
            p.copy_(p.bfloat16().float())
        vt = hf.model.vision_tower
        vt.std_bias.normal_(0.0, 2.0)
        vt.std_scale.uniform_(0.5, 1.5)
        for buf in (vt.std_bias, vt.std_scale):
            buf.copy_(buf.bfloat16().float())
        for layer in hf.model.language_model.layers:
            layer.layer_scalar.fill_(0.75)
    with tempfile.TemporaryDirectory() as tmp:
        hf.save_pretrained(tmp)  # config.json for the loader
        model, _ = load_gemma4_vl_from_hf(
            tmp,
            device=str(device),
            dtype=torch.float32,
            hf_state={
                k: v.bfloat16() if v.is_floating_point() else v for k, v in hf.state_dict().items()
            },
            load_processor=False,
        )
    return hf.to(device), model


def _image(h_patches: int, w_patches: int, max_patches: int, patch: int = 4):
    """Processor-style ``pixel_values`` / ``image_position_ids`` for one random image."""
    n = h_patches * w_patches
    pix = torch.zeros(1, max_patches, 3 * patch * patch)
    pix[0, :n] = torch.rand(n, 3 * patch * patch)
    pos = torch.full((1, max_patches, 2), -1, dtype=torch.long)
    ys, xs = torch.meshgrid(torch.arange(h_patches), torch.arange(w_patches), indexing="ij")
    pos[0, :n, 0] = xs.reshape(-1)
    pos[0, :n, 1] = ys.reshape(-1)
    return pix, pos


def _image_prompt(device: torch.device, n_text: int = 30):
    torch.manual_seed(1)
    # Two images, padded to 32 patches (8 soft tokens with 2x2 pooling): 4x6 patches -> 6
    # tokens, 4x8 -> 8 tokens.
    p1, q1 = _image(4, 6, 32)
    p2, q2 = _image(4, 8, 32)
    ids = torch.randint(3, 240, (1, n_text))
    ids = torch.cat(
        [
            ids[:, :5],
            torch.tensor([[BOI] + [IMAGE_TOKEN] * 6 + [EOI]]),
            ids[:, 5:12],
            torch.tensor([[BOI] + [IMAGE_TOKEN] * 8 + [EOI]]),
            ids[:, 12:],
        ],
        dim=1,
    )
    return ids.to(device), torch.cat([p1, p2]).to(device), torch.cat([q1, q2]).to(device)


def _hf_logits(hf, ids, pix, pos):
    kw = {}
    if pix is not None:
        kw = dict(
            pixel_values=pix,
            image_position_ids=pos,
            mm_token_type_ids=(ids == IMAGE_TOKEN).long(),
        )
    return hf(input_ids=ids, **kw).logits.float()


@requires_gemma4
def test_gemma4_vl_tiny_logit_parity():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf, model = _tiny(device)
    ids, pix, pos = _image_prompt(device)
    assert ids.shape[1] > 16  # longer than the sliding window
    with torch.no_grad():
        hf_vis = hf.model.get_image_features(pix, pos).pooler_output
        vis = model.image_features(pix, pos)
        ref = _hf_logits(hf, ids, pix, pos)
        out = model(ids, pix, pos).float()
        ref_text = _hf_logits(hf, ids[:, 25:], None, None)
        out_text = model(ids[:, 25:]).float()
    torch.testing.assert_close(vis, torch.cat(hf_vis), rtol=1e-4, atol=1e-4)
    diff = (out - ref).abs().max().item()
    print(f"tiny Gemma 4 logits: max|diff| {diff:.2e} (scale {ref.abs().max().item():.1f})")
    assert (out.argmax(-1) == ref.argmax(-1)).all()
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out_text, ref_text, rtol=1e-4, atol=1e-4)

    # The bidirectional image attention matters: plain causal masks change the logits.
    model.lm.cfg.bidirectional_vision = False
    with torch.no_grad():
        causal = model(ids, pix, pos).float()
    model.lm.cfg.bidirectional_vision = True
    assert (causal - ref).abs().max() > 1e-3


@requires_gemma4
def test_gemma4_vl_cached_and_batched_generation_match_uncached():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # All experts per token: exact token equality across kernels must not hinge on router
    # near-ties of a random tiny model; the parity test covers top-2 routing.
    _, model = _tiny(device, top_k=8)
    ids, pix, pos = _image_prompt(device)
    prompts = [
        {"input_ids": ids, "pixel_values": pix, "image_position_ids": pos},
        (ids[:, 25:], None, None),
        (torch.randint(3, 240, (1, 9), device=device), None, None),
    ]
    budgets = [24, 20, 28]

    # Keep the image tokens out of the argmax so uncached decoding (which re-reads the whole
    # sequence) never sees a generated image slot.
    special = torch.tensor([IMAGE_TOKEN, BOI, EOI, EOS], device=device)
    orig_forward = model.lm.forward

    def _masked(*args, **kwargs):
        return orig_forward(*args, **kwargs).index_fill(-1, special, float("-inf"))

    model.lm.forward = _masked  # type: ignore[method-assign]
    with torch.no_grad():
        batched = model.generate_batch(prompts, max_new_tokens=budgets)
        for prompt, budget, got in zip(prompts, budgets, batched):
            if isinstance(prompt, dict):
                p, pv, pp = (
                    prompt["input_ids"],
                    prompt["pixel_values"],
                    prompt["image_position_ids"],
                )
            else:
                p, pv, pp = prompt
            want = model.generate(p, pv, pp, max_new_tokens=budget, use_cache=False)
            single = model.generate(p, pv, pp, max_new_tokens=budget)
            assert len(want) == budget
            assert single == want
            assert got == want


def _hf_cache_has(model_id: str) -> bool:
    suffix = "models--" + model_id.replace("/", "--")
    roots = [os.path.expanduser("~/.cache/huggingface/hub")]
    if (hf_home := os.environ.get("HF_HOME")) is not None:
        roots.append(os.path.join(hf_home, "hub"))
    return any(os.path.isdir(os.path.join(r, suffix)) for r in roots if r)


def _real_inputs(processor):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (640, 480), "white")
    draw = ImageDraw.Draw(img)
    draw.ellipse([180, 120, 420, 360], fill="red")
    draw.rectangle([40, 40, 140, 140], fill="blue")
    draw.text((460, 400), "OLMo", fill="black")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": "Describe this image in two sentences."},
            ],
        }
    ]
    return processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        add_generation_prompt=True,
        return_tensors="pt",
        enable_thinking=False,
    )


@requires_gpu
@requires_gemma4
def test_gemma4_26b_a4b_parity():
    """
    fp32: vision features vs HF; HF's greedy continuation teacher-forced through both models
    (argmax must match at every position); our cached greedy decode vs HF's.
    """
    model_id = "google/gemma-4-26B-A4B-it"
    if not _hf_cache_has(model_id):
        pytest.skip(f"{model_id} not in the local HF cache")
    from transformers import AutoProcessor
    from transformers.models.gemma4 import modeling_gemma4 as hfm

    from olmo_core.nn.vision.gemma4_vl import load_gemma4_vl_from_hf

    processor = AutoProcessor.from_pretrained(model_id)
    inputs = _real_inputs(processor)
    ids = inputs["input_ids"]
    n_prompt, n_new = ids.shape[1], 40
    eos = (1, 106, 50)

    # One model on the GPU at a time (~105 GB each in fp32): HF references first.
    hf = hfm.Gemma4ForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.float32, attn_implementation="sdpa"
    )
    hf = hf.to("cuda").eval()
    with torch.no_grad():
        hf_in = {k: v.to("cuda") for k, v in inputs.items() if torch.is_tensor(v)}
        hf_vis = torch.cat(
            hf.model.get_image_features(
                hf_in["pixel_values"], hf_in["image_position_ids"]
            ).pooler_output
        ).cpu()
        seq = hf.generate(**hf_in, max_new_tokens=n_new, do_sample=False)[0].cpu()
        seq = seq[
            : n_prompt
            + next((i + 1 for i, t in enumerate(seq[n_prompt:].tolist()) if t in eos), n_new)
        ]
        hf_in["input_ids"] = seq[None].cuda()
        for k in ("attention_mask", "mm_token_type_ids"):
            pad = torch.zeros(1, len(seq) - n_prompt, dtype=hf_in[k].dtype, device="cuda")
            hf_in[k] = torch.cat([hf_in[k], pad + (1 if k == "attention_mask" else 0)], dim=1)
        ref = hf(**hf_in).logits[0, n_prompt - 1 : -1].float().cpu()
    del hf, hf_in
    torch.cuda.empty_cache()

    model, _ = load_gemma4_vl_from_hf(
        model_id, device="cuda", dtype=torch.float32, load_processor=False
    )
    pix, pos = inputs["pixel_values"], inputs["image_position_ids"]
    with torch.no_grad():
        vis = model.image_features(pix, pos).cpu()
        out = model(seq[None], pix, pos)[0, n_prompt - 1 : -1].float().cpu()
        gen = model.generate(ids, pix, pos, max_new_tokens=n_new, eos_token_ids=eos)

    hf_gen = seq[n_prompt:].tolist()
    vis_rel = ((vis - hf_vis).norm() / hf_vis.norm()).item()
    diff = (out - ref).abs().max().item()
    agree = (out.argmax(-1) == ref.argmax(-1)).float().mean().item()
    top2 = ref.topk(2, dim=-1).values
    print(f"{model_id} vision features: rel diff {vis_rel:.2e}")
    print(
        f"{model_id} fp32 teacher-forced over {len(hf_gen)} tokens: max|diff| {diff:.2e} "
        f"(ref scale {ref.abs().max().item():.1f}), argmax agree {agree:.3f}, "
        f"min top1-top2 margin {(top2[:, 0] - top2[:, 1]).min().item():.3f}"
    )
    print(f"HF greedy: {processor.decode(hf_gen)!r}")
    print(f"ours:      {processor.decode(gen)!r}")
    print(f"cached greedy == HF greedy: {gen == [t for t in hf_gen if t not in eos]}")
    assert vis_rel < 1e-3
    assert agree == 1.0
    assert gen == [t for t in hf_gen if t not in eos]
