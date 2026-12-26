"""
Parity tests for native **Muse Glimmer**
(:class:`~olmo_core.nn.vision.muse_glimmer_vl.MuseGlimmerVL`).

1. A tiny random HF ``MuseGlimmerForConditionalGeneration`` with every feature of
   ``meta-models/Muse-Glimmer-1.5-30B`` (sliding + NoPE global layers, gated attention, scaleless
   q/k norms with ``qk_scale_factor``, centered sandwich norms, normed embeddings, scaled
   soft-cap; a vision tower with window + full attention, interpolated position table, axial
   RoPE and pixel shuffle) converted through
   :func:`~olmo_core.nn.vision.muse_glimmer_vl.load_muse_glimmer_vl_from_hf`: logits must match
   HF's, on non-square images and prompts longer than the sliding window.
2. On the same tiny model, cached and batched greedy decoding must reproduce uncached decoding.
3. ``meta-models/Muse-Glimmer-1.5-30B`` (if in the local HF cache, GPU): fp32 vision features,
   teacher-forced logits over HF's greedy continuation of an image prompt, our cached greedy
   decode against HF's, and bf16 batched decode throughput.

Needs transformers with Muse Glimmer (5.15+). The HF-parity tests (1 and 3) need 5.24+: before
5.24, HF's vision tower read the interpolated position table transposed (patch ``(h, w)`` at
``(h, w)`` instead of ``(w, h)`` as the reference ``grid_sample`` code does), so its vision features
differ from the checkpoint's reference implementation, which this port follows.
"""

import os
import tempfile
import time

import pytest
import torch
from packaging.version import Version

from olmo_core.testing.utils import requires_gpu

transformers = pytest.importorskip("transformers")

IMAGE_TOKEN, IMG_START, IMG_END = 250, 251, 252
EOS = 1


def _has_muse_glimmer() -> bool:
    try:
        from transformers.models.muse_glimmer import modeling_muse_glimmer  # noqa: F401
    except ImportError:
        return False
    return True


requires_muse_glimmer = pytest.mark.skipif(
    not _has_muse_glimmer(), reason="transformers without Muse Glimmer"
)
requires_fixed_hf_muse_vision = pytest.mark.skipif(
    Version(transformers.__version__) < Version("5.24.0"),
    reason="HF Muse Glimmer before 5.24 reads the vision position table transposed",
)


def _tiny(device: torch.device, sliding_window: int = 16):
    from transformers.models.muse_glimmer import configuration_muse_glimmer as hfc
    from transformers.models.muse_glimmer import modeling_muse_glimmer as hfm

    from olmo_core.nn.vision.muse_glimmer_vl import load_muse_glimmer_vl_from_hf

    n_layers = 4
    text = dict(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["sliding_attention"] * 3 + ["full_attention"],
        layer_rope_theta=[500_000.0] * 3 + [0],
        sliding_window=sliding_window,
        rope_parameters={"rope_theta": 500_000.0, "rope_type": "default"},
        final_logit_softcapping=20.0,
        output_multiplier=0.5,
        qk_scale_factor=3.87,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        pad_token_id=0,
        eos_token_id=EOS,
        bos_token_id=2,
        tie_word_embeddings=False,
    )
    vision = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=2,
        patch_size=2,
        patch_temporal=2,
        pos_emb_height=4,
        pos_emb_width=4,
        merge_size=2,
        layer_types=["window_attention", "full_attention", "window_attention"],
    )
    cfg = hfc.MuseGlimmerConfig(
        text_config=text,
        vision_config=vision,
        image_token_id=IMAGE_TOKEN,
        video_token_id=253,
        out_hidden_size=32 * 4,
        projector_hidden_size=48,
        projector_hidden_act="gelu",
    )
    torch.manual_seed(0)
    hf = hfm.MuseGlimmerForConditionalGeneration(cfg).eval()
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "layernorm" in name:  # centered: 1 + w
                p.normal_(0.0, 0.2)
            elif "norm" in name:
                p.normal_(1.0, 0.2)
            elif "position_embedding_table" in name:
                p.normal_(0.0, 0.5)
            else:
                p.normal_(0.0, 0.1)
            p.copy_(p.bfloat16().float())
    with tempfile.TemporaryDirectory() as tmp:
        hf.save_pretrained(tmp)
        model, _ = load_muse_glimmer_vl_from_hf(
            tmp,
            device=str(device),
            dtype=torch.float32,
            hf_state={k: v.bfloat16() for k, v in hf.state_dict().items()},
            load_processor=False,
        )
    return hf.to(device), model


def _image(h: int, w: int, dim: int = 2 * 3 * 2 * 2):
    """Processor-style ``pixel_values`` / ``image_grid_thw`` for one ``h x w``-patch image."""
    return torch.randn(h * w, dim), torch.tensor([[1, h, w]])


def _image_prompt(device: torch.device, n_text: int = 30):
    torch.manual_seed(1)
    # 6x10 patches (two 4x4 windows across, non-square) -> 15 tokens; 4x4 -> 4 tokens.
    p1, g1 = _image(6, 10)
    p2, g2 = _image(4, 4)
    ids = torch.randint(3, 240, (1, n_text))
    ids = torch.cat(
        [
            ids[:, :5],
            torch.tensor([[IMG_START] + [IMAGE_TOKEN] * 15 + [IMG_END]]),
            ids[:, 5:12],
            torch.tensor([[IMG_START] + [IMAGE_TOKEN] * 4 + [IMG_END]]),
            ids[:, 12:],
        ],
        dim=1,
    )
    return ids.to(device), torch.cat([p1, p2]).to(device), torch.cat([g1, g2]).to(device)


@requires_muse_glimmer
@requires_fixed_hf_muse_vision
def test_muse_glimmer_vl_tiny_logit_parity():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hf, model = _tiny(device)
    ids, pix, grid = _image_prompt(device)
    assert ids.shape[1] > 16  # longer than the sliding window
    with torch.no_grad():
        hf_vis = torch.cat(hf.model.get_image_features(pix, grid).pooler_output)
        vis = model.image_features(pix, grid)
        ref = hf(input_ids=ids, pixel_values=pix, image_grid_thw=grid).logits.float()
        out = model(ids, pix, grid).float()
        ref_text = hf(input_ids=ids[:, 25:]).logits.float()
        out_text = model(ids[:, 25:]).float()
    torch.testing.assert_close(vis, hf_vis, rtol=1e-4, atol=1e-4)
    diff = (out - ref).abs().max().item()
    print(f"tiny Muse Glimmer logits: max|diff| {diff:.2e} (scale {ref.abs().max().item():.1f})")
    assert (out.argmax(-1) == ref.argmax(-1)).all()
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out_text, ref_text, rtol=1e-4, atol=1e-4)


@requires_muse_glimmer
def test_muse_glimmer_vl_cached_and_batched_generation_match_uncached():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, model = _tiny(device)
    ids, pix, grid = _image_prompt(device)
    prompts = [
        {"input_ids": ids, "pixel_values": pix, "image_grid_thw": grid},
        (ids[:, 25:], None, None),
        (torch.randint(3, 240, (1, 9), device=device), None, None),
    ]
    budgets = [24, 20, 28]

    special = torch.tensor([IMAGE_TOKEN, IMG_START, IMG_END, EOS], device=device)
    orig_forward = model.lm.forward

    def _masked(*args, **kwargs):
        return orig_forward(*args, **kwargs).index_fill(-1, special, float("-inf"))

    model.lm.forward = _masked  # type: ignore[method-assign]
    with torch.no_grad():
        batched = model.generate_batch(prompts, max_new_tokens=budgets)
        for prompt, budget, got in zip(prompts, budgets, batched):
            if isinstance(prompt, dict):
                p, pv, pg = prompt["input_ids"], prompt["pixel_values"], prompt["image_grid_thw"]
            else:
                p, pv, pg = prompt
            want = model.generate(p, pv, pg, max_new_tokens=budget, use_cache=False)
            single = model.generate(p, pv, pg, max_new_tokens=budget)
            assert len(want) == budget
            assert single == want
            assert got == want


def _hf_cache_has(model_id: str) -> bool:
    suffix = "models--" + model_id.replace("/", "--")
    roots = [os.path.expanduser("~/.cache/huggingface/hub")]
    if (hf_home := os.environ.get("HF_HOME")) is not None:
        roots.append(os.path.join(hf_home, "hub"))
    return any(os.path.isdir(os.path.join(r, suffix)) for r in roots if r)


def _real_inputs(processor, text: str = "Describe this image in two sentences.", effort="low"):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (640, 480), "white")
    draw = ImageDraw.Draw(img)
    draw.ellipse([180, 120, 420, 360], fill="red")
    draw.rectangle([40, 40, 140, 140], fill="blue")
    draw.text((460, 400), "OLMo", fill="black")
    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": img}, {"type": "text", "text": text}],
        }
    ]
    return processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        add_generation_prompt=True,
        return_tensors="pt",
        reasoning_effort=effort,
        current_date="2026-12-20",
    )


MODEL_ID = "meta-models/Muse-Glimmer-1.5-30B"
EOS_IDS = (200001, 200008)


@requires_gpu
@requires_muse_glimmer
@requires_fixed_hf_muse_vision
def test_muse_glimmer_30b_parity():
    """
    fp32: vision features vs HF; HF's greedy continuation teacher-forced through both models
    (argmax must match at every position); our cached greedy decode vs HF's.
    """
    if not _hf_cache_has(MODEL_ID):
        pytest.skip(f"{MODEL_ID} not in the local HF cache")
    from transformers import AutoProcessor
    from transformers.models.muse_glimmer import modeling_muse_glimmer as hfm

    from olmo_core.nn.vision.muse_glimmer_vl import load_muse_glimmer_vl_from_hf

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    inputs = _real_inputs(processor)
    ids = inputs["input_ids"]
    n_prompt, n_new = ids.shape[1], 64

    # One model on the GPU at a time (~120 GB each in fp32): HF references first.
    hf = hfm.MuseGlimmerForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=torch.float32, attn_implementation="sdpa"
    )
    hf = hf.to("cuda").eval()
    with torch.no_grad():
        hf_in = {k: v.to("cuda") for k, v in inputs.items() if torch.is_tensor(v)}
        hf_vis = torch.cat(
            hf.model.get_image_features(
                hf_in["pixel_values"], hf_in["image_grid_thw"]
            ).pooler_output
        ).cpu()
        seq = hf.generate(**hf_in, max_new_tokens=n_new, do_sample=False)[0].cpu()
        seq = seq[
            : n_prompt
            + next((i + 1 for i, t in enumerate(seq[n_prompt:].tolist()) if t in EOS_IDS), n_new)
        ]
        hf_in["input_ids"] = seq[None].cuda()
        hf_in["attention_mask"] = torch.ones_like(hf_in["input_ids"])
        ref = hf(**hf_in).logits[0, n_prompt - 1 : -1].float().cpu()
    del hf, hf_in
    torch.cuda.empty_cache()

    model, _ = load_muse_glimmer_vl_from_hf(
        MODEL_ID, device="cuda", dtype=torch.float32, load_processor=False
    )
    pix, grid = inputs["pixel_values"], inputs["image_grid_thw"]
    with torch.no_grad():
        vis = model.image_features(pix, grid).cpu()
        out = model(seq[None], pix, grid)[0, n_prompt - 1 : -1].float().cpu()
        gen = model.generate(ids, pix, grid, max_new_tokens=n_new, eos_token_ids=EOS_IDS)

    hf_gen = seq[n_prompt:].tolist()
    vis_rel = ((vis - hf_vis).norm() / hf_vis.norm()).item()
    rel = ((out - ref).norm() / ref.norm()).item()
    diff = (out - ref).abs().max().item()
    agree = (out.argmax(-1) == ref.argmax(-1)).float().mean().item()
    top2 = ref.topk(2, dim=-1).values
    print(f"{MODEL_ID} image tokens: {int((ids == 200092).sum())}, grid {grid.tolist()}")
    print(f"{MODEL_ID} vision features: rel diff {vis_rel:.2e}")
    print(
        f"{MODEL_ID} fp32 teacher-forced over {len(hf_gen)} tokens: rel diff {rel:.2e}, "
        f"max|diff| {diff:.2e} (ref scale {ref.abs().max().item():.1f}), argmax agree "
        f"{agree:.3f}, min top1-top2 margin {(top2[:, 0] - top2[:, 1]).min().item():.3f}"
    )
    print(f"HF greedy: {processor.decode(hf_gen)!r}")
    print(f"ours:      {processor.decode(gen)!r}")
    print(f"cached greedy == HF greedy: {gen == [t for t in hf_gen if t not in EOS_IDS]}")
    assert vis_rel < 1e-3
    assert agree == 1.0
    assert gen == [t for t in hf_gen if t not in EOS_IDS]


@requires_gpu
@requires_muse_glimmer
@pytest.mark.parametrize("batch_size", [8, 32])
def test_muse_glimmer_30b_bf16_batched_throughput(batch_size: int):
    """bf16 batched greedy decode of image prompts; prints prefill + decode throughput."""
    if not _hf_cache_has(MODEL_ID):
        pytest.skip(f"{MODEL_ID} not in the local HF cache")
    from olmo_core.nn.vision.muse_glimmer_vl import load_muse_glimmer_vl_from_hf

    model, processor = load_muse_glimmer_vl_from_hf(MODEL_ID, device="cuda", dtype=torch.bfloat16)
    inputs = _real_inputs(processor, effort="xhigh")
    prompt = {k: v for k, v in inputs.items() if torch.is_tensor(v)}
    n_new = 256
    model.generate_batch([prompt], max_new_tokens=8)  # warm-up
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outs = model.generate_batch([prompt] * batch_size, max_new_tokens=n_new)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    n_tok = sum(len(o) for o in outs)
    print(
        f"{MODEL_ID} bf16 bs={batch_size}: {n_tok} new tokens in {dt:.1f}s "
        f"({n_tok / dt:.1f} tok/s, prompt {prompt['input_ids'].shape[1]} tokens)"
    )
    print(f"sample (xhigh): {processor.decode(outs[0])!r}")
    print(f"rows identical to row 0: {sum(o == outs[0] for o in outs)}/{batch_size}")
