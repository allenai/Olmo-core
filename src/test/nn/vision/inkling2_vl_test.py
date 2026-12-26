"""
Parity tests for native **Inkling 2 Mini** (:mod:`olmo_core.nn.vision.inkling2_vl`).

1. A tiny random HF ``Inkling2LoopForConditionalGeneration`` (12 layers with blocks of 2, layers
   4-7 looped three times, sliding window 8, global layers 5 and 11), saved in the original
   checkpoint layout by ``save_pretrained`` and loaded through
   :func:`~olmo_core.nn.vision.inkling2_vl.load_inkling2_vl_from_hf`: logits must match HF's
   (CPU, fp32), with prompts longer than the sliding window and the relative-bias extent.
2. On the same tiny model: cached greedy == uncached greedy == HF greedy, and batched ==
   single-prompt.
3. NVFP4 / MXFP8 expert dequantization equals HF's ``Inkling2LoopDequantizeExperts``.
4. ``thinkingmachines/Inkling-2-Mini`` (GPU, bf16, if in the local HF cache) vs HF (eager
   attention, eager experts, the same dequantized weights): vision features, prompt logits,
   teacher-forced agreement and greedy tokens; plus bf16 decode throughput at batch 8 / 32.

Needs ``transformers >= 5.27`` (``inkling2_loop``); tests skip otherwise.
"""

import os
import tempfile
import time

import pytest
import torch

from olmo_core.testing.utils import requires_gpu

transformers = pytest.importorskip("transformers")
pytest.importorskip("transformers.models.inkling2_loop")

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
IMAGE_TOKEN = 299
NEAR_TIE = 0.25  # bf16: largest logit gap at a greedy split that still counts as a tie


def _tiny_config():
    from transformers.models.inkling2_loop import Inkling2LoopConfig

    return Inkling2LoopConfig(
        text_config=dict(
            hidden_size=64,
            num_hidden_layers=12,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            swa_num_attention_heads=4,
            swa_num_key_value_heads=2,
            swa_head_dim=16,
            sliding_window_size=8,
            rel_extent=16,
            d_rel=4,
            n_routed_experts=8,
            num_experts_per_tok=2,
            intermediate_size=32,
            vocab_size=304,
            unpadded_vocab_size=300,
            n_layers_per_attn_res_block=2,
            loop_config=dict(core_start=4, core_end=8, num_passes=3, gate_rank=8),
            log_scaling_n_floor=4,
        ),
        vision_config=dict(
            model_type="inkling2_vision",
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            projection_hidden_dim=48,
            text_hidden_size=64,
            posemb_grid_size=4,
        ),
        image_token_id=IMAGE_TOKEN,
    )


def _tiny_hf_model(seed: int = 0):
    from transformers.models.inkling2_loop import Inkling2LoopForConditionalGeneration

    torch.manual_seed(seed)
    cfg = _tiny_config()
    cfg._attn_implementation = "eager"
    model = Inkling2LoopForConditionalGeneration(cfg)
    # Random everything (the HF init zeroes the residual / message queries and conv taps).
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name or "scale" in name or "lambda" in name:
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) * (0.3 if "query" in name else 0.1))
    model.config.text_config._experts_implementation = "eager"
    return model.eval()


def _ours_from_hf(hf_model, dtype=torch.float32, device="cpu"):
    from olmo_core.nn.vision.inkling2_vl import load_inkling2_vl_from_hf

    with tempfile.TemporaryDirectory() as d:
        hf_model.save_pretrained(d)
        model, _ = load_inkling2_vl_from_hf(d, device=device, dtype=dtype, load_processor=False)
    return model


def _image_inputs(grids, seed: int):
    g = torch.Generator().manual_seed(seed)
    grid = torch.tensor([[1, r, c] for r, c in grids])
    n = int(grid.prod(-1).sum())
    pv = torch.rand(n, 40, 40, 3, generator=g) * 2 - 1
    return pv, grid


def _prompt(n_img_tokens: int, n_text: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    text = torch.randint(0, 290, (n_text,), generator=g)
    ids = torch.cat([text[:3], torch.full((n_img_tokens,), IMAGE_TOKEN), text[3:]])
    return ids[None]


def test_inkling2_tiny_logits_match_hf():
    hf = _tiny_hf_model()
    ours = _ours_from_hf(hf)
    pv, grid = _image_inputs([(2, 3), (3, 2)], seed=1)
    ids = torch.cat([_prompt(6, 12, 2), _prompt(6, 14, 3)], dim=1)  # 38 tokens, 2 images
    with torch.no_grad():
        ref = hf(input_ids=ids, pixel_values=pv, image_grid_thw=grid).logits
        out = ours(ids, pv, grid)
        ref_vis = torch.cat(hf.model.get_image_features(pv, grid).pooler_output)
        vis = ours.encode_images(pv, grid)
    torch.testing.assert_close(vis, ref_vis, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


def test_inkling2_tiny_text_only_logits_match_hf():
    hf = _tiny_hf_model(seed=4)
    ours = _ours_from_hf(hf)
    ids = _prompt(0, 40, 5)
    with torch.no_grad():
        ref = hf(input_ids=ids).logits
        out = ours(ids)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


def test_inkling2_tiny_cached_batched_and_hf_greedy_match():
    hf = _tiny_hf_model(seed=6)
    ours = _ours_from_hf(hf)
    prompts = []
    for i, grids in enumerate(([(2, 2)], [(1, 3)], None)):
        if grids is None:
            prompts.append((_prompt(0, 9, 10 + i), None, None))
        else:
            pv, grid = _image_inputs(grids, seed=20 + i)
            prompts.append((_prompt(int(grid.prod(-1).sum()), 7 + 3 * i, 10 + i), pv, grid))
    n_new = 20  # past the sliding window and the relative-bias extent
    batched = ours.generate_batch(prompts, max_new_tokens=[n_new, n_new - 5, n_new])
    for (ids, pv, grid), got in zip(prompts, batched):
        cached = ours.generate(ids, pv, grid, max_new_tokens=len(got))
        uncached = ours.generate(ids, pv, grid, max_new_tokens=len(got), use_cache=False)
        assert cached == uncached == got
    ids, pv, grid = prompts[0]
    with torch.no_grad():
        ref = hf.generate(
            input_ids=ids,
            pixel_values=pv,
            image_grid_thw=grid,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=n_new,
            do_sample=False,
            eos_token_id=None,
        )[0, ids.shape[1] :].tolist()
    assert batched[0] == ref


@pytest.mark.parametrize("nvfp4", [True, False])
def test_inkling2_expert_dequant_matches_hf(nvfp4: bool):
    from transformers.core_model_loading import Inkling2LoopDequantizeExperts

    from olmo_core.nn.vision.inkling2_vl import dequantize_inkling2_experts

    g = torch.Generator().manual_seed(0)
    experts, rows, cols = 10, 6, 64
    if nvfp4:
        weight = torch.randint(0, 256, (experts, rows, cols // 2), generator=g, dtype=torch.uint8)
        scale = (torch.rand(experts, rows, cols // 16, generator=g) * 4).to(torch.float8_e4m3fn)
        amax = torch.rand(experts, generator=g) * 3
        denom = torch.tensor([6.0 * 448.0])
        tensors = [weight, scale, amax, denom]
        patterns = ["w", "s", "a", "d"]
    else:
        weight = (torch.randn(experts, rows, cols, generator=g) * 50).to(torch.float8_e4m3fn)
        scale = torch.randint(110, 135, (experts, rows, cols // 32), generator=g, dtype=torch.uint8)
        tensors = [weight, scale]
        patterns = ["w", "s", "a", "d"]
    ref = Inkling2LoopDequantizeExperts().convert(
        {p: [t] for p, t in zip(patterns, tensors)}, patterns, ["out"]
    )["out"]
    out = dequantize_inkling2_experts(*tensors, dtype=torch.bfloat16)
    assert torch.equal(out, ref)


# ---------------------------------------------------------------------------
# Real checkpoint (GPU)
# ---------------------------------------------------------------------------


def _hf_cache_has_weights() -> bool:
    from huggingface_hub import try_to_load_from_cache

    p = try_to_load_from_cache(MODEL_ID, "model.safetensors.index.json")
    return isinstance(p, str)


def _example_image():
    from PIL import Image, ImageDraw

    # A synthetic scene (no extra download): shapes and text on a gradient.
    img = Image.new("RGB", (520, 300))
    px = img.load()
    for y in range(300):
        for x in range(520):
            px[x, y] = (x * 255 // 520, y * 255 // 300, 128)
    draw = ImageDraw.Draw(img)
    draw.ellipse((40, 40, 180, 180), fill=(220, 30, 30))
    draw.rectangle((260, 60, 460, 200), fill=(30, 30, 220))
    draw.text((60, 240), "INKLING 2 MINI", fill=(255, 255, 255))
    return img


def _inputs(processor, image, question: str, effort: str = "max"):
    chat = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": question}],
        }
    ]
    text = processor.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True, reasoning_effort=effort
    )
    return processor(text=[text], images=[image], return_tensors="pt")


def _real_hf_reference(ids, pv, grid, n_new: int, dtype: torch.dtype):
    """HF's vision features, prompt logits and greedy continuation (model freed after)."""
    from transformers import AutoModelForImageTextToText

    hf = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        # Eager is the only attention the LM supports; the ViT keeps its default (sdpa), which
        # is also what ours runs.
        attn_implementation={"": "eager", "text_config": "eager", "vision_config": "sdpa"},
        experts_implementation="eager",
    )
    hf = hf.to("cuda").eval()
    print(
        "HF dtypes:",
        sorted({(n.rsplit(".", 1)[-1], str(p.dtype)) for n, p in hf.named_parameters()})[:40],
    )
    with torch.no_grad():
        ref_vis = torch.cat(hf.model.get_image_features(pv, grid).pooler_output).float().cpu()
        ref_logits = hf(input_ids=ids, pixel_values=pv, image_grid_thw=grid).logits[0].float().cpu()
        ref_gen = hf.generate(
            input_ids=ids,
            pixel_values=pv,
            image_grid_thw=grid,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=n_new,
            do_sample=False,
            eos_token_id=None,
        )[0, ids.shape[1] :].tolist()
    del hf
    torch.cuda.empty_cache()
    return ref_vis, ref_logits, ref_gen


def _compare_real_checkpoint(dtype: torch.dtype, n_new: int = 64):
    if not _hf_cache_has_weights():
        pytest.skip(f"{MODEL_ID} weights not in the HF cache")
    from transformers import AutoProcessor

    from olmo_core.nn.vision.inkling2_vl import load_inkling2_vl_from_hf

    device = torch.device("cuda")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    inputs = _inputs(processor, _example_image(), "Describe this image in detail.")
    ids = inputs["input_ids"].to(device)
    pv = inputs["pixel_values"].to(device, dtype)
    grid = inputs["image_grid_thw"].to(device)
    print(f"prompt {ids.shape[1]} tokens, image grid {grid.tolist()}")
    ref_vis, ref_logits, ref_gen = _real_hf_reference(ids, pv, grid, n_new, dtype)

    t0 = time.time()
    model, _ = load_inkling2_vl_from_hf(MODEL_ID, device="cuda", dtype=dtype, load_processor=False)
    print(f"load: {time.time() - t0:.0f}s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    with torch.no_grad():
        vis = model.encode_images(pv, grid).float().cpu()
        logits = model(ids, pv, grid)[0].float().cpu()
        tf_ids = torch.cat([ids, torch.tensor([ref_gen], device=device)], dim=1)
        tf_logits = model(tf_ids, pv, grid)[0, ids.shape[1] - 1 : -1].float().cpu()
    gen = model.generate(ids, pv, grid, max_new_tokens=n_new)

    tag = f"[{dtype}]"
    vis_rel = ((vis - ref_vis).norm() / ref_vis.norm()).item()
    print(f"{tag} vision: rel diff {vis_rel:.3e}, max abs {(vis - ref_vis).abs().max().item():.3e}")
    last = (logits[-1] - ref_logits[-1]).abs()
    print(f"{tag} last-token logits: max abs diff {last.max().item():.4f}")
    text_pos = (ids[0] != model.image_token_id).cpu()
    agree = (logits.argmax(-1)[text_pos] == ref_logits.argmax(-1)[text_pos]).float().mean().item()
    rel_text = (
        (logits[text_pos] - ref_logits[text_pos]).norm() / ref_logits[text_pos].norm()
    ).item()
    print(
        f"{tag} text-position argmax agreement {agree:.4f} over {int(text_pos.sum())} positions,"
        f" logits rel diff {rel_text:.3e}"
    )
    tf_agree = (tf_logits.argmax(-1) == torch.tensor(ref_gen)).float().mean().item()
    print(f"{tag} teacher-forced argmax agreement with HF greedy: {tf_agree:.4f}")
    print(f"{tag} HF  :", repr(processor.tokenizer.decode(ref_gen)))
    print(f"{tag} ours:", repr(processor.tokenizer.decode(gen)))
    print(f"{tag} identical greedy tokens: {gen == ref_gen[: len(gen)]}")

    assert vis_rel < 2e-2
    assert logits[-1].argmax() == ref_logits[-1].argmax()
    if gen != ref_gen[: len(gen)]:
        k = next(i for i, (a, b) in enumerate(zip(gen, ref_gen)) if a != b)
        row = tf_logits[k]
        gap = (row[gen[k]] - row[ref_gen[k]]).abs().item()
        print(f"{tag} greedy split at {k}: ours {gen[k]} vs HF {ref_gen[k]}, logit gap {gap:.3f}")
        assert gap < NEAR_TIE
    return model, ids, pv, grid


@requires_gpu
def test_inkling2_real_checkpoint_matches_hf():
    model, ids, pv, grid = _compare_real_checkpoint(torch.bfloat16)
    for bs in (8, 32):
        prompts = [(ids, pv, grid)] * bs
        torch.cuda.synchronize()
        t0 = time.time()
        outs = model.generate_batch(prompts, max_new_tokens=128)
        torch.cuda.synchronize()
        dt = time.time() - t0
        n_tok = sum(len(o) for o in outs)
        print(
            f"throughput bs={bs}: {n_tok / dt:.1f} tok/s ({n_tok} tokens, {dt:.1f}s incl. prefill)"
        )
        assert all(o == outs[0] for o in outs)


@requires_gpu
@pytest.mark.skipif(not os.environ.get("INKLING2_FP32_TEST"), reason="set INKLING2_FP32_TEST=1")
def test_inkling2_real_checkpoint_matches_hf_fp32():
    """fp32 on both sides: separates bf16 rounding from real mismatches."""
    _compare_real_checkpoint(torch.float32)
