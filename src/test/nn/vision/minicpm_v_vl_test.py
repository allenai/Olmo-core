"""
Parity tests for native **MiniCPM-V 4.7** (:mod:`olmo_core.nn.vision.minicpm_v_vl`).

1. A tiny random HF ``MiniCPMV4_7ForConditionalGeneration`` (CPU, fp32): vision features
   (``16x`` and ``4x``) and canvas M-RoPE positions (a thumbnail with a 2x2 grid of slices, then
   a thumbnail-only image) must match HF.
2. The same tiny model, dense and MoE LM, saved by ``save_pretrained`` and loaded through
   :func:`~olmo_core.nn.vision.minicpm_v_vl.load_minicpm_v_vl_from_hf` (GPU + fla, for the Gated
   DeltaNet layers): logits and greedy tokens match HF; cached == uncached; batched ==
   single-prompt.
3. ``openbmb/MiniCPM-V-4.7-35B-A3B`` (GPU, if in the local HF cache) vs HF: vision features,
   prompt logits, teacher-forced agreement and greedy tokens; plus bf16 throughput at batch
   8 / 32.

Needs ``transformers >= 5.18`` (``minicpmv4_7``); tests skip otherwise.
"""

import gc
import os
import tempfile
import time

import pytest
import torch

from olmo_core.testing.utils import requires_fla, requires_gpu

transformers = pytest.importorskip("transformers")
pytest.importorskip("transformers.models.minicpmv4_7")

MODEL_ID = os.environ.get("MINICPM_V_MODEL_ID", "openbmb/MiniCPM-V-4.7-35B-A3B")
NEAR_TIE = 0.25  # bf16: largest logit gap at a greedy split that still counts as a tie

# Tiny-config special tokens.
IMG, IM_START, IM_END, SL_START, SL_END, NL = 250, 251, 252, 253, 254, 10
PATCH = 2


def _tiny_config(moe: bool):
    from transformers.models.minicpmv4_7 import MiniCPMV4_7Config

    text = dict(
        vocab_size=260,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        intermediate_size=96,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_num_value_heads=4,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        rope_parameters=dict(
            rope_type="default",
            rope_theta=10_000,
            partial_rotary_factor=0.25,
            mrope_section=[2, 1, 1],
            mrope_interleaved=True,
        ),
        tie_word_embeddings=False,
    )
    if moe:
        text.update(
            model_type="qwen3_5_moe_text",
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            layer_types=["linear_attention"] * 3 + ["full_attention"],
        )
    else:
        text.update(
            model_type="qwen3_5_text",
            layer_types=["linear_attention"] * 3 + ["full_attention"],
        )
    return MiniCPMV4_7Config(
        text_config=text,
        vision_config=dict(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=3,
            num_attention_heads=4,
            image_size=16,
            patch_size=PATCH,
        ),
        insert_layer_id=1,
        image_token_id=IMG,
        video_token_id=255,
        image_start_id=IM_START,
        image_end_id=IM_END,
        slice_start_id=SL_START,
        slice_end_id=SL_END,
        newline_id=NL,
    )


def _tiny_hf(moe: bool, device: str = "cpu"):
    from transformers.models.minicpmv4_7 import MiniCPMV4_7ForConditionalGeneration

    torch.manual_seed(0)
    hf = MiniCPMV4_7ForConditionalGeneration(_tiny_config(moe)).eval()
    with torch.no_grad():
        for name, p in hf.named_parameters():
            p.normal_(0.0, 0.1 if "norm" in name else 0.05)
            if name.endswith("A_log"):
                p.uniform_(-1.0, 0.5)
    return hf.to(device)


def _prompt(device: str = "cpu"):
    """Two images: one with a thumbnail and a 2x2 slice grid, one thumbnail only."""
    g = torch.Generator().manual_seed(1)

    def crop(h, w):  # h, w in patches; LLM tokens = (h / 4) * (w / 4)
        return [IMG] * ((h // 4) * (w // 4)), [h, w]

    ids = [1, 2, 3]
    sizes = []
    thumb, s = crop(8, 12)
    ids += [IM_START] + thumb + [IM_END]
    sizes.append(s)
    for row in range(2):
        for col in range(2):
            toks, s = crop(8, 8)
            ids += [SL_START] + toks + [SL_END]
            sizes.append(s)
        ids += [NL]
    ids += [4, 5, 6, 7]
    thumb, s = crop(12, 8)
    ids += [IM_START] + thumb + [IM_END, NL]
    sizes.append(s)
    ids += [8, 9, 11, 12, 13]
    n_patches = sum(h * w for h, w in sizes)
    pv = torch.randn(1, 3, PATCH, n_patches * PATCH, generator=g)
    return (
        torch.tensor([ids], device=device),
        pv.to(device),
        torch.tensor(sizes, dtype=torch.int32, device=device),
    )


def _load_ours(hf, dtype=torch.float32, device="cpu"):
    from olmo_core.nn.vision.minicpm_v_vl import load_minicpm_v_vl_from_hf

    with tempfile.TemporaryDirectory() as d:
        hf.save_pretrained(d)
        # The in-memory state dict: ``save_pretrained`` writes the MoE experts unfused, while
        # released checkpoints keep them fused like the in-memory layout.
        model, _ = load_minicpm_v_vl_from_hf(
            d, device=device, dtype=dtype, load_processor=False, hf_state=dict(hf.state_dict())
        )
    return model


def _vision_only(hf):
    """Our vision tower + merger loaded from the HF model (no LM, CPU-friendly)."""
    from olmo_core.nn.vision.minicpm_v_vl import MiniCPMVVision, MiniCPMVVisionConfig

    vision = MiniCPMVVision(MiniCPMVVisionConfig.from_hf(hf.config.to_dict()))
    state = {
        k[len("model.") :]: v
        for k, v in hf.state_dict().items()
        if k.startswith(("model.vision_tower.", "model.merger."))
    }
    vision.load_state_dict(state, strict=True)
    return vision.eval()


def _hf_inputs(ids, pv, sizes):
    return dict(
        input_ids=ids,
        pixel_values=pv,
        target_sizes=sizes,
        mm_token_type_ids=(ids == IMG).int(),
        attention_mask=torch.ones_like(ids),
    )


def test_minicpm_v_vision_matches_hf():
    hf = _tiny_hf(moe=False)
    vision = _vision_only(hf)
    _, pv, sizes = _prompt()
    with torch.no_grad():
        ref = torch.cat(hf.model.get_image_features(pv, sizes).pooler_output)
        out = vision(pv, sizes)
    assert out.shape == (6 + 4 * 4 + 6, 64)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)


def test_minicpm_v_4x_mode_matches_hf():
    hf = _tiny_hf(moe=False)
    vision = _vision_only(hf)
    vision.downsample_mode = "4x"
    _, pv, sizes = _prompt()
    with torch.no_grad():
        ref = torch.cat(hf.model.get_image_features(pv, sizes, downsample_mode="4x").pooler_output)
        torch.testing.assert_close(vision(pv, sizes), ref, rtol=1e-4, atol=1e-5)


def test_minicpm_v_rope_index_matches_hf():
    from olmo_core.nn.vision.minicpm_v_vl import minicpm_v_get_rope_index

    hf = _tiny_hf(moe=False)
    ids, _, sizes = _prompt()
    ref, _ = hf.model.get_rope_index(ids, mm_token_type_ids=(ids == IMG).int(), target_sizes=sizes)
    pos = minicpm_v_get_rope_index(
        ids, sizes, image_token_id=IMG, markers=(SL_START, SL_END, IM_START, IM_END, NL)
    )
    assert torch.equal(pos, ref)


def test_minicpm_v_rope_index_text_only():
    from olmo_core.nn.vision.minicpm_v_vl import minicpm_v_get_rope_index

    ids = torch.arange(7)[None]
    pos = minicpm_v_get_rope_index(
        ids, None, image_token_id=IMG, markers=(SL_START, SL_END, IM_START, IM_END, NL)
    )
    assert torch.equal(pos, torch.arange(7).expand(3, 1, 7))


def _check_tiny(moe: bool, device: str):
    hf = _tiny_hf(moe, device)
    model = _load_ours(hf, device=device)
    ids, pv, sizes = _prompt(device)
    with torch.no_grad():
        ref_logits = hf(**_hf_inputs(ids, pv, sizes)).logits
        logits = model(ids, pv, sizes)
        torch.testing.assert_close(logits, ref_logits, rtol=1e-4, atol=1e-4)
        ref_gen = hf.generate(
            **_hf_inputs(ids, pv, sizes), max_new_tokens=12, do_sample=False, eos_token_id=None
        )[0, ids.shape[1] :].tolist()
    gen = model.generate(ids, pv, sizes, max_new_tokens=12)
    assert gen == ref_gen
    if not set(ref_gen) & {IMG, IM_START, IM_END, SL_START, SL_END}:
        # Uncached decoding re-reads the whole sequence, so a random model that emits an image
        # placeholder would no longer match its image features.
        assert model.generate(ids, pv, sizes, max_new_tokens=12, use_cache=False) == ref_gen

    # Batched prompts of different lengths must equal single-prompt decoding.
    ids2 = torch.cat([ids[:, :-3], ids[:, -2:]], dim=1)
    outs = model.generate_batch(
        [(ids, pv, sizes), (ids2, pv, sizes), (ids, pv, sizes)], max_new_tokens=[12, 9, 5]
    )
    assert outs[0] == ref_gen and outs[2] == ref_gen[:5]
    assert outs[1] == model.generate(ids2, pv, sizes, max_new_tokens=9)


@requires_gpu
@requires_fla
@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
def test_minicpm_v_tiny_matches_hf(moe: bool):
    _check_tiny(moe=moe, device="cuda")


# ---------------------------------------------------------------------------
# Real checkpoint (GPU)
# ---------------------------------------------------------------------------


def _hf_cache_has_weights() -> bool:
    from huggingface_hub import try_to_load_from_cache

    for name in ("model.safetensors.index.json", "model.safetensors"):
        if isinstance(try_to_load_from_cache(MODEL_ID, name), str):
            return True
    return False


def _example_image():
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (1040, 600))
    px = img.load()
    for y in range(600):
        for x in range(1040):
            px[x, y] = (x * 255 // 1040, y * 255 // 600, 128)
    draw = ImageDraw.Draw(img)
    draw.ellipse((80, 80, 360, 360), fill=(220, 30, 30))
    draw.rectangle((520, 120, 920, 400), fill=(30, 30, 220))
    draw.text((120, 480), "MINICPM V 4.7", fill=(255, 255, 255))
    return img


def _inputs(processor, image, question: str):
    chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return processor(text=[text], images=[image], return_tensors="pt", max_slice_nums=9)


def _real_hf_reference(inputs, n_new: int, dtype: torch.dtype):
    from transformers import AutoModelForImageTextToText

    hf = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype=dtype, attn_implementation="sdpa", experts_implementation="eager"
    )
    hf = hf.to("cuda").eval()
    with torch.no_grad():
        ref_vis = (
            torch.cat(
                hf.model.get_image_features(
                    inputs["pixel_values"], inputs["target_sizes"]
                ).pooler_output
            )
            .float()
            .cpu()
        )
        ref_logits = hf(**inputs).logits[0].float().cpu()
        ref_gen = hf.generate(**inputs, max_new_tokens=n_new, do_sample=False, eos_token_id=None)[
            0, inputs["input_ids"].shape[1] :
        ].tolist()
    del hf
    torch.cuda.empty_cache()
    return ref_vis, ref_logits, ref_gen


def _compare_real_checkpoint(dtype: torch.dtype, n_new: int = 40):
    if not _hf_cache_has_weights():
        pytest.skip(f"{MODEL_ID} weights not in the HF cache")
    from transformers import AutoProcessor

    from olmo_core.nn.vision.minicpm_v_vl import load_minicpm_v_vl_from_hf

    gc.collect()
    torch.cuda.empty_cache()
    device = torch.device("cuda")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    raw = _inputs(processor, _example_image(), "Describe this image in detail.")
    inputs = {
        k: (v.to(device, dtype) if k == "pixel_values" else v.to(device))
        for k, v in raw.items()
        if isinstance(v, torch.Tensor)
    }
    ids, pv, sizes = inputs["input_ids"], inputs["pixel_values"], inputs["target_sizes"]
    print(
        f"prompt {ids.shape[1]} tokens, {int((ids == 248056).sum())} image tokens, crops {sizes.tolist()}"
    )
    ref_vis, ref_logits, ref_gen = _real_hf_reference(inputs, n_new, dtype)

    t0 = time.time()
    model, _ = load_minicpm_v_vl_from_hf(MODEL_ID, device="cuda", dtype=dtype, load_processor=False)
    print(f"load: {time.time() - t0:.0f}s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    with torch.no_grad():
        vis = model.encode_images(pv, sizes).float().cpu()
        logits = model(ids, pv, sizes)[0].float().cpu()
        tf_ids = torch.cat([ids, torch.tensor([ref_gen], device=device)], dim=1)
        tf_logits = model(tf_ids, pv, sizes)[0, ids.shape[1] - 1 : -1].float().cpu()
    gen = model.generate(ids, pv, sizes, max_new_tokens=n_new)

    tag = f"[{dtype}]"
    vis_rel = ((vis - ref_vis).norm() / ref_vis.norm()).item()
    print(f"{tag} vision: rel diff {vis_rel:.3e}, max abs {(vis - ref_vis).abs().max().item():.3e}")
    rel = ((logits - ref_logits).norm() / ref_logits.norm()).item()
    text_pos = (ids[0] != model.image_token_id).cpu()
    agree = (logits.argmax(-1)[text_pos] == ref_logits.argmax(-1)[text_pos]).float().mean().item()
    print(
        f"{tag} prompt logits rel diff {rel:.3e}; text-position argmax agreement {agree:.4f}"
        f" over {int(text_pos.sum())} positions"
    )
    tf_agree = (tf_logits.argmax(-1) == torch.tensor(ref_gen)).float().mean().item()
    print(f"{tag} teacher-forced argmax agreement with HF greedy: {tf_agree:.4f}")
    print(f"{tag} HF  :", repr(processor.tokenizer.decode(ref_gen)))
    print(f"{tag} ours:", repr(processor.tokenizer.decode(gen)))
    print(f"{tag} identical greedy tokens: {gen == ref_gen[: len(gen)]} ({len(gen)} tokens)")

    assert vis_rel < 2e-2
    assert logits[-1].argmax() == ref_logits[-1].argmax()
    if gen != ref_gen[: len(gen)]:
        k = next(i for i, (a, b) in enumerate(zip(gen, ref_gen)) if a != b)
        row = tf_logits[k]
        gap = (row[gen[k]] - row[ref_gen[k]]).abs().item()
        print(f"{tag} greedy split at {k}: ours {gen[k]} vs HF {ref_gen[k]}, logit gap {gap:.3f}")
        assert gap < NEAR_TIE
    return model, ids, pv, sizes


@requires_gpu
def test_minicpm_v_real_checkpoint_matches_hf():
    model, ids, pv, sizes = _compare_real_checkpoint(torch.bfloat16)
    for bs in (8, 32):
        prompts = [(ids, pv, sizes)] * bs
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        outs = model.generate_batch(prompts, max_new_tokens=128)
        torch.cuda.synchronize()
        dt = time.time() - t0
        n_tok = sum(len(o) for o in outs)
        print(
            f"throughput bs={bs}: {n_tok / dt:.1f} tok/s ({n_tok} tokens, {dt:.1f}s incl. prefill),"
            f" peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB"
        )

    # What the model answers to the grounding prompts the evals could use (printed only).
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    eos = (248044, 248046)
    for q in (
        "Locate every red circle in the image with points, report their point coordinates in "
        'JSON format like this: {"point_2d": [x, y], "label": "red circle"}',
        "Please provide the bounding box coordinate of the region this sentence describes: "
        "<ref>red circle</ref>",
        "How many circles are there in the image?",
    ):
        raw = _inputs(processor, _example_image(), q)
        p = (
            raw["input_ids"].cuda(),
            raw["pixel_values"].cuda().to(torch.bfloat16),
            raw["target_sizes"].cuda(),
        )
        out = model.generate(*p, max_new_tokens=96, eos_token_ids=eos)
        print(f"grounding probe {q[:40]!r}: {processor.tokenizer.decode(out)!r}")


@requires_gpu
@pytest.mark.skipif(not os.environ.get("MINICPM_V_FP32_TEST"), reason="set MINICPM_V_FP32_TEST=1")
def test_minicpm_v_real_checkpoint_matches_hf_fp32():
    """fp32 on both sides: separates bf16 rounding from real mismatches."""
    _compare_real_checkpoint(torch.float32)
