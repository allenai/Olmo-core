"""
End-to-end parity tests for native multimodal **Qwen3.5-VL** in OLMo-core.

Loads a real HF ``Qwen3_5ForConditionalGeneration`` checkpoint into the OLMo-core
:class:`~olmo_core.nn.vision.qwen3_5_vl.Qwen3_5VL` and checks, on a synthetic image:

1. **Vision tower parity** — native merger output vs HF ``model.visual`` (exact).
2. **Full-forward logit parity** — last-token logits with the image present
   (per-token argmax must match; absolute logit diff is a loose sanity bound,
   since GatedDeltaNet FLA kernels accumulate fp32 noise that grows with depth).
3. **Generation parity** — greedy image→text matches HF exactly, or first differs at a
   near-tie (the two tokens' logits within ``NEAR_TIE``).

Parametrized over the dense Qwen3.5 / Qwen3.6 / Qwen3.8 VL checkpoints (0.8B / 2B
/ 4B / 9B / 27B; all share the ``Qwen3_5ForConditionalGeneration`` architecture)
and the ``-35B-A3B`` MoE checkpoints (``Qwen3_5MoeForConditionalGeneration``,
whose LM loads into the MoE-v2 model). Each case requires a GPU, the FLA kernels (GatedDeltaNet),
transformers with Qwen3.5
support, and the checkpoint present in the local HF cache; otherwise it skips
(no network downloads). Only one model is held on the GPU at a time — HF
references are captured first, then the HF weights move to CPU and are reused to
build the OLMo-core model — so peak GPU memory is ~1x the model. dtype is chosen
to fit (fp32 where possible, bf16 for the largest variants); a variant that
won't fit even in bf16 is skipped rather than OOMing.
"""

import os

import pytest
import torch

from olmo_core.testing.utils import requires_fla, requires_gpu

transformers = pytest.importorskip("transformers")

# Qwen3.5 / Qwen3.6 / Qwen3.8 vision-language checkpoints. The dense ones share
# ``Qwen3_5ForConditionalGeneration`` (``model_type: qwen3_5``); the ``-35B-A3B`` ones are
# ``Qwen3_5MoeForConditionalGeneration`` (``model_type: qwen3_5_moe``). Values are approximate
# parameter counts, used only to pick a dtype that fits the GPU.
MODEL_PARAMS = {
    "Qwen/Qwen3.5-0.8B": 0.8e9,
    "Qwen/Qwen3.5-2B": 2.0e9,
    "Qwen/Qwen3.5-4B": 4.0e9,
    "Qwen/Qwen3.5-9B": 9.0e9,
    "Qwen/Qwen3.5-27B": 27.0e9,
    "Qwen/Qwen3.6-27B": 27.0e9,
    "Qwen/Qwen3.8-27B": 27.0e9,
    "Qwen/Qwen3.5-35B-A3B": 35.0e9,
    "Qwen/Qwen3.6-35B-A3B": 35.0e9,
}
MODEL_IDS = list(MODEL_PARAMS)
# Largest logit gap between our and HF's greedy token at which a generation split counts as a tie.
NEAR_TIE = 0.1


def _has_qwen3_5_vl() -> bool:
    return hasattr(transformers, "Qwen3_5ForConditionalGeneration")


def _hf_cache_has(model_id: str) -> bool:
    suffix = "models--" + model_id.replace("/", "--")
    roots = [os.path.expanduser("~/.cache/huggingface/hub")]
    if (hf_home := os.environ.get("HF_HOME")) is not None:
        roots.append(os.path.join(hf_home, "hub"))
    return any(os.path.isdir(os.path.join(r, suffix)) for r in roots if r)


def _synthetic_image():
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (448, 448), "white")
    d = ImageDraw.Draw(img)
    d.ellipse([120, 120, 330, 330], fill="red")
    d.rectangle([40, 40, 120, 120], fill="blue")
    return img


def _pick_dtype_or_skip(model_id: str) -> torch.dtype:
    """Largest dtype whose single model copy fits free GPU memory (fp32 preferred).

    The test holds only one model on the GPU at a time, so we budget ~1.4x the
    raw weight size for activations/generation. ``pytest.skip`` if even bf16
    won't fit (e.g. 27B on a small GPU).
    """
    free, _ = torch.cuda.mem_get_info()
    params = MODEL_PARAMS[model_id]
    if params * 4 * 1.4 < free:
        return torch.float32
    if params * 2 * 1.4 < free:
        return torch.bfloat16
    pytest.skip(f"{model_id} too large for available GPU memory ({free / 1e9:.0f} GB free)")


def _build_inputs(processor, device):
    img = _synthetic_image()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": "Describe this image in one sentence."},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor(text=[text], images=[img], return_tensors="pt").to(device)


@requires_gpu
@requires_fla
@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_qwen3_5_vl_image_to_text_parity(model_id: str):
    if not _has_qwen3_5_vl():
        pytest.skip("transformers lacks Qwen3.5-VL support")
    if not _hf_cache_has(model_id):
        pytest.skip(f"{model_id} not in HF cache")

    from transformers import AutoConfig, AutoProcessor

    from olmo_core.nn.vision.qwen3_5_vl import load_qwen3_5_vl_from_hf

    device = torch.device("cuda")
    dtype = _pick_dtype_or_skip(model_id)
    is_fp32 = dtype == torch.float32
    # Vision parity runs both towers in float64 whatever the LM dtype (the towers are small, and
    # casting bf16/fp32 weights up is exact), so it isolates implementation differences from
    # rounding. It is relative (max abs diff / max abs value): the merger activations are
    # O(100s). Float64 agreement is ~4e-6 (Qwen3.5-35B-A3B on GPU; Qwen3.6-35B-A3B 6.7e-6
    # against transformers 5.27.1's tower on CPU).
    vis_rtol = 1e-4

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    inputs = _build_inputs(processor, device)
    pv = inputs["pixel_values"].to(dtype)
    gthw = inputs["image_grid_thw"]
    tok = processor.tokenizer
    eos = tuple(
        x for x in {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} if x is not None
    )

    # --- Capture HF references, then free the HF model so only one model is on
    #     the GPU at a time (lets the larger variants, e.g. 27B, fit). ---
    hf_cls = (
        transformers.Qwen3_5MoeForConditionalGeneration
        if AutoConfig.from_pretrained(model_id).model_type == "qwen3_5_moe"
        else transformers.Qwen3_5ForConditionalGeneration
    )
    hf = hf_cls.from_pretrained(model_id, torch_dtype=dtype)
    hf = hf.to(device).eval()
    try:
        with torch.inference_mode():
            visual = hf.model.visual.double()
            ref_vis = visual(pv.double(), grid_thw=gthw).pooler_output.double().cpu()
            visual.to(dtype)
            ref_logits = hf(**inputs).logits[0, -1].float().cpu()
            ref_gen = hf.generate(**inputs, max_new_tokens=40, do_sample=False)
        ref_text = tok.decode(
            ref_gen[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
    finally:
        # Keep HF weights on CPU (host RAM) so the loader can convert from them
        # without a second download, but free the GPU for the OLMo-core model.
        hf = hf.to("cpu")
        torch.cuda.empty_cache()

    model, _ = load_qwen3_5_vl_from_hf(model_id, device="cuda", dtype=dtype, hf_model=hf)
    del hf
    try:
        # (1) Vision tower parity (relative).
        with torch.inference_mode():
            vision = model.vision.double()
            our_vis = vision(pv.double(), gthw).double().cpu()
            vision.to(dtype)
        vis_rel = (ref_vis - our_vis).abs().max() / ref_vis.abs().max().clamp_min(1e-6)
        print(f"{model_id}: vision rel diff {vis_rel.item():.3g} (float64)")
        assert vis_rel.item() < vis_rtol, f"{model_id}: vision mismatch (rel={vis_rel.item():.3g})"

        # (2) Full-forward logit parity. Per-token argmax must match exactly; the
        #     absolute logit bound is an fp32-only sanity check (bf16 logits drift
        #     freely in magnitude, and exact generation below is the real signal).
        with torch.inference_mode():
            our_last = model(inputs["input_ids"], pv, gthw, logits_to_keep=1)[0, -1].float().cpu()
        n = min(ref_logits.shape[0], our_last.shape[0])
        assert int(ref_logits.argmax()) == int(our_last.argmax()), f"{model_id}: argmax mismatch"
        if is_fp32:
            drift = (ref_logits[:n] - our_last[:n]).abs().max().item()
            assert drift < 1.0, f"{model_id}: logit drift {drift:.3g}"

        # (3) Generation parity: exact string match, or a split at a near-tie.
        our_ids = model.generate(
            inputs["input_ids"], pv, gthw, max_new_tokens=40, eos_token_ids=eos
        )
        our_text = tok.decode(our_ids, skip_special_tokens=True).strip()
        if our_text != ref_text:
            # Greedy decoding may split at a near-tie: two tokens whose logits differ by less than
            # fp32 / kernel rounding. Allow that, and only that, at the first differing token.
            n0 = inputs["input_ids"].shape[1]
            hf_new = ref_gen[0, n0:].tolist()
            i = next(j for j, (a, b) in enumerate(zip(our_ids, hf_new)) if a != b)
            with torch.inference_mode():
                step = model(ref_gen[:, : n0 + i].to(device), pv, gthw, logits_to_keep=1)[0, -1]
            gap = (step[our_ids[i]] - step[hf_new[i]]).abs().item()
            print(f"{model_id}: generation splits at token {i}, logit gap {gap:.4f}")
            assert gap < NEAR_TIE, (
                f"{model_id}: ours={our_text!r} hf={ref_text!r} split at token {i} "
                f"with logit gap {gap:.3g}"
            )
    finally:
        del model
        torch.cuda.empty_cache()


def _tiny_vl(moe: bool, device: torch.device):
    """A random tiny :class:`Qwen3_5VL` (dense or MoE LM) built through the HF converters."""
    from olmo_core.config import DType
    from olmo_core.nn.attention import AttentionBackendName
    from olmo_core.nn.hf.convert import (
        convert_qwen3_5_moe_state_from_hf,
        convert_qwen3_5_state_from_hf,
    )
    from olmo_core.nn.moe.v2.qwen import build_qwen3_moe_config_from_hf_config
    from olmo_core.nn.transformer import TransformerConfig
    from olmo_core.nn.vision.qwen3_5_vl import (
        Qwen3_5VisionConfig,
        Qwen3_5VisionModel,
        Qwen3_5VL,
    )

    common = dict(
        vocab_size=128,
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
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    if moe:
        cfg = transformers.Qwen3_5MoeTextConfig(
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            **common,
        )
        hf = transformers.Qwen3_5MoeForCausalLM(cfg)
    else:
        cfg = transformers.Qwen3_5TextConfig(intermediate_size=128, **common)
        hf = transformers.Qwen3_5ForCausalLM(cfg)
    with torch.no_grad():
        for name, param in hf.named_parameters():
            param.normal_(0.0, 0.1 if "norm" in name else 0.05)
    if moe:
        lm = build_qwen3_moe_config_from_hf_config(
            cfg.to_dict(),
            attention_backend=AttentionBackendName.torch,
            dtype=DType.float32,
            router_aux_loss_weight=None,
        ).build(init_device="cpu")
        lm.load_state_dict(convert_qwen3_5_moe_state_from_hf(cfg, hf.state_dict()), strict=True)
    else:
        lm = TransformerConfig.qwen3_5_from_hf_config(
            cfg, attn_backend=AttentionBackendName.torch, dtype=DType.float32
        ).build(init_device="cpu")
        lm.load_state_dict(convert_qwen3_5_state_from_hf(cfg, hf.state_dict()), strict=True)

    vis_cfg = Qwen3_5VisionConfig(
        depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64
    )
    vision = Qwen3_5VisionModel(vis_cfg, init_device="cpu")
    with torch.no_grad():
        for param in vision.parameters():
            param.normal_(0.0, 0.05)
    model = Qwen3_5VL(
        vision,
        lm,
        image_token_id=100,
        vision_start_token_id=101,
        spatial_merge_size=2,
        head_dim=16,
        partial_rotary_factor=0.25,
        rope_theta=10_000_000,
        mrope_section=[1, 1, 0],
    )
    return model.to(device).eval(), vis_cfg


@requires_gpu
@requires_fla
@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
def test_qwen3_5_vl_cached_generation_matches_uncached(moe: bool):
    device = torch.device("cuda")
    model, vis_cfg = _tiny_vl(moe, device)
    # One 4x4-patch image (4 merged tokens) between text, so decoding continues after M-RoPE's
    # image positions.
    grid = torch.tensor([[1, 4, 4]], device=device)
    patch_dim = vis_cfg.in_channels * vis_cfg.temporal_patch_size * vis_cfg.patch_size**2
    pixel_values = torch.randn(16, patch_dim, device=device)
    ids = [5, 6, 7, 101, 100, 100, 100, 100, 102, 8, 9, 10, 11]
    input_ids = torch.tensor([ids], device=device)

    # A random model can emit the image/vision-marker ids; stop there so the uncached path never
    # re-reads a generated image token.
    kw = dict(max_new_tokens=32, eos_token_ids=(100, 101, 102))
    cached = model.generate(input_ids, pixel_values, grid, use_cache=True, **kw)
    uncached = model.generate(input_ids, pixel_values, grid, use_cache=False, **kw)
    print(f"cached decoding generated {len(cached)} tokens")
    assert cached == uncached
    # The module is unpatched afterwards and a second cached run starts from fresh state.
    assert model.generate(input_ids, pixel_values, grid, **kw) == cached


@requires_gpu
@requires_fla
@pytest.mark.parametrize("moe", [False, True], ids=["dense", "moe"])
def test_qwen3_5_vl_batched_generation_matches_single(moe: bool):
    device = torch.device("cuda")
    model, vis_cfg = _tiny_vl(moe, device)
    patch_dim = vis_cfg.in_channels * vis_cfg.temporal_patch_size * vis_cfg.patch_size**2
    torch.manual_seed(1)
    # Different prompt lengths, image sizes (4 and 8 merged tokens) and a text-only prompt, so
    # rows are left-padded by different amounts and continue from different M-RoPE positions.
    prompts = [
        (
            torch.tensor([[5, 6, 7, 101, 100, 100, 100, 100, 102, 8, 9, 10, 11]], device=device),
            torch.randn(16, patch_dim, device=device),
            torch.tensor([[1, 4, 4]], device=device),
        ),
        (torch.tensor([[12, 13, 14, 15, 16]], device=device), None, None),
        (
            torch.tensor([[17, 101] + [100] * 8 + [102, 18, 19]], device=device),
            torch.randn(32, patch_dim, device=device),
            torch.tensor([[1, 8, 4]], device=device),
        ),
    ]
    eos = (100, 101, 102)
    budgets = [32, 20, 28]
    batched = model.generate_batch(prompts, max_new_tokens=budgets, eos_token_ids=eos)
    for (ids, px, grid), budget, got in zip(prompts, budgets, batched):
        want = model.generate(
            ids, px, grid, max_new_tokens=budget, eos_token_ids=eos, use_cache=False
        )
        print(f"batched decoding generated {len(got)} tokens (budget {budget})")
        assert got == want
