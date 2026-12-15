"""
Parity tests for native multimodal **Qwen4-MoE** (:class:`~olmo_core.nn.vision.qwen4_vl.Qwen4VL`).

1. A tiny random HF ``Qwen4MoeForConditionalGeneration`` (hyper-connections, QSA indexer with a
   budget small enough that the selection is active, a PLE layer with an EOS in context, MoE, an
   image) converted through :func:`~olmo_core.nn.vision.qwen4_vl.load_qwen4_vl_from_hf`: logits
   must match HF's.
2. On the same tiny model, cached and batched greedy decoding must reproduce uncached decoding.
3. ``Qwen/Qwen4-35B-A3B`` (if in the local HF cache), in fp32: logits teacher-forced over HF's greedy
   continuation of a synthetic image prompt, and our cached greedy decode against HF's.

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


def _tiny(gate: str, device: torch.device, experts_per_tok: int = 2):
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
        num_experts_per_tok=experts_per_tok,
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
            # bf16-representable, and handed to the loader as bf16 like a real checkpoint, so a
            # conversion that does arithmetic in the checkpoint dtype (e.g. ``1 + w``) shows up.
            p.copy_(p.bfloat16().float())
    with tempfile.TemporaryDirectory() as tmp:
        hf.save_pretrained(tmp)  # config.json for the loader
        model, _ = load_qwen4_vl_from_hf(
            tmp,
            device=str(device),
            dtype=torch.float32,
            hf_state={
                k: v.bfloat16() if v.is_floating_point() else v for k, v in hf.state_dict().items()
            },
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
    # Every token uses all 8 experts. With top-2 routing, a random tiny model has router near-ties
    # (2nd/3rd logits 6e-5 apart) that the GPU linear-attention kernels' chunked-prefill vs
    # one-step-decode noise (~1e-4) flips, after which exact token equality no longer holds.
    # Routing doesn't touch the decode cache; the parity tests above cover top-2 routing.
    _, model = _tiny("sigmoid", device, experts_per_tok=8)
    ids, pix, grid = _image_prompt(device)
    prompts = [
        (ids, pix, grid),
        (ids[:, 16:], None, None),
        (torch.randint(8, 190, (1, 9), device=device), None, None),
    ]
    budgets = [24, 20, 28]

    # The random tiny model can emit the image token, which uncached decoding (re-running the
    # whole sequence) would then read as an image slot. Real checkpoints never emit it; keep the
    # image and vision-boundary tokens out of the argmax so both paths decode plain text.
    special = torch.tensor([IMAGE_TOKEN, VISION_START, VISION_END], device=device)

    def _mask_special(module, args, out):
        return out.index_fill(-1, special, float("-inf"))

    model.lm.lm_head.register_forward_hook(_mask_special)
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
def test_qwen4_35b_a3b_parity(monkeypatch):
    """
    fp32: HF's greedy continuation is teacher-forced through both models (the argmax must match at
    every position), and our cached greedy decode must equal HF's.
    """
    model_id = "Qwen/Qwen4-35B-A3B"
    if not _hf_cache_has(model_id):
        pytest.skip(f"{model_id} not in the local HF cache")
    from PIL import Image, ImageDraw
    from transformers import AutoProcessor
    from transformers.models.qwen4_moe import modeling_qwen4_moe as hfm

    import olmo_core.nn.moe.v2.routed_experts as routed
    from olmo_core.nn.vision.qwen4_vl import load_qwen4_vl_from_hf

    # torch grouped_mm and grouped_gemm are bf16-only: use the per-expert matmul loop.
    monkeypatch.setattr(routed, "USE_TORCH_GROUPED_MM", False)
    monkeypatch.setattr(routed, "grouped_gemm", None)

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
    ids = inputs["input_ids"]
    n_prompt, n_new = ids.shape[1], 32
    eos = (248044, 248046)

    # One model on the GPU at a time (each is ~140 GB in fp32): HF references first.
    hf = hfm.Qwen4MoeForConditionalGeneration.from_pretrained(model_id, dtype=torch.float32)
    hf = hf.to("cuda").eval()
    with torch.no_grad():
        hf_in = {k: v.to("cuda") for k, v in inputs.items() if torch.is_tensor(v)}
        seq = hf.generate(**hf_in, max_new_tokens=n_new, do_sample=False)[0].cpu()
        seq = seq[
            : n_prompt
            + next((i + 1 for i, t in enumerate(seq[n_prompt:].tolist()) if t in eos), n_new)
        ]
        hf_in["input_ids"] = seq[None].cuda()
        for k in ("attention_mask", "mm_token_type_ids"):
            if k in hf_in:
                pad = torch.zeros(1, len(seq) - n_prompt, dtype=hf_in[k].dtype, device="cuda")
                hf_in[k] = torch.cat([hf_in[k], pad + (1 if k == "attention_mask" else 0)], dim=1)
        ref = hf(**hf_in).logits[0, n_prompt - 1 : -1].float().cpu()
    del hf, hf_in
    torch.cuda.empty_cache()

    model, _ = load_qwen4_vl_from_hf(
        model_id, device="cuda", dtype=torch.float32, load_processor=False
    )
    pixels = inputs["pixel_values"].float()
    with torch.no_grad():
        out = model(seq[None], pixels, inputs["image_grid_thw"])[0, n_prompt - 1 : -1].float().cpu()
        gen = model.generate(
            ids, pixels, inputs["image_grid_thw"], max_new_tokens=n_new, eos_token_ids=eos
        )

    hf_gen = seq[n_prompt:].tolist()
    diff = (out - ref).abs().max().item()
    agree = (out.argmax(-1) == ref.argmax(-1)).float().mean().item()
    top2 = ref.topk(2, dim=-1).values
    print(
        f"{model_id} fp32 teacher-forced over {len(hf_gen)} tokens: max|diff| {diff:.2e} "
        f"(ref scale {ref.abs().max().item():.1f}), argmax agree {agree:.3f}, "
        f"min top1-top2 margin {(top2[:, 0] - top2[:, 1]).min().item():.3f}"
    )
    print(f"cached greedy == HF greedy: {gen == [t for t in hf_gen if t not in eos]}")
    # No bound on the logit difference: an fp32 MoE routing near-tie (8th/9th router logits
    # 1.6e-5 apart on one image token at layer 25) moves later logits by ~2 here. Layer-local
    # checks put the layers themselves at <=1e-5 (attention ~5e-8); the tiny test pins the math.
    # The same near-tie makes cached decoding and a full forward differ in kernel order, and so
    # pick different tokens from position 12 on, in HF as in ours. So compare like with like:
    # full forward against HF's full forward, cached greedy against HF's cached greedy.
    assert agree == 1.0
    assert gen == [t for t in hf_gen if t not in eos]
