"""
Parity tests for native **Nemotron-3 Nano Omni** (:mod:`olmo_core.nn.vision.nemotron_omni_vl`).

1. A tiny random HF ``NemotronH_Nano_Omni_Reasoning_V3`` (the checkpoint's own remote code: a
   2-block RADIO ViT, the pixel-shuffle projector and a 6-layer hybrid Mamba2 / MoE / attention LM
   with several Mamba2 chunks per prompt) loaded through
   :func:`~olmo_core.nn.vision.nemotron_omni_vl.load_nemotron_omni_vl_from_hf`: logits must match
   HF's (CPU, fp32).
2. On the same tiny model: cached greedy == uncached greedy, and batched == single-prompt.
3. ``nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16`` (GPU, bf16, if in the local HF cache)
   vs HF: vision features, next-token logits, 40-token greedy, in bf16 and fp32; plus bf16 decode
   throughput at batch 8 / 32. HF runs its torch Mamba2 path with two fixes so that it computes
   what its CUDA-kernel path does: the dt clamp at ``time_step_min`` is made inert, and the
   inter-chunk state recurrence, which the checkpoint's ``torch_forward`` reduces over the wrong
   axis (wrong for prompts longer than one 128-token chunk), is corrected. A third check runs HF's
   own CUDA-kernel Mamba2 path unpatched when ``mamba_ssm`` (triton ops) and ``causal_conv1d``
   are installed.

The HF reference needs the checkpoint's remote code and the C-RADIOv4-H code in the HF cache, and
``timm``; tests skip otherwise.
"""

import copy
import json
import os
import tempfile
import time

import pytest
import torch

from olmo_core.testing.utils import requires_gpu

transformers = pytest.importorskip("transformers")

MODEL_ID = "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16"
IMAGE_TOKEN, IMG_START, IMG_END = 18, 19, 20
EOS = 11
NEAR_TIE = 0.25  # bf16: largest logit gap at a greedy split that still counts as a tie


def _patch_remote_code(model_cls) -> None:
    """
    The checkpoint's ``modeling_nemotron_h.py`` calls ``create_causal_mask(input_embeds=...,
    cache_position=...)`` with a cache lacking the methods newer transformers expects, while also
    importing helpers that only exist from transformers 5.2 on; no released transformers runs it
    unmodified. Replace that call in the remote module (idempotently) with the explicit additive
    causal + key-padding mask it is meant to produce (the attention layers have no RoPE, sliding
    window or other masking).
    """
    import sys

    lm_cls = sys.modules[model_cls.__module__].NemotronHForCausalLM
    mod = sys.modules[lm_cls.__module__]
    _fix_remote_mamba_chunk_recurrence(mod)
    if getattr(mod.create_causal_mask, "_olmo_shim", False):
        return

    def create_causal_mask(
        config=None,
        input_embeds=None,
        inputs_embeds=None,
        attention_mask=None,
        cache_position=None,
        **kwargs,
    ):
        del config, kwargs
        x = input_embeds if input_embeds is not None else inputs_embeds
        bsz, q_len = x.shape[:2]
        past = int(cache_position[0]) if cache_position is not None else 0
        kv_len = past + q_len
        rows = torch.arange(q_len, device=x.device)[:, None] + past
        allowed = torch.arange(kv_len, device=x.device)[None, :] <= rows
        allowed = allowed[None, None].expand(bsz, 1, q_len, kv_len)
        if attention_mask is not None and attention_mask.ndim == 2:
            allowed = allowed & attention_mask[:, None, None, :kv_len].bool()
        mask = torch.zeros(allowed.shape, dtype=x.dtype, device=x.device)
        return mask.masked_fill(~allowed, torch.finfo(x.dtype).min)

    create_causal_mask._olmo_shim = True  # type: ignore[attr-defined]
    mod.create_causal_mask = create_causal_mask  # type: ignore[attr-defined]


# The inter-chunk recurrence in the checkpoint's ``NemotronHMamba2Mixer.torch_forward``.
# ``decay_chunk`` is ``(b, h, dest_chunk, src_chunk)``: summing over dim 2 (the destination) is
# wrong, the sum runs over the source chunks (dim 3), as in transformers' own Mamba2 / NemotronH.
_REMOTE_CHUNK_BUG = (
    "result = (decay_chunk[..., None, None] * states_permuted[:, :, None, ...]).sum(dim=2)"
)
_REMOTE_CHUNK_FIX = (
    "result = (decay_chunk[..., None, None] * states_permuted[:, :, None, ...]).sum(dim=3)"
)


def _fix_remote_mamba_chunk_recurrence(mod) -> None:
    """
    Fix the checkpoint's pure-torch Mamba2 scan (idempotently) so HF is a correct reference.

    ``torch_forward`` (used without the mamba-ssm / causal-conv1d kernels) reduces the inter-chunk
    state recurrence over the wrong axis, so for prompts longer than one chunk (128 tokens) every
    later chunk starts from a wrong state; heads that barely decay are off by up to 2x. HF's
    CUDA-kernel path (what vLLM runs) does not use this code. Patch the one line.
    """
    import inspect
    import textwrap

    mixer_cls = mod.NemotronHMamba2Mixer
    if getattr(mixer_cls.torch_forward, "_olmo_fixed", False):
        return
    src = textwrap.dedent(inspect.getsource(mixer_cls.torch_forward))
    assert src.count(_REMOTE_CHUNK_BUG) == 1, "remote Mamba2 torch_forward changed; re-check fix"
    namespace: dict = {}
    exec(
        compile(src.replace(_REMOTE_CHUNK_BUG, _REMOTE_CHUNK_FIX), mod.__file__, "exec"),
        mod.__dict__,
        namespace,
    )
    fixed = namespace["torch_forward"]
    fixed._olmo_fixed = True
    mixer_cls.torch_forward = fixed


def _restore_init_buffers(hf) -> None:
    """
    Re-create the HF vision tower's buffers that the checkpoint does not store.

    ``from_pretrained`` in transformers 5 builds the model on the meta device, so buffers that
    RADIO fills in ``__init__`` and that are absent from the checkpoint (e.g.
    ``radio_model.summary_idxs``) come out uninitialized and index out of range on GPU. Build the
    vision tower once on CPU with its normal init and copy those buffers over.
    """
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel

    with open(hf_hub_download(MODEL_ID, "model.safetensors.index.json")) as f:
        stored = set(json.load(f)["weight_map"])
    with torch.device("cpu"):
        fresh = AutoModel.from_config(hf.config.vision_config, trust_remote_code=True)
    fresh.radio_model.make_preprocessor_external()
    fresh_bufs = dict(fresh.named_buffers())
    for name, buf in list(hf.vision_model.named_buffers()):
        if f"vision_model.{name}" in stored or name not in fresh_bufs:
            continue
        module_name, _, attr = name.rpartition(".")
        module = hf.vision_model.get_submodule(module_name)
        src = fresh_bufs[name]
        dtype = buf.dtype if buf.is_floating_point() and src.is_floating_point() else src.dtype
        setattr(module, attr, src.to(device=buf.device, dtype=dtype))
    del fresh


def _remote_classes():
    """The checkpoint's remote-code config and model classes (HF cache only, no download)."""
    pytest.importorskip("timm")
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    try:
        cfg_cls = get_class_from_dynamic_module(
            "configuration.NemotronH_Nano_Omni_Reasoning_V3_Config", MODEL_ID
        )
        model_cls = get_class_from_dynamic_module(
            "modeling.NemotronH_Nano_Omni_Reasoning_V3", MODEL_ID
        )
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"remote code for {MODEL_ID} unavailable: {e}")
    _patch_remote_code(model_cls)
    return cfg_cls, model_cls


def _real_config() -> dict:
    from huggingface_hub import hf_hub_download

    try:
        path = hf_hub_download(MODEL_ID, "config.json")
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"{MODEL_ID} config unavailable: {e}")
    with open(path) as f:
        return json.load(f)


def _tiny_config(mamba_num_heads: int = 4, n_groups: int = 2) -> dict:
    cfg = _real_config()
    cfg = copy.deepcopy(cfg)
    cfg["sound_config"] = None
    cfg["projector_hidden_size"] = 64
    cfg["vit_hidden_size"] = 32
    cfg["torch_dtype"] = "float32"
    llm = cfg["llm_config"]
    llm.update(
        vocab_size=256,
        hidden_size=64,
        hybrid_override_pattern="MEM*EM",
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        mamba_num_heads=mamba_num_heads,
        mamba_head_dim=16,
        n_groups=n_groups,
        ssm_state_size=8,
        chunk_size=8,
        intermediate_size=32,
        moe_intermediate_size=32,
        moe_shared_expert_intermediate_size=48,
        n_routed_experts=8,
        num_experts_per_tok=2,
        # HF's CPU (torch) path clamps dt at time_step_min; keep that clamp inert so it matches the
        # kernel path (``time_step_limit``) that ours follows.
        time_step_min=1e-6,
        torch_dtype="float32",
    )
    vis = cfg["vision_config"]
    vis["torch_dtype"] = "float32"
    args = vis["args"]
    args.update(
        model="vit_tiny_patch16_224",
        model_kwargs={"embed_dim": 32, "depth": 2, "num_heads": 2},
        cpe_max_size=128,
        register_multiple=4,
        dtype="float32",
        teachers=[
            {"name": "a", "use_summary": True, "type": "x", "model": "x"},
            {"name": "b", "use_summary": False, "type": "x", "model": "x"},
        ],
    )
    return cfg


def _tiny_hf_model(cfg: dict):
    cfg_cls, model_cls = _remote_classes()
    torch.manual_seed(0)
    hf_cfg = cfg_cls(**{k: v for k, v in cfg.items() if k not in ("architectures", "auto_map")})
    hf_cfg._attn_implementation = "eager"
    hf_cfg.llm_config._attn_implementation = "eager"
    model = model_cls(hf_cfg).float().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("norm.weight", "norm1.weight", "norm2.weight", "mlp1.0.weight")):
                p.add_(0.1 * torch.randn_like(p))
            elif "pos_embed" in name or "cls_token" in name:
                p.normal_(0, 0.5)
        for mod in model.modules():
            if hasattr(mod, "e_score_correction_bias"):
                mod.e_score_correction_bias.normal_(0, 0.1)
            # HF's init makes D all ones and A_log / dt_bias follow fixed patterns, which would
            # hide a per-head mix-up; give every head its own values, as in a trained checkpoint.
            # A_log spans the real checkpoint's range (about -7.5 .. 7.5), so some heads barely
            # decay within a chunk and the inter-chunk state recurrence is actually exercised.
            if hasattr(mod, "A_log") and hasattr(mod, "D") and hasattr(mod, "dt_bias"):
                # dt = softplus(dt_bias) of about 0.1 .. 1.3 and a small D skip keep the SSM state
                # (not the skip) dominant in the mixer output.
                mod.D.copy_(torch.rand_like(mod.D) * 0.2)
                mod.A_log.copy_(torch.empty_like(mod.A_log).uniform_(-7.0, 1.5))
                mod.dt_bias.copy_(torch.empty_like(mod.dt_bias).uniform_(-2.0, 1.0))

    _hf_vision_in_fp32(model)
    return model


def _hf_vision_in_fp32(model) -> None:
    """
    HF's ``_extract_feature_single`` casts the pixels to the vision config's dtype (bf16 in the
    checkpoint) and the ViT features to bf16 before the projector, and the wrapper keeps the
    vision tower and projector in bf16 even when loaded in fp32; run all of it in fp32.
    """
    model.float()
    patch_size = model.vision_model.radio_model.model.patch_generator.patch_size

    def _extract(pixel_values):
        vit = model.vision_model(pixel_values.float()).features
        B, _, H, W = pixel_values.shape
        vit = vit.reshape(B, H // patch_size, W // patch_size, -1)
        vit = model.pixel_shuffle(vit, scale_factor=model.downsample_ratio)
        return model.mlp1(vit.reshape(B, -1, vit.shape[-1]))

    model._extract_feature_single = _extract


def _ours_from_hf(cfg: dict, hf_model, dtype=torch.float32, device="cpu"):
    from olmo_core.nn.vision.nemotron_omni_vl import load_nemotron_omni_vl_from_hf

    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(cfg, f)
        model, _ = load_nemotron_omni_vl_from_hf(
            d, device=device, dtype=dtype, hf_state=hf_model.state_dict(), load_processor=False
        )
    return model


def _prompt(n_img_tokens: int, n_text: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    text = torch.randint(30, 256, (n_text,), generator=g).tolist()
    ids = text[:3] + [IMG_START] + [IMAGE_TOKEN] * n_img_tokens + [IMG_END] + text[3:]
    return torch.tensor([ids])


def _image(h: int, w: int, seed: int) -> torch.Tensor:
    return torch.randn(1, 3, h, w, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize(
    "mamba_num_heads, n_groups",
    [(4, 1), (4, 2), (4, 4), (16, 8)],
    ids=["g1", "g2", "g4", "h16g8"],
)
def test_nemotron_omni_tiny_logits_match_hf(mamba_num_heads, n_groups):
    cfg = _tiny_config(mamba_num_heads=mamba_num_heads, n_groups=n_groups)
    hf = _tiny_hf_model(cfg)
    ours = _ours_from_hf(cfg, hf)

    pixel_values = _image(64, 96, 0)  # 4 x 6 patches -> 6 image tokens
    ids = _prompt(6, 40, 1)  # 48 tokens: 6 Mamba2 chunks of 8
    with torch.no_grad():
        ref_vis = hf.extract_feature(pixel_values)
        vis = ours.encode_images(pixel_values)
        torch.testing.assert_close(
            vis, ref_vis.reshape(-1, ref_vis.shape[-1]), atol=1e-5, rtol=1e-4
        )

        # Each Mamba2 mixer's own output too: the mixers move the tiny model's logits little.
        hf_mix: list = []
        our_mix: list = []
        hooks = [
            layer.mixer.register_forward_hook(lambda m, a, o: hf_mix.append(o.detach()))
            for layer in hf.language_model.backbone.layers
            if layer.block_type == "mamba"
        ]
        hooks += [
            m.register_forward_hook(lambda m, a, o: our_mix.append(o.detach()))
            for block in ours.lm.blocks.values()
            for m in block.modules()
            if type(m).__name__ == "NemotronMamba2Mixer"
        ]
        ref = hf(
            pixel_values=pixel_values,
            input_ids=ids,
            image_flags=torch.ones(1, 1, dtype=torch.long),
        ).logits
        out = ours(ids, pixel_values)
        for h in hooks:
            h.remove()
    diff = (out - ref).abs()
    mix_rel = [((o - r).norm() / r.norm()).item() for r, o in zip(hf_mix, our_mix)]
    print(f"tiny logits: max abs diff {diff.max().item():.3e}, mean {diff.mean().item():.3e}")
    print("tiny Mamba2 mixer rel diffs:", [f"{v:.1e}" for v in mix_rel])
    assert len(mix_rel) == len(hf_mix) > 0
    assert max(mix_rel) < 1e-5
    assert diff.max().item() < 1e-4
    assert torch.equal(out.argmax(-1), ref.argmax(-1))


def test_nemotron_omni_tiny_cached_and_batched_match_uncached():
    cfg = _tiny_config()
    hf = _tiny_hf_model(cfg)
    ours = _ours_from_hf(cfg, hf)

    prompts = [
        (_prompt(6, 40, 1), _image(64, 96, 0)),
        (_prompt(4, 13, 2), _image(64, 64, 3)),
        (_prompt(9, 21, 4), [_image(96, 96, 5)[0]]),
    ]
    budgets = [12, 5, 9]
    uncached = [
        ours.generate(ids, pv, max_new_tokens=b, use_cache=False)
        for (ids, pv), b in zip(prompts, budgets)
    ]
    cached = [
        ours.generate(ids, pv, max_new_tokens=b, use_cache=True)
        for (ids, pv), b in zip(prompts, budgets)
    ]
    batched = ours.generate_batch(prompts, max_new_tokens=budgets)
    as_dicts = ours.generate_batch(
        [
            {"input_ids": ids, "attention_mask": torch.ones_like(ids), "pixel_values": pv}
            for ids, pv in prompts
        ],
        max_new_tokens=budgets,
    )
    assert cached == uncached
    assert batched == uncached
    assert as_dicts == uncached
    assert [len(t) for t in uncached] == budgets


def test_nemotron_omni_tiny_hf_greedy_matches():
    """Our cached greedy decode against HF's own ``generate`` (with its hybrid cache)."""
    cfg = _tiny_config()
    hf = _tiny_hf_model(cfg)
    ours = _ours_from_hf(cfg, hf)
    ids, pv = _prompt(6, 40, 1), _image(64, 96, 0)
    with torch.no_grad():
        ref = hf.generate(
            pixel_values=pv,
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=16,
            do_sample=False,
            eos_token_id=None,
            pad_token_id=0,
        )
    ref_new = ref[0].tolist()
    if len(ref_new) > 16:  # some transformers versions return prompt + new tokens
        ref_new = ref_new[ids.shape[1] :]
    assert ours.generate(ids, pv, max_new_tokens=16) == ref_new


# ---------------------------------------------------------------------------
# Real checkpoint (GPU)
# ---------------------------------------------------------------------------


def _hf_cache_has_weights() -> bool:
    from huggingface_hub import try_to_load_from_cache

    p = try_to_load_from_cache(MODEL_ID, "model.safetensors.index.json")
    return isinstance(p, str)


def _example_image():
    from huggingface_hub import hf_hub_download
    from PIL import Image

    return Image.open(hf_hub_download(MODEL_ID, "media/example1a.jpeg")).convert("RGB")


def _inputs(processor, image, question: str):
    chat = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": question}],
        }
    ]
    text = processor.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return processor(text=[text], images=[image], return_tensors="pt")


def _use_installed_mamba_kernels() -> None:
    """
    Point transformers' kernel loader at the installed ``mamba_ssm`` / ``causal_conv1d`` packages.

    transformers 5.22's ``lazy_load_kernel`` only knows hub kernels and has no entry for these two,
    so HF's remote code never takes its CUDA-kernel Mamba2 path on its own. Only mamba_ssm's
    triton ops are needed: its package ``__init__`` (which imports the compiled selective-scan
    extension) is bypassed, so mamba_ssm can be installed with ``MAMBA_SKIP_CUDA_BUILD=TRUE``.
    """
    import importlib
    import importlib.util
    import sys
    import types

    try:
        import causal_conv1d
        from causal_conv1d import causal_conv1d_fn, causal_conv1d_update  # noqa: F401

        spec = importlib.util.find_spec("mamba_ssm")
        assert spec is not None and spec.submodule_search_locations
        if "mamba_ssm" not in sys.modules:
            stub = types.ModuleType("mamba_ssm")
            stub.__path__ = list(spec.submodule_search_locations)
            sys.modules["mamba_ssm"] = stub
        sst = importlib.import_module("mamba_ssm.ops.triton.selective_state_update")
        ssd = importlib.import_module("mamba_ssm.ops.triton.ssd_combined")
        # transformers resolves each op as a top-level attribute first; set them explicitly so
        # the lookup does not depend on submodule attributes being attached to the package.
        mamba_ssm = types.ModuleType("mamba_ssm_triton_ops")
        mamba_ssm.selective_state_update = sst.selective_state_update  # type: ignore[attr-defined]
        mamba_ssm.mamba_chunk_scan_combined = ssd.mamba_chunk_scan_combined  # type: ignore[attr-defined]
        mamba_ssm.mamba_split_conv1d_scan_combined = ssd.mamba_split_conv1d_scan_combined  # type: ignore[attr-defined]
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"mamba_ssm / causal_conv1d kernels unavailable: {e}")
    from transformers.integrations import hub_kernels

    hub_kernels._KERNEL_MODULE_MAPPING["causal-conv1d"] = causal_conv1d
    hub_kernels._KERNEL_MODULE_MAPPING["mamba-ssm"] = mamba_ssm


def _real_hf_reference(ids, pv, n_new: int, dtype: torch.dtype, kernel_path: bool = False):
    """
    HF's vision features, prompt logits and ``n_new``-token greedy continuation (model freed after).

    With ``kernel_path`` HF runs its CUDA-kernel Mamba2 path unpatched. Otherwise it runs its torch
    Mamba2 path, which clamps dt at ``time_step_min`` (0.001) where the kernel path (and ours) uses
    ``time_step_limit`` = (0, 1e30), i.e. no clamp; that clamp is made inert.
    """
    import sys

    from transformers import AutoModel

    if kernel_path:
        _use_installed_mamba_kernels()
    hf = (
        AutoModel.from_pretrained(
            MODEL_ID, trust_remote_code=True, torch_dtype=dtype, attn_implementation="eager"
        )
        .to("cuda")
        .eval()
    )
    _patch_remote_code(type(hf))
    _restore_init_buffers(hf)
    if dtype == torch.float32:
        _hf_vision_in_fp32(hf)
    if not kernel_path:
        n_mixers = 0
        for m in hf.language_model.modules():
            if hasattr(m, "time_step_min") and hasattr(m, "time_step_limit"):
                m.time_step_min = 0.0
                n_mixers += 1
        assert n_mixers > 0
    # The config asks for flash_attention_2 and the top-level wrapper accepts only eager or
    # flash: load eager (non-flash RADIO attention), then switch the LLM to sdpa with the shim's
    # explicit mask.
    hf.config.llm_config._attn_implementation = "sdpa"
    hf.language_model.config._attn_implementation = "sdpa"
    lm_mod = sys.modules[type(hf.language_model).__module__]
    fast = getattr(lm_mod, "is_fast_path_available", None)
    print(f"HF {dtype}, mamba fast path: {fast}")
    if kernel_path and not fast:
        from transformers.integrations import hub_kernels

        names = (
            "selective_state_update",
            "mamba_chunk_scan_combined",
            "mamba_split_conv1d_scan_combined",
            "causal_conv1d_fn",
            "causal_conv1d_update",
        )
        print({n: getattr(lm_mod, n, "<absent>") is not None for n in names})
        print({k: type(v).__name__ for k, v in hub_kernels._KERNEL_MODULE_MAPPING.items()})
    assert bool(fast) == kernel_path
    with torch.no_grad():
        ref_vis = hf.extract_feature(pv).float().cpu()
        ref_logits = (
            hf(pixel_values=pv, input_ids=ids, image_flags=torch.ones(1, 1, dtype=torch.long))
            .logits[0]
            .float()
            .cpu()
        )
        ref_gen = hf.generate(
            pixel_values=pv,
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=n_new,
            do_sample=False,
            eos_token_id=None,
        )[0].tolist()
    if len(ref_gen) > n_new:
        ref_gen = ref_gen[ids.shape[1] :]
    del hf
    torch.cuda.empty_cache()
    return ref_vis, ref_logits, ref_gen


def _compare_real_checkpoint(dtype: torch.dtype, kernel_path: bool = False, n_new: int = 40):
    """Run HF then ours on the checkpoint's example image; print and check parity; return ours."""
    if not _hf_cache_has_weights():
        pytest.skip(f"{MODEL_ID} weights not in the HF cache")
    from transformers import AutoProcessor

    from olmo_core.nn.vision.nemotron_omni_vl import load_nemotron_omni_vl_from_hf

    device = torch.device("cuda")
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    inputs = _inputs(processor, _example_image(), "Describe this image in detail.")
    ids = inputs["input_ids"].to(device)
    pv = inputs["pixel_values"].to(device, dtype)
    ref_vis, ref_logits, ref_gen = _real_hf_reference(ids, pv, n_new, dtype, kernel_path)

    t0 = time.time()
    model, _ = load_nemotron_omni_vl_from_hf(
        MODEL_ID, device="cuda", dtype=dtype, load_processor=False
    )
    print(f"load: {time.time() - t0:.0f}s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    with torch.no_grad():
        vis = model.encode_images(pv).float().cpu()
        logits = model(ids, pv)[0].float().cpu()
        # Teacher-forced over HF's continuation.
        tf_ids = torch.cat([ids, torch.tensor([ref_gen], device=device)], dim=1)
        tf_logits = model(tf_ids, pv)[0, ids.shape[1] - 1 : -1].float().cpu()
    gen = model.generate(ids, pv, max_new_tokens=n_new)

    tag = f"[{dtype}{', HF kernel path' if kernel_path else ''}]"
    vis_rel = ((vis - ref_vis).norm() / ref_vis.norm()).item()
    print(f"{tag} vision: rel diff {vis_rel:.3e}, max abs {(vis - ref_vis).abs().max().item():.3e}")
    last = (logits[-1] - ref_logits[-1]).abs()
    print(f"{tag} last-token logits: max abs diff {last.max().item():.4f}")
    agree = (logits.argmax(-1) == ref_logits.argmax(-1)).float().mean().item()
    print(f"{tag} prompt argmax agreement {agree:.4f} over {logits.shape[0]} positions")
    # Positions whose input is an <image> placeholder predict nothing meaningful (flat logits).
    text_pos = (ids[0] != IMAGE_TOKEN).cpu()
    text_agree = (
        (logits.argmax(-1)[text_pos] == ref_logits.argmax(-1)[text_pos]).float().mean().item()
    )
    rel_text = (
        (logits[text_pos] - ref_logits[text_pos]).norm() / ref_logits[text_pos].norm()
    ).item()
    print(
        f"{tag} text-position argmax agreement {text_agree:.4f} over {int(text_pos.sum())}"
        f" positions, text-position logits rel diff {rel_text:.3e}"
    )
    tf_agree = (tf_logits.argmax(-1) == torch.tensor(ref_gen)).float().mean().item()
    print(f"{tag} teacher-forced argmax agreement with HF greedy: {tf_agree:.4f}")
    print(f"{tag} HF  :", processor.tokenizer.decode(ref_gen))
    print(f"{tag} ours:", processor.tokenizer.decode(gen))

    assert vis_rel < 2e-2
    assert logits[-1].argmax() == ref_logits[-1].argmax()
    if gen != ref_gen[: len(gen)]:
        k = next(i for i, (a, b) in enumerate(zip(gen, ref_gen)) if a != b)
        row = tf_logits[k]
        gap = (row[gen[k]] - row[ref_gen[k]]).abs().item()
        print(f"{tag} greedy split at {k}: ours {gen[k]} vs HF {ref_gen[k]}, logit gap {gap:.3f}")
        assert gap < NEAR_TIE
    return model, ids, pv


@requires_gpu
def test_nemotron_omni_real_checkpoint_matches_hf():
    model, ids, pv = _compare_real_checkpoint(torch.bfloat16)

    # --- Throughput (bf16) ---
    for bs in (8, 32):
        prompts = [(ids, pv)] * bs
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
def test_nemotron_omni_real_checkpoint_matches_hf_fp32():
    """fp32 on both sides: separates bf16 rounding from real mismatches."""
    _compare_real_checkpoint(torch.float32)


@requires_gpu
def test_nemotron_omni_real_checkpoint_matches_hf_kernel_path():
    """bf16 vs HF's own CUDA-kernel Mamba2 path, unpatched (needs mamba_ssm + causal_conv1d)."""
    _compare_real_checkpoint(torch.bfloat16, kernel_path=True)
