"""
End-to-end generation test for the HF Molmo2 → :class:`MultimodalLM` converter.

Loads Molmo2-4B from the local HF cache, converts its weights with our loader,
then performs a short greedy-decode run on a synthetic image to verify that:

1. Both the HF reference model and our model produce **identical** token IDs
   for the first :data:`_N_TOKENS` decode steps.
2. The decoded text is non-empty, contains ASCII letters, and matches between
   the two models — demonstrating that the full vision+connector+LM pipeline
   works end-to-end without :mod:`torchvision`.

The test uses a **PIL-based preprocessor** that replaces the torchvision resize
in :class:`Molmo2ImageProcessor` with :meth:`PIL.Image.Image.resize`.  The
image is a tiny synthetic gradient (no network access needed).  Because both
the HF and our models receive the same pre-normalised patch tensors, any
difference in generated token IDs is a real bug in the converter.

Auto-skips if ``allenai/Molmo2-4B`` is not in the local HF cache.
"""

import numpy as np
import pytest
import torch
from PIL import Image

from olmo_core.nn.vision import MultimodalLM
from olmo_core.nn.vision.molmo2_loader import (
    molmo2_config_from_hf_config,
    molmo2_hf_state_dict_to_multimodal_lm,
    retie_word_embeddings,
)
from olmo_core.nn.vision.molmo2_tokens import IM_COL_ID as _IM_COL_ID
from olmo_core.nn.vision.molmo2_tokens import IM_END_ID as _IM_END_ID
from olmo_core.nn.vision.molmo2_tokens import IM_PATCH_ID as _IM_PATCH_ID
from olmo_core.nn.vision.molmo2_tokens import IM_START_ID as _IM_START_ID
from olmo_core.nn.vision.molmo2_tokens import (
    IMAGE_PLACEHOLDER_ID as _IMAGE_PLACEHOLDER_ID,
)
from olmo_core.nn.vision.molmo2_tokens import (
    LOW_RES_IM_START_ID as _LOW_RES_IM_START_ID,
)
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds
from olmo_core.testing import requires_gpu

from ._molmo2_common import _hf_cache_has, _load_hf  # noqa: F401

transformers = pytest.importorskip("transformers")

# Only test the smallest variant to keep peak memory reasonable.
_MODEL_ID = "allenai/Molmo2-4B"

# How many tokens to decode (enough to see structure, small enough to be fast).
_N_TOKENS = 8

# ──────────────────────────── preprocessor constants ────────────────────────
# Taken from Molmo2-4B preprocessor_config.json.  Fixed across all Molmo2
# variants that use the SigLIP2-SO400M/14 vision encoder.
_PATCH_SIZE = 14
_IMAGE_SIZE = 378  # 27 × 27 patches per crop
_POOL_H = 2
_POOL_W = 2
# After 2×2 pooling over 27 patches with ceil-padding:
#   ceil(27/2) = 14  → 14×14 = 196 low-res image tokens
_GRID_H = 14
_GRID_W = 14

# ────────────────────────────── helpers ─────────────────────────────────────


def _arange_for_pooling(idx_arr: np.ndarray, pool_h: int, pool_w: int) -> np.ndarray:
    """Pad *idx_arr* to be divisible by pool dims, then return ``(ph, pw, pool_h*pool_w)``
    pooling indices. Mirrors the ``arange_for_pooling`` function in
    ``image_processing_molmo2.py`` but uses plain NumPy instead of einops."""
    h, w = idx_arr.shape
    h_pad = pool_h * ((h + pool_h - 1) // pool_h) - h
    w_pad = pool_w * ((w + pool_w - 1) // pool_w) - w
    idx_arr = np.pad(
        idx_arr,
        [[h_pad // 2, (h_pad + 1) // 2], [w_pad // 2, (w_pad + 1) // 2]],
        mode="constant",
        constant_values=-1,
    )
    ph = (h + pool_h - 1) // pool_h
    pw = (w + pool_w - 1) // pool_w
    # einops "(h dh) (w dw) -> h w (dh dw)" equivalent:
    idx_arr = idx_arr.reshape(ph, pool_h, pw, pool_w).transpose(0, 2, 1, 3)
    return idx_arr.reshape(ph, pw, pool_h * pool_w)


def _preprocess_image_pil(pil_img: Image.Image, dtype: torch.dtype, device: torch.device):
    """Single-crop (global-view-only) Molmo2 image preprocessing using PIL.

    Replaces ``Molmo2ImageProcessor`` (which requires torchvision for resize)
    with a pure-PIL implementation for the common square 378×378 case.

    :returns:
        ``(pixel_values_hf, images_ours, pooling_idx, image_grids, image_num_crops)``

        * ``pixel_values_hf``  – shape ``(1, 729, 588)``, spatial-first, for HF.
        * ``images_ours``      – shape ``(1, 1, 729, 588)``, C-first, for ours.
        * ``pooling_idx``      – shape ``(1, 196, 4)``, patch indices.
        * ``image_grids``      – shape ``(1, 4)`` = ``[[14, 14, 0, 0]]``.
        * ``image_num_crops``  – shape ``(1,)`` = ``[1]``.
    """
    img = pil_img.convert("RGB").resize((_IMAGE_SIZE, _IMAGE_SIZE), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    # SigLIP2 normalise: (pixel − 0.5) / 0.5
    arr = (arr - 0.5) / 0.5  # (378, 378, 3)

    h_p = _IMAGE_SIZE // _PATCH_SIZE  # 27
    w_p = _IMAGE_SIZE // _PATCH_SIZE  # 27

    # Reshape to (h_p, w_p, kH, kW, C) — layout shared by both orderings.
    arr5 = arr.reshape(h_p, _PATCH_SIZE, w_p, _PATCH_SIZE, 3).transpose(0, 2, 1, 3, 4)

    # HF expects spatial-first: flatten kH, kW, C → (n, kH·kW·C)
    patches_sf = arr5.reshape(h_p * w_p, _PATCH_SIZE * _PATCH_SIZE * 3)

    # Ours expects C-first: (h_p, w_p, C, kH, kW) → flatten → (n, C·kH·kW)
    patches_cf = arr5.transpose(0, 1, 4, 2, 3).reshape(h_p * w_p, 3 * _PATCH_SIZE * _PATCH_SIZE)

    # Pooling indices: 27×27 → 14×14, each group covers 4 original patches.
    idx_arr = np.arange(h_p * w_p, dtype=np.int32).reshape(h_p, w_p)
    pool_idx = _arange_for_pooling(idx_arr, _POOL_H, _POOL_W)  # (14, 14, 4)
    pooling_idx = pool_idx.reshape(-1, _POOL_H * _POOL_W)  # (196, 4)

    def _ft(a: np.ndarray) -> torch.Tensor:
        """Float tensor (patches)."""
        return torch.from_numpy(a).to(dtype=dtype, device=device)

    def _it(a: np.ndarray) -> torch.Tensor:
        """Integer index tensor."""
        return torch.from_numpy(a.astype(np.int64)).to(device=device)

    pixel_values_hf = _ft(patches_sf[np.newaxis])  # (1, 729, 588)
    images_ours = _ft(patches_cf[np.newaxis, np.newaxis])  # (1, 1, 729, 588)
    pooling_idx_t = _it(pooling_idx).unsqueeze(0)  # (1, 196, 4) int64
    image_grids = torch.tensor([[_GRID_H, _GRID_W, 0, 0]], dtype=torch.long, device=device)
    image_num_crops = torch.tensor([1], dtype=torch.long, device=device)

    return pixel_values_hf, images_ours, pooling_idx_t, image_grids, image_num_crops


def _build_image_token_ids() -> list:
    """Return the expanded image token ID sequence for one global-only crop.

    Structure:
    ``<low_res_im_start>``  ``(``_GRID_W_ × ``<im_patch>`` + ``<im_col>``) × _GRID_H_``
    ``<im_end>``  ``<im_start>`` ``<im_end>``

    This produces exactly ``_GRID_H * _GRID_W = 196`` ``<im_patch>`` tokens and
    exactly **two** ``<im_end>`` tokens (required by ``build_batched_images``).
    """
    tokens: list = [_LOW_RES_IM_START_ID]
    for _ in range(_GRID_H):
        tokens += [_IM_PATCH_ID] * _GRID_W
        tokens += [_IM_COL_ID]
    tokens += [_IM_END_ID, _IM_START_ID, _IM_END_ID]
    return tokens


def _build_input_ids(tok, image_tokens: list, device: torch.device) -> torch.Tensor:
    """Build ``input_ids`` for an image + short question.

    Uses the tokenizer's chat template, then replaces the ``<|image|>``
    placeholder token with the full expanded image token sequence.
    """
    text = tok.apply_chat_template(
        [{"role": "user", "content": "<|image|>What colors do you see?"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids: list = tok.encode(text, add_special_tokens=False)

    # Splice the image tokens in place of the <|image|> placeholder.
    try:
        img_pos = ids.index(_IMAGE_PLACEHOLDER_ID)
    except ValueError as exc:
        raise RuntimeError(
            f"<|image|> placeholder (ID {_IMAGE_PLACEHOLDER_ID}) not found in tokenised "
            f"prompt. ids={ids[:10]}…"
        ) from exc
    ids = ids[:img_pos] + image_tokens + ids[img_pos + 1 :]
    return torch.tensor([ids], dtype=torch.long, device=device)


def _greedy_decode(model_fn, input_ids: torch.Tensor, n_tokens: int) -> list:
    """Run a manual greedy-decode loop for *n_tokens* steps.

    *model_fn* must accept ``input_ids`` as its first positional argument and
    return a logits tensor of shape ``(B, S, V)``.  All extra keyword
    arguments (e.g., image tensors) are closed over inside *model_fn*.
    """
    gen_ids = input_ids.clone()
    generated: list = []
    with torch.inference_mode():
        for _ in range(n_tokens):
            logits = model_fn(gen_ids)
            next_id = int(logits[0, -1].argmax().item())
            generated.append(next_id)
            gen_ids = torch.cat(
                [gen_ids, torch.tensor([[next_id]], dtype=torch.long, device=gen_ids.device)],
                dim=1,
            )
    return generated


# ─────────────────────────────── test ───────────────────────────────────────


@requires_gpu
def test_molmo2_generation_parity():
    """Convert HF Molmo2-4B weights, then greedy-decode a synthetic image+question
    and verify our model's output tokens match the HF reference exactly.

    The test image is a small synthetic RGB gradient (no internet access needed).
    Both models receive identical preprocessed patches — HF in spatial-first
    order, ours in C-first order — so any token mismatch indicates a real
    converter or forward-pass bug.
    """
    if not _hf_cache_has(_MODEL_ID):
        pytest.skip(f"{_MODEL_ID} not in HF cache")

    device = torch.device("cuda")
    dtype = torch.bfloat16

    # ── Load HF model ────────────────────────────────────────────────────────
    from transformers import AutoTokenizer

    hf = _load_hf(_MODEL_ID)
    try:
        tok = AutoTokenizer.from_pretrained(
            _MODEL_ID, trust_remote_code=True, local_files_only=True
        )
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Could not load tokenizer for {_MODEL_ID}: {e}")

    # ── Build our model from converted weights ────────────────────────────────
    cfg = molmo2_config_from_hf_config(hf.config)
    converted = molmo2_hf_state_dict_to_multimodal_lm(hf.state_dict(), cfg)
    ours = MultimodalLM(cfg, init_device="meta")
    ours.to_empty(device=torch.device("cpu"))
    missing, unexpected = ours.load_state_dict(converted, strict=False)
    retie_word_embeddings(ours)  # `to_empty` breaks the tied-embedding share (Molmo2-4B)
    del converted
    param_keys = {k for k, _ in ours.named_parameters()}
    assert not (
        set(missing) & param_keys
    ), f"Missing params: {sorted(set(missing) & param_keys)[:5]}"
    assert not (
        set(unexpected) & param_keys
    ), f"Unexpected params: {sorted(set(unexpected) & param_keys)[:5]}"

    hf = hf.to(device=device, dtype=dtype).eval()
    ours = ours.to(device=device, dtype=dtype).eval()

    # ── Synthetic test image: 64×64 RGB gradient, PIL-preprocessed ───────────
    np.random.seed(42)
    gradient = np.zeros((64, 64, 3), dtype=np.uint8)
    gradient[:, :, 0] = np.linspace(0, 255, 64, dtype=np.uint8)  # red ramp
    gradient[:, :, 1] = np.linspace(0, 200, 64, dtype=np.uint8)[np.newaxis, :].T  # green ramp
    gradient[:, :, 2] = 100  # flat blue
    pil_img = Image.fromarray(gradient)

    pixel_values_hf, images_ours, pooling_idx, image_grids, image_num_crops = _preprocess_image_pil(
        pil_img, dtype=dtype, device=device
    )

    # ── Build shared input_ids ────────────────────────────────────────────────
    image_tokens = _build_image_token_ids()
    input_ids = _build_input_ids(tok, image_tokens, device=device)

    # Sanity: correct number of <im_patch> and <im_end> tokens
    n_im_patch = (input_ids == _IM_PATCH_ID).sum().item()
    n_im_end = (input_ids == _IM_END_ID).sum().item()
    assert (
        n_im_patch == _GRID_H * _GRID_W
    ), f"Expected {_GRID_H * _GRID_W} <im_patch> tokens, got {n_im_patch}"
    assert n_im_end == 2, f"Expected 2 <im_end> tokens, got {n_im_end}"

    # ── HF greedy decode ─────────────────────────────────────────────────────
    def _hf_fn(ids: torch.Tensor) -> torch.Tensor:
        out = hf(
            input_ids=ids,
            pixel_values=pixel_values_hf,
            image_token_pooling=pooling_idx.squeeze(0),  # HF expects (n_pooled, pool_k)
            image_grids=image_grids,
            image_num_crops=image_num_crops,
            use_cache=False,
        )
        return out.logits

    hf_tokens = _greedy_decode(_hf_fn, input_ids, _N_TOKENS)

    # ── Our greedy decode ─────────────────────────────────────────────────────
    def _our_fn(ids: torch.Tensor) -> torch.Tensor:
        return ours(
            input_ids=ids,
            images=images_ours,
            pooled_patches_idx=pooling_idx,
        )

    our_tokens = _greedy_decode(_our_fn, input_ids, _N_TOKENS)

    # ── Decode for readability ────────────────────────────────────────────────
    hf_text = tok.decode(hf_tokens, skip_special_tokens=True)
    our_text = tok.decode(our_tokens, skip_special_tokens=True)

    # ── Assertions ───────────────────────────────────────────────────────────
    assert hf_tokens == our_tokens, (
        f"Generated token IDs mismatch after {_N_TOKENS} steps:\n"
        f"  HF  tokens = {hf_tokens}\n"
        f"  ours tokens = {our_tokens}\n"
        f"  HF  text = {hf_text!r}\n"
        f"  ours text = {our_text!r}"
    )
    # Check the decoded text is non-trivial (contains at least one alphabetic char).
    assert any(
        c.isalpha() for c in our_text
    ), f"Decoded text looks empty or non-linguistic: {our_text!r}"


@requires_gpu
def test_molmo2_image_bidirectional_attention_parity():
    """Pin HF Molmo2's bidirectional image-token attention.

    With multiple image tokens, HF attends **bidirectionally** among them
    (driven by ``token_type_ids``) while text stays causal. This test feeds the
    same 196-image-token input to HF and to our converted model and checks the
    last-token logits:

    * passing ``token_type_ids`` reproduces HF's logits (bidirectional), and
    * omitting it (pure causal) is measurably *worse* — which is exactly the gap
      this feature closes. The second assertion guards against the test silently
      regressing to a causal-vs-causal comparison (the blind spot of the
      single-image-token full-pipeline parity test).
    """
    if not _hf_cache_has(_MODEL_ID):
        pytest.skip(f"{_MODEL_ID} not in HF cache")

    device = torch.device("cuda")
    dtype = torch.bfloat16

    from transformers import AutoTokenizer

    hf = _load_hf(_MODEL_ID)
    try:
        tok = AutoTokenizer.from_pretrained(
            _MODEL_ID, trust_remote_code=True, local_files_only=True
        )
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Could not load tokenizer for {_MODEL_ID}: {e}")

    cfg = molmo2_config_from_hf_config(hf.config)
    ours = MultimodalLM(cfg, init_device="meta")
    ours.to_empty(device=torch.device("cpu"))
    ours.load_state_dict(molmo2_hf_state_dict_to_multimodal_lm(hf.state_dict(), cfg), strict=False)
    retie_word_embeddings(ours)  # `to_empty` breaks the tied-embedding share (Molmo2-4B)
    hf = hf.to(device=device, dtype=dtype).eval()
    ours = ours.to(device=device, dtype=dtype).eval()

    # Synthetic image + prompt → 196 <im_patch> tokens.
    np.random.seed(42)
    gradient = np.zeros((64, 64, 3), dtype=np.uint8)
    gradient[:, :, 0] = np.linspace(0, 255, 64, dtype=np.uint8)
    gradient[:, :, 1] = np.linspace(0, 200, 64, dtype=np.uint8)[np.newaxis, :].T
    gradient[:, :, 2] = 100
    pil_img = Image.fromarray(gradient)
    pixel_values_hf, images_ours, pooling_idx, image_grids, image_num_crops = _preprocess_image_pil(
        pil_img, dtype=dtype, device=device
    )
    input_ids = _build_input_ids(tok, _build_image_token_ids(), device=device)

    # token_type_ids: 1 for image structural tokens (matches HF's image_token_ids
    # set), 0 for text. This is what triggers HF's bidirectional image mask.
    image_id_set = torch.tensor(
        [_IM_PATCH_ID, _IM_COL_ID, _IM_START_ID, _LOW_RES_IM_START_ID, _IM_END_ID],
        device=device,
    )
    token_type_ids = torch.isin(input_ids, image_id_set).long()
    assert int(token_type_ids.sum()) > 1, "need >1 image token to exercise bidirectionality"

    # HF reference WITH bidirectional image attention.
    with torch.inference_mode():
        hf_logits = (
            hf(
                input_ids=input_ids,
                pixel_values=pixel_values_hf,
                image_token_pooling=pooling_idx.squeeze(0),
                image_grids=image_grids,
                image_num_crops=image_num_crops,
                token_type_ids=token_type_ids,
                use_cache=False,
            )
            .logits[0, -1]
            .float()
        )
    base_vocab = hf_logits.shape[0]

    with torch.inference_mode():
        our_bidir = ours(
            input_ids=input_ids,
            images=images_ours,
            pooled_patches_idx=pooling_idx,
            token_type_ids=token_type_ids,
            logits_to_keep=1,
        )[0, -1].float()[:base_vocab]
        our_causal = ours(
            input_ids=input_ids,
            images=images_ours,
            pooled_patches_idx=pooling_idx,
            logits_to_keep=1,
        )[0, -1].float()[:base_vocab]

    bidir_diff = (hf_logits - our_bidir).abs().max().item()
    causal_diff = (hf_logits - our_causal).abs().max().item()
    print(f"[parity] bidirectional max|diff|={bidir_diff:.3e} causal max|diff|={causal_diff:.3e}")

    # (1) Bidirectional reproduces HF.
    assert bidir_diff < 5.0, (
        f"bidirectional logits diverge from HF: max abs diff = {bidir_diff:.3e} "
        f"(threshold 5.0 in bf16)"
    )
    # (2) The gap is real: pure-causal is measurably worse than bidirectional.
    #     If this fails, the test has regressed to causal-vs-causal and no longer
    #     exercises image-token bidirectional attention.
    assert causal_diff > bidir_diff, (
        f"causal logits match HF as well as bidirectional (causal={causal_diff:.3e}, "
        f"bidir={bidir_diff:.3e}); test no longer pins the bidirectional gap"
    )


# ─────────────── real-image prompt parity (multi-crop, any vocab) ───────────

_PARITY_VARIANTS = ["allenai/Molmo2-4B", "allenai/Molmo2-O-7B"]
_N_GREEDY = 40


def _token_ids_from_hf(hf_config, tok) -> Molmo2TokenIds:
    """The checkpoint's own image-token IDs (OLMo3 vocab for O-7B, Qwen for 4B/8B)."""
    return Molmo2TokenIds(
        im_start_id=hf_config.image_start_token_id,
        im_end_id=hf_config.image_end_token_id,
        im_patch_id=hf_config.image_patch_id,
        im_col_id=hf_config.image_col_id,
        low_res_im_start_id=hf_config.low_res_image_start_token_id,
        image_placeholder_id=tok.convert_tokens_to_ids("<|image|>"),
        im_end_turn_id=tok.convert_tokens_to_ids("<|im_end|>"),
    )


def _scene_image() -> Image.Image:
    """A 640x480 scene with a few coloured shapes and a word, so the crops differ."""
    from PIL import ImageDraw

    img = Image.new("RGB", (640, 480), "white")
    draw = ImageDraw.Draw(img)
    draw.ellipse((40, 60, 240, 260), fill=(220, 30, 30))
    draw.rectangle((330, 90, 590, 250), fill=(30, 60, 210))
    draw.polygon([(120, 440), (260, 300), (400, 440)], fill=(30, 170, 60))
    draw.text((450, 380), "OLMo", fill=(0, 0, 0))
    return img


def _greedy_with_types(model_fn, input_ids, token_type_ids, n_tokens: int):
    """Greedy decode without a KV cache; generated tokens are text (type 0).

    :returns: ``(tokens, top-2 margins of each step's logits)``.
    """
    ids, types = input_ids, token_type_ids
    tokens, margins = [], []
    with torch.inference_mode():
        for _ in range(n_tokens):
            logits = model_fn(ids, types)[0, -1].float()
            top2 = logits.topk(2)
            tokens.append(int(top2.indices[0]))
            margins.append(float(top2.values[0] - top2.values[1]))
            nxt = torch.tensor([[tokens[-1]]], device=ids.device)
            ids = torch.cat([ids, nxt], dim=1)
            types = torch.cat([types, torch.zeros_like(nxt)], dim=1)
    return tokens, margins


@requires_gpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("model_id", _PARITY_VARIANTS)
def test_molmo2_image_prompt_parity(model_id: str, dtype: torch.dtype):
    """Real checkpoint, multi-crop image prompt with the checkpoint's own token IDs.

    Checks, against HF ``Molmo2ForConditionalGeneration``:

    1. the pooled, projected image features (vision encoder + connector),
    2. the next-token logits after the prompt (bidirectional image attention), and
    3. a :data:`_N_GREEDY`-token greedy generation.

    fp32 must agree token for token. bf16 must agree up to the first step whose HF top-2
    margin is a near-tie (< 0.25), and on at least the first 8 tokens.
    """
    if not _hf_cache_has(model_id):
        pytest.skip(f"{model_id} not in HF cache")

    from transformers import AutoTokenizer

    from olmo_core.nn.vision.molmo2_image_processor import preprocess_image_molmo2
    from olmo_core.nn.vision.molmo2_tokens import build_image_token_ids

    device = torch.device("cuda")
    hf = _load_hf(model_id)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=True)
    token_ids = _token_ids_from_hf(hf.config, tok)

    cfg = molmo2_config_from_hf_config(hf.config)
    ours = MultimodalLM(cfg, init_device="meta")
    ours.to_empty(device=torch.device("cpu"))
    ours.load_state_dict(molmo2_hf_state_dict_to_multimodal_lm(hf.state_dict(), cfg), strict=False)
    retie_word_embeddings(ours)
    hf = hf.to(device=device, dtype=dtype).eval()
    ours = ours.to(device=device, dtype=dtype).eval()

    images, pooling, grid = preprocess_image_molmo2(
        _scene_image(), dtype, device, max_crops=8, is_training=False
    )
    n_crops, n_patches = images.shape[1], images.shape[2]
    patch = cfg.vision.image_patch_size
    # Ours is channel-first (c, kh, kw) per patch; HF is spatial-first (kh, kw, c).
    pixel_values_hf = (
        images[0].reshape(n_crops, n_patches, 3, patch, patch).permute(0, 1, 3, 4, 2)
    ).reshape(n_crops, n_patches, -1)
    resized_h, resized_w, high_h, high_w = (int(g) for g in grid)
    image_tokens = build_image_token_ids(resized_h, resized_w, high_h, high_w, token_ids=token_ids)

    text = tok.apply_chat_template(
        [{"role": "user", "content": "<|image|>Describe this image."}],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tok.encode(text, add_special_tokens=False)
    at = ids.index(token_ids.image_placeholder_id)
    input_ids = torch.tensor([ids[:at] + image_tokens + ids[at + 1 :]], device=device)
    token_type_ids = torch.isin(
        input_ids, torch.tensor(sorted(token_ids.image_token_ids), device=device)
    ).long()
    n_pooled = int((input_ids == hf.config.image_patch_id).sum())
    assert n_pooled == pooling.shape[1]
    print(
        f"[parity] {model_id} {dtype}: {n_crops} crops, {n_pooled} image tokens, "
        f"prompt length {input_ids.shape[1]}"
    )

    # 1. Image features.
    with torch.inference_mode():
        hf_feats = hf.model.vision_backbone(pixel_values_hf.unsqueeze(0), pooling).float()
        our_feats = ours._encode_images(images, pooling)[0][(pooling[0] >= 0).any(-1)].float()
    feat_diff = (hf_feats - our_feats).abs().max().item()
    feat_rel = feat_diff / hf_feats.abs().max().item()
    print(
        f"[parity] {model_id} {dtype}: image features max|diff|={feat_diff:.3e} rel={feat_rel:.3e}"
    )

    hf_kwargs = dict(
        pixel_values=pixel_values_hf,
        image_token_pooling=pooling[0],
        image_grids=torch.tensor([[int(g) for g in grid]], device=device),
        image_num_crops=torch.tensor([n_crops], device=device),
        use_cache=False,
    )

    def hf_fn(ids_, types_):
        return hf(input_ids=ids_, token_type_ids=types_, **hf_kwargs).logits

    def our_fn(ids_, types_):
        return ours(
            input_ids=ids_,
            images=images,
            pooled_patches_idx=pooling,
            token_type_ids=types_,
            logits_to_keep=1,
        )

    # 2. Next-token logits.
    with torch.inference_mode():
        hf_last = hf_fn(input_ids, token_type_ids)[0, -1].float()
        our_last = our_fn(input_ids, token_type_ids)[0, -1].float()[: hf_last.shape[0]]
    logit_diff = (hf_last - our_last).abs().max().item()
    print(
        f"[parity] {model_id} {dtype}: next-token logits max|diff|={logit_diff:.3e} "
        f"argmax hf={int(hf_last.argmax())} ours={int(our_last.argmax())}"
    )

    # 3. Greedy generation.
    hf_tokens, hf_margins = _greedy_with_types(hf_fn, input_ids, token_type_ids, _N_GREEDY)
    our_tokens, _ = _greedy_with_types(our_fn, input_ids, token_type_ids, _N_GREEDY)
    first_diff = next(
        (i for i, (a, b) in enumerate(zip(hf_tokens, our_tokens)) if a != b), _N_GREEDY
    )
    print(f"[parity] {model_id} {dtype}: HF   {tok.decode(hf_tokens)!r}")
    print(f"[parity] {model_id} {dtype}: ours {tok.decode(our_tokens)!r}")
    print(
        f"[parity] {model_id} {dtype}: greedy match {first_diff}/{_N_GREEDY}"
        + (
            f" (HF top-2 margin at first difference {hf_margins[first_diff]:.3f})"
            if first_diff < _N_GREEDY
            else ""
        )
    )

    if dtype == torch.float32:
        assert feat_rel < 1e-3, f"image features rel diff {feat_rel:.3e}"
        assert logit_diff < 5e-2, f"next-token logits max|diff| {logit_diff:.3e}"
        assert hf_tokens == our_tokens
    else:
        # The fp32 case pins the features (rel < 1e-3). In bf16 the error accumulated through
        # the ViT is a larger share of O-7B's small pooled features (max |x| about 6.4): 5.5e-2
        # on B300 (Beaker 01MA466047YHXYHFX58DDBDR13), with argmax and all 40 greedy tokens
        # still equal to HF. So bf16 only bounds them loosely and checks the decode.
        assert feat_rel < 1e-1, f"image features rel diff {feat_rel:.3e}"
        assert int(hf_last.argmax()) == int(our_last.argmax())
        assert first_diff >= 8, f"greedy tokens diverged at step {first_diff}"
        if first_diff < _N_GREEDY:
            assert hf_margins[first_diff] < 0.25, (
                f"greedy tokens diverged at step {first_diff} without a near-tie "
                f"(HF top-2 margin {hf_margins[first_diff]:.3f})"
            )
