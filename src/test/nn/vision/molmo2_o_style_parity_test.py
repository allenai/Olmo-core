"""
CPU parity for a tiny, randomly initialised Molmo2-O-style model against HF Molmo2.

Molmo2-O-7B differs from Molmo2-4B/8B in two ways the loader has to reproduce:

* YaRN RoPE scaling on the layers in ``text_config.rope_scaling_layers`` only (its 24
  sliding-window layers), with the remaining layers unscaled.
* An OLMo3 vocabulary, so its image-token IDs (``image_patch_id=100280``, ...) are not the
  Qwen IDs of :mod:`olmo_core.nn.vision.molmo2_tokens`.

This test shrinks O-7B's own HF config (and its bundled modeling code) to a few thousand
parameters, keeps both properties, converts the random weights, and compares logits. It
needs only the O-7B config and code files in the local HF cache, not the weights.
"""

import pytest
import torch

from olmo_core.nn.attention import AttentionBackendName
from olmo_core.nn.transformer import TransformerConfig
from olmo_core.nn.vision import MultimodalLM, MultimodalLMConfig
from olmo_core.nn.vision.molmo2_loader import (
    _apply_hf_rope_scaling,
    _build_connector_config,
    _build_vision_config,
    ensure_default_rope_registered,
    molmo2_hf_state_dict_to_multimodal_lm,
)
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds, build_image_token_ids

from ._molmo2_common import _hf_cache_has

transformers = pytest.importorskip("transformers")

_MODEL_ID = "allenai/Molmo2-O-7B"
_N_LAYERS = 8
_BASE_VOCAB = 200
_EXTRA_VOCAB = 16
_HEAD_DIM = 16
_N_HEADS = 4
_IMAGE_SIZE = 56  # 4 x 4 patches of 14 -> 2 x 2 pooled tokens per crop


def _tiny_hf_config():
    from transformers import AutoConfig

    ensure_default_rope_registered()
    try:
        config = AutoConfig.from_pretrained(
            _MODEL_ID, trust_remote_code=True, local_files_only=True
        )
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"Could not load the {_MODEL_ID} config: {e}")

    # The OLMo-core side of the LM: olmo3_1M's block layout with the sizes below.
    lm_cfg = TransformerConfig.olmo3_1M(
        vocab_size=_BASE_VOCAB,
        n_extra_vocab=_EXTRA_VOCAB,
        n_layers=_N_LAYERS,
        n_heads=_N_HEADS,
        head_dim=_HEAD_DIM,
        # Like the loader's O-7B config: HF Molmo2 has no sliding window.
        sliding_window=None,
        rope_full_precision=True,
        attn_backend=AttentionBackendName.torch,
    )
    text = config.text_config
    text.hidden_size = lm_cfg.d_model
    text.intermediate_size = lm_cfg.block.feed_forward.hidden_size  # type: ignore[union-attr]
    text.num_attention_heads = _N_HEADS
    text.num_key_value_heads = _N_HEADS
    text.head_dim = _HEAD_DIM
    text.num_hidden_layers = _N_LAYERS
    text.vocab_size = _BASE_VOCAB
    text.additional_vocab_size = _EXTRA_VOCAB
    # O-7B's pattern: YaRN on the sliding-window layers, none on every fourth layer.
    text.rope_scaling_layers = [i for i in range(_N_LAYERS) if i % 4 != 3]
    # A short original context so the test sequence runs past it.
    rope_scaling = dict(text.rope_scaling)
    rope_scaling["original_max_position_embeddings"] = 16
    text.rope_scaling = rope_scaling
    text.max_position_embeddings = 16 * int(rope_scaling["factor"])
    if hasattr(text, "rope_parameters") and isinstance(text.rope_parameters, dict):
        text.rope_parameters.update(rope_scaling)

    vit = config.vit_config
    vit.hidden_size = 32
    vit.intermediate_size = 64
    vit.num_attention_heads = 2
    vit.num_key_value_heads = 2
    vit.head_dim = 16
    vit.num_hidden_layers = 3
    vit.image_default_input_size = [_IMAGE_SIZE, _IMAGE_SIZE]
    vit.image_num_pos = (_IMAGE_SIZE // 14) ** 2

    adapter = config.adapter_config
    adapter.hidden_size = vit.hidden_size
    adapter.intermediate_size = 48
    adapter.num_attention_heads = 2
    adapter.num_key_value_heads = 2
    adapter.head_dim = 16
    adapter.text_hidden_size = text.hidden_size
    adapter.vit_layers = [-1, -3]

    # OLMo3-vocab-style image IDs: just past the base vocab, in O-7B's order.
    offset = _BASE_VOCAB - 100278
    for name in (
        "image_start_token_id",
        "image_end_token_id",
        "image_patch_id",
        "image_high_res_id",
        "image_col_id",
        "low_res_image_start_token_id",
        "image_low_res_id",
        "frame_start_token_id",
        "frame_end_token_id",
    ):
        setattr(config, name, getattr(config, name) + offset)
    return config, lm_cfg


def _ours_config(hf_config, lm_cfg: TransformerConfig, *, rope_scaling: bool = True):
    adapter = hf_config.adapter_config
    vit = hf_config.vit_config
    lm = _apply_hf_rope_scaling(lm_cfg, hf_config.text_config) if rope_scaling else lm_cfg
    return MultimodalLMConfig(
        lm=lm,
        vision=_build_vision_config(vit, adapter.vit_layers),
        connector=_build_connector_config(adapter, vit_hidden_size=vit.hidden_size),
        image_patch_token_id=hf_config.image_patch_id,
        vit_layers=tuple(
            layer if layer >= 0 else layer + vit.num_hidden_layers for layer in adapter.vit_layers
        ),
    )


def _token_ids(hf_config) -> Molmo2TokenIds:
    return Molmo2TokenIds(
        im_start_id=hf_config.image_start_token_id,
        im_end_id=hf_config.image_end_token_id,
        im_patch_id=hf_config.image_patch_id,
        im_col_id=hf_config.image_col_id,
        low_res_im_start_id=hf_config.low_res_image_start_token_id,
    )


def _build(rope_scaling: bool = True):
    from transformers import AutoModelForImageTextToText

    hf_config, lm_cfg = _tiny_hf_config()
    torch.manual_seed(0)
    hf = AutoModelForImageTextToText.from_config(hf_config, trust_remote_code=True)
    hf = hf.float().eval()
    cfg = _ours_config(hf_config, lm_cfg, rope_scaling=rope_scaling)
    ours = MultimodalLM(cfg)
    missing, unexpected = ours.load_state_dict(
        molmo2_hf_state_dict_to_multimodal_lm(hf.state_dict(), cfg), strict=False
    )
    param_keys = {name for name, _ in ours.named_parameters()}
    assert not set(missing) & param_keys and not unexpected
    return hf, ours.float().eval(), hf_config


def _image_inputs(hf_config):
    """One low-res crop of random pixels: 2 x 2 pooled tokens."""
    n_patches = hf_config.vit_config.image_num_pos
    patch_dim = 3 * 14 * 14
    torch.manual_seed(1)
    pixel_values = torch.randn(1, n_patches, patch_dim)  # HF: spatial-first patches
    images_ours = (
        pixel_values.reshape(1, n_patches, 14, 14, 3)
        .permute(0, 1, 4, 2, 3)
        .reshape(1, 1, n_patches, patch_dim)
    )
    pooling = torch.tensor([[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]])
    return pixel_values, images_ours, pooling


def _prompt(hf_config) -> torch.Tensor:
    token_ids = _token_ids(hf_config)
    image = build_image_token_ids(2, 2, 0, 0, token_ids=token_ids)
    torch.manual_seed(2)
    text = torch.randint(0, _BASE_VOCAB, (60,)).tolist()  # past the 16-token original context
    return torch.tensor([text[:5] + image + text[5:]])


@pytest.fixture(scope="module")
def models():
    if not _hf_cache_has(_MODEL_ID):
        pytest.skip(f"{_MODEL_ID} config not in HF cache")
    return _build()


def test_o_style_yarn_layers_match_hf_rope_scaling_layers(models):
    hf, ours, hf_config = models
    scaled = [
        idx for idx, block in ours.lm.blocks.items() if block.attention.rope.scaling is not None
    ]
    assert [int(i) for i in scaled] == hf_config.text_config.rope_scaling_layers


def test_o_style_text_logits_match_hf(models):
    hf, ours, _ = models
    torch.manual_seed(3)
    input_ids = torch.randint(0, _BASE_VOCAB, (2, 64))
    with torch.inference_mode():
        hf_logits = hf(input_ids=input_ids, use_cache=False).logits.float()
        our_logits = ours(input_ids=input_ids).float()[..., : hf_logits.shape[-1]]
    diff = (hf_logits - our_logits).abs().max().item()
    assert diff < 1e-4, f"text logits max|diff| = {diff:.3e}"


def test_o_style_image_logits_match_hf(models):
    hf, ours, hf_config = models
    pixel_values, images_ours, pooling = _image_inputs(hf_config)
    input_ids = _prompt(hf_config)
    token_type_ids = torch.isin(
        input_ids, torch.tensor(sorted(_token_ids(hf_config).image_token_ids))
    ).long()
    with torch.inference_mode():
        hf_logits = hf(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_token_pooling=pooling,
            image_grids=torch.tensor([[2, 2, 0, 0]]),
            image_num_crops=torch.tensor([1]),
            token_type_ids=token_type_ids,
            use_cache=False,
        ).logits.float()
        our_logits = ours(
            input_ids=input_ids,
            images=images_ours,
            pooled_patches_idx=pooling.unsqueeze(0),
            token_type_ids=token_type_ids,
        ).float()[..., : hf_logits.shape[-1]]
    diff = (hf_logits - our_logits).abs().max().item()
    assert diff < 1e-4, f"image-prompt logits max|diff| = {diff:.3e}"


def test_o_style_parity_needs_the_per_layer_yarn():
    """Without the YaRN overrides the logits diverge: the test above pins the scaling."""
    if not _hf_cache_has(_MODEL_ID):
        pytest.skip(f"{_MODEL_ID} config not in HF cache")
    hf, ours, _ = _build(rope_scaling=False)
    torch.manual_seed(3)
    input_ids = torch.randint(0, _BASE_VOCAB, (1, 64))
    with torch.inference_mode():
        hf_logits = hf(input_ids=input_ids, use_cache=False).logits.float()
        our_logits = ours(input_ids=input_ids).float()[..., : hf_logits.shape[-1]]
    assert (hf_logits - our_logits).abs().max().item() > 1e-2


def test_o7b_config_has_full_attention_and_yarn_on_listed_layers():
    """The real O-7B config: no sliding window on any layer (HF Molmo2 applies none), YaRN
    exactly on ``rope_scaling_layers``."""
    from transformers import AutoConfig

    from olmo_core.nn.vision.molmo2_loader import molmo2_config_from_hf_config

    if not _hf_cache_has(_MODEL_ID):
        pytest.skip(f"{_MODEL_ID} config not in HF cache")
    ensure_default_rope_registered()
    hf_config = AutoConfig.from_pretrained(_MODEL_ID, trust_remote_code=True, local_files_only=True)
    assert getattr(hf_config.text_config, "sliding_window", None) is None
    lm = molmo2_config_from_hf_config(hf_config).lm.build(init_device="meta")
    windows = {block.attention.backend.window_size for block in lm.blocks.values()}
    assert windows == {(-1, -1)}, f"O-7B must not use a sliding window, got {windows}"
    scaled = [
        int(idx) for idx, block in lm.blocks.items() if block.attention.rope.scaling is not None
    ]
    assert scaled == hf_config.text_config.rope_scaling_layers
