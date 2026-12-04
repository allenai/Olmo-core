import pytest
import torch

import olmo_core.nn.vision.multimodal as multimodal_module
from olmo_core.nn.transformer.config import TransformerBlockType, TransformerConfig
from olmo_core.nn.vision import (
    MultimodalLM,
    MultimodalLMConfig,
    VisionConnectorConfig,
    VisionEncoderConfig,
    VisionEncoderType,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_LM_VOCAB = 256
_LM_D_MODEL = 12  # olmo2_1M d_model
_IMAGE_PATCH_TOKEN = 1  # arbitrary reserved ID for <im_patch>


def _tiny_lm_cfg() -> TransformerConfig:
    return TransformerConfig.olmo2_1M(vocab_size=_LM_VOCAB)


def _tiny_vision_cfg() -> VisionEncoderConfig:
    """Tiny CLIP-style ViT: 2×2 patch grid (28px / 14px), 2 layers, emb_dim=32."""
    return VisionEncoderConfig(
        name=VisionEncoderType.openai,
        image_default_input_size=(28, 28),
        image_patch_size=14,
        image_emb_dim=32,
        image_num_heads=2,
        image_num_key_value_heads=2,
        image_num_layers=2,
        image_head_dim=16,
        image_mlp_dim=64,
        image_num_pos=5,  # 1 CLS + 4 patches
        image_norm_eps=1e-5,
    )


def _tiny_multimodal_cfg(vit_layers=(-1,)) -> MultimodalLMConfig:
    lm_cfg = _tiny_lm_cfg()
    vis_cfg = _tiny_vision_cfg()
    conn_cfg = VisionConnectorConfig.from_vision_encoder(
        vis_cfg,
        output_dim=_LM_D_MODEL,
        mlp_hidden_size=32,
    )
    return MultimodalLMConfig(
        lm=lm_cfg,
        vision=vis_cfg,
        connector=conn_cfg,
        image_patch_token_id=_IMAGE_PATCH_TOKEN,
        vit_layers=vit_layers,
    )


def _make_inputs(
    batch: int,
    seq_len: int,
    n_crops: int = 1,
    n_patches_per_crop: int = 4,
    pool_size: int = 4,
):
    """Build (input_ids, images, pooled_patches_idx) with the right counts."""
    total_patches = n_crops * n_patches_per_crop
    assert total_patches % pool_size == 0
    n_pooled = total_patches // pool_size

    # Place `n_pooled` <im_patch> tokens at the front; fill the rest with random non-image tokens.
    image_token_ids = torch.full((batch, n_pooled), _IMAGE_PATCH_TOKEN, dtype=torch.long)
    text_ids = torch.randint(2, _LM_VOCAB, (batch, seq_len - n_pooled))
    input_ids = torch.cat([image_token_ids, text_ids], dim=1)

    images = torch.randn(batch, n_crops, n_patches_per_crop, 14 * 14 * 3)

    # Row-major non-overlapping pools across the total patch axis.
    idx = (
        torch.arange(total_patches, dtype=torch.long)
        .view(n_pooled, pool_size)
        .unsqueeze(0)
        .expand(batch, -1, -1)
        .contiguous()
    )
    return input_ids, images, idx


# ---------------------------------------------------------------------------
# MultimodalLMConfig
# ---------------------------------------------------------------------------


def test_build_returns_multimodal_lm():
    cfg = _tiny_multimodal_cfg()
    model = cfg.build(init_device="cpu")
    assert isinstance(model, MultimodalLM)


def test_config_has_expected_fields():
    cfg = _tiny_multimodal_cfg()
    assert cfg.vit_layers == (-1,)
    assert cfg.lm.d_model == _LM_D_MODEL
    assert cfg.vision.image_emb_dim == 32
    assert cfg.connector.output_dim == _LM_D_MODEL
    assert cfg.image_patch_token_id == _IMAGE_PATCH_TOKEN


def test_masked_residual_dropout_receives_supervised_token_mask():
    cfg = _tiny_multimodal_cfg()
    cfg.lm.block.name = TransformerBlockType.default
    cfg.lm.block.masked_dropout = 0.2
    model = cfg.build(init_device="cpu").train()
    input_ids, images, pooled = _make_inputs(batch=1, seq_len=8)
    loss_masks = torch.tensor([[0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 0.0]])

    with pytest.raises(ValueError, match="loss_masks.*masked_dropout"):
        model(input_ids)

    received = {}

    def capture_mask(_module, _args, kwargs):
        received["drop_mask"] = kwargs["drop_mask"]

    handle = model.lm.register_forward_pre_hook(capture_mask, with_kwargs=True)
    try:
        logits = model(input_ids, images=images, pooled_patches_idx=pooled, loss_masks=loss_masks)
    finally:
        handle.remove()
    torch.testing.assert_close(received["drop_mask"], loss_masks > 0)
    assert torch.isfinite(logits).all()


# ---------------------------------------------------------------------------
# Text-only forward pass
# ---------------------------------------------------------------------------


class TestTextOnlyForward:
    def setup_method(self):
        self.cfg = _tiny_multimodal_cfg()
        self.model = self.cfg.build(init_device="cpu")
        self.model.eval()

    def test_output_shape(self):
        input_ids = torch.randint(2, _LM_VOCAB, (2, 16))
        out = self.model(input_ids)
        assert out.shape == (2, 16, _LM_VOCAB)

    def test_batch_size_1(self):
        input_ids = torch.randint(2, _LM_VOCAB, (1, 8))
        out = self.model(input_ids)
        assert out.shape == (1, 8, _LM_VOCAB)

    def test_deterministic_eval(self):
        input_ids = torch.randint(2, _LM_VOCAB, (2, 8))
        out1 = self.model(input_ids)
        out2 = self.model(input_ids)
        assert torch.allclose(out1, out2)

    def test_with_labels_returns_loss(self):
        from olmo_core.nn.lm_head import LMOutputWithLoss

        input_ids = torch.randint(2, _LM_VOCAB, (2, 8))
        labels = torch.randint(2, _LM_VOCAB, (2, 8))
        out = self.model(input_ids, labels=labels)
        assert isinstance(out, LMOutputWithLoss)
        assert out.loss.shape == ()


# ---------------------------------------------------------------------------
# Image forward pass (1 crop, 2×2 pool → 1 pooled token per batch element)
# ---------------------------------------------------------------------------


class TestImageForward:
    def setup_method(self):
        torch.manual_seed(0)
        self.cfg = _tiny_multimodal_cfg()
        self.model = self.cfg.build(init_device="cpu")
        self.model.eval()

    def test_output_shape(self):
        input_ids, images, idx = _make_inputs(batch=2, seq_len=16)
        out = self.model(input_ids, images=images, pooled_patches_idx=idx)
        assert out.shape == (2, 16, _LM_VOCAB)

    def test_image_injection_changes_output(self):
        """Output differs from text-only when image features are injected."""
        torch.manual_seed(42)
        input_ids, images, idx = _make_inputs(batch=1, seq_len=16)
        out_text = self.model(input_ids)
        out_img = self.model(input_ids, images=images, pooled_patches_idx=idx)
        assert not torch.allclose(out_text, out_img)

    def test_cached_image_features_match_direct_forward(self):
        input_ids, images, idx = _make_inputs(batch=2, seq_len=16)
        encoded = self.model.encode_images(images, idx)
        direct = self.model(input_ids, images=images, pooled_patches_idx=idx)
        cached = self.model(input_ids, encoded_image_features=encoded)
        torch.testing.assert_close(cached, direct)

    def test_images_and_cached_features_are_mutually_exclusive(self):
        input_ids, images, idx = _make_inputs(batch=1, seq_len=16)
        encoded = self.model.encode_images(images, idx)
        with pytest.raises(ValueError, match="either `images` or `encoded_image_features`"):
            self.model(
                input_ids,
                images=images,
                pooled_patches_idx=idx,
                encoded_image_features=encoded,
            )

    def test_missing_idx_raises(self):
        input_ids, images, _ = _make_inputs(batch=1, seq_len=16)
        with pytest.raises(ValueError, match="pooled_patches_idx"):
            self.model(input_ids, images=images)

    def test_mismatched_image_patch_count_raises(self):
        """Wrong number of <im_patch> tokens in input_ids should raise."""
        input_ids, images, idx = _make_inputs(batch=1, seq_len=16)
        # Drop one <im_patch>: replace with a non-image token.
        input_ids[0, 0] = 7
        with pytest.raises(ValueError, match="match the number of projected image features"):
            self.model(input_ids, images=images, pooled_patches_idx=idx)

    def test_input_scale_diagnostics_cover_connector_and_splice(self):
        input_ids, images, idx = _make_inputs(batch=1, seq_len=16)
        self.model.set_input_diagnostics(True)
        self.model(
            input_ids,
            images=images,
            pooled_patches_idx=idx,
            token_type_ids=input_ids == _IMAGE_PATCH_TOKEN,
        )
        diagnostics = self.model.pop_input_diagnostics()

        assert set(diagnostics) == {
            "text embedding RMS",
            "connector output RMS",
            "spliced image embedding RMS",
        }
        assert all(torch.isfinite(value) and value > 0 for value in diagnostics.values())
        assert self.model.pop_input_diagnostics() == {}

    def test_input_scale_diagnostics_reduce_sums_and_counts(self, monkeypatch):
        self.model.set_input_diagnostics(True)
        self.model._record_input_diagnostic("text embedding RMS", torch.tensor([1.0, 3.0]))
        remote_stats = torch.tensor([16.0, 9.0, 0.0, 4.0, 1.0, 0.0], dtype=torch.float64)
        process_group = object()

        monkeypatch.setattr(multimodal_module, "is_distributed", lambda: True)

        def fake_all_reduce(stats, group):
            assert group is process_group
            stats.add_(remote_stats)

        monkeypatch.setattr(multimodal_module.dist, "all_reduce", fake_all_reduce)
        diagnostics = self.model.pop_input_diagnostics(
            reduce_across_process_group=True,
            process_group=process_group,
        )

        torch.testing.assert_close(
            diagnostics["text embedding RMS"],
            torch.sqrt(torch.tensor(26.0 / 6.0, dtype=torch.float64)),
        )
        torch.testing.assert_close(
            diagnostics["connector output RMS"], torch.tensor(3.0, dtype=torch.float64)
        )
        assert "spliced image embedding RMS" not in diagnostics
        assert self.model.pop_input_diagnostics() == {}


# ---------------------------------------------------------------------------
# Multi-crop image input
# ---------------------------------------------------------------------------


def test_multi_crop():
    cfg = _tiny_multimodal_cfg()
    model = cfg.build(init_device="cpu")
    model.eval()
    # 2 crops × 4 patches = 8 total, pool=4 → 2 pooled tokens per batch element.
    input_ids, images, idx = _make_inputs(
        batch=2, seq_len=16, n_crops=2, n_patches_per_crop=4, pool_size=4
    )
    out = model(input_ids, images=images, pooled_patches_idx=idx)
    assert out.shape == (2, 16, _LM_VOCAB)


def test_image_flops_account_for_trainable_vision_backward():
    model = _tiny_multimodal_cfg().build(init_device="cpu")
    trainable_flops = model.image_encoder_flops(2, 4, 2)
    for parameter in model.vision.parameters():
        parameter.requires_grad_(False)
    frozen_flops = model.image_encoder_flops(2, 4, 2)

    assert trainable_flops > frozen_flops


def test_vision_connector_activation_checkpointing_matches_baseline():
    torch.manual_seed(0)
    baseline = _tiny_multimodal_cfg().build(init_device="cpu").train()
    checkpointed = _tiny_multimodal_cfg().build(init_device="cpu").train()
    checkpointed.load_state_dict(baseline.state_dict())
    checkpointed.vision.apply_activation_checkpointing()
    checkpointed.connector.apply_activation_checkpointing()

    input_ids, images, idx = _make_inputs(batch=1, seq_len=8)
    baseline_out = baseline(input_ids, images=images, pooled_patches_idx=idx)
    checkpointed_out = checkpointed(input_ids, images=images, pooled_patches_idx=idx)
    torch.testing.assert_close(checkpointed_out, baseline_out)

    baseline_out.sum().backward()
    checkpointed_out.sum().backward()
    baseline_grads = [
        param.grad
        for module in (baseline.vision, baseline.connector)
        for param in module.parameters()
    ]
    checkpointed_grads = [
        param.grad
        for module in (checkpointed.vision, checkpointed.connector)
        for param in module.parameters()
    ]
    assert len(checkpointed_grads) == len(baseline_grads)
    for actual, expected in zip(checkpointed_grads, baseline_grads):
        assert actual is not None and expected is not None
        torch.testing.assert_close(actual, expected)


# ---------------------------------------------------------------------------
# Meta device
# ---------------------------------------------------------------------------


def test_meta_device():
    cfg = _tiny_multimodal_cfg()
    model = cfg.build(init_device="meta")
    for p in model.parameters():
        assert p.device.type == "meta"
        break


def test_multimodal_train_mode_keeps_frozen_vision_in_eval():
    from olmo_core.optim import AdamWConfig
    from olmo_core.train.train_module import MultimodalTransformerTrainModuleConfig

    model = _tiny_multimodal_cfg().build(init_device="cpu")
    train_module = MultimodalTransformerTrainModuleConfig(
        rank_microbatch_size=8,
        max_sequence_length=8,
        optim=AdamWConfig(lr=1e-4),
        freeze_params=["vision.*"],
    ).build(model, device=torch.device("cpu"))

    train_module._set_model_mode("train")
    assert model.lm.training
    assert model.connector.training
    assert not model.vision.training


# ---------------------------------------------------------------------------
# Multi-layer ViT extraction
# ---------------------------------------------------------------------------


def test_multi_layer_vit():
    """Two-layer extraction: connector must have num_input_layers=2."""
    lm_cfg = _tiny_lm_cfg()
    vis_cfg = _tiny_vision_cfg()
    conn_cfg = VisionConnectorConfig.from_vision_encoder(
        vis_cfg,
        output_dim=_LM_D_MODEL,
        num_input_layers=2,
        mlp_hidden_size=32,
    )
    cfg = MultimodalLMConfig(
        lm=lm_cfg,
        vision=vis_cfg,
        connector=conn_cfg,
        image_patch_token_id=_IMAGE_PATCH_TOKEN,
        vit_layers=(-1, -2),
    )
    model = cfg.build(init_device="cpu")
    model.eval()
    input_ids, images, idx = _make_inputs(batch=2, seq_len=16)
    out = model(input_ids, images=images, pooled_patches_idx=idx)
    assert out.shape == (2, 16, _LM_VOCAB)


# ---------------------------------------------------------------------------
# Sequence packing: a packed example must be isolated (its logits unchanged vs
# running it standalone), for both the dense and FlexAttention backends.
# ---------------------------------------------------------------------------


def _packing_example(seed: int, n_text: int, n_crops: int):
    import numpy as np

    rng = np.random.RandomState(seed)
    L = n_crops + n_text
    return dict(
        input_ids=np.array(
            [_IMAGE_PATCH_TOKEN] * n_crops + list(rng.randint(2, _LM_VOCAB, n_text))
        ),
        labels=np.full(L, 2, dtype=np.int64),
        loss_masks=np.ones(L, dtype=np.float32),
        position_ids=np.arange(L, dtype=np.int64),
        token_type_ids=np.array([1] * n_crops + [0] * n_text, dtype=np.int64),
        images=rng.randn(n_crops, 4, 14 * 14 * 3).astype("float32"),
        pooled_patches_idx=np.arange(n_crops * 4).reshape(n_crops, 4).astype("int64"),
    )


@pytest.mark.parametrize("backend", ["torch", "flex"])
def test_packed_examples_are_isolated(backend):
    from olmo_core.data.multimodal.collator import MultimodalCollatorConfig
    from olmo_core.data.multimodal.packing import pack_examples
    from olmo_core.nn.attention import AttentionBackendName

    torch.manual_seed(0)
    lm_cfg = _tiny_lm_cfg()
    # set the attention backend
    lm_cfg = TransformerConfig.olmo2_1M(
        vocab_size=_LM_VOCAB, attn_backend=AttentionBackendName(backend)
    )
    vis_cfg = _tiny_vision_cfg()
    conn_cfg = VisionConnectorConfig.from_vision_encoder(
        vis_cfg, output_dim=_LM_D_MODEL, mlp_hidden_size=32
    )
    cfg = MultimodalLMConfig(
        lm=lm_cfg,
        vision=vis_cfg,
        connector=conn_cfg,
        image_patch_token_id=_IMAGE_PATCH_TOKEN,
        vit_layers=(-1,),
    )
    model = cfg.build(init_device="cpu").eval()
    coll = MultimodalCollatorConfig(pad_token_id=0).build()

    a = _packing_example(1, n_text=6, n_crops=1)
    b = _packing_example(2, n_text=4, n_crops=2)

    def run(example_list):
        batch = coll(example_list)
        kw = {k: v for k, v in batch.items() if k not in ("input_ids", "labels", "loss_masks")}
        with torch.no_grad():
            return model(batch["input_ids"], **kw)[0]

    la, lb, lp = run([a]), run([b]), run([pack_examples([a, b])])
    na, nb = len(a["input_ids"]), len(b["input_ids"])
    torch.testing.assert_close(lp[:na], la, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(lp[na : na + nb], lb, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("backend", ["torch", "flex"])
def test_documents_sharing_crops_match_separate_examples(backend, monkeypatch):
    """Two documents over one image's crops (``document_ids``, one crop copy) give the logits and
    gradients of the two documents as separate examples, each with its own copy of the crops,
    while the vision encoder sees the crops once."""
    import numpy as np

    from olmo_core.data.multimodal.collator import MultimodalCollatorConfig
    from olmo_core.data.multimodal.packing import pack_examples
    from olmo_core.nn.attention import AttentionBackendName

    torch.manual_seed(0)
    vis_cfg = _tiny_vision_cfg()
    use_cuda = backend == "flex" and torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    d_model = 32
    lm_cfg = TransformerConfig.llama_like(
        d_model=d_model,
        vocab_size=_LM_VOCAB,
        n_layers=2,
        n_heads=2,
        attn_backend=AttentionBackendName(backend),
    )
    cfg = MultimodalLMConfig(
        lm=lm_cfg,
        vision=vis_cfg,
        connector=VisionConnectorConfig.from_vision_encoder(
            vis_cfg, output_dim=d_model, mlp_hidden_size=32
        ),
        image_patch_token_id=_IMAGE_PATCH_TOKEN,
        vit_layers=(-1,),
    )
    model = cfg.build(init_device=device).eval()
    coll = MultimodalCollatorConfig(pad_token_id=0).build()
    encoded = []
    vit_forward = model._vit_forward_features
    monkeypatch.setattr(
        model,
        "_vit_forward_features",
        lambda crops: encoded.append(len(crops)) or vit_forward(crops),
    )

    a = _packing_example(1, n_text=6, n_crops=2)
    b = _packing_example(2, n_text=4, n_crops=2)
    b["images"] = a["images"].copy()  # the same image
    shared = {
        key: np.concatenate([a[key], b[key]])
        for key in ("input_ids", "labels", "loss_masks", "token_type_ids")
    }
    shared["position_ids"] = np.concatenate([a["position_ids"], b["position_ids"]])
    shared["images"] = a["images"]
    shared["pooled_patches_idx"] = np.concatenate(
        [a["pooled_patches_idx"], b["pooled_patches_idx"]]
    )
    shared["document_ids"] = np.repeat([0, 1], [len(a["input_ids"]), len(b["input_ids"])])

    # FlexAttention backward is unsupported on CPU; run forward+backward on CUDA or torch backend.
    run_backward = backend != "flex" or use_cuda

    def run(example_list):
        batch = coll([pack_examples(example_list)])
        kw = {k: v for k, v in batch.items() if k not in ("input_ids", "labels", "loss_masks")}
        model.zero_grad()
        if run_backward:
            logits = model(batch["input_ids"], **kw)[0]
            logits.square().mean().backward()
            grads = {n: p.grad.clone() for n, p in model.vision.named_parameters()}
        else:
            with torch.no_grad():
                logits = model(batch["input_ids"], **kw)[0]
            grads = {}
        return logits.detach(), grads

    separate, separate_grads = run([a, b])
    assert encoded == [4]
    encoded.clear()
    documents, document_grads = run([shared])
    assert encoded == [2]
    atol = 1e-4 if use_cuda else 1e-5
    torch.testing.assert_close(documents, separate, atol=atol, rtol=1e-4)
    for name, grad in separate_grads.items():
        torch.testing.assert_close(
            document_grads[name], grad, atol=1e-5 if use_cuda else 1e-6, rtol=1e-4, msg=name
        )


# ---------------------------------------------------------------------------
# Crop compaction: only the crops the pooled indices refer to reach the encoder
# ---------------------------------------------------------------------------


def _ragged_inputs(counts, n_patches_per_crop=4, seq_len=24):
    """A batch whose examples own ``counts`` real crops each, padded to the longest with zero
    crops the way the collator does; one pooled token per crop."""
    batch, n_crops = len(counts), max(max(counts), 1)  # the collator keeps one crop slot
    images = torch.randn(batch, n_crops, n_patches_per_crop, 14 * 14 * 3)
    idx = torch.full((batch, n_crops, n_patches_per_crop), -1, dtype=torch.long)
    rows = []
    for b, n in enumerate(counts):
        images[b, n:] = 0.0
        if n:
            idx[b, :n] = torch.arange(n * n_patches_per_crop).view(n, n_patches_per_crop)
        row = torch.randint(2, _LM_VOCAB, (seq_len,))
        row[:n] = _IMAGE_PATCH_TOKEN
        rows.append(row)
    return torch.stack(rows), images, idx


def _padded_reference(model, images, idx):
    """The encoder run on every crop slot, padding included (the previous layout)."""
    B, T, N, _ = images.shape
    features = model._vit_forward_features(images.reshape(B * T, N, -1))
    return model.connector(features.reshape(B, T * N, -1), idx)


class TestCropCompaction:
    def setup_method(self):
        torch.manual_seed(0)
        self.model = _tiny_multimodal_cfg().build(init_device="cpu")
        self.model.eval()

    def _encoder_crop_counts(self, monkeypatch):
        seen = []
        original = self.model._vit_forward_features

        def record(images):
            seen.append(images.shape[0])
            return original(images)

        monkeypatch.setattr(self.model, "_vit_forward_features", record)
        return seen

    def test_only_real_crops_are_encoded_and_features_match(self, monkeypatch):
        counts = [3, 1, 0]
        input_ids, images, idx = _ragged_inputs(counts)
        seen = self._encoder_crop_counts(monkeypatch)
        compact = self.model._encode_images(images, idx)
        assert sum(seen) == sum(counts)
        reference = _padded_reference(self.model, images, idx)
        torch.testing.assert_close(compact, reference, rtol=1e-5, atol=1e-6)
        # The full forward splices 4 pooled tokens (3 + 1 + 0) and still runs end to end.
        out = self.model(input_ids, images=images, pooled_patches_idx=idx)
        assert out.shape == (3, 24, _LM_VOCAB)

    def test_text_only_batch_still_runs_one_crop(self, monkeypatch):
        input_ids, images, idx = _ragged_inputs([0, 0])
        seen = self._encoder_crop_counts(monkeypatch)
        features = self.model.encode_images(images, idx)
        assert seen == [1]
        assert features.shape == (0, _LM_D_MODEL)

    def test_gradients_match_the_padded_layout(self):
        counts = [2, 0, 1]
        _, images, idx = _ragged_inputs(counts)
        self.model.train()
        compact = self.model._encode_images(images, idx).sum()
        grads_compact = torch.autograd.grad(compact, list(self.model.vision.parameters()))
        reference = _padded_reference(self.model, images, idx).sum()
        grads_reference = torch.autograd.grad(reference, list(self.model.vision.parameters()))
        for a, b in zip(grads_compact, grads_reference):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)

    def test_crop_microbatch_chunks_over_real_crops(self, monkeypatch):
        monkeypatch.delenv("VIT_CROP_MICROBATCH", raising=False)
        assert self.model._vit_crop_microbatch() == 256
        monkeypatch.setenv("VIT_CROP_MICROBATCH", "1")
        counts = [3, 2]
        _, images, idx = _ragged_inputs(counts)
        seen = self._encoder_crop_counts(monkeypatch)
        compact = self.model._encode_images(images, idx)
        assert seen == [2, 2, 1]  # chunks of (microbatch x batch rows) crops
        torch.testing.assert_close(
            compact, _padded_reference(self.model, images, idx), rtol=1e-5, atol=1e-6
        )

    def test_vit_uncheckpointed_crop_limit_env_parsing(self, monkeypatch):
        monkeypatch.delenv("VIT_CHECKPOINT_CHUNKS", raising=False)
        assert self.model._vit_uncheckpointed_crop_limit() == 768
        monkeypatch.setenv("VIT_CHECKPOINT_CHUNKS", "0")
        assert self.model._vit_uncheckpointed_crop_limit() is None
        monkeypatch.setenv("VIT_CHECKPOINT_CHUNKS", "1")
        assert self.model._vit_uncheckpointed_crop_limit() == 0
        monkeypatch.setenv("VIT_CHECKPOINT_CHUNKS", "512")
        assert self.model._vit_uncheckpointed_crop_limit() == 512
        monkeypatch.setenv("VIT_CHECKPOINT_CHUNKS", "false")
        with pytest.raises(ValueError, match="VIT_CHECKPOINT_CHUNKS"):
            self.model._vit_uncheckpointed_crop_limit()

    @pytest.mark.parametrize(
        ("microbatch", "env_val", "default_cap", "expected_fwd", "expected_seen"),
        [
            ("1", "1", None, [2, 2, 1], [2, 2, 1, 1, 2, 2]),
            ("1", None, 2, [2, 2, 1], [2, 2, 1, 1, 2]),
            ("1", None, 3, [2, 2, 1], [2, 2, 1, 1, 2]),
            ("2", None, 2, [4, 1], [4, 1, 1, 4]),
        ],
        ids=[
            "checkpoint-all-chunks",
            "checkpoint-overflow-chunks",
            "checkpoint-crossing-chunk",
            "checkpoint-step-exceeds-cap",
        ],
    )
    def test_checkpointed_chunks_preserve_gradients(
        self, monkeypatch, microbatch, env_val, default_cap, expected_fwd, expected_seen
    ):
        monkeypatch.delenv("VIT_CHECKPOINT_CHUNKS", raising=False)
        monkeypatch.setenv("VIT_CROP_MICROBATCH", microbatch)
        counts = [3, 2]
        _, images, idx = _ragged_inputs(counts)
        self.model.train()
        self.model.vision.apply_activation_checkpointing()
        parameters = list(self.model.vision.parameters())
        expected_out = self.model._encode_images(images, idx)
        expected_grads = torch.autograd.grad(expected_out.sum(), parameters)

        if env_val is not None:
            monkeypatch.setenv("VIT_CHECKPOINT_CHUNKS", env_val)
        if default_cap is not None:
            monkeypatch.setattr(self.model, "_DEFAULT_VIT_UNCHECKPOINTED_CROPS", default_cap)
        seen = self._encoder_crop_counts(monkeypatch)
        out = self.model._encode_images(images, idx)
        assert seen == expected_fwd
        torch.testing.assert_close(out, expected_out)
        grads = torch.autograd.grad(out.sum(), parameters)
        assert seen == expected_seen
        for actual, reference in zip(grads, expected_grads):
            torch.testing.assert_close(actual, reference)

    def test_chunks_are_not_checkpointed_outside_training(self, monkeypatch):
        monkeypatch.setenv("VIT_CHECKPOINT_CHUNKS", "1")
        _, images, idx = _ragged_inputs([2, 1])
        parameters = list(self.model.vision.parameters())
        seen = self._encoder_crop_counts(monkeypatch)
        torch.autograd.grad(self.model._encode_images(images, idx).sum(), parameters)
        assert seen == [3]  # eval mode: one forward, nothing recomputed

    def test_index_beyond_the_crop_axis_is_rejected(self):
        _, images, idx = _ragged_inputs([1, 1])
        idx[0, 0, 0] = images.shape[1] * images.shape[2]
        with pytest.raises(ValueError, match="refers to crop"):
            self.model._encode_images(images, idx)

    def test_sync_flag_defaults_on_and_is_a_plain_attribute(self):
        assert MultimodalLMConfig.__dataclass_fields__["sync_vit_crops"].default is True
        assert self.model.sync_vit_crops is True
        self.model.sync_vit_crops = False
        _, images, idx = _ragged_inputs([1, 2])
        assert self.model._encode_images(images, idx).shape == (2, 2, _LM_D_MODEL)


# ---------------------------------------------------------------------------
# Compact images: the collator hands over the real crops only, plus crops per example
# ---------------------------------------------------------------------------


def _compact(images: torch.Tensor, counts):
    """The padded ``(B, T, N, D)`` crops as the collator's compact layout plus crop counts."""
    compact = torch.cat([images[b, :n] for b, n in enumerate(counts)])
    return compact, torch.tensor(counts, dtype=torch.long)


class TestCompactImages:
    def setup_method(self):
        torch.manual_seed(0)
        self.model = _tiny_multimodal_cfg().build(init_device="cpu")
        self.model.eval()

    @pytest.mark.parametrize("counts", [[3, 1, 0], [0, 2], [1]])
    def test_compact_and_padded_images_give_the_same_features_and_logits(self, counts):
        input_ids, images, idx = _ragged_inputs(counts)
        compact, crop_counts = _compact(images, counts)
        assert compact.shape[0] == sum(counts)
        padded_features = self.model.encode_images(images, idx)
        compact_features = self.model.encode_images(compact, idx, crop_counts)
        # The compact path pools only the valid rows (#924), a differently shaped computation, so
        # the two agree to float32 rounding rather than bitwise.
        tol = dict(rtol=1e-5, atol=1e-6 * float(padded_features.abs().max()))
        torch.testing.assert_close(compact_features, padded_features, **tol)
        padded_out = self.model(input_ids, images=images, pooled_patches_idx=idx)
        compact_out = self.model(
            input_ids, images=compact, pooled_patches_idx=idx, image_crop_counts=crop_counts
        )
        torch.testing.assert_close(
            compact_out, padded_out, rtol=1e-5, atol=1e-6 * float(padded_out.abs().max())
        )

    def test_compact_crops_reach_the_encoder_without_a_gather(self, monkeypatch):
        counts = [2, 0, 1]
        _, images, idx = _ragged_inputs(counts)
        compact, crop_counts = _compact(images, counts)
        seen = []
        original = self.model._vit_forward_features

        def record(crops):
            seen.append(crops)
            return original(crops)

        monkeypatch.setattr(self.model, "_vit_forward_features", record)
        self.model.encode_images(compact, idx, crop_counts)
        assert len(seen) == 1 and seen[0].shape[0] == 3
        torch.testing.assert_close(seen[0], compact, rtol=0, atol=0)

    def test_text_only_compact_batch_runs_one_zero_crop(self, monkeypatch):
        _, images, idx = _ragged_inputs([0, 0])
        compact, crop_counts = _compact(images, [0, 0])
        assert compact.shape == (0, 4, 14 * 14 * 3)
        seen = []
        original = self.model._vit_forward_features

        def record(crops):
            seen.append(crops)
            return original(crops)

        monkeypatch.setattr(self.model, "_vit_forward_features", record)
        features = self.model.encode_images(compact, idx, crop_counts)
        assert len(seen) == 1 and seen[0].shape == (1, 4, 14 * 14 * 3)
        assert not bool(seen[0].any())
        assert features.shape == (0, _LM_D_MODEL)

    def test_gradients_match_the_padded_layout(self):
        counts = [2, 0, 1]
        _, images, idx = _ragged_inputs(counts)
        compact, crop_counts = _compact(images, counts)
        self.model.train()
        params = list(self.model.vision.parameters()) + list(self.model.connector.parameters())
        padded = torch.autograd.grad(self.model.encode_images(images, idx).sum(), params)
        compacted = torch.autograd.grad(
            self.model.encode_images(compact, idx, crop_counts).sum(), params
        )
        for a, b in zip(padded, compacted):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)

    @pytest.mark.parametrize("counts", [[3, 1, 0], [0, 0]])
    def test_the_connector_pools_only_the_valid_rows(self, counts, monkeypatch):
        _, images, idx = _ragged_inputs(counts)
        compact, crop_counts = _compact(images, counts)
        seen = []
        original = self.model.connector.forward

        def record(features, pooled_patches_idx):
            seen.append((features.shape, pooled_patches_idx))
            return original(features, pooled_patches_idx)

        monkeypatch.setattr(self.model.connector, "forward", record)
        out = self.model.encode_images(compact, idx, crop_counts)
        (features_shape, rows), n_valid = seen[0], int((idx >= 0).any(dim=-1).sum())
        # One row of every encoded crop's features, and the valid pooled rows only (one fully
        # padded row for a batch without any).
        assert features_shape[:2] == (1, max(sum(counts), 1) * 4)
        assert rows.shape == (1, max(n_valid, 1), 4)
        assert bool((rows >= 0).any()) == (n_valid > 0)
        assert out.shape == (n_valid, _LM_D_MODEL)

    def test_compact_pooled_rows_address_the_concatenated_crops(self):
        from olmo_core.nn.vision.multimodal import _compact_pooled_rows

        idx = torch.tensor(
            [
                [[0, 1], [4, -1], [-1, -1]],  # two crops of 4 patches
                [[2, 3], [-1, -1], [-1, -1]],  # one crop
            ]
        )
        rows = _compact_pooled_rows(idx, [2, 1], n_patches=4)
        assert rows.tolist() == [[0, 1], [4, -1], [10, 11]]

    def test_compact_images_need_matching_crop_counts(self):
        _, images, idx = _ragged_inputs([1, 1])
        compact, crop_counts = _compact(images, [1, 1])
        with pytest.raises(ValueError, match="image_crop_counts"):
            self.model.encode_images(compact, idx)
        with pytest.raises(ValueError, match="crop counts"):
            self.model.encode_images(compact, idx, torch.tensor([2, 1]))
        # Pooled indices must stay within the crops the counts give each example.
        with pytest.raises(ValueError, match="beyond image_crop_counts"):
            self.model.encode_images(compact[:1], idx, torch.tensor([1, 0]))


@pytest.mark.parametrize("flex_env", [False, True])
def test_masks_follow_the_actual_backend_not_the_environment(monkeypatch, flex_env):
    """A torch-backend LM must get dense masks even if OLMO2_FLEX_ATTN=1 is set."""
    from olmo_core.nn.attention import AttentionBackendName

    if flex_env:
        monkeypatch.setenv("OLMO2_FLEX_ATTN", "1")
    else:
        monkeypatch.delenv("OLMO2_FLEX_ATTN", raising=False)
    torch.manual_seed(0)
    cfg = _tiny_multimodal_cfg()
    cfg.lm = TransformerConfig.olmo2_1M(
        vocab_size=_LM_VOCAB, attn_backend=AttentionBackendName.torch
    )
    model = cfg.build(init_device="cpu").eval()
    input_ids, images, idx = _make_inputs(batch=2, seq_len=16)
    # Two examples packed per row: the second must not see the first.
    example_ids = torch.tensor([[0] * 8 + [1] * 8] * 2)
    with torch.no_grad():
        masked = model(input_ids, images=images, pooled_patches_idx=idx, example_ids=example_ids)
        unmasked = model(input_ids, images=images, pooled_patches_idx=idx)
    assert not torch.allclose(masked, unmasked)


def test_vision_sdpa_cpu_dropout():
    from olmo_core.nn.vision.sdpa import vision_scaled_dot_product_attention

    q = torch.randn(1, 2, 4, 8)
    out = vision_scaled_dot_product_attention(q, q, q, dropout_p=0.1)
    assert out.shape == q.shape


def test_mixed_flex_and_torch_backends_are_rejected():
    from olmo_core.exceptions import OLMoConfigurationError
    from olmo_core.nn.attention.backend import FlexAttentionBackend

    model = _tiny_multimodal_cfg().build(init_device="cpu").eval()
    blocks = list(model.lm.blocks.values())
    assert len(blocks) >= 2
    blocks[0].attention.backend = FlexAttentionBackend(head_dim=8, n_heads=4)  # type: ignore[assignment]
    input_ids, images, idx = _make_inputs(batch=1, seq_len=16)
    with pytest.raises(OLMoConfigurationError, match="mixing FlexAttention"):
        model(input_ids, images=images, pooled_patches_idx=idx)


def test_sliding_window_flex_blocks_are_rejected():
    from olmo_core.exceptions import OLMoConfigurationError
    from olmo_core.nn.attention.backend import FlexAttentionBackend

    model = _tiny_multimodal_cfg().build(init_device="cpu").eval()
    for block in model.lm.blocks.values():
        block.attention.backend = FlexAttentionBackend(  # type: ignore[assignment]
            head_dim=8, n_heads=4, window_size=(4, 0)
        )
    input_ids, images, idx = _make_inputs(batch=1, seq_len=16)
    with pytest.raises(OLMoConfigurationError, match="sliding"):
        model(input_ids, images=images, pooled_patches_idx=idx)


@pytest.mark.parametrize("embed_scale", [None, 32.0])
def test_splice_before_embedding_norm_matches_text_rms_and_backprops(embed_scale):
    """Image features are spliced before ``embed_scale`` and ``lm.embedding_norm``, keeping
    image and text embeddings at the exact same RMS entering block 0 without letting
    ``embed_scale * emb[<im_patch>]`` dominate visual features."""
    from olmo_core.nn.layer_norm import LayerNormConfig, LayerNormType

    torch.manual_seed(7)
    cfg = _tiny_multimodal_cfg()
    cfg.splice_before_embedding_norm = True
    cfg.lm.embedding_norm = LayerNormConfig(name=LayerNormType.rms, eps=1e-6, bias=False)
    cfg.lm.embed_scale = embed_scale
    cfg.connector.pre_norm = True

    model = cfg.build(init_device="cpu")
    with torch.no_grad():
        assert model.lm.embedding_norm is not None
        model.lm.embedding_norm.weight.fill_(0.005)
        model.lm.embeddings.weight.normal_(std=0.02)

    input_ids, images, idx = _make_inputs(batch=1, seq_len=16)
    n_patches = int((input_ids == cfg.image_patch_token_id).sum().item())
    spiky = torch.randn(n_patches, cfg.lm.d_model) * 0.5
    spiky[0] = torch.randn(cfg.lm.d_model) * 100.0

    # Verify splicing before embed_scale preserves visual feature diversity instead of
    # collapsing every patch toward a constant ``embed_scale * emb[<im_patch>]`` vector.
    diverse_ids = torch.full((1, 8), cfg.image_patch_token_id, dtype=torch.long)
    diverse = torch.randn(8, cfg.lm.d_model) * 0.5
    h = model.embed_and_splice(diverse_ids, diverse)
    img_h = torch.nn.functional.normalize(h.reshape(-1, cfg.lm.d_model), dim=-1)
    off_diag = img_h @ img_h.T - torch.eye(8)
    assert float(off_diag.sum() / (8 * 7)) < 0.25

    model.set_input_diagnostics(True)
    model(input_ids, encoded_image_features=spiky)
    diag = model.pop_input_diagnostics()
    assert float(diag["text embedding RMS"]) == pytest.approx(0.005, rel=0.05)
    assert float(diag["spliced image embedding RMS"]) == pytest.approx(0.005, rel=0.05)

    model.zero_grad(set_to_none=True)
    model(input_ids, images=images, pooled_patches_idx=idx).pow(2).mean().backward()
    for p in (
        model.lm.embeddings.weight,
        model.lm.embedding_norm.weight,
        model.connector.input_norm.weight,  # type: ignore[union-attr]
        model.connector.projector_input_norm.weight,  # type: ignore[union-attr]
    ):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_splice_after_embedding_norm_matches_post_norm_order():
    """``splice_before_embedding_norm=False`` applies ``embed_scale`` and ``embedding_norm``
    before adding projected image features, matching checkpoints trained with post-norm splice."""
    from olmo_core.nn.layer_norm import LayerNormConfig, LayerNormType

    torch.manual_seed(11)
    cfg = _tiny_multimodal_cfg()
    assert cfg.splice_before_embedding_norm is False
    cfg.lm.embedding_norm = LayerNormConfig(name=LayerNormType.rms, eps=1e-6, bias=False)
    cfg.lm.embed_scale = 32.0
    model = cfg.build(init_device="cpu").eval()

    input_ids, _, _ = _make_inputs(batch=1, seq_len=16)
    n_patches = int((input_ids == cfg.image_patch_token_id).sum().item())
    img_feats = torch.randn(n_patches, cfg.lm.d_model)

    with torch.no_grad():
        got = model.embed_and_splice(input_ids, img_feats)
        expected = model.lm.embedding_norm(model.lm.embeddings(input_ids) * 32.0)  # type: ignore[misc]
        positions = (input_ids.view(-1) == cfg.image_patch_token_id).nonzero().squeeze(1)
        expected = expected.contiguous()
        expected.view(-1, cfg.lm.d_model).index_add_(0, positions, img_feats)
    torch.testing.assert_close(got, expected)
