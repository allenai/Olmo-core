from __future__ import annotations

import sys
from pathlib import Path

PLUGIN_SRC = Path(__file__).parent.parent / "transformers_plugin" / "src"
sys.path.insert(0, str(PLUGIN_SRC))


def test_plugin_registers_olmo3moe_auto_config() -> None:
    import olmoe3_transformers_plugin as plugin
    from transformers import AutoConfig

    plugin.register()
    config = AutoConfig.for_model(
        plugin.MODEL_TYPE,
        vocab_size=128,
        hidden_size=32,
        attention_hidden_size=32,
        head_dim=8,
        dense_mlp_intermediate_size=64,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        n_routed_experts=32,
        num_experts_per_tok=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        use_rope=False,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=16,
        layer_types=["linear_attention", "full_attention"],
        dense_layers_indices=[0],
        emo_min_document_expert_pool=16,
        emo_max_document_expert_pool=32,
        emo_eval_document_expert_pool=32,
        emo_eos_token_id=100257,
        global_load_balancing=True,
        latent_moe_dim=16,
    )

    assert config.latent_moe_dim == 16
    assert config.emo_eval_document_expert_pool == config.n_routed_experts
    assert config.global_load_balancing is True


def test_conversion_folds_completedp_residual_multiplier() -> None:
    import pytest
    import torch
    from olmoe3_transformers_plugin.convert_checkpoint import (
        fold_residual_multiplier,
        pop_completedp_residual_multiplier,
    )

    n_layers = 32
    config_dict = {
        "n_layers": n_layers,
        "block": {"use_pre_norm": False},
        "block_overrides": {"3": {"use_pre_norm": False}},
        "completedp": {"base_width": 64, "base_depth": 16, "alpha": 1.0},
    }

    # 32 blocks against the 16-block base with alpha = 1.
    assert pop_completedp_residual_multiplier(config_dict) == 0.5
    assert "completedp" not in config_dict
    assert pop_completedp_residual_multiplier(config_dict) == 1.0

    state = {
        f"blocks.{i}.{norm}.weight": torch.full((4,), 3.0)
        for i in range(n_layers)
        for norm in ("attention_norm", "feed_forward_norm", "attention_input_norm")
    }
    fold_residual_multiplier(state, n_layers, 0.5)
    for key, value in state.items():
        expected = 3.0 if "input_norm" in key else 1.5
        assert torch.equal(value, torch.full((4,), expected)), key

    pre_norm = {
        "n_layers": n_layers,
        "block": {"use_pre_norm": True},
        "completedp": {"base_width": 64, "base_depth": 16},
    }
    with pytest.raises(NotImplementedError, match="use_pre_norm=False"):
        pop_completedp_residual_multiplier(pre_norm)


def test_conversion_config_needs_neither_fa4_nor_kernel_fun() -> None:
    from olmoe3_transformers_plugin.convert_checkpoint import (
        _use_fla_kda_kernels,
        _use_torch_attention,
    )

    config_dict = {
        "block": {"sequence_mixer": {"_CLASS_": "x.KDAConfig", "use_experimental_kernels": True}},
        "block_overrides": {
            "3": {
                "sequence_mixer": {
                    "_CLASS_": "olmo_core.nn.attention.AttentionConfig",
                    "backend": "flash_4",
                    "use_flash": True,
                }
            }
        },
        "layers": [{"_CLASS_": "olmo_core.nn.attention.AttentionConfig", "backend": "torch"}],
    }
    _use_fla_kda_kernels(config_dict)
    _use_torch_attention(config_dict)

    assert config_dict["block"]["sequence_mixer"]["use_experimental_kernels"] is False
    full_attention = config_dict["block_overrides"]["3"]["sequence_mixer"]
    assert full_attention["backend"] == "torch"
    assert full_attention["use_flash"] is False
