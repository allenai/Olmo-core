"""CPU contracts; deliberately not a claim of GPU executor parity."""

import pytest

# These run in the olmoe3-plugins CI environment; the root environment lacks the
# vLLM plugin and the pinned core's HF model code.
pytest.importorskip("olmoe3_vllm_plugin")
pytest.importorskip("olmo_core.nn.moe.v2.hf")

import torch  # noqa: E402
from olmoe3_transformers_plugin import register  # noqa: E402
from olmoe3_vllm_plugin.norm import CoreRMSNorm, PerHeadRMSNorm  # noqa: E402


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("headwise", [False, True])
def test_core_normalization_rounding(dtype, headwise):
    torch.manual_seed(23)
    module = PerHeadRMSNorm(4, 8, 1e-6) if headwise else CoreRMSNorm(8, 1e-6)
    module = module.to(dtype=dtype)
    with torch.no_grad():
        module.weight.copy_(torch.randn_like(module.weight))
    x = torch.randn(2, 3, 4, 8, dtype=dtype)
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    expected = (normalized * module.weight.float()).to(dtype)
    torch.testing.assert_close(module(x), expected, rtol=0, atol=0)


def test_transformers_registration_is_idempotent():
    from transformers import AutoConfig

    from olmo_core.nn.moe.v2.hf.configuration_olmo3moe import Olmo3MoeConfig

    register()
    register()
    assert isinstance(AutoConfig.for_model("olmo3moe"), Olmo3MoeConfig)


@pytest.mark.parametrize("emo", [False, True])
def test_auto_model_save_reload_preserves_hybrid_layout(tmp_path, emo):
    from olmoe3_transformers_plugin import Olmo3MoeConfig, Olmo3MoeForCausalLM
    from transformers import AutoModelForCausalLM

    register()
    config = Olmo3MoeConfig(
        vocab_size=32,
        hidden_size=128,
        attention_hidden_size=128,
        head_dim=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        dense_mlp_intermediate_size=128,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        n_routed_experts=4,
        num_experts_per_tok=2,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=128,
        latent_moe_dim=64,
        use_head_qk_norm=True,
        qk_norm_per_head_gains=True,
        scalable_softmax=True,
        use_rope=False,
        use_cache=False,
        emo_eval_document_expert_pool=4 if emo else None,
    )
    model = Olmo3MoeForCausalLM(config)
    model.save_pretrained(tmp_path)
    restored = AutoModelForCausalLM.from_pretrained(tmp_path)
    assert isinstance(restored, Olmo3MoeForCausalLM)
    assert restored.config.emo_eval_document_expert_pool == (4 if emo else None)
    assert restored.model.layers[1].self_attn.q_norm.weight.shape == (2, 64)
    assert restored.model.layers[1].self_attn.k_norm.weight.shape == (1, 64)
    assert restored.model.layers[1].self_attn.ssmax_scale.shape == (2,)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[name], atol=0, rtol=0)


@pytest.mark.parametrize("gating", ["softmax", "sigmoid"])
@pytest.mark.parametrize("normalization", [None, 1.0, 2.0])
@pytest.mark.parametrize("restore", [False, True])
def test_bf16_router_matches_hf(gating, normalization, restore):
    from functools import partial

    from olmoe3_transformers_plugin import Olmo3MoeConfig
    from olmoe3_vllm_plugin.routing import route_experts

    from olmo_core.nn.moe.v2.hf.modeling_olmo3moe import Olmo3MoeRouter

    config = Olmo3MoeConfig(
        hidden_size=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
        original_num_experts_per_tok=3,
        gating_function=gating,
        normalize_expert_weights=normalization,
        restore_weight_scale=restore,
    )
    torch.manual_seed(824)
    hf = Olmo3MoeRouter(config).bfloat16().eval()
    x = torch.randn(513, 32).bfloat16()
    logits = torch.nn.functional.linear(x.float(), hf.gate.weight.float())
    route = partial(route_experts, config=config)
    expected = hf(x)
    torch.testing.assert_close(route(x, logits, 2, False), expected, rtol=0, atol=0)
    assert expected[0].dtype == torch.float32
    # A second model's callback must not overwrite the first model's routing settings.
    other = partial(
        route_experts,
        config=Olmo3MoeConfig(
            gating_function="sigmoid" if gating == "softmax" else "softmax",
            normalize_expert_weights=None,
            restore_weight_scale=not restore,
        ),
    )
    other(x, logits, 2, False)
    torch.testing.assert_close(route(x, logits, 2, False), expected, rtol=0, atol=0)
