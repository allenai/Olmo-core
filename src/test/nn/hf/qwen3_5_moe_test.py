import pytest
import torch

from olmo_core.config import DType
from olmo_core.nn.attention import AttentionBackendName
from olmo_core.nn.hf.convert import convert_qwen3_5_moe_state_from_hf
from olmo_core.nn.moe.v2.qwen import build_qwen3_moe_config_from_hf_config
from olmo_core.testing.utils import requires_fla, requires_gpu

transformers = pytest.importorskip("transformers")

pytestmark = pytest.mark.skipif(
    not hasattr(transformers, "Qwen3_5MoeForCausalLM"),
    reason="transformers lacks Qwen3.5-MoE support",
)

N_EXPERTS = 8
MOE_INTER = 32


def _tiny_hf_model():
    hf_config = transformers.Qwen3_5MoeTextConfig(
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
        num_experts=N_EXPERTS,
        num_experts_per_tok=2,
        moe_intermediate_size=MOE_INTER,
        shared_expert_intermediate_size=MOE_INTER,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    hf_model = transformers.Qwen3_5MoeForCausalLM(hf_config).eval()
    # HF zero-initialises the (1 + w) norms and some projections; randomise every weight so the
    # norm transform, the gate/up split and the shared-expert gate are all exercised.
    with torch.no_grad():
        for name, param in hf_model.named_parameters():
            param.normal_(0.0, 0.1 if "norm" in name else 0.05)
    return hf_model


def _olmo_model(hf_config, device: str = "cpu"):
    config = build_qwen3_moe_config_from_hf_config(
        hf_config.to_dict(),
        attention_backend=AttentionBackendName.torch,
        dtype=DType.float32,
        router_aux_loss_weight=None,
    )
    return config.build(init_device=device).eval()


@requires_fla
def test_qwen3_5_moe_convert_strict_load():
    hf_model = _tiny_hf_model()
    hf_state = dict(hf_model.state_dict())
    # Released checkpoints carry multi-token-prediction weights; they are not part of the model.
    hf_state["mtp.fc.weight"] = torch.zeros(4, 4)

    olmo_model = _olmo_model(hf_model.config)
    converted = convert_qwen3_5_moe_state_from_hf(hf_model.config, hf_state)
    olmo_model.load_state_dict(converted, strict=True)

    # HF fuses the routed experts as [gate; up]; MoE-v2 keeps [up; gate].
    gate_up = hf_state["model.layers.0.mlp.experts.gate_up_proj"]
    w_up_gate = converted["blocks.0.routed_experts.w_up_gate"]
    torch.testing.assert_close(w_up_gate[:, :MOE_INTER], gate_up[:, MOE_INTER:])
    torch.testing.assert_close(w_up_gate[:, MOE_INTER:], gate_up[:, :MOE_INTER])
    # qwen_rms multiplies by the weight, HF by (1 + weight).
    torch.testing.assert_close(
        converted["blocks.0.attention_norm.weight"],
        hf_state["model.layers.0.input_layernorm.weight"] + 1,
    )


@requires_gpu
@requires_fla
def test_qwen3_5_moe_matches_huggingface():
    device = torch.device("cuda")
    hf_model = _tiny_hf_model().to(device)
    olmo_model = _olmo_model(hf_model.config)
    olmo_model.load_state_dict(
        convert_qwen3_5_moe_state_from_hf(hf_model.config, hf_model.state_dict()), strict=True
    )
    olmo_model = olmo_model.to(device)

    input_ids = torch.randint(0, hf_model.config.vocab_size, (2, 16), device=device)
    with torch.no_grad():
        hf_logits = hf_model(input_ids=input_ids).logits
        olmo_logits = olmo_model(input_ids)

    diff = (hf_logits - olmo_logits).abs()
    print(f"Logits diff mean: {diff.mean().item():.2e}, max: {diff.max().item():.2e}")
    torch.testing.assert_close(hf_logits, olmo_logits, rtol=1e-3, atol=5e-3)
