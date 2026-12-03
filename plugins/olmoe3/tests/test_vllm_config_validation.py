"""vLLM executor config checks."""

import sys
from pathlib import Path

import pytest

OLMOE3_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(OLMOE3_DIR / "vllm_plugin" / "src"))

from olmoe3_vllm_plugin.validation import validate_hf_config  # noqa: E402


def _small_config(**overrides):
    configuration = pytest.importorskip("olmo_core.nn.moe.v2.hf.configuration_olmo3moe")
    settings = dict(
        vocab_size=128,
        hidden_size=128,
        attention_hidden_size=128,
        head_dim=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        dense_mlp_intermediate_size=128,
        moe_intermediate_size=128,
        n_routed_experts=8,
        num_experts_per_tok=2,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=128,
        use_peri_ln=True,
        embed_norm=True,
        use_rope=False,
        attention_gate_type="elementwise",
    )
    settings.update(overrides)
    return configuration.Olmo3MoeConfig(**settings)


def test_accepts_global_load_balancing_without_emo_pool() -> None:
    # Midtraining and long-context export this: global load balancing, EMO off.
    validate_hf_config(
        _small_config(global_load_balancing=True, emo_eval_document_expert_pool=None)
    )


def test_accepts_emo_pool_with_every_expert() -> None:
    validate_hf_config(_small_config(global_load_balancing=True, emo_eval_document_expert_pool=8))


@pytest.mark.parametrize("global_load_balancing", [True, False])
def test_rejects_restricted_emo_eval_pool(global_load_balancing: bool) -> None:
    config = _small_config(
        global_load_balancing=global_load_balancing, emo_eval_document_expert_pool=4
    )
    with pytest.raises(ValueError, match="EMo evaluation pool"):
        validate_hf_config(config)
