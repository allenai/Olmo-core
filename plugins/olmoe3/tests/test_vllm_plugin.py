from __future__ import annotations

import ast
import dataclasses
import importlib.util
import sys
import tomllib
from pathlib import Path

import pytest

PLUGIN = Path(__file__).parent.parent / "vllm_plugin"


def test_vllm_plugin_manifest_and_registration_are_wired() -> None:
    manifest = (PLUGIN / "pyproject.toml").read_text()
    init = (PLUGIN / "src/olmoe3_vllm_plugin/__init__.py").read_text()

    assert 'olmoe3_vllm_plugin = "olmoe3_vllm_plugin:register"' in manifest
    assert "\"flash-linear-attention==0.5.2; sys_platform == 'linux'\"" in manifest
    # vLLM comes from the eval job's own pin, never the plugin manifest.
    deps = tomllib.loads(manifest)["project"]["dependencies"]
    assert not any(dep.startswith("vllm") for dep in deps)
    assert "Olmo3MoeForCausalLM" in init
    assert "olmoe3_transformers_plugin.register()" in init


def test_vllm_model_declares_hybrid_kda_cache_and_exact_router() -> None:
    path = PLUGIN / "src/olmoe3_vllm_plugin/model.py"
    source = path.read_text()
    ast.parse(source)

    assert "from __future__ import annotations" not in source
    assert "MambaStateShapeCalculator.kda_state_shape" in source
    assert source.count("_olmoe3_kda_state_shape(") == 3
    assert source.count("num_k_heads=") == 3
    assert "recurrent_shape = (shapes[-1][0], value_head_dim, key_head_dim)" in source
    assert "MambaStateCopyFuncCalculator.kda_state_copy_func" in source
    assert "MambaStateDtypeCalculator.kda_state_dtype" in source
    assert "KimiGatedDeltaNetAttention" in source
    compat = (PLUGIN / "src/olmoe3_vllm_plugin/compat.py").read_text()
    ast.parse(compat)
    assert 'Version("0.19.1") <= VLLM_VERSION < Version("0.20")' in compat
    assert 'Version("0.26") <= VLLM_VERSION < Version("0.27")' in compat
    assert "class KimiGatedDeltaNetAttention(KimiDeltaAttention)" in compat
    assert "FusedMoE.make_expert_params_mapping" in compat
    assert "vllm.model_executor.layers.fla.ops.kda" in compat
    assert source.count("chunk_kda_expanded") == 2
    assert "result, final_state = prefill(" in source
    assert source.count("fused_recurrent_kda_expanded(") == 2
    assert "rectangular_fused_recurrent_kda" not in source
    assert "nn.Module.__init__(self)" in source
    assert "output = torch.empty_like(v)" in source
    assert "state_v_first=True" in source
    assert "triton.set_allocator(allocate)" in source
    assert "self._validate_rectangular_layout()" in source
    assert "vLLM KDA kernel returned the wrong value width" in source
    assert "initial_state=recurrent_state[state_indices].contiguous()" in source
    assert "vllm.model_executor.layers.kda" not in source
    assert "dynamic_arg_dims=" in source
    assert "Olmo3MoeModel(vllm_config=vllm_config, prefix=" in source
    assert "lambda prefix: Olmo3MoeDecoderLayer" in source
    assert source.count("input_ids: torch.Tensor | None") == 2
    assert source.count("positions: torch.Tensor") >= 2
    assert "partial(route_experts, config=config)" in source
    assert "custom_routing_function=self._route" in source
    assert 'prefix=f"{prefix}.latent_down_proj"' in source
    assert 'prefix=f"{prefix}.latent_up_proj"' in source
    assert "hidden_size=routed_hidden_size" in source
    assert "validate_hf_config(config)" in source
    # Larger-than-one-GPU models run pipeline parallel; the layers are not tensor-parallel sharded.
    assert "parallel.tensor_parallel_size != 1" in source
    assert "pipeline_parallel_size != 1" not in source
    assert "SupportsPP" in source and "is_pp_missing_parameter(name, self)" in source
    validation = (PLUGIN / "src/olmoe3_vllm_plugin/validation.py").read_text()
    assert "config.latent_moe_dim is not None and config.latent_moe_bias" in validation
    pool_check = "config.emo_eval_document_expert_pool not in (None, config.n_routed_experts)"
    assert pool_check in validation
    routing = (PLUGIN / "src/olmoe3_vllm_plugin/routing.py").read_text()
    assert "gating_output: torch.Tensor" in routing
    assert "topk: int" in routing
    assert "torch.linalg.vector_norm" in routing
    assert "fused_moe_make_expert_params_mapping" in source
    assert 'replace(".router.gate.weight", ".router.weight")' in source
    # Hero-recipe full attention: per-head QK gains and position-driven Scalable-Softmax.
    assert 'getattr(config, "qk_norm_per_head_gains", False)' in source
    assert "self.scalable_softmax = config.scalable_softmax" in source
    assert "(positions + 1).log()" in source


def test_register_explains_missing_transformers_plugin(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(PLUGIN / "src"))
    monkeypatch.setitem(sys.modules, "olmoe3_transformers_plugin", None)
    monkeypatch.delitem(sys.modules, "olmoe3_vllm_plugin", raising=False)
    import olmoe3_vllm_plugin

    with pytest.raises(ImportError, match="requires olmoe3-transformers-plugin"):
        olmoe3_vllm_plugin.register()


def _load_plugin_module(name: str):
    spec = importlib.util.spec_from_file_location(
        f"_olmoe3_{name}", PLUGIN / f"src/olmoe3_vllm_plugin/{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclasses.dataclass
class _RouterConfig:
    gating_function: str = "softmax"
    normalize_expert_weights: float | None = 1.0
    restore_weight_scale: bool = True
    original_num_experts_per_tok: int | None = None


def test_kept_expert_routing_matches_softmax_over_kept_experts() -> None:
    import torch

    routing = _load_plugin_module("routing")
    torch.manual_seed(0)
    num_experts, top_k = 32, 4
    logits = torch.randn(64, num_experts)
    keep = torch.zeros(num_experts, dtype=torch.bool)
    keep[torch.randperm(num_experts)[:8]] = True
    weights, indices = routing.route_experts(
        None, logits, top_k, False, config=_RouterConfig(), keep=keep
    )

    assert keep[indices].all()
    # L1 normalization of the full softmax restricted to the kept set equals a softmax
    # over the kept logits alone, which is what pruning the dropped experts computes.
    kept = logits.masked_fill(~keep, float("-inf")).softmax(-1)
    ref_weights, ref_indices = kept.topk(top_k, dim=-1)
    ref_weights = ref_weights / ref_weights.sum(-1, keepdim=True) * top_k
    torch.testing.assert_close(indices, ref_indices)
    torch.testing.assert_close(weights, ref_weights)
    # No mask leaves routing unchanged.
    full_w, full_i = routing.route_experts(None, logits, top_k, False, config=_RouterConfig())
    torch.testing.assert_close(full_i, logits.softmax(-1).topk(top_k, dim=-1).indices)


def test_keep_file_is_validated(tmp_path, monkeypatch) -> None:
    import json

    import torch

    expert_keep = _load_plugin_module("expert_keep")
    monkeypatch.delenv(expert_keep.KEEP_ENV, raising=False)
    assert expert_keep.load_keep_mask(1, 16, 2) is None

    path = tmp_path / "keep.json"
    path.write_text(json.dumps({"n_routed_experts": 16, "layers": {"1": [0, 5, 9]}}))
    monkeypatch.setenv(expert_keep.KEEP_ENV, str(path))
    mask = expert_keep.load_keep_mask(1, 16, 2)
    assert mask.dtype == torch.bool and mask.nonzero().flatten().tolist() == [0, 5, 9]
    with pytest.raises(ValueError, match="no keep set for MoE layer 2"):
        expert_keep.load_keep_mask(2, 16, 2)
    with pytest.raises(ValueError, match="fewer than top-k"):
        expert_keep.load_keep_mask(1, 16, 4)
    with pytest.raises(ValueError, match="model has 32"):
        expert_keep.load_keep_mask(1, 32, 2)


def test_vllm_model_installs_keep_mask_on_sparse_layers() -> None:
    source = (PLUGIN / "src/olmoe3_vllm_plugin/model.py").read_text()
    assert "load_keep_mask(\n            extract_layer_index(prefix)" in source
    assert 'self.register_buffer("expert_keep", keep, persistent=False)' in source
    assert "keep=self.expert_keep" in source
