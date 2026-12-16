import importlib.util
import json
from pathlib import Path

import torch
import torch.distributed.checkpoint as dist_cp

from olmo_core.nn.attention.kda import KimiDeltaAttention

_SCRIPT = Path(__file__).parents[2] / "scripts" / "export_multimodal_olmoddp.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("export_multimodal_olmoddp", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _decay_only_attention() -> KimiDeltaAttention:
    # Only the module type and its decay parameters matter here; building a real KDA layer
    # needs flash-linear-attention.
    attention = object.__new__(KimiDeltaAttention)
    torch.nn.Module.__init__(attention)
    for name in ("A_log", "dt_bias", "weight"):
        setattr(attention, name, torch.nn.Parameter(torch.zeros(4)))
    attention.register_buffer("score_bias", torch.zeros(4))
    return attention


def test_export_keeps_kda_decay_parameters_in_fp32(tmp_path, monkeypatch):
    export = _load_script()
    monkeypatch.setattr(export, "build_model", lambda config, device: _decay_only_attention())
    # Not representable in bfloat16.
    value = torch.full((4,), 1.0 + 2.0**-12)
    (tmp_path / "config.json").write_text(json.dumps({}))
    dist_cp.save(
        {
            **{f"module.{name}.main": value.clone() for name in ("A_log", "dt_bias", "weight")},
            "model_buffer.score_bias": torch.arange(4.0),
        },
        checkpoint_id=str(tmp_path / "model_and_optim"),
        no_dist=True,
    )

    state_dict = export.export_state_dict(tmp_path, torch.bfloat16)

    for name in ("A_log", "dt_bias"):
        assert state_dict[name].dtype == torch.float32
        torch.testing.assert_close(state_dict[name], value, rtol=0, atol=0)
    assert state_dict["weight"].dtype == torch.bfloat16
    torch.testing.assert_close(state_dict["score_bias"].float(), torch.arange(4.0))
    # The reference restores the saved buffers too, or verifying would reject this export.
    export.verify_against_train_module(tmp_path, state_dict, torch.bfloat16)
