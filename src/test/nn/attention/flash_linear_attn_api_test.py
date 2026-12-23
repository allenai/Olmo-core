import pytest
import torch

from olmo_core.nn.attention import KimiDeltaAttentionConfig
from olmo_core.nn.attention import flash_linear_attn_api as api
from olmo_core.nn.attention import kda


@pytest.mark.parametrize("entrypoint", ["build", "dispatch"])
@pytest.mark.parametrize(
    "missing,message",
    [
        ("package", "requires the kernel-fun package"),
        ("cuda13", "requires the CUDA 13 CuTe DSL"),
    ],
)
def test_experimental_kda_rejects_incompatible_installation(
    monkeypatch, entrypoint, missing, message
):
    # These errors must surface before importing or launching GPU kernels, even
    # on a machine that cannot run FLA. Cover layer construction and direct dispatch.
    monkeypatch.setattr(kda, "has_fla", lambda: True)
    monkeypatch.setattr(api, "has_fla", lambda: True)
    monkeypatch.setattr(api, "kernel_fun", None if missing == "package" else object())
    monkeypatch.setattr(api, "_has_cuda13_cute", False)
    with pytest.raises(RuntimeError, match=message):
        if entrypoint == "build":
            KimiDeltaAttentionConfig(n_heads=2, use_experimental_kernels=True).build(
                256, layer_idx=0, n_layers=1, init_device="meta"
            )
        else:
            x = torch.empty(0)
            api.dispatch_chunk_kda(
                q=x, k=x, v=x, g=x, beta=x, A_log=x, dt_bias=x, use_experimental_kernels=True
            )


@pytest.mark.parametrize(
    "allow_neg_eigval,dtype,use_experimental_kernels,has_cu_doc_lens,expected",
    [
        (True, torch.bfloat16, False, False, True),
        (True, torch.bfloat16, False, True, True),
        (True, torch.float16, False, True, True),
        (True, torch.float32, False, True, False),
        (False, torch.bfloat16, False, True, False),
        (True, torch.bfloat16, True, False, False),
        (True, torch.bfloat16, True, True, True),
    ],
)
def test_should_promote_chunk_kda_to_fp32(
    allow_neg_eigval: bool,
    dtype: torch.dtype,
    use_experimental_kernels: bool,
    has_cu_doc_lens: bool,
    expected: bool,
):
    cu_doc_lens = torch.tensor([0, 64], dtype=torch.int32) if has_cu_doc_lens else None
    assert (
        kda._should_promote_chunk_kda_to_fp32(
            allow_neg_eigval=allow_neg_eigval,
            dtype=dtype,
            use_experimental_kernels=use_experimental_kernels,
            cu_doc_lens=cu_doc_lens,
        )
        is expected
    )
