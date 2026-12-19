import torch

from olmo_core.nn.attention import AttentionBackendName
from olmo_core.nn.attention.backend import TorchAttentionBackend
from olmo_core.nn.buffer_cache import BufferCache
from olmo_core.nn.moe.mlp import MoEMLP
from olmo_core.nn.moe.parallel_mlp import ParallelMLP


def test_buffer_cache():
    cache = BufferCache()
    cache["a"] = torch.tensor(1)
    cache["b"] = torch.tensor(2)
    assert set(cache) == {"a", "b"}
    assert len(cache) == 2
    assert cache["a"].item() == 1
    assert (x := cache.get("a")) is not None and x.item() == 1

    cache2 = cache.with_namespace("foo")
    assert len(cache2) == 0
    cache2["a"] = torch.tensor(3)
    assert len(cache2) == 1
    assert cache2["a"].item() == 3
    assert cache2["a"].item() == 3
    assert (x := cache2.get("a")) is not None and x.item() == 3
    assert len(cache) == 2
    assert cache["a"].item() == 1


def test_attention_backend_keeps_empty_buffer_cache():
    shared_cache = BufferCache()
    backend1 = AttentionBackendName.torch.build(
        head_dim=16, n_heads=4, window_size=(4, 0), cache=shared_cache
    )
    backend2 = AttentionBackendName.torch.build(
        head_dim=16, n_heads=4, window_size=(4, 0), cache=shared_cache
    )
    assert isinstance(backend1, TorchAttentionBackend)
    assert isinstance(backend2, TorchAttentionBackend)
    assert backend1.cache is not None
    assert backend2.cache is not None
    assert backend1.cache._data is shared_cache._data
    assert backend2.cache._data is shared_cache._data

    backend1.warmup_cache(8, torch.device("cpu"))
    assert len(backend1.cache) == 1
    assert len(backend2.cache) == 1
    mask1 = backend1._get_sliding_window_mask(8, 8, torch.device("cpu"), (4, 0))
    mask2 = backend2._get_sliding_window_mask(8, 8, torch.device("cpu"), (4, 0))
    assert mask1 is mask2


def test_parallel_mlp_keeps_empty_buffer_cache():
    shared_cache = BufferCache()
    mlp1 = ParallelMLP(
        mlp=MoEMLP(d_model=16, hidden_size=32, num_experts=4),
        top_k=2,
        capacity_factor=1.0,
        cache=shared_cache,
    )
    mlp2 = ParallelMLP(
        mlp=MoEMLP(d_model=16, hidden_size=32, num_experts=4),
        top_k=2,
        capacity_factor=1.0,
        cache=shared_cache,
    )
    assert mlp1._cache is shared_cache
    assert mlp2._cache is shared_cache
