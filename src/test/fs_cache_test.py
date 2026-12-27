import os
import re

import pytest

import olmo_core.data.multimodal.fs_cache as multimodal_fs_cache
import olmo_core.fs_cache as fs_cache


def test_fs_cache(tmp_path):
    _CACHE_MISSES = 0

    @fs_cache.maybe_cache()
    def foo(x: int) -> int:
        nonlocal _CACHE_MISSES
        _CACHE_MISSES += 1
        return x * 2

    os.environ[fs_cache.CACHE_DIR_ENV_VAR] = str(tmp_path)
    try:
        foo(x=2)
        assert _CACHE_MISSES == 1
        foo(x=2)
        assert _CACHE_MISSES == 1

        foo(x=4)
        assert _CACHE_MISSES == 2
    finally:
        os.environ.pop(fs_cache.CACHE_DIR_ENV_VAR)

    foo(x=2)
    assert _CACHE_MISSES == 3


@pytest.mark.parametrize("use_multimodal_env", [False, True])
def test_fs_cache_cross_module_isolation(tmp_path, monkeypatch, use_multimodal_env: bool):
    env_var = (
        "OLMO_CORE_TEST_CUSTOM_CACHE_DIR" if use_multimodal_env else fs_cache.CACHE_DIR_ENV_VAR
    )
    monkeypatch.setenv(env_var, str(tmp_path))

    decorator = (
        multimodal_fs_cache.maybe_cache_env(env_var)
        if use_multimodal_env
        else fs_cache.maybe_cache()
    )

    calls_a = 0
    calls_b = 0

    def fn_a(x: int) -> str:
        nonlocal calls_a
        calls_a += 1
        return f"module_a:{x}"

    def fn_b(x: int) -> str:
        nonlocal calls_b
        calls_b += 1
        return f"module_b:{x}"

    fn_a.__module__ = "pkg.module_a"
    fn_a.__qualname__ = "compute"
    fn_b.__module__ = "pkg.module_b"
    fn_b.__qualname__ = "compute"

    cached_a = decorator(fn_a)
    cached_b = decorator(fn_b)

    assert cached_a(7) == "module_a:7"
    assert cached_b(7) == "module_b:7"
    assert calls_a == 1
    assert calls_b == 1

    # Second call hits each function's own cache entry.
    assert cached_a(7) == "module_a:7"
    assert cached_b(7) == "module_b:7"
    assert calls_a == 1
    assert calls_b == 1


def test_multimodal_maybe_cache_env_nested_and_condition(tmp_path, monkeypatch):
    env_var = "OLMO_CORE_TEST_MM_CACHE_DIR"
    monkeypatch.setenv(env_var, str(tmp_path))

    misses = 0

    @multimodal_fs_cache.maybe_cache_env(env_var, condition=lambda x: x > 0)
    def local_compute(x: int) -> int:
        nonlocal misses
        misses += 1
        return x * 10

    assert local_compute(3) == 30
    assert misses == 1
    assert local_compute(3) == 30
    assert misses == 1

    # Condition False bypasses cache.
    assert local_compute(0) == 0
    assert local_compute(0) == 0
    assert misses == 3


@pytest.mark.parametrize("empty_value", ["", "   "])
@pytest.mark.parametrize("use_multimodal_env", [False, True])
def test_fs_cache_empty_env_var_disables_caching(
    tmp_path, monkeypatch, empty_value: str, use_multimodal_env: bool
):
    env_var = "OLMO_CORE_TEST_EMPTY_CACHE_DIR" if use_multimodal_env else fs_cache.CACHE_DIR_ENV_VAR
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(env_var, empty_value)

    decorator = (
        multimodal_fs_cache.maybe_cache_env(env_var)
        if use_multimodal_env
        else fs_cache.maybe_cache()
    )

    calls = 0

    @decorator
    def compute(x: int) -> int:
        nonlocal calls
        calls += 1
        return x + 1

    assert compute(5) == 6
    assert compute(5) == 6
    assert calls == 2
    assert list(tmp_path.iterdir()) == []


def test_make_cache_key_sanitizes_and_prevents_prefix_collision():
    def fn_angles(x: int) -> int:
        return x

    def fn_underscores(x: int) -> int:
        return x

    fn_angles.__module__ = "pkg.mod"
    fn_angles.__qualname__ = "outer.<locals>.fn"
    fn_underscores.__module__ = "pkg.mod"
    fn_underscores.__qualname__ = "outer._locals_.fn"

    key_angles = fs_cache._make_cache_key(fn_angles, (1,), {})
    key_underscores = fs_cache._make_cache_key(fn_underscores, (1,), {})

    assert re.fullmatch(r"[A-Za-z0-9_.-]+", key_angles)
    assert re.fullmatch(r"[A-Za-z0-9_.-]+", key_underscores)
    assert key_angles != key_underscores
    assert len(key_angles) <= fs_cache._MAX_KEY_PREFIX_LEN + 1 + 64
