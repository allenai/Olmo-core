from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from olmo_core.train.callbacks.checkpointer import CheckpointerCallback


@pytest.mark.parametrize('timeout', [10.0, 600.0])
def test_async_finalization_wait_uses_configured_timeout(monkeypatch, timeout):
    cb = CheckpointerCallback(finalize_timeout=timeout)
    cb.trainer = SimpleNamespace(checkpointer=SimpleNamespace(dir_is_checkpoint=Mock(return_value=True)))
    cb._latest_checkpoint_path = '/checkpoint/step12200'
    future = Future()
    future.set_result(None)
    cb._future = future
    wait = Mock(side_effect=lambda condition, message, **kwargs: condition())
    monkeypatch.setattr('olmo_core.train.callbacks.checkpointer.wait_for', wait)
    monkeypatch.setattr('olmo_core.train.callbacks.checkpointer.get_rank', lambda: 0)
    assert cb._await_last_checkpoint() is future
    assert wait.call_args.kwargs == {'timeout': timeout}
    assert cb._future is None


def test_nonblocking_pending_save_does_not_wait():
    cb = CheckpointerCallback(finalize_timeout=600)
    cb._future = Future()
    assert cb._await_last_checkpoint(blocking=False) is None
    assert cb.checkpoint_pending


@pytest.mark.parametrize('async_final', [False, True])
def test_final_checkpoint_respects_async_setting_and_waits(monkeypatch, async_final):
    cb = CheckpointerCallback(save_async=True, final_save_async=async_final)
    cb.trainer = SimpleNamespace(global_step=16628)
    events = []
    monkeypatch.setattr(cb, '_save_checkpoint', lambda **kwargs: events.append(('save', kwargs)) or '/checkpoint')
    monkeypatch.setattr(cb, '_trim_checkpoints', lambda: None)
    monkeypatch.setattr(cb, '_await_last_checkpoint', lambda: events.append(('wait', {})))
    cb.post_train()
    assert events == [('save', {'save_async': async_final}), ('wait', {})]


def test_default_checkpoint_behavior_unchanged():
    cb = CheckpointerCallback()
    assert cb.finalize_timeout == 10.0
    assert cb.final_save_async is False
