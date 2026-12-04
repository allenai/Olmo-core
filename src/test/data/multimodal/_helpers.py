"""Shared CPU test helpers for multimodal dataset unit tests."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import pytest


class FakeTokenizer:
    """Minimal offline char-level tokenizer that records templated prompts and encoded strings."""

    eos_token_id = 1
    bos_token_id = 0

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.encoded: list[str] = []

    def apply_chat_template(
        self,
        messages: Sequence[dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        content = messages[0]["content"]
        self.prompts.append(content)
        text = f"<|im_start|>user\n{content}<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        return text

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        self.encoded.append(text)
        return [(ord(c) % 80) + 20 for c in text]


def contains_subseq(seq: Sequence[int] | np.ndarray, sub: Sequence[int]) -> bool:
    """Return whether ``sub`` occurs contiguously inside ``seq``."""
    arr = np.asarray(seq)
    needle = np.asarray(sub)
    if len(needle) == 0 or len(needle) > len(arr):
        return False
    windows = np.lib.stride_tricks.sliding_window_view(arr, len(needle))
    return bool((windows == needle).all(axis=1).any())


def assert_high_res_sampling(
    build_fn: Callable[..., Any],
    *,
    expected_low: int = 3,
    expected_high: int = 7,
    index: int = 0,
    use_get: bool = True,
    check_off_identical: bool = True,
    n_epochs: int = 24,
) -> None:
    """Assert standard ``p_high_res`` crop-budget sampling invariants on a dataset factory.

    ``build_fn(**kwargs)`` must accept ``p_high_res`` and optional ``high_res_max_crops`` and
    return a built dataset configured with ``max_crops=expected_low - 1`` and default
    ``high_res_max_crops=expected_high - 1``.
    """

    def _fetch(ds: Any, epoch: int = 0) -> dict[str, np.ndarray]:
        if use_get:
            return ds.get(index, epoch)
        ds.set_epoch(epoch)
        return ds[index]

    low = _fetch(build_fn())
    high = _fetch(build_fn(p_high_res=1.0))
    assert low["images"].shape[0] == expected_low
    assert high["images"].shape[0] == expected_high
    assert len(high["input_ids"]) > len(low["input_ids"])
    assert high["loss_masks"].sum() == pytest.approx(low["loss_masks"].sum())

    if check_off_identical:
        off = _fetch(build_fn(p_high_res=0.0))
        np.testing.assert_array_equal(low["input_ids"], off["input_ids"])
        np.testing.assert_array_equal(low["images"], off["images"])

    mixed = build_fn(p_high_res=0.5)
    crops = []
    for epoch in range(n_epochs):
        c = _fetch(mixed, epoch)["images"].shape[0]
        crops.append(c)
        assert _fetch(mixed, epoch)["images"].shape[0] == c
    assert set(crops) == {expected_low, expected_high}
