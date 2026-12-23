from pathlib import Path

import numpy as np
import pytest
import torch

from olmo_core.data.collator import DataCollator, PaddingDirection
from olmo_core.data.composable.sampling_document_source import SamplingDocumentSource
from olmo_core.data.composable.sampling_token_source import SamplingTokenSource
from olmo_core.data.composable.token_source import (
    ConcatenatedTokenSource,
    InMemoryDocumentSource,
    InMemoryTokenSource,
)
from olmo_core.data.tokenizer import TokenizerConfig
from olmo_core.data.utils import get_labels


@pytest.mark.parametrize("kind", ["concat", "sample", "document"])
@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_masks(tmp_path: Path, kind: str, reverse: bool):
    doc = kind == "document"
    cls = InMemoryDocumentSource if doc else InMemoryTokenSource
    kwargs = (
        {"tokenizer": TokenizerConfig(vocab_size=100, eos_token_id=1, pad_token_id=0)}
        if doc
        else {}
    )
    a = cls([10, 11, 1], work_dir=tmp_path, label_mask=[True, False, True], **kwargs)
    b = cls([20, 21, 1], work_dir=tmp_path, **kwargs)
    sources = [b, a] if reverse else [a, b]
    if kind == "concat":
        combined = ConcatenatedTokenSource(*sources, work_dir=tmp_path)
    else:
        sampled_cls = SamplingDocumentSource if doc else SamplingTokenSource
        combined = sampled_cls(*sources, max_tokens=6, work_dir=tmp_path, seed=None)
    ids = [20, 21, 1, 10, 11, 1] if reverse else [10, 11, 1, 20, 21, 1]
    assert list(combined[:]["input_ids"]) == ids
    masks = (
        [True, True, True, True, False, True] if reverse else [True, False, True, True, True, True]
    )
    for start in range(6):
        for end in range(start + 1, 7):
            result = combined.get_token_range(start, end)
            assert list(result["input_ids"]) == ids[start:end]
            if (reverse and end > 3) or (not reverse and start < 3):
                assert list(result["label_mask"]) == masks[start:end]
            else:
                assert "label_mask" not in result


@pytest.mark.parametrize("direction", list(PaddingDirection))
@pytest.mark.parametrize("reverse", [False, True])
def test_collator_mixed_masks(direction, reverse):
    items = [
        {"input_ids": torch.tensor([10, 11, 12]), "label_mask": [True, False, True]},
        {"input_ids": [20, 21]},
    ]
    expected = [
        [True, False, True],
        [True, True, False] if direction == PaddingDirection.right else [False, True, True],
    ]
    if reverse:
        items.reverse()
        expected.reverse()
    collator = DataCollator(pad_token_id=0, pad_direction=direction)
    batch = collator(items)
    assert batch["label_mask"].dtype == torch.bool
    assert batch["label_mask"].tolist() == expected
    assert "label_mask" not in collator([{"input_ids": [1]}, {"input_ids": [2, 3]}])
    expected_labels = batch["input_ids"].clone()
    expected_labels[~torch.tensor(expected, dtype=torch.bool)] = -100
    expected_labels = torch.cat((expected_labels[:, 1:], torch.full((2, 1), -100)), dim=1)
    torch.testing.assert_close(get_labels(batch), expected_labels)


@pytest.mark.parametrize("kind", ["concat", "sample"])
@pytest.mark.parametrize("seed", range(8))
def test_randomized_ranges(tmp_path, kind, seed):
    rng = np.random.default_rng(seed)
    sources, expected_tokens, expected_masks, masked_positions = [], [], [], []
    for n in range(5):
        ids = np.arange(8 * n, 8 * n + int(rng.integers(1, 9)))
        mask = rng.integers(0, 2, size=len(ids)).astype(bool) if n % 2 == 0 else None
        sources.append(InMemoryTokenSource(ids, work_dir=tmp_path, label_mask=mask))
        expected_tokens.extend(ids)
        expected_masks.extend(mask if mask is not None else np.ones(len(ids), dtype=bool))
        masked_positions.extend([mask is not None] * len(ids))
    if kind == "concat":
        source = ConcatenatedTokenSource(*sources, work_dir=tmp_path)
    else:
        source = SamplingTokenSource(
            *sources, max_tokens=len(expected_tokens), work_dir=tmp_path, seed=None
        )
    for _ in range(20):
        start = int(rng.integers(0, len(expected_tokens)))
        end = int(rng.integers(start + 1, len(expected_tokens) + 1))
        result = source.get_token_range(start, end)
        assert list(result["input_ids"]) == expected_tokens[start:end]
        if any(masked_positions[start:end]):
            assert list(result["label_mask"]) == expected_masks[start:end]
        else:
            assert "label_mask" not in result


@pytest.mark.parametrize("mask_kind", ["none", "all_false", "mixed"])
def test_empty_and_interleaved_chunks(tmp_path, mask_kind):
    token_arrays = [
        np.array([], dtype=np.uint16),
        np.array([10, 11], dtype=np.uint16),
        np.array([], dtype=np.uint16),
        np.array([20, 21], dtype=np.uint16),
        np.array([30, 31], dtype=np.uint16),
    ]
    if mask_kind == "none":
        masks = [None] * 5
        expected = None
    elif mask_kind == "all_false":
        masks = [None, np.array([False, False]), None, [False, False], np.array([False, False])]
        expected = [False] * 6
    else:
        masks = [None, [False, False], None, None, np.array([True, False])]
        expected = [False, False, True, True, True, False]
    sources = [
        InMemoryTokenSource(tokens, work_dir=tmp_path, label_mask=mask)
        for tokens, mask in zip(token_arrays, masks)
    ]
    source = ConcatenatedTokenSource(*sources, work_dir=tmp_path)
    out = source[:]
    assert out["input_ids"].dtype == np.uint16
    assert out["input_ids"].tolist() == [10, 11, 20, 21, 30, 31]
    if expected is None:
        assert "label_mask" not in out
    else:
        assert out["label_mask"].dtype == np.bool_
        assert out["label_mask"].tolist() == expected
    with pytest.raises(ValueError, match="cannot be empty"):
        source.get_token_range(2, 2)


@pytest.mark.parametrize("direction", list(PaddingDirection))
def test_mixed_loss_matches_manual_reference(direction):
    items = [
        {"input_ids": np.array([1, 2, 3, 4]), "label_mask": np.array([False, False, False, False])},
        {"input_ids": torch.tensor([5, 6, 7])},
        {"input_ids": [8, 9], "label_mask": [True, False]},
        {"input_ids": [10, 11, 12, 13]},
    ]
    batch = DataCollator(pad_token_id=0, pad_direction=direction)(items)
    expected_labels = [
        [-100, -100, -100, -100],
        [6, 7, -100, -100] if direction == PaddingDirection.right else [5, 6, 7, -100],
        [-100, -100, -100, -100] if direction == PaddingDirection.right else [-100, 8, -100, -100],
        [11, 12, 13, -100],
    ]
    labels = get_labels(batch)
    assert labels.tolist() == expected_labels
    logits = torch.randn(
        4, 4, 16, generator=torch.Generator().manual_seed(322), dtype=torch.float64
    )
    actual = torch.nn.functional.cross_entropy(logits.reshape(-1, 16), labels.reshape(-1))
    log_probs = logits.log_softmax(dim=-1)
    selected = [
        -log_probs[i, j, label]
        for i, row in enumerate(expected_labels)
        for j, label in enumerate(row)
        if label != -100
    ]
    torch.testing.assert_close(actual, torch.stack(selected).mean())
