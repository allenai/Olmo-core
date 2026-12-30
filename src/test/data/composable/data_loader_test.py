from itertools import islice
from pathlib import Path
from unittest.mock import patch

import pytest

from olmo_core.data.collator import DataCollator
from olmo_core.data.composable.concat_and_chunk_instance_source import (
    ConcatAndChunkInstanceSource,
)
from olmo_core.data.composable.data_loader import ComposableDataLoader, ShuffleStrategy
from olmo_core.data.composable.token_source import InMemoryTokenSource
from olmo_core.data.tokenizer import TokenizerConfig


@pytest.mark.parametrize("num_workers", [0, 2])
def test_data_loader(tmp_path: Path, num_workers: int):
    tokens1 = InMemoryTokenSource(tokens=list(range(64)), work_dir=tmp_path)
    tokens2 = InMemoryTokenSource(tokens=list(range(64, 128)), work_dir=tmp_path)
    instances = ConcatAndChunkInstanceSource(tokens1, tokens2, sequence_length=8, work_dir=tmp_path)
    tokenizer = TokenizerConfig(vocab_size=32000, eos_token_id=0, pad_token_id=-1)
    data_loader = ComposableDataLoader(
        instances,
        collator=DataCollator(pad_token_id=tokenizer.pad_token_id),
        tokenizer=tokenizer,
        work_dir=tmp_path,
        global_batch_size=16,
        num_workers=num_workers,
    )
    assert data_loader.sequence_length == 8
    assert data_loader.max_sequence_length == 8
    assert data_loader.total_instances == 16
    assert data_loader.total_tokens == 128
    assert data_loader.total_batches == len(data_loader) == 8

    batch = data_loader.get_mock_batch()
    assert batch["input_ids"].shape == (2, 8)

    data_loader.reshuffle()
    all_tokens = set()
    n_batches = 0
    for batch in data_loader:
        assert batch["input_ids"].shape == (2, 8)
        for seq in batch["input_ids"]:
            for token in seq.tolist():
                all_tokens.add(token)
        n_batches += 1
    assert n_batches == len(data_loader) == data_loader.batches_processed
    assert all_tokens == set(range(128))

    # Iterating again before 'reset()' is called shouldn't yield any batches.
    assert len(list(data_loader)) == 0

    data_loader.reset()


@pytest.mark.parametrize(
    "strategy,sizes,expected",
    [
        (ShuffleStrategy.interleaved_source, (4, 2), [1, 2, 1, 2]),
        (ShuffleStrategy.interleaved_source, (2, 4), [1, 2, 1, 2]),
        (ShuffleStrategy.intra_source, (1, 3), [1, 2, 2, 2]),
    ],
)
def test_cached_shuffle_respects_source_boundaries(tmp_path: Path, strategy, sizes, expected):
    def read(work_dir, lengths):
        sources = [
            ConcatAndChunkInstanceSource(
                InMemoryTokenSource(
                    [token for row in range(n) for token in (i, row)], work_dir=work_dir
                ),
                sequence_length=2,
                work_dir=work_dir,
            )
            for i, n in enumerate(lengths, start=1)
        ]
        loader = ComposableDataLoader(
            *sources,
            collator=DataCollator(pad_token_id=0),
            tokenizer=TokenizerConfig(vocab_size=16, eos_token_id=15, pad_token_id=0),
            work_dir=work_dir,
            global_batch_size=4,
            shuffle_strategy=strategy,
            seed=2,
            num_threads=0,
            display_source_visualization=False,
        )
        loader.reshuffle(1)
        return [pair for batch in loader for pair in batch["input_ids"].tolist()]

    # Swapping the lengths keeps the epoch size but changes where the second source starts.
    read(tmp_path, sizes[::-1])
    # When the first source shrinks, the source order can still be right with wrong rows.
    fresh = read(tmp_path / "fresh", sizes)
    assert [source for source, _ in fresh] == expected
    assert read(tmp_path, sizes) == fresh

    # Identical boundaries should hit the cache.
    with patch.object(ComposableDataLoader, "_build_global_indices", side_effect=AssertionError):
        assert read(tmp_path, sizes) == fresh


def test_data_loader_save_and_restore(tmp_path: Path):
    tokens1 = InMemoryTokenSource(tokens=list(range(64)), work_dir=tmp_path)
    tokens2 = InMemoryTokenSource(tokens=list(range(64, 128)), work_dir=tmp_path)
    instances = ConcatAndChunkInstanceSource(tokens1, tokens2, sequence_length=8, work_dir=tmp_path)
    tokenizer = TokenizerConfig(vocab_size=32000, eos_token_id=0, pad_token_id=-1)

    def build_data_loader():
        return ComposableDataLoader(
            instances,
            collator=DataCollator(pad_token_id=tokenizer.pad_token_id),
            tokenizer=tokenizer,
            work_dir=tmp_path,
            global_batch_size=16,
            num_workers=0,
            num_threads=0,
        )

    data_loader = build_data_loader()
    assert data_loader.sequence_length == 8
    assert data_loader.max_sequence_length == 8
    assert data_loader.total_instances == 16
    assert data_loader.total_tokens == 128
    assert data_loader.total_batches == len(data_loader) == 8

    batch = data_loader.get_mock_batch()
    assert batch["input_ids"].shape == (2, 8)

    all_tokens = set()
    n_batches = 0

    # Go through part of the epoch...
    data_loader.reshuffle(1)
    for batch in islice(data_loader, 4):
        for seq in batch["input_ids"]:
            for token in seq.tolist():
                all_tokens.add(token)
        n_batches += 1

    # Then save and restore...
    state_dict = data_loader.state_dict()
    data_loader = build_data_loader()
    data_loader.load_state_dict(state_dict)

    # And complete the epoch.
    data_loader.reshuffle(1)
    for batch in data_loader:
        for seq in batch["input_ids"]:
            for token in seq.tolist():
                assert token not in all_tokens
                all_tokens.add(token)
        n_batches += 1

    assert n_batches == len(data_loader) == data_loader.batches_processed
    assert all_tokens == set(range(128))
    data_loader.reset()

    # Now create a new data loader with another instance source. We should be able restore
    # from the original data loader.
    state_dict = data_loader.state_dict()

    instances2 = ConcatAndChunkInstanceSource(
        InMemoryTokenSource(tokens=list(range(128, 192)), work_dir=tmp_path),
        sequence_length=8,
        work_dir=tmp_path,
    )
    data_loader = ComposableDataLoader(
        instances,
        instances2,
        sources_per_epoch=1,
        collator=DataCollator(pad_token_id=tokenizer.pad_token_id),
        tokenizer=tokenizer,
        work_dir=tmp_path,
        global_batch_size=16,
        num_workers=0,
        num_threads=0,
    )
    assert data_loader.batches_in_epoch(1) == 8
    assert data_loader.batches_in_epoch(2) == 4

    data_loader.load_state_dict(state_dict)

    all_tokens = set()
    n_batches = 0
    data_loader.reshuffle(2)
    for batch in data_loader:
        for seq in batch["input_ids"]:
            for token in seq.tolist():
                all_tokens.add(token)
        n_batches += 1

    assert n_batches == len(data_loader) == data_loader.batches_processed
    assert all_tokens == set(range(128, 192))
    data_loader.reset()
