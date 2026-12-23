from itertools import islice
from pathlib import Path

import numpy as np
import pytest

from olmo_core.data.collator import DataCollator
from olmo_core.data.composable.concat_and_chunk_instance_source import (
    ConcatAndChunkInstanceSource,
)
from olmo_core.data.composable.data_loader import (
    ComposableDataLoader,
    ShuffleStrategy,
)
from olmo_core.data.composable.random_instance_source import RandomInstanceSource
from olmo_core.data.composable.token_source import InMemoryTokenSource
from olmo_core.data.composable.utils import format_fname_from_fields
from olmo_core.data.tokenizer import TokenizerConfig
from olmo_core.exceptions import OLMoConfigurationError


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


def test_interleaved_source_draws_from_the_whole_larger_source(tmp_path: Path):
    tokenizer = TokenizerConfig(vocab_size=32000, eos_token_id=0, pad_token_id=-1)
    large = ConcatAndChunkInstanceSource(
        InMemoryTokenSource(tokens=list(range(640)), work_dir=tmp_path),
        sequence_length=8,
        work_dir=tmp_path,
    )
    small = ConcatAndChunkInstanceSource(
        InMemoryTokenSource(tokens=list(range(640, 704)), work_dir=tmp_path),
        sequence_length=8,
        work_dir=tmp_path,
    )
    data_loader = ComposableDataLoader(
        large,
        small,
        collator=DataCollator(pad_token_id=tokenizer.pad_token_id),
        tokenizer=tokenizer,
        work_dir=tmp_path,
        global_batch_size=16,
        seed=0,
        shuffle_strategy=ShuffleStrategy.interleaved_source,
        num_workers=0,
        num_threads=0,
    )
    # Each source contributes as many instances as the smallest one has.
    assert data_loader.total_instances == 16

    seen_large = set()
    for epoch in range(1, 4):
        data_loader.reshuffle(epoch=epoch)
        indices = data_loader.get_global_indices()
        large_indices = set(indices[0::2].tolist())
        assert len(large_indices) == 8
        assert large_indices <= set(range(80))
        assert set(indices[1::2].tolist()) == set(range(80, 88))
        seen_large |= large_indices

    # The larger source contributes a fresh random subset each epoch, not only its first 8
    # instances every epoch.
    assert len(seen_large) > 8


def _interleaved_loader(tmp_path: Path, *lengths: int) -> ComposableDataLoader:
    tokenizer = TokenizerConfig(vocab_size=32000, eos_token_id=0, pad_token_id=-1)
    sources = [
        RandomInstanceSource(
            tokenizer=tokenizer,
            sequence_length=8,
            avg_document_length=8,
            num_instances=n,
            seed=i,
            work_dir=tmp_path,
        )
        for i, n in enumerate(lengths)
    ]
    return ComposableDataLoader(
        *sources,
        collator=DataCollator(pad_token_id=tokenizer.pad_token_id),
        tokenizer=tokenizer,
        work_dir=tmp_path,
        global_batch_size=4 * 8,
        seed=0,
        shuffle_strategy=ShuffleStrategy.interleaved_source,
        num_workers=0,
        num_threads=0,
    )


def test_interleaved_source_rejects_global_indices_that_overflow(tmp_path: Path):
    # Each source fits in uint32 on its own, but the offset of the third one doesn't leave room
    # for its local indices, so its global indices would wrap around into the first source.
    data_loader = _interleaved_loader(tmp_path, 3_000_000_000, 4, 3_000_000_000)
    with pytest.raises(OLMoConfigurationError, match="uint32"):
        data_loader.reshuffle(epoch=1)


def test_interleaved_source_overflow_fails_on_every_rank(tmp_path: Path, monkeypatch):
    # Ranks other than 0 must raise too, rather than wait at the barrier for a rank 0 that failed.
    data_loader = _interleaved_loader(tmp_path, 3_000_000_000, 4, 3_000_000_000)
    data_loader.fs_local_rank = 1

    def _barrier(*args, **kwargs):
        raise AssertionError("reached the barrier")

    monkeypatch.setattr("olmo_core.distributed.utils.barrier", _barrier)
    with pytest.raises(OLMoConfigurationError, match="uint32"):
        data_loader.build_and_save_global_indices()


def test_interleaved_source_global_indices_near_the_uint32_limit(tmp_path: Path):
    data_loader = _interleaved_loader(tmp_path, 2_000_000_000, 4, 2_000_000_000)
    data_loader.reshuffle(epoch=1)
    indices = np.asarray(data_loader.get_global_indices()).astype(np.int64)
    assert len(indices) == 12
    assert (indices[0::3] < 2_000_000_000).all()
    assert set(indices[1::3].tolist()) == set(range(2_000_000_000, 2_000_000_004))
    assert (indices[2::3] >= 2_000_000_004).all()
    assert (indices[2::3] < 4_000_000_004).all()


def test_interleaved_source_ignores_global_indices_cached_by_the_old_sampler(tmp_path: Path):
    tokenizer = TokenizerConfig(vocab_size=32000, eos_token_id=0, pad_token_id=-1)
    large = ConcatAndChunkInstanceSource(
        InMemoryTokenSource(tokens=list(range(640)), work_dir=tmp_path),
        sequence_length=8,
        work_dir=tmp_path,
    )
    small = ConcatAndChunkInstanceSource(
        InMemoryTokenSource(tokens=list(range(640, 704)), work_dir=tmp_path),
        sequence_length=8,
        work_dir=tmp_path,
    )
    data_loader = ComposableDataLoader(
        large,
        small,
        collator=DataCollator(pad_token_id=tokenizer.pad_token_id),
        tokenizer=tokenizer,
        work_dir=tmp_path,
        global_batch_size=16,
        seed=0,
        shuffle_strategy=ShuffleStrategy.interleaved_source,
        num_workers=0,
        num_threads=0,
    )
    # A work directory filled before the change holds the old order, in which the larger source
    # only ever contributed its first 8 instances. It must not be reused.
    old_fname = format_fname_from_fields(
        "global_indices",
        seed=0,
        epoch=1,
        shuffle=ShuffleStrategy.interleaved_source,
        size=16,
        seq_len=8,
        max_seq_len=8,
        v=1,
    )
    old_order = np.empty(16, dtype=np.uint32)
    old_order[0::2] = np.arange(8)
    old_order[1::2] = np.arange(80, 88)
    old_order.tofile(tmp_path / f"{old_fname}.npy")

    data_loader.reshuffle(epoch=1)
    assert set(np.asarray(data_loader.get_global_indices())[0::2].tolist()) != set(range(8))
