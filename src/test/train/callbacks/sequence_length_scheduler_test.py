from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from olmo_core.data import NumpyFSLDataLoader, NumpyFSLDataset
from olmo_core.data.utils import split_batch
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.train.callbacks.sequence_length_scheduler import (
    SequenceLengthSchedulerCallback,
)
from olmo_core.train.train_module import TransformerTrainModule


def _make_callback(
    *,
    sequence_length: int,
    rank_microbatch_size: int,
    global_step: int = 1,
    **kwargs,
) -> SequenceLengthSchedulerCallback:
    dataset = MagicMock(spec=NumpyFSLDataset)
    dataset.sequence_length = sequence_length
    data_loader = MagicMock(spec=NumpyFSLDataLoader)
    data_loader.dataset = dataset
    # 'rank_microbatch_size' is measured in tokens, like the real train module.
    train_module = MagicMock(spec=TransformerTrainModule)
    train_module.rank_microbatch_size = rank_microbatch_size

    callback = SequenceLengthSchedulerCallback(**kwargs)
    callback._trainer = SimpleNamespace(  # type: ignore[assignment]
        data_loader=data_loader, train_module=train_module, global_step=global_step
    )
    return callback


def _micro_batch_num_tokens(callback: SequenceLengthSchedulerCallback, batch) -> list:
    # Mirrors how 'TransformerTrainModule.train_batch()' splits a batch into micro-batches.
    rank_microbatch_size = callback.trainer.train_module.rank_microbatch_size
    seq_len = batch["input_ids"].shape[1]
    return [mb["input_ids"].numel() for mb in split_batch(batch, rank_microbatch_size // seq_len)]


@pytest.mark.parametrize("global_step", [1, 50, 99])
def test_melting_keeps_micro_batch_token_count(global_step: int):
    sequence_length = 1024
    rank_microbatch_size = 2 * sequence_length
    callback = _make_callback(
        sequence_length=sequence_length,
        rank_microbatch_size=rank_microbatch_size,
        global_step=global_step,
        min_sequence_length=128,
        warmup_steps=100,
    )
    callback.pre_train()

    batch = {"input_ids": torch.randint(0, 100, (8, sequence_length))}
    callback.pre_step(batch)
    assert batch["input_ids"].shape[1] < sequence_length
    assert batch["input_ids"].numel() == 8 * sequence_length

    # Every micro-batch should still hold the configured number of tokens, so gradient
    # accumulation (and peak activation memory) is the same as without the warm-up.
    assert _micro_batch_num_tokens(callback, batch) == [rank_microbatch_size] * 4

    callback.post_train_batch()
    assert callback.trainer.train_module.rank_microbatch_size == rank_microbatch_size


def test_truncate_mode_allows_any_multiple_of_keep_multiple_of():
    callback = _make_callback(
        sequence_length=3072,
        rank_microbatch_size=3072,
        min_sequence_length=128,
        warmup_steps=100,
        truncate=True,
    )
    callback.pre_train()


def test_melt_mode_rejects_non_power_of_2_ratio():
    callback = _make_callback(
        sequence_length=3072,
        rank_microbatch_size=3072,
        min_sequence_length=128,
        warmup_steps=100,
    )
    with pytest.raises(OLMoConfigurationError, match="power of 2"):
        callback.pre_train()
