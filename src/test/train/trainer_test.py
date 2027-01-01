from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

from olmo_core.data import TokenizerConfig
from olmo_core.data.collator import DataCollator
from olmo_core.data.composable import (
    ComposableDataLoader,
    ConcatAndChunkInstanceSource,
    InMemoryTokenSource,
)
from olmo_core.train.callbacks import BatchSizeSchedulerCallback
from olmo_core.train.common import Duration
from olmo_core.train.train_module import TransformerTrainModule
from olmo_core.train.trainer import Trainer, _metric_value_to_tensor


def test_metric_value_to_tensor_accepts_large_python_int():
    value = 10**20
    tensor = _metric_value_to_tensor(value)

    assert tensor.dtype == torch.float64
    assert tensor.item() == float(value)


@pytest.mark.parametrize("dp_world_size", [1, 2])
def test_trainer_rank_batch_size_tracks_batch_size_updates(
    tmp_path: Path, monkeypatch, dp_world_size: int
):
    seq_len = 8
    source = ConcatAndChunkInstanceSource(
        InMemoryTokenSource(list(range(128)), work_dir=tmp_path),
        sequence_length=seq_len,
        work_dir=tmp_path,
    )
    tokenizer = TokenizerConfig(vocab_size=256, eos_token_id=0, pad_token_id=1)
    data_loader = ComposableDataLoader(
        source,
        collator=DataCollator(pad_token_id=1, vocab_size=256),
        tokenizer=tokenizer,
        work_dir=tmp_path,
        global_batch_size=16 * dp_world_size,
        dp_world_size=dp_world_size,
        dp_rank=0,
        display_source_visualization=False,
    )

    fake_dp_pg = object()
    monkeypatch.setattr(
        "olmo_core.train.trainer.get_world_size",
        lambda pg=None: dp_world_size if pg is fake_dp_pg else 1,
    )

    train_module = MagicMock(spec=TransformerTrainModule)
    train_module.optim = None
    train_module.scheduler = None

    bs_callback = BatchSizeSchedulerCallback(
        batch_sizes=[16 * dp_world_size, 32 * dp_world_size],
        schedule=[Duration.steps(0), Duration.steps(1)],
    )
    trainer = Trainer(
        train_module=train_module,
        data_loader=data_loader,
        device=torch.device("cpu"),
        save_folder=str(tmp_path / "save"),
        checkpointer=MagicMock(),
        callbacks={"batch_size_scheduler": bs_callback},
        max_duration=Duration.steps(4),
        dp_process_group=fake_dp_pg,
        work_dir=tmp_path,
    )

    # Initial read before batch size schedule ramps up.
    assert trainer.global_batch_size == 16 * dp_world_size
    assert trainer.rank_batch_size == 16

    # Advance to step 1 where BatchSizeSchedulerCallback doubles global_batch_size.
    bs_callback.pre_load_batch()
    assert trainer.rank_batch_size == 16
    trainer.global_step = 1
    bs_callback.pre_load_batch()

    assert trainer.global_batch_size == 32 * dp_world_size
    assert trainer.data_loader.rank_batch_size == 32
    assert trainer.rank_batch_size == 32
