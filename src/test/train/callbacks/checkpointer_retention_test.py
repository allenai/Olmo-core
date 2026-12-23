from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest

from olmo_core.train.callbacks.checkpointer import CheckpointerCallback
from olmo_core.train.checkpoint import Checkpointer


class _LocalTrainer:
    """Save synthetic checkpoint directories, while exercising real callback removal."""

    def __init__(self, save_folder: Path):
        self.save_folder = str(save_folder)
        self.global_step = 0
        self.checkpoint_loaded = False
        self.block_ephemeral_checkpoints = False
        self.checkpointer = SimpleNamespace(
            process_group=None,
            METADATA_FNAME=Checkpointer.METADATA_FNAME,
            find_checkpoints=lambda _: iter(()),
            dir_is_checkpoint=lambda path: (Path(path) / Checkpointer.METADATA_FNAME).exists(),
        )

    def save_checkpoint(self, *, ephemeral=False):
        path = Path(self.save_folder) / f"step{self.global_step}"
        path.mkdir()
        (path / Checkpointer.METADATA_FNAME).write_text("{}")
        (path / "model_and_optim").write_bytes(b"checkpoint")
        return path

    def run_bookkeeping_op(self, op, path, **kwargs):
        op(path)


@pytest.mark.parametrize(
    "steps, options, expected",
    [
        (8, dict(save_interval=2, max_checkpoints=3), [4, 6, 8]),
        (7, dict(save_interval=2, max_checkpoints=2), [6, 7]),
        (2, dict(save_interval=2, max_checkpoints=1), [2]),
        (6, dict(save_interval=4, ephemeral_save_interval=1), [0, 4, 6]),
        (5, dict(save_interval=2, max_checkpoints=None), [0, 2, 4, 5]),
        (2, dict(save_interval=2, max_checkpoints=3), [0, 2]),
        (5, dict(save_interval=None, fixed_steps=[1, 4], max_checkpoints=2), [4, 5]),
        (0, dict(save_interval=2, max_checkpoints=1), [0]),
    ],
)
def test_post_train_flushes_checkpoint_retention(tmp_path, steps, options, expected):
    callback = CheckpointerCallback(save_async=False, **options)
    trainer = _LocalTrainer(tmp_path)
    callback.trainer = trainer  # type: ignore[assignment]
    callback.pre_train()
    for step in range(1, steps + 1):
        trainer.global_step = step
        callback.post_train_batch()

    callback.post_train()

    assert callback._checkpoints_to_remove == []
    assert sorted(int(path.name.removeprefix("step")) for path in tmp_path.iterdir()) == expected
    for step in expected:
        assert (tmp_path / f"step{step}" / Checkpointer.METADATA_FNAME).exists()
        assert (tmp_path / f"step{step}" / "model_and_optim").read_bytes() == b"checkpoint"

    # Once drained, post_train on the same step is harmless.
    callback.post_train()
    assert sorted(int(path.name.removeprefix("step")) for path in tmp_path.iterdir()) == expected


def test_post_train_waits_for_async_save_before_removal(tmp_path, monkeypatch):
    callback = CheckpointerCallback(save_interval=1, save_async=True)
    trainer = _LocalTrainer(tmp_path)
    callback.trainer = trainer  # type: ignore[assignment]
    old = tmp_path / "step0"
    old.mkdir()
    (old / Checkpointer.METADATA_FNAME).write_text("{}")
    callback._checkpoints_to_remove = [str(old)]

    trainer.global_step = 1
    callback._latest_checkpoint_step = 1
    callback._latest_checkpoint_path = str(tmp_path / "step1")
    events = []
    final_path = Path(callback._latest_checkpoint_path)

    class _SaveFuture(Future):
        def result(self, timeout=None):
            assert old.exists()
            events.append("write complete")
            final_path.mkdir()
            (final_path / Checkpointer.METADATA_FNAME).write_text("{}")
            return super().result(timeout)

    future = _SaveFuture()
    future.set_result(None)
    callback._future = future

    def checkpoint_finalized(path):
        assert old.exists()
        assert events == ["write complete"]
        events.append("metadata finalized")
        return (Path(path) / Checkpointer.METADATA_FNAME).exists()

    monkeypatch.setattr(trainer.checkpointer, "dir_is_checkpoint", checkpoint_finalized)
    original_remove = callback._remove_checkpoint

    def remove_checkpoint(path):
        assert events == ["write complete", "metadata finalized"]
        events.append("remove old")
        original_remove(path)

    monkeypatch.setattr(callback, "_remove_checkpoint", remove_checkpoint)
    callback.post_train()
    assert events == ["write complete", "metadata finalized", "remove old"]
    assert not old.exists()
    assert final_path.exists()
    assert callback._future is None


def test_post_train_preserves_old_checkpoint_if_async_save_failed(tmp_path):
    callback = CheckpointerCallback(save_interval=1, save_async=True)
    trainer = _LocalTrainer(tmp_path)
    callback.trainer = trainer  # type: ignore[assignment]
    old = tmp_path / "step0"
    old.mkdir()
    (old / Checkpointer.METADATA_FNAME).write_text("{}")
    callback._checkpoints_to_remove = [str(old)]
    trainer.global_step = 1
    callback._latest_checkpoint_step = 1
    callback._latest_checkpoint_path = str(tmp_path / "step1")
    callback._future = Future()
    callback._future.set_exception(RuntimeError("save failed"))

    with pytest.raises(RuntimeError, match="save failed"):
        callback.post_train()
    assert old.exists()
    assert callback._checkpoints_to_remove == [str(old)]


def test_disabled_post_train_does_not_remove_checkpoint(tmp_path):
    callback = CheckpointerCallback(enabled=False, save_async=False)
    trainer = _LocalTrainer(tmp_path)
    callback.trainer = trainer  # type: ignore[assignment]
    old = tmp_path / "step0"
    old.mkdir()
    (old / Checkpointer.METADATA_FNAME).write_text("{}")
    callback._checkpoints_to_remove = [str(old)]

    callback.post_train()
    assert old.exists()
    assert callback._checkpoints_to_remove == [str(old)]


@pytest.mark.parametrize(
    "steps, options, expected",
    [
        (5, dict(save_interval=2, max_checkpoints=2), [4, 5]),
        (6, dict(save_interval=4, ephemeral_save_interval=1), [0, 4, 6]),
    ],
)
def test_checkpoint_retention_through_trainer_fit(tmp_path, steps, options, expected):
    # Train a tiny CPU-only language model on synthetic tokenized data. No remote storage or
    # downloads are involved; this also exercises Trainer's real asynchronous bookkeeping
    # shutdown after the final save.
    import numpy as np
    import torch

    from olmo_core.data import (
        NumpyDataLoaderConfig,
        NumpyFSLDatasetConfig,
        TokenizerConfig,
    )
    from olmo_core.nn.transformer import TransformerConfig
    from olmo_core.optim import AdamWConfig
    from olmo_core.train import Duration, TrainerConfig
    from olmo_core.train.train_module import TransformerTrainModuleConfig

    rng = np.random.default_rng(3)
    token_path = tmp_path / "tokens.npy"
    rng.integers(2, 32, size=32 * 16, dtype=np.uint32).tofile(token_path)

    work_dir = tmp_path / "work"
    save_dir = tmp_path / "checkpoints"
    tokenizer = TokenizerConfig(vocab_size=32, eos_token_id=1, pad_token_id=0)
    model = TransformerConfig.llama_like(d_model=16, vocab_size=32, n_layers=1, n_heads=2).build(
        init_device="cpu"
    )
    train_module = TransformerTrainModuleConfig(
        rank_microbatch_size=32,
        max_sequence_length=16,
        optim=AdamWConfig(lr=0.001, weight_decay=0.0),
    ).build(model, device=torch.device("cpu"))
    ds = NumpyFSLDatasetConfig(
        paths=[str(token_path)], sequence_length=16, tokenizer=tokenizer, work_dir=str(work_dir)
    ).build()
    data_loader = NumpyDataLoaderConfig(
        global_batch_size=32, seed=0, num_workers=0, work_dir=str(work_dir)
    ).build(ds, dp_process_group=train_module.dp_process_group)
    config = TrainerConfig(
        save_folder=str(save_dir),
        work_dir=str(work_dir),
        device="cpu",
        max_duration=Duration.steps(steps),
    ).with_callback("checkpointer", CheckpointerCallback(save_async=False, **options))
    trainer = config.build(train_module, data_loader)
    trainer.fit()

    assert sorted(step for step, _ in trainer.checkpointer.find_checkpoints(save_dir)) == expected
    assert (
        sorted(int(path.name.removeprefix("step")) for path in save_dir.glob("step*")) == expected
    )
