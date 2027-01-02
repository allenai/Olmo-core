from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import pytest
import torch

from olmo_core.data import DataLoaderBase
from olmo_core.nn.attention import AttentionBackendName
from olmo_core.nn.feed_forward import FeedForwardConfig
from olmo_core.nn.transformer import TransformerConfig
from olmo_core.optim import AdamWConfig
from olmo_core.train import Duration, LoadStrategy, Trainer
from olmo_core.train.callbacks import Callback, CheckpointerCallback
from olmo_core.train.checkpoint import Checkpointer
from olmo_core.train.train_module.transformer import TransformerTrainModuleConfig

VOCAB_SIZE = 32
SEQ_LEN = 8


class _RecordingTrainer:
    def __init__(self) -> None:
        self.recorded: List[Tuple[str, Any]] = []

    def record_metric(self, name: str, value: Any, *args, **kwargs) -> None:
        del args, kwargs
        self.recorded.append((name, value))

    def record_ce_loss(self, value: Any, *args, **kwargs) -> None:
        del args, kwargs
        self.recorded.append(("train/CE loss", value))


class _TinyDataLoader(DataLoaderBase):
    def __init__(self, *, batches: List[Dict[str, Any]], global_batch_size: int):
        self._batches = batches
        self._global_batch_size = global_batch_size
        self.batches_processed = 0
        self.dp_world_size = 1
        self.dp_rank = 0
        self.fs_local_rank = 0

    @property
    def global_batch_size(self) -> int:
        return self._global_batch_size

    @global_batch_size.setter
    def global_batch_size(self, value: int) -> None:
        self._global_batch_size = value

    @property
    def total_batches(self) -> int:
        return len(self._batches)

    def state_dict(self) -> Dict[str, Any]:
        return {"batches_processed": self.batches_processed}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.batches_processed = state_dict["batches_processed"]

    def reshuffle(self, epoch: Optional[int] = None, **kwargs: Any) -> None:
        del epoch, kwargs

    def reset(self) -> None:
        self.batches_processed = 0

    def get_mock_batch(self) -> Dict[str, Any]:
        # Mock batch has all labels ignored and one masked instance, unlike real training batches.
        return {
            "input_ids": torch.zeros((2, SEQ_LEN), dtype=torch.long),
            "labels": torch.full((2, SEQ_LEN), -100, dtype=torch.long),
            "instance_mask": torch.tensor([True, False], dtype=torch.bool),
        }

    def _iter_batches(self) -> Generator[Dict[str, Any], None, None]:
        while self.batches_processed < len(self._batches):
            yield self._batches[self.batches_processed]

    def global_num_tokens_in_batch(self, batch: Dict[str, Any]) -> int:
        return int(batch["input_ids"].numel())


class _CaptureCallback(Callback):
    def __init__(self) -> None:
        super().__init__()
        self.events: List[Tuple[int, Dict[str, float]]] = []

    def log_metrics(self, step: int, metrics: Dict[str, float]) -> None:
        self.events.append((step, dict(metrics)))


def _build_train_module():
    torch.manual_seed(0)
    cfg = TransformerConfig.llama_like(
        d_model=16,
        vocab_size=VOCAB_SIZE,
        n_layers=1,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
        attn_backend=AttentionBackendName.torch,
    )
    return TransformerTrainModuleConfig(
        rank_microbatch_size=2 * SEQ_LEN,
        max_sequence_length=SEQ_LEN,
        optim=AdamWConfig(),
    ).build(cfg.build(init_device="cpu"), device=torch.device("cpu"))


def _make_real_batches(num_batches: int = 3) -> List[Dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(7)
    return [
        {
            "input_ids": torch.randint(0, VOCAB_SIZE, (2, SEQ_LEN), generator=gen),
            "labels": torch.randint(0, VOCAB_SIZE, (2, SEQ_LEN), generator=gen),
            "instance_mask": torch.ones((2,), dtype=torch.bool),
        }
        for _ in range(num_batches)
    ]


def test_train_batch_dry_run_records_no_metrics():
    module = _build_train_module()
    recorder = _RecordingTrainer()
    module._trainer = recorder  # type: ignore[assignment]

    batch = {
        "input_ids": torch.ones((2, SEQ_LEN), dtype=torch.long),
        "labels": torch.tensor(
            [[-100, -100, 1, 2, 3, 4, 5, -100], [1, 2, 3, 4, 5, 6, 7, -100]], dtype=torch.long
        ),
        "instance_mask": torch.tensor([True, False], dtype=torch.bool),
    }

    module.train_batch(dict(batch), dry_run=True)
    assert recorder.recorded == []

    module.train_batch(dict(batch), dry_run=False)
    recorded_names = [name for name, _ in recorder.recorded]
    recorded = dict(recorder.recorded)
    assert recorded_names.count("train/masked labels (%)") == 1
    assert recorded_names.count("train/masked instances (%)") == 1
    assert recorded["train/masked labels (%)"].item() == pytest.approx(0.25)
    assert recorded["train/masked instances (%)"].item() == pytest.approx(0.5)


def test_trainer_fit_does_not_leak_dry_run_metrics_on_fresh_run(tmp_path: Path):
    save_dir = tmp_path / "save"
    batches = _make_real_batches(3)

    capture = _CaptureCallback()
    train_module = _build_train_module()
    work_dir = tmp_path / "work"
    trainer = Trainer(
        work_dir=work_dir,
        train_module=train_module,
        data_loader=_TinyDataLoader(batches=batches, global_batch_size=2 * SEQ_LEN),
        device=torch.device("cpu"),
        save_folder=str(save_dir),
        checkpointer=Checkpointer(work_dir=work_dir),
        callbacks={
            "checkpointer": CheckpointerCallback(
                save_interval=2, pre_train_checkpoint=False, save_async=False
            ),
            "capture": capture,
        },
        max_duration=Duration.steps(2),
        load_strategy=LoadStrategy.never,
        save_overwrite=True,
    )
    trainer.fit()

    by_step: Dict[int, Dict[str, float]] = {}
    for step, metrics in capture.events:
        by_step.setdefault(step, {}).update(metrics)

    assert 0 not in by_step
    assert set(by_step.keys()) == {1, 2}
    for step in (1, 2):
        assert by_step[step]["train/masked labels (%)"] == pytest.approx(0.0)
        assert by_step[step]["train/masked instances (%)"] == pytest.approx(0.0)


def test_trainer_fit_does_not_leak_dry_run_metrics_on_resumed_run(tmp_path: Path):
    save_dir = tmp_path / "save"
    batches = _make_real_batches(3)

    # First run saves a checkpoint at step 2.
    train_module_1 = _build_train_module()
    work_dir_1 = tmp_path / "work1"
    trainer_1 = Trainer(
        work_dir=work_dir_1,
        train_module=train_module_1,
        data_loader=_TinyDataLoader(batches=batches, global_batch_size=2 * SEQ_LEN),
        device=torch.device("cpu"),
        save_folder=str(save_dir),
        checkpointer=Checkpointer(work_dir=work_dir_1),
        callbacks={
            "checkpointer": CheckpointerCallback(
                save_interval=2, pre_train_checkpoint=False, save_async=False
            ),
        },
        max_duration=Duration.steps(2),
        load_strategy=LoadStrategy.never,
        save_overwrite=True,
    )
    trainer_1.fit()

    # Resumed run from step 2: dry-run happens at global_step == 2 and must not inject mock mask metrics.
    capture_resume = _CaptureCallback()
    train_module_2 = _build_train_module()
    work_dir_2 = tmp_path / "work2"
    trainer_2 = Trainer(
        work_dir=work_dir_2,
        train_module=train_module_2,
        data_loader=_TinyDataLoader(batches=batches, global_batch_size=2 * SEQ_LEN),
        device=torch.device("cpu"),
        save_folder=str(save_dir),
        checkpointer=Checkpointer(work_dir=work_dir_2),
        callbacks={
            "checkpointer": CheckpointerCallback(
                save_interval=2, pre_train_checkpoint=False, save_async=False
            ),
            "capture": capture_resume,
        },
        max_duration=Duration.steps(3),
        save_overwrite=True,
    )
    trainer_2.fit()

    resume_by_step: Dict[int, Dict[str, float]] = {}
    for step, metrics in capture_resume.events:
        resume_by_step.setdefault(step, {}).update(metrics)

    assert "train/masked labels (%)" not in resume_by_step.get(2, {})
    assert "train/masked instances (%)" not in resume_by_step.get(2, {})
    assert resume_by_step[3]["train/masked labels (%)"] == pytest.approx(0.0)
    assert resume_by_step[3]["train/masked instances (%)"] == pytest.approx(0.0)
