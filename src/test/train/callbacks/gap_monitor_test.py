from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import pytest
import torch

from olmo_core.data import DataLoaderBase
from olmo_core.eval import Evaluator
from olmo_core.eval.metrics import MeanMetric
from olmo_core.nn.attention import AttentionBackendName
from olmo_core.nn.feed_forward import FeedForwardConfig
from olmo_core.nn.transformer import TransformerConfig
from olmo_core.optim import AdamWConfig
from olmo_core.train import Duration, LoadStrategy, Trainer
from olmo_core.train.callbacks import (
    Callback,
    CheckpointerCallback,
    EvaluatorCallback,
    GAPMonitorCallback,
)
from olmo_core.train.checkpoint import Checkpointer
from olmo_core.train.train_module.transformer import (
    TransformerTrainModule,
    TransformerTrainModuleConfig,
)

VOCAB_SIZE = 32
SEQ_LEN = 8


class _TinyDataLoader(DataLoaderBase):
    def __init__(self, *, batches: List[Dict[str, Any]], work_dir: Path, global_batch_size: int):
        super().__init__(
            work_dir=work_dir,
            global_batch_size=global_batch_size,
            dp_world_size=1,
            dp_rank=0,
            fs_local_rank=0,
        )
        self._batches = batches

    @property
    def total_batches(self) -> int:
        return len(self._batches)

    def state_dict(self) -> Dict[str, Any]:
        return {"batches_processed": self.batches_processed}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.batches_processed = state_dict["batches_processed"]

    def reshuffle(self, epoch: Optional[int] = None, **kwargs: Any) -> None:
        del epoch, kwargs

    def get_mock_batch(self) -> Dict[str, Any]:
        return {
            "input_ids": torch.zeros((2, SEQ_LEN), dtype=torch.long),
            "labels": torch.full((2, SEQ_LEN), -100, dtype=torch.long),
        }

    def _iter_batches(self) -> Generator[Dict[str, Any], None, None]:
        yield from self._batches[self.batches_processed :]


class _TinyEvaluator(Evaluator):
    def __init__(self, batches: List[Dict[str, Any]]):
        super().__init__(
            name="tiny", batches=batches, device=torch.device("cpu"), deterministic=True
        )
        self.metric = MeanMetric(device=torch.device("cpu"))
        self.batches_seen = 0

    def update_metrics(
        self, batch: Dict[str, Any], ce_loss: torch.Tensor | None, logits: torch.Tensor | None
    ) -> None:
        del batch, logits
        assert ce_loss is not None
        self.batches_seen += 1
        self.metric.update(ce_loss.mean())

    def compute_metrics(self) -> Dict[str, torch.Tensor]:
        return {"CE loss": self.metric.compute()}

    def reset_metrics(self) -> None:
        self.batches_seen = 0
        self.metric.reset()


class _CaptureMetricsCallback(Callback):
    def __init__(self) -> None:
        super().__init__()
        self.logged: Dict[int, Dict[str, float]] = {}

    def log_metrics(self, step: int, metrics: Dict[str, float]) -> None:
        self.logged.setdefault(step, {}).update(metrics)


class _HigherPriorityEvalCallback(Callback):
    """Simulates ModelMergeCallback (priority 2) evaluating in post_train_batch."""

    priority = 2

    def __init__(self, eval_batches: List[Dict[str, Any]]) -> None:
        super().__init__()
        self._eval_batches = eval_batches
        self.in_eval = False
        self.eval_steps: List[int] = []
        self.eval_batches_executed = 0

    def post_train_batch(self) -> None:
        self.in_eval = True
        self.eval_steps.append(self.step)
        try:
            with torch.no_grad():
                for batch in self._eval_batches:
                    self.trainer.train_module.eval_batch(dict(batch))  # type: ignore[attr-defined]
                    self.eval_batches_executed += 1
        finally:
            self.in_eval = False


def _build_model() -> TransformerConfig:
    return TransformerConfig.llama_like(
        d_model=16,
        vocab_size=VOCAB_SIZE,
        n_layers=1,
        n_heads=2,
        feed_forward=FeedForwardConfig(hidden_size=32, bias=False),
        attn_backend=AttentionBackendName.torch,
    )


def _make_train_batches(num_batches: int = 3) -> List[Dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(42)
    return [
        {
            "input_ids": torch.randint(0, VOCAB_SIZE, (2, SEQ_LEN), generator=gen),
            "labels": torch.randint(0, VOCAB_SIZE, (2, SEQ_LEN), generator=gen),
        }
        for _ in range(num_batches)
    ]


def _make_eval_batches(*, batch_size: int, count: int, token_id: int = 5) -> List[Dict[str, Any]]:
    return [
        {
            "input_ids": torch.full((batch_size, SEQ_LEN), token_id, dtype=torch.long),
            "metadata": [{"label": "val"}] * batch_size,
        }
        for _ in range(count)
    ]


def _assert_gap_metrics_equal(
    logged_actual: Dict[int, Dict[str, float]],
    logged_expected: Dict[int, Dict[str, float]],
    steps: Tuple[int, ...] = (1, 2),
) -> None:
    for step in steps:
        expected_keys = sorted(k for k in logged_expected[step] if k.startswith("gap/"))
        actual_keys = sorted(k for k in logged_actual[step] if k.startswith("gap/"))
        assert expected_keys, f"expected GAP metrics at step {step}"
        assert actual_keys == expected_keys
        for key in expected_keys:
            assert logged_actual[step][key] == pytest.approx(
                logged_expected[step][key], rel=1e-6, abs=1e-7
            ), f"mismatch at step {step} for {key}"


def _run_gap_trainer(
    work_root: Path,
    *,
    rank_microbatch_size: int = 2 * SEQ_LEN,
    callbacks_extra: Optional[Dict[str, Callback]] = None,
    max_steps: int = 2,
) -> Tuple[Dict[int, Dict[str, float]], _CaptureMetricsCallback]:
    torch.manual_seed(0)
    train_module = TransformerTrainModuleConfig(
        rank_microbatch_size=rank_microbatch_size,
        max_sequence_length=SEQ_LEN,
        optim=AdamWConfig(),
    ).build(_build_model().build(init_device="cpu"), device=torch.device("cpu"))

    work_dir = work_root / "work"
    save_dir = work_root / "save"
    data_loader = _TinyDataLoader(
        batches=_make_train_batches(max_steps + 1),
        work_dir=work_dir,
        global_batch_size=2 * SEQ_LEN,
    )
    capture = _CaptureMetricsCallback()
    callbacks: Dict[str, Callback] = {
        "checkpointer": CheckpointerCallback(enabled=False),
        "gap_monitor": GAPMonitorCallback(enabled=True, monitor=True, interval=1),
        "capture": capture,
    }
    if callbacks_extra:
        callbacks.update(callbacks_extra)

    trainer = Trainer(
        work_dir=work_dir,
        train_module=train_module,
        data_loader=data_loader,
        device=torch.device("cpu"),
        save_folder=str(save_dir),
        checkpointer=Checkpointer(work_dir=work_dir),
        callbacks=callbacks,
        max_duration=Duration.steps(max_steps),
        load_strategy=LoadStrategy.never,
        save_overwrite=True,
    )
    trainer.fit()
    return capture.logged, capture


def test_gap_monitor_ignores_in_loop_eval_activations(tmp_path: Path):
    """In-loop EvaluatorCallback batches must not leak into training GAP activation metrics."""
    eval_batches = _make_eval_batches(batch_size=8, count=3, token_id=5)
    logged_baseline, _ = _run_gap_trainer(tmp_path / "no_eval", max_steps=2)
    evaluator = _TinyEvaluator(eval_batches)
    logged_with_eval, _ = _run_gap_trainer(
        tmp_path / "with_eval",
        callbacks_extra={"evaluator": EvaluatorCallback(evaluators=[evaluator], eval_interval=2)},
        max_steps=2,
    )

    # EvaluatorCallback skips step 1 and runs all eval batches at step 2.
    assert "eval/tiny/CE loss" not in logged_with_eval.get(1, {})
    assert "eval/tiny/CE loss" in logged_with_eval[2]
    assert evaluator.batches_seen == len(eval_batches)
    _assert_gap_metrics_equal(logged_with_eval, logged_baseline, steps=(1, 2))


def test_gap_monitor_skips_dry_run_and_higher_priority_eval(tmp_path: Path, monkeypatch):
    """Dry-run batches and higher-priority no-grad evals in post_train_batch record zero GAP stats."""
    eval_batches = _make_eval_batches(batch_size=4, count=2, token_id=7)
    higher_priority_eval = _HigherPriorityEvalCallback(eval_batches)
    recorded_steps: List[int] = []
    calls_during_eval = 0
    total_calls = 0
    orig_record = GAPMonitorCallback.record_tensor_stats

    def tracking_record(self, name, tensor, kind):
        nonlocal calls_during_eval, total_calls
        recorded_steps.append(self.step)
        total_calls += 1
        if higher_priority_eval.in_eval:
            calls_during_eval += 1
        return orig_record(self, name, tensor, kind)

    monkeypatch.setattr(GAPMonitorCallback, "record_tensor_stats", tracking_record)

    logged_control, _ = _run_gap_trainer(tmp_path / "control", max_steps=2)
    control_calls = total_calls

    recorded_steps.clear()
    total_calls = 0
    logged_with_eval, _ = _run_gap_trainer(
        tmp_path / "higher_priority_eval",
        callbacks_extra={"higher_priority_eval": higher_priority_eval},
        max_steps=2,
    )

    assert higher_priority_eval.eval_steps == [1, 2]
    assert higher_priority_eval.eval_batches_executed == 2 * len(eval_batches)
    assert calls_during_eval == 0
    assert set(recorded_steps) == {1, 2}
    assert total_calls == control_calls
    _assert_gap_metrics_equal(logged_with_eval, logged_control, steps=(1, 2))


def test_gap_monitor_gradient_accumulation_stays_active_across_microbatches(
    tmp_path: Path, monkeypatch
):
    """Gradient accumulation across micro-batches stays monitored, while step-2 eval records zero stats."""
    eval_batches = _make_eval_batches(batch_size=4, count=2, token_id=5)
    embedding_fwd_calls: List[int] = []
    embedding_bwd_calls: List[int] = []
    recorded_steps: List[int] = []
    in_eval = False
    eval_batch_calls = 0
    calls_during_eval = 0
    orig_record = GAPMonitorCallback.record_tensor_stats
    orig_eval_batch = TransformerTrainModule.eval_batch

    def tracking_record(self, name, tensor, kind):
        nonlocal calls_during_eval
        recorded_steps.append(self.step)
        if in_eval:
            calls_during_eval += 1
        if name == "embeddings" and kind == "activation":
            embedding_fwd_calls.append(self.step)
        elif name == "embeddings" and kind == "activation_grad":
            embedding_bwd_calls.append(self.step)
        return orig_record(self, name, tensor, kind)

    def tracking_eval_batch(self, *args: Any, **kwargs: Any):
        nonlocal in_eval, eval_batch_calls
        in_eval = True
        eval_batch_calls += 1
        try:
            return orig_eval_batch(self, *args, **kwargs)
        finally:
            in_eval = False

    monkeypatch.setattr(GAPMonitorCallback, "record_tensor_stats", tracking_record)
    monkeypatch.setattr(TransformerTrainModule, "eval_batch", tracking_eval_batch)

    logged_control, _ = _run_gap_trainer(
        tmp_path / "grad_accum_control",
        rank_microbatch_size=SEQ_LEN,  # 2 instances / 1 per micro-batch -> 2 micro-batches
        max_steps=2,
    )
    assert embedding_fwd_calls == [1, 1, 2, 2]
    assert embedding_bwd_calls == [1, 1, 2, 2]

    embedding_fwd_calls.clear()
    embedding_bwd_calls.clear()
    recorded_steps.clear()

    evaluator = _TinyEvaluator(eval_batches)
    logged_with_eval, _ = _run_gap_trainer(
        tmp_path / "grad_accum_eval",
        rank_microbatch_size=SEQ_LEN,
        callbacks_extra={"evaluator": EvaluatorCallback(evaluators=[evaluator], eval_interval=2)},
        max_steps=2,
    )

    assert evaluator.batches_seen == len(eval_batches)
    assert eval_batch_calls == len(eval_batches)
    assert "eval/tiny/CE loss" in logged_with_eval[2]
    assert calls_during_eval == 0
    assert set(recorded_steps) == {1, 2}
    assert embedding_fwd_calls == [1, 1, 2, 2]
    assert embedding_bwd_calls == [1, 1, 2, 2]
    _assert_gap_metrics_equal(logged_with_eval, logged_control, steps=(1, 2))
