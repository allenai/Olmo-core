import math

import pytest
import torch
import torch.distributed as dist

from olmo_core.testing import BACKENDS, run_distributed_test
from olmo_core.train import ReduceType
from olmo_core.train.utils import reduce_metrics
from olmo_core.utils import get_default_device


def run_reduce_metrics():
    device = get_default_device()
    raw_metrics = {
        0: {
            "train/CrossEntropyLoss": torch.tensor(2.0, device=device),
            "train/masked_instances": torch.tensor(1.0, device=device),
            "optim/total_grad_norm": torch.tensor(1.0, device=device),
        },
        1: {
            "train/CrossEntropyLoss": torch.tensor(
                1.5 if dist.get_rank() == 0 else 2.5, device=device
            ),
            "train/masked_instances": torch.tensor(
                0.0 if dist.get_rank() == 0 else 1.0, device=device
            ),
            "train/rank": torch.tensor(float(dist.get_rank()), device=device),
            "optim/weight_norm": torch.tensor(2.0 if dist.get_rank() == 0 else 3.0, device=device),
        },
    }
    metrics_reduce_type = {
        "train/CrossEntropyLoss": ReduceType.mean,
        "train/rank": ReduceType.max,
        "train/masked_instances": ReduceType.sum,
        "optim/total_grad_norm": None,
        "optim/weight_norm": ReduceType.l2_norm,
    }

    metrics = reduce_metrics(raw_metrics, metrics_reduce_type, device)
    if dist.get_rank() == 0:
        assert metrics == {
            0: {
                "train/CrossEntropyLoss": 2.0,
                "optim/total_grad_norm": 1.0,
                "train/masked_instances": 2.0,
            },
            1: {
                "train/CrossEntropyLoss": 2.0,
                "train/rank": 1.0,
                "train/masked_instances": 1.0,
                "optim/weight_norm": math.sqrt(13),
            },
        }


@pytest.mark.parametrize("backend", BACKENDS)
def test_reduce_metrics(backend):
    run_distributed_test(run_reduce_metrics, backend=backend)


def run_reduce_metrics_with_rank_dependent_metrics(case: str):
    # Metrics recorded from background threads (like an async checkpoint's done-callback) can be
    # present on some ranks but not others when the metrics are reduced. Every rank should still
    # get the same, correct result, and none should hang or crash.
    device = get_default_device()
    rank = dist.get_rank()
    raw_metrics: dict
    metrics_reduce_type: dict
    expected: dict
    if case == "extra_metric_on_one_rank":
        raw_metrics = {1: {"train/CrossEntropyLoss": torch.tensor(1.0 + 2 * rank, device=device)}}
        metrics_reduce_type = {"train/CrossEntropyLoss": ReduceType.mean}
        if rank == 0:
            raw_metrics[1]["checkpoint/save_async_duration_s"] = torch.tensor(5.0, device=device)
            metrics_reduce_type["checkpoint/save_async_duration_s"] = ReduceType.max
        expected = {
            1: {"train/CrossEntropyLoss": 2.0, "checkpoint/save_async_duration_s": 5.0},
        }
    elif case == "no_metrics_on_one_rank":
        raw_metrics = {}
        metrics_reduce_type = {}
        if rank == 0:
            raw_metrics = {
                1: {"checkpoint/save_async_duration_s": torch.tensor(5.0, device=device)}
            }
            metrics_reduce_type = {"checkpoint/save_async_duration_s": ReduceType.max}
        expected = {1: {"checkpoint/save_async_duration_s": 5.0}}
    elif case == "metric_at_different_steps":
        raw_metrics = {
            1 + rank: {"checkpoint/save_async_duration_s": torch.tensor(5.0 + rank, device=device)}
        }
        metrics_reduce_type = {"checkpoint/save_async_duration_s": ReduceType.max}
        expected = {
            1: {"checkpoint/save_async_duration_s": 5.0},
            2: {"checkpoint/save_async_duration_s": 6.0},
        }
    elif case == "no_metrics_on_any_rank":
        raw_metrics = {}
        metrics_reduce_type = {}
        expected = {}
    else:
        raise ValueError(case)

    metrics = reduce_metrics(raw_metrics, metrics_reduce_type, device, metrics_consistent=True)
    assert metrics == expected


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "case",
    [
        "extra_metric_on_one_rank",
        "no_metrics_on_one_rank",
        "metric_at_different_steps",
        "no_metrics_on_any_rank",
    ],
)
def test_reduce_metrics_with_rank_dependent_metrics(backend, case):
    run_distributed_test(
        run_reduce_metrics_with_rank_dependent_metrics, backend=backend, func_args=(case,)
    )
