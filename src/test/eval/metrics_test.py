import pytest
import torch

from olmo_core.distributed.utils import get_rank
from olmo_core.eval.metrics import MeanMetric
from olmo_core.testing import BACKENDS, run_distributed_test


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_mean_metric_ignores_non_finite_values_with_zero_weight(bad_value):
    metric = MeanMetric(device=torch.device("cpu"))
    values = torch.tensor([2.0, bad_value, 6.0])
    weights = torch.tensor([1.0, 0.0, 3.0])

    metric.update(values, weight=weights)

    torch.testing.assert_close(metric.compute(), torch.tensor(5.0))


def test_mean_metric_zero_weight_batch_does_not_poison_subsequent_updates():
    metric = MeanMetric(device=torch.device("cpu"))
    metric.update(torch.tensor(float("nan")), weight=0.0)
    metric.update(torch.tensor([4.0, 8.0]), weight=torch.tensor([1.0, 1.0]))

    torch.testing.assert_close(metric.compute(), torch.tensor(6.0))


def test_mean_metric_propagates_non_finite_values_with_non_zero_weight():
    metric = MeanMetric(device=torch.device("cpu"))
    metric.update(torch.tensor([1.0, float("nan")]), weight=torch.tensor([1.0, 1.0]))

    assert torch.isnan(metric.compute())


def test_mean_metric_preserves_int64_precision():
    metric = MeanMetric(device=torch.device("cpu"))
    values = torch.tensor([16777217, -16777216, 42], dtype=torch.int64)
    weights = torch.tensor([1, 1, 0], dtype=torch.int64)

    metric.update(values, weight=weights)

    torch.testing.assert_close(metric.compute(), torch.tensor(0.5))


def test_mean_metric_preserves_int64_precision_inductor():
    metric = MeanMetric(device=torch.device("cpu"))
    values = torch.tensor([16777217, -16777216, 42], dtype=torch.int64)
    weights = torch.tensor([1, 1, 0], dtype=torch.int64)

    compiled_update = torch.compile(metric.update, backend="inductor")
    compiled_update(values, weight=weights)

    torch.testing.assert_close(metric.compute(), torch.tensor(0.5))


@pytest.mark.parametrize("dtype", [torch.uint16, torch.uint32, torch.uint64])
@pytest.mark.parametrize("weight_kind", ["default", "fp32", "same_dtype"])
def test_mean_metric_supports_unsigned_integer_dtypes(dtype, weight_kind):
    metric = MeanMetric(device=torch.device("cpu"))
    values = torch.tensor([2, 4, 6], dtype=dtype)

    if weight_kind == "default":
        metric.update(values)
    elif weight_kind == "fp32":
        metric.update(values, weight=torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32))
    else:
        metric.update(values, weight=torch.tensor([1, 2, 1], dtype=dtype))

    torch.testing.assert_close(metric.compute(), torch.tensor(4.0))


@pytest.mark.parametrize(
    ("value_requires_grad", "weight_requires_grad"),
    [(True, False), (False, True), (True, True)],
)
def test_mean_metric_detaches_grad_tracking_inputs(value_requires_grad, weight_requires_grad):
    metric = MeanMetric(device=torch.device("cpu"))
    values = torch.tensor([2.0, 4.0], requires_grad=value_requires_grad)
    weights = torch.tensor([1.0, 3.0], requires_grad=weight_requires_grad)

    metric.update(values, weight=weights)

    assert not metric.weighted_sum.requires_grad
    assert metric.weighted_sum.is_leaf
    assert not metric.weight.requires_grad
    assert metric.weight.is_leaf
    torch.testing.assert_close(metric.compute(), torch.tensor(3.5))

    metric.reset()
    assert not metric.weighted_sum.requires_grad
    assert metric.weighted_sum.is_leaf
    assert not metric.weight.requires_grad
    assert metric.weight.is_leaf


def run_mean_metric_zero_weight_distributed():
    metric = MeanMetric(device=torch.device("cpu"))
    if get_rank() == 0:
        metric.update(
            torch.tensor([2.0, float("nan")]),
            weight=torch.tensor([1.0, 0.0]),
        )
    else:
        metric.update(
            torch.tensor([float("inf"), 6.0]),
            weight=torch.tensor([0.0, 3.0]),
        )

    torch.testing.assert_close(metric.compute(), torch.tensor(5.0))


@pytest.mark.parametrize("backend", BACKENDS)
def test_mean_metric_zero_weight_distributed(backend):
    run_distributed_test(run_mean_metric_zero_weight_distributed, backend=backend)
