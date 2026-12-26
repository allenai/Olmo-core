from dataclasses import dataclass
from typing import Optional, Tuple, Type

import torch
import torch.nn as nn
from torch.optim.optimizer import Optimizer

from ..distributed.utils import distribute_like, get_local_tensor
from .config import OptimConfig
from .skip_step_optimizer import SkipStepOptimizer


def lion_step(
    p: nn.Parameter,
    *,
    lr: float,
    weight_decay: float,
    exp_avg: torch.Tensor,
    betas: Tuple[float, float],
    step_factor: torch.Tensor,
):
    if p.grad is None:
        return

    beta1, beta2 = betas

    p_local = get_local_tensor(p)
    grad_local = get_local_tensor(distribute_like(p, p.grad))
    exp_avg_local = get_local_tensor(distribute_like(p, exp_avg))

    # Zero out gradients when skipping the step (step_factor == 0) so NaN/Inf gradients
    # cannot poison parameters or momentum buffers via 0.0 * NaN/Inf = NaN, without
    # triggering a host-device sync.
    skip = step_factor == 0
    if grad_local.is_sparse:
        grad_coalesced = grad_local.coalesce()
        values = grad_coalesced.values()
        masked_values = torch.where(skip, torch.zeros_like(values), values)
        grad = torch.sparse_coo_tensor(
            grad_coalesced.indices(),
            masked_values,
            size=grad_coalesced.size(),
            dtype=grad_coalesced.dtype,
            device=grad_coalesced.device,
        )
    else:
        grad = torch.where(skip, torch.zeros_like(grad_local), grad_local)

    # Perform step weight decay
    p_local.mul_(1 - step_factor * (lr * weight_decay))

    # Weight update
    update = exp_avg_local * beta1 + grad * (1 - beta1)
    signed_update = torch.where(skip, torch.zeros_like(update), torch.sign(update))
    p_local.add_(signed_update, alpha=-lr)

    # Decay the momentum running average coefficient
    exp_avg_local.mul_(1 - step_factor * (1 - beta2)).add_(grad, alpha=1 - beta2)


class Lion(Optimizer):
    """
    An implementation of the Lion optimizer.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.0,
    ):
        assert lr > 0.0
        assert all([0.0 <= beta <= 1.0 for beta in betas])
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None) -> None:
        if closure is not None:
            with torch.enable_grad():
                closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p)
                    state["step_factor"] = torch.tensor(1.0, device=p.device)

                lion_step(
                    p,
                    lr=group["lr"],
                    weight_decay=group["weight_decay"],
                    betas=group["betas"],
                    exp_avg=state["exp_avg"],
                    step_factor=state["step_factor"],
                )


class SkipStepLion(SkipStepOptimizer):
    """
    A "skip step" version of :class:`Lion`.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.0,
        rolling_interval_length: int = 128,
        sigma_factor: int = 6,
    ) -> None:
        assert lr > 0.0
        assert all([0.0 <= beta <= 1.0 for beta in betas])
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super().__init__(
            params,
            defaults,
            rolling_interval_length=rolling_interval_length,
            sigma_factor=sigma_factor,
        )
        self._step_skipped: Optional[torch.Tensor] = None

    @property
    def step_skipped(self) -> torch.Tensor:
        if self._step_skipped is not None:
            return self._step_skipped
        else:
            return torch.tensor(0.0)

    @torch.no_grad()
    def step(self, closure=None) -> None:
        if closure is not None:
            with torch.enable_grad():
                closure()

        step_factor = self.get_step_factor()
        self._step_skipped = 1 - step_factor
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                if len(state) == 0:
                    state["exp_avg"] = torch.zeros_like(p)

                lion_step(
                    p,
                    lr=group["lr"],
                    weight_decay=group["weight_decay"],
                    betas=group["betas"],
                    exp_avg=state["exp_avg"],
                    step_factor=step_factor,
                )


@OptimConfig.register("lion")
@dataclass
class LionConfig(OptimConfig[Lion]):
    """
    Configuration class for building a :class:`Lion` optimizer.
    """

    lr: float = 1e-4
    betas: Tuple[float, float] = (0.9, 0.99)
    weight_decay: float = 0.0

    @classmethod
    def optimizer(cls) -> Type[Lion]:
        return Lion


@OptimConfig.register("skip_step_lion")
@dataclass
class SkipStepLionConfig(OptimConfig[SkipStepLion]):
    """
    Configuration class for building a :class:`SkipStepLion` optimizer.
    """

    lr: float = 1e-4
    betas: Tuple[float, float] = (0.9, 0.99)
    weight_decay: float = 0.0
    rolling_interval_length: int = 128
    sigma_factor: int = 6

    @classmethod
    def optimizer(cls) -> Type[SkipStepLion]:
        return SkipStepLion
