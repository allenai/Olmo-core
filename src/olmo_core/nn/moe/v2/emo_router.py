import os
from typing import TYPE_CHECKING, Dict, Optional, Tuple, Union

import torch
import torch.nn.functional as F

import olmo_core.ops.moe as ops
from olmo_core.exceptions import OLMoConfigurationError

from ..emo import EmoRouterConfig
from ..router import MoERouterGatingFunction
from .checkpointing import is_checkpoint_recomputing
from .router import MoERouterV2, RouterAuxLossInfo

if TYPE_CHECKING:
    from olmo_core.train.common import ReduceType


class EmoRouterV2(MoERouterV2):
    """Document-level expert-pool routing for the v2 routed-expert path.

    This router only controls routed experts. The v2 ``SharedExperts`` branch is
    independent and remains active exactly as configured by the transformer block.
    """

    def __init__(self, *, emo: EmoRouterConfig, **kwargs):
        super().__init__(**kwargs)
        self.emo = emo
        self._profile_document_pool = os.environ.get("OLMO_PROFILE_EMO_DOCUMENT_POOL", "0") == "1"
        self._profile_top16 = os.environ.get("OLMO_PROFILE_EMO_TOP16", "0") == "1"
        # Cached (routing_key, expert_indices) from the latest training forward for recompute.
        self._forward_routing: Optional[Tuple[Tuple[int, Tuple[int, ...]], torch.Tensor]] = None
        self.recompute_routing_reuses = 0
        self.emo.validate_for_router(num_experts=self.num_experts, top_k=self.top_k)

        unsupported = {
            "uniform_expert_assignment": self.uniform_expert_assignment,
            "random_expert_assignment": self.random_expert_assignment,
            "bias_gamma": self.bias_gamma is not None,
            "score_correction_bias": self.score_correction_bias,
            "grouped routing": self.n_group is not None or self.topk_group is not None,
            "recompute fp32 cast": self.use_recompute_fp32_cast,
        }
        enabled = [name for name, value in unsupported.items() if value]
        if enabled:
            raise OLMoConfigurationError(f"EMO routing does not support: {', '.join(enabled)}")

    @property
    def requires_segment_ids(self) -> bool:
        return True

    @property
    def eos_token_id(self) -> int:
        return self.emo.eos_token_id

    def _draw_per_document_pool_sizes(self, segment_ids: torch.Tensor) -> torch.Tensor:
        return torch.randint(
            self.emo.min_document_expert_pool,
            self.emo.max_document_expert_pool + 1,
            segment_ids.shape,
            device=segment_ids.device,
        )

    def _pool_sizes(
        self,
        segment_ids: torch.Tensor,
        branch_prefix_end: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self.training:
            return torch.full_like(segment_ids, self.emo.eval_pool_size())

        pool_sizes = self._draw_per_document_pool_sizes(segment_ids).gather(1, segment_ids)
        if branch_prefix_end is not None:
            has_parent = branch_prefix_end >= 0
            pool_sizes = torch.where(
                has_parent,
                pool_sizes.gather(1, branch_prefix_end.clamp_min(0)),
                pool_sizes,
            )
        return pool_sizes

    @staticmethod
    def _add_branch_prefix_scores(
        document_scores: torch.Tensor, branch_prefix_end: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if branch_prefix_end is None:
            return document_scores
        has_parent = branch_prefix_end >= 0
        parent_idx = branch_prefix_end.clamp_min(0)
        parent_scores = document_scores.gather(
            1, parent_idx.unsqueeze(-1).expand_as(document_scores)
        )
        return torch.where(
            has_parent.unsqueeze(-1), document_scores + parent_scores, document_scores
        )

    @torch.no_grad()
    def _select_experts(
        self,
        logits: torch.Tensor,
        scores: torch.Tensor,
        segment_ids: torch.Tensor,
        token_mask: Optional[torch.Tensor] = None,
        branch_prefix_end: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Select ``top_k`` expert indices per token within each document's pool.

        Runs under ``torch.no_grad()`` so autograd saves identical tensors whether recomputation
        re-runs selection or reuses cached indices.
        """
        pool_scores = (
            scores * token_mask.to(device=scores.device, dtype=scores.dtype).unsqueeze(-1)
            if token_mask is not None
            else scores
        )
        pool_sizes = self._pool_sizes(segment_ids, branch_prefix_end)
        if self.emo.causal_pool:
            document_scores = self._add_branch_prefix_scores(
                ops.doc_prefix_sum(pool_scores, segment_ids), branch_prefix_end
            )
            keep = ops.pool_keep_mask_inverse_scatter(document_scores, pool_sizes)
        elif (
            self._profile_document_pool
            and branch_prefix_end is None
            and pool_scores.is_cuda
            and self.num_experts == 512
        ):
            from olmo_core.ops.emo_document_pool import document_pool_keep_mask

            keep = document_pool_keep_mask(pool_scores, segment_ids, pool_sizes)
        else:
            document_scores = self._add_branch_prefix_scores(
                ops.doc_sum_scatter(pool_scores, segment_ids), branch_prefix_end
            )
            keep = ops.pool_keep_mask(document_scores, pool_sizes)

        if self.gating_function == MoERouterGatingFunction.topk_softmax:
            selection_logits = logits.masked_fill(~keep, float("-inf"))
            _, expert_indices = selection_logits.topk(self.top_k, dim=-1)
        else:
            selection_scores = scores.masked_fill(~keep, float("-inf"))
            if self._profile_top16 and self.top_k == 16 and self.num_experts == 512:
                from olmo_core.ops.moe_top16 import top16_native_indices

                expert_indices = top16_native_indices(selection_scores)
            else:
                _, expert_indices = selection_scores.topk(self.top_k, dim=-1)
        return expert_indices

    @staticmethod
    def _routing_key(segment_ids: torch.Tensor) -> Tuple[int, Tuple[int, ...]]:
        # Checkpointing keeps forward input tensors alive until recompute, so (data_ptr, shape)
        # identifies the pass.
        return segment_ids.data_ptr(), tuple(segment_ids.shape)

    @torch.compiler.disable
    def _keep_routing_for_recompute(
        self, segment_ids: torch.Tensor, expert_indices: torch.Tensor
    ) -> None:
        if not is_checkpoint_recomputing():
            self._forward_routing = (self._routing_key(segment_ids), expert_indices.detach())

    @torch.compiler.disable
    def _routing_of_forward_pass(self, segment_ids: torch.Tensor) -> Optional[torch.Tensor]:
        """
        Pop and return cached ``expert_indices`` if this call is the checkpoint recompute of the
        most recent training forward; otherwise return ``None``.
        """
        if not is_checkpoint_recomputing() or self._forward_routing is None:
            return None
        (key, expert_indices), self._forward_routing = self._forward_routing, None
        if key != self._routing_key(segment_ids):
            return None
        self.recompute_routing_reuses += 1
        # Advance RNG to match _select_experts' pool-size draw so downstream ops see the same RNG state.
        self._draw_per_document_pool_sizes(segment_ids)
        return expert_indices

    def forward(
        self,
        x: torch.Tensor,
        scores_only: bool,
        *,
        loss_div_factor: Optional[Union[torch.Tensor, float]] = None,
        segment_ids: Optional[torch.Tensor] = None,
        token_mask: Optional[torch.Tensor] = None,
        branch_prefix_end: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[RouterAuxLossInfo]
    ]:
        if scores_only:
            raise OLMoConfigurationError(
                "EMO is only supported for the routed-expert router; configure shared-expert "
                "mixing with a separate standard router"
            )
        if segment_ids is None:
            raise OLMoConfigurationError("EMO routing requires per-token segment_ids")
        for name, tensor in (
            ("segment_ids", segment_ids),
            ("token_mask", token_mask),
            ("branch_prefix_end", branch_prefix_end),
        ):
            if tensor is not None and tensor.shape != x.shape[:2]:
                raise OLMoConfigurationError(
                    f"{name} shape {tuple(tensor.shape)} must match token shape {tuple(x.shape[:2])}"
                )

        x = self.jitter(x)
        logits = self.get_expert_logits(x.float()).float()
        if self.gating_function in (
            MoERouterGatingFunction.softmax,
            MoERouterGatingFunction.topk_softmax,
        ):
            scores = logits.softmax(dim=-1)
        elif self.gating_function == MoERouterGatingFunction.sigmoid:
            scores = logits.sigmoid()
            if self.sigmoid_stability_epsilon:
                scores = scores + self.sigmoid_stability_epsilon
        else:
            raise NotImplementedError(self.gating_function)

        reuse = self.emo.reuse_routing_in_recompute and self.training
        expert_indices = self._routing_of_forward_pass(segment_ids) if reuse else None
        if expert_indices is None:
            expert_indices = self._select_experts(
                logits,
                scores,
                segment_ids,
                token_mask=token_mask,
                branch_prefix_end=branch_prefix_end,
            )
            if reuse:
                self._keep_routing_for_recompute(segment_ids, expert_indices)
        if self.gating_function == MoERouterGatingFunction.topk_softmax:
            expert_weights = logits.gather(-1, expert_indices).softmax(dim=-1)
        else:
            expert_weights = scores.gather(-1, expert_indices)

        if self.normalize_expert_weights is not None:
            expert_weights = F.normalize(expert_weights, p=self.normalize_expert_weights, dim=-1)
        if self.restore_weight_scale:
            expert_weights = expert_weights * self.top_k
        if self.expert_weight_scale is not None:
            expert_weights = expert_weights * self.expert_weight_scale
        if self.original_top_k is not None and self.top_k != self.original_top_k:
            expert_weights = expert_weights * (self.original_top_k / self.top_k) ** 0.5

        with torch.no_grad():
            counts, batched_counts = self._expert_counts(expert_indices)
            aux_counts, aux_batched_counts = (
                self._expert_counts(expert_indices, token_mask)
                if token_mask is not None
                else (counts, batched_counts)
            )

        aux_loss_info = RouterAuxLossInfo(
            scores=scores,
            logits=logits,
            batch_size_per_expert=aux_counts,
            batched_batch_size_per_expert=aux_batched_counts,
            loss_div_factor=loss_div_factor,
            token_mask=token_mask,
        )
        return expert_weights, expert_indices, counts, aux_loss_info

    @torch.no_grad()
    def compute_metrics(
        self, reset: bool = True
    ) -> Dict[str, Tuple[torch.Tensor, Optional["ReduceType"]]]:
        from olmo_core.train.common import ReduceType

        reuses = self.recompute_routing_reuses
        out = super().compute_metrics(reset=reset)
        if self.emo.reuse_routing_in_recompute:
            out["recompute routing reuses"] = (
                torch.tensor(float(reuses), device=self.device),
                ReduceType.sum,
            )
        return out

    def reset_metrics(self):
        super().reset_metrics()
        self.recompute_routing_reuses = 0

    def extra_repr(self) -> str:
        return (
            f"{super().extra_repr()}, emo_pool="
            f"[{self.emo.min_document_expert_pool}, {self.emo.max_document_expert_pool}]"
            + (", causal" if self.emo.causal_pool else "")
        )
