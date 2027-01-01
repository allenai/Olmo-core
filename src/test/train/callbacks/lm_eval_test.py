import math
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from olmo_core.eval.lm_evaluator import LMEvaluator
from olmo_core.nn.attention.ring import RingAttentionZigZagLoadBalancer
from olmo_core.nn.lm_head import LMOutputWithLoss
from olmo_core.train.callbacks import EvaluatorCallback
from olmo_core.train.train_module import TransformerTrainModule


@pytest.mark.parametrize(
    "masks,ignore_index,fraction",
    [
        ({}, -100, 2 / 3),
        ({"label_mask": [[True, True, True, False]]}, -100, 1.0),
        ({"label_mask": [[False, True, False, True]]}, -1, 1 / 2),
        ({"attention_mask": [[1, 1, 0, 1]]}, -100, 1 / 2),
    ],
)
def test_lm_eval_counts_only_valid_next_tokens(monkeypatch, masks, ignore_index, fraction):
    """An ignored target and a perfectly predicted target both cost zero; only one counts."""
    cpu = torch.device("cpu")
    monkeypatch.setattr(
        "olmo_core.train.callbacks.evaluator_callback.get_default_device", lambda: cpu
    )
    batch = {
        "input_ids": torch.tensor([[0, 1, 0, 1]]),
        "metadata": [{"label": "test"}],
        **{key: torch.tensor(value) for key, value in masks.items()},
    }
    evaluator = LMEvaluator(name="lm", batches=[batch], labels=["test"], device=cpu)

    def eval_batch(batch, labels):
        # Next-token losses before masking: log(2), log(2), 0, ignored.
        logits = torch.tensor([[[0.0, 0.0], [0.0, 0.0], [0.0, 1000.0], [0.0, 0.0]]])
        losses = F.cross_entropy(
            logits.transpose(1, 2), labels, ignore_index=ignore_index, reduction="none"
        )
        return LMOutputWithLoss(logits, losses.sum(), losses, None)

    callback = EvaluatorCallback(evaluators=[evaluator])
    trainer = Mock(dp_process_group=None)
    callback.trainer = trainer
    trainer.train_module.label_ignore_index = ignore_index
    trainer.train_module.eval_batch.side_effect = eval_batch
    callback.perform_eval()

    metrics = evaluator.compute_metrics()
    assert metrics["test/CE loss"].item() == pytest.approx(fraction * math.log(2))
    assert metrics["test/PPL"].item() == pytest.approx(2**fraction)


@pytest.mark.parametrize("packed", [False, True])
def test_eval_mask_follows_context_parallel_padding(packed):
    """Exercise rank zero of a two-way zigzag split without a process group."""
    module = object.__new__(TransformerTrainModule)
    module._cp_config = Mock()
    module._tp_config = None
    module._model_mode = "eval"
    module.autocast_precision = None
    module.label_ignore_index = -100
    module.model = Mock()
    module.model._cp_load_balancer = RingAttentionZigZagLoadBalancer(cp_rank=0, cp_world_size=2)
    ids = torch.arange(8).view(1, -1)
    batch: dict = {"input_ids": ids, "label_mask": ids.ne(7)}
    if packed:
        batch.update(doc_lens=torch.tensor([[3, 5]]), max_doc_lens=[5])
        # Document one: token 0, pad. Document two: tokens 3, 4, pad, pad.
        expected = [True, False, True, True] + [False] * 12
    else:
        # First and last chunks: tokens 0, 1, 6, 7 (the last has no target).
        expected = [True, True, True, False]

    module.eval_batch(batch)
    assert batch["label_mask"].tolist() == [expected]
