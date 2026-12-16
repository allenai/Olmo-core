import sys
from dataclasses import dataclass

import numpy as np
import torch

from olmo_core import script_utils
from olmo_core.data import NumpyDataLoaderConfig, NumpyFSLDatasetConfig, TokenizerConfig
from olmo_core.data.types import NumpyDatasetDType
from olmo_core.nn.transformer import TransformerConfig
from olmo_core.optim import AdamWConfig
from olmo_core.train import Duration, TrainerConfig
from olmo_core.train.callbacks import Callback, CheckpointerCallback
from olmo_core.train.train_module import (
    TransformerTrainModule,
    TransformerTrainModuleConfig,
)


def test_main_restores_training_state_when_resuming_from_save_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(script_utils, "prepare_training_environment", lambda **kwargs: None)

    sequence_length = 8
    vocab_size = 32
    token_path = tmp_path / "tokens.npy"
    np.random.default_rng(0).integers(0, vocab_size - 2, size=128, dtype=np.uint16).tofile(
        token_path
    )
    starts = []

    @dataclass
    class RecordStart(Callback):
        def pre_train(self):
            module = self.trainer.train_module
            assert isinstance(module, TransformerTrainModule) and module.optim is not None
            optimizer_steps = {int(state["step"]) for state in module.optim.state.values()}
            starts.append((self.trainer.global_step, optimizer_steps))

    def train(save_folder, max_steps, load_path=None):
        monkeypatch.setattr(sys, "argv", ["train.py", "--save-folder", str(save_folder)])

        def build_config(opts, _):
            return script_utils.ExperimentConfig(
                model=TransformerConfig.llama_like(
                    d_model=16, vocab_size=vocab_size, n_layers=1, n_heads=2
                ),
                dataset=NumpyFSLDatasetConfig(
                    paths=[str(token_path)],
                    sequence_length=sequence_length,
                    work_dir=str(tmp_path / "data"),
                    dtype=NumpyDatasetDType.uint16,
                    tokenizer=TokenizerConfig(
                        vocab_size=vocab_size,
                        eos_token_id=vocab_size - 1,
                        pad_token_id=vocab_size - 2,
                    ),
                ),
                data_loader=NumpyDataLoaderConfig(
                    global_batch_size=sequence_length, seed=0, num_workers=0
                ),
                train_module=TransformerTrainModuleConfig(
                    rank_microbatch_size=sequence_length,
                    max_sequence_length=sequence_length,
                    optim=AdamWConfig(lr=1e-2),
                ),
                trainer=TrainerConfig(
                    save_folder=opts.save_folder,
                    save_overwrite=True,
                    load_path=str(load_path) if load_path else None,
                    load_trainer_state=False,
                    load_optim_state=False,
                    max_duration=Duration.steps(max_steps),
                )
                .with_callback(
                    "checkpointer",
                    CheckpointerCallback(
                        save_interval=1, pre_train_checkpoint=False, save_async=False
                    ),
                )
                .with_callback("record", RecordStart()),
            )

        script_utils.main(build_config)

    pretrain = tmp_path / "pretrain"
    midtrain = tmp_path / "midtrain"
    train(pretrain, max_steps=1)
    train(midtrain, max_steps=1, load_path=pretrain / "step1")
    train(midtrain, max_steps=2, load_path=pretrain / "step1")

    assert starts == [(0, set()), (0, set()), (1, {1})]
