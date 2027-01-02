import os
import time
from typing import cast

import pytest
import torch
import torch.distributed as dist

from olmo_core.distributed.utils import barrier, get_rank
from olmo_core.io import dir_is_empty, file_exists, is_url, normalize_path
from olmo_core.testing import run_distributed_test
from olmo_core.train.checkpoint import Checkpointer
from olmo_core.train.train_module import BasicTrainModule, TrainModule


def run_checkpointer(base_dir, work_dir, model_factory):
    dir = f"{normalize_path(base_dir)}/{Checkpointer.checkpoint_dirname(10)}"

    if not is_url(dir):
        os.environ["OLMO_SHARED_FS"] = "1"

    checkpointer = Checkpointer(work_dir=work_dir)
    model = model_factory()
    optim = torch.optim.AdamW(model.parameters())
    train_module = BasicTrainModule(model, optim, 128)

    # Save checkpoint.
    checkpointer.save(dir, train_module, {"rank": get_rank()})
    barrier()

    assert file_exists((f"{dir}/train/rank0.pt"))
    assert file_exists((f"{dir}/train/rank1.pt"))
    assert not dir_is_empty((f"{dir}/model_and_optim"))
    assert checkpointer.dir_is_checkpoint(dir)
    assert list(checkpointer.find_checkpoints(base_dir)) == [(10, dir)]
    assert checkpointer.latest_checkpoint(base_dir) == dir

    # Load checkpoint.
    train_state = checkpointer.load(dir, train_module)
    assert train_state is not None
    assert train_state["rank"] == get_rank()


def test_checkpointer_with_local_dir(tmp_path, tiny_model_factory):
    run_distributed_test(
        run_checkpointer,
        func_args=(tmp_path / "checkpoint", tmp_path / "work_dir", tiny_model_factory),
        start_method="spawn",
    )


def test_checkpointer_with_remote_s3_dir(s3_checkpoint_dir, tmp_path, tiny_model_factory):
    from botocore.exceptions import NoCredentialsError

    try:
        dir_is_empty(s3_checkpoint_dir)
    except NoCredentialsError:
        pytest.skip("Requires AWS credentials")

    run_distributed_test(
        run_checkpointer,
        func_args=(s3_checkpoint_dir, tmp_path / "work_dir", tiny_model_factory),
        start_method="spawn",
    )


def test_checkpointer_with_remote_gcs_dir(gcs_checkpoint_dir, tmp_path, tiny_model_factory):
    from google.auth.exceptions import DefaultCredentialsError

    try:
        dir_is_empty(gcs_checkpoint_dir)
    except DefaultCredentialsError:
        pytest.skip("Requires authentication with Google Cloud")

    run_distributed_test(
        run_checkpointer,
        func_args=(gcs_checkpoint_dir, tmp_path / "work_dir", tiny_model_factory),
        start_method="spawn",
    )


def run_async_checkpointer(dir, work_dir, model_factory):
    dir = normalize_path(dir)

    if not is_url(dir):
        os.environ["OLMO_SHARED_FS"] = "1"

    checkpointer = Checkpointer(work_dir=work_dir, process_group=dist.new_group())
    model = model_factory()
    optim = torch.optim.AdamW(model.parameters())
    train_module = BasicTrainModule(model, optim, 128)

    # Save checkpoint.
    future = checkpointer.save_async(dir, train_module, {"rank": get_rank()})
    future.result()
    time.sleep(0.1)  # allow done callback to run.
    barrier()

    assert file_exists((f"{dir}/train/rank0.pt"))
    assert file_exists((f"{dir}/train/rank1.pt"))
    assert not dir_is_empty((f"{dir}/model_and_optim"))
    assert checkpointer.dir_is_checkpoint(dir)

    # Load checkpoint.
    train_state = checkpointer.load(dir, train_module)
    assert train_state is not None
    assert train_state["rank"] == get_rank()


def test_async_checkpointer_with_local_dir(tmp_path, tiny_model_factory):
    run_distributed_test(
        run_async_checkpointer,
        func_args=(tmp_path / "checkpoint", tmp_path / "work_dir", tiny_model_factory),
        start_method="spawn",
    )


def test_async_checkpointer_with_remote_s3_dir(s3_checkpoint_dir, tmp_path, tiny_model_factory):
    from botocore.exceptions import NoCredentialsError

    try:
        dir_is_empty(s3_checkpoint_dir)
    except NoCredentialsError:
        pytest.skip("Requires AWS credentials")

    run_distributed_test(
        run_async_checkpointer,
        func_args=(s3_checkpoint_dir, tmp_path / "work_dir", tiny_model_factory),
        start_method="spawn",
    )


def test_async_checkpointer_with_remote_gcs_dir(gcs_checkpoint_dir, tmp_path, tiny_model_factory):
    from google.auth.exceptions import DefaultCredentialsError

    try:
        dir_is_empty(gcs_checkpoint_dir)
    except DefaultCredentialsError:
        pytest.skip("Requires authentication with Google Cloud")

    run_distributed_test(
        run_async_checkpointer,
        func_args=(gcs_checkpoint_dir, tmp_path / "work_dir", tiny_model_factory),
        start_method="spawn",
    )


class _RecordingDirectTrainModule:
    """Minimal stand-in exposing the direct-checkpoint API used by :class:`Checkpointer`."""

    def __init__(self, *, reset_optimizer_states_on_resume: bool):
        self.reset_optimizer_states_on_resume = reset_optimizer_states_on_resume
        self.received_reset = "unset"

    def load_state_dict_direct(self, dir, *, reset_optimizer_states_on_load=None, **kwargs):
        del dir, kwargs
        self.received_reset = reset_optimizer_states_on_load


@pytest.mark.parametrize("has_trainer_state", [True, False])
def test_checkpointer_resume_reset_only_applies_on_actual_resume(
    tmp_path, monkeypatch, has_trainer_state
):
    from torch.distributed.checkpoint.metadata import Metadata

    from olmo_core.train import checkpoint as checkpoint_module

    # Avoid needing a real distributed checkpoint on disk: the trainer-state probe is driven by the
    # presence of train/rank0.pt, and everything else is stubbed.
    monkeypatch.setattr(
        checkpoint_module, "get_checkpoint_metadata", lambda _dir: Metadata(state_dict_metadata={})
    )
    monkeypatch.setattr(checkpoint_module, "broadcast_object", lambda obj, **_kwargs: obj)

    dir = tmp_path / "checkpoint"
    (dir / "model_and_optim").mkdir(parents=True)
    if has_trainer_state:
        (dir / "train").mkdir()
        torch.save({"rank": 0}, dir / "train" / "rank0.pt")

    train_module = _RecordingDirectTrainModule(reset_optimizer_states_on_resume=True)
    checkpointer = Checkpointer(work_dir=tmp_path / "work_dir")
    # Default load_trainer_state=None: the resume reset must apply only when trainer state is found.
    # The fake only needs the duck-typed direct-checkpoint surface Checkpointer.load() probes for.
    checkpointer.load(dir, cast(TrainModule, train_module))

    assert train_module.received_reset is (True if has_trainer_state else None)


@pytest.mark.parametrize("standalone", [True, False])
def test_checkpointer_load_broadcasts_on_process_group(tmp_path, monkeypatch, standalone):
    from torch.distributed.checkpoint.metadata import Metadata

    from olmo_core.train import checkpoint as checkpoint_module

    fake_pg = object()
    expected_src = 3
    broadcast_calls = []
    load_state_dict_calls = []

    def fake_get_rank(group=None):
        if group is fake_pg:
            return 0
        return 1

    def fake_get_global_rank(group_rank, group=None):
        assert group is fake_pg
        assert group_rank == 0
        return expected_src

    def fake_broadcast_object(obj, src=0, group=None):
        broadcast_calls.append((obj, src, group))
        return obj

    def fake_load_state_dict(dir, state_dict, *, process_group=None, **kwargs):
        del state_dict, kwargs
        load_state_dict_calls.append((dir, process_group))

    dir = tmp_path / "checkpoint"
    expected_dir = str(dir) if standalone else f"{dir}/model_and_optim"

    def fake_get_checkpoint_metadata(path):
        if standalone and path == f"{dir}/model_and_optim":
            raise FileNotFoundError(path)
        return Metadata(state_dict_metadata={})

    monkeypatch.setattr(checkpoint_module, "get_rank", fake_get_rank)
    monkeypatch.setattr(checkpoint_module, "get_global_rank", fake_get_global_rank)
    monkeypatch.setattr(checkpoint_module, "broadcast_object", fake_broadcast_object)
    monkeypatch.setattr(checkpoint_module, "get_checkpoint_metadata", fake_get_checkpoint_metadata)
    monkeypatch.setattr(checkpoint_module, "load_state_dict", fake_load_state_dict)

    class _StubTrainModule:
        def state_dict_to_load(self, metadata, *, optim=None):
            del metadata, optim
            return {}

        def load_state_dict(self, state_dict):
            del state_dict

    if standalone:
        dir.mkdir(parents=True)
    else:
        (dir / "model_and_optim").mkdir(parents=True)
        (dir / "train").mkdir()
        torch.save({"step": 1}, dir / "train" / "rank0.pt")

    checkpointer = Checkpointer(
        work_dir=tmp_path / "work_dir", process_group=cast(dist.ProcessGroup, fake_pg)
    )
    checkpointer.load(dir, cast(TrainModule, _StubTrainModule()))

    assert broadcast_calls == [(expected_dir, expected_src, fake_pg)]
    assert load_state_dict_calls == [(expected_dir, fake_pg)]


def run_checkpointer_load_with_non_zero_subgroup(ckpt_dir, work_dir, model_factory):
    rank = get_rank()

    pg = dist.new_group(ranks=[1, 2])
    if rank in (1, 2):
        model = model_factory()
        optim = torch.optim.AdamW(model.parameters())
        train_module = BasicTrainModule(model, optim, 128)
        checkpointer = Checkpointer(work_dir=work_dir / f"load_rank{rank}", process_group=pg)

        train_state = checkpointer.load(ckpt_dir, train_module)

        if os.path.isfile(f"{ckpt_dir}/train/rank0.pt"):
            assert train_state == {"step": 5}
        else:
            assert train_state is None
        for p in model.parameters():
            torch.testing.assert_close(p, torch.full_like(p, 0.25))

    barrier()


@pytest.mark.parametrize("standalone", [True, False])
def test_checkpointer_load_with_non_zero_subgroup(
    tmp_path, monkeypatch, tiny_model_factory, standalone
):
    from olmo_core.distributed.checkpoint import save_model_and_optim_state

    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")

    base_dir = tmp_path / "checkpoint"
    work_dir = tmp_path / "work_dir"
    ckpt_dir = f"{normalize_path(base_dir)}/{Checkpointer.checkpoint_dirname(5)}"

    model = tiny_model_factory()
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(0.25)
    optim = torch.optim.AdamW(model.parameters())
    if standalone:
        save_model_and_optim_state(ckpt_dir, model, optim)
    else:
        checkpointer = Checkpointer(work_dir=work_dir / "save")
        train_module = BasicTrainModule(model, optim, 128)
        checkpointer.save(ckpt_dir, train_module, {"step": 5})

    run_distributed_test(
        run_checkpointer_load_with_non_zero_subgroup,
        world_size=3,
        backend="gloo",
        start_method="spawn",
        func_args=(ckpt_dir, work_dir, tiny_model_factory),
    )
