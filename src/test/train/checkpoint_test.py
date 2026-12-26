import os
import time
from typing import cast

import pytest
import torch
import torch.distributed as dist

from olmo_core.distributed.utils import barrier, get_fs_local_rank, get_rank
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


@pytest.mark.parametrize(
    "components", [("train",), ("model_and_optim",), ("train", "model_and_optim")]
)
def test_prepare_dir_recovers_incomplete_checkpoint(tmp_path, components):
    dir = tmp_path / Checkpointer.checkpoint_dirname(4)
    for component in components:
        component_dir = dir / component
        component_dir.mkdir(parents=True)
        (component_dir / "rank0.pt").write_bytes(b"partial")

    checkpointer = Checkpointer(work_dir=tmp_path / "work_dir")
    assert checkpointer._prepare_dir(dir) == normalize_path(dir)
    assert dir_is_empty(dir)


@pytest.mark.parametrize("unexpected_name", ["notes.txt", "unrelated"])
def test_prepare_dir_preserves_unrecognized_checkpoint_contents(tmp_path, unexpected_name):
    dir = tmp_path / Checkpointer.checkpoint_dirname(4)
    (dir / "train").mkdir(parents=True)
    (dir / "train" / "rank0.pt").write_bytes(b"partial")
    unexpected_path = dir / unexpected_name
    if unexpected_name == "unrelated":
        unexpected_path.mkdir()
    else:
        unexpected_path.write_bytes(b"keep")

    checkpointer = Checkpointer(work_dir=tmp_path / "work_dir")
    with pytest.raises(FileExistsError):
        checkpointer._prepare_dir(dir)
    assert unexpected_path.exists()


def test_prepare_dir_preserves_dangling_symlink(tmp_path):
    dir = tmp_path / Checkpointer.checkpoint_dirname(4)
    (dir / "train").mkdir(parents=True)
    (dir / "train" / "rank0.pt").write_bytes(b"partial")
    dangling_link = dir / "unrecognized-link"
    try:
        dangling_link.symlink_to(dir / "missing-target")
    except OSError as e:
        pytest.skip(f"filesystem does not support symlinks: {e}")

    checkpointer = Checkpointer(work_dir=tmp_path / "work_dir")
    with pytest.raises(FileExistsError):
        checkpointer._prepare_dir(dir)

    # A dangling symlink is not a known leftover, so nothing may be removed.
    assert (dir / "train" / "rank0.pt").exists()
    assert dangling_link.is_symlink()


def test_prepare_dir_clears_incomplete_checkpoint_after_all_rank_barrier(tmp_path, monkeypatch):
    from olmo_core.train import checkpoint as checkpoint_module

    dir = tmp_path / Checkpointer.checkpoint_dirname(4)
    (dir / "train").mkdir(parents=True)
    (dir / "train" / "rank0.pt").write_bytes(b"partial")

    events: list[str] = []
    real_clear_directory = checkpoint_module.clear_directory

    def recording_barrier():
        events.append("barrier")

    def recording_clear_directory(d, *args, **kwargs):
        events.append("clear")
        real_clear_directory(d, *args, **kwargs)

    monkeypatch.setattr(checkpoint_module, "barrier", recording_barrier)
    monkeypatch.setattr(checkpoint_module, "clear_directory", recording_clear_directory)

    checkpointer = Checkpointer(work_dir=tmp_path / "work_dir")
    checkpointer._prepare_dir(dir)

    # Every rank validates before rank 0 clears, so a barrier must come before the cleanup.
    # Without it a rank that already listed the directory can stat a path that rank 0 removed and
    # raise 'FileExistsError' while rank 0 waits at the next barrier.
    assert "clear" in events
    assert events.index("barrier") < events.index("clear")
    assert dir_is_empty(dir)


def run_prepare_dir_with_slow_rank_1(dir, work_dir):
    from olmo_core.train import checkpoint as checkpoint_module

    if not is_url(dir):
        os.environ["OLMO_SHARED_FS"] = "1"

    if get_fs_local_rank() == 1:
        # Make local rank 1 slow between enumerating the directory and inspecting its entries, so a
        # cleanup by local rank 0 lands inside that window if it isn't synchronized with rank 1.
        # NOTE: this patches the process-wide 'os' module, and both enumeration entry points are
        # slowed down so that the test also covers implementations that list via 'list_directory()'.
        real_listdir = os.listdir
        real_list_directory = checkpoint_module.list_directory

        def slow_listdir(path, *args, **kwargs):
            names = real_listdir(path, *args, **kwargs)
            time.sleep(1.0)
            return names

        def slow_list_directory(d, *args, **kwargs):
            paths = list(real_list_directory(d, *args, **kwargs))
            time.sleep(1.0)
            yield from paths

        os.listdir = slow_listdir
        checkpoint_module.list_directory = slow_list_directory
        try:
            normalized = Checkpointer(work_dir=work_dir)._prepare_dir(dir)
        finally:
            os.listdir = real_listdir
            checkpoint_module.list_directory = real_list_directory
    else:
        normalized = Checkpointer(work_dir=work_dir)._prepare_dir(dir)

    barrier()
    assert normalized == normalize_path(dir)
    assert dir_is_empty(dir)


def test_prepare_dir_recovers_while_local_rank_0_clears(tmp_path):
    dir = tmp_path / Checkpointer.checkpoint_dirname(4)
    (dir / "train").mkdir(parents=True)
    (dir / "train" / "rank0.pt").write_bytes(b"partial")

    run_distributed_test(
        run_prepare_dir_with_slow_rank_1,
        func_args=(dir, tmp_path / "work_dir"),
        start_method="spawn",
    )


def test_prepare_dir_preserves_complete_checkpoint(tmp_path):
    dir = tmp_path / Checkpointer.checkpoint_dirname(4)
    (dir / "train").mkdir(parents=True)
    (dir / "train" / "rank0.pt").write_bytes(b"train state")
    (dir / "model_and_optim").mkdir()
    (dir / "model_and_optim" / ".metadata").write_bytes(b"model metadata")
    (dir / Checkpointer.METADATA_FNAME).write_text("{}")

    checkpointer = Checkpointer(work_dir=tmp_path / "work_dir")
    with pytest.raises(FileExistsError):
        checkpointer._prepare_dir(dir)
    assert checkpointer.dir_is_checkpoint(dir)


def test_prepare_dir_overwrite_still_clears_unrecognized_contents(tmp_path):
    dir = tmp_path / Checkpointer.checkpoint_dirname(4)
    dir.mkdir()
    (dir / "notes.txt").write_bytes(b"old")

    checkpointer = Checkpointer(work_dir=tmp_path / "work_dir", save_overwrite=True)
    checkpointer._prepare_dir(dir)
    assert dir_is_empty(dir)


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
