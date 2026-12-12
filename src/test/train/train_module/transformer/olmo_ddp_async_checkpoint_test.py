"""Tests for asynchronous direct checkpointing on OLMoDDPTrainModule / OLMoDDPOptimizer."""

from __future__ import annotations

import os
import threading
from concurrent.futures import Future
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard

from olmo_core.distributed.checkpoint import RemoteFileSystemReader
from olmo_core.distributed.utils import get_rank
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.io import file_exists, normalize_path
from olmo_core.optim.moe_optimizer import OLMoDDPOptimizer
from olmo_core.testing import run_distributed_test
from olmo_core.train.checkpoint import Checkpointer
from olmo_core.train.train_module.transformer import ddp_train_module


def test_async_direct_save_isolates_live_mutations_before_background_write(tmp_path, monkeypatch):
    """
    Verify that ``save_state_dict_direct_async`` stages independent CPU copies synchronously so
    mutating live optimizer tensors and persistent buffers immediately after the call returns
    does NOT corrupt the checkpoint written by the background thread.
    """
    live_param = torch.arange(16, dtype=torch.float32)
    live_buf = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    expected_param = live_param.clone()
    expected_buf = live_buf.clone()

    optimizer = mock.Mock()
    optimizer.stage_state_dict_to_cpu.return_value = {
        "layer.0.weight.main": live_param.detach().to(device="cpu", copy=True),
        "_olmo_ddp_losses": [1.5, 1.4],
    }

    module = mock.Mock(
        spec=ddp_train_module.OLMoDDPTrainModule,
        device=torch.device("cpu"),
        _require_optimizer=lambda: optimizer,
        _persistent_model_buffer_state_dict=mock.Mock(
            return_value={"__olmo_ddp_buffer__.router.score_bias": live_buf}
        ),
    )

    gate = threading.Event()
    orig_save = ddp_train_module.dist_cp.state_dict_saver.save

    def gated_save(state_dict, **kwargs):
        assert gate.wait(timeout=10.0), "test gate timed out"
        return orig_save(state_dict, **kwargs)

    monkeypatch.setattr(ddp_train_module.dist_cp.state_dict_saver, "save", gated_save)

    save_dir = tmp_path / "ckpt_async"
    fut = ddp_train_module.OLMoDDPTrainModule.save_state_dict_direct_async(
        module, save_dir, compact_storage=True
    )

    # Mutate live tensors aggressively *before* the background thread even starts saving!
    live_param.fill_(-999.0)
    live_buf.fill_(-777.0)
    gate.set()

    fut.result(timeout=30.0)
    optimizer.load_state_dict.assert_not_called()

    # Load back using PyTorch DCP and verify pre-mutation values were persisted intact.
    restored = {
        "layer.0.weight.main": torch.zeros_like(expected_param),
        "__olmo_ddp_buffer__.router.score_bias": torch.zeros_like(expected_buf),
        "_olmo_ddp_losses": [],
    }
    ddp_train_module.dist_cp.state_dict_loader.load(
        restored,
        checkpoint_id=str(save_dir),
        storage_reader=RemoteFileSystemReader(save_dir),
    )
    torch.testing.assert_close(restored["layer.0.weight.main"], expected_param)
    torch.testing.assert_close(restored["__olmo_ddp_buffer__.router.score_bias"], expected_buf)
    assert restored["_olmo_ddp_losses"] == [1.5, 1.4]


def test_async_direct_save_propagates_background_exception(tmp_path, monkeypatch):
    optimizer = mock.Mock()
    optimizer.stage_state_dict_to_cpu.return_value = {"w.main": torch.ones(4)}
    module = mock.Mock(
        spec=ddp_train_module.OLMoDDPTrainModule,
        device=torch.device("cpu"),
        _require_optimizer=lambda: optimizer,
        _persistent_model_buffer_state_dict=mock.Mock(return_value={}),
    )
    monkeypatch.setattr(
        ddp_train_module.dist_cp.state_dict_saver,
        "save",
        mock.Mock(side_effect=RuntimeError("boom in background save")),
    )
    fut = ddp_train_module.OLMoDDPTrainModule.save_state_dict_direct_async(module, tmp_path / "c")
    with pytest.raises(RuntimeError, match="boom in background save"):
        fut.result(timeout=10.0)


def test_checkpointer_save_async_rejects_sync_only_direct_module(tmp_path):
    class _SyncOnlyDirectModule:
        def save_state_dict_direct(self, *args, **kwargs):
            del args, kwargs

    cp = Checkpointer(work_dir=tmp_path / "work")
    with pytest.raises(OLMoConfigurationError, match="does not support async checkpointing"):
        cp.save_async(tmp_path / "ckpt", _SyncOnlyDirectModule(), {"step": 1})  # type: ignore[arg-type]


def test_checkpointer_save_async_metadata_ready_before_future_resolves(tmp_path):
    """Metadata `.metadata.json` must already exist the instant `future.result()` returns."""

    class _DirectAsyncModule:
        def save_state_dict_direct(self, *args, **kwargs):
            del args, kwargs

        def save_state_dict_direct_async(self, dir, **kwargs):
            del kwargs
            Path(dir).mkdir(parents=True, exist_ok=True)
            (Path(dir) / ".metadata").write_bytes(b"stub")
            f: Future[None] = Future()
            f.set_result(None)
            return f

    cp = Checkpointer(work_dir=tmp_path / "work")
    ckpt_dir = tmp_path / "step10"
    fut = cp.save_async(ckpt_dir, _DirectAsyncModule(), {"step": 10})  # type: ignore[arg-type]
    fut.result(timeout=10.0)
    # No sleep needed: metadata must already be written before fut.result() returns!
    assert file_exists(f"{ckpt_dir}/{Checkpointer.METADATA_FNAME}")
    assert cp.dir_is_checkpoint(ckpt_dir)


def test_trainer_save_checkpoint_async_future_waits_for_callbacks_and_metrics(tmp_path):
    """
    `Trainer.save_checkpoint_async` must not resolve its returned Future until both
    `record_metric("checkpoint/save_async_duration_s", ...)` and `post_checkpoint_saved` have
    finished, preventing cross-rank teardown races in `_shutdown() -> _log_metrics()`.
    """
    from olmo_core.train.trainer import Trainer

    events: list[str] = []
    inner_fut: Future[None] = Future()
    callback_started = threading.Event()
    allow_callback_finish = threading.Event()

    class _SlowCallback:
        def post_checkpoint_saved(self, path: str) -> None:
            events.append(f"post_checkpoint_saved:{path}")
            callback_started.set()
            assert allow_callback_finish.wait(timeout=5.0)
            events.append("post_checkpoint_saved_done")

    trainer = mock.Mock(spec=Trainer)
    trainer.global_step = 40
    trainer.save_folder = str(tmp_path / "ckpts")
    trainer.train_module = mock.Mock()
    trainer.state_dict.return_value = {"global_step": 40}
    trainer.checkpointer = mock.Mock()
    trainer.checkpointer.checkpoint_dirname.return_value = "step40"
    trainer.checkpointer.save_async.return_value = inner_fut
    trainer._iter_callbacks.return_value = [_SlowCallback()]
    trainer.record_metric.side_effect = lambda name, *a, **kw: events.append(f"record_metric:{name}")

    path, outer_fut = Trainer.save_checkpoint_async(trainer)
    assert str(path) == f"{tmp_path / 'ckpts'}/step40"
    assert not outer_fut.done()

    # Complete inner_fut on a worker thread just like DCP's ThreadPoolExecutor does.
    worker = threading.Thread(target=inner_fut.set_result, args=(None,))
    worker.start()

    assert callback_started.wait(timeout=5.0)
    # Even though inner_fut is done, outer_fut MUST still be pending while callbacks run!
    assert not outer_fut.done()

    allow_callback_finish.set()
    outer_fut.result(timeout=5.0)
    worker.join(timeout=5.0)

    assert events == [
        "record_metric:checkpoint/save_async_duration_s",
        f"post_checkpoint_saved:{path}",
        "post_checkpoint_saved_done",
    ]


def _run_2rank_ep_dp_stage_preserves_live_state():
    """Verify `OLMoDDPOptimizer.stage_state_dict_to_cpu` handles `ep_dp` without dropping live state."""
    world_size = dist.get_world_size()
    rank = get_rank()

    # 2D mesh: ep_dp=1, ep_mp=world_size (2) — mirrors Holmes 1-node EP8 / 2-node EP8+PP2.
    moe_mesh = init_device_mesh("cpu", (1, world_size), mesh_dim_names=("ep_dp", "ep_mp"))
    ep_dp_mesh = moe_mesh["ep_dp"]
    ep_mp_mesh = moe_mesh["ep_mp"]

    # Deliberately create a non-contiguous live tensor (strided view) to exercise the exact case
    # where sync `OLMoDDPOptimizer.state_dict()` previously dropped live state!
    backing = torch.arange(32, dtype=torch.float32).reshape(4, 8) + rank * 100.0
    non_contig_local = backing.t()  # shape (8, 4), non-contiguous
    assert not non_contig_local.is_contiguous()
    expected_flat = non_contig_local.reshape(-1).clone()

    live_dt = DTensor.from_local(non_contig_local, ep_dp_mesh, [Shard(0)], run_check=False)
    step_dt = DTensor.from_local(
        torch.tensor(40.0, dtype=torch.float32), ep_dp_mesh, [Replicate()], run_check=False
    )

    opt = object.__new__(OLMoDDPOptimizer)
    opt.moe_mesh = moe_mesh
    opt.ep_dp_mesh = ep_dp_mesh
    opt.ep_mp_mesh = ep_mp_mesh
    opt._ep_checkpoint_mesh_cache = None
    p = torch.nn.Parameter(torch.zeros(8, 4))
    opt.param_groups = [{"pg": "ep_dp", "named_params": {"block.0.experts.w1": p}}]
    opt._state_suffixes_for_param = lambda _name: ("main", "step")  # type: ignore[method-assign]
    opt.states = {
        "block.0.experts.w1.main": live_dt,
        "block.0.experts.w1.step": step_dt,
    }
    opt._losses = [torch.tensor(3.0)]
    opt._grad_norms = [torch.tensor(0.5)]

    staged = opt.stage_state_dict_to_cpu()

    # Live state MUST remain intact (not replaced with an empty 0-element shard).
    assert opt.states["block.0.experts.w1.main"].to_local().numel() == 32
    assert opt.states["block.0.experts.w1.main"] is live_dt

    # Staged checkpoint tensor must have checkpoint mesh ("ep_mp", "ep_dp") and matching values.
    staged_main = staged["block.0.experts.w1.main"]
    assert isinstance(staged_main, DTensor)
    assert staged_main.device_mesh.mesh_dim_names == ("ep_mp", "ep_dp")
    assert staged_main.shape == (32 * world_size,)
    torch.testing.assert_close(staged_main.to_local(), expected_flat)

    # Mutating live storage must NOT affect the staged copy.
    backing.fill_(-555.0)
    torch.testing.assert_close(staged_main.to_local(), expected_flat)
    assert staged[OLMoDDPOptimizer.LOSSES_STATE_DICT_KEY] == [3.0]
    assert staged[OLMoDDPOptimizer.GRAD_NORMS_STATE_DICT_KEY] == [0.5]


def test_2rank_ep_dp_stage_state_dict_to_cpu_preserves_live_state():
    run_distributed_test(
        _run_2rank_ep_dp_stage_preserves_live_state,
        world_size=2,
        backend="gloo",
        start_method="spawn",
    )


def _run_2rank_dtensor_direct_async_roundtrip(base_dir: str, work_dir: str):
    os.environ["OLMO_SHARED_FS"] = "1"
    ckpt_pg = dist.new_group()
    rank = get_rank()
    world_size = dist.get_world_size()

    mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("dp",))
    live_main = torch.arange(8, dtype=torch.float32) + rank * 100.0
    live_exp_avg = torch.full((8,), float(rank + 1) * 0.5, dtype=torch.float32)
    live_step = torch.tensor(40.0, dtype=torch.float32)
    live_bias = torch.arange(4, dtype=torch.float32) + 1.0

    # Exercise OLMoDDPOptimizer.stage_state_dict_to_cpu directly on a lightweight stand-in
    # covering both 1D `dp` and 2D `ep_dp` (`("ep_mp", "ep_dp")`) checkpoint DTensors with
    # `constant_memory_planning=True` (the default for async direct saves).
    moe_mesh = init_device_mesh("cpu", (1, world_size), mesh_dim_names=("ep_dp", "ep_mp"))
    ep_dp_mesh = moe_mesh["ep_dp"]
    ep_mp_mesh = moe_mesh["ep_mp"]
    live_expert = torch.arange(12, dtype=torch.float32) + rank * 200.0

    fake_opt = object.__new__(OLMoDDPOptimizer)
    fake_opt.moe_mesh = moe_mesh
    fake_opt.ep_dp_mesh = ep_dp_mesh
    fake_opt.ep_mp_mesh = ep_mp_mesh
    fake_opt._ep_checkpoint_mesh_cache = None
    p = torch.nn.Parameter(torch.zeros(8))
    p_exp = torch.nn.Parameter(torch.zeros(12))
    fake_opt.param_groups = [
        {"pg": "dp", "named_params": {"block.0.w": p}},
        {"pg": "ep_dp", "named_params": {"block.0.experts.w1": p_exp}},
    ]
    fake_opt._state_suffixes_for_param = (  # type: ignore[method-assign]
        lambda name: ("main", "exp_avg", "step") if name == "block.0.w" else ("main", "step")
    )
    fake_opt.states = {
        "block.0.w.main": DTensor.from_local(live_main, mesh, [Shard(0)], run_check=False),
        "block.0.w.exp_avg": DTensor.from_local(live_exp_avg, mesh, [Shard(0)], run_check=False),
        "block.0.w.step": DTensor.from_local(live_step, mesh, [Replicate()], run_check=False),
        "block.0.experts.w1.main": DTensor.from_local(
            live_expert, ep_dp_mesh, [Shard(0)], run_check=False
        ),
        "block.0.experts.w1.step": DTensor.from_local(
            live_step.clone(), ep_dp_mesh, [Replicate()], run_check=False
        ),
    }
    fake_opt._losses = [torch.tensor(2.25)]
    fake_opt._grad_norms = [torch.tensor(0.75)]

    expected_main = live_main.clone()
    expected_exp_avg = live_exp_avg.clone()
    expected_expert = live_expert.clone()
    expected_bias = live_bias.clone()

    class _MinimalDirectModule:
        device = torch.device("cpu")

        def _require_optimizer(self):
            return fake_opt

        def _persistent_model_buffer_state_dict(self):
            return {"__olmo_ddp_buffer__.router.score_bias": live_bias}

        def save_state_dict_direct(self, *args, **kwargs):
            return ddp_train_module.OLMoDDPTrainModule.save_state_dict_direct(
                self, *args, **kwargs  # type: ignore[arg-type]
            )

        def save_state_dict_direct_async(self, *args, **kwargs):
            return ddp_train_module.OLMoDDPTrainModule.save_state_dict_direct_async(
                self, *args, **kwargs  # type: ignore[arg-type]
            )

    cp = Checkpointer(work_dir=Path(work_dir), process_group=ckpt_pg)
    ckpt_dir = f"{normalize_path(base_dir)}/step40"
    fut = cp.save_async(ckpt_dir, _MinimalDirectModule(), {"rank": rank, "step": 40})  # type: ignore[arg-type]

    # Immediately overwrite live tensors as if step 41 ran while step 40 is flushing in background.
    live_main.fill_(-123.0)
    live_exp_avg.fill_(-456.0)
    live_expert.fill_(-321.0)
    live_bias.fill_(-789.0)

    fut.result(timeout=60.0)
    dist.barrier(group=ckpt_pg)

    assert file_exists(f"{ckpt_dir}/train/rank{rank}.pt")
    assert cp.dir_is_checkpoint(ckpt_dir)

    # Verify restored shards match pre-mutation values bit-for-bit on both ranks.
    out_main = DTensor.from_local(torch.zeros(8), mesh, [Shard(0)], run_check=False)
    out_exp = DTensor.from_local(torch.zeros(8), mesh, [Shard(0)], run_check=False)
    out_expert = DTensor.from_local(
        torch.zeros(12),
        fake_opt._ep_checkpoint_mesh(),
        [Shard(0), Shard(0)],
        shape=(12 * world_size,),
        stride=(1,),
        run_check=False,
    )
    out_bias = torch.zeros(4)
    restored = {
        "block.0.w.main": out_main,
        "block.0.w.exp_avg": out_exp,
        "block.0.experts.w1.main": out_expert,
        "__olmo_ddp_buffer__.router.score_bias": out_bias,
        OLMoDDPOptimizer.LOSSES_STATE_DICT_KEY: [],
        OLMoDDPOptimizer.GRAD_NORMS_STATE_DICT_KEY: [],
    }
    ddp_train_module.dist_cp.state_dict_loader.load(
        restored,
        checkpoint_id=f"{ckpt_dir}/model_and_optim",
        storage_reader=RemoteFileSystemReader(f"{ckpt_dir}/model_and_optim"),
        process_group=ckpt_pg,
    )
    torch.testing.assert_close(out_main.to_local(), expected_main)
    torch.testing.assert_close(out_exp.to_local(), expected_exp_avg)
    torch.testing.assert_close(out_expert.to_local(), expected_expert)
    torch.testing.assert_close(out_bias, expected_bias)
    assert restored[OLMoDDPOptimizer.LOSSES_STATE_DICT_KEY] == [2.25]
    assert restored[OLMoDDPOptimizer.GRAD_NORMS_STATE_DICT_KEY] == [0.75]


def test_2rank_distributed_direct_async_checkpoint_roundtrip(tmp_path):
    run_distributed_test(
        _run_2rank_dtensor_direct_async_roundtrip,
        world_size=2,
        backend="gloo",
        start_method="spawn",
        func_args=(str(tmp_path / "ckpts"), str(tmp_path / "work")),
    )
