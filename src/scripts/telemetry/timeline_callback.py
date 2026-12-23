"""
Reusable Schema 5 in-training telemetry callback and Beaker launch helper for OLMo-core.

Works with :class:`~olmo_core.train.train_module.TransformerTrainModule`,
:class:`~olmo_core.train.train_module.TransformerPipelineTrainModule`, and
:class:`~olmo_core.train.train_module.OLMoDDPTrainModule` without modifying core training code,
adding extra CUDA synchronizations during training steps, or introducing ``torch.compile`` graph
breaks.

Two telemetry tiers are controlled by environment variables:

* ``POWER_TELEMETRY_MODE``: ``"off"`` | ``"tier1"`` | ``"full"`` (default ``"full"``).
  - ``"off"``: no sidecar, no in-training wrappers (for clean 1:1 throughput controls).
  - ``"tier1"``: 50 Hz sidecar + Tier 1 phase markers (steps, microbatches, LM head fwd/bwd,
    optimizer sub-phases, pipeline chunks/P2P waits, checkpoint sub-phases, evals, GC, metrics).
  - ``"full"``: Tier 1 + Tier 2 PyTorch NCCL Flight Recorder collectives table
    (``collectives/rank<R>-NNNNN.parquet`` with ``TORCH_NCCL_ENABLE_TIMING=1``).
* ``POWER_TELEMETRY_DIR``: root telemetry directory; each node writes under ``<dir>/<node>/``.
* ``POWER_TELEMETRY_SIDECAR`` / ``POWER_POC_SIDECAR``: ``"0"`` disables waiting for the sidecar.
* ``POWER_TELEMETRY_FR_INTERVAL``: steps between Flight Recorder drains (default ``10``).
* ``POWER_TELEMETRY_FR_RANKS``: ``"all"`` (default), ``"local0"``, or ``"0"``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import pickle
import queue
import shutil
import socket
import statistics
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any, ClassVar, Optional

import torch
import torch.distributed as dist

from olmo_core.distributed.utils import get_local_rank, get_rank, get_world_size, is_distributed
from olmo_core.launch.beaker import BeakerEnvVar, BeakerLaunchConfig
from olmo_core.train.callbacks import (
    Callback,
    CheckpointerCallback,
    EvaluatorCallback,
    GarbageCollectorCallback,
)

log = logging.getLogger(__name__)

TELEMETRY_DIR_ENV = "POWER_TELEMETRY_DIR"
TELEMETRY_MODE_ENV = "POWER_TELEMETRY_MODE"
SIDECAR_ENV = "POWER_POC_SIDECAR"
SAMPLER_EXTRA_ARGS_ENV = "POWER_SAMPLER_EXTRA_ARGS"
FR_INTERVAL_ENV = "POWER_TELEMETRY_FR_INTERVAL"
FR_RANKS_ENV = "POWER_TELEMETRY_FR_RANKS"
FR_BUFFER_SIZE_ENV = "POWER_TELEMETRY_FR_BUFFER_SIZE"
FAULT_STEP_ENV = "POWER_TELEMETRY_FAULT_STEP"
FAULT_RANK_ENV = "POWER_TELEMETRY_FAULT_RANK"
CLEANUP_CKPTS_ENV = "POWER_TELEMETRY_CLEANUP_CKPTS"
EXCLUDE_BROKEN_BMC_ENV = "POWER_TELEMETRY_EXCLUDE_BROKEN_BMC"

SCHEMA_VERSION = 7

# Holmes nodes observed with frozen/unresponsive BMC DCMI power telemetry.
HOLMES_BROKEN_BMC_HOSTS: tuple[str, ...] = (
    "holmes-cs-aus-506.reviz.ai2.in",
    "holmes-cs-aus-526.reviz.ai2.in",
    "holmes-cs-aus-533.reviz.ai2.in",
    "holmes-cs-aus-548.reviz.ai2.in",
)


def resolve_healthy_holmes_hostnames(
    exclude: tuple[str, ...] = HOLMES_BROKEN_BMC_HOSTS,
) -> Optional[list[str]]:
    """Query Beaker for uncordoned Holmes hosts excluding known broken-BMC nodes."""
    try:
        out = subprocess.check_output(
            ["beaker", "cluster", "nodes", "ai2/holmes", "--format", "json"],
            text=True,
            timeout=15,
        )
        nodes = json.loads(out)
        bad = set(exclude)
        healthy = [
            n["hostname"]
            for n in nodes
            if isinstance(n, dict)
            and n.get("hostname")
            and not n.get("cordoned")
            and n["hostname"] not in bad
        ]
        return healthy if healthy else None
    except Exception as e:  # noqa: BLE001
        log.warning("Could not query healthy Holmes hostnames via beaker CLI: %r", e)
        return None


def _git_sha_best_effort() -> Optional[str]:
    for k in ("GANTRY_GIT_COMMIT", "BEAKER_GIT_COMMIT", "GIT_COMMIT"):
        v = os.environ.get(k)
        if v:
            return v.strip()
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parent),
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()
    except Exception:  # noqa: BLE001
        return None

_DTYPE_BYTES = {
    "Bool": 1,
    "Byte": 1,
    "Char": 1,
    "Int8": 1,
    "UInt8": 1,
    "Float8_e4m3fn": 1,
    "Float8_e5m2": 1,
    "Half": 2,
    "BFloat16": 2,
    "Short": 2,
    "Int16": 2,
    "Float": 4,
    "Float32": 4,
    "Int": 4,
    "Int32": 4,
    "Double": 8,
    "Float64": 8,
    "Long": 8,
    "Int64": 8,
    "ComplexFloat": 8,
    "ComplexDouble": 16,
}


def node_name() -> str:
    """The physical node's name (the container hostname is a random ID on Beaker)."""
    return os.environ.get("BEAKER_NODE_HOSTNAME") or socket.gethostname()


def telemetry_mode() -> str:
    mode = os.environ.get(TELEMETRY_MODE_ENV, "full").strip().lower()
    if mode in {"0", "off", "none", "disabled", "false"}:
        return "off"
    if mode in {"tier1", "markers", "no_fr"}:
        return "tier1"
    return "full"


def _sidecar_enabled() -> bool:
    if telemetry_mode() == "off":
        return False
    return os.environ.get(SIDECAR_ENV, "1") != "0"


def _dtype_nbytes(dtype_str: Any) -> int:
    s = str(dtype_str)
    for key, sz in _DTYPE_BYTES.items():
        if key in s:
            return sz
    return 0


def _tensor_list_bytes(sizes: Any, dtypes: Any) -> tuple[int, str]:
    if not sizes:
        return 0, ""
    if not isinstance(sizes, (list, tuple)):
        return 0, ""
    if isinstance(dtypes, (list, tuple)):
        dtype_list = list(dtypes)
    elif dtypes is not None:
        dtype_list = [dtypes] * len(sizes)
    else:
        dtype_list = [""] * len(sizes)
    total = 0
    first_dtype = str(dtype_list[0]) if dtype_list else ""
    for i, shape in enumerate(sizes):
        if isinstance(shape, (list, tuple)):
            numel = 1
            for dim in shape:
                try:
                    numel *= int(dim)
                except (TypeError, ValueError):
                    numel = 0
                    break
        else:
            try:
                numel = int(shape)
            except (TypeError, ValueError):
                numel = 0
        dt = dtype_list[i] if i < len(dtype_list) else first_dtype
        total += numel * _dtype_nbytes(dt)
    return total, first_dtype


def _dump_nccl_trace_raw() -> tuple[str, Any]:
    """
    Call PyTorch's C++ NCCL Flight Recorder dump API.

    Returns ``(fmt, payload)`` where ``fmt`` is ``"json"`` or ``"pickle"``, or ``("none", None)``
    if the API is unavailable or disabled.
    """
    c10d = getattr(torch._C, "_distributed_c10d", None)
    if c10d is None:
        return "none", None
    dump_json = getattr(c10d, "_dump_nccl_trace_json", None)
    if callable(dump_json):
        try:
            return "json", dump_json(includeCollectives=True, onlyActive=False)
        except TypeError:
            try:
                return "json", dump_json(True, False)
            except Exception as e:  # noqa: BLE001
                log.warning("Flight recorder _dump_nccl_trace_json failed: %r", e)
        except Exception as e:  # noqa: BLE001
            log.warning("Flight recorder _dump_nccl_trace_json failed: %r", e)
    dump_bin = getattr(c10d, "_dump_nccl_trace", None)
    if callable(dump_bin):
        for kwargs in (
            dict(includeCollectives=True, includeStackTraces=False, onlyActive=False),
            dict(includeCollectives=True, onlyActive=False),
            {},
        ):
            try:
                raw = dump_bin(**kwargs)
                return ("json" if isinstance(raw, str) else "pickle"), raw
            except TypeError:
                continue
            except Exception as e:  # noqa: BLE001
                log.warning("Flight recorder _dump_nccl_trace failed: %r", e)
                return "none", None
    return "none", None


class _FlightRecorderWriter:
    """
    Background worker that parses periodic NCCL Flight Recorder dumps, deduplicates completed
    collectives by ``record_id``, aligns timestamps to ``CLOCK_MONOTONIC``, and writes compressed
    Parquet chunks off the training thread.
    """

    def __init__(self, out_dir: Path, rank: int, flush_rows: int = 20_000):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.rank = rank
        self.flush_rows = flush_rows
        self._queue: queue.Queue = queue.Queue()
        self._emitted_ids: set[int] = set()
        self._emitted_order: deque[int] = deque()
        self._max_seen_ids = 200_000
        self._cols: dict[str, list] = {}
        self._n_rows = 0
        self._chunk = 0
        self._logged_schema = False
        self.total_emitted = 0
        self.max_batch_entries = 0
        self.drain_errors = 0
        self._thread = threading.Thread(
            target=self._run, name=f"fr-writer-r{rank}", daemon=True
        )
        self._thread.start()

    def submit(
        self,
        fmt: str,
        payload: Any,
        *,
        step: int,
        drain_mono_ns: int,
        drain_wall_ns: int,
        final: bool = False,
    ):
        self._queue.put((fmt, payload, step, drain_mono_ns, drain_wall_ns, final))

    def close(self, timeout: float = 60.0):
        self._queue.put(None)
        self._thread.join(timeout=timeout)

    def _run(self):
        while (item := self._queue.get()) is not None:
            fmt, payload, step, drain_mono_ns, drain_wall_ns, final = item
            try:
                self._process(fmt, payload, step, drain_mono_ns, drain_wall_ns, final)
            except Exception as e:  # noqa: BLE001
                self.drain_errors += 1
                if self.drain_errors <= 5:
                    log.warning("FlightRecorderWriter rank %d error: %r", self.rank, e)
        self._flush()

    def _mark_emitted(self, rid: int):
        self._emitted_ids.add(rid)
        self._emitted_order.append(rid)
        while len(self._emitted_order) > self._max_seen_ids:
            old = self._emitted_order.popleft()
            self._emitted_ids.discard(old)

    def _add_row(self, row: dict[str, Any]):
        if not self._cols:
            self._cols = {k: [] for k in row}
        for k, col in self._cols.items():
            col.append(row.get(k))
        self._n_rows += 1
        self.total_emitted += 1
        if self._n_rows >= self.flush_rows:
            self._flush()

    def _flush(self):
        if self._n_rows == 0:
            return
        path = self.out_dir / f"rank{self.rank}-{self._chunk:05d}.parquet"
        tmp = path.with_suffix(".tmp")
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            pq.write_table(pa.table(self._cols), tmp, compression="zstd")
        except ImportError:
            path = path.with_suffix(".jsonl")
            tmp = path.with_suffix(".tmp")
            with open(tmp, "w") as f:
                for i in range(self._n_rows):
                    f.write(json.dumps({k: v[i] for k, v in self._cols.items()}) + "\n")
        os.replace(tmp, path)
        self._chunk += 1
        self._cols = {}
        self._n_rows = 0

    def _process(
        self,
        fmt: str,
        payload: Any,
        step: int,
        drain_mono_ns: int,
        drain_wall_ns: int,
        final: bool,
    ):
        if payload is None:
            return
        if fmt == "json":
            if not payload:
                return
            data = json.loads(payload)
        elif fmt == "pickle":
            if not payload:
                return
            data = pickle.loads(payload)
        else:
            return
        if not isinstance(data, dict):
            return
        entries = data.get("entries")
        if not isinstance(entries, list):
            return
        self.max_batch_entries = max(self.max_batch_entries, len(entries))
        if not self._logged_schema and entries:
            self._logged_schema = True
            if self.rank == 0:
                log.info(
                    "Flight recorder schema: top_keys=%s entry_keys=%s sample_n=%d",
                    sorted(data.keys()),
                    sorted(entries[0].keys()) if isinstance(entries[0], dict) else type(entries[0]),
                    len(entries),
                )

        # Resolve PG metadata if present at top level.
        pg_config = data.get("pg_config") or {}
        wall_to_mono_ns = drain_wall_ns - drain_mono_ns

        for entry in entries:
            if not isinstance(entry, dict):
                continue
            rid = entry.get("record_id")
            if rid is None:
                continue
            rid = int(rid)
            if rid in self._emitted_ids:
                continue
            state = str(entry.get("state", ""))
            # Defer still-running collectives to the next drain so we capture duration_ms.
            if not final and state not in ("completed", "retired"):
                continue

            pg_raw = entry.get("process_group")
            if isinstance(pg_raw, (list, tuple)) and len(pg_raw) >= 2:
                pg_name, pg_desc = str(pg_raw[0]), str(pg_raw[1])
            elif isinstance(pg_raw, (list, tuple)) and len(pg_raw) == 1:
                pg_name, pg_desc = str(pg_raw[0]), ""
            else:
                pg_name = str(pg_raw) if pg_raw is not None else ""
                pg_desc = ""
            pg_id = str(entry.get("pg_id", pg_name))
            if not pg_desc and pg_name in pg_config and isinstance(pg_config[pg_name], dict):
                pg_desc = str(pg_config[pg_name].get("desc", ""))

            created_wall = entry.get("time_created_ns")
            created_wall_i = int(created_wall) if created_wall is not None else None
            created_mono_i = (
                created_wall_i - wall_to_mono_ns if created_wall_i is not None else None
            )
            started_wall = entry.get("time_discovered_started_ns")
            completed_wall = entry.get("time_discovered_completed_ns")
            dur = entry.get("duration_ms")
            in_bytes, in_dtype = _tensor_list_bytes(
                entry.get("input_sizes"), entry.get("input_dtypes")
            )
            out_bytes, _ = _tensor_list_bytes(
                entry.get("output_sizes"), entry.get("output_dtypes")
            )

            self._add_row(
                {
                    "rank": self.rank,
                    "record_id": rid,
                    "drain_step": step,
                    "pg_id": pg_id,
                    "pg_name": pg_name,
                    "pg_desc": pg_desc,
                    "op": str(entry.get("profiling_name", "")),
                    "state": state,
                    "time_created_wall_ns": created_wall_i,
                    "time_created_mono_ns": created_mono_i,
                    "time_discovered_started_wall_ns": (
                        int(started_wall) if started_wall is not None else None
                    ),
                    "time_discovered_completed_wall_ns": (
                        int(completed_wall) if completed_wall is not None else None
                    ),
                    "duration_ms": float(dur) if dur is not None else None,
                    "input_bytes": in_bytes,
                    "output_bytes": out_bytes,
                    "input_dtype": in_dtype,
                    "is_p2p": bool(entry.get("is_p2p", False)),
                    "collective_seq_id": (
                        int(entry["collective_seq_id"])
                        if entry.get("collective_seq_id") is not None
                        else None
                    ),
                    "p2p_op_id": (
                        int(entry["p2p_seq_id"])
                        if entry.get("p2p_seq_id") is not None
                        else (
                            int(entry["p2p_op_id"])
                            if entry.get("p2p_op_id") is not None
                            else None
                        )
                    ),
                }
            )
            self._mark_emitted(rid)
        if final:
            self._flush()


def _unwrap_model(m: Any) -> Any:
    """Peel DDP / MultiGroupDDP ``.module`` wrappers to access the underlying Transformer."""
    seen = set()
    cur = m
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        inner = getattr(cur, "module", None)
        if inner is not None and isinstance(inner, torch.nn.Module):
            cur = inner
        else:
            break
    return cur


def _model_parts_list(tm: Any) -> list[Any]:
    parts = getattr(tm, "model_parts", None)
    if parts is not None:
        return list(parts)
    m = getattr(tm, "model", None)
    return [m] if m is not None else []


def _collect_run_metadata(trainer: Any, extra_meta: dict[str, Any]) -> dict[str, Any]:
    tm = getattr(trainer, "train_module", None)
    parts = _model_parts_list(tm) if tm is not None else []
    unwrapped = [_unwrap_model(p) for p in parts]
    first_m = unwrapped[0] if unwrapped else None

    dp_cfg = getattr(tm, "dp_config", None) or getattr(tm, "_dp_config", None)
    ep_cfg = getattr(tm, "_ep_config", None)
    pp_cfg = getattr(tm, "_pp_config", None)
    cp_cfg = getattr(tm, "_cp_config", None)
    tp_cfg = getattr(tm, "_tp_config", None)

    # Loss implementation & attention backend inspection.
    loss_impl = None
    attn_backend = None
    ep_path = None
    num_experts = None
    top_k = None
    n_layers = None
    d_model = None
    vocab_size = None
    tie_word_embeddings = None
    n_heads = None
    n_kv_heads = None
    head_dim = None
    intermediate_size = None
    compile_enabled = None
    for m in unwrapped:
        if m is None:
            continue
        if d_model is None:
            d_model = getattr(m, "d_model", None)
        if n_layers is None:
            n_layers = getattr(m, "n_layers", None)
        if vocab_size is None:
            vocab_size = getattr(m, "vocab_size", None)
        if tie_word_embeddings is None:
            tie_word_embeddings = getattr(m, "tie_word_embeddings", None)
        if compile_enabled is None:
            compile_enabled = getattr(m, "compile_enabled", None)
        lm_head = getattr(m, "lm_head", None)
        if lm_head is not None and loss_impl is None:
            li = getattr(lm_head, "loss_implementation", None)
            loss_impl = str(getattr(li, "value", li)) if li is not None else None
        blocks = getattr(m, "blocks", None)
        if blocks is not None:
            for blk in blocks.values():
                if ep_path is None and hasattr(blk, "ep") and blk.ep is not None:
                    p = getattr(blk.ep, "path", None)
                    ep_path = str(getattr(p, "value", p)) if p is not None else None
                router = getattr(blk, "routed_experts_router", None) or getattr(
                    getattr(blk, "feed_forward_moe", None), "router", None
                )
                if router is not None:
                    if num_experts is None:
                        num_experts = getattr(router, "num_experts", None)
                    if top_k is None:
                        top_k = getattr(router, "top_k", None)
                ff = getattr(blk, "feed_forward", None)
                if ff is not None and intermediate_size is None:
                    w1 = getattr(ff, "w1", None)
                    if w1 is not None and hasattr(w1, "weight"):
                        intermediate_size = int(w1.weight.shape[0])
                attn = getattr(blk, "attention", None)
                if attn is not None:
                    if attn_backend is None:
                        be = getattr(attn, "backend", None)
                        if be is not None:
                            attn_backend = type(be).__name__
                    if n_heads is None and hasattr(attn, "n_heads") and hasattr(attn, "n_kv_heads"):
                        n_heads = getattr(attn, "n_heads", None)
                        n_kv_heads = getattr(attn, "n_kv_heads", None)
                        head_dim = getattr(attn, "head_dim", None)
                if attn_backend is not None and n_heads is not None and (ep_path is not None or num_experts is None):
                    break

    ckpt_cb = None
    for cb in getattr(trainer, "callbacks", {}).values():
        if isinstance(cb, CheckpointerCallback):
            ckpt_cb = cb
            break

    dp_ws = get_world_size(getattr(trainer, "dp_process_group", None)) if is_distributed() else 1
    gpu_props = (
        torch.cuda.get_device_properties(torch.cuda.current_device())
        if torch.cuda.is_available()
        else None
    )
    nccl_ver = None
    if torch.cuda.is_available() and hasattr(torch.cuda, "nccl"):
        try:
            nccl_ver = ".".join(str(x) for x in torch.cuda.nccl.version())
        except Exception:  # noqa: BLE001
            nccl_ver = None

    dp_type = None
    dp_shard_degree = None
    dp_num_replicas = None
    if dp_cfg is not None:
        dp_name = getattr(dp_cfg, "name", None)
        dp_type = str(getattr(dp_name, "value", dp_name)) if dp_name is not None else None
        dp_shard_degree = getattr(dp_cfg, "shard_degree", None)
        dp_num_replicas = getattr(dp_cfg, "num_replicas", None)

    pp_schedule = None
    if pp_cfg is not None:
        sched = getattr(pp_cfg, "schedule", None)
        pp_schedule = str(getattr(sched, "value", sched)) if sched is not None else None

    optim = getattr(tm, "optim", None)
    if optim is None and getattr(tm, "optimizers", None):
        optim = tm.optimizers[0]

    meta = {
        "schema_version": SCHEMA_VERSION,
        "telemetry_mode": telemetry_mode(),
        "rank": get_rank(),
        "local_rank": get_local_rank(),
        "world_size": get_world_size() if is_distributed() else 1,
        "dp_world_size": dp_ws,
        "node": node_name(),
        "replica_rank": os.environ.get("BEAKER_REPLICA_RANK"),
        "container_hostname": socket.gethostname(),
        "gpu_name": gpu_props.name if gpu_props is not None else None,
        "gpu_uuid": str(gpu_props.uuid) if gpu_props is not None else None,
        "gpu_total_mem_bytes": gpu_props.total_memory if gpu_props is not None else None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "nccl_version": nccl_ver,
        "train_module_class": type(tm).__name__ if tm is not None else None,
        "model_class": type(first_m).__name__ if first_m is not None else None,
        "optim_class": type(optim).__name__ if optim is not None else None,
        "data_loader_class": type(getattr(trainer, "data_loader", None)).__name__,
        "global_batch_tokens": getattr(trainer, "global_batch_size", None),
        "rank_microbatch_tokens": getattr(tm, "rank_microbatch_size", None),
        "max_sequence_length": getattr(tm, "max_sequence_length", None),
        "max_steps": getattr(trainer, "max_steps", None),
        "save_async": getattr(ckpt_cb, "save_async", None),
        "save_interval": getattr(ckpt_cb, "save_interval", None),
        "dp_type": dp_type,
        "dp_shard_degree": dp_shard_degree,
        "dp_num_replicas": dp_num_replicas,
        "ep_degree": getattr(ep_cfg, "degree", 1) if ep_cfg is not None else 1,
        "pp_degree": getattr(pp_cfg, "degree", 1) if pp_cfg is not None else 1,
        "cp_degree": getattr(cp_cfg, "degree", 1) if cp_cfg is not None else 1,
        "tp_degree": getattr(tp_cfg, "degree", 1) if tp_cfg is not None else 1,
        "pp_schedule": pp_schedule,
        "ep_path": ep_path,
        "compile_model": compile_enabled,
        "loss_implementation": loss_impl,
        "attn_backend": attn_backend,
        "d_model": d_model,
        "n_layers": n_layers,
        "vocab_size": vocab_size,
        "tie_word_embeddings": tie_word_embeddings,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "intermediate_size": intermediate_size,
        "num_experts": num_experts,
        "top_k": top_k,
        "git_sha": _git_sha_best_effort(),
        "beaker_experiment_id": os.environ.get("BEAKER_EXPERIMENT_ID"),
        "beaker_image": os.environ.get("BEAKER_IMAGE"),
        "nccl_trace_buffer_size": os.environ.get("TORCH_FR_BUFFER_SIZE")
        or os.environ.get("TORCH_NCCL_TRACE_BUFFER_SIZE"),
        "nccl_enable_timing": os.environ.get("TORCH_NCCL_ENABLE_TIMING"),
    }
    meta.update(extra_meta)
    return meta


@dataclass
class TuneStatsCallback(Callback):
    """
    Lightweight throughput & VRAM tuning callback for short (e.g. 20-step) optimization sweeps.

    Skips ``warmup_steps`` (default 5, covering ``torch.compile`` & allocator stabilization),
    resets CUDA peak memory stats after step ``warmup_steps``, and prints a single
    machine-parseable ``TUNE_SUMMARY {...}`` JSON line on rank 0 at ``post_train``.
    """

    warmup_steps: int = 5
    active_params: int = 0
    model_label: str = ""

    _step_times_s = None
    _last_step_t = None

    def pre_train(self):
        self._step_times_s = []
        self._last_step_t = None

    def post_step(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        now = time.perf_counter()
        if self.step == self.warmup_steps:
            self._last_step_t = now
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        elif self.step > self.warmup_steps and self._last_step_t is not None:
            self._step_times_s.append(now - self._last_step_t)
            self._last_step_t = now

    def post_train(self):
        peak_alloc_gb = (
            torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
        )
        peak_res_gb = (
            torch.cuda.max_memory_reserved() / (1024**3) if torch.cuda.is_available() else 0.0
        )
        if is_distributed() and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
                mem_t = torch.tensor([peak_alloc_gb, peak_res_gb], device="cuda", dtype=torch.float64)
                dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
                peak_alloc_gb = float(mem_t[0].item())
                peak_res_gb = float(mem_t[1].item())
            except Exception as exc:  # noqa: BLE001
                log.warning("TuneStatsCallback max-VRAM all_reduce skipped: %s", exc)
        if get_rank() != 0 or not self._step_times_s:
            return
        ts = sorted(self._step_times_s)
        med_s = statistics.median(ts)
        p10_s = ts[max(0, int(0.1 * (len(ts) - 1)))]
        p90_s = ts[min(len(ts) - 1, int(0.9 * (len(ts) - 1)))]
        world_size = get_world_size() if is_distributed() else 1
        gb_tok = int(getattr(self.trainer, "global_batch_size", 0) or 0)
        tps_gpu = (gb_tok / world_size / med_s) if med_s > 0 else 0.0
        total_vram_gb = (
            torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / (1024**3)
            if torch.cuda.is_available()
            else 0.0
        )
        gpu_name = (
            torch.cuda.get_device_properties(torch.cuda.current_device()).name
            if torch.cuda.is_available()
            else "cpu"
        )
        # Approximate BF16/FP8 dense FLOPs (6 * N_active * tokens/s/GPU).
        peak_tflops = 2250.0 if "B300" in gpu_name else (989.0 if "H100" in gpu_name else 1000.0)
        est_tflops_gpu = (6.0 * self.active_params * tps_gpu) / 1e12 if self.active_params > 0 else 0.0
        summary = {
            "model": self.model_label,
            "gpu": gpu_name,
            "world_size": world_size,
            "warmup_steps": self.warmup_steps,
            "measured_steps": len(ts),
            "global_batch_tokens": gb_tok,
            "median_step_s": round(med_s, 4),
            "p10_step_s": round(p10_s, 4),
            "p90_step_s": round(p90_s, 4),
            "tps_per_gpu": round(tps_gpu, 1),
            "est_tflops_per_gpu": round(est_tflops_gpu, 1),
            "est_mfu_bf16_pct": round(100.0 * est_tflops_gpu / peak_tflops, 2) if est_tflops_gpu else 0.0,
            "peak_alloc_gib": round(peak_alloc_gb, 2),
            "peak_reserved_gib": round(peak_res_gb, 2),
            "total_vram_gib": round(total_vram_gb, 2),
            "vram_alloc_pct": round(100.0 * peak_alloc_gb / total_vram_gb, 1) if total_vram_gb else 0.0,
            "vram_reserved_pct": round(100.0 * peak_res_gb / total_vram_gb, 1) if total_vram_gb else 0.0,
            "steps_for_60min": int(round(3600.0 / med_s)) if med_s > 0 else 0,
            "steps_for_28min": int(round(1680.0 / med_s)) if med_s > 0 else 0,
        }
        line = f"TUNE_SUMMARY {json.dumps(summary, sort_keys=True)}"
        print(line, flush=True)
        out_path = os.environ.get("POWER_TUNE_SUMMARY_FILE", "").strip()
        if out_path:
            try:
                Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                with open(out_path, "a") as f:
                    f.write(line + "\n")
            except OSError as exc:
                log.warning("Failed to append TUNE_SUMMARY to %s: %s", out_path, exc)


@dataclass
class PowerTimelineCallback(Callback):
    """
    Records Schema 5 training-phase markers (Tier 1) and periodically drains PyTorch NCCL Flight
    Recorder collectives (Tier 2) on every rank, without adding CUDA syncs or ``torch.compile``
    graph breaks.
    """

    # Run before CheckpointerCallback (priority 1) so 'train_batch_end' precedes any save.
    priority: ClassVar[int] = 10

    flush_interval: int = 10
    sampler_wait_s: float = 300.0
    fr_interval: int = 10
    fr_ranks: str = "all"
    extra_metadata_json: str = "{}"

    # Runtime state (unannotated so OmegaConf / Config serialization skips it).
    _rows = None
    _pending = None
    _event_pool = None
    _anchor = None
    _anchor_mono_ns = 0
    _path = None
    _lock = None
    _in_train_mb = None
    _in_direct_ckpt = False
    _in_reshuffle = False
    _hooks_installed = False
    _pp_hooks_installed = False
    _fr_writer = None
    _fr_enabled = False
    _active = True
    _fault_step = 0
    _fault_rank = 8

    def _host_dir(self) -> Optional[Path]:
        base = os.environ.get(TELEMETRY_DIR_ENV)
        return None if not base else Path(base) / node_name()

    def _should_drain_fr(self) -> bool:
        if not self._fr_enabled:
            return False
        ranks_spec = os.environ.get(FR_RANKS_ENV, self.fr_ranks).strip().lower()
        if ranks_spec in {"all", "*"}:
            return True
        if ranks_spec == "local0":
            return get_local_rank() == 0
        if ranks_spec == "0":
            return get_rank() == 0
        return str(get_rank()) in {p.strip() for p in ranks_spec.split(",") if p.strip()}

    def _alloc_event(self) -> torch.cuda.Event:
        if self._event_pool:
            return self._event_pool.pop()
        return torch.cuda.Event(enable_timing=True)

    def _mark(self, event: str, cuda_event: bool = False, **extra):
        if not self._active or self._rows is None or self._pending is None:
            return
        row = {
            "step": self.step,
            "event": event,
            "host_mono_ns": time.monotonic_ns(),
            "host_wall_ns": time.time_ns(),
            **extra,
        }
        with self._lock:
            if cuda_event and self._anchor is not None:
                ev = self._alloc_event()
                ev.record()
                self._pending.append((row, ev, self._anchor, self._anchor_mono_ns))
            self._rows.append(row)
        if (
            self._fault_step > 0
            and self.step == self._fault_step
            and event == "mb_fwd_end"
            and extra.get("mb") == 1
            and get_rank() == self._fault_rank
        ):
            # Controlled mid-step worker fault injection for emergency load-shed testing.
            self._resolve(block=False)
            self._flush(include_pending=True)
            if self._path is not None:
                fault_row = {
                    "step": self.step,
                    "event": "fault_injected",
                    "label": "sigkill_simulated",
                    "rank": get_rank(),
                    "host_mono_ns": time.monotonic_ns(),
                    "host_wall_ns": time.time_ns(),
                }
                with open(self._path, "a") as f:
                    f.write(json.dumps(fault_row) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
            os._exit(137)

    def _resolve(self, block: bool = False):
        if self._pending is None:
            return
        with self._lock:
            pending = self._pending
            self._pending = []
        still_pending = []
        newest_resolved_ev = None
        newest_resolved_mono_ns = 0
        reusable = []
        for row, ev, anchor_ev, anchor_mono_ns in pending:
            if block or ev.query():
                if block:
                    ev.synchronize()
                ms = anchor_ev.elapsed_time(ev)
                gpu_ns = anchor_mono_ns + int(round(ms * 1e6))
                row["gpu_mono_ns"] = gpu_ns
                # Track the newest resolved event so we can rebase the anchor every ~30 s,
                # keeping float32 elapsed_time precision <2 us even on multi-hour runs with 0 syncs.
                if (
                    not block
                    and self._anchor is not None
                    and gpu_ns - self._anchor_mono_ns > 30_000_000_000
                    and gpu_ns > newest_resolved_mono_ns
                ):
                    if newest_resolved_ev is not None:
                        reusable.append(newest_resolved_ev)
                    newest_resolved_ev = ev
                    newest_resolved_mono_ns = gpu_ns
                else:
                    reusable.append(ev)
            else:
                still_pending.append((row, ev, anchor_ev, anchor_mono_ns))
        with self._lock:
            if newest_resolved_ev is not None:
                self._anchor = newest_resolved_ev
                self._anchor_mono_ns = newest_resolved_mono_ns
            for ev in reusable:
                if len(self._event_pool) < 512:
                    self._event_pool.append(ev)
            # Prepend unresolved events ahead of anything recorded concurrently.
            self._pending = still_pending + self._pending

    def _flush(self, include_pending: bool = False):
        if self._rows is None or self._pending is None:
            return
        if self._path is None:
            with self._lock:
                self._rows = []
            return
        with self._lock:
            if include_pending:
                done = list(self._rows)
                self._rows = []
            else:
                pending_ids = {id(row) for row, *_ in self._pending}
                done = [r for r in self._rows if id(r) not in pending_ids]
                self._rows = [r for r in self._rows if id(r) in pending_ids]
        if not done:
            return
        with open(self._path, "a") as f:
            for r in done:
                f.write(json.dumps(r, default=str) + "\n")

    def _clock_sync(self, label: str, rounds: int = 5):
        if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() < 2:
            return
        token = torch.zeros(1)
        for i in range(rounds):
            dist.all_reduce(token)
            self._mark("clock_sync", label=label, round=i)

    # ------------------------------------------------------------------
    # Dynamic, zero-graph-break wrappers installed in pre_train
    # ------------------------------------------------------------------

    def _install_hooks(self):
        if self._hooks_installed:
            return
        self._hooks_installed = True
        trainer = self.trainer
        tm = getattr(trainer, "train_module", None)

        # 1. Trainer-level wrappers: dry run, reshuffle, metrics sync, cancel check.
        orig_dry_run = getattr(trainer, "_dry_run_batch", None)
        if callable(orig_dry_run):

            @wraps(orig_dry_run)
            def _wrapped_dry_run(*args, **kwargs):
                self._mark("dry_run_start", cuda_event=True)
                try:
                    return orig_dry_run(*args, **kwargs)
                finally:
                    self._mark("dry_run_end", cuda_event=True)

            trainer._dry_run_batch = _wrapped_dry_run

        # Wrap trainer._fit_epoch (never trainer.data_loader, which is pickled by forkserver/spawn
        # DataLoader workers!). _fit_epoch immediately calls data_loader.reshuffle(epoch) and then
        # fires callback.pre_epoch(), where we close the reshuffle window.
        orig_fit_epoch = getattr(trainer, "_fit_epoch", None)
        if callable(orig_fit_epoch):

            @wraps(orig_fit_epoch)
            def _wrapped_fit_epoch(*args, **kwargs):
                self._in_reshuffle = True
                self._mark("reshuffle_start", epoch=getattr(trainer, "epoch", None))
                try:
                    return orig_fit_epoch(*args, **kwargs)
                finally:
                    if self._in_reshuffle:
                        self._in_reshuffle = False
                        self._mark("reshuffle_end", epoch=getattr(trainer, "epoch", None))

            trainer._fit_epoch = _wrapped_fit_epoch

        orig_log_metrics = getattr(trainer, "_log_metrics", None)
        if callable(orig_log_metrics):

            @wraps(orig_log_metrics)
            def _wrapped_log_metrics(*args, **kwargs):
                if not getattr(trainer, "_metrics", None):
                    return orig_log_metrics(*args, **kwargs)
                self._mark("metrics_flush_start")
                try:
                    return orig_log_metrics(*args, **kwargs)
                finally:
                    self._mark("metrics_flush_end")

            trainer._log_metrics = _wrapped_log_metrics

        orig_cancel = getattr(trainer, "_check_if_canceled", None)
        if callable(orig_cancel):

            @wraps(orig_cancel)
            def _wrapped_cancel(*args, **kwargs):
                self._mark("cancel_check_start")
                try:
                    return orig_cancel(*args, **kwargs)
                finally:
                    self._mark("cancel_check_end")

            trainer._check_if_canceled = _wrapped_cancel

        # 2. Checkpointer & CheckpointerCallback sub-phases.
        ckpt = getattr(trainer, "checkpointer", None)
        if ckpt is not None:
            orig_save = getattr(ckpt, "save", None)
            if callable(orig_save):

                @wraps(orig_save)
                def _wrapped_save(dir_arg, train_module, train_state, ephemeral=False, *a, **kw):
                    self._mark("ckpt_save_start", mode="sync", ephemeral=bool(ephemeral))
                    try:
                        return orig_save(dir_arg, train_module, train_state, ephemeral=ephemeral, *a, **kw)
                    finally:
                        self._mark("ckpt_save_end", mode="sync", ephemeral=bool(ephemeral))

                ckpt.save = _wrapped_save

            orig_save_async = getattr(ckpt, "save_async", None)
            if callable(orig_save_async):

                @wraps(orig_save_async)
                def _wrapped_save_async(
                    dir_arg, train_module, train_state, ephemeral=False, *a, **kw
                ):
                    self._mark("ckpt_save_start", mode="async", ephemeral=bool(ephemeral))
                    fut = orig_save_async(
                        dir_arg, train_module, train_state, ephemeral=ephemeral, *a, **kw
                    )
                    self._mark("ckpt_async_submitted", mode="async", ephemeral=bool(ephemeral))
                    return fut

                ckpt.save_async = _wrapped_save_async

            orig_train_state = getattr(ckpt, "_save_train_state", None)
            if callable(orig_train_state):

                @wraps(orig_train_state)
                def _wrapped_train_state(*a, **kw):
                    self._mark("ckpt_train_state_start")
                    try:
                        return orig_train_state(*a, **kw)
                    finally:
                        self._mark("ckpt_train_state_end")

                ckpt._save_train_state = _wrapped_train_state

            orig_prepare_dir = getattr(ckpt, "_prepare_dir", None)
            if callable(orig_prepare_dir):

                @wraps(orig_prepare_dir)
                def _wrapped_prepare_dir(*a, **kw):
                    self._mark("ckpt_prepare_dir_start")
                    try:
                        return orig_prepare_dir(*a, **kw)
                    finally:
                        self._mark("ckpt_prepare_dir_end")

                ckpt._prepare_dir = _wrapped_prepare_dir

        for cb_name, cb in trainer.callbacks.items():
            if isinstance(cb, CheckpointerCallback):
                orig_await = getattr(cb, "_await_last_checkpoint", None)
                if callable(orig_await):

                    @wraps(orig_await)
                    def _wrapped_await(
                        blocking: bool = True, _orig=orig_await, _cb=cb
                    ):
                        if _cb._future is None:
                            return _orig(blocking=blocking)
                        self._mark("ckpt_await_prev_start", blocking=bool(blocking))
                        try:
                            return _orig(blocking=blocking)
                        finally:
                            self._mark("ckpt_await_prev_end", blocking=bool(blocking))

                    cb._await_last_checkpoint = _wrapped_await

            elif isinstance(cb, EvaluatorCallback):
                orig_eval = getattr(cb, "perform_eval", None)
                if callable(orig_eval):

                    @wraps(orig_eval)
                    def _wrapped_eval(*a, _orig=orig_eval, _name=cb_name, **kw):
                        self._mark("eval_start", cuda_event=True, label=_name)
                        try:
                            return _orig(*a, **kw)
                        finally:
                            self._mark("eval_end", cuda_event=True, label=_name)

                    cb.perform_eval = _wrapped_eval
                for ev_obj in getattr(cb, "evaluators", []):
                    orig_cm = getattr(ev_obj, "compute_metrics", None)
                    if callable(orig_cm):

                        @wraps(orig_cm)
                        def _wrapped_cm(*a, _orig=orig_cm, _ev_name=getattr(ev_obj, "name", "eval"), **kw):
                            self._mark("eval_compute_metrics_start", label=_ev_name)
                            try:
                                return _orig(*a, **kw)
                            finally:
                                self._mark("eval_compute_metrics_end", label=_ev_name)

                        ev_obj.compute_metrics = _wrapped_cm

            elif isinstance(cb, GarbageCollectorCallback):
                orig_gc_post_step = getattr(cb, "post_step", None)
                if callable(orig_gc_post_step):

                    @wraps(orig_gc_post_step)
                    def _wrapped_gc_step(_orig=orig_gc_post_step, _cb=cb):
                        will_run = _cb.enabled and (_cb.step % _cb.gc_interval == 0)
                        if will_run:
                            self._mark("gc_start", label="interval")
                        try:
                            return _orig()
                        finally:
                            if will_run:
                                self._mark("gc_end", label="interval")

                    cb.post_step = _wrapped_gc_step

                orig_gc_ckpt = getattr(cb, "post_checkpoint_saved", None)
                if callable(orig_gc_ckpt):

                    @wraps(orig_gc_ckpt)
                    def _wrapped_gc_ckpt(path, _orig=orig_gc_ckpt, _cb=cb):
                        if _cb.enabled:
                            self._mark("gc_start", label="post_ckpt")
                        try:
                            return _orig(path)
                        finally:
                            if _cb.enabled:
                                self._mark("gc_end", label="post_ckpt")

                    cb.post_checkpoint_saved = _wrapped_gc_ckpt

        if tm is None:
            return

        # 3. Microbatch & forward hooks (TransformerTrainModule & OLMoDDPTrainModule).
        orig_ctx = getattr(tm, "_train_microbatch_context", None)
        if callable(orig_ctx):

            @contextlib.contextmanager
            def _wrapped_mb_ctx(micro_batch_idx: int, num_micro_batches: int):
                with orig_ctx(micro_batch_idx, num_micro_batches):
                    self._in_train_mb = micro_batch_idx
                    self._mark(
                        "mb_start",
                        cuda_event=True,
                        mb=micro_batch_idx,
                        num_mb=num_micro_batches,
                        is_last_mb=(micro_batch_idx == num_micro_batches - 1),
                    )
                    try:
                        yield
                    finally:
                        self._in_train_mb = None
                        self._mark("mb_end", cuda_event=True, mb=micro_batch_idx)

            tm._train_microbatch_context = _wrapped_mb_ctx

        for fwd_name in ("model_forward", "model_forward_no_pipeline"):
            orig_fwd = getattr(tm, fwd_name, None)
            if callable(orig_fwd):

                @wraps(orig_fwd)
                def _wrapped_fwd(*args, _orig=orig_fwd, **kwargs):
                    out = _orig(*args, **kwargs)
                    if self._in_train_mb is not None:
                        self._mark("mb_fwd_end", cuda_event=True, mb=self._in_train_mb)
                    return out

                setattr(tm, fwd_name, _wrapped_fwd)

        # 4. LM-head forward + backward boundary markers (strictly outside torch.compile graph).
        for part_idx, part in enumerate(_model_parts_list(tm)):
            base = _unwrap_model(part)
            lm_head = getattr(base, "lm_head", None)
            if lm_head is not None:
                self._wrap_lm_head(lm_head)

            # MultiGroupDDP finalize_grad_reduce & router post_batch / post_optim_step.
            orig_fgr = getattr(part, "finalize_grad_reduce", None)
            if callable(orig_fgr):

                @wraps(orig_fgr)
                def _wrapped_fgr(*a, _orig=orig_fgr, _idx=part_idx, **kw):
                    self._mark("grad_reduce_finalize_start", cuda_event=True, part=_idx)
                    try:
                        return _orig(*a, **kw)
                    finally:
                        self._mark("grad_reduce_finalize_end", cuda_event=True, part=_idx)

                part.finalize_grad_reduce = _wrapped_fgr

            orig_pb = getattr(part, "post_batch", None)
            if callable(orig_pb):

                @wraps(orig_pb)
                def _wrapped_pb(*a, _orig=orig_pb, _idx=part_idx, **kw):
                    self._mark("post_batch_start", cuda_event=True, part=_idx)
                    try:
                        return _orig(*a, **kw)
                    finally:
                        self._mark("post_batch_end", cuda_event=True, part=_idx)

                part.post_batch = _wrapped_pb

            orig_po = getattr(part, "post_optim_step", None)
            if callable(orig_po):

                @wraps(orig_po)
                def _wrapped_po(*a, _orig=orig_po, _idx=part_idx, **kw):
                    self._mark("post_optim_start", cuda_event=True, part=_idx)
                    try:
                        return _orig(*a, **kw)
                    finally:
                        self._mark("post_optim_end", cuda_event=True, part=_idx)

                part.post_optim_step = _wrapped_po

        # 5. Checkpoint staging / direct save on train_module.
        orig_sd_save = getattr(tm, "state_dict_to_save", None)
        if callable(orig_sd_save):

            @wraps(orig_sd_save)
            def _wrapped_sd_save(*a, **kw):
                self._mark("ckpt_stage_start", cuda_event=True)
                try:
                    return orig_sd_save(*a, **kw)
                finally:
                    self._mark("ckpt_stage_end", cuda_event=True)

            tm.state_dict_to_save = _wrapped_sd_save

        orig_save_direct = getattr(tm, "save_state_dict_direct", None)
        if callable(orig_save_direct):

            @wraps(orig_save_direct)
            def _wrapped_save_direct(*a, **kw):
                self._in_direct_ckpt = True
                self._mark("ckpt_direct_start", cuda_event=True)
                try:
                    return orig_save_direct(*a, **kw)
                finally:
                    self._in_direct_ckpt = False
                    self._mark("ckpt_direct_end", cuda_event=True)

            tm.save_state_dict_direct = _wrapped_save_direct

        orig_save_direct_async = getattr(tm, "save_state_dict_direct_async", None)
        if callable(orig_save_direct_async):

            @wraps(orig_save_direct_async)
            def _wrapped_save_direct_async(*a, **kw):
                self._mark("ckpt_stage_start", cuda_event=True)
                try:
                    return orig_save_direct_async(*a, **kw)
                finally:
                    self._mark("ckpt_stage_end", cuda_event=True)

            tm.save_state_dict_direct_async = _wrapped_save_direct_async

        # 6. Optimizer sub-phases & zero_grads.
        orig_zero = getattr(tm, "zero_grads", None)
        if callable(orig_zero):

            @wraps(orig_zero)
            def _wrapped_zero(*a, **kw):
                self._mark("zero_grads_start", cuda_event=True)
                try:
                    return orig_zero(*a, **kw)
                finally:
                    self._mark("zero_grads_end", cuda_event=True)

            tm.zero_grads = _wrapped_zero

        self._wrap_optimizers(tm)

        # 7. Pipeline schedule hooks (immediately if built in on_attach, else after tm.pre_train).
        self._maybe_install_pp_hooks(tm)
        if not self._pp_hooks_installed:
            orig_tm_pre_train = getattr(tm, "pre_train", None)
            if callable(orig_tm_pre_train):

                @wraps(orig_tm_pre_train)
                def _wrapped_tm_pre_train(*a, **kw):
                    res = orig_tm_pre_train(*a, **kw)
                    self._maybe_install_pp_hooks(tm)
                    return res

                tm.pre_train = _wrapped_tm_pre_train

    def _wrap_lm_head(self, lm_head: torch.nn.Module):
        """
        Wrap ``lm_head`` strictly outside any ``torch.compile`` graph (wrapping
        ``_compiled_call_impl`` when compiled, or ``forward`` when eager), and attach a one-shot
        tensor backward hook on hidden state ``h`` *after* ``lm_head`` returns so Dynamo never
        observes the hook during forward compilation.
        """
        compiled_impl = getattr(lm_head, "_compiled_call_impl", None)
        attr_name = "_compiled_call_impl" if callable(compiled_impl) else "forward"
        orig_fn = getattr(lm_head, attr_name)

        @wraps(orig_fn)
        def _wrapped_lm_head(*args, **kwargs):
            mb = self._in_train_mb
            if mb is None:
                return orig_fn(*args, **kwargs)
            self._mark("lm_head_start", cuda_event=True, mb=mb)
            out = orig_fn(*args, **kwargs)
            self._mark("lm_head_end", cuda_event=True, mb=mb)
            if args and isinstance(args[0], torch.Tensor) and args[0].requires_grad:
                h_tensor = args[0]

                def _bwd_hook(_grad, _mb=mb):
                    self._mark("lm_head_bwd_end", cuda_event=True, mb=_mb)
                    return None

                h_tensor.register_hook(_bwd_hook)
            return out

        setattr(lm_head, attr_name, _wrapped_lm_head)

    def _wrap_optimizers(self, tm: Any):
        # TransformerTrainModule / TransformerPipelineTrainModule clip_grad_norm.
        orig_clip = getattr(tm, "_clip_grad_norm", None)
        if callable(orig_clip) and type(tm).__name__ != "OLMoDDPTrainModule":

            @wraps(orig_clip)
            def _wrapped_clip(*a, **kw):
                self._mark("grad_clip_start", cuda_event=True)
                try:
                    return orig_clip(*a, **kw)
                finally:
                    self._mark("grad_clip_end", cuda_event=True)

            tm._clip_grad_norm = _wrapped_clip

        opt = getattr(tm, "optim", None)
        opts = getattr(tm, "optimizers", None)
        opt_list = [opt] if opt is not None else (list(opts) if opts else [])
        for opt_idx, o in enumerate(opt_list):
            if hasattr(o, "_copy_model_grads_to_main_grads"):
                # OLMoDDPOptimizer: mark every internal sub-phase cleanly outside compiled _step_foreach.
                for method_name, ev_prefix in (
                    ("_copy_model_grads_to_main_grads", "optim_grads_copy"),
                    ("_reduce_scatter_model_grads", "optim_grads_rs"),
                    ("_clip_grad", "grad_clip"),
                    ("_step_foreach", "optim_kernel"),
                    ("_copy_main_params_to_model_params", "optim_param_ag"),
                ):
                    orig_m = getattr(o, method_name, None)
                    if callable(orig_m):

                        @wraps(orig_m)
                        def _wrapped_sub(*a, _orig=orig_m, _p=ev_prefix, **kw):
                            self._mark(f"{_p}_start", cuda_event=True)
                            try:
                                return _orig(*a, **kw)
                            finally:
                                self._mark(f"{_p}_end", cuda_event=True)

                        setattr(o, method_name, _wrapped_sub)

                # Direct checkpoint save/reload sub-phases on OLMoDDPOptimizer.
                orig_osd = getattr(o, "state_dict", None)
                if callable(orig_osd):

                    @wraps(orig_osd)
                    def _wrapped_osd(*a, _orig=orig_osd, **kw):
                        if not self._in_direct_ckpt:
                            return _orig(*a, **kw)
                        self._mark("ckpt_optim_sd_start", cuda_event=True)
                        try:
                            return _orig(*a, **kw)
                        finally:
                            self._mark("ckpt_optim_sd_end", cuda_event=True)

                    o.state_dict = _wrapped_osd

                orig_olsd = getattr(o, "load_state_dict", None)
                if callable(orig_olsd):

                    @wraps(orig_olsd)
                    def _wrapped_olsd(*a, _orig=orig_olsd, **kw):
                        if not self._in_direct_ckpt:
                            return _orig(*a, **kw)
                        self._mark("ckpt_optim_reload_start", cuda_event=True)
                        try:
                            return _orig(*a, **kw)
                        finally:
                            self._mark("ckpt_optim_reload_end", cuda_event=True)

                    o.load_state_dict = _wrapped_olsd
            else:
                orig_step = getattr(o, "step", None)
                if callable(orig_step):

                    @wraps(orig_step)
                    def _wrapped_step(*a, _orig=orig_step, _idx=opt_idx, **kw):
                        self._mark("optim_kernel_start", cuda_event=True, part=_idx)
                        try:
                            return _orig(*a, **kw)
                        finally:
                            self._mark("optim_kernel_end", cuda_event=True, part=_idx)

                    o.step = _wrapped_step

    def _maybe_install_pp_hooks(self, tm: Any):
        if self._pp_hooks_installed:
            return
        sched = getattr(tm, "_train_pp_schedule", None)
        if sched is None:
            return
        impl = getattr(sched, "schedule_impl", None)
        if impl is None:
            return
        self._pp_hooks_installed = True

        for stage in getattr(impl, "_stages", []):
            stage_idx = getattr(stage, "stage_index", -1)
            orig_fwd = getattr(stage, "forward_one_chunk", None)
            if callable(orig_fwd):

                @wraps(orig_fwd)
                def _wrapped_pf(mb_idx, *a, _orig=orig_fwd, _s=stage_idx, **kw):
                    prev_mb = self._in_train_mb
                    self._in_train_mb = int(mb_idx)
                    self._mark("pp_chunk_start", cuda_event=True, stage=_s, mb=int(mb_idx), kind="F")
                    try:
                        return _orig(mb_idx, *a, **kw)
                    finally:
                        self._in_train_mb = prev_mb
                        self._mark("pp_chunk_end", cuda_event=True, stage=_s, mb=int(mb_idx), kind="F")

                stage.forward_one_chunk = _wrapped_pf

            orig_bwd = getattr(stage, "backward_one_chunk", None)
            if callable(orig_bwd):

                @wraps(orig_bwd)
                def _wrapped_pb(mb_idx, *a, _orig=orig_bwd, _s=stage_idx, **kw):
                    self._mark("pp_chunk_start", cuda_event=True, stage=_s, mb=int(mb_idx), kind="B")
                    try:
                        return _orig(mb_idx, *a, **kw)
                    finally:
                        self._mark("pp_chunk_end", cuda_event=True, stage=_s, mb=int(mb_idx), kind="B")

                stage.backward_one_chunk = _wrapped_pb

        p2p = getattr(impl, "p2p_executor", None)
        if p2p is not None:
            orig_launch = getattr(p2p, "launch", None)
            if callable(orig_launch):

                @wraps(orig_launch)
                def _wrapped_launch(keyed_ops, *a, _orig=orig_launch, **kw):
                    if not keyed_ops:
                        return _orig(keyed_ops, *a, **kw)
                    self._mark("pp_p2p_launch_start", cuda_event=True, n_ops=len(keyed_ops))
                    try:
                        return _orig(keyed_ops, *a, **kw)
                    finally:
                        self._mark("pp_p2p_launch_end", cuda_event=True, n_ops=len(keyed_ops))

                p2p.launch = _wrapped_launch

            for wait_name in ("wait_key", "wait_all", "wait_ops", "wait_launched_at_or_before"):
                orig_wait = getattr(p2p, wait_name, None)
                if callable(orig_wait):

                    @wraps(orig_wait)
                    def _wrapped_wait(*a, _orig=orig_wait, _wk=wait_name, _p2p=p2p, **kw):
                        if not getattr(_p2p, "has_pending", True):
                            return _orig(*a, **kw)
                        self._mark("pp_p2p_wait_start", cuda_event=True, label=_wk)
                        try:
                            return _orig(*a, **kw)
                        finally:
                            self._mark("pp_p2p_wait_end", cuda_event=True, label=_wk)

                    setattr(p2p, wait_name, _wrapped_wait)

    # ------------------------------------------------------------------
    # Flight Recorder draining (Tier 2)
    # ------------------------------------------------------------------

    def _drain_flight_recorder(self, final: bool = False):
        if self._fr_writer is None:
            return
        t0_mono = time.monotonic_ns()
        t0_wall = time.time_ns()
        fmt, payload = _dump_nccl_trace_raw()
        t1_mono = time.monotonic_ns()
        t1_wall = time.time_ns()
        if fmt != "none" and payload:
            self._fr_writer.submit(
                fmt,
                payload,
                step=self.step,
                drain_mono_ns=(t0_mono + t1_mono) // 2,
                drain_wall_ns=(t0_wall + t1_wall) // 2,
                final=final,
            )

    # ------------------------------------------------------------------
    # Trainer Callback lifecycle hooks
    # ------------------------------------------------------------------

    def pre_train(self):
        mode = telemetry_mode()
        self._active = mode != "off"
        if not self._active:
            return

        self._lock = threading.Lock()
        self._rows, self._pending, self._event_pool = [], [], []
        self._anchor = None
        self._path = None
        self._in_train_mb = None
        self._in_direct_ckpt = False
        self._in_reshuffle = False
        self._fault_step = int(os.environ.get(FAULT_STEP_ENV, "0"))
        self._fault_rank = int(os.environ.get(FAULT_RANK_ENV, "8"))
        fr_buf = os.environ.get("TORCH_FR_BUFFER_SIZE") or os.environ.get(
            "TORCH_NCCL_TRACE_BUFFER_SIZE", "0"
        )
        self._fr_enabled = mode == "full" and int(fr_buf) > 0

        host_dir = self._host_dir()
        if host_dir is not None:
            (host_dir / "timeline").mkdir(parents=True, exist_ok=True)
            self._path = host_dir / "timeline" / f"rank{get_rank()}.jsonl"
            if self._should_drain_fr():
                self._fr_writer = _FlightRecorderWriter(
                    host_dir / "collectives", rank=get_rank()
                )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            self._anchor = torch.cuda.Event(enable_timing=True)
            t0 = time.monotonic_ns()
            self._anchor.record()
            torch.cuda.synchronize()
            self._anchor_mono_ns = (t0 + time.monotonic_ns()) // 2

        self._install_hooks()

        # Pre-allocate reusable pinned, MADV_NOHUGEPAGE CPU staging buffers for OLMoDDP async
        # checkpointing before step 1 so stale Linux page cache is reclaimed during startup instead
        # of mid-training.
        if os.environ.get("POWER_PREALLOC_CKPT_BUF", "1") != "0":
            tm = getattr(self.trainer, "train_module", None)
            ckpt_cb = next(
                (
                    cb
                    for cb in getattr(self.trainer, "callbacks", {}).values()
                    if isinstance(cb, CheckpointerCallback)
                ),
                None,
            )
            optim = getattr(tm, "optim", None)
            if (
                ckpt_cb is not None
                and ckpt_cb.enabled
                and ckpt_cb.save_async
                and optim is not None
                and hasattr(optim, "preallocate_cpu_staging_buffers")
            ):
                t0_pa = time.perf_counter()
                nbytes = optim.preallocate_cpu_staging_buffers()
                if is_distributed():
                    dist.barrier()
                if get_rank() == 0:
                    log.info(
                        "Pre-allocated async checkpoint CPU staging buffers: %.2f GiB/rank in %.2fs",
                        nbytes / (1024**3),
                        time.perf_counter() - t0_pa,
                    )

        try:
            extra_meta = json.loads(self.extra_metadata_json) if self.extra_metadata_json else {}
        except json.JSONDecodeError:
            extra_meta = {}
        meta = _collect_run_metadata(self.trainer, extra_meta)
        self._mark("train_start", **meta)
        self._clock_sync("train_start")

    def pre_epoch(self):
        if self._in_reshuffle:
            self._in_reshuffle = False
            self._mark("reshuffle_end", epoch=self.trainer.epoch)
        self._mark("epoch_start", epoch=self.trainer.epoch)

    def post_epoch(self):
        self._mark("epoch_end", epoch=self.trainer.epoch)

    def pre_load_batch(self):
        self._mark("batch_load_start")

    def pre_step(self, batch):
        del batch
        if not self._active:
            return
        self._resolve()
        self._mark("step_start", cuda_event=True)

    def pre_optim_step(self):
        self._mark("optim_start", cuda_event=True)

    def post_train_batch(self):
        self._mark("train_batch_end", cuda_event=True)

    def post_step(self):
        if not self._active:
            return
        mem_extra: dict[str, Any] = {}
        if torch.cuda.is_available():
            # Allocator stats are pure host-side counters (no CUDA synchronization).
            mem_extra = {
                "cuda_mem_alloc_mb": round(torch.cuda.memory_allocated() / 1e6, 1),
                "cuda_mem_reserved_mb": round(torch.cuda.memory_reserved() / 1e6, 1),
                "cuda_mem_max_alloc_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
            }
        self._mark("step_end", cuda_event=True, **mem_extra)

        fr_interval = int(os.environ.get(FR_INTERVAL_ENV, str(self.fr_interval)))
        if self._fr_writer is not None and fr_interval > 0 and self.step % fr_interval == 0:
            self._drain_flight_recorder(final=False)

        if self.step % self.flush_interval == 0:
            self._flush()

    def post_checkpoint_saved(self, path):
        self._mark("checkpoint_saved", label=Path(str(path)).name)

    def log_metrics(self, step: int, metrics: dict[str, float]):
        """
        Capture reduced per-step training/eval scalars on rank 0 (runs on bookkeeping thread after
        ``move_metrics``, so adds zero GPU syncs).
        """
        if not self._active or get_rank() != 0 or not metrics:
            return
        selected: dict[str, float] = {}
        for k, v in metrics.items():
            if not isinstance(v, (int, float)):
                continue
            if (
                k.startswith(("train/", "optim/", "throughput/", "eval/", "checkpoint/"))
                or "loss" in k.lower()
            ):
                selected[k] = float(v)
        if selected:
            if self._rows is None:
                return
            row = {
                "step": int(step),
                "event": "step_metrics",
                "host_mono_ns": time.monotonic_ns(),
                "host_wall_ns": time.time_ns(),
                "metrics_json": json.dumps(selected, sort_keys=True),
            }
            for src_key, dst_key in (
                ("train/CE loss", "ce_loss"),
                ("train/Z loss", "z_loss"),
                ("optim/total grad norm", "grad_norm"),
                ("optim/LR (group 0)", "lr"),
                ("optim/step skipped", "step_skipped"),
                ("throughput/device/TPS", "device_tps"),
                ("throughput/device/MFU", "device_mfu"),
            ):
                if src_key in selected:
                    row[dst_key] = selected[src_key]
            with self._lock:
                self._rows.append(row)

    def post_train(self):
        if not self._active:
            return
        # Skip CheckpointerCallback's redundant synchronous final-step checkpoint when a mid-run
        # checkpoint was already captured (avoids doubling multi-TB Weka usage for 296B/397B MoEs).
        if os.environ.get("POWER_SKIP_FINAL_CKPT", "1") != "0":
            ckpt_cb = next(
                (
                    cb
                    for cb in getattr(self.trainer, "callbacks", {}).values()
                    if isinstance(cb, CheckpointerCallback)
                ),
                None,
            )
            if ckpt_cb is not None and ckpt_cb.enabled and ckpt_cb._latest_checkpoint_step > 0:
                ckpt_cb._latest_checkpoint_step = self.step
                if get_rank() == 0:
                    log.info(
                        "Skipping redundant final-step checkpoint at step %d (mid-run checkpoint already saved).",
                        self.step,
                    )
        self._drain_flight_recorder(final=True)
        self._clock_sync("train_end")
        self._mark("train_end")

    def close(self):
        self._finish(wait_for_sampler=True)

    def on_error(self, exc: BaseException):
        if self._active and self._rows is not None:
            self._mark("train_error", label=type(exc).__name__)
            self._finish(wait_for_sampler=False)

    def _finish(self, wait_for_sampler: bool):
        if not self._active or self._pending is None or self._rows is None:
            return
        if self._fr_writer is not None:
            self._drain_flight_recorder(final=True)
            self._fr_writer.close()
            if get_rank() == 0:
                log.info(
                    "FlightRecorderWriter rank 0 finished: emitted=%d max_batch=%d errors=%d",
                    self._fr_writer.total_emitted,
                    self._fr_writer.max_batch_entries,
                    self._fr_writer.drain_errors,
                )
            self._fr_writer = None
        self._resolve(block=True)
        self._flush()
        host_dir = self._host_dir()
        if host_dir is not None and get_local_rank() == 0 and _sidecar_enabled():
            (host_dir / "STOP").write_text(str(time.time_ns()))
            if wait_for_sampler:
                deadline = time.monotonic() + self.sampler_wait_s
                while time.monotonic() < deadline and not (host_dir / "DONE").exists():
                    time.sleep(1.0)

        # Clean up ephemeral model checkpoints & work dir AFTER power_sampler writes DONE
        # so Weka deletion traffic never perturbs training or post-run cooldown telemetry.
        if (
            wait_for_sampler
            and get_rank() == 0
            and self._fault_step == 0
            and os.environ.get(CLEANUP_CKPTS_ENV, "1") != "0"
        ):
            self._cleanup_ephemeral_artifacts()

        self._pending, self._rows = None, None

    def _cleanup_ephemeral_artifacts(self):
        save_folder = getattr(self.trainer, "save_folder", None)
        work_dir = getattr(self.trainer, "work_dir", None)
        removed = []
        if save_folder:
            sf = Path(str(save_folder))
            if sf.is_dir():
                for child in sorted(sf.iterdir()):
                    # Preserve profiler traces; remove checkpoint step dirs & tmp files.
                    if child.name == "profiler":
                        # If checkpoints were staged on a separate Weka bucket, preserve profiler
                        # traces alongside the run's telemetry dir.
                        host_dir = self._host_dir()
                        if host_dir is not None:
                            target_prof = host_dir.parent.parent / "checkpoints" / "profiler"
                            if target_prof.resolve() != child.resolve() and not target_prof.exists():
                                try:
                                    target_prof.parent.mkdir(parents=True, exist_ok=True)
                                    shutil.copytree(child, target_prof)
                                    shutil.rmtree(child, ignore_errors=True)
                                except Exception as e:  # noqa: BLE001
                                    log.warning("Failed to relocate profiler dir %s: %r", child, e)
                        continue
                    if child.name.startswith(("step", "latest", "tmp")) or child.is_symlink():
                        try:
                            if child.is_dir() and not child.is_symlink():
                                shutil.rmtree(child, ignore_errors=True)
                            else:
                                child.unlink(missing_ok=True)
                            removed.append(str(child.name))
                        except Exception as e:  # noqa: BLE001
                            log.warning("Failed to remove checkpoint artifact %s: %r", child, e)
        if work_dir:
            wd = Path(str(work_dir))
            # Only clean per-run work dirs (never a shared dataset-cache dir).
            if wd.is_dir() and wd.name == "work":
                try:
                    shutil.rmtree(wd, ignore_errors=True)
                    removed.append("work")
                except Exception as e:  # noqa: BLE001
                    log.warning("Failed to remove work_dir %s: %r", wd, e)
        if removed:
            log.info("Post-DONE ephemeral artifact cleanup removed: %s", ", ".join(removed))


# ----------------------------------------------------------------------
# Reusable Beaker launch helper for any OLMo-core script
# ----------------------------------------------------------------------


def sampler_post_setup_cmd(
    telemetry_dir: str,
    extra_post_setup: Optional[str] = None,
    sampler_extra_args: str = "",
) -> str:
    """
    Return a shell command for Beaker ``post_setup`` that installs ``nvidia-ml-py`` and launches
    ``power_sampler.py`` in the background before ``torchrun`` starts.
    """
    host_dir = f"{telemetry_dir}/${{BEAKER_NODE_HOSTNAME:-$(hostname)}}"
    default_flags = "--flush-s 60 --cooldown-s 120 --max-hours 12"
    extra_flag = f" {sampler_extra_args.strip()}" if sampler_extra_args.strip() else ""
    sampler = (
        '(python -c "import pynvml" 2>/dev/null || pip install -q "nvidia-ml-py>=12.560") && '
        f'mkdir -p "{host_dir}" && '
        "(nohup setsid python src/scripts/telemetry/power_sampler.py "
        f'--out-dir "{host_dir}" {default_flags}{extra_flag} > "{host_dir}/sampler.log" 2>&1 &) && '
        f'sleep 10 && tail -n 5 "{host_dir}/sampler.log"'
    )
    if extra_post_setup:
        return f"{{ {extra_post_setup}; }} && {sampler}"
    return sampler


def configure_launch_telemetry(
    launch: BeakerLaunchConfig,
    telemetry_dir: str,
    *,
    mode: Optional[str] = None,
    fr_buffer_size: int = 16384,
    fr_interval: int = 10,
    fr_ranks: str = "all",
    exclude_broken_bmc: Optional[bool] = None,
) -> None:
    """
    Wire Schema 7 sidecar + Flight Recorder environment variables onto a :class:`BeakerLaunchConfig`.
    Preserves any existing ``launch.post_setup`` (e.g. ``olmo-ddp``'s ``symm_mem_vdev2d_ext`` build).
    """
    resolved_mode = (mode or telemetry_mode()).strip().lower()
    sidecar = resolved_mode != "off" and os.environ.get(SIDECAR_ENV, "1") != "0"
    env = {e.name: e for e in launch.env_vars}
    env[TELEMETRY_DIR_ENV] = BeakerEnvVar(name=TELEMETRY_DIR_ENV, value=telemetry_dir)
    env[TELEMETRY_MODE_ENV] = BeakerEnvVar(name=TELEMETRY_MODE_ENV, value=resolved_mode)
    env[SIDECAR_ENV] = BeakerEnvVar(name=SIDECAR_ENV, value="1" if sidecar else "0")
    if CLEANUP_CKPTS_ENV in os.environ:
        env[CLEANUP_CKPTS_ENV] = BeakerEnvVar(
            name=CLEANUP_CKPTS_ENV, value=os.environ[CLEANUP_CKPTS_ENV]
        )
    env[FR_INTERVAL_ENV] = BeakerEnvVar(
        name=FR_INTERVAL_ENV, value=os.environ.get(FR_INTERVAL_ENV, str(fr_interval))
    )
    env[FR_RANKS_ENV] = BeakerEnvVar(
        name=FR_RANKS_ENV, value=os.environ.get(FR_RANKS_ENV, fr_ranks)
    )
    if resolved_mode == "full":
        buf_sz = os.environ.get(FR_BUFFER_SIZE_ENV, str(fr_buffer_size))
        env["TORCH_FR_BUFFER_SIZE"] = BeakerEnvVar(
            name="TORCH_FR_BUFFER_SIZE", value=buf_sz
        )
        env.pop("TORCH_NCCL_TRACE_BUFFER_SIZE", None)
        env["TORCH_NCCL_ENABLE_TIMING"] = BeakerEnvVar(
            name="TORCH_NCCL_ENABLE_TIMING", value="1"
        )
        env["TORCH_NCCL_DUMP_ON_TIMEOUT"] = BeakerEnvVar(
            name="TORCH_NCCL_DUMP_ON_TIMEOUT", value="0"
        )
    else:
        env.pop("TORCH_FR_BUFFER_SIZE", None)
        env.pop("TORCH_NCCL_TRACE_BUFFER_SIZE", None)
        env.pop("TORCH_NCCL_ENABLE_TIMING", None)
    launch.env_vars = list(env.values())

    # Optionally pin Holmes jobs away from the 4 hosts with frozen/unresponsive BMCs.
    should_exclude = (
        exclude_broken_bmc
        if exclude_broken_bmc is not None
        else (os.environ.get(EXCLUDE_BROKEN_BMC_ENV, "0") == "1")
    )
    is_holmes = any("holmes" in c.lower() for c in (launch.clusters or []))
    if should_exclude and is_holmes and not launch.hostnames:
        healthy = resolve_healthy_holmes_hostnames()
        if healthy:
            launch.hostnames = healthy
            launch.clusters = None
            log.info("Pinned Holmes job to %d healthy-BMC hosts.", len(healthy))

    if sidecar:
        extra_args = os.environ.get(SAMPLER_EXTRA_ARGS_ENV, "")
        launch.post_setup = sampler_post_setup_cmd(telemetry_dir, launch.post_setup, extra_args)
