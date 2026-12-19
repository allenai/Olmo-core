"""
Per-node telemetry sidecar: samples GPU power, energy, clocks, throttling, GPM activity, and
host CPU/memory/network/disk counters at sub-second rates while a training job runs.

It runs as separate, low-priority processes pinned to a few CPUs (started from the Beaker
``post_setup`` hook before ``torchrun``), so it never runs inside the training processes::

    python src/scripts/telemetry/power_sampler.py --out-dir /weka/.../<run>/telemetry/<hostname>

Sampling loops, each in its own process (NVML calls block per GPU, so GPU loops are per GPU):

* ``fast-g<N>`` (``--fast-hz``): instantaneous power, 1 s average power, and the energy counter.
  A row is stored only when a value changes, with the previous poll time and the call's end
  time, so each sensor update is bracketed.
* ``mid-g<N>`` (``--mid-hz``): power/thermal/board-limit/reliability throttle-time counters, SM
  clock, and clock-event reasons.
* ``slow-g<N>`` (``--slow-hz``): GPM metrics (SM/tensor/DRAM activity, NVLink/PCIe throughput),
  utilization, memory, temperatures, PCIe/NVLink byte counters, other throttle counters, and the
  time spent in each group of NVML calls.
* ``host`` (``--host-hz``): InfiniBand/RAPL sysfs counters (when visible), ``/proc/stat``,
  ``/proc/meminfo``, ``/proc/net/dev``, ``/proc/diskstats``.
* ``host_slow`` (``--host-slow-hz``): summed ``/proc/<pid>/io`` of the training processes, and
  hwmon temperatures at 1 Hz.

Every row carries ``t_mono_ns`` (``CLOCK_MONOTONIC``, shared with the training processes on
the same host) and ``t_wall_ns``. Rows are flushed to Parquet chunks every ``--flush-s``
seconds by a background thread per writer, so slow storage delays files, not samples. Sampling
stops ``--cooldown-s`` seconds after ``--stop-file`` appears (written by the training job when it
finishes), or on SIGTERM, after which a ``DONE`` file is written.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import json
import multiprocessing as mp
import os
import platform
import queue
import resource
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import nvml_util as U

# Version of the output layout described in the telemetry data dictionary. 1: single slow GPU
# loop and single host loop; 2: GPU loops split into fast/mid/slow and host into host/host_slow;
# 3: chunk files written off the sampling loop, loop stats add write time and backlog;
# 4: add 50 Hz GPU power ring-buffer loop ('samples') via nvmlDeviceGetSamples and HBM memory
# power ('power_average_memory_mw') in 'mid', default fast loop to 10 Hz;
# 5: add expanded GPM precision/pipe breakdown, pstate/PCIe link/HW power-brake/thermal counters,
# active-port IB congestion ('port_xmit_wait') + IB error/packet counters + CPU freq + topology,
# plus Tier 1/2 in-training markers & NCCL Flight Recorder collectives table;
# 6: split dedicated GPM loop ('gpm-gN', 5-10 Hz) from slimmed 'slow-gN' (drops redundant 100 ms
# NVLink/PCIe field queries on B300), bump 'mid-gN' to 20 Hz, parallelize IB port reads in 'host'
# for 50 Hz cadence, and split dedicated 'host_io' (10 Hz Weka procio) from 1 Hz 'host_slow';
# 7: default --flush-s 60, local /tmp spool + single async Weka sync thread per node (eliminates
# multi-node Weka metadata storms & checkpoint write stalls), drop 5 dead/static NVML fields,
# resilient loop supervisor, and --max-hours 12.
SCHEMA_VERSION = 7


def log(msg: str):
    print(f"[power_sampler {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class ChunkWriter:
    """
    Accumulates rows as columns and writes them to numbered Parquet files on a background thread,
    so a slow filesystem (e.g. network storage busy with a checkpoint write) never stalls sampling.
    """

    def __init__(self, out_dir: Path, name: str, flush_s: float):
        self.out_dir = out_dir
        self.name = name
        self.flush_s = flush_s
        self.cols: dict[str, list] = {}
        self.n_rows = 0
        self.chunk = 0
        self.last_flush = time.monotonic()
        self.max_write_s = 0.0  # longest chunk write since the last stats row (writer thread)
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._drain, name=f"write-{name}", daemon=True)
        self._thread.start()

    def add(self, row: dict):
        if not self.cols:
            self.cols = {k: [] for k in row}
        for k, col in self.cols.items():
            col.append(row.get(k))
        self.n_rows += 1

    def maybe_flush(self, force: bool = False):
        if not force and time.monotonic() - self.last_flush < self.flush_s:
            return
        self.last_flush = time.monotonic()
        if self.n_rows == 0:
            return
        self._queue.put(
            (self.out_dir / f"{self.name}-{self.chunk:05d}.parquet", self.cols, self.n_rows)
        )
        self.chunk += 1
        self.cols = {}
        self.n_rows = 0

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    def close(self):
        """Queue the remaining rows and wait until every chunk is written."""
        self.maybe_flush(force=True)
        self._queue.put(None)
        self._thread.join()

    def _drain(self):
        while (item := self._queue.get()) is not None:
            t0 = time.monotonic()
            try:
                self._write(*item)
            except Exception as e:  # noqa: BLE001
                log(f"{self.name}: write error: {e!r}")
            self.max_write_s = max(self.max_write_s, time.monotonic() - t0)

    @staticmethod
    def _write(path: Path, cols: dict[str, list], n_rows: int):
        tmp = path.with_suffix(".tmp")
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            pq.write_table(pa.table(cols), tmp, compression="zstd")
        except ImportError:
            path = path.with_suffix(".jsonl")
            tmp = path.with_suffix(".tmp")
            with open(tmp, "w") as f:
                for i in range(n_rows):
                    f.write(json.dumps({k: v[i] for k, v in cols.items()}) + "\n")
        os.replace(tmp, path)


class LoopStats:
    """Tracks how well a sampling loop keeps up with its target rate."""

    def __init__(self, period_ns: int):
        self.period_ns = period_ns
        self.n = 0
        self.overruns = 0
        self.max_tick_ns = 0
        self.sum_tick_ns = 0

    def tick(self, duration_ns: int):
        self.n += 1
        self.sum_tick_ns += duration_ns
        self.max_tick_ns = max(self.max_tick_ns, duration_ns)
        if duration_ns > self.period_ns:
            self.overruns += 1

    def row(self, name: str, writer: ChunkWriter) -> dict:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        row = {
            "t_mono_ns": time.monotonic_ns(),
            "t_wall_ns": time.time_ns(),
            "loop": name,
            "ticks": self.n,
            "overruns": self.overruns,
            "max_tick_us": self.max_tick_ns / 1e3,
            "mean_tick_us": self.sum_tick_ns / max(self.n, 1) / 1e3,
            "cpu_user_s": ru.ru_utime,
            "cpu_sys_s": ru.ru_stime,
            "max_write_ms": writer.max_write_s * 1e3,
            "pending_chunks": writer.pending,
        }
        self.n = self.overruns = self.max_tick_ns = self.sum_tick_ns = 0
        writer.max_write_s = 0.0
        return row


def _loop_name(kind: str, gpus: list[int]) -> str:
    return f"{kind}-g{gpus[0]}" if len(gpus) == 1 else kind


def _run_loop(name: str, hz: float, out_dir: Path, flush_s: float, stop, setup, sample, teardown=None):
    """Generic fixed-rate loop: ``sample(state, writer, t_mono, t_wall)`` is called each tick."""
    period_ns = int(1e9 / hz)
    stats_flush_s = max(flush_s, 60.0)
    writer = ChunkWriter(out_dir, name, flush_s)
    stats_writer = ChunkWriter(out_dir, f"stats_{name}", stats_flush_s)
    stats = LoopStats(period_ns)
    state = setup()
    next_t = time.monotonic_ns()
    last_stats = time.monotonic()
    try:
        while not stop.is_set():
            t0 = time.monotonic_ns()
            try:
                sample(state, writer, t0, time.time_ns())
            except Exception as e:  # noqa: BLE001
                log(f"{name}: sample error: {e!r}")
                time.sleep(0.5)
            stats.tick(time.monotonic_ns() - t0)
            if time.monotonic() - last_stats >= stats_flush_s:
                stats_writer.add(stats.row(name, writer))
                last_stats = time.monotonic()
            writer.maybe_flush()
            stats_writer.maybe_flush()
            next_t += period_ns
            delay = next_t - time.monotonic_ns()
            if delay > 0:
                time.sleep(delay / 1e9)
            else:
                next_t = time.monotonic_ns()  # fell behind; don't try to catch up
    finally:
        if teardown is not None:
            try:
                teardown(state)
            except Exception:  # noqa: BLE001
                pass
        stats_writer.add(stats.row(name, writer))
        writer.close()
        stats_writer.close()


# ----------------------------------------------------------------------------------------------
# fast loop: power + energy, stored on change
# ----------------------------------------------------------------------------------------------


def fast_loop(gpus: list[int], hz: float, out_dir: str, flush_s: float, stop):
    import pynvml as N

    fields = [U.FIELD_POWER_INSTANT, U.FIELD_POWER_AVERAGE, U.FIELD_ENERGY]
    ids = U.field_ids(fields)

    def setup():
        N.nvmlInit()
        handles = {g: N.nvmlDeviceGetHandleByIndex(g) for g in gpus}
        return {"handles": handles, "last": dict.fromkeys(gpus), "prev_t": dict.fromkeys(gpus, 0)}

    def sample(state, writer, t_mono, t_wall):
        for gpu, h in state["handles"].items():
            t = time.monotonic_ns()
            fvs = N.nvmlDeviceGetFieldValues(h, ids)
            # Under training load a call can take tens of ms; the values were read somewhere
            # between t and t_end, so record both to bracket each sensor update.
            t_end = time.monotonic_ns()
            vals = tuple(U.decode(fv) for fv in fvs)
            if vals != state["last"][gpu]:
                writer.add(
                    {
                        "t_mono_ns": t,
                        "t_call_end_mono_ns": t_end,
                        "t_wall_ns": t_wall + (t - t_mono),
                        "t_prev_poll_mono_ns": state["prev_t"][gpu],
                        "gpu": gpu,
                        "power_instant_mw": vals[0],
                        "power_average_mw": vals[1],
                        "energy_mj": vals[2],
                        "nvml_ts_us": int(fvs[0].timestamp),
                    }
                )
                state["last"][gpu] = vals
            state["prev_t"][gpu] = t

    _run_loop(_loop_name("fast", gpus), hz, Path(out_dir), flush_s, stop, setup, sample)


# ----------------------------------------------------------------------------------------------
# samples loop: 50 Hz (20 ms) GPU power ring buffer via nvmlDeviceGetSamples
# ----------------------------------------------------------------------------------------------


def samples_loop(gpus: list[int], hz: float, out_dir: str, flush_s: float, stop):
    """
    Drain ``nvmlDeviceGetSamples(..., NVML_TOTAL_POWER_SAMPLES, last_ts)`` at ``hz`` (default 2 Hz,
    well within the ~2.36 s / 119-sample driver ring buffer on H100 and B300).

    Each received 20 ms sample carries its NVML wall timestamp (``sample_ts_us``), mapped onto the
    node's ``CLOCK_MONOTONIC`` using paired wall/monotonic timestamps around each drain, plus
    ``drain_n_new`` so any ring-buffer overflow (>=119 samples) is detectable offline. If the GPU
    does not support ``NVML_TOTAL_POWER_SAMPLES``, the loop logs once and idles cleanly.
    """
    import pynvml as N

    def setup():
        N.nvmlInit()
        handles = {g: N.nvmlDeviceGetHandleByIndex(g) for g in gpus}
        last_ts = dict.fromkeys(gpus, 0)
        supported = {}
        for g, h in handles.items():
            try:
                _, pairs = U.read_samples(h, N.NVML_TOTAL_POWER_SAMPLES, 0)
                supported[g] = True
                # Anchor last_ts to the current newest sample so we start clean from loop start.
                if pairs:
                    last_ts[g] = pairs[-1][0]
            except N.NVMLError as e:
                log(f"samples-g{g}: NVML_TOTAL_POWER_SAMPLES unavailable ({e}); idling")
                supported[g] = False
        return {"handles": handles, "last_ts": last_ts, "supported": supported}

    def sample(state, writer, t_mono, t_wall):
        del t_mono, t_wall
        for gpu, h in state["handles"].items():
            if not state["supported"][gpu]:
                continue
            t0 = time.monotonic_ns()
            tw0 = time.time_ns()
            _, pairs = U.read_samples(h, N.NVML_TOTAL_POWER_SAMPLES, state["last_ts"][gpu])
            t1 = time.monotonic_ns()
            tw1 = time.time_ns()
            if not pairs:
                continue
            offset_ns = ((tw0 + tw1) // 2) - ((t0 + t1) // 2)
            n_new = len(pairs)
            for ts_us, mw in pairs:
                wall_ns = ts_us * 1000
                writer.add(
                    {
                        "t_mono_ns": wall_ns - offset_ns,
                        "t_wall_ns": wall_ns,
                        "sample_ts_us": ts_us,
                        "drain_mono_ns": t0,
                        "drain_call_ms": (t1 - t0) / 1e6,
                        "drain_n_new": n_new,
                        "gpu": gpu,
                        "power_mw": mw,
                    }
                )
            state["last_ts"][gpu] = pairs[-1][0]

    _run_loop(_loop_name("samples", gpus), hz, Path(out_dir), flush_s, stop, setup, sample)


# ----------------------------------------------------------------------------------------------
# mid loop: throttle-time counters, clocks, and HBM memory power
# ----------------------------------------------------------------------------------------------

# Throttle counters that matter for power/thermal analysis are read at the mid rate; the rest
# (sync boost, low utilization, app/base clock policies) at the slow rate. HBM memory average
# power (scope=2, ~100 ms cadence on H100/B300) rides along in the same field-values call.
_MID_THROTTLE = {
    "throttle_power_ns",
    "throttle_thermal_ns",
    "throttle_board_limit_ns",
    "throttle_reliability_ns",
    "throttle_hw_power_brake_ns",
    "throttle_hw_thermal_ns",
    "throttle_sw_thermal_ns",
}
MID_FIELDS = [f for f in U.THROTTLE_FIELDS if f[0] in _MID_THROTTLE] + [U.FIELD_POWER_AVERAGE_MEM]
SLOW_FIELDS = [f for f in U.THROTTLE_FIELDS if f[0] not in _MID_THROTTLE] + U.SLOW_FIELDS


def _safe(N, fn, *args):
    try:
        return fn(*args)
    except N.NVMLError:
        return None


def mid_loop(gpus: list[int], hz: float, out_dir: str, flush_s: float, stop):
    import pynvml as N

    ids = U.field_ids(MID_FIELDS)

    def setup():
        N.nvmlInit()
        return {"handles": {g: N.nvmlDeviceGetHandleByIndex(g) for g in gpus}}

    def sample(state, writer, t_mono, t_wall):
        for gpu, h in state["handles"].items():
            t = time.monotonic_ns()
            row = {"t_mono_ns": t, "t_wall_ns": t_wall + (t - t_mono), "gpu": gpu}
            for (name, _, _), fv in zip(MID_FIELDS, N.nvmlDeviceGetFieldValues(h, ids)):
                row[name] = U.decode(fv)
            row["sm_clock_mhz"] = _safe(N, N.nvmlDeviceGetClockInfo, h, N.NVML_CLOCK_SM)
            row["clock_event_reasons"] = _safe(N, N.nvmlDeviceGetCurrentClocksEventReasons, h)
            row["pstate"] = _safe(N, N.nvmlDeviceGetPerformanceState, h)
            row["t_call_end_mono_ns"] = time.monotonic_ns()
            writer.add(row)

    _run_loop(_loop_name("mid", gpus), hz, Path(out_dir), flush_s, stop, setup, sample)


# ----------------------------------------------------------------------------------------------
# gpm loop: dedicated GPU Performance Monitoring (SM/tensor/precision/DRAM-BW/NVLink/PCIe)
# ----------------------------------------------------------------------------------------------


def gpm_loop(gpus: list[int], hz: float, out_dir: str, flush_s: float, stop):
    import pynvml as N

    def setup():
        N.nvmlInit()
        handles = {g: N.nvmlDeviceGetHandleByIndex(g) for g in gpus}
        gpm = {}
        for g, h in handles.items():
            try:
                gpm[g] = U.GpmReader(h)
            except N.NVMLError as e:
                log(f"gpm-g{g}: GPM unavailable ({e}); idling")
                gpm[g] = None
        return {"handles": handles, "gpm": gpm}

    def sample(state, writer, t_mono, t_wall):
        for gpu in state["handles"]:
            reader = state["gpm"][gpu]
            if reader is None:
                continue
            t = time.monotonic_ns()
            t0 = t
            vals = None
            try:
                vals = reader.sample()
            except N.NVMLError:
                vals = None
            t1 = time.monotonic_ns()
            row = {
                "t_mono_ns": t,
                "t_wall_ns": t_wall + (t - t_mono),
                "gpu": gpu,
                "gpm_calls_ms": (t1 - t0) / 1e6,
            }
            for i, (name, _) in enumerate(U.GPM_METRICS):
                row[name] = None if vals is None else vals[i]
            writer.add(row)

    def teardown(state):
        for reader in state["gpm"].values():
            if reader is not None:
                reader.close()

    _run_loop(_loop_name("gpm", gpus), hz, Path(out_dir), flush_s, stop, setup, sample, teardown=teardown)


# ----------------------------------------------------------------------------------------------
# slow loop: temperatures, VRAM, mem clock, utilization, EDPp, T_limit, PCIe link/replays
# ----------------------------------------------------------------------------------------------


def slow_loop(gpus: list[int], hz: float, out_dir: str, flush_s: float, stop):
    import pynvml as N

    ids = U.field_ids(SLOW_FIELDS)

    def setup():
        N.nvmlInit()
        return {"handles": {g: N.nvmlDeviceGetHandleByIndex(g) for g in gpus}}

    def sample(state, writer, t_mono, t_wall):
        for gpu, h in state["handles"].items():
            t = time.monotonic_ns()
            row = {"t_mono_ns": t, "t_wall_ns": t_wall + (t - t_mono), "gpu": gpu}
            t0 = time.monotonic_ns()
            for (name, _, _), fv in zip(SLOW_FIELDS, N.nvmlDeviceGetFieldValues(h, ids)):
                row[name] = U.decode(fv)
            t1 = time.monotonic_ns()
            row["mem_clock_mhz"] = _safe(N, N.nvmlDeviceGetClockInfo, h, N.NVML_CLOCK_MEM)
            row["gpu_temp_c"] = _safe(N, N.nvmlDeviceGetTemperature, h, N.NVML_TEMPERATURE_GPU)
            mem = _safe(N, N.nvmlDeviceGetMemoryInfo, h)
            row["mem_used_bytes"] = None if mem is None else mem.used
            util = _safe(N, N.nvmlDeviceGetUtilizationRates, h)
            row["util_gpu_pct"] = None if util is None else util.gpu
            row["util_mem_pct"] = None if util is None else util.memory
            row["pcie_link_gen"] = _safe(N, N.nvmlDeviceGetCurrPcieLinkGeneration, h)
            row["pcie_link_width"] = _safe(N, N.nvmlDeviceGetCurrPcieLinkWidth, h)
            t2 = time.monotonic_ns()
            row["fields_call_ms"] = (t1 - t0) / 1e6
            row["device_calls_ms"] = (t2 - t1) / 1e6
            writer.add(row)

    _run_loop(_loop_name("slow", gpus), hz, Path(out_dir), flush_s, stop, setup, sample)


# ----------------------------------------------------------------------------------------------
# host loop: /proc and sysfs counters, stored in long format
# ----------------------------------------------------------------------------------------------


def _readable(path: str) -> bool:
    try:
        with open(path) as f:
            f.read()
        return True
    except OSError:
        return False


def _active_ib_ports() -> list[tuple[str, str, str]]:
    """Return ``[(dev, port, port_dir), ...]`` for active InfiniBand ports (or all if state unreadable)."""
    active, fallback = [], []
    for d in sorted(glob.glob("/sys/class/infiniband/*/ports/*")):
        parts = d.split("/")
        dev, port = parts[4], parts[6]
        fallback.append((dev, port, d))
        try:
            with open(f"{d}/state") as f:
                if "ACTIVE" in f.read():
                    active.append((dev, port, d))
        except OSError:
            pass
    return active or fallback


def _host_sources() -> dict[str, str]:
    """Fast sysfs counters: active-port IB data + congestion wait, and RAPL energy when visible."""
    sources = {}
    for dev, port, d in _active_ib_ports():
        for name in ("port_xmit_data", "port_rcv_data", "port_xmit_wait"):
            p = f"{d}/counters/{name}"
            if _readable(p):
                sources[f"ib:{dev}:{port}:{name}"] = p
    for p in sorted(glob.glob("/sys/class/powercap/*/energy_uj")):
        if _readable(p):
            sources[f"rapl:{p.split('/')[-2]}"] = p
    return sources


def _ib_slow_sources() -> dict[str, str]:
    """1 Hz IB packet, discard, and hardware error/ECN counters on active ports."""
    sources = {}
    for dev, port, d in _active_ib_ports():
        for sub, names in (
            ("counters", ("port_xmit_packets", "port_rcv_packets", "port_xmit_discards", "port_rcv_errors")),
            (
                "hw_counters",
                (
                    "out_of_buffer",
                    "local_ack_timeout_err",
                    "implied_nak_seq_err",
                    "duplicate_request",
                    "np_ecn_marked_roce_packets",
                    "rp_cnp_handled",
                ),
            ),
        ):
            for name in names:
                p = f"{d}/{sub}/{name}"
                if _readable(p):
                    sources[f"ib:{dev}:{port}:{name}"] = p
    return sources


def _read_cpufreq_khz() -> tuple[int, int] | None:
    """Return ``(median_khz, max_khz)`` across CPUs from cpufreq sysfs or ``/proc/cpuinfo``."""
    vals = []
    for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"):
        try:
            with open(p) as f:
                vals.append(int(f.read().strip()))
        except (OSError, ValueError):
            pass
    if not vals:
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("cpu MHz"):
                        vals.append(int(float(line.split(":", 1)[1].strip()) * 1000))
        except (OSError, ValueError):
            pass
    if not vals:
        return None
    vals.sort()
    return vals[len(vals) // 2], vals[-1]


def _temp_sources() -> dict[str, str]:
    """hwmon temperature sensors (CPU packages/cores, NICs, NVMe), in millidegrees C."""
    sources = {}
    for d in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            with open(f"{d}/name") as f:
                name = f.read().strip()
        except OSError:
            continue
        for p in sorted(glob.glob(f"{d}/temp*_input")):
            label_path = p.replace("_input", "_label")
            label = p.split("/")[-1].replace("_input", "")
            try:
                with open(label_path) as f:
                    label = f.read().strip().replace(" ", "_")
            except OSError:
                pass
            if _readable(p):
                sources[f"temp:{d.split('/')[-1]}:{name}:{label}"] = p
    return sources


def _workload_pids() -> list[int]:
    """All processes in the container except this sampler (training ranks, data workers, ...)."""
    pids = []
    for d in glob.glob("/proc/[0-9]*"):
        try:
            with open(f"{d}/cmdline", "rb") as f:
                cmd = f.read()
        except OSError:
            continue
        if cmd and b"power_sampler.py" not in cmd:
            pids.append(int(d.split("/")[-1]))
    return pids


def host_inventory() -> dict:
    """One-time record of which host-side sources are visible, to diagnose gaps."""
    ib_ports = {}
    ib_port_details = {}
    for d in sorted(glob.glob("/sys/class/infiniband/*/ports/*")):
        try:
            ib_ports[d] = sorted(os.listdir(d))
        except OSError as e:
            ib_ports[d] = f"ERROR: {e}"
        info = {}
        for attr in ("state", "rate", "link_layer", "phys_state"):
            try:
                with open(f"{d}/{attr}") as f:
                    info[attr] = f.read().strip()
            except OSError:
                pass
        if info:
            ib_port_details[d] = info
    cpu_model = None
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    mem_total_kb = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    mem_total_kb = int(line.split()[1])
                    break
    except (OSError, ValueError):
        pass
    return {
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count(),
        "mem_total_bytes": None if mem_total_kb is None else mem_total_kb * 1024,
        "kernel_release": platform.release(),
        "host_sources": sorted(_host_sources()),
        "ib_slow_sources": sorted(_ib_slow_sources()),
        "temp_sources": sorted(_temp_sources()),
        "powercap_entries": sorted(glob.glob("/sys/class/powercap/*")),
        "ib_port_entries": ib_ports,
        "ib_port_details": ib_port_details,
        "ipmi_devices": sorted(glob.glob("/dev/ipmi*")),
        "perfquery": shutil.which("perfquery"),
        "perfquery_output": _run_cmd(["perfquery"]) if shutil.which("perfquery") else None,
        "proc_io_readable": _readable(f"/proc/{os.getppid()}/io"),
        "cpufreq_readable": _read_cpufreq_khz() is not None,
        "mounts_masking_sys_count": len(_masked_sys_mounts()),
        "mounts_masking_sys_sample": _masked_sys_mounts()[:10],
    }


def _masked_sys_mounts() -> list[str]:
    """tmpfs mounts over parts of /sys, which is how container runtimes hide e.g. RAPL."""
    with open("/proc/mounts") as f:
        return [line.strip() for line in f if " /sys/" in line and "tmpfs" in line]


def _read_sysfs_group(items: list[tuple[str, str]]) -> list[tuple[str, int, int]]:
    out = []
    for key, path in items:
        try:
            with open(path) as f:
                val = int(f.read().strip())
            out.append((key, time.monotonic_ns(), val))
        except (OSError, ValueError):
            pass
    return out


def host_loop(hz: float, out_dir: str, flush_s: float, stop):
    """
    Fast host counters (default 50 Hz): active-port InfiniBand counters read in parallel across
    ports (so 8 ports finish in ~3-4 ms instead of ~25 ms), RAPL when visible, plus CPU jiffies,
    memory, network and disk. Each row carries its own read time (``t_read_mono_ns``).
    """
    mem_keys = {"MemTotal", "MemAvailable", "Cached", "Dirty", "Writeback", "Shmem"}

    def setup():
        sysfs = _host_sources()
        ib_groups_map: dict[str, list[tuple[str, str]]] = {}
        other_sysfs: list[tuple[str, str]] = []
        for k, p in sysfs.items():
            if k.startswith("ib:"):
                parts = k.split(":")
                port_key = f"{parts[1]}:{parts[2]}" if len(parts) >= 3 else k
                ib_groups_map.setdefault(port_key, []).append((k, p))
            else:
                other_sysfs.append((k, p))
        ib_groups = list(ib_groups_map.values())
        pool = ThreadPoolExecutor(max_workers=min(8, len(ib_groups))) if len(ib_groups) > 1 else None
        return {"ib_groups": ib_groups, "other_sysfs": other_sysfs, "pool": pool}

    def sample(state, writer, t_mono, t_wall):
        def add(key, value, t_read: int | None = None):
            writer.add(
                {
                    "t_mono_ns": t_mono,
                    "t_wall_ns": t_wall,
                    "t_read_mono_ns": time.monotonic_ns() if t_read is None else t_read,
                    "key": key,
                    "value": int(value),
                }
            )

        pool = state["pool"]
        ib_groups = state["ib_groups"]
        if pool is not None:
            futs = [pool.submit(_read_sysfs_group, grp) for grp in ib_groups]
            for fut in futs:
                for key, t_r, val in fut.result():
                    add(key, val, t_r)
        else:
            for grp in ib_groups:
                for key, t_r, val in _read_sysfs_group(grp):
                    add(key, val, t_r)

        for key, t_r, val in _read_sysfs_group(state["other_sysfs"]):
            add(key, val, t_r)
        with open("/proc/stat") as f:
            first = f.readline().split()[1:9]
            for name, v in zip(
                ["user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal"], first
            ):
                add(f"cpu:{name}_jiffies", v)
            for line in f:
                if line.startswith("ctxt "):
                    add("cpu:ctxt_switches", line.split()[1])
                elif line.startswith("intr "):
                    add("cpu:interrupts", line.split()[1])
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                if k in mem_keys:
                    add(f"mem:{k}_kb", v.split()[0])
        with open("/proc/net/dev") as f:
            for line in f.readlines()[2:]:
                iface, data = line.split(":", 1)
                iface = iface.strip()
                if iface == "lo":
                    continue
                cols = data.split()
                if cols[0] == "0" and cols[8] == "0":
                    continue
                add(f"net:{iface}:rx_bytes", cols[0])
                add(f"net:{iface}:tx_bytes", cols[8])
        with open("/proc/diskstats") as f:
            for line in f:
                cols = line.split()
                dev = cols[2]
                if dev.startswith(("loop", "ram")) or (cols[5] == "0" and cols[9] == "0"):
                    continue
                add(f"disk:{dev}:sectors_read", cols[5])
                add(f"disk:{dev}:sectors_written", cols[9])

    def teardown(state):
        if state["pool"] is not None:
            state["pool"].shutdown(wait=False)

    _run_loop("host", hz, Path(out_dir), flush_s, stop, setup, sample, teardown=teardown)


def host_io_loop(hz: float, out_dir: str, flush_s: float, stop):
    """
    Dedicated training-process Weka/storage I/O loop (default 10 Hz): summed ``/proc/<pid>/io``
    kept isolated from 1 Hz hwmon/IB-slow sysfs reads so I/O bursts are never stalled.
    """
    io_keys = ("rchar", "wchar", "read_bytes", "write_bytes")
    pid_refresh_every = max(1, int(round(2.0 * hz)))

    def setup():
        return {"pids": [], "tick": 0}

    def sample(state, writer, t_mono, t_wall):
        def add(key, value):
            writer.add(
                {
                    "t_mono_ns": t_mono,
                    "t_wall_ns": t_wall,
                    "t_read_mono_ns": time.monotonic_ns(),
                    "key": key,
                    "value": int(value),
                }
            )

        tick = state["tick"]
        state["tick"] += 1
        if tick % pid_refresh_every == 0:
            state["pids"] = _workload_pids()
        totals = dict.fromkeys(io_keys, 0)
        for pid in state["pids"]:
            try:
                with open(f"/proc/{pid}/io") as f:
                    for line in f:
                        k, v = line.split(":", 1)
                        if k in totals:
                            totals[k] += int(v)
            except (OSError, ValueError):
                pass
        for k, v in totals.items():
            add(f"procio:{k}", v)
        add("procio:num_pids", len(state["pids"]))

    _run_loop("host_io", hz, Path(out_dir), flush_s, stop, setup, sample)


def host_slow_loop(hz: float, out_dir: str, flush_s: float, stop):
    """
    1 Hz host thermal, IB error/ECN/packet, and CPU frequency counters.
    """

    def setup():
        return {"temps": _temp_sources(), "ib_slow": _ib_slow_sources()}

    def sample(state, writer, t_mono, t_wall):
        def add(key, value):
            writer.add(
                {
                    "t_mono_ns": t_mono,
                    "t_wall_ns": t_wall,
                    "t_read_mono_ns": time.monotonic_ns(),
                    "key": key,
                    "value": int(value),
                }
            )

        for key, path in state["temps"].items():
            try:
                with open(path) as f:
                    add(key, f.read().strip())
            except (OSError, ValueError):
                pass
        for key, path in state["ib_slow"].items():
            try:
                with open(path) as f:
                    add(key, f.read().strip())
            except (OSError, ValueError):
                pass
        freqs = _read_cpufreq_khz()
        if freqs is not None:
            add("cpufreq:median_khz", freqs[0])
            add("cpufreq:max_khz", freqs[1])

    _run_loop("host_slow", hz, Path(out_dir), flush_s, stop, setup, sample)


# ----------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------


def _run_cmd(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=60).stdout
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {e!r}"


def write_metadata(out_dir: Path, args: argparse.Namespace):
    import pynvml as N

    N.nvmlInit()
    gpus = []
    for i in range(N.nvmlDeviceGetCount()):
        h = N.nvmlDeviceGetHandleByIndex(i)
        g = {"index": i}
        for key, fn in [
            ("name", N.nvmlDeviceGetName),
            ("uuid", N.nvmlDeviceGetUUID),
            ("serial", N.nvmlDeviceGetSerial),
            ("power_limit_mw", N.nvmlDeviceGetPowerManagementLimit),
            ("enforced_power_limit_mw", N.nvmlDeviceGetEnforcedPowerLimit),
        ]:
            try:
                g[key] = fn(h)
            except N.NVMLError as e:
                g[key] = f"ERROR: {e}"
        try:
            g["pci_bus_id"] = N.nvmlDeviceGetPciInfo(h).busId
        except N.NVMLError as e:
            g["pci_bus_id"] = f"ERROR: {e}"
        try:
            g["power_smoothing_enabled"] = U.read_fields(h, [U.FIELD_POWER_SMOOTHING_ENABLED])[0]
        except N.NVMLError as e:
            g["power_smoothing_enabled"] = f"ERROR: {e}"
        gpus.append(g)
    meta = {
        "schema_version": SCHEMA_VERSION,
        "hostname": platform.node(),
        "node": os.environ.get("BEAKER_NODE_HOSTNAME"),
        "replica_rank": os.environ.get("BEAKER_REPLICA_RANK"),
        "host_inventory": host_inventory(),
        "start_mono_ns": time.monotonic_ns(),
        "start_wall_ns": time.time_ns(),
        "driver": N.nvmlSystemGetDriverVersion(),
        "args": vars(args),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "env": {
            k: v
            for k, v in os.environ.items()
            if k.startswith(("BEAKER_", "CUDA_"))
            and not any(s in k.upper() for s in ("TOKEN", "SECRET", "KEY", "PASSWORD"))
        },
        "gpus": gpus,
    }
    N.nvmlShutdown()
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    (out_dir / "nvidia-smi-q.txt").write_text(_run_cmd(["nvidia-smi", "-q"]))
    (out_dir / "nvidia-smi-topo.txt").write_text(_run_cmd(["nvidia-smi", "topo", "-m"]))
    if shutil.which("chronyc"):
        (out_dir / "chrony.txt").write_text(_run_cmd(["chronyc", "tracking"]))


class _SpoolSyncer:
    """
    Copies finalized Parquet/JSONL chunks from a fast local ``/tmp`` spool directory to the final
    network ``out_dir`` on a single background thread per node, avoiding multi-process Weka
    metadata storms and checkpoint-write stalls.
    """

    def __init__(self, spool_dir: Path, out_dir: Path, interval_s: float = 60.0):
        self.spool_dir = spool_dir
        self.out_dir = out_dir
        self.interval_s = max(5.0, float(interval_s))
        self._stop = threading.Event()
        self.synced_files = 0
        self.sync_errors = 0
        self._thread = threading.Thread(target=self._run, name="spool-syncer", daemon=True)
        self._thread.start()

    def sync_once(self) -> int:
        moved = 0
        if not self.spool_dir.exists():
            return 0
        for p in sorted(self.spool_dir.iterdir()):
            if not p.is_file():
                continue
            if p.suffix not in (".parquet", ".jsonl"):
                continue
            dst = self.out_dir / p.name
            tmp = self.out_dir / f".{p.name}.sync.tmp"
            try:
                shutil.copyfile(p, tmp)
                os.replace(tmp, dst)
                p.unlink(missing_ok=True)
                moved += 1
                self.synced_files += 1
            except Exception as e:  # noqa: BLE001
                self.sync_errors += 1
                log(f"spool-sync error on {p.name}: {e!r}")
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
        return moved

    def _run(self):
        while not self._stop.wait(self.interval_s):
            self.sync_once()

    def close(self):
        self._stop.set()
        self._thread.join(timeout=120.0)
        self.sync_once()
        try:
            shutil.rmtree(self.spool_dir, ignore_errors=True)
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path, default=None)
    # NVML calls on B300 block per GPU, so GPU loops run in one process per GPU.
    # ``samples`` drains the 50 Hz (20 ms) driver power ring buffer at 2 Hz; ``fast`` tracks the
    # 100 ms energy counter at 10 Hz; ``mid`` tracks SM clocks/throttling/HBM at 20 Hz; ``gpm``
    # reads dedicated GPM compute/NVLink/DRAM-BW at 5 Hz (10 Hz on H100); ``slow`` tracks 2 Hz
    # temps/VRAM/PCIe; ``host`` reads parallel IB + /proc at 25 Hz; ``host_io`` reads Weka procio
    # at 20 Hz; ``host_slow`` reads 1 Hz hwmon temps + IB errors/ECN + cpufreq.
    parser.add_argument("--samples-hz", type=float, default=2.0)
    parser.add_argument("--fast-hz", type=float, default=10.0)
    parser.add_argument("--mid-hz", type=float, default=20.0)
    parser.add_argument("--gpm-hz", type=float, default=5.0)
    parser.add_argument("--slow-hz", type=float, default=2.0)
    parser.add_argument("--host-hz", type=float, default=25.0)
    parser.add_argument("--host-io-hz", type=float, default=20.0)
    parser.add_argument("--host-slow-hz", type=float, default=1.0)
    parser.add_argument("--flush-s", type=float, default=60.0)
    parser.add_argument("--cooldown-s", type=float, default=120.0)
    parser.add_argument("--max-hours", type=float, default=12.0)
    parser.add_argument(
        "--local-spool",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write chunks locally under /tmp and sync to --out-dir on a single background thread.",
    )
    parser.add_argument("--num-cpus", type=int, default=8, help="Pin to the last N allowed CPUs.")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stop_file: Path = args.stop_file or (out_dir / "STOP")

    spool_syncer: _SpoolSyncer | None = None
    chunk_dir: Path = out_dir
    if args.local_spool:
        spool_dir = Path(f"/tmp/power_sampler_spool_{os.getpid()}")
        spool_dir.mkdir(parents=True, exist_ok=True)
        chunk_dir = spool_dir
        spool_syncer = _SpoolSyncer(spool_dir, out_dir, interval_s=max(30.0, args.flush_s))

    # Stay out of the training job's way: lowest-numbered CPUs are left to training processes.
    cpus = sorted(os.sched_getaffinity(0))[-args.num_cpus :]
    os.sched_setaffinity(0, cpus)
    os.nice(10)

    write_metadata(out_dir, args)
    log(
        f"writing to {out_dir} (chunks via {chunk_dir}, flush={args.flush_s:.0f}s), "
        f"pinned to CPUs {cpus}, stop file {stop_file}"
    )

    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    import pynvml as N

    N.nvmlInit()
    num_gpus = N.nvmlDeviceGetCount()
    N.nvmlShutdown()
    procs = []
    for target, hz in (
        (host_loop, args.host_hz),
        (host_io_loop, args.host_io_hz),
        (host_slow_loop, args.host_slow_hz),
    ):
        if hz > 0:
            procs.append(ctx.Process(target=target, args=(hz, str(chunk_dir), args.flush_s, stop)))
    for g in range(num_gpus):
        for target, hz in (
            (samples_loop, args.samples_hz),
            (fast_loop, args.fast_hz),
            (mid_loop, args.mid_hz),
            (gpm_loop, args.gpm_hz),
            (slow_loop, args.slow_hz),
        ):
            if hz > 0:
                procs.append(
                    ctx.Process(target=target, args=([g], hz, str(chunk_dir), args.flush_s, stop))
                )
    for p in procs:
        p.start()

    terminated = {"flag": False}

    def _on_term(signum, frame):
        del signum, frame
        terminated["flag"] = True

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)

    deadline = time.monotonic() + args.max_hours * 3600
    reason = "max_hours"
    logged_dead: set[int] = set()
    while time.monotonic() < deadline:
        if terminated["flag"]:
            reason = "signal"
            break
        if stop_file.exists():
            reason = "stop_file"
            log(f"stop file found, sampling {args.cooldown_s:.0f}s more for cool-down")
            t_end = time.monotonic() + args.cooldown_s
            while time.monotonic() < t_end and not terminated["flag"]:
                time.sleep(0.5)
            break
        dead = [p for p in procs if not p.is_alive()]
        for p in dead:
            if p.pid not in logged_dead:
                logged_dead.add(p.pid)
                log(f"WARNING: sampling loop pid={p.pid} exited with code={p.exitcode}")
        if len(dead) > len(procs) // 2:
            reason = "majority_loops_died"
            log(f"majority of sampling loops died ({len(dead)}/{len(procs)}); stopping")
            break
        time.sleep(0.5)

    stop.set()
    for p in procs:
        p.join(timeout=60)
    if spool_syncer is not None:
        spool_syncer.close()
        log(f"spool sync complete: synced={spool_syncer.synced_files} errors={spool_syncer.sync_errors}")
    (out_dir / "DONE").write_text(
        json.dumps(
            {
                "reason": reason,
                "t_wall_ns": time.time_ns(),
                "dead_loops": len(logged_dead),
                "synced_files": None if spool_syncer is None else spool_syncer.synced_files,
                "sync_errors": None if spool_syncer is None else spool_syncer.sync_errors,
            }
        )
    )
    log(f"done ({reason})")


if __name__ == "__main__":
    main()
