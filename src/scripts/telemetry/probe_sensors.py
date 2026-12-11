"""
Characterize the GPU power/telemetry sensors on a node, to decide how fast (and how) the
``power_sampler.py`` sidecar should poll them.

Run on a single node with all GPUs visible (no torchrun)::

    python src/scripts/telemetry/probe_sensors.py --out-dir /path/to/probe-output

Phases (each phase's failures are recorded and do not stop the probe):

1. ``inventory``: driver, GPUs, power limits, ``nvmlUnitGetCount`` (S-class check), exhaustive
   ``NVML_FI_*`` field sweep, all ``nvmlDeviceGetSamples`` sampling types, GPM support, DCGM/CUPTI
   availability, and host sources (``/proc``, InfiniBand, RAPL, ``hwmon`` voltage/current/power,
   ``/dev/i2c*``, ``/dev/ipmi*``, ``/proc/driver/nvidia``).
2. ``idle``: poll power/energy fields at max rate AND drain ``nvmlDeviceGetSamples`` at 2 Hz with
   the GPUs idle.
3. ``square_wave``: on every GPU (barrier-synchronized after CUDA init), run an 8 s step response
   plus square waves from 10 ms to 1000 ms period while polling field values at max rate AND
   draining ``nvmlDeviceGetSamples`` at 2 Hz. Both monotonic and wall timestamps are recorded so
   update period, averaging window, latency, and aliasing can be fitted offline for every signal.
4. ``samples_burst``: drain ``nvmlDeviceGetSamples`` at max rate (with no field-value poller
   contending) on GPUs 0–1 during a 200 ms square wave to measure exact ring-buffer arrival cadence
   (1 sample every 20 ms vs. batched updates) and driver latency.
5. ``gpm``: GPM metrics sampled at several intervals under load, to find the shortest usable
   interval.
6. ``overhead``: GEMM throughput and poller CPU cost with no poller vs. field pollers at several
   rates vs. ``nvmlDeviceGetSamples`` drained at 2 Hz.
7. ``host``: cost of reading the host-side sources.

Everything is written to ``--out-dir`` as ``.npz``/``.json``/``.txt``.
"""

from __future__ import annotations

import argparse
import ctypes.util
import glob
import json
import multiprocessing as mp
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

# Ensure sibling ``nvml_util`` imports cleanly regardless of cwd (including in spawned workers).
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import numpy as np

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

GEMM_N = 8192
# (label, on_ms, off_ms, duration_s); "step" is a single 8 s burst between idle periods.
SQUARE_WAVES = [
    ("sq10", 5, 5, 8.0),
    ("sq20", 10, 10, 10.0),
    ("sq30", 15, 15, 10.0),
    ("sq50", 25, 25, 12.0),
    ("sq100", 50, 50, 12.0),
    ("sq130", 65, 65, 12.0),
    ("sq200", 100, 100, 12.0),
    ("sq1000", 500, 500, 14.0),
]
STEP_IDLE_S = 5.0
STEP_ON_S = 8.0
OVERHEAD_MODES = ["0hz", "10hz", "50hz", "200hz", "maxhz", "samples_2hz"]
OVERHEAD_SECONDS = 20.0
GPM_INTERVALS_MS = [10, 25, 50, 100, 250, 1000]
SAMPLES_DRAIN_S = 0.5  # 2 Hz drain (buffer holds ~2.36 s on B300)


def log(msg: str):
    print(f"[probe {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# Phase 1: inventory
# ---------------------------------------------------------------------------------------------


def _try(fn, *args):
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {type(e).__name__}: {e}"


def _read_text(path: str, limit: int = 4096):
    try:
        with open(path) as f:
            return f.read(limit)
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {type(e).__name__}: {e}"


def _run(cmd: list[str], timeout: float = 60.0) -> str:
    try:
        p = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
        out = p.stdout
        if p.stderr:
            out += ("\n--- stderr ---\n" if out else "") + p.stderr
        return out
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {type(e).__name__}: {e}"


def _nvml_return_name(N, code: int) -> str:
    try:
        s = N.nvmlErrorString(code)
        return s.decode() if isinstance(s, bytes) else str(s)
    except Exception:  # noqa: BLE001
        return str(code)


def _probe_sample_types(N, U, handle) -> dict:
    """Test every ``NVML_*_SAMPLES`` enum exposed by pynvml on one GPU handle."""
    out = {}
    sample_consts = sorted(
        (name, getattr(N, name))
        for name in dir(N)
        if name.startswith("NVML_") and name.endswith("_SAMPLES") and isinstance(getattr(N, name), int)
    )
    for name, stype in sample_consts:
        t_wall_us = time.time_ns() // 1000
        try:
            val_type, pairs = U.read_samples(handle, stype, 0)
        except Exception as e:  # noqa: BLE001
            out[name] = {"id": stype, "ok": False, "error": f"{type(e).__name__}: {e}"}
            continue
        if not pairs:
            out[name] = {"id": stype, "ok": True, "val_type": val_type, "n_samples": 0}
            continue
        ts = np.asarray([p[0] for p in pairs], dtype=np.int64)
        vals = np.asarray([p[1] for p in pairs], dtype=np.float64)
        dt_ms = np.diff(ts) / 1e3 if len(ts) > 1 else np.array([])
        out[name] = {
            "id": stype,
            "ok": True,
            "val_type": val_type,
            "n_samples": len(pairs),
            "duration_s": float((ts[-1] - ts[0]) / 1e6) if len(ts) > 1 else 0.0,
            "dt_ms_median": float(np.median(dt_ms)) if len(dt_ms) else None,
            "dt_ms_min": float(np.min(dt_ms)) if len(dt_ms) else None,
            "dt_ms_max": float(np.max(dt_ms)) if len(dt_ms) else None,
            "val_min": float(np.min(vals)),
            "val_max": float(np.max(vals)),
            "n_distinct": int(len(np.unique(vals))),
            "first_ts_us": int(ts[0]),
            "last_ts_us": int(ts[-1]),
            "t_wall_us": int(t_wall_us),
            "wall_minus_last_ts_ms": float((t_wall_us - int(ts[-1])) / 1e3),
            "head": [[int(t), float(v)] for t, v in pairs[:10]],
        }
    return out


def _sweep_all_field_ids(N, U, handle) -> dict:
    """
    Sweep every ``NVML_FI_*`` constant in pynvml across scopes 0–2 (and 0xFFFFFFFF for NVLink).
    Records all fields that succeed plus all power/energy/voltage/current/clock/thermal fields
    even when unsupported/permission-denied.
    """
    interesting = (
        "POWER",
        "PWR",
        "ENERGY",
        "VOLT",
        "CURR",
        "RAIL",
        "SMOOTH",
        "EDPP",
        "MARGIN",
        "TEMP",
        "CLOCK",
        "PERF_POLICY",
    )
    fi_consts = sorted(
        (name, getattr(N, name))
        for name in dir(N)
        if name.startswith("NVML_FI_")
        and isinstance(getattr(N, name), int)
        and name != "NVML_FI_MAX"
    )
    results = {}
    for name, fid in fi_consts:
        scopes = [0, 1, 2]
        if "NVLINK" in name:
            scopes = [0, 0xFFFFFFFF]
        keep_always = any(tok in name for tok in interesting)
        for scope in scopes:
            try:
                fv = N.nvmlDeviceGetFieldValues(handle, [(fid, scope)])[0]
                rc = int(fv.nvmlReturn)
                if rc == N.NVML_SUCCESS or (keep_always and scope == 0):
                    results[f"{name}[scope={scope}]"] = {
                        "field_id": fid,
                        "scope": scope,
                        "return": rc,
                        "return_str": _nvml_return_name(N, rc),
                        "value": U.decode(fv),
                        "value_type": int(fv.valueType),
                        "timestamp_us": int(fv.timestamp),
                        "latency_us": int(fv.latencyUsec),
                    }
            except Exception as e:  # noqa: BLE001
                if keep_always and scope == 0:
                    results[f"{name}[scope={scope}]"] = {
                        "field_id": fid,
                        "scope": scope,
                        "error": f"{type(e).__name__}: {e}",
                    }
    return results


def _hwmon_inventory() -> dict:
    """Inspect all ``/sys/class/hwmon/hwmon*`` sensors (voltage, current, power, energy, temps)."""
    out = {}
    for d in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        chip = _read_text(f"{d}/name", 128).strip()
        entry: dict = {"chip": chip, "sensors": {}, "n_temp_sensors": len(glob.glob(f"{d}/temp*_input"))}
        for prefix in ("in", "curr", "power", "energy"):
            for p in sorted(glob.glob(f"{d}/{prefix}*_input")):
                base = Path(p).name.replace("_input", "")
                lbl_path = p.replace("_input", "_label")
                lbl = _read_text(lbl_path, 128).strip() if os.path.exists(lbl_path) else ""
                entry["sensors"][base] = {"label": lbl, "value": _read_text(p, 128).strip()}
        out[Path(d).name] = entry
    return out


def inventory(out_dir: Path):
    import nvml_util as U
    import pynvml as N
    import torch

    N.nvmlInit()
    unit_count = _try(N.nvmlUnitGetCount)
    units_info = []
    if isinstance(unit_count, int) and unit_count > 0:
        for ui in range(unit_count):
            uh = _try(N.nvmlUnitGetHandleByIndex, ui)
            psu = _try(N.nvmlUnitGetPsuInfo, uh) if not isinstance(uh, str) else uh
            units_info.append({"index": ui, "psu": repr(psu)})

    inv: dict = {
        "hostname": platform.node(),
        "node": os.environ.get("BEAKER_NODE_HOSTNAME"),
        "time": time.time(),
        "driver": _try(N.nvmlSystemGetDriverVersion),
        "nvml": _try(N.nvmlSystemGetNVMLVersion),
        "cuda_driver": _try(N.nvmlSystemGetCudaDriverVersion_v2),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "libcupti": ctypes.util.find_library("cupti") or sorted(glob.glob("/usr/local/cuda*/**/libcupti.so*", recursive=True))[:3],
        "dcgmi_path": shutil.which("dcgmi"),
        "cpu_count": os.cpu_count(),
        "sched_affinity": sorted(os.sched_getaffinity(0)),
        "env": {
            k: v for k, v in os.environ.items() if k.startswith(("BEAKER_", "CUDA_", "NVIDIA_"))
        },
        "nvml_unit_count": unit_count,
        "nvml_units": units_info,
        "nvml_power_api_methods": sorted(
            name
            for name in dir(N)
            if name.startswith("nvmlDeviceGet")
            and any(k in name for k in ("Power", "Energy", "Volt", "Curr", "Psu", "Sample", "Smooth", "Margin", "Thermal"))
        ),
        "gpus": [],
    }
    all_fields = (
        [U.FIELD_POWER_INSTANT, U.FIELD_POWER_AVERAGE, U.FIELD_ENERGY, U.FIELD_ENERGY_ALT]
        + U.THROTTLE_FIELDS
        + U.SLOW_FIELDS
        + [
            ("power_instant_module_mw", N.NVML_FI_DEV_POWER_INSTANT, 1),
            ("power_instant_memory_mw", N.NVML_FI_DEV_POWER_INSTANT, 2),
            ("power_average_module_mw", N.NVML_FI_DEV_POWER_AVERAGE, 1),
            ("power_average_memory_mw", N.NVML_FI_DEV_POWER_AVERAGE, 2),
        ]
    )
    for i in range(N.nvmlDeviceGetCount()):
        h = N.nvmlDeviceGetHandleByIndex(i)
        g: dict = {
            "index": i,
            "name": _try(N.nvmlDeviceGetName, h),
            "uuid": _try(N.nvmlDeviceGetUUID, h),
            "serial": _try(N.nvmlDeviceGetSerial, h),
            "pci_bus_id": _try(lambda d: N.nvmlDeviceGetPciInfo(d).busId, h),
            "power_limit_mw": _try(N.nvmlDeviceGetPowerManagementLimit, h),
            "enforced_power_limit_mw": _try(N.nvmlDeviceGetEnforcedPowerLimit, h),
            "power_limit_constraints_mw": _try(N.nvmlDeviceGetPowerManagementLimitConstraints, h),
            "power_usage_mw": _try(N.nvmlDeviceGetPowerUsage, h),
            "total_energy_mj": _try(N.nvmlDeviceGetTotalEnergyConsumption, h),
            "max_sm_clock": _try(N.nvmlDeviceGetMaxClockInfo, h, N.NVML_CLOCK_SM),
            "max_mem_clock": _try(N.nvmlDeviceGetMaxClockInfo, h, N.NVML_CLOCK_MEM),
            "clock_event_reasons": _try(N.nvmlDeviceGetCurrentClocksEventReasons, h),
            "perf_state": _try(N.nvmlDeviceGetPerformanceState, h),
            "temp_c": _try(N.nvmlDeviceGetTemperature, h, N.NVML_TEMPERATURE_GPU),
            "gpm_supported": _try(
                lambda d: bool(N.nvmlGpmQueryDeviceSupport(d).isSupportedDevice), h
            ),
            "fields": {},
        }
        for name, fid, scope in all_fields:
            try:
                fv = N.nvmlDeviceGetFieldValues(h, [(fid, scope)])[0]
                g["fields"][name] = {
                    "field_id": fid,
                    "scope": scope,
                    "return": int(fv.nvmlReturn),
                    "return_str": _nvml_return_name(N, int(fv.nvmlReturn)),
                    "value": U.decode(fv),
                    "timestamp_us": int(fv.timestamp),
                    "latency_us": int(fv.latencyUsec),
                }
            except Exception as e:  # noqa: BLE001
                g["fields"][name] = f"ERROR: {type(e).__name__}: {e}"
        if i == 0:
            inv["samples_gpu0"] = _probe_sample_types(N, U, h)
            inv["all_field_sweep_gpu0"] = _sweep_all_field_ids(N, U, h)
        else:
            # Verify total & module power samples on every GPU.
            g["total_power_samples"] = _try(
                lambda d: len(U.read_samples(d, N.NVML_TOTAL_POWER_SAMPLES, 0)[1]), h
            )
        inv["gpus"].append(g)
    N.nvmlShutdown()

    # Host-side and kernel-driver sources.
    ib = {}
    for p in (
        sorted(glob.glob("/sys/class/infiniband/*/ports/*/counters/port_xmit_data"))
        + sorted(glob.glob("/sys/class/infiniband/*/ports/*/hw_counters/*"))[:5]
    ):
        ib[p] = _read_text(p, 64).strip()
    inv["infiniband"] = ib
    inv["rapl"] = {
        p: _read_text(p, 64).strip() for p in sorted(glob.glob("/sys/class/powercap/*/energy_uj"))
    }
    inv["hwmon_power"] = {
        p: _read_text(p, 64).strip()
        for p in sorted(glob.glob("/sys/class/hwmon/hwmon*/power*_input"))
    }
    inv["hwmon_all"] = _hwmon_inventory()
    inv["dev_i2c"] = sorted(glob.glob("/dev/i2c*"))
    inv["dev_ipmi"] = sorted(glob.glob("/dev/ipmi*"))
    inv["dev_nvidia"] = sorted(glob.glob("/dev/nvidia*"))
    proc_nv = {}
    for d in sorted(glob.glob("/proc/driver/nvidia/gpus/*")):
        files = sorted(os.listdir(d)) if os.path.isdir(d) else []
        proc_nv[d] = {
            "files": files,
            "power": _read_text(f"{d}/power", 1024) if "power" in files else None,
            "information": _read_text(f"{d}/information", 1024) if "information" in files else None,
        }
    inv["proc_driver_nvidia_gpus"] = proc_nv
    inv["mounts_masking_sys"] = [
        line.strip()
        for line in _read_text("/proc/mounts", 65536).splitlines()
        if " /sys/" in line and "tmpfs" in line
    ]
    inv["proc_stat_head"] = _read_text("/proc/stat", 400)
    inv["proc_net_dev"] = _read_text("/proc/net/dev", 4096)
    (out_dir / "inventory.json").write_text(json.dumps(inv, indent=2, default=str))

    cmds = [
        ("nvidia-smi-q.txt", ["nvidia-smi", "-q"]),
        ("nvidia-smi-power.txt", ["nvidia-smi", "-q", "-d", "VOLTAGE,POWER,CLOCK,PERFORMANCE"]),
        ("nvidia-smi-dmon.txt", ["nvidia-smi", "dmon", "-s", "pucvmt", "-c", "3"]),
        ("nvidia-smi-topo.txt", ["nvidia-smi", "topo", "-m"]),
        ("lscpu.txt", ["lscpu"]),
        ("chrony.txt", ["chronyc", "tracking"]),
        ("timedatectl.txt", ["timedatectl"]),
        ("ibstat.txt", ["ibstat"]),
    ]
    if shutil.which("dcgmi"):
        cmds += [
            ("dcgmi-discovery.txt", ["dcgmi", "discovery", "-l"]),
            ("dcgmi-dmon.txt", ["dcgmi", "dmon", "-e", "155,156,157,1001,1002,1003", "-c", "2"]),
        ]
    for name, cmd in cmds:
        (out_dir / name).write_text(_run(cmd))

    tp = inv.get("samples_gpu0", {}).get("NVML_TOTAL_POWER_SAMPLES", {})
    log(
        f"inventory: {len(inv['gpus'])} GPUs, units={unit_count}, "
        f"TOTAL_POWER_SAMPLES ok={tp.get('ok')} n={tp.get('n_samples')} dt_med={tp.get('dt_ms_median')}ms, "
        f"IB={len(ib)}, RAPL={len(inv['rapl'])}"
    )


# ---------------------------------------------------------------------------------------------
# Pollers and loaders (run in their own processes)
# ---------------------------------------------------------------------------------------------


def poller(gpu: int, out_path: str, stop, rate_hz: float, with_clocks: bool, ready):
    """Poll power/energy (and optionally clocks/throttle counters) until ``stop`` is set."""
    import nvml_util as U
    import pynvml as N

    N.nvmlInit()
    h = N.nvmlDeviceGetHandleByIndex(gpu)
    fast = [
        U.FIELD_POWER_INSTANT,
        U.FIELD_POWER_AVERAGE,
        U.FIELD_ENERGY,
        U.FIELD_POWER_AVERAGE_MEM,
        U.FIELD_ENERGY_ALT,
    ]
    if with_clocks:
        fast = fast + [U.THROTTLE_FIELDS[0], U.THROTTLE_FIELDS[3]]
    ids = U.field_ids(fast)
    t_list, t_start_list, t_end_list, t_wall_list, nvml_ts, vals, clocks = [], [], [], [], [], [], []
    period_ns = int(1e9 / rate_hz) if rate_hz > 0 else 0
    ready.set()
    next_t = time.monotonic_ns()
    while not stop.is_set():
        t0 = time.monotonic_ns()
        tw = time.time_ns()
        fvs = N.nvmlDeviceGetFieldValues(h, ids)
        t1 = time.monotonic_ns()
        t_list.append((t0 + t1) // 2)
        t_start_list.append(t0)
        t_end_list.append(t1)
        t_wall_list.append(tw)
        nvml_ts.append(int(fvs[0].timestamp))
        decoded = [U.decode(fv) for fv in fvs]
        vals.append([np.nan if v is None else v for v in decoded])
        if with_clocks:
            clocks.append(
                (
                    N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM),
                    N.nvmlDeviceGetCurrentClocksEventReasons(h),
                )
            )
        if period_ns:
            next_t += period_ns
            delay = next_t - time.monotonic_ns()
            if delay > 0:
                time.sleep(delay / 1e9)
            else:
                next_t = time.monotonic_ns()
    ru = resource.getrusage(resource.RUSAGE_SELF)
    np.savez(
        out_path,
        t_mono_ns=np.asarray(t_list, dtype=np.int64),
        t_call_start_ns=np.asarray(t_start_list, dtype=np.int64),
        t_call_end_ns=np.asarray(t_end_list, dtype=np.int64),
        t_wall_ns=np.asarray(t_wall_list, dtype=np.int64),
        nvml_timestamp_us=np.asarray(nvml_ts, dtype=np.int64),
        values=np.asarray(vals, dtype=np.float64),
        names=np.asarray([f[0] for f in fast]),
        clocks=np.asarray(clocks, dtype=np.int64) if clocks else np.zeros((0, 2), dtype=np.int64),
        cpu_user_s=ru.ru_utime,
        cpu_sys_s=ru.ru_stime,
    )
    N.nvmlShutdown()


def samples_poller(gpu: int, out_path: str, stop, drain_interval_s: float, ready):
    """
    Drain ``nvmlDeviceGetSamples(..., NVML_TOTAL_POWER_SAMPLES, last_ts)`` on one GPU.

    Records every received ``(sample_ts_us, sample_mw)`` plus per-drain monotonic/wall timestamps
    so ``sample_ts_us`` (wall clock) can be mapped onto ``CLOCK_MONOTONIC`` and arrival cadence /
    driver call latency can be measured directly.
    """
    import nvml_util as U
    import pynvml as N

    N.nvmlInit()
    h = N.nvmlDeviceGetHandleByIndex(gpu)
    sample_ts: list[int] = []
    sample_mw: list[float] = []
    drain_mono_start: list[int] = []
    drain_mono_end: list[int] = []
    drain_wall_start: list[int] = []
    drain_wall_end: list[int] = []
    drain_n_new: list[int] = []
    drain_newest_ts: list[int] = []
    last_ts = 0
    supported = True
    error_str = ""

    # Initial probe before signaling ready.
    try:
        t0 = time.monotonic_ns()
        tw0 = time.time_ns()
        _, pairs = U.read_samples(h, N.NVML_TOTAL_POWER_SAMPLES, 0)
        t1 = time.monotonic_ns()
        tw1 = time.time_ns()
        if pairs:
            last_ts = pairs[-1][0]
            for ts, val in pairs:
                sample_ts.append(ts)
                sample_mw.append(val)
        drain_mono_start.append(t0)
        drain_mono_end.append(t1)
        drain_wall_start.append(tw0)
        drain_wall_end.append(tw1)
        drain_n_new.append(len(pairs))
        drain_newest_ts.append(last_ts)
    except Exception as e:  # noqa: BLE001
        supported = False
        error_str = f"{type(e).__name__}: {e}"

    ready.set()
    # Floor at 1 ms even in "max-rate" burst mode so empty NotFound drains can't spin millions of rows.
    period_ns = int(drain_interval_s * 1e9) if drain_interval_s > 0 else 1_000_000
    next_t = time.monotonic_ns() + period_ns
    while supported and not stop.is_set():
        if period_ns:
            delay = next_t - time.monotonic_ns()
            if delay > 0:
                stop.wait(delay / 1e9)
                if stop.is_set():
                    break
            next_t += period_ns
            if next_t < time.monotonic_ns():
                next_t = time.monotonic_ns()
        t0 = time.monotonic_ns()
        tw0 = time.time_ns()
        try:
            _, pairs = U.read_samples(h, N.NVML_TOTAL_POWER_SAMPLES, last_ts)
        except Exception as e:  # noqa: BLE001
            error_str = f"{type(e).__name__}: {e}"
            break
        t1 = time.monotonic_ns()
        tw1 = time.time_ns()
        if pairs:
            for ts, val in pairs:
                sample_ts.append(ts)
                sample_mw.append(val)
            last_ts = pairs[-1][0]
        drain_mono_start.append(t0)
        drain_mono_end.append(t1)
        drain_wall_start.append(tw0)
        drain_wall_end.append(tw1)
        drain_n_new.append(len(pairs))
        drain_newest_ts.append(last_ts)

    # One final drain on stop so we don't lose the last interval in the ring buffer.
    if supported:
        try:
            t0 = time.monotonic_ns()
            tw0 = time.time_ns()
            _, pairs = U.read_samples(h, N.NVML_TOTAL_POWER_SAMPLES, last_ts)
            t1 = time.monotonic_ns()
            tw1 = time.time_ns()
            if pairs:
                for ts, val in pairs:
                    sample_ts.append(ts)
                    sample_mw.append(val)
                last_ts = pairs[-1][0]
            drain_mono_start.append(t0)
            drain_mono_end.append(t1)
            drain_wall_start.append(tw0)
            drain_wall_end.append(tw1)
            drain_n_new.append(len(pairs))
            drain_newest_ts.append(last_ts)
        except Exception:  # noqa: BLE001
            pass

    ru = resource.getrusage(resource.RUSAGE_SELF)
    np.savez(
        out_path,
        supported=np.asarray(supported),
        error=np.asarray(error_str),
        sample_ts_us=np.asarray(sample_ts, dtype=np.int64),
        sample_mw=np.asarray(sample_mw, dtype=np.float64),
        drain_mono_start_ns=np.asarray(drain_mono_start, dtype=np.int64),
        drain_mono_end_ns=np.asarray(drain_mono_end, dtype=np.int64),
        drain_wall_start_ns=np.asarray(drain_wall_start, dtype=np.int64),
        drain_wall_end_ns=np.asarray(drain_wall_end, dtype=np.int64),
        drain_n_new=np.asarray(drain_n_new, dtype=np.int64),
        drain_newest_ts_us=np.asarray(drain_newest_ts, dtype=np.int64),
        cpu_user_s=ru.ru_utime,
        cpu_sys_s=ru.ru_stime,
    )
    N.nvmlShutdown()


def _gemm_setup(gpu: int):
    import torch

    torch.cuda.set_device(gpu)
    a = torch.randn(GEMM_N, GEMM_N, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(GEMM_N, GEMM_N, device="cuda", dtype=torch.bfloat16)
    for _ in range(20):
        a @ b
    torch.cuda.synchronize()
    return torch, a, b


def _burst(torch, a, b, until_ns: int) -> int:
    n = 0
    while time.monotonic_ns() < until_ns:
        _ = a @ b
        torch.cuda.synchronize()
        n += 1
    return n


def _sleep_until(t_ns: int):
    while True:
        d = t_ns - time.monotonic_ns()
        if d <= 0:
            return
        time.sleep(min(d / 1e9, 0.0005) if d < 2_000_000 else d / 1e9 - 0.001)


def square_wave_loader(gpu: int, out_path: str, ready_barrier, go_event, start_val, waves, with_step: bool):
    """Run an optional 8 s step response and square waves, recording exact on/off edges."""
    torch, a, b = _gemm_setup(gpu)
    ready_barrier.wait()
    go_event.wait()
    start_ns = start_val.value

    edges = []  # (label, on_start_mono_ns, on_end_mono_ns, on_start_wall_ns, on_end_wall_ns)
    _sleep_until(start_ns)
    if with_step:
        t = start_ns + int(STEP_IDLE_S * 1e9)
        _sleep_until(t)
        end = t + int(STEP_ON_S * 1e9)
        on0, on0_w = time.monotonic_ns(), time.time_ns()
        _burst(torch, a, b, end)
        on1, on1_w = time.monotonic_ns(), time.time_ns()
        edges.append(("step", on0, on1, on0_w, on1_w))
        _sleep_until(on1 + int(STEP_IDLE_S * 1e9))

    for label, on_ms, off_ms, dur_s in waves:
        t_end = time.monotonic_ns() + int(dur_s * 1e9)
        next_on = time.monotonic_ns()
        while next_on < t_end:
            _sleep_until(next_on)
            on0, on0_w = time.monotonic_ns(), time.time_ns()
            _burst(torch, a, b, on0 + int(on_ms * 1_000_000))
            on1, on1_w = time.monotonic_ns(), time.time_ns()
            edges.append((label, on0, on1, on0_w, on1_w))
            next_on = on0 + int((on_ms + off_ms) * 1_000_000)
        _sleep_until(time.monotonic_ns() + 2_000_000_000)  # 2 s idle between patterns

    np.savez(
        out_path,
        labels=np.asarray([e[0] for e in edges]),
        on_start_ns=np.asarray([e[1] for e in edges], dtype=np.int64),
        on_end_ns=np.asarray([e[2] for e in edges], dtype=np.int64),
        on_start_wall_ns=np.asarray([e[3] for e in edges], dtype=np.int64),
        on_end_wall_ns=np.asarray([e[4] for e in edges], dtype=np.int64),
    )


def steady_loader(gpu: int, seconds: float, ready_barrier, go_event, result_q):
    """Run back-to-back GEMMs for ``seconds`` and report achieved TFLOP/s."""
    torch, a, b = _gemm_setup(gpu)
    ready_barrier.wait()
    go_event.wait()
    start = time.monotonic_ns()
    n = _burst(torch, a, b, start + int(seconds * 1e9))
    dt = (time.monotonic_ns() - start) / 1e9
    result_q.put((gpu, n * 2 * GEMM_N**3 / dt / 1e12))


# ---------------------------------------------------------------------------------------------
# Phases 2-7
# ---------------------------------------------------------------------------------------------


def _start_pollers(ctx, gpus, out_dir: Path, tag: str, rate_hz: float, with_clocks: bool):
    stop = ctx.Event()
    procs, readies = [], []
    for g in gpus:
        ready = ctx.Event()
        p = ctx.Process(
            target=poller,
            args=(g, str(out_dir / f"{tag}_gpu{g}.npz"), stop, rate_hz, with_clocks, ready),
        )
        p.start()
        procs.append(p)
        readies.append(ready)
    for r in readies:
        r.wait(60)
    return stop, procs


def _start_samples_pollers(ctx, gpus, out_dir: Path, tag: str, drain_interval_s: float):
    stop = ctx.Event()
    procs, readies = [], []
    for g in gpus:
        ready = ctx.Event()
        p = ctx.Process(
            target=samples_poller,
            args=(g, str(out_dir / f"{tag}_gpu{g}.npz"), stop, drain_interval_s, ready),
        )
        p.start()
        procs.append(p)
        readies.append(ready)
    for r in readies:
        r.wait(60)
    return stop, procs


def phase_idle(ctx, gpus, out_dir: Path):
    stop_f, procs_f = _start_pollers(ctx, gpus, out_dir, "idle", -1, True)
    stop_s, procs_s = _start_samples_pollers(ctx, gpus, out_dir, "idle_samples", SAMPLES_DRAIN_S)
    time.sleep(12.0)
    stop_f.set()
    stop_s.set()
    for p in procs_f + procs_s:
        p.join()


def phase_square_wave(ctx, gpus, out_dir: Path):
    ready_barrier = ctx.Barrier(len(gpus) + 1)
    go_event = ctx.Event()
    start_val = ctx.Value("q", 0)
    loaders = [
        ctx.Process(
            target=square_wave_loader,
            args=(
                g,
                str(out_dir / f"square_sched_gpu{g}.npz"),
                ready_barrier,
                go_event,
                start_val,
                SQUARE_WAVES,
                True,
            ),
        )
        for g in gpus
    ]
    for p in loaders:
        p.start()
    log("square_wave: waiting for CUDA init on all GPUs ...")
    ready_barrier.wait()
    # Start pollers right after CUDA init so idle baseline is clean and un-truncated.
    stop_f, polls_f = _start_pollers(ctx, gpus, out_dir, "square_poll", -1, True)
    stop_s, polls_s = _start_samples_pollers(ctx, gpus, out_dir, "square_samples", SAMPLES_DRAIN_S)
    start_val.value = time.monotonic_ns() + 2_000_000_000
    go_event.set()
    log("square_wave: synchronized schedule started")
    for p in loaders:
        p.join()
    time.sleep(3.0)
    stop_f.set()
    stop_s.set()
    for p in polls_f + polls_s:
        p.join()


def phase_samples_burst(ctx, gpus, out_dir: Path):
    """Drain ``nvmlDeviceGetSamples`` as fast as possible on GPUs 0–1 with no field poller."""
    probe_gpus = gpus[: min(2, len(gpus))]
    ready_barrier = ctx.Barrier(len(gpus) + 1)
    go_event = ctx.Event()
    start_val = ctx.Value("q", 0)
    waves = [("sq200", 100, 100, 10.0), ("sq50", 25, 25, 8.0)]
    loaders = [
        ctx.Process(
            target=square_wave_loader,
            args=(
                g,
                str(out_dir / f"samples_burst_sched_gpu{g}.npz"),
                ready_barrier,
                go_event,
                start_val,
                waves,
                False,
            ),
        )
        for g in gpus
    ]
    for p in loaders:
        p.start()
    ready_barrier.wait()
    stop_s, polls_s = _start_samples_pollers(ctx, probe_gpus, out_dir, "samples_burst", 0.0)
    start_val.value = time.monotonic_ns() + 1_000_000_000
    go_event.set()
    for p in loaders:
        p.join()
    time.sleep(1.0)
    stop_s.set()
    for p in polls_s:
        p.join()


def gpm_worker(gpu: int, out_path: str):
    import nvml_util as U
    import pynvml as N

    torch, a, b = _gemm_setup(gpu)
    N.nvmlInit()
    h = N.nvmlDeviceGetHandleByIndex(gpu)
    reader = U.GpmReader(h)
    rows = []
    if reader.supported:
        stream = torch.cuda.Stream()
        for interval_ms in GPM_INTERVALS_MS:
            reader.sample()
            t_end = time.monotonic_ns() + 3_000_000_000
            while time.monotonic_ns() < t_end:
                with torch.cuda.stream(stream):
                    for _ in range(max(1, interval_ms // 2)):
                        _ = a @ b
                time.sleep(interval_ms / 1000)
                try:
                    vals = reader.sample()
                except Exception as e:  # noqa: BLE001
                    rows.append([interval_ms, time.monotonic_ns(), str(e)])
                    continue
                rows.append([interval_ms, time.monotonic_ns(), vals])
            torch.cuda.synchronize()
    reader.close()
    N.nvmlShutdown()
    Path(out_path).write_text(
        json.dumps(
            {"supported": reader.supported, "metrics": [m[0] for m in U.GPM_METRICS], "rows": rows}
        )
    )


def phase_gpm(ctx, gpus, out_dir: Path):
    procs = [
        ctx.Process(target=gpm_worker, args=(g, str(out_dir / f"gpm_gpu{g}.json"))) for g in gpus
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()


def phase_overhead(ctx, gpus, out_dir: Path):
    results = {}
    for mode in OVERHEAD_MODES:
        tag = f"overhead_{mode}"
        ready_barrier = ctx.Barrier(len(gpus) + 1)
        go_event = ctx.Event()
        q = ctx.Queue()
        loaders = [
            ctx.Process(target=steady_loader, args=(g, OVERHEAD_SECONDS, ready_barrier, go_event, q))
            for g in gpus
        ]
        for p in loaders:
            p.start()
        ready_barrier.wait()
        stop, polls = (None, [])
        if mode == "samples_2hz":
            stop, polls = _start_samples_pollers(ctx, gpus, out_dir, tag, SAMPLES_DRAIN_S)
        elif mode != "0hz":
            rate = -1.0 if mode == "maxhz" else float(mode.replace("hz", ""))
            stop, polls = _start_pollers(ctx, gpus, out_dir, tag, rate, True)
        go_event.set()
        tflops = dict(q.get() for _ in loaders)
        for p in loaders:
            p.join()
        if stop is not None:
            stop.set()
            for p in polls:
                p.join()
        results[tag] = tflops
        log(f"{tag}: mean {np.mean(list(tflops.values())):.1f} TFLOP/s/GPU")
    (out_dir / "overhead.json").write_text(json.dumps(results, indent=2))


def phase_host(out_dir: Path):
    sources = {
        "proc_stat": ["/proc/stat"],
        "proc_meminfo": ["/proc/meminfo"],
        "proc_net_dev": ["/proc/net/dev"],
        "proc_diskstats": ["/proc/diskstats"],
        "ib_counters": sorted(glob.glob("/sys/class/infiniband/*/ports/*/counters/port_*_data")),
        "rapl": sorted(glob.glob("/sys/class/powercap/*/energy_uj")),
        "hwmon_power": sorted(glob.glob("/sys/class/hwmon/hwmon*/power*_input")),
        "hwmon_in_curr": sorted(
            glob.glob("/sys/class/hwmon/hwmon*/in*_input")
            + glob.glob("/sys/class/hwmon/hwmon*/curr*_input")
        ),
    }
    out = {}
    for name, paths in sources.items():
        if not paths:
            out[name] = {"n_files": 0}
            continue
        n_ok, t0 = 0, time.perf_counter()
        for _ in range(200):
            for p in paths:
                try:
                    with open(p, "rb") as f:
                        f.read()
                    n_ok += 1
                except OSError:
                    pass
        dt = time.perf_counter() - t0
        out[name] = {"n_files": len(paths), "ok_reads": n_ok, "us_per_sweep": dt / 200 * 1e6}
    (out_dir / "host_read_cost.json").write_text(json.dumps(out, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument(
        "--phases",
        default="inventory,idle,square_wave,samples_burst,gpm,overhead,host",
        help="Comma-separated.",
    )
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    import pynvml as N

    N.nvmlInit()
    gpus = list(range(N.nvmlDeviceGetCount()))
    N.nvmlShutdown()
    log(f"{len(gpus)} GPUs, writing to {out_dir}")

    ctx = mp.get_context("spawn")
    status = {}
    for phase in args.phases.split(","):
        t0 = time.time()
        log(f"phase {phase} ...")
        try:
            if phase == "inventory":
                inventory(out_dir)
            elif phase == "idle":
                phase_idle(ctx, gpus, out_dir)
            elif phase == "square_wave":
                phase_square_wave(ctx, gpus, out_dir)
            elif phase == "samples_burst":
                phase_samples_burst(ctx, gpus, out_dir)
            elif phase == "gpm":
                phase_gpm(ctx, gpus, out_dir)
            elif phase == "overhead":
                phase_overhead(ctx, gpus, out_dir)
            elif phase == "host":
                phase_host(out_dir)
            else:
                raise ValueError(f"unknown phase {phase}")
            status[phase] = {"ok": True, "seconds": time.time() - t0}
        except Exception:  # noqa: BLE001
            tb = traceback.format_exc()
            log(f"phase {phase} FAILED:\n{tb}")
            status[phase] = {"ok": False, "seconds": time.time() - t0, "error": tb}
        (out_dir / "status.json").write_text(json.dumps(status, indent=2))
    log(f"done: {json.dumps({k: v['ok'] for k, v in status.items()})}")


if __name__ == "__main__":
    main()
