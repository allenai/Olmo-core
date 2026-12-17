"""
Small helpers shared by the telemetry scripts in this directory (``probe_sensors.py`` and
``power_sampler.py``). Requires ``nvidia-ml-py``.
"""

from __future__ import annotations

import pynvml as N

# Power fields are read with the GPU power scope (as opposed to module or memory scope).
POWER_SCOPE_GPU = 0
POWER_SCOPE_MODULE = 1
POWER_SCOPE_MEMORY = 2

# (name, field id, scope id). Values are decoded by :func:`decode`.
FIELD_POWER_INSTANT = ("power_instant_mw", N.NVML_FI_DEV_POWER_INSTANT, POWER_SCOPE_GPU)
FIELD_POWER_AVERAGE = ("power_average_mw", N.NVML_FI_DEV_POWER_AVERAGE, POWER_SCOPE_GPU)
FIELD_POWER_AVERAGE_MEM = ("power_average_memory_mw", N.NVML_FI_DEV_POWER_AVERAGE, POWER_SCOPE_MEMORY)
FIELD_ENERGY = ("energy_mj", N.NVML_FI_DEV_TOTAL_ENERGY_CONSUMPTION, 0)
FIELD_ENERGY_ALT = ("energy_191_mj", getattr(N, "NVML_FI_DEV_ENERGY", 191), 0)
FIELD_POWER_SMOOTHING_ENABLED = (
    "power_smoothing_enabled",
    getattr(N, "NVML_FI_PWR_SMOOTHING_ENABLED", 251),
    0,
)

# Accumulated time (ns) during which clocks were held back by each policy. Differencing these
# gives the exact fraction of an interval spent throttled, with no sampling gaps.
THROTTLE_FIELDS = [
    ("throttle_power_ns", N.NVML_FI_DEV_PERF_POLICY_POWER, 0),
    ("throttle_thermal_ns", N.NVML_FI_DEV_PERF_POLICY_THERMAL, 0),
    ("throttle_sync_boost_ns", N.NVML_FI_DEV_PERF_POLICY_SYNC_BOOST, 0),
    ("throttle_board_limit_ns", N.NVML_FI_DEV_PERF_POLICY_BOARD_LIMIT, 0),
    ("throttle_low_util_ns", N.NVML_FI_DEV_PERF_POLICY_LOW_UTILIZATION, 0),
    ("throttle_reliability_ns", N.NVML_FI_DEV_PERF_POLICY_RELIABILITY, 0),
    ("throttle_app_clocks_ns", N.NVML_FI_DEV_PERF_POLICY_TOTAL_APP_CLOCKS, 0),
    ("throttle_base_clocks_ns", N.NVML_FI_DEV_PERF_POLICY_TOTAL_BASE_CLOCKS, 0),
    (
        "throttle_hw_power_brake_ns",
        getattr(N, "NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN", 271),
        0,
    ),
    (
        "throttle_hw_thermal_ns",
        getattr(N, "NVML_FI_DEV_CLOCKS_EVENT_REASON_HW_THERM_SLOWDOWN", 270),
        0,
    ),
    (
        "throttle_sw_thermal_ns",
        getattr(N, "NVML_FI_DEV_CLOCKS_EVENT_REASON_SW_THERM_SLOWDOWN", 269),
        0,
    ),
]

# Slowly changing per-GPU gauges queried in the 2 Hz slow loop.
# Note: static caps/smoothing flags live in metadata.json, and NVLink/PCIe throughput are read
# via GPM (removing NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_{TX,RX} with scope=0xFFFFFFFF cuts B300
# slow-loop NVML lock time from ~100 ms down to ~5 ms).
SLOW_FIELDS = [
    ("mem_temp_c", N.NVML_FI_DEV_MEMORY_TEMP, 0),
    ("pcie_replay_counter", getattr(N, "NVML_FI_DEV_PCIE_REPLAY_COUNTER", 94), 0),
    ("edpp_multiplier", getattr(N, "NVML_FI_DEV_EDPP_MULTIPLIER", 274), 0),
    ("temp_slowdown_tlimit_c", getattr(N, "NVML_FI_DEV_TEMPERATURE_SLOWDOWN_TLIMIT", 194), 0),
]

_OPTIONAL_GPM = [
    ("gpm_fp16_util", "NVML_GPM_METRIC_FP16_UTIL"),
    ("gpm_fp32_util", "NVML_GPM_METRIC_FP32_UTIL"),
    ("gpm_fp64_util", "NVML_GPM_METRIC_FP64_UTIL"),
    ("gpm_int_util", "NVML_GPM_METRIC_INTEGER_UTIL"),
    ("gpm_hmma_util", "NVML_GPM_METRIC_HMMA_UTIL"),
    ("gpm_imma_util", "NVML_GPM_METRIC_IMMA_UTIL"),
    ("gpm_fp8_util", "NVML_GPM_METRIC_FP8_UTIL"),
    ("gpm_graphics_util", "NVML_GPM_METRIC_GRAPHICS_UTIL"),
]

GPM_METRICS = [
    ("gpm_sm_util", N.NVML_GPM_METRIC_SM_UTIL),
    ("gpm_sm_occupancy", N.NVML_GPM_METRIC_SM_OCCUPANCY),
    ("gpm_tensor_util", N.NVML_GPM_METRIC_ANY_TENSOR_UTIL),
    ("gpm_dram_bw_util", N.NVML_GPM_METRIC_DRAM_BW_UTIL),
    ("gpm_pcie_tx_mibps", N.NVML_GPM_METRIC_PCIE_TX_PER_SEC),
    ("gpm_pcie_rx_mibps", N.NVML_GPM_METRIC_PCIE_RX_PER_SEC),
    ("gpm_nvlink_tx_mibps", N.NVML_GPM_METRIC_NVLINK_TOTAL_TX_PER_SEC),
    ("gpm_nvlink_rx_mibps", N.NVML_GPM_METRIC_NVLINK_TOTAL_RX_PER_SEC),
] + [(name, getattr(N, attr)) for name, attr in _OPTIONAL_GPM if hasattr(N, attr)]


def field_ids(fields):
    return [(fid, scope) for _, fid, scope in fields]


def decode(fv) -> float | None:
    """Decode one ``c_nvmlFieldValue_t``; returns ``None`` if the read failed."""
    if fv.nvmlReturn != N.NVML_SUCCESS:
        return None
    t = fv.valueType
    v = fv.value
    if t == N.NVML_VALUE_TYPE_DOUBLE:
        return float(v.dVal)
    if t == N.NVML_VALUE_TYPE_UNSIGNED_INT:
        return float(v.uiVal)
    if t == N.NVML_VALUE_TYPE_UNSIGNED_LONG:
        return float(v.ulVal)
    if t == N.NVML_VALUE_TYPE_UNSIGNED_LONG_LONG:
        return float(v.ullVal)
    if t == N.NVML_VALUE_TYPE_SIGNED_LONG_LONG:
        return float(v.sllVal)
    if t == N.NVML_VALUE_TYPE_SIGNED_INT:
        return float(v.siVal)
    if t == N.NVML_VALUE_TYPE_UNSIGNED_SHORT:
        return float(v.usVal)
    return None


def read_fields(handle, fields) -> list[float | None]:
    return [decode(fv) for fv in N.nvmlDeviceGetFieldValues(handle, field_ids(fields))]


def decode_value(value_type: int, v) -> float | None:
    """Decode one ``c_nvmlValue_t`` given its ``nvmlValueType_t``."""
    if value_type == N.NVML_VALUE_TYPE_DOUBLE:
        return float(v.dVal)
    if value_type == N.NVML_VALUE_TYPE_UNSIGNED_INT:
        return float(v.uiVal)
    if value_type == N.NVML_VALUE_TYPE_UNSIGNED_LONG:
        return float(v.ulVal)
    if value_type == N.NVML_VALUE_TYPE_UNSIGNED_LONG_LONG:
        return float(v.ullVal)
    if value_type == N.NVML_VALUE_TYPE_SIGNED_LONG_LONG:
        return float(v.sllVal)
    if value_type == N.NVML_VALUE_TYPE_SIGNED_INT:
        return float(v.siVal)
    if value_type == N.NVML_VALUE_TYPE_UNSIGNED_SHORT:
        return float(v.usVal)
    return None


def read_samples(handle, sampling_type: int, last_seen_ts_us: int = 0) -> tuple[int, list[tuple[int, float]]]:
    """
    Drain ``nvmlDeviceGetSamples`` for one sampling type.

    Returns ``(sample_val_type, [(timestamp_us, value), ...])`` sorted by timestamp, filtering out
    zero timestamps and anything at or before ``last_seen_ts_us``. Returns ``(-1, [])`` when no
    newer samples exist (``NVMLError_NotFound`` / ``NVMLError_NoData``). Raises other
    ``NVMLError``s (e.g. ``NVMLError_NotSupported``).
    """
    no_data = (N.NVMLError_NotFound, getattr(N, "NVMLError_NoData", N.NVMLError_NotFound))
    insuff = getattr(N, "NVMLError_InsufficientSize", None)
    val_type, samples = -1, ()
    for attempt in range(3):
        try:
            val_type, samples = N.nvmlDeviceGetSamples(handle, sampling_type, last_seen_ts_us)
            break
        except no_data:
            return -1, []
        except N.NVMLError as e:
            if insuff is not None and isinstance(e, insuff) and attempt < 2:
                continue
            raise
    out: list[tuple[int, float]] = []
    for s in samples:
        ts = int(s.timeStamp)
        if ts <= 0 or ts <= last_seen_ts_us:
            continue
        val = decode_value(int(val_type), s.sampleValue)
        if val is not None:
            out.append((ts, val))
    out.sort(key=lambda item: item[0])
    return int(val_type), out


class GpmReader:
    """
    Computes GPM metrics between consecutive calls to :meth:`sample`. Each value is the average
    over the interval since the previous call.
    """

    def __init__(self, handle, metrics=GPM_METRICS):
        self.handle = handle
        self.metrics = metrics
        self.supported = bool(N.nvmlGpmQueryDeviceSupport(handle).isSupportedDevice)
        self._samples = [N.nvmlGpmSampleAlloc(), N.nvmlGpmSampleAlloc()]
        self._have_prev = False
        self._cur = 0

    def sample(self) -> list[float | None] | None:
        if not self.supported:
            return None
        cur = self._samples[self._cur]
        N.nvmlGpmSampleGet(self.handle, cur)
        out = None
        if self._have_prev:
            prev = self._samples[1 - self._cur]
            mg = N.c_nvmlGpmMetricsGet_t()
            mg.version = N.NVML_GPM_METRICS_GET_VERSION
            mg.numMetrics = len(self.metrics)
            mg.sample1 = prev
            mg.sample2 = cur
            for i, (_, mid) in enumerate(self.metrics):
                mg.metrics[i].metricId = mid
            N.nvmlGpmMetricsGet(mg)
            out = [
                float(mg.metrics[i].value) if mg.metrics[i].nvmlReturn == N.NVML_SUCCESS else None
                for i in range(len(self.metrics))
            ]
        self._have_prev = True
        self._cur = 1 - self._cur
        return out

    def close(self):
        for s in self._samples:
            try:
                N.nvmlGpmSampleFree(s)
            except N.NVMLError:
                pass
