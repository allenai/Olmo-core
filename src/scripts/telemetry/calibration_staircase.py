"""
1-node (8-GPU) synthetic BF16 GEMM duty-cycle calibration staircase for Schema 6 power telemetry.

Steps all 8 GPUs synchronously through flat power plateaus:
    120s idle (0%) -> 90s 25% -> 90s 50% -> 90s 75% -> 120s 100% -> 120s idle (0%)

Uses a 10 ms PWM cycle (two full cycles per 20 ms NVML boxcar window) so 50 Hz GPU power,
1 s ACPI wall power (Jupiter), and 60 s DCMI wall power (Holmes) observe clean flat plateaus for
PSU efficiency curve calibration and chassis fan thermal time-constant (tau_fan) estimation.

Writes standard Schema 6 ``timeline/rank<R>.jsonl`` markers so the unified dataset exporter
processes calibration runs identically to OLMo training runs.

Launch on Beaker::

    python src/scripts/telemetry/calibration_staircase.py launch v7-calib-jupiter-1node ai2/jupiter-cirrascale-2
    python src/scripts/telemetry/calibration_staircase.py launch v7-calib-holmes-1node ai2/holmes
"""

from __future__ import annotations

import json
import os
import socket
import sys
import time
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

OUTPUT_ROOT = "/weka/oe-adapt-default/jacobm/olmo-energy-data"
WORKSPACE = "ai2/olmo3p5-training"
HOLMES_IMAGE = "akshitab/olmo-core-tch2130cu130-fa4-rma-2026-09-11"
JUPITER_IMAGE = "akshitab/olmo-core-tch2130cu129-sm80-2026-09-11"

PLATEAU_S = float(os.environ.get("POWER_CALIB_PLATEAU_S", "300.0"))

STAGES = [
    ("duty_0_pre", 0.00, PLATEAU_S),
    ("duty_25", 0.25, PLATEAU_S),
    ("duty_50", 0.50, PLATEAU_S),
    ("duty_75", 0.75, PLATEAU_S),
    ("duty_100", 1.00, PLATEAU_S),
    ("duty_0_post", 0.00, PLATEAU_S),
]


def _node_name() -> str:
    return os.environ.get("BEAKER_NODE_HOSTNAME") or socket.gethostname()


def _run_staircase(run_name: str) -> None:
    import torch
    import torch.distributed as dist

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    telem_root = Path(os.environ.get("POWER_TELEMETRY_DIR", f"{OUTPUT_ROOT}/runs/{run_name}/telemetry"))
    host_dir = telem_root / _node_name()
    tl_dir = host_dir / "timeline"
    tl_dir.mkdir(parents=True, exist_ok=True)
    tl_path = tl_dir / f"rank{rank}.jsonl"

    rows: list[dict] = []

    def mark(event: str, step: int = 0, **extra):
        rows.append(
            {
                "step": step,
                "event": event,
                "host_mono_ns": time.monotonic_ns(),
                "host_wall_ns": time.time_ns(),
                **extra,
            }
        )

    def flush():
        if not rows:
            return
        with open(tl_path, "a") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
        rows.clear()

    props = torch.cuda.get_device_properties(device)
    meta = {
        "schema_version": 7,
        "telemetry_mode": os.environ.get("POWER_TELEMETRY_MODE", "tier1"),
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "dp_world_size": world_size,
        "node": _node_name(),
        "replica_rank": os.environ.get("BEAKER_REPLICA_RANK", "0"),
        "container_hostname": socket.gethostname(),
        "gpu_name": props.name,
        "gpu_uuid": str(props.uuid),
        "gpu_total_mem_bytes": props.total_memory,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "model_family": "calibration_staircase",
        "num_nodes": 1,
        "max_steps": len(STAGES),
        "no_checkpoints": True,
        "stages": [{"label": lbl, "duty": d, "duration_s": s} for lbl, d, s in STAGES],
    }

    # Allocate BF16 matrices and calibrate single-GEMM latency for 10 ms PWM slots.
    n = 4096
    a = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=device, dtype=torch.bfloat16)
    out = torch.empty_like(a)
    for _ in range(20):
        torch.mm(a, b, out=out)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    n_bench = 100
    for _ in range(n_bench):
        torch.mm(a, b, out=out)
    torch.cuda.synchronize()
    mm_s = (time.perf_counter() - t0) / n_bench
    if rank == 0:
        print(f"[calib] {props.name} BF16 {n}x{n} mm = {mm_s * 1e3:.3f} ms", flush=True)

    # Larger matrix for 100% TDP saturation to minimize launch overhead.
    n_full = 8192
    a_full = torch.randn(n_full, n_full, device=device, dtype=torch.bfloat16)
    b_full = torch.randn(n_full, n_full, device=device, dtype=torch.bfloat16)
    out_full = torch.empty_like(a_full)
    torch.mm(a_full, b_full, out=out_full)
    torch.cuda.synchronize()

    dist.barrier()
    mark("train_start", step=0, **meta)
    for r_i in range(5):
        dist.barrier()
        mark("clock_sync", step=0, label="train_start", round=r_i)
    flush()

    period_s = 0.010  # 10 ms PWM -> 2 full cycles per 20 ms NVML sample
    for idx, (label, duty, duration_s) in enumerate(STAGES, start=1):
        dist.barrier()
        torch.cuda.synchronize()
        mark("step_start", step=idx, label=label, duty=duty, target_duration_s=duration_s)
        flush()
        if rank == 0:
            print(f"[calib] stage {idx}/{len(STAGES)}: {label} (duty={duty:.0%}, {duration_s:.0f}s)", flush=True)

        t_stage_end = time.monotonic() + duration_s
        if duty <= 0.0:
            while True:
                rem = t_stage_end - time.monotonic()
                if rem <= 0:
                    break
                time.sleep(min(0.25, rem))
        elif duty >= 1.0:
            while time.monotonic() < t_stage_end:
                for _ in range(8):
                    torch.mm(a_full, b_full, out=out_full)
                torch.cuda.synchronize()
        else:
            k_busy = max(1, int(round((duty * period_s) / max(mm_s, 1e-6))))
            next_slot = time.monotonic()
            while True:
                now = time.monotonic()
                if now >= t_stage_end:
                    break
                next_slot += period_s
                if next_slot < now:
                    next_slot = now + period_s
                for _ in range(k_busy):
                    torch.mm(a, b, out=out)
                torch.cuda.synchronize()
                rem = min(next_slot, t_stage_end) - time.monotonic()
                if rem > 0.0002:
                    time.sleep(rem)

        torch.cuda.synchronize()
        dist.barrier()
        mark("step_end", step=idx, label=label, duty=duty)
        flush()

    for r_i in range(5):
        dist.barrier()
        mark("clock_sync", step=len(STAGES), label="train_end", round=r_i)
    mark("train_end", step=len(STAGES))
    flush()

    dist.barrier()
    if local_rank == 0 and os.environ.get("POWER_POC_SIDECAR", "1") != "0":
        (host_dir / "STOP").write_text(str(time.time_ns()))
        deadline = time.monotonic() + 300.0
        while time.monotonic() < deadline and not (host_dir / "DONE").exists():
            time.sleep(1.0)
    dist.destroy_process_group()
    if rank == 0:
        print("[calib] completed cleanly.", flush=True)


def _launch(run_name: str, cluster: str, follow: bool = False) -> None:
    from timeline_callback import configure_launch_telemetry

    from olmo_core.launch.beaker import BeakerEnvVar, BeakerLaunchConfig, BeakerWekaBucket

    is_jupiter = "jupiter" in cluster.lower()
    image = os.environ.get("POWER_CALIB_BEAKER_IMAGE", JUPITER_IMAGE if is_jupiter else HOLMES_IMAGE)
    telemetry_dir = f"{OUTPUT_ROOT}/runs/{run_name}/telemetry"

    launch = BeakerLaunchConfig(
        name=f"{run_name}-calib",
        cmd=["src/scripts/telemetry/calibration_staircase.py", "run", run_name],
        torchrun=True,
        budget="ai2/oe-other",
        task_name="calib",
        workspace=WORKSPACE,
        beaker_image=image,
        num_nodes=1,
        num_gpus=8,
        shared_memory="10GiB",
        clusters=[cluster],
        shared_filesystem=True,
        priority="urgent",
        preemptible=False,
        min_runtime="1h",
        host_networking=True,
        weka_buckets=[
            BeakerWekaBucket("oe-training-default", "/weka/oe-training-default"),
            BeakerWekaBucket("oe-adapt-default", "/weka/oe-adapt-default"),
        ],
        env_vars=[
            BeakerEnvVar(name="OMP_NUM_THREADS", value="8"),
            BeakerEnvVar(name="POWER_CALIB_PLATEAU_S", value=str(PLATEAU_S)),
        ],
    )
    configure_launch_telemetry(launch, telemetry_dir, mode="tier1", exclude_broken_bmc=True)
    launch.launch(follow=follow)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} launch RUN_NAME CLUSTER | run RUN_NAME", file=sys.stderr)
        sys.exit(2)
    action = sys.argv[1]
    if action == "run":
        _run_staircase(sys.argv[2])
    elif action == "launch":
        if len(sys.argv) < 4:
            print(f"Usage: {sys.argv[0]} launch RUN_NAME CLUSTER [--follow]", file=sys.stderr)
            sys.exit(2)
        _launch(sys.argv[2], sys.argv[3], follow="--follow" in sys.argv[4:])
    else:
        raise ValueError(f"Unknown action: {action!r}")
