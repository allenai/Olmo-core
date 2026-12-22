"""
Beaker launcher for controlled multi-node fault-drop + idle cliff + checkpoint restart run.

Launch on Beaker::

    POWER_FAULT_SCRIPT=src/scripts/telemetry/run_fault_restart_32b.sh POWER_FAULT_NUM_NODES=8 \
        python src/scripts/telemetry/fault_restart_launch.py v9-olmo3-32b-fault-8n ai2/holmes
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from timeline_callback import configure_launch_telemetry

from olmo_core.internal.common import get_beaker_username
from olmo_core.launch.beaker import BeakerEnvSecret, BeakerEnvVar, BeakerLaunchConfig, BeakerWekaBucket

OUTPUT_ROOT = "/weka/oe-adapt-default/jacobm/olmo-energy-data"
WORKSPACE = "ai2/olmo3p5-training"
HOLMES_IMAGE = "akshitab/olmo-core-tch2130cu130-fa4-rma-2026-09-11"
JUPITER_IMAGE = "akshitab/olmo-core-tch2130cu129-sm80-2026-09-11"


def _launch(run_name: str, cluster: str, follow: bool = False):
    is_jupiter = "jupiter" in cluster.lower()
    image = os.environ.get("POWER_FAULT_BEAKER_IMAGE", JUPITER_IMAGE if is_jupiter else HOLMES_IMAGE)
    fault_script = os.environ.get("POWER_FAULT_SCRIPT", "src/scripts/telemetry/run_fault_restart.sh")
    num_nodes = int(os.environ.get("POWER_FAULT_NUM_NODES", "2"))
    shard_degree = os.environ.get("POWER_32B_SHARD_DEGREE", str(num_nodes * 8))
    min_runtime = os.environ.get("LAUNCH_MIN_RUNTIME") or os.environ.get("POWER_FAULT_MIN_RUNTIME", "2h")
    priority = os.environ.get("LAUNCH_PRIORITY", "urgent").strip().lower() or "urgent"
    telemetry_dir = f"{OUTPUT_ROOT}/runs/{run_name}/telemetry"

    env_pairs = [
        ("OMP_NUM_THREADS", "8"),
        ("POWER_POC_ATTN_BACKEND", "flash_2" if is_jupiter else "flash_4"),
        ("POWER_POC_LOSS_IMPL", "fused_linear" if is_jupiter else "default"),
        ("POWER_32B_MODEL", os.environ.get("POWER_32B_MODEL", "olmo3_32b")),
        ("POWER_32B_NUM_NODES", str(num_nodes)),
        ("POWER_32B_SEQ_LEN", os.environ.get("POWER_32B_SEQ_LEN", "8192")),
        ("POWER_32B_GLOBAL_BATCH_SEQS", os.environ.get("POWER_32B_GLOBAL_BATCH_SEQS", "512")),
        ("POWER_32B_RANK_MB_SEQS", os.environ.get("POWER_32B_RANK_MB_SEQS", "2")),
        ("POWER_32B_AC_BUDGET", os.environ.get("POWER_32B_AC_BUDGET", "0.20" if is_jupiter else "0.85")),
        ("POWER_32B_AC_MODE", os.environ.get("POWER_32B_AC_MODE", "budget")),
        ("POWER_32B_SHARD_DEGREE", shard_degree),
        ("POWER_32B_CP_DEGREE", os.environ.get("POWER_32B_CP_DEGREE", "1")),
        ("POWER_32B_FP8", os.environ.get("POWER_32B_FP8", "none")),
        ("POWER_32B_ATTN_BACKEND", os.environ.get("POWER_32B_ATTN_BACKEND", "flash_2" if is_jupiter else "flash_4")),
        ("POWER_32B_LOSS_IMPL", os.environ.get("POWER_32B_LOSS_IMPL", "fused_linear")),
        ("POWER_FAULT_SAVE_STEP", os.environ.get("POWER_FAULT_SAVE_STEP", "120")),
        ("POWER_FAULT_KILL_STEP", os.environ.get("POWER_FAULT_KILL_STEP", "145")),
        ("POWER_FAULT_P1_MAX_STEPS", os.environ.get("POWER_FAULT_P1_MAX_STEPS", "165")),
        ("POWER_FAULT_P2_MAX_STEPS", os.environ.get("POWER_FAULT_P2_MAX_STEPS", "245")),
        ("POWER_FAULT_RANK", os.environ.get("POWER_FAULT_RANK", "8")),
        ("POWER_FAULT_IDLE_SEC", os.environ.get("POWER_FAULT_IDLE_SEC", "90")),
    ]

    launch = BeakerLaunchConfig(
        name=f"{run_name}-fault",
        cmd=["bash", fault_script, run_name, cluster],
        torchrun=False,
        budget="ai2/oe-other",
        task_name="fault",
        workspace=WORKSPACE,
        beaker_image=image,
        num_nodes=num_nodes,
        num_gpus=8,
        shared_memory="10GiB",
        clusters=[cluster],
        shared_filesystem=True,
        priority=priority,
        preemptible=True,
        min_runtime=None if min_runtime in ("0", "none", "null", "false") else min_runtime,
        launch_timeout=None,
        step_soft_timeout=None,
        step_timeout=None,
        host_networking=True,
        weka_buckets=[
            BeakerWekaBucket("dolma-3p5", "/weka/dolma-3p5"),
            BeakerWekaBucket("oe-training-default", "/weka/oe-training-default"),
            BeakerWekaBucket("oe-adapt-default", "/weka/oe-adapt-default"),
        ],
        env_vars=[BeakerEnvVar(name=k, value=v) for k, v in env_pairs],
        env_secrets=[
            BeakerEnvSecret(
                name="BEAKER_TOKEN",
                secret=f"{(get_beaker_username() or 'jacobm').lower()}_BEAKER_TOKEN",
                required=True,
            ),
        ],
    )
    configure_launch_telemetry(launch, telemetry_dir, mode="tier1")
    wl = launch.launch(follow=follow)
    ex_id = getattr(getattr(wl, "experiment", None), "id", None) or getattr(wl, "id", str(wl))
    print(f"SUBMITTED {run_name} {cluster} {ex_id} https://beaker.org/ex/{ex_id}", flush=True)
    return wl


def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} RUN_NAME CLUSTER [--follow]", file=sys.stderr)
        sys.exit(2)
    _launch(sys.argv[1], sys.argv[2], follow="--follow" in sys.argv[3:])


if __name__ == "__main__":
    main()
