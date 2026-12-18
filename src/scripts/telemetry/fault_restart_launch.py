"""
Beaker launcher for controlled 2-node fault-drop + 90s idle + checkpoint restart run.

Launch on Beaker::

    python src/scripts/telemetry/fault_restart_launch.py v7-fault-jupiter-2node ai2/jupiter-cirrascale-2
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


def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} RUN_NAME CLUSTER [--follow]", file=sys.stderr)
        sys.exit(2)
    run_name, cluster = sys.argv[1], sys.argv[2]
    follow = "--follow" in sys.argv[3:]
    is_jupiter = "jupiter" in cluster.lower()
    image = os.environ.get("POWER_FAULT_BEAKER_IMAGE", JUPITER_IMAGE if is_jupiter else HOLMES_IMAGE)
    fault_script = os.environ.get("POWER_FAULT_SCRIPT", "src/scripts/telemetry/run_fault_restart.sh")
    num_nodes = int(os.environ.get("POWER_FAULT_NUM_NODES", "2"))
    shard_degree = os.environ.get("POWER_32B_SHARD_DEGREE", "64")
    telemetry_dir = f"{OUTPUT_ROOT}/runs/{run_name}/telemetry"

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
        priority="urgent",
        preemptible=True,
        min_runtime="1h",
        host_networking=True,
        weka_buckets=[
            BeakerWekaBucket("dolma-3p5", "/weka/dolma-3p5"),
            BeakerWekaBucket("oe-training-default", "/weka/oe-training-default"),
            BeakerWekaBucket("oe-adapt-default", "/weka/oe-adapt-default"),
        ],
        env_vars=[
            BeakerEnvVar(name="OMP_NUM_THREADS", value="8"),
            BeakerEnvVar(name="POWER_POC_ATTN_BACKEND", value="flash_2" if is_jupiter else "flash_4"),
            BeakerEnvVar(name="POWER_POC_LOSS_IMPL", value="fused_linear" if is_jupiter else "default"),
            BeakerEnvVar(name="POWER_32B_NUM_NODES", value=str(num_nodes)),
            BeakerEnvVar(name="POWER_32B_SHARD_DEGREE", value=shard_degree),
        ],
        env_secrets=[
            BeakerEnvSecret(
                name="BEAKER_TOKEN",
                secret=f"{(get_beaker_username() or 'jacobm').lower()}_BEAKER_TOKEN",
                required=True,
            ),
        ],
    )
    configure_launch_telemetry(launch, telemetry_dir, mode="tier1")
    launch.launch(follow=follow)


if __name__ == "__main__":
    main()
