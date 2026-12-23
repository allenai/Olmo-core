"""
Beaker launcher for sequential multi-candidate MoE tuning sweeps inside one Beaker allocation.

Usage:
    POWER_MOE_PRESET=m002-pp4 POWER_MOE_NUM_NODES=4 POWER_MOE_GLOBAL_BATCH_SEQS=512 \
      POWER_MOE_SWEEP_SPECS="POWER_MOE_MICRO_BSZ=2,POWER_MOE_RECOMPUTE=0;POWER_MOE_MICRO_BSZ=2,POWER_MOE_RECOMPUTE=1" \
      python src/scripts/telemetry/moe_tune_sweep_launch.py v9t-h4-m002-bf16 ai2/holmes
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import olmoe3_power_run as moe_mod

from olmo_core.internal.common import get_beaker_username
from olmo_core.launch.beaker import BeakerEnvSecret, BeakerEnvVar, BeakerLaunchConfig, BeakerWekaBucket

WORKSPACE = "ai2/olmo3p5-training"
HOLMES_IMAGE = "akshitab/olmo-core-tch2130cu130-fa4-rma-2026-09-11"


def _launch(sweep_name: str, cluster: str, follow: bool = False):
    preset = os.environ.get("POWER_MOE_PRESET", "m002-pp4").strip().lower()
    if preset not in moe_mod.PRESETS:
        raise ValueError(f"Unknown POWER_MOE_PRESET={preset!r}")
    cfg = moe_mod.PRESETS[preset]
    num_nodes = int(os.environ.get("POWER_MOE_NUM_NODES", "4"))
    specs = os.environ["POWER_MOE_SWEEP_SPECS"]
    image = os.environ.get("POWER_MOE_BEAKER_IMAGE", HOLMES_IMAGE)
    min_runtime = os.environ.get("LAUNCH_MIN_RUNTIME") or os.environ.get("POWER_MOE_MIN_RUNTIME", "30m")
    priority = os.environ.get("LAUNCH_PRIORITY", "urgent").strip().lower() or "urgent"
    uses_gdn = bool(cfg.get("builder") == "qwen35_moe" or cfg.get("hybrid_gdn"))
    ep_path = os.environ.get("POWER_MOE_EP_PATH", "rowwise_nvshmem").strip().lower()

    setup_parts = []
    if uses_gdn:
        setup_parts.append(
            '{ python -c "import fla" 2>/dev/null || pip install -q --no-deps "flash-linear-attention==0.5.2"; }'
        )
    if ep_path != "sync_1d" or "rowwise_nvshmem" in specs:
        setup_parts.append(
            "{ python -m olmo_core.kernels.build_symm_mem_vdev2d_ext --inplace --backend cmake && "
            "python -c \"import glob, pathlib, shutil, olmo_core.kernels as k; "
            "d = pathlib.Path(k.__file__).parent; "
            "[shutil.copy2(f, d) for f in glob.glob('src/olmo_core/kernels/_symm_mem_vdev2d_ext_gpu*.so')]\"; }"
        )

    env_pairs = [
        ("OMP_NUM_THREADS", "8"),
        ("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
        ("POWER_MOE_PRESET", preset),
        ("POWER_MOE_NUM_NODES", str(num_nodes)),
        ("POWER_MOE_SWEEP_SPECS", specs),
        ("POWER_MOE_MAX_STEPS", os.environ.get("POWER_MOE_MAX_STEPS", "20")),
        ("POWER_MOE_FP8", os.environ.get("POWER_MOE_FP8", "none")),
        ("POWER_MOE_ATTN_BACKEND", os.environ.get("POWER_MOE_ATTN_BACKEND", "flash_4")),
        ("POWER_MOE_LOSS_IMPL", os.environ.get("POWER_MOE_LOSS_IMPL", "default")),
        ("POWER_MOE_EP_PATH", ep_path),
        ("POWER_MOE_SWEEP_TIMEOUT_S", os.environ.get("POWER_MOE_SWEEP_TIMEOUT_S", "1500")),
    ]
    if ep_path != "sync_1d" or "rowwise_nvshmem" in specs:
        env_pairs.extend(
            [
                ("OLMO_SYMM_VDEV2D_AUTO_BUILD", "1"),
                ("OLMO_USE_OWN_SYMM_MEM", "1"),
            ]
        )
        if cfg["ep_dim"] <= 8:
            env_pairs.append(("NVSHMEM_REMOTE_TRANSPORT", "none"))
    if os.environ.get("POWER_MOE_GLOBAL_BATCH_SEQS"):
        env_pairs.append(("POWER_MOE_GLOBAL_BATCH_SEQS", os.environ["POWER_MOE_GLOBAL_BATCH_SEQS"]))

    launch = BeakerLaunchConfig(
        name=f"{sweep_name}-tune",
        cmd=["bash", "src/scripts/telemetry/run_moe_tune_sweep.sh", sweep_name, cluster],
        torchrun=False,
        budget="ai2/oe-other",
        task_name="tune",
        workspace=WORKSPACE,
        beaker_image=image,
        num_nodes=num_nodes,
        num_gpus=8,
        shared_memory="64GiB",
        clusters=[cluster],
        shared_filesystem=True,
        priority=priority,
        preemptible=True,
        min_runtime=None if min_runtime in ("0", "none", "null", "false") else min_runtime,
        launch_timeout=None,
        step_soft_timeout=None,
        step_timeout=None,
        host_networking=True,
        post_setup=" && ".join(setup_parts) if setup_parts else None,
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
    wl = launch.launch(follow=follow)
    ex_id = getattr(getattr(wl, "experiment", None), "id", None) or getattr(wl, "id", str(wl))
    print(f"SUBMITTED {sweep_name} {cluster} {ex_id} https://beaker.org/ex/{ex_id}", flush=True)
    return wl


def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} SWEEP_NAME CLUSTER [--follow]", file=sys.stderr)
        sys.exit(2)
    _launch(sys.argv[1], sys.argv[2], follow="--follow" in sys.argv[3:])


if __name__ == "__main__":
    main()
