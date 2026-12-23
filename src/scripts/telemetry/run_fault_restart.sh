#!/usr/bin/env bash
# Controlled multi-node worker fault drop + 90s idle cliff + checkpoint restart under ONE continuous
# Schema 6 power_sampler sidecar (already started in Beaker post_setup).
#
# Phase 1: Train 2-node OLMo3-7B (tier1), save async checkpoint at step 8, hard-kill rank 8
#          mid-backward at step 14 (os._exit(137) -> ~18 kW to ~4.5 kW emergency load shed).
# Gap:     Synchronize both replicas via Weka, mark fault_idle_start, sleep 90s (captures 1s ACPI
#          load-shed transient and chassis fan spin-down).
# Phase 2: Resume automatically from checkpoints/step8 for steps 9..22, then touch STOP & wait DONE.

set -euo pipefail

RUN_NAME="${1:?usage: run_fault_restart.sh RUN_NAME CLUSTER}"
CLUSTER="${2:?usage: run_fault_restart.sh RUN_NAME CLUSTER}"

OUTPUT_ROOT="/weka/oe-adapt-default/jacobm/olmo-energy-data"
RUN_DIR="${OUTPUT_ROOT}/runs/${RUN_NAME}"
TELEM_DIR="${POWER_TELEMETRY_DIR:-${RUN_DIR}/telemetry}"
NODE="${BEAKER_NODE_HOSTNAME:-$(hostname)}"
HOST_DIR="${TELEM_DIR}/${NODE}"
REPLICA_RANK="${BEAKER_REPLICA_RANK:-0}"
LEADER="${BEAKER_LEADER_REPLICA_HOSTNAME:-localhost}"
EXP_TAG="${BEAKER_EXPERIMENT_ID:-local}"

mkdir -p "${HOST_DIR}/timeline"

# Keep the outer post_setup power_sampler.py running continuously across Phase 1, idle gap, Phase 2.
export POWER_TELEMETRY_DIR="${TELEM_DIR}"
export POWER_TELEMETRY_MODE="tier1"
export POWER_POC_SIDECAR="0"
export POWER_POC_NUM_NODES="2"
export POWER_POC_LOAD_CHECKPOINT="0"
export POWER_POC_GLOBAL_BATCH_SEQS="128"
export POWER_POC_RANK_MB_SEQS="1"
export POWER_POC_ATTN_BACKEND="${POWER_POC_ATTN_BACKEND:-flash_2}"
export POWER_POC_LOSS_IMPL="${POWER_POC_LOSS_IMPL:-fused_linear}"
export POWER_POC_PROFILER="0"
export POWER_POC_WANDB="0"
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="30"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="1"

echo "[fault_run] replica=${REPLICA_RANK} node=${NODE} leader=${LEADER} -> starting Phase 1 (fault at step 14 rank 8)"

set +e
POWER_POC_RESUME=0 \
POWER_POC_MAX_STEPS=24 \
POWER_POC_SAVE_INTERVAL=8 \
POWER_POC_SAVE_ASYNC=1 \
POWER_TELEMETRY_FAULT_STEP=14 \
POWER_TELEMETRY_FAULT_RANK=8 \
torchrun \
    --nnodes=2 \
    --nproc_per_node=8 \
    --node_rank="${REPLICA_RANK}" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="${LEADER}:29400" \
    --rdzv_id="fault_p1_${EXP_TAG}" \
    src/scripts/telemetry/olmo3_7b_power_poc.py train "${RUN_NAME}" "${CLUSTER}"
P1_RC=$?
set -e

echo "[fault_run] replica=${REPLICA_RANK} Phase 1 exited with rc=${P1_RC}"

# Record clean idle-gap marker on each node's lowest actual rank timeline file.
HOST_DIR="${HOST_DIR}" P1_RC="${P1_RC}" python - <<'PY'
import glob, json, os, re, time
tl_dir = os.path.join(os.environ["HOST_DIR"], "timeline")
cands = sorted(
    (int(m.group(1)), p)
    for p in glob.glob(os.path.join(tl_dir, "rank*.jsonl"))
    if (m := re.search(r"rank(\d+)\.jsonl$", p))
)
rep_rank = int(os.environ.get("BEAKER_REPLICA_RANK", "0"))
path = cands[0][1] if cands else os.path.join(tl_dir, f"rank{rep_rank * 8}.jsonl")
rc = os.environ.get("P1_RC", "?")
row = {
    "step": 14,
    "event": "fault_idle_start",
    "label": f"phase1_exit_rc_{rc}",
    "host_mono_ns": time.monotonic_ns(),
    "host_wall_ns": time.time_ns(),
}
with open(path, "a") as f:
    f.write(json.dumps(row) + "\n")
PY

# Synchronize both nodes before starting the shared 90s idle cliff.
touch "${TELEM_DIR}/.p1_done_r${REPLICA_RANK}"
for _ in $(seq 1 180); do
    if [[ -f "${TELEM_DIR}/.p1_done_r0" && -f "${TELEM_DIR}/.p1_done_r1" ]]; then
        break
    fi
    sleep 1
done

echo "[fault_run] replica=${REPLICA_RANK} sleeping 90s to capture load-shed cliff & fan spin-down..."
sleep 90

HOST_DIR="${HOST_DIR}" python - <<'PY'
import glob, json, os, re, time
tl_dir = os.path.join(os.environ["HOST_DIR"], "timeline")
cands = sorted(
    (int(m.group(1)), p)
    for p in glob.glob(os.path.join(tl_dir, "rank*.jsonl"))
    if (m := re.search(r"rank(\d+)\.jsonl$", p))
)
rep_rank = int(os.environ.get("BEAKER_REPLICA_RANK", "0"))
path = cands[0][1] if cands else os.path.join(tl_dir, f"rank{rep_rank * 8}.jsonl")
row = {
    "step": 8,
    "event": "fault_restart_start",
    "label": "resume_from_step8",
    "host_mono_ns": time.monotonic_ns(),
    "host_wall_ns": time.time_ns(),
}
with open(path, "a") as f:
    f.write(json.dumps(row) + "\n")
PY

echo "[fault_run] replica=${REPLICA_RANK} starting Phase 2 (resume from checkpoints/step8 -> step 22)"
POWER_POC_RESUME=1 \
POWER_POC_MAX_STEPS=22 \
POWER_POC_SAVE_INTERVAL=100 \
POWER_POC_SAVE_ASYNC=1 \
POWER_TELEMETRY_FAULT_STEP=0 \
torchrun \
    --nnodes=2 \
    --nproc_per_node=8 \
    --node_rank="${REPLICA_RANK}" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="${LEADER}:29401" \
    --rdzv_id="fault_p2_${EXP_TAG}" \
    src/scripts/telemetry/olmo3_7b_power_poc.py train "${RUN_NAME}" "${CLUSTER}"

echo "[fault_run] replica=${REPLICA_RANK} Phase 2 finished cleanly; signalling power_sampler STOP"
date +%s%N > "${HOST_DIR}/STOP"
for _ in $(seq 1 300); do
    if [[ -f "${HOST_DIR}/DONE" ]]; then
        break
    fi
    sleep 1
done
if [[ "${REPLICA_RANK}" == "0" && "${POWER_TELEMETRY_CLEANUP_CKPTS:-1}" != "0" ]]; then
    rm -rf "${RUN_DIR}"/checkpoints/step* "${RUN_DIR}"/checkpoints/latest* "${RUN_DIR}/work"
fi
echo "[fault_run] replica=${REPLICA_RANK} DONE."
