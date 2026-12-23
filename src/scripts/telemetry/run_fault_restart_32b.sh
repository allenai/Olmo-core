#!/usr/bin/env bash
# Controlled 8-node (64-GPU) OLMo3-32B worker fault drop + 90s idle cliff + checkpoint restart
# under ONE continuous Schema 7 power_sampler sidecar (already started in Beaker post_setup).
#
# Phase 1: Train 8-node OLMo3-32B (tier1, FSDP64 by default), save async checkpoint at
#          POWER_FAULT_SAVE_STEP (~25 min), hard-kill rank POWER_FAULT_RANK mid-step at
#          POWER_FAULT_KILL_STEP (~30 min, os._exit(137) -> ~98 kW to ~30 kW load shed).
# Gap:     Hold surviving replicas in 30s realistic NCCL hang, synchronize all replicas via Weka,
#          mark fault_idle_start, sleep POWER_FAULT_IDLE_SEC (default 90s).
# Phase 2: Resume automatically from checkpoints/step<SAVE_STEP> through POWER_FAULT_P2_MAX_STEPS
#          (~25 min), then touch STOP, wait for power_sampler DONE, and clean up checkpoints.

set -euo pipefail

RUN_NAME="${1:?usage: run_fault_restart_32b.sh RUN_NAME CLUSTER}"
CLUSTER="${2:?usage: run_fault_restart_32b.sh RUN_NAME CLUSTER}"

NUM_NODES="${POWER_32B_NUM_NODES:-8}"
SAVE_STEP="${POWER_FAULT_SAVE_STEP:-120}"
KILL_STEP="${POWER_FAULT_KILL_STEP:-145}"
P1_MAX_STEPS="${POWER_FAULT_P1_MAX_STEPS:-165}"
P2_MAX_STEPS="${POWER_FAULT_P2_MAX_STEPS:-245}"
FAULT_RANK="${POWER_FAULT_RANK:-8}"
IDLE_SEC="${POWER_FAULT_IDLE_SEC:-90}"

OUTPUT_ROOT="/weka/oe-adapt-default/jacobm/olmo-energy-data"
RUN_DIR="${OUTPUT_ROOT}/runs/${RUN_NAME}"
TELEM_DIR="${POWER_TELEMETRY_DIR:-${RUN_DIR}/telemetry}"
NODE="${BEAKER_NODE_HOSTNAME:-$(hostname)}"
HOST_DIR="${TELEM_DIR}/${NODE}"
REPLICA_RANK="${BEAKER_REPLICA_RANK:-0}"
LEADER="${BEAKER_LEADER_REPLICA_HOSTNAME:-localhost}"
EXP_TAG="${BEAKER_EXPERIMENT_ID:-local}"

mkdir -p "${HOST_DIR}/timeline"

export POWER_TELEMETRY_DIR="${TELEM_DIR}"
export POWER_TELEMETRY_MODE="tier1"
export POWER_32B_SIDECAR="0"
export POWER_32B_NUM_NODES="${NUM_NODES}"
export POWER_32B_SHARD_DEGREE="${POWER_32B_SHARD_DEGREE:-64}"
export POWER_32B_PROFILER="0"
export POWER_32B_WANDB="0"
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="30"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="1"

echo "[fault_32b] replica=${REPLICA_RANK}/${NUM_NODES} node=${NODE} leader=${LEADER} -> starting Phase 1 (ckpt@${SAVE_STEP}, fault@${KILL_STEP} rank ${FAULT_RANK}, P2->${P2_MAX_STEPS})"

set +e
POWER_POC_SIDECAR=0 \
POWER_TELEMETRY_CLEANUP_CKPTS=0 \
POWER_32B_RESUME=0 \
POWER_32B_MAX_STEPS="${P1_MAX_STEPS}" \
POWER_32B_SAVE_INTERVAL="${SAVE_STEP}" \
POWER_32B_SAVE_ASYNC=1 \
POWER_TELEMETRY_FAULT_STEP="${KILL_STEP}" \
POWER_TELEMETRY_FAULT_RANK="${FAULT_RANK}" \
torchrun \
    --nnodes="${NUM_NODES}" \
    --nproc_per_node=8 \
    --node_rank="${REPLICA_RANK}" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="${LEADER}:29400" \
    --rdzv_id="fault32b_p1_${EXP_TAG}" \
    src/scripts/telemetry/olmo3_32b_power_run.py train "${RUN_NAME}" "${CLUSTER}" &
TR_PID=$!

# Watcher: once the faulted replica crashes & touches .p1_done_r*, hold surviving
# replicas in realistic NCCL hang for 30s, then force-reap their local torchrun
# tree so all nodes enter the synchronized cluster-wide idle cliff cleanly.
(
    while kill -0 "${TR_PID}" 2>/dev/null; do
        if ls "${TELEM_DIR}"/.p1_done_r* >/dev/null 2>&1; then
            echo "[fault_32b] replica=${REPLICA_RANK} saw peer fault; holding 30s NCCL hang before cluster teardown..."
            sleep 30
            if kill -0 "${TR_PID}" 2>/dev/null; then
                pkill -9 -P "${TR_PID}" 2>/dev/null || true
                kill -9 "${TR_PID}" 2>/dev/null || true
            fi
            break
        fi
        sleep 2
    done
) &
WATCHER_PID=$!

wait "${TR_PID}"
P1_RC=$?
kill "${WATCHER_PID}" 2>/dev/null || true
wait "${WATCHER_PID}" 2>/dev/null || true
set -e

echo "[fault_32b] replica=${REPLICA_RANK} Phase 1 exited with rc=${P1_RC}"

HOST_DIR="${HOST_DIR}" P1_RC="${P1_RC}" KILL_STEP="${KILL_STEP}" python - <<'PY'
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
    "step": int(os.environ["KILL_STEP"]),
    "event": "fault_idle_start",
    "label": f"phase1_exit_rc_{rc}",
    "host_mono_ns": time.monotonic_ns(),
    "host_wall_ns": time.time_ns(),
}
with open(path, "a") as f:
    f.write(json.dumps(row) + "\n")
PY

touch "${TELEM_DIR}/.p1_done_r${REPLICA_RANK}"
for _ in $(seq 1 240); do
    DONE_CNT=$(ls "${TELEM_DIR}"/.p1_done_r* 2>/dev/null | wc -l)
    if [[ "${DONE_CNT}" -ge "${NUM_NODES}" ]]; then
        break
    fi
    sleep 1
done

echo "[fault_32b] replica=${REPLICA_RANK} sleeping ${IDLE_SEC}s to capture load-shed cliff & fan spin-down..."
sleep "${IDLE_SEC}"

HOST_DIR="${HOST_DIR}" SAVE_STEP="${SAVE_STEP}" python - <<'PY'
import glob, json, os, re, time
tl_dir = os.path.join(os.environ["HOST_DIR"], "timeline")
cands = sorted(
    (int(m.group(1)), p)
    for p in glob.glob(os.path.join(tl_dir, "rank*.jsonl"))
    if (m := re.search(r"rank(\d+)\.jsonl$", p))
)
rep_rank = int(os.environ.get("BEAKER_REPLICA_RANK", "0"))
path = cands[0][1] if cands else os.path.join(tl_dir, f"rank{rep_rank * 8}.jsonl")
save_step = int(os.environ["SAVE_STEP"])
row = {
    "step": save_step,
    "event": "fault_restart_start",
    "label": f"resume_from_step{save_step}",
    "host_mono_ns": time.monotonic_ns(),
    "host_wall_ns": time.time_ns(),
}
with open(path, "a") as f:
    f.write(json.dumps(row) + "\n")
PY

echo "[fault_32b] replica=${REPLICA_RANK} starting Phase 2 (resume from checkpoints/step${SAVE_STEP} -> step ${P2_MAX_STEPS})"
POWER_POC_SIDECAR=0 \
POWER_TELEMETRY_CLEANUP_CKPTS=0 \
POWER_32B_RESUME=1 \
POWER_32B_MAX_STEPS="${P2_MAX_STEPS}" \
POWER_32B_SAVE_INTERVAL=10000 \
POWER_32B_SAVE_ASYNC=1 \
POWER_TELEMETRY_FAULT_STEP=0 \
torchrun \
    --nnodes="${NUM_NODES}" \
    --nproc_per_node=8 \
    --node_rank="${REPLICA_RANK}" \
    --rdzv_backend=c10d \
    --rdzv_endpoint="${LEADER}:29401" \
    --rdzv_id="fault32b_p2_${EXP_TAG}" \
    src/scripts/telemetry/olmo3_32b_power_run.py train "${RUN_NAME}" "${CLUSTER}"

echo "[fault_32b] replica=${REPLICA_RANK} Phase 2 finished cleanly; signalling power_sampler STOP"
date +%s%N > "${HOST_DIR}/STOP"
for _ in $(seq 1 300); do
    if [[ -f "${HOST_DIR}/DONE" ]]; then
        break
    fi
    sleep 1
done
if [[ "${REPLICA_RANK}" == "0" && "${POWER_TELEMETRY_CLEANUP_CKPTS:-1}" != "0" ]]; then
    rm -rf "${RUN_DIR}"/checkpoints/step* "${RUN_DIR}"/checkpoints/latest* "${RUN_DIR}/work" "${TELEM_DIR}"/.p1_done_r*
fi
echo "[fault_32b] replica=${REPLICA_RANK} DONE."
