#!/usr/bin/env bash
# Sequential multi-candidate MoE throughput & VRAM tuning sweep inside ONE Beaker allocation.
#
# Runs each semicolon-separated candidate spec in POWER_MOE_SWEEP_SPECS (comma-separated KEY=VAL
# env overrides) for POWER_MOE_MAX_STEPS (default 20) steps under POWER_MOE_TUNE_MODE=1.
# Synchronizes all nodes between candidates via Weka markers, catches OOM/timeout failures so
# subsequent candidates still run, writes every candidate's TUNE_SUMMARY into tune_summary.txt,
# and removes temporary candidate run directories upon completion.

set -euo pipefail

SWEEP_NAME="${1:?usage: run_moe_tune_sweep.sh SWEEP_NAME CLUSTER}"
CLUSTER="${2:?usage: run_moe_tune_sweep.sh SWEEP_NAME CLUSTER}"

NUM_NODES="${POWER_MOE_NUM_NODES:?POWER_MOE_NUM_NODES required}"
SWEEP_SPECS="${POWER_MOE_SWEEP_SPECS:?POWER_MOE_SWEEP_SPECS required}"
MAX_STEPS="${POWER_MOE_MAX_STEPS:-20}"
CAND_TIMEOUT="${POWER_MOE_SWEEP_TIMEOUT_S:-1500}"

OUTPUT_ROOT="/weka/oe-adapt-default/jacobm/olmo-energy-data"
SWEEP_DIR="${OUTPUT_ROOT}/runs/${SWEEP_NAME}"
SYNC_DIR="${SWEEP_DIR}/.sync"
SUMMARY_FILE="${SWEEP_DIR}/tune_summary.txt"
REPLICA_RANK="${BEAKER_REPLICA_RANK:-0}"
LEADER="${BEAKER_LEADER_REPLICA_HOSTNAME:-localhost}"
EXP_TAG="${BEAKER_EXPERIMENT_ID:-local}"

mkdir -p "${SYNC_DIR}"

export POWER_MOE_TUNE_MODE="1"
export POWER_MOE_MAX_STEPS="${MAX_STEPS}"
export POWER_MOE_NO_CHECKPOINTS="1"
export POWER_MOE_PROFILER="0"
export POWER_MOE_WANDB="0"
export POWER_TELEMETRY_MODE="off"
export POWER_TUNE_SUMMARY_FILE="${SUMMARY_FILE}"
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="60"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="1"

if [[ "${REPLICA_RANK}" == "0" ]]; then
    {
        echo "# SWEEP ${SWEEP_NAME} cluster=${CLUSTER} nodes=${NUM_NODES} preset=${POWER_MOE_PRESET:-unset} exp=${EXP_TAG}"
        echo "# SPECS ${SWEEP_SPECS}"
    } > "${SUMMARY_FILE}"
fi

# Wait for all replicas to finish Beaker post_setup before candidate 0 rendezvous,
# avoiding 60s TCPStore connect timeouts when nodes finish setup at staggered times.
touch "${SYNC_DIR}/ready_${EXP_TAG}_r${REPLICA_RANK}"
for _ in $(seq 1 600); do
    READY_CNT=$(ls "${SYNC_DIR}"/ready_"${EXP_TAG}"_r* 2>/dev/null | wc -l)
    if [[ "${READY_CNT}" -ge "${NUM_NODES}" ]]; then
        break
    fi
    sleep 1
done

IFS=';' read -r -a CANDIDATES <<< "${SWEEP_SPECS}"
IDX=0
for SPEC in "${CANDIDATES[@]}"; do
    SPEC="$(echo "${SPEC}" | xargs)"
    if [[ -z "${SPEC}" ]]; then
        continue
    fi
    CAND_RUN="${SWEEP_NAME}-c${IDX}"
    PORT=$((29420 + IDX))

    echo "[moe_sweep] replica=${REPLICA_RANK}/${NUM_NODES} cand=${IDX} spec=[${SPEC}] port=${PORT}"

    # Build per-candidate env array cleanly (avoids leaking overrides across candidates).
    ENV_ARGS=()
    IFS=',' read -r -a KV_LIST <<< "${SPEC}"
    for KV in "${KV_LIST[@]}"; do
        KV="$(echo "${KV}" | xargs)"
        if [[ -n "${KV}" ]]; then
            ENV_ARGS+=("${KV}")
        fi
    done

    set +e
    timeout --signal=TERM --kill-after=30 "${CAND_TIMEOUT}" \
        env "${ENV_ARGS[@]}" \
        torchrun \
            --nnodes="${NUM_NODES}" \
            --nproc_per_node=8 \
            --node_rank="${REPLICA_RANK}" \
            --rdzv_backend=c10d \
            --rdzv_endpoint="${LEADER}:${PORT}" \
            --rdzv_id="moesweep_${EXP_TAG}_c${IDX}" \
            src/scripts/telemetry/olmoe3_power_run.py train "${CAND_RUN}" "${CLUSTER}"
    RC=$?
    set -e

    # Reap any orphaned worker processes before releasing GPU memory for the next candidate.
    pkill -9 -f "olmoe3_power_run\.py" 2>/dev/null || true

    echo "[moe_sweep] replica=${REPLICA_RANK} cand=${IDX} spec=[${SPEC}] exited rc=${RC}"
    if [[ "${REPLICA_RANK}" == "0" ]]; then
        echo "CANDIDATE_RESULT idx=${IDX} rc=${RC} spec=${SPEC}" >> "${SUMMARY_FILE}"
    fi

    # Synchronize all replicas before launching the next candidate on a fresh port.
    touch "${SYNC_DIR}/${EXP_TAG}_c${IDX}_r${REPLICA_RANK}.done"
    for _ in $(seq 1 "${CAND_TIMEOUT}"); do
        DONE_CNT=$(ls "${SYNC_DIR}/${EXP_TAG}_c${IDX}_r"*.done 2>/dev/null | wc -l)
        if [[ "${DONE_CNT}" -ge "${NUM_NODES}" ]]; then
            break
        fi
        sleep 1
    done
    sleep 3
    IDX=$((IDX + 1))
done

if [[ "${REPLICA_RANK}" == "0" ]]; then
    echo "SWEEP_DONE count=${IDX}" >> "${SUMMARY_FILE}"
    rm -rf "${OUTPUT_ROOT}/runs/${SWEEP_NAME}"-c* "/weka/oe-training-default/jacobm/olmo-energy-ckpts/${SWEEP_NAME}"-c* "${SYNC_DIR}"
    echo "[moe_sweep] Summary written to ${SUMMARY_FILE}:"
    cat "${SUMMARY_FILE}"
fi
