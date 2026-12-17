#!/usr/bin/env bash
# Run back-to-back single-node OLMo 3 7B phases on the exact same physical node so
# chip-to-chip silicon/cooling variance (~2-3% on B300) cancels out.
#
# Usage:
#   bash src/scripts/telemetry/run_same_node_ab.sh overhead <RUN_PREFIX> [MAX_STEPS]
#   bash src/scripts/telemetry/run_same_node_ab.sh kernels  <RUN_PREFIX> [MAX_STEPS]
set -euo pipefail

SUITE="${1:?expected suite: overhead | kernels | hires}"
PREFIX="${2:?expected run prefix}"
MAX_STEPS="${3:-45}"

OUTPUT_ROOT="/weka/oe-adapt-default/jacobm/olmo-energy-data"
NODE="${BEAKER_NODE_HOSTNAME:-$(hostname)}"

pip install -q -U nvidia-ml-py
if [[ "${SUITE}" == "kernels" ]]; then
    python -c "import liger_kernel" 2>/dev/null || pip install -q liger-kernel
fi

run_phase() {
    local name="$1"
    local mode="$2"
    local loss_impl="$3"
    local dp_type="$4"
    local profiler="$5"
    local sampler_args="${6:-}"
    local run_id="${PREFIX}-${name}"
    local tel_dir="${OUTPUT_ROOT}/runs/${run_id}/telemetry"
    local host_dir="${tel_dir}/${NODE}"
    local sampler_pid=""

    echo "================================================================"
    echo "[AB] Starting phase=${name} run_id=${run_id} mode=${mode} loss=${loss_impl} dp=${dp_type} steps=${MAX_STEPS} node=${NODE} sampler_args='${sampler_args}'"
    echo "================================================================"

    rm -rf "${OUTPUT_ROOT}/runs/${run_id}"
    mkdir -p "${host_dir}"

    if [[ "${mode}" != "off" ]]; then
        # shellcheck disable=SC2086
        nohup setsid python src/scripts/telemetry/power_sampler.py \
            --out-dir "${host_dir}" --cooldown-s 10 ${sampler_args} \
            > "${host_dir}/sampler.log" 2>&1 &
        sampler_pid=$!
        sleep 6
        tail -n 5 "${host_dir}/sampler.log" || true
    fi

    local fr_env=()
    if [[ "${mode}" == "full" ]]; then
        fr_env=(
            TORCH_FR_BUFFER_SIZE=16384
            TORCH_NCCL_ENABLE_TIMING=1
            TORCH_NCCL_DUMP_ON_TIMEOUT=0
        )
    else
        fr_env=(
            TORCH_FR_BUFFER_SIZE=0
            TORCH_NCCL_ENABLE_TIMING=0
        )
    fi

    local t0
    t0=$(date +%s.%N)
    env "${fr_env[@]}" \
        POWER_TELEMETRY_DIR="${tel_dir}" \
        POWER_TELEMETRY_MODE="${mode}" \
        POWER_POC_SIDECAR="$([[ "${mode}" == "off" ]] && echo 0 || echo 1)" \
        POWER_POC_NUM_NODES=1 \
        POWER_POC_SAVE_ASYNC=0 \
        POWER_POC_NO_CHECKPOINTS=1 \
        POWER_POC_MAX_STEPS="${MAX_STEPS}" \
        POWER_POC_SAVE_INTERVAL=99999 \
        POWER_POC_EVAL_INTERVAL=0 \
        POWER_POC_LOSS_IMPL="${loss_impl}" \
        POWER_POC_DP_TYPE="${dp_type}" \
        POWER_POC_PROFILER="${profiler}" \
        POWER_POC_WANDB=0 \
        torchrun --standalone --nproc_per_node=8 \
            src/scripts/telemetry/olmo3_7b_power_poc.py train "${run_id}" ai2/holmes \
        2>&1 | tee "${host_dir}/train.log"
    local t1
    t1=$(date +%s.%N)
    echo "[AB] Finished phase=${name} wall_s=$(python -c "print(f'{${t1}-${t0}:.2f}')")"

    if [[ -n "${sampler_pid}" ]]; then
        # Wait up to 30s for sampler DONE (PowerTimelineCallback already writes STOP and waits).
        for _ in $(seq 1 30); do
            [[ -f "${host_dir}/DONE" ]] && break
            sleep 1
        done
    fi
    # Clean up scratch work dir (keep telemetry and checkpoints/profiler).
    rm -rf "${OUTPUT_ROOT}/runs/${run_id}/work"
    sleep 5
}

if [[ "${SUITE}" == "overhead" ]]; then
    # Run control first, then tier1, then full, then a second control pass to bound thermal drift.
    run_phase "off"   "off"   "default" "hsdp" "0"
    run_phase "tier1" "tier1" "default" "hsdp" "0"
    run_phase "full"  "full"  "default" "hsdp" "0"
    run_phase "off2"  "off"   "default" "hsdp" "0"
elif [[ "${SUITE}" == "kernels" ]]; then
    run_phase "default-hsdp" "full" "default"      "hsdp" "1"
    run_phase "fused-hsdp"   "full" "fused_linear" "hsdp" "1"
    run_phase "fused-ddp"    "full" "fused_linear" "ddp"  "1"
elif [[ "${SUITE}" == "hires" ]]; then
    # Same-node A/B comparing off vs Schema 6 balanced (mid=20Hz, gpm=5Hz, host=50Hz, io=10Hz)
    # vs Schema 6 aggressive (mid=25Hz, gpm=10Hz, host=50Hz, io=20Hz) vs second off control.
    run_phase "off"             "off"   "default" "hsdp" "0" ""
    run_phase "mid20-gpm5"      "tier1" "default" "hsdp" "0" "--mid-hz 20 --gpm-hz 5 --slow-hz 2 --host-hz 50 --host-io-hz 10 --host-slow-hz 1"
    run_phase "mid25-gpm10"     "tier1" "default" "hsdp" "0" "--mid-hz 25 --gpm-hz 10 --slow-hz 2 --host-hz 50 --host-io-hz 20 --host-slow-hz 1"
    run_phase "off2"            "off"   "default" "hsdp" "0" ""
else
    echo "Unknown suite: ${SUITE}" >&2
    exit 1
fi
