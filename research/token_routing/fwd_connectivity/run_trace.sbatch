#!/bin/bash
# One trace job (1 GPU): fwd_trace.py on one checkpoint.
#   CODE=... CKPT=<model_and_optim or step dir> KIND=base|dense|recipe LABEL=... [N=32] [TASKS=a+b] [EXTRA="--check"]
#   sbatch -w sneetches run_trace.sbatch
#SBATCH --partition=jsteinhardt
#SBATCH --qos=preemptive_high
#SBATCH --job-name=fwdconn
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=240
#SBATCH --output=/data/prasann/joblogs/%x-%j.out
set -o pipefail
CODE=${CODE:?}; CKPT=${CKPT:?}; KIND=${KIND:?}; LABEL=${LABEL:?}; N=${N:-32}
TASKS=${TASKS:-contradiction,nq,outlier,oolong,reorder}; TASKS=${TASKS//+/,}
ROOT=/data/prasann/fwd_connectivity
ENV=/data/prasann/conda/envs/corpus-reasoning-olmo; PY=$ENV/bin/python
mkdir -p $ROOT/tmp $ROOT/out
export PATH="$ENV/bin:$PATH" PYTHONPATH="$CODE/src" PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 TMPDIR=$ROOT/tmp
export TRITON_CACHE_DIR=/data/prasann/triton_cache HOME=/data/prasann/home_wts CUDA_HOME=/usr/local/cuda-12.8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# shellcheck disable=SC2086
"$PY" "$CODE/research/token_routing/fwd_connectivity/fwd_trace.py" --ckpt "$CKPT" --kind $KIND --label $LABEL \
  --rows /data/prasann/grad_composition/paramtype/heldout.npz --n $N --tasks $TASKS --out $ROOT/out $EXTRA
echo "rc=$?"
