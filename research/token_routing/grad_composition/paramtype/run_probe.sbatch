#!/bin/bash
# One probe job (1 GPU): probe.py on one checkpoint.
#   CODE=... CKPT=<model_and_optim or step dir> KIND=base|dense|recipe LABEL=... [N=16] [TASKS=...] [EXTRA="--check"]
#   [RSTATE=<stepN/train/rank0.pt> RLOG=<train log>] sbatch -w sneetches run_probe.sbatch
#SBATCH --partition=jsteinhardt
#SBATCH --qos=preemptive_high
#SBATCH --job-name=gcpt-probe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=90
#SBATCH --output=/data/prasann/joblogs/%x-%j.out
set -o pipefail
CODE=${CODE:?}; CKPT=${CKPT:?}; KIND=${KIND:?}; LABEL=${LABEL:?}; N=${N:-16}
# sbatch --export splits on commas: pass several tasks joined by "+" (TASKS=nq+outlier)
TASKS=${TASKS:-contradiction,nq,outlier,oolong,reorder}; TASKS=${TASKS//+/,}
ROOT=/data/prasann/grad_composition/paramtype
ENV=/data/prasann/conda/envs/corpus-reasoning-olmo; PY=$ENV/bin/python
mkdir -p $ROOT/tmp $ROOT/probe
export PATH="$ENV/bin:$PATH" PYTHONPATH="$CODE/src" PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 TMPDIR=$ROOT/tmp
export TRITON_CACHE_DIR=/data/prasann/triton_cache HOME=/data/prasann/home_wts CUDA_HOME=/usr/local/cuda-12.8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=(); [ -n "$RSTATE" ] && R=(--router-state "$RSTATE" --router-log "$RLOG")
# shellcheck disable=SC2086
"$PY" "$CODE/research/token_routing/grad_composition/paramtype/probe.py" --ckpt "$CKPT" --kind $KIND --label $LABEL \
  --rows $ROOT/heldout.npz --n $N --tasks $TASKS --out $ROOT/probe "${R[@]}" $EXTRA
echo "rc=$?"
