#!/bin/bash
# Checkpoint-producing run for the parameter-type gradient analysis: dense full FT (LR 5e-6) or the recipe
# (whole-model LoRA r64 + online router 7:0.2,16:0.07, LR 1e-5) on pool_p5x8k (build_pool.py), the fast8k geometry
# (16 rows/step, seq 12,288, micro 2, 2 GPUs). LR schedule over one full epoch (402 steps), hard stop at STEPS (200),
# a full model+optim+trainer-state checkpoint (router state included) every SAVE (50) steps, all kept.
#   CODE=/data/prasann/grad_composition/paramtype/code_<sha> ARM=recipe|dense sbatch -w sneetches run_train.sbatch
#SBATCH --partition=jsteinhardt
#SBATCH --qos=preemptive_high
#SBATCH --job-name=gcpt-train
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=120
#SBATCH --output=/data/prasann/joblogs/%x-%j.out
set -o pipefail
CODE=${CODE:?}; ARM=${ARM:?}; STEPS=${STEPS:-200}; SAVE=${SAVE:-50}
ROOT=/data/prasann/grad_composition/paramtype
ENV=/data/prasann/conda/envs/corpus-reasoning-olmo; PY=$ENV/bin/python
BASE=/data/prasann/ctc_suite/bases/q35-4b-base-markerfix/model_and_optim
DATA=$ROOT/pool_p5x8k
mkdir -p $ROOT/tmp $ROOT/runs /data/prasann/joblogs
export PATH="$ENV/bin:$PATH" PYTHONPATH="$CODE/src" TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1 TMPDIR=$ROOT/tmp TRITON_CACHE_DIR=/data/prasann/triton_cache HF_HOME=$ROOT/hf_cache
export HOME=/data/prasann/home_wts CUDA_HOME=/usr/local/cuda-12.8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$CODE"
RECIPE=$("$PY" -c "import sys; sys.argv=['x']; sys.path.insert(0,'research/token_routing/recipe_repro'); import repro; print(repro.RECIPE)")
case $ARM in
  recipe) VAR=softtoken; LR=1e-5; FLAGS="$RECIPE --attn-backend flash_2";;
  dense)  VAR=full; LR=5e-6; FLAGS="";;
esac
NAME=gcpt-$ARM-p5x8k-s${STEPS}; OUT=$ROOT/runs/$NAME
echo "=== $ARM start $(date +%T) flags: $FLAGS"
# shellcheck disable=SC2086
"$PY" -m torch.distributed.run --nproc_per_node=2 --master_port=$((29000 + RANDOM % 1000)) \
  recipes/train/research_trainer/train_ctc_suite.py --task mt4 --data "$DATA" --variant $VAR --model-scale 4b \
  --seq-len 12288 --epochs 1 --lr $LR --global-batch 16 --micro-batch-instances 2 --base-checkpoint "$BASE" \
  --work-dir $ROOT/work_$SLURM_JOB_ID --save-folder "$OUT" --run-name $NAME --model-family qwen3_5 \
  --save-interval $SAVE --max-checkpoints 0 --max-steps $STEPS --no-compile --no-wandb $FLAGS > $OUT.log 2>&1
RC=$?
grep -aE "flop_meter/actual_pflops|train/CE loss|\[online-router\] step" $OUT.log | tail -n 20
[ $RC -ne 0 ] && tail -n 80 $OUT.log
ls "$OUT"
echo "=== $ARM end rc=$RC $(date +%T)"
