# Gradient composition by parameter type, token class and block ("why the recipe works", analysis 1)

Question: how is the answer-loss gradient of Qwen3.5-4B split across blocks, parameter types and tokens, as the full
weight gradient (dense fine-tuning) and as the LoRA r64 adapter gradient (the recipe), and how much of it do the
recipe's kept tokens carry? Record: `records/gradient-composition-by-param-type.md`. Experiment: `grad_composition`.

## What runs where

| step | script | where | output |
|---|---|---|---|
| 1. pool + held-out rows | `build_pool.py` | sneetches, srun (CPU) | `/data/prasann/grad_composition/paramtype/pool_p5x8k/`, `heldout.npz`, `pool_stats.json` |
| 2. checkpoints | `run_train.sbatch` (`ARM=dense` / `recipe`) | sneetches, 2 GPUs each, `preemptive_high` | `.../runs/gcpt-{dense,recipe}-p5x8k-s200/step{50,100,150,200}/` (+ `.log`) |
| 3. probe | `probe.py` via `run_probe.sbatch` | sneetches, 1 GPU per job | `.../probe/<label>/rows/<task>_<j>.{json,npz}`, `summary_<task>.json` |
| 4. aggregate | `analyze.py` | sneetches, srun (CPU) | `data/summary.json` (in the repo) |
| 5. figures | `figs/plot_whyworks_a1.py` | anywhere | `figs/whyworks_a1_*.png` |
| 6. hub fragment | `build_hub_part.py` | anywhere | `hub_part.html` |

**Data.** Pool `p5x8k`: contradiction / nq / outlier / oolong = rows 0-1463 of fast8k `mt4s1952` (true prefixes),
reorder = the 8k-rung rows of the new4 pool `mtb16k` except the last 64 (587 rows). Held-out: 64 rows per task, mt4
rows from index 1464 on with ≥ 6,000 tokens and the last 64 reorder 8k rows (6.0k-10.4k tokens); md5-checked against
every training row (0 overlaps). oolong has no gold documents and reorder's gold is every document, so the
gold/distractor split only exists for contradiction, nq and outlier; for the other two all document tokens are "body".

**Checkpoints.** From the repaired base `q35-4b-base-markerfix`, fast8k geometry (16 rows/step, seq 12,288, micro 2,
2 H200), LR schedule of one full epoch (402 steps), hard stop at 200: dense full fine-tune (LR 5e-6) and the recipe
(`repro.RECIPE`: LoRA r64 / scale 32 on all 32 blocks + router `7:0.2,16:0.07`, LR 1e-5). Slurm jobs 5269365 /
5269364. Single seed.

**Probe.** Per row, teacher-forced mean answer CE, frozen parameters, one forward + backward with a hook on every
block linear and the LM head. Per linear and token: energy |δ_t|²|x_t|² and the additive projection
⟨δ_t x_tᵀ, g⟩ (sums to |g|² exactly), in two views: full weight and LoRA adapter (fresh adapter with B = 0 at the
base; trained adapters at recipe checkpoints; none at dense checkpoints). Non-linear parameters (norms, GDN
A_log / dt_bias / conv, embeddings) get |g|² from autograd. Recipe checkpoints also run the routed training forward
three ways (router / random / oracle keep at the router's per-document counts) and record ⟨g_routed, g_dense⟩ per
matrix. FLOPs per (block, type): see `probe.flops_table`.

Validation (smoke job 5269481, base, 2 contradiction rows): hooked gradients match autograd at 6 sampled matrices
(relative error ≤ 0.0026, bf16), every hook fired (305/305), and Σ_t projection / |g|² = 1.0000 for the adapter view.

## Rerun

```bash
C=/data/prasann/grad_composition/paramtype/code_<sha>   # git archive HEAD | srun ... tar -x (see the record)
sbatch -w sneetches --export=ALL,CODE=$C,ARM=recipe research/token_routing/grad_composition/paramtype/run_train.sbatch
sbatch -w sneetches --export=ALL,CODE=$C,N=16,CKPT=<stepdir>,KIND=recipe,LABEL=recipe_s50,RSTATE=<stepdir>/train/rank0.pt,RLOG=<train log> \
  research/token_routing/grad_composition/paramtype/run_probe.sbatch
```

Raw outputs stay on sneetches `/data/prasann/grad_composition/paramtype/` (gitignored, ~2 MB per probed row);
`data/summary.json` is the small aggregate the figures and the record read.
