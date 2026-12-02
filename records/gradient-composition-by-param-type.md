---
title: Answer-loss gradient of Qwen3.5-4B by block, parameter type and token class, full weights vs LoRA adapters ("why the recipe works", analysis 1)
date: 2026-12-01
updated: 2026-12-01
experiment: grad_composition
area: token_routing
kind: result
status: first version (⚠ eval_size 16 per task, 80 rows per checkpoint; one seed); a 64-row pass is not run
superseded_by: 
artifact: token-dropping hub, "why the recipe works" tab (fragment research/token_routing/grad_composition/paramtype/hub_part.html, spliced by the main session)
summary: 5 tasks at 8k, base + dense FT and recipe checkpoints (steps 50 / 200) trained for this. Dense gradient vs FLOP share by type - full-attention projections 2.2-2.4x, GDN out 2.2x, FFN 0.8x, LM head 0.5x; GDN A_log/dt_bias/conv hold 14% of |grad|^2 at ~0 FLOPs and the recipe never trains them. Gold docs (3% of tokens) carry 26-28% of the blocks 0-15 gradient, the answer (0.2%) 55% of blocks 16-31. 90% of other-document gradient (additive projection) sits on 20% of those tokens in blocks 7-15 and 2% in 16-31, close to the recipe's 20% / 7% keeps; per-token energy overstates this (6% / 0.2%). Routed recipe gradient vs dense, cos 0.53 / 0.71 with the router's keep, 0.62 / 0.75 oracle, 0.16 / 0.25 random. ⚠ eval_size 16 per task.
---

# Gradient composition by parameter type, token class and block

**Verdict.** The recipe cuts where the answer gradient is thin. After block 16, 90% of the gradient that
other-document tokens carry sits on about 2% of them (after block 7, on about 20%), close to the 7% and 20% the recipe
keeps. The router's keep points the routed gradient almost as well as an oracle keep of the same size, and far better
than a random one. 14% of the dense gradient sits in Gated DeltaNet decay / step-size / conv parameters that the recipe
never trains, and it still matches dense quality on fast8k, so that part of the gradient is evidently not needed.
All numbers: ⚠ eval_size 16 per task (80 rows per checkpoint), one training seed.

## Setup

- **Data** (`research/token_routing/grad_composition/paramtype/build_pool.py`): training pool `p5x8k` on sneetches,
  contradiction / nq / outlier / oolong = fast8k `mt4s1952` rows 0-1463 (true prefixes), reorder = the 8k-rung rows of
  the new4 pool `mtb16k` except its last 64 (587 rows). Held-out: 64 rows per task, mt4 rows ≥ 1464 with ≥ 6,000 tokens
  and the last 64 reorder 8k rows, 6.0k-10.4k tokens, md5-checked (0 of 320 in training). This first version probes the
  first 16 per task.
- **Checkpoints** (`run_train.sbatch`, slurm 5269365 dense, 5269364 recipe; sneetches, 2 H200 each): from
  `q35-4b-base-markerfix`, fast8k geometry (16 rows/step, seq 12,288), one-epoch LR schedule (402 steps), hard stop at
  200, checkpoints at 50/100/150/200. Dense full FT LR 5e-6; recipe = `repro.RECIPE` (LoRA r64 / scale 32 on all 32
  blocks + router `7:0.2,16:0.07`, explore 0.1), LR 1e-5; router keep at step 200: 0.204 / 0.077. No existing
  checkpoint set covered all five tasks at early and mid points, so these were trained for this analysis.
- **Answer CE of the probed checkpoints** (mean over tasks): base 1.55, dense s50 0.258, dense s200 0.204, recipe s50
  0.272, recipe s200 0.227; per task the lowest is 0.017 (recipe s200, nq). None is saturated.
- **Probe** (`probe.py`, jobs 5269486-92 and 5269505-11, 1 GPU each): per row, teacher-forced mean answer CE, one
  backward with a hook on every block linear and the LM head. Per linear and token: energy |δ_t|²|x_t|², and the
  additive projection ⟨δ_t x_tᵀ, g⟩ (sums to |g|² exactly per matrix). Two views of the same backward: full weight, and
  the LoRA r64 adapter (u_t = s Bᵀδ_t, v_t = A x_t; base: fresh adapter, B = 0). Non-linear parameters from autograd.
  Recipe checkpoints also run the recipe's routed forward with its saved router state, keeping the router's tokens,
  random tokens or the oracle's (top by dense adapter projection over the blocks after the cut), all at the router's
  per-document counts, and record ⟨g_routed, g_dense⟩ per matrix.
- **Validation** (smoke 5269481): hooked gradients equal autograd's at 6 sampled matrices (relative error ≤ 0.0026,
  bf16) in both views; all 305 hooks fire; Σ_t projection / |g|² = 1.0000 (adapter view).
- **FLOPs** per (block, type): linears exact (6·in·out per token dense; 4·in·out + 6·r·(in + out) under the recipe at
  its kept lengths, head in full); attention / DeltaNet core estimated (`probe.core_flops`).

## Results (dense step 50 unless said; 5-task mean; ⚠ eval_size 16 per task)

**Gradient share vs FLOP share by parameter type** (`figs/whyworks_a1_grad_vs_flops.png`):

| type | dense: grad % / FLOP % | recipe (adapters): grad % / FLOP % |
|---|---|---|
| full-attention q/k/v/gate + out | 14.8 / 6.5 (2.3×) | 22.3 / 5.7 (3.9×) |
| GDN q/k/v + out gate + out | 22.7 / 22.4 (1.0×) | 29.0 / 26.5 (1.1×) |
| GDN A_log / dt_bias / conv | 13.7 / ~0 | frozen |
| FFN up+gate / down | 24.4 / 33.5, 16.7 / 16.7 | 40.5 / 36.3, 7.6 / 18.2 |
| LM head | 6.6 / 14.1 (0.5×) | trained in full (not in the adapter total) / 7.5 |
| mixer core (no parameters) | 0 / 6.8 | 0 / 5.5 |

Norms carry < 0.01% and embeddings 0.7%. At the base, the GDN A_log / dt_bias / conv share is 10.6%.

**By block** (`figs/whyworks_a1_by_block.png`): blocks 16-31 carry less gradient than their FLOP share at the base and
step 50 (block 0's mixer is the largest single block, 10-17%); by step 200 the last block's FFN rises to 10-20% on nq /
outlier / oolong.

**By token class** (contradiction, nq, outlier; `figs/whyworks_a1_token_classes.png`):

| class (share of tokens) | blocks 0-6 | 7-15 | 16-31 |
|---|---|---|---|
| gold documents (3.3%) | 27.6% | 25.8% | 4.4% |
| other documents (92.9%) | 46.1% | 39.5% | 27.4% |
| markers (2.4%) | 2.4% | 2.9% | 1.0% |
| prompt + query (1.2%) | 21.0% | 20.7% | 11.7% |
| answer (0.2%) | 3.0% | 11.0% | 55.5% |

At the base the prompt + query dominate (49-61%). The recipe's adapter view at step 50 has the same profile.

**Concentration within other-document tokens** (share of those tokens holding 90% of the positive mass, full view):
projection 14-24% in blocks 7-15 and 1.5-2.7% in blocks 16-31 (contradiction / nq / outlier); energy 4.7-8.5% and
0.1-0.2%. Energy ignores cancellation between tokens and so overstates the concentration about 3-10×. oolong and reorder
(no gold split) are flatter: 24% / 27% and 41% / 11%.

**Kept tokens** (`figs/whyworks_a1_kept_tokens.png`; cos of the routed adapter gradient with the dense one):

| keep | blocks 7-15 (20%) s50 / s200 | blocks 16-31 (7%) s50 / s200 |
|---|---|---|
| random | 0.16 / 0.17 | 0.25 / 0.28 |
| router | 0.53 / 0.53 | 0.71 / 0.74 |
| oracle | 0.62 / 0.60 | 0.75 / 0.77 |

Per task (s50, router / random / oracle, blocks 7-15): contradiction 0.19 / 0.01 / 0.28, nq 0.60 / 0.02 / 0.74,
outlier 0.61 / 0.04 / 0.66, oolong 0.81 / 0.73 / 0.88, reorder 0.45 / 0.01 / 0.53. In the dense pass, the router's kept
tokens plus the always-kept non-document tokens hold 66-90% (blocks 7-15) and 94-99% (16-31) of the adapter projection;
random keeps 44-84% / 72-98%. These are per-row cosines; the batch-level routed gradient is much closer to dense
(`records/grad-routing-gap.md`: 0.87 for the router on the recipe checkpoint).

## Limits

- ⚠ eval_size 16 per task; one training seed; per-row (not per-batch) gradients. The 64-row held-out set exists
  (`heldout.npz`); probing all of it costs about 1.5 GPU-h.
- The adapter view measures the gradient of the adapters as parameterized; how much of each linear's full gradient a
  rank-64 adapter can follow was not measured.
- "Evidently not needed" for the frozen GDN parameters rests on the recipe matching dense quality in the fast8k evals
  (`recipe_repro/README.md`), not on an ablation here.
- Core-mixer FLOPs are estimates.

## Where things are

- Code, README, figures, fragment: `research/token_routing/grad_composition/paramtype/` (`data/summary.json`,
  `data/ops_results.jsonl`).
- Raw outputs: sneetches `/data/prasann/grad_composition/paramtype/` (`pool_p5x8k/`, `heldout.npz`, `runs/`,
  `probe/<label>/rows/`).
- ops: 371 rows, metrics `gradcomp_pt_*`, run ids `gcpt-probe-<label>`.
- GPU use: training 1.9 GPU-h, probes ~1.0 GPU-h.
