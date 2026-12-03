---
title: Are larger Qwen3.5 models more robust to FLOP-dropping? (early held-out CE, 4B / 9B / 27B)
date: 2026-12-02
updated: 2026-12-02
experiment: sparsity_scale
area: token_routing
kind: result
status: current (early single-seed read)
superseded_by:
artifact:
summary: No sign of it. On the kl16k held-out-CE setup stopped at step 75 (single seed, eval_size 144), dropping more than the 20%/7% recipe costs at least as much at 9B as at 4B (5%/1.75% +0.051 -> +0.075; first cut at block 3 +0.17 -> +0.19; 2.5%/0.9% +0.24 -> +0.70), and 27B (post-trained) loses +0.36 at 2.5%. The recipe's own gap to dense LoRA is the same at 4B and 9B (0.03). LR not tuned at 9B / 27B, so the 2.5% divergence may be an LR instability. 10.0 GPU-h.
---
# Are larger models more robust to FLOP-dropping?

Prasann's question (hub tab "Why the recipe works", analysis 3). He asked for a plan under about 10 GPU-h, early signals allowed.

## Verdict
No sign of it; all single seed, eval_size 144 (48 per task, under 500). Table: extra held-out CE over the same-size recipe,
mean of the probes at steps 50 and 75 (paired SE over rows in brackets, seed noise not included).

| arm | 4B | 9B | 27B (post-trained) |
|---|---|---|---|
| 5% / 1.75% (k5) | +0.051 (0.006) | +0.075 (0.006) | not run |
| 2.5% / 0.9% (k2.5) | +0.237 (0.007) | +0.698 (0.014) | +0.359 (0.005) |
| first cut at block 3 (cut3) | +0.174 (0.012) | +0.191 (0.014) | not run |
| dense LoRA (reference) | -0.027 (0.008) | -0.030 (0.007) | not run |

k20 early CE: 4B 0.192, 9B 0.183, 27B 0.158 (step-75 CE 0.174 / 0.164 / 0.137; step 0: 1.055 / 0.985 / 0.676). FLOPs-to-match
dense LoRA at each arm's step-75 CE: k20 2.5x (4B) / 2.1x (9B); k5 1.4x / 1.2x; cut3 and k2.5 below 1 (about 0.6x / 0.5x and
0.6x / 0.1x; from dense LoRA's first few steps, so imprecise). Penalty at matched PF against k20: k5 +0.023 (4B) /
+0.036 (9B); cut3 +0.15 / +0.19; k2.5 +0.14 / +0.69.

## Caveats
- **9B and 27B k2.5 rise after step 10** (9B 0.74, 0.86, 0.89, 0.88 at steps 10-75; 4B falls). LoRA LR 1e-5 was not tuned at 9B / 27B,
  so this may be instability, not lost information. No LR check was run (budget).
- Early CE measures learning speed. On the old 4B runs k10 / k5 / k2.5 keep their order to the end (0.136 / 0.145 / 0.174).
- The 4B k20 rerun (same seed and code path, newer trainer commit) read 0.192 vs the earlier 0.213: rerun noise or code drift,
  about 0.02. All 4B arms here were rerun on the same commit as 9B / 27B for that reason; the first reading is not mixed in.
- The per-document floor makes k2.5 keep about 3.3% at the first cut and 2.1% at the second.
- 27B ran 8 GPUs at micro-batch 1 and the cuts at relative depth (14 / 32); its data order on rank 0 is the same rows split
  differently. Only k20 and k2.5 were run, with no dense reference.

## Setup
Harness of `early_loss_proxy` (kl16k pool, `heldout_kl.npz` kl16k set; 16 rows/step; micro-batch 2, 1 at 27B; LR 1e-5 LoRA r64, scale 32;
225-step schedule stopped at step 75). Change: `launch_proxy_beaker.py --scale` (trainer `--model-scale`), `launch.py` here.
Beaker jobs (all registered under `sparsity_scale`): msd9b 01M8WQKDR15SHEB3YGT08DXDZ1, 01M8WS771DCSMBWCYAQ9GVK17S, 01M8WS8C2WJ2WFADENQBCSX51Q;
msd4b 01M8WQMF1P5CZQNKFMJ92EC9FV, 01M8WS9HXYND2NP2DD8H2ENK3B; msd27b 01M8WSANKGHFN87GS9E3AVDEP3. Commit 734ef28cb (first two), later ones the
branch tip. 10.0 GPU-h of run wall time. Peak memory 32 GiB (4B), 50 GiB (9B), 48 GiB (27B, 8 GPUs).

## Not done
Second seed; LR check at 9B / 27B; 27B k5 / cut3 / dense LoRA; dense full fine-tune; 2B.
