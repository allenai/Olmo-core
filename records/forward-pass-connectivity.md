---
title: How much of the dense forward pass the answer uses (forward connectivity, "why the recipe works" analysis 2)
date: 2026-12-01
updated: 2026-12-01
experiment: tokdrop_lr
area: token_routing
kind: result
status: current
superseded_by:
artifact:
summary: Qwen3.5-4B's dense forward on 8k CTC rows is fully interconnected - tracing back from the answer while keeping each mixer output's sources that hold 90% of it reaches 97-99% of (token x block) nodes, every token by block 30, at every checkpoint and task. Graded by contribution size (relevance flow), the nodes holding 80% / 90% of the answer's relevance (41-54% / 66-76% of nodes) keep answer CE within 0.03-0.11 / 0.01-0.03 nats (random same-class nodes 0.20-0.44 / 0.05-0.16); within a document relevance is only ~2x concentrated (top 20% of tokens 35-45% at block 7, top 7% 12-14% at block 16), unchanged by dense or recipe training. eval_size 16 per task, single seed.
---
# How much of the dense forward pass the answer uses

Prasann's question (2026-12-01): how interconnected is a default (dense) forward pass? Tracing back from the answer
tokens, what share of the computation graph, and which components, contribute to the final answer; does it change over
training and across tasks? This is analysis 2 of the hub's "Why the recipe works" tab (analysis 1 = gradient
composition, `research/token_routing/grad_composition/paramtype/`). Code, method details and rerun commands:
`research/token_routing/fwd_connectivity/README.md`; hub fragment `hub_part.html`, figures `figs/whyworks_a2_*.png`,
aggregates `data/summary.json`. Branch `claude/whyworks-fwd-connectivity-161b98`.

## Design (agreed with Prasann in the session)

Forward-only, static: decompose every mixer output into per-source terms and threshold them, instead of a gradient
attribution, with removal forwards only as the check. Full attention: source = key token, size
Σ_h a_ijh |W_o,h(g ⊙ v_j)| (diagonal W_o norm; Spearman 0.9997 vs exact on sampled edges). Gated DeltaNet: the
delta-rule recurrence is linear in the values given the forward's gates, so the output splits exactly over source
pieces (≤ 128 tokens, segment-aligned; sum matches the real output to 0.2% in bf16). Residual always kept; FFN = a
per-token node.

- **Union trace** (Prasann's threshold): every needed position keeps the sources holding share p of its mixer output;
  their tokens become needed one block down.
- **Relevance flow** (added after the union trace saturated on the smoke test): relevance 1 on the answer-predicting
  positions, split at each block between residual (|x_i|) and mixer sources in proportion to their sizes.
- **Causal checks**: run block b on a token subset only (original positions; the recipe's mid-stack drop), against
  random tokens with the same count per block and token class; and the recipe's 20%/7% per-document cut chosen by
  relevance vs at random.

Rows: analysis 1's held-out 8k rows (6k-10k tokens), first 16 per task of contradiction / nq / outlier / oolong /
reorder. ⚠ eval_size = 16 per task (80 per checkpoint); the warnings from `ops result add --check` about the binomial
error bar do not apply (these are CE / share metrics, not right/wrong grades), but 16 rows per cell is small. Checkpoints
(analysis 1's, single seed): repaired base, dense full fine-tune and the recipe at steps 50 and 200 of a 402-step epoch.
Answer CE per token is 0.2-0.3 for the trained checkpoints and 1.5 for the base: none saturated. Compute: ~2.2 GPU-h
(sneetches H200, 5 one-GPU jobs, slurm 5269763-5269767; smoke tests 5269618/5269624/5269631). Results recorded with
`ops result add --check` under run ids `fwdconn-<checkpoint>-n16`.

## Results

Mean of 5 tasks per checkpoint:

| checkpoint | answer CE | union nodes @p=0.9 | flow q=0.8: nodes / ΔCE / random | flow q=0.9: nodes / ΔCE / random | recipe cut ΔCE relevance / random |
|---|---|---|---|---|---|
| base | 1.548 | 97.6% | 41% / 0.030 / 0.204 | 66% / 0.014 / 0.053 | 0.39 / 0.29 |
| dense_s50 | 0.258 | 98.2% | 54% / 0.089 / 0.351 | 76% / 0.013 / 0.131 | 0.54 / 0.62 |
| dense_s200 | 0.204 | 98.1% | 53% / 0.064 / 0.218 | 76% / 0.012 / 0.133 | 0.55 / 0.61 |
| recipe_s50 | 0.273 | 98.2% | 51% / 0.111 / 0.442 | 74% / 0.027 / 0.156 | 0.44 / 0.52 |
| recipe_s200 | 0.227 | 98.4% | 53% / 0.083 / 0.274 | 76% / 0.012 / 0.135 | 0.36 / 0.43 |

By task:

| task | flow q=0.8 ΔCE relevance / random (mean of trained ckpts) | recipe cut, relevance − random (trained) | top-20% share @7 | top-7% share @16 |
|---|---|---|---|---|
| contradiction | 0.116 / 0.246 | −0.070 | 36% | 12% |
| nq | −0.009 / 0.055 | −0.238 | 43% | 13% |
| outlier | 0.028 / 0.306 | −0.019 | 40% | 13% |
| oolong | 0.054 / 0.506 | +0.013 | 42% | 14% |
| reorder | 0.245 / 0.494 | −0.033 | 38% | 12% |

Reading:

1. **Fully interconnected.** With a 90% threshold per computation, the 1-5 answer positions need 23% of the row's
   tokens at block 31's input and every token from block 30 down (p ≥ 0.8); even p = 0.5 reaches 81-97% of nodes. One
   Gated DeltaNet read spreads over hundreds of source pieces, so a single block below the last attention layer already
   touches the whole row. Same at every checkpoint and task: training does not make the forward sparser.
2. **Graded, the needed part is half to three quarters of the graph.** Running only the tokens holding 80% of the
   relevance (41-54% of nodes) costs 0.03-0.11 nats; random same-class nodes 0.20-0.44. At 90% (66-76% of nodes) the
   cost is 0.01-0.03 vs 0.05-0.16. The relevance ranking is informative (beats random on 38-100% of rows per checkpoint × task cell, usually most), but
   nothing near the recipe's budget is lossless.
3. **Within documents relevance is spread thin**: the top 20% of a document's tokens hold 35-45% of its relevance at
   block 7, the top 7% hold 12-14% at block 16 (uniform: 20% / 7%), identical across checkpoints and tasks.
4. **Gold documents are not singled out by the forward**: on contradiction / nq / outlier they are 3.3% of tokens and
   hold 2.8-3.9% of the relevance at block 16. The prompt + query (1.2% of tokens) end with 66-68% of the relevance at
   the input, largely on the first tokens (sink-like; a known bias of rollout-style flows).
5. **Link to the recipe.** Applied to the dense-evaluated checkpoints, the recipe's cut costs 0.36-0.62 nats whether
   tokens are picked by relevance or at random (relevance helps on nq, −0.24, little elsewhere). Of the trained
   checkpoints the recipe's own step 200 loses least to a random cut (0.43 vs 0.61 for dense step 200; contradiction
   0.21 vs 1.03). So the recipe discards most of what the dense forward reads from each document; it does not work
   because the dense forward already ignores those tokens, and training under the cut makes up for them.

## Limits

- Contribution size measures magnitude, not effect on the answer; the causal checks are the effect test, and they
  test token sets (union over queries), not single edges.
- DeltaNet sources are pieces of ≤ 128 tokens (token level inside a piece by write strength β·|v|); the 4-tap conv
  inside q/k/v is not split.
- Relevance flow drifts towards the first tokens (sink); the gold / distractor comparison uses the same flow for both.
- eval_size 16 per task, one seed per checkpoint, 8k rows only; teacher-forced answer CE, not the generation score.
