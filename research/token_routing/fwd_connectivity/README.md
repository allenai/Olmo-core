# fwd_connectivity: how much of the dense forward pass the answer uses ("why the recipe works", analysis 2)

Prasann (2026-12-01), experiment `tokdrop_lr`. Record: `records/forward-pass-connectivity.md`. Hub fragment:
`hub_part.html` (spliced into the hub by the main session), figures `figs/whyworks_a2_*.png`.

Question: trace back from the answer tokens of a long-context task through a dense Qwen3.5-4B forward pass. What share of
the computation graph contributes to the answer, which parts (token classes, blocks, mixer vs FFN), does it change
with training (dense full fine-tune vs the recipe), and does it differ by task?

## Method (forward only, no gradients)

One instrumented dense forward per row. Every mixer output is split into per-source contributions:

- **Full attention** (blocks 3, 7, ..., 31): source = key token j; size of j's contribution to query i =
  Σ_h a_ijh · |W_o,h (g_ih ⊙ v_jh)|, with |W_o,h x| approximated by the diagonal of W_o,hᵀW_o,h (checked against the
  exact norm on sampled edges: Spearman 0.9997, median ratio 0.93-1.00).
- **Gated DeltaNet** (the other 24 blocks): with gates, keys and β fixed from the forward, the delta-rule recurrence is
  linear in the values, so the output is exactly Σ_s o⁽ˢ⁾, one kernel call per source with v zeroed elsewhere (sum
  matches the real output to 0.2%, bf16). Sources are segment-aligned pieces of ≤ 128 tokens (a document, a marker
  run, the prompt, the query, the answer), so DeltaNet edges resolve to pieces, not tokens. The 4-tap short conv
  inside q/k/v is not split. The gated RMSNorm after the kernel is linear in o⁽ˢ⁾ given the full output's 1/rms
  (checked: 1e-5).
- **Residual stream**: always kept (token i → itself). **FFNs** are per-token nodes with no read edges.

Two ways to read the graph from the answer back:

1. **Union trace (Prasann's static threshold).** Start at the positions that predict answer tokens; at each block from
   31 down to 0 every needed position keeps the smallest set of its sources holding a share p of its mixer output;
   their tokens become needed. Gives the needed tokens per block (nested) and the share of (token × block) nodes.
2. **Relevance flow** (rollout with contribution sizes). Relevance 1 starts on the answer-predicting positions; at each
   block every position splits its relevance between its residual (weight = |block input|, the FFN goes with it) and
   its mixer sources (weights above), in proportion. DeltaNet piece relevance is spread over the piece's tokens by
   write strength β·|v|. Gives the relevance on every (token, block).

Causal checks (forward passes that run block b on a token subset only, original RoPE positions: the recipe's own
mid-stack drop): (a) the union-trace sets at p = 0.9; (b) the tokens holding share q ∈ {0.5, 0.8, 0.9} of relevance at
each block (nested from the top), each against a random set with the same count per block and token class; (c) the
recipe's cut (all tokens through block 6, per document the top 20% of body tokens from block 7 and the top 7% from
block 16, non-body tokens always kept), chosen by relevance vs at random (2 draws).

## Files

| file | what |
|---|---|
| `fwd_trace.py` | the probe: capture, decomposition, union trace, relevance flow, causal checks; `--check` = validation on the first row of each task |
| `run_trace.sbatch` | one 1-GPU job per checkpoint (jsteinhardt `preemptive_high`, sneetches) |
| `analyze.py` | rows → `data/summary.json` |
| `figs/plot_whyworks_a2.py` | figures `figs/whyworks_a2_*.png` (prints every plotted number) |
| `build_hub_part.py` | `hub_part.html` from `data/summary.json` |

## Data, checkpoints, runs

Rows: analysis 1's held-out file (`/data/prasann/grad_composition/paramtype/heldout.npz` on sneetches; 64 rows per
task at 6k-10k tokens, md5-checked against training), first 16 rows per task of contradiction, nq, outlier, oolong,
reorder (⚠ eval_size = 16 per task, 80 rows per checkpoint). Checkpoints (analysis 1's, single seed): the repaired base
`q35-4b-base-markerfix`, dense full fine-tune steps 50 and 200, the recipe (LoRA r64 + router 7:0.2,16:0.07, merged into
the weights for this probe) steps 50 and 200; `runs/gcpt-{dense,recipe}-p5x8k-s200/` on sneetches.

Outputs on sneetches `/data/prasann/fwd_connectivity/out/<label>/rows/<task>_<j>.{json,npz}` (npz: needed-token
bitmaps per p, relevance per block, token classes, norms; ~1 MB per row). Code staged at
`/data/prasann/fwd_connectivity/code_<sha>` (git archive via srun stdin).

```bash
C=/data/prasann/fwd_connectivity/code_<sha>
sbatch -w sneetches --export=ALL,CODE=$C,CKPT=<stepdir>,KIND=base|dense|recipe,LABEL=<label>,N=16 \
  research/token_routing/fwd_connectivity/run_trace.sbatch
python analyze.py --root /data/prasann/fwd_connectivity/out --labels base,dense_s50,dense_s200,recipe_s50,recipe_s200 --out data/summary.json
python figs/plot_whyworks_a2.py data/summary.json figs && python build_hub_part.py data/summary.json hub_part.html
```

## Status (2026-12-01)

First complete pass done: 5 checkpoints × 5 tasks × 16 rows (⚠ eval_size 16 per task), ~2.2 GPU-h. Findings and
tables: `records/forward-pass-connectivity.md`. Not done: 32 or 64 rows per task (Prasann's call; ~2.3 GPU-h per
extra 16 rows), other lengths, a second training seed.
