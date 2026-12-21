# Additive LeakySFT on six sources

Five authorized arms: regular SFT; additive with boundary masking at 0.1/0.3/0.5;
unmasked additive at 0.3. All use the same fresh packed stream, one epoch, 32K
windows, global batch 65,536, two-GPU FSDP, LR1e-5 linear/3% warmup, seed34521,
and the original dense-longmino step2385 base. Attention remains example-isolated
with all internal documents visible. The SFT control selects the normal SFT path.

Data: xlong5 256K-source full shards, complete examples filtered <=32768, plus
Qwen3.5 Dolci. Filtering precedes sampling. Target content proportions are 75%
tasks / 25% Dolci, with task weights contradiction/NQ/OOLONG/rerank/outlier
2/1/1/1.5/1.5. Stream budget = sum of retained task tokens / .75; each source is
sampled deterministically (repetition cap8). One epoch means one pass through
that sampled stream, not each raw source exactly once. Prepared manifest records
realized examples/tokens/output targets/boundaries per source and all array hashes.

CPT excludes only the first target token of each Claim/Document/item header;
OOLONG uses each item line containing literal `||`. The first unit is included
in this rule, as in the contradiction experiment. Dolci is unmasked irrespective
of text content. Masks are source-aware, computed offline with exact tokenization
round trips, and protected against overlap with SFT targets and padding. The
boundary sidecar is identical in every arm; only the masked arms enable it.

`prep.py` filters, samples and packs once. `verify_prepared.py` independently
checks hashes, all masks and 64 shifted-label samples. Odd pack counts are made
even by splitting a multi-example window at an existing example boundary, never
by dropping or duplicating examples or adding an all-padding training batch.
`smoke.py` runs three actual Qwen3.5 updates. `launch.py` requires the verified
manifest plus matching successful smoke proof before submitting training.
All jobs use Jupiter, urgent priority, min-runtime1h, pushed source refs.
