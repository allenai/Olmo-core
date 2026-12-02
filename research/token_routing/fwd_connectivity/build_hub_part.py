"""Write hub_part.html: the "why the recipe works / analysis 2" fragment for the token-dropping hub (the main session
splices it in with hub_live/build_whyworks_part.py). Every number is read from data/summary.json.

    python build_hub_part.py data/summary.json hub_part.html
"""
import json
import sys

import numpy as np

S = json.load(open(sys.argv[1]))
TASKS = ["contradiction", "nq", "outlier", "oolong", "reorder"]
GOLD = ["contradiction", "nq", "outlier"]
LABS = S["labels"]
TRAINED = [l for l in LABS if l != "base"]


def pt(l, t):
    return S["conds"][l]["per_task"][t]


def tm(l, f, tasks=TASKS):
    return float(np.mean([f(pt(l, t)) for t in tasks]))


def rng(vals, k=100, nd=0):
    return f"{min(vals) * k:.{nd}f}-{max(vals) * k:.{nd}f}"


def rngv(vals, nd=2):
    return f"{min(vals):.{nd}f}-{max(vals):.{nd}f}"


nodes09 = [pt(l, t)["0.9"]["share_nodes"][0] for l in LABS for t in TASKS]
nodes05 = [pt(l, t)["0.5"]["share_nodes"][0] for l in LABS for t in TASKS]
q8n = [tm(l, lambda d: d["flow"]["sub"]["0.8"]["share_nodes"][0]) for l in LABS]
q8f = [tm(l, lambda d: d["flow"]["sub"]["0.8"]["dce"][0]) for l in LABS]
q8r = [tm(l, lambda d: d["flow"]["sub"]["0.8"]["dce_rand"][0]) for l in LABS]
q9n = [tm(l, lambda d: d["flow"]["sub"]["0.9"]["share_nodes"][0]) for l in LABS]
q9f = [tm(l, lambda d: d["flow"]["sub"]["0.9"]["dce"][0]) for l in LABS]
q9r = [tm(l, lambda d: d["flow"]["sub"]["0.9"]["dce_rand"][0]) for l in LABS]
top7 = [pt(l, t)["flow"]["doc_top_share_b7"][0] for l in LABS for t in TASKS]
top16 = [pt(l, t)["flow"]["doc_top_share_b16"][0] for l in LABS for t in TASKS]
gold_tok = tm("base", lambda d: d["class_tokens"][0] / sum(d["class_tokens"]), GOLD)
gold_rel16 = [tm(l, lambda d: d["flow"]["class_share"]["gold"][16], GOLD) for l in LABS]
pq_tok = tm("base", lambda d: d["class_tokens"][3] / sum(d["class_tokens"]), GOLD)
pq_rel0 = [tm(l, lambda d: d["flow"]["class_share"]["prompt_query"][0], GOLD) for l in LABS]
cut_f = {l: tm(l, lambda d: d["flow"]["recipe_cut"]["flow"]["dce"][0]) for l in LABS}
cut_r = {l: tm(l, lambda d: d["flow"]["recipe_cut"]["random"]["dce"][0]) for l in LABS}
ce_full = {l: {t: pt(l, t)["ce_full"][0] for t in TASKS} for l in LABS}
es = sorted({pt(l, t)["eval_size"] for l in LABS for t in TASKS})
W = "<b>⚠</b>"


def fig(name, title, cap):
    return (f'<figure><h3>{title}</h3><a href="figs/whyworks_a2_{name}.png" target="_blank" rel="noopener">'
            f'<img src="figs/whyworks_a2_{name}.png" alt="{title}" loading="lazy" style="width:100%;height:auto;'
            f'display:block;background:#fff;border-radius:4px"></a><figcaption>{cap}</figcaption></figure>')


verdict = (f"A dense forward pass is fully interconnected: tracing back from the answer, keeping per computation the "
           f"sources that hold 90% of it, reaches {rng(nodes09)}% of all (token × block) nodes, every token by block 30, "
           f"at every checkpoint and task. Graded by size, the part the answer needs is half to three quarters of the "
           f"graph (running only the nodes that hold 80% / 90% of the answer's relevance, {rng(q8n)}% / {rng(q9n)}% "
           f"of them, costs {rngv(q8f)} / {rngv(q9f, 3)} nats of answer CE; random nodes of the same classes "
           f"{rngv(q8r)} / {rngv(q9r)}), and within a document that relevance is spread thin: the top 20% "
           f"of its tokens hold {rng(top7)}% of it at block 7, the top 7% hold {rng(top16)}% at block 16. Training "
           f"(dense or the recipe) barely changes any of this. So the recipe's cut (20% / 7% of each document) drops "
           f"most of what the dense forward reads from a document: it cannot work because the dense model ignores "
           f"those tokens, training under the cut has to make up for them.")

figs = [
    fig("union_trace", "Tracing back from the answer reaches every token within two blocks",
        f"Share of the row's tokens needed at each block's input, tracing back from the answer-predicting positions "
        f"and keeping, at every mixer output, the sources that hold share p of it (base; mean of 5 tasks). From block "
        f"30 down every token is needed for p ≥ 0.8; even at p = 0.5, {rng(nodes05)}% of nodes are reached "
        f"(all 5 checkpoints)."),
    fig("flow_classes", "Where the answer's relevance sits, by depth",
        f"Relevance flow from the answer (each position splits its relevance between its residual and its mixer "
        f"sources by contribution size), contradiction / nq / outlier. Gold documents are {100 * gold_tok:.1f}% of the "
        f"tokens and hold {rng(gold_rel16, nd=1)}% of the relevance at block 16: the forward does not single them out. "
        f"The prompt and query ({100 * pq_tok:.1f}% of tokens) end up with {rng(pq_rel0)}% at the input, much of it "
        f"the first tokens (attention-sink-like). Dotted: the recipe's cuts at blocks 7 and 16."),
    fig("causal_check", "Does the relevance pick the part that matters?",
        f"Answer CE increase when block b runs only on the tokens holding share q of the relevance (nested from the "
        f"top), against random tokens with the same count per block and class. q = 0.8 keeps {rng(q8n)}% of nodes, "
        f"q = 0.9 {rng(q9n)}% (ΔCE {rngv(q9f, 3)} vs {rngv(q9r)}). Right: the recipe's own cut (20% of each "
        f"document from block 7, 7% from 16) by relevance vs at random: {rngv(list(cut_f.values()))} vs "
        f"{rngv(list(cut_r.values()))} nats; of the trained checkpoints the recipe's step 200 loses least to a random "
        f"cut ({cut_r.get('recipe_s200', float('nan')):.2f} vs dense step 200 {cut_r.get('dense_s200', float('nan')):.2f})."),
    fig("within_doc", "Inside a document, relevance is only ~2× concentrated",
        f"Share of a document's relevance held by its top 20% of body tokens at block 7 and its top 7% at block 16 "
        f"(dotted: uniform). {rng(top7)}% and {rng(top16)}% for every task and checkpoint, unchanged by training."),
]

ce_txt = ", ".join(f"{l} {min(ce_full[l].values()):.3f}-{max(ce_full[l].values()):.2f}" for l in LABS)
setup = (f"<p><b>Setup and limits.</b> Qwen3.5-4B (32 blocks: 8 full attention, 24 Gated DeltaNet); the 5 checkpoints of "
         f"analysis 1 (repaired base; dense full fine-tune and the recipe at steps 50 and 200 of one 402-step epoch on "
         f"the 5-task 8k pool; single seed; LoRA merged). Rows: analysis 1's held-out 8k rows (6k-10k tokens), {W} "
         f"eval_size {es[0]} per task (80 per checkpoint), teacher-forced answer CE per token (by checkpoint: "
         f"{ce_txt}; none saturated). Contribution size = norm of each source's term in a mixer output: exact for "
         f"attention up to a diagonal W_o norm (Spearman 0.9997 against exact), exact for DeltaNet by linearity in the "
         f"values with sources resolved to pieces of ≤ 128 tokens (the 4-tap conv is not split). Sizes measure "
         f"magnitude, not effect on the answer; the causal checks are the effect test. Forward only, ~2.2 GPU-h on "
         f"H200. Code and record: <code>research/token_routing/fwd_connectivity/</code>, "
         f"<code>records/forward-pass-connectivity.md</code>.</p>")

html = f"""<!-- WHYWORKS-A2:START -->
<div class="whyworks-a2">
<details class="sec" open>
<summary><h2>2 · How much of the dense forward pass the answer uses</h2><span class="n">4 figures</span></summary>
<div class="secbody">
<p class="verdict">{verdict}</p>
{chr(10).join(figs)}
{setup}
</div>
</details>
</div>
<!-- WHYWORKS-A2:END -->
"""
open(sys.argv[2], "w").write(html)
print(verdict)
