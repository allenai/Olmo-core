"""Write hub_part.html: the "why the recipe works / analysis 1" fragment for the token-dropping hub (main session splices
it in). Every number is read from data/summary.json; the prose around them is fixed here.

    python build_hub_part.py data/summary.json hub_part.html
"""
import json
import sys

import numpy as np

S = json.load(open(sys.argv[1]))
TASKS = S["tasks"]
GOLD = ["contradiction", "nq", "outlier"]


def tm(cond, key, sub=None, tasks=None):
    v = []
    for t in tasks or TASKS:
        d = S["conds"].get(cond, {}).get("per_task", {}).get(t)
        if d and key in d:
            x = d[key] if sub is None else d[key].get(sub)
            if x is not None:
                v.append(np.array(x, float))
    return np.mean(v, 0) if v else None


def gsum(cond, view, g):
    return float(tm(cond, f"grad_share_{view}", g).sum())


def fsum(cond, fk, g):
    return float(tm(cond, fk, g).sum())


def ev(cond):
    return {t: S["conds"][cond]["per_task"][t]["eval_size"] for t in TASKS if t in S["conds"][cond]["per_task"]}


def ce(cond):
    return {t: S["conds"][cond]["per_task"][t]["ce"] for t in TASKS if t in S["conds"][cond]["per_task"]}


D, R = "dense_s50", "recipe_s50"
n_rows = sum(ev(D).values())
W = "<b>⚠</b>"
# headline numbers
gdn_small = gsum(D, "full", "GDN A_log/dt_bias/conv")
norms = gsum(D, "full", "norms")
head = gsum(D, "full", "LM head")
head_f = fsum(D, "flops_dense_share", "LM head")
ffn_g = gsum(D, "full", "FFN up+gate") + gsum(D, "full", "FFN down")
ffn_f = fsum(D, "flops_dense_share", "FFN up+gate") + fsum(D, "flops_dense_share", "FFN down")
attn_g = gsum(D, "full", "attn q/k/v/gate") + gsum(D, "full", "attn out")
attn_f = fsum(D, "flops_dense_share", "attn q/k/v/gate") + fsum(D, "flops_dense_share", "attn out")
late_g = float(np.mean([sum(np.array(tm(D, "grad_share_full", g))[16:32].sum() for g in S["groups"])]))
late_f = float(np.mean([sum(np.array(tm(D, "flops_dense_share", g))[16:32].sum() for g in S["groups"])]))
cls7 = tm(D, "class_share_full_proj", "7-15|all", GOLD)
cls16 = tm(D, "class_share_full_proj", "16-31|all", GOLD)
tok = tm(D, "class_token_share", None, GOLD)
conc = {st: tm(D, "concentration_distractor", f"full|proj|{st}|all") for st in ("7-15", "16-31")}
cos = {(m, st): tm(R, "routed", f"{m}|lora|{st}|all") for m in ("router", "random", "oracle") for st in ("7-15", "16-31")}
cos2 = {(m, st): tm("recipe_s200", "routed", f"{m}|lora|{st}|all") for m in ("router", "random", "oracle")
        for st in ("7-15", "16-31")} if "recipe_s200" in S["conds"] else {}
cap = {(m, st): tm(R, "captured_share", f"{m}|lora|{st}|all") for m in ("router", "random", "oracle")
       for st in ("7-15", "16-31")}
p = lambda x: f"{100 * x:.0f}%"  # noqa: E731
f2 = lambda x: f"{x:.2f}"  # noqa: E731


def FIG(src, title, cap_):
    return (f'<figure><h3>{title}</h3><a href="{src}" target="_blank" rel="noopener"><img src="{src}" alt="{title}" '
            f'loading="lazy" style="width:100%;height:auto;display:block;background:#fff;border-radius:4px"></a>'
            f'<figcaption>{cap_}</figcaption></figure>')


def SEC(title, n, body, open_=False):
    return (f'<details class="sec"{" open" if open_ else ""}>\n<summary><h2>{title}</h2><span class="n">{n}</span>'
            f'</summary>\n<div class="secbody">\n{body}\n</div>\n</details>')


verdict = (
    f"The recipe drops what carries little gradient per FLOP: inside the documents the answer gradient sits on a few "
    f"percent of tokens, the router's 20% / 7% keep points the adapter gradient about as well as an oracle keep at the "
    f"same counts (cos {f2(cos[('router', '7-15')])} / {f2(cos[('router', '16-31')])} vs oracle "
    f"{f2(cos[('oracle', '7-15')])} / {f2(cos[('oracle', '16-31')])}, random {f2(cos[('random', '7-15')])} / "
    f"{f2(cos[('random', '16-31')])}), and the dense FLOPs it never spends (late blocks, the LM head) carry far less "
    f"gradient than FLOPs.")

figs = [
    FIG("figs/whyworks_a1_grad_vs_flops.png", "Gradient share vs FLOP share, by parameter type",
        f"Share of the squared answer-loss gradient (blue) and of training FLOPs (grey) per parameter type, mean of 5 "
        f"tasks at step 50 ({W} eval_size 16 per task). Dense: attention projections carry "
        f"{p(attn_g)} of the gradient on {p(attn_f)} of FLOPs, the LM head {p(head)} on {p(head_f)}; the GDN "
        f"decay / step-size / conv parameters ({p(gdn_small)}) cost almost nothing and the recipe freezes them. "
        f"Right: the recipe's adapter gradient against its own FLOPs."),
    FIG("figs/whyworks_a1_by_block.png", "Gradient by block",
        f"Share of |grad|² per block (full weights), mixer vs FFN, against each block's FLOP share (line); dotted lines "
        f"= the recipe's cuts at blocks 7 and 16. In the dense model at step 50 blocks 16-31 carry {p(late_g)} of the "
        f"gradient on {p(late_f)} of the FLOPs."),
    FIG("figs/whyworks_a1_token_classes.png", "Which tokens the gradient comes from",
        f"Additive share of |grad|² by token class and stage (contradiction, nq, outlier only: the tasks with gold "
        f"documents). Gold documents are {p(tok[0])} of tokens but {p(cls7[0])} of the blocks 7-15 gradient in the "
        f"dense model at step 50; other documents are {p(tok[1])} of tokens and {p(cls7[1])} / {p(cls16[1])} of it in "
        f"blocks 7-15 / 16-31. Within those other-document tokens, {p(conc['7-15'][1])} / {p(conc['16-31'][1])} of them "
        f"hold 90% of the positive gradient mass."),
    FIG("figs/whyworks_a1_kept_tokens.png", "Does the router keep the right tokens?",
        f"Cosine between the adapter gradient of the recipe's routed forward and of the dense forward, after each cut, "
        f"for the router's keep and for a random and an oracle keep (top tokens by the dense gradient projection) with "
        f"the same per-document counts. The kept tokens alone also hold {p(cap[('router', '7-15')])} / "
        f"{p(cap[('router', '16-31')])} of the dense projection (random {p(cap[('random', '7-15')])} / "
        f"{p(cap[('random', '16-31')])})."),
]

ces = {c: ce(c) for c in S["conds"]}
limits = (
    f"<p class=\"note\"><b>Setup and limits.</b> Qwen3.5-4B from the repaired base; dense full fine-tune (LR 5e-6) and "
    f"the recipe (LR 1e-5) trained for this analysis on a 5-task 8k pool (fast8k rows for contradiction / nq / "
    f"outlier / oolong, new4 8k rows for reorder), one-epoch LR schedule, checkpoints at steps 50 and 200; one seed. "
    f"Probe rows are held out (md5-checked): {W} eval_size 16 per task, 80 rows per checkpoint, 6-10k tokens. "
    f"Per row: teacher-forced mean answer CE, one backward with a hook on every linear; token shares are the additive "
    f"projection ⟨g_t, g⟩/|g|² (sums to 1 per matrix), checked against autograd (relative error ≤ 0.003). The full-"
    f"weight view is dense fine-tuning's gradient, the adapter view is the recipe's (LoRA r64). Mean answer CE at step "
    f"50: dense {np.mean(list(ces[D].values())):.3f}, recipe {np.mean(list(ces[R].values())):.3f} (base "
    f"{np.mean(list(ces['base'].values())):.2f}); none saturated. Gradients are per row, not per 16-row batch. FLOPs "
    f"count linears exactly (6·in·out per token dense; 4·in·out + adapter under the recipe) and the attention / "
    f"DeltaNet core as an estimate. Code and record: <code>research/token_routing/grad_composition/paramtype/</code>, "
    f"<code>records/gradient-composition-by-param-type.md</code>.</p>")

body = f'<p class="verdict">{verdict}</p>\n' + "\n".join(figs) + "\n" + limits
html = (f'<!-- WHYWORKS-A1:START -->\n<div class="whyworks-a1">\n'
        + SEC("1 · Where the gradient is: blocks, parameter types, tokens", "4 figures", body, open_=True)
        + "\n</div>\n<!-- WHYWORKS-A1:END -->\n")
open(sys.argv[2], "w").write(html)
print(html)
