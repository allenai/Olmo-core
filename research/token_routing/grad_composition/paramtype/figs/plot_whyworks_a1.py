"""Figures for the "why the recipe works" hub tab, analysis 1 (gradient composition). Reads data/summary.json.

    python plot_whyworks_a1.py ../data/summary.json .
Writes whyworks_a1_{grad_vs_flops,by_block,token_classes,kept_tokens}.png and prints every plotted number.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

S = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
TASKS = S["tasks"]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
C1, C2, C3, C4, C5, C6 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10.5, "axes.titleweight": "bold", "legend.frameon": False,
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})


GOLD_TASKS = ["contradiction", "nq", "outlier"]  # tasks with a gold / distractor split


def tmean(cond, key, sub=None, tasks=None):
    """mean over tasks of per_task[task][key] (optionally [sub])."""
    vals = []
    for t in tasks or TASKS:
        d = S["conds"][cond]["per_task"].get(t)
        if d is None or key not in d:
            continue
        v = d[key] if sub is None else d[key].get(sub)
        if v is not None:
            vals.append(np.array(v, dtype=float))
    return np.mean(vals, 0) if vals else None


def esz(cond):
    return {t: S["conds"][cond]["per_task"][t]["eval_size"] for t in TASKS if t in S["conds"][cond]["per_task"]}


GROUPS = S["groups"]
SHOW = [g for g in GROUPS]


def fig_grad_vs_flops(dense, recipe):
    """per parameter type: share of |grad|^2 vs share of training FLOPs, dense FT (full-weight gradient) and the recipe
    (adapter gradient, recipe FLOPs)."""
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
    printed = {}
    gall = {}
    for cond, view, fk in [(dense, "full", "flops_dense_share"), (recipe, "lora", "flops_recipe_share")]:
        gall[view] = ([tmean(cond, f"grad_share_{view}", k).sum() for k in GROUPS],
                      [tmean(cond, fk, k).sum() for k in GROUPS])
    # rows: every group visible in either panel; the recipe panel leaves out what it does not train via adapters
    keep_all = [i for i in range(len(GROUPS)) if any(gall[v][0][i] > 0.002 or gall[v][1][i] > 0.002 for v in gall)]
    for ax, (cond, view, fk, title) in zip(axs, [(dense, "full", "flops_dense_share", "dense full fine-tuning"),
                                                 (recipe, "lora", "flops_recipe_share", "the recipe (LoRA r64 + token drop)")]):
        g, f = gall[view]
        keep = keep_all
        y = np.arange(len(keep))
        ax.barh(y - 0.2, [100 * g[i] for i in keep], 0.38, color=C1, label="gradient (share of |grad|²)")
        ax.barh(y + 0.2, [100 * f[i] for i in keep], 0.38, color=MUTED, alpha=0.55, label="training FLOPs")
        for yy, i in zip(y, keep):
            if view == "lora" and GROUPS[i] in ("LM head", "embeddings", "norms", "GDN A_log/dt_bias/conv"):
                ax.text(max(100 * f[i], 0) + 1, yy, "not an adapter", va="center", fontsize=8, color=MUTED)
                continue
            if GROUPS[i].startswith("mixer core"):
                ax.text(100 * f[i] + 1, yy, "no parameters", va="center", fontsize=8, color=MUTED)
                continue
            r = g[i] / f[i] if f[i] > 0 else float("inf")
            lab = f"{r:.1f}×" if np.isfinite(r) else "~0 FLOPs"
            ax.text(max(100 * g[i], 100 * f[i]) + 1, yy, lab, va="center", fontsize=8.5, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels([GROUPS[i] for i in keep])
        ax.invert_yaxis()
        ax.set_xlabel("% of total")
        ax.set_title(title)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        printed[title] = {GROUPS[i]: (round(100 * g[i], 1), round(100 * f[i], 1)) for i in keep}
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.99, 0.01, "label = gradient % / FLOP %", ha="right", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(OUT, "whyworks_a1_grad_vs_flops.png"), dpi=150)
    print("grad_vs_flops", json.dumps(printed))


def fig_by_block(conds):
    """gradient share per block (full-weight view), stacked by mixer / FFN, one panel per task; FLOP share line."""
    fig, axs = plt.subplots(len(conds), len(TASKS), figsize=(15, 2.5 * len(conds)), sharex=True, sharey="row")
    axs = np.atleast_2d(axs)
    parts = [("mixer", ["attn q/k/v/gate", "attn out", "GDN q/k/v", "GDN out gate", "GDN out", "GDN a/b proj (decay, beta)", "GDN A_log/dt_bias/conv"], C1),
             ("FFN", ["FFN up+gate", "FFN down"], C2), ("norms", ["norms"], C4)]
    x = np.arange(32)
    for r, (cond, lab) in enumerate(conds):
        for c, t in enumerate(TASKS):
            ax = axs[r, c]
            d = S["conds"][cond]["per_task"].get(t)
            if d is None:
                ax.axis("off")
                continue
            bot = np.zeros(32)
            for name, gs, col in parts:
                v = 100 * np.sum([np.array(d["grad_share_full"][g][:32]) for g in gs], 0)
                ax.bar(x, v, bottom=bot, color=col, width=0.8, label=name if (r, c) == (0, 0) else None)
                bot += v
            f = 100 * np.sum([np.array(d["flops_dense_share"][g][:32]) for g in GROUPS], 0)
            ax.step(x, f, where="mid", color=INK, lw=1.2, label="FLOP share" if (r, c) == (0, 0) else None)
            for L in (7, 16):
                ax.axvline(L - 0.5, color=MUTED, lw=0.8, ls=":")
            if r == 0:
                ax.set_title(f"{t} (eval_size {d['eval_size']})")
            if c == 0:
                ax.set_ylabel(f"{lab}\n% of |grad|²")
            ax.grid(axis="y", color=GRID)
            ax.set_axisbelow(True)
            if r == len(conds) - 1:
                ax.set_xlabel("block")
    fig.legend(loc="upper right", ncol=4, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(OUT, "whyworks_a1_by_block.png"), dpi=150)


def fig_token_classes(items):
    """additive (projection) share of |grad|^2 by token class, per stage; full-weight and adapter views."""
    cls = ["gold", "distractor", "marker", "prompt_query", "answer"]
    names = {"gold": "gold docs", "distractor": "other docs", "marker": "doc markers", "prompt_query": "prompt + query",
             "answer": "answer"}
    cols = [C3, C1, C4, C6, C2]
    stages = ["0-6", "7-15", "16-31"]
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(items) * 3 + 1.2))
    ylab, yi = [], 0
    printed = {}
    tok = None
    for cond, view, lab in items:
        for st in stages:
            v = tmean(cond, f"class_share_{view}_proj", f"{st}|all", GOLD_TASKS)
            if v is None:
                continue
            left = 0
            for k, c in enumerate(cls):
                w = 100 * v[k]
                ax.barh(yi, w, left=left, color=cols[k], height=0.72, label=names[c] if yi == 0 else None)
                left += w
            ylab.append(f"{lab}, blocks {st}")
            printed[ylab[-1]] = [round(100 * x, 1) for x in v]
            yi += 1
        yi += 0.5
        ylab.append("")
        tok = tmean(cond, "class_token_share", None, GOLD_TASKS)
    ax.set_yticks([i for i in np.arange(len(ylab)) * 1.0 if True][:0])
    ys, k = [], 0
    for lbl in ylab:
        ys.append(k)
        k += 0.5 if lbl == "" else 1
    ax.set_yticks([y for y, l in zip(ys, ylab) if l])
    ax.set_yticklabels([l for l in ylab if l])
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("% of |grad|² (additive projection share; negative = token pulls against the total)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=5, fontsize=8.5)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    if tok is not None:
        ax.text(1.0, -0.13, "share of tokens: " + ", ".join(f"{names[c]} {100 * tok[i]:.1f}%" for i, c in enumerate(cls)),
                transform=ax.transAxes, ha="right", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "whyworks_a1_token_classes.png"), dpi=150)
    print("token_classes", json.dumps(printed), "token share", None if tok is None else [round(100 * x, 1) for x in tok])


def fig_kept(recipe_conds):
    """cosine between the routed-pass gradient and the dense-pass gradient (adapter view) per stage, router vs random
    vs oracle keep at the same per-document counts."""
    fig, axs = plt.subplots(1, len(recipe_conds), figsize=(5.2 * len(recipe_conds), 3.8), sharey=True)
    axs = np.atleast_1d(axs)
    modes = [("random", MUTED), ("router", C1), ("oracle", C3)]
    printed = {}
    for ax, (cond, lab) in zip(axs, recipe_conds):
        groups = [("all", "all params"), ("mixer", None), ("FFN", None)]
        st = ["7-15", "16-31"]
        x = np.arange(len(st))
        for k, (m, col) in enumerate(modes):
            v = [tmean(cond, "routed", f"{m}|lora|{s}|all") for s in st]
            v = [float(a) if a is not None else np.nan for a in v]
            ax.bar(x + (k - 1) * 0.26, v, 0.24, color=col, label=m if ax is axs[0] else None)
            for xx, vv in zip(x + (k - 1) * 0.26, v):
                ax.text(xx, vv + 0.01, f"{vv:.2f}", ha="center", fontsize=8, color=INK)
            printed[f"{lab}|{m}"] = [round(a, 3) for a in v]
        ax.set_xticks(x)
        ax.set_xticklabels([f"blocks {s}\n(keep {'20' if s == '7-15' else '7'}% of doc tokens)" for s in st])
        ax.set_ylim(0, 1.05)
        ax.set_title(lab)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("cos(routed gradient, dense gradient)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 1.0),
               title="which tokens are kept (same count per document)", title_fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(os.path.join(OUT, "whyworks_a1_kept_tokens.png"), dpi=150)
    print("kept", json.dumps(printed))


if __name__ == "__main__":
    conds = S["conds"]
    dense = "dense_s50" if "dense_s50" in conds else next(c for c in conds if c.startswith("dense"))
    recipe = "recipe_s50" if "recipe_s50" in conds else next(c for c in conds if c.startswith("recipe"))
    fig_grad_vs_flops(dense, recipe)
    fig_by_block([(c, {"base": "base", "dense_s50": "dense, step 50", "dense_s200": "dense, step 200"}.get(c, c))
                  for c in ("base", "dense_s50", "dense_s200") if c in conds])
    fig_token_classes([(c, v, lab) for c, v, lab in [("base", "full", "base, full weights"),
                                                       (dense, "full", "dense step 50, full weights"),
                                                       (recipe, "lora", "recipe step 50, adapters")] if c in conds])
    fig_kept([(c, {"recipe_s50": "recipe, step 50", "recipe_s200": "recipe, step 200"}[c])
              for c in ("recipe_s50", "recipe_s200") if c in conds])
