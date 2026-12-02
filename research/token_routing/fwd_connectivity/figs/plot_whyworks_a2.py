"""Figures for the "why the recipe works" hub tab, analysis 2 (forward-pass connectivity). Reads data/summary.json.

    python plot_whyworks_a2.py ../data/summary.json .
Writes whyworks_a2_{share_vs_p,causal_check,depth_by_class,checkpoints}.png and prints every plotted number.
Style follows analysis 1 (plot_whyworks_a1.py): white background, few colours.
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

S = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
C1, C2, C3, C4, C5, C6 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10.5, "axes.titleweight": "bold", "legend.frameon": False,
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
TASKS = ["contradiction", "nq", "outlier", "oolong", "reorder"]
TCOL = dict(zip(TASKS, [C1, C2, C3, C4, C6]))
LABELS = S["labels"]
LNAME = {"base": "base", "dense_s50": "dense FT, step 50", "dense_s200": "dense FT, step 200",
         "recipe_s50": "recipe, step 50", "recipe_s200": "recipe, step 200"}
LCOL = {"base": MUTED, "dense_s50": "#9cc3ee", "dense_s200": C1, "recipe_s50": "#f4b393", "recipe_s200": C2}
PS = S["ps"]
REF = "base" if "base" in LABELS else LABELS[0]
P0 = "0.9"


def pt(lab, t):
    return S["conds"][lab]["per_task"].get(t)


def tasks_of(lab):
    return [t for t in TASKS if pt(lab, t)]


def save(fig, name):
    fig.savefig(f"{OUT}/whyworks_a2_{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote whyworks_a2_{name}.png")


def fig_share_vs_p():
    """share of (token, block) nodes the answer needs vs the per-computation coverage p, one line per task (base)."""
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    for t in tasks_of(REF):
        y = [100 * pt(REF, t)[str(p)]["share_nodes"][0] for p in PS]
        e = [100 * pt(REF, t)[str(p)]["share_nodes"][1] for p in PS]
        ax.errorbar(PS, y, yerr=e, color=TCOL[t], marker="o", ms=4, lw=1.6, capsize=2, label=t)
        print("share_vs_p", REF, t, [round(v, 2) for v in y])
    ax.set_xlabel("share p of each computation kept (per mixer output)")
    ax.set_ylabel("% of (token × block) nodes the answer needs")
    ax.set_title(f"How much of the dense forward the answer reaches ({LNAME.get(REF, REF)})")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(fontsize=8.5, loc="upper left")
    save(fig, "share_vs_p")


def fig_causal_check():
    """CE increase when the forward runs only on the traced sub-graph vs a class-matched random one (mean of tasks)."""
    cps = [str(p) for p in S["check_ps"]]  # union checks (p) 
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axs[0]
    x = np.arange(len(cps))
    w = 0.8 / max(1, len(LABELS))
    for k, lab in enumerate(LABELS):
        ts = tasks_of(lab)
        ys = [np.mean([pt(lab, t)[p]["dce_sub"][0] for t in ts]) for p in cps]
        yr = [np.mean([pt(lab, t)[p]["dce_rand"][0] for t in ts]) for p in cps]
        ax.bar(x + (k - (len(LABELS) - 1) / 2) * w, ys, w * 0.9, color=LCOL.get(lab, C1), label=LNAME.get(lab, lab))
        print("causal", lab, "traced", np.round(ys, 4).tolist(), "random", np.round(yr, 3).tolist())
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"p={p}" for p in cps])
    ax.set_ylabel("answer CE increase (nats / token)")
    ax.set_title("Traced sub-graph only: answer CE change")
    ax.legend(fontsize=7.5, ncol=1)
    ax = axs[1]
    for k, lab in enumerate(LABELS):
        ts = tasks_of(lab)
        yr = [np.mean([pt(lab, t)[p]["dce_rand"][0] for t in ts]) for p in cps]
        ax.plot(x, yr, color=LCOL.get(lab, C1), marker="o", ms=4, lw=1.4)
    ax.set_xticks(x)
    ax.set_xticklabels([f"p={p}" for p in cps])
    ax.set_title("Same counts, random tokens")
    ax.set_ylabel("answer CE increase (nats / token)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    save(fig, "causal_check")


def fig_depth_by_class():
    """share of each token class needed at the input of each block (p = 0.9), base vs the latest recipe checkpoint."""
    labs = [REF] + [l for l in ("recipe_s200", "dense_s200") if l in LABELS][:1]
    fig, axs = plt.subplots(1, len(labs), figsize=(5.2 * len(labs), 3.8), sharey=True, squeeze=False)
    gold_tasks = ["contradiction", "nq", "outlier"]
    for ax, lab in zip(axs[0], labs):
        for c, col, ts in [("gold", C3, gold_tasks), ("distractor", C2, gold_tasks), ("marker", C4, TASKS),
                           ("prompt_query", C6, TASKS)]:
            v = [pt(lab, t)[P0][f"frac_{c}_by_block"] for t in ts if pt(lab, t) and pt(lab, t)[P0][f"frac_{c}_by_block"]]
            if not v:
                continue
            y = 100 * np.mean(v, 0)
            ax.plot(range(32), y, color=col, lw=1.8, label=c.replace("_", " / "))
            print("depth", lab, c, [round(float(y[b]), 1) for b in (0, 7, 16, 24, 31)])
        for b, f in ((7, 20), (16, 7)):
            ax.axvline(b, color=MUTED, ls=":", lw=1)
            ax.plot([b], [f], marker="_", ms=14, mew=2.2, color=INK)
        ax.set_xlabel("block (input)")
        ax.set_title(LNAME.get(lab, lab))
        ax.grid(axis="y", color=GRID, lw=0.8)
    axs[0][0].set_ylabel(f"% of class tokens still needed (p={P0})")
    axs[0][0].legend(fontsize=8)
    save(fig, "depth_by_class")


def fig_checkpoints():
    """share of nodes needed at p = 0.9 per task, per checkpoint."""
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    x = np.arange(len(TASKS))
    w = 0.8 / max(1, len(LABELS))
    for k, lab in enumerate(LABELS):
        y = [100 * pt(lab, t)[P0]["share_nodes"][0] if pt(lab, t) else np.nan for t in TASKS]
        ax.bar(x + (k - (len(LABELS) - 1) / 2) * w, y, w * 0.9, color=LCOL.get(lab, C1), label=LNAME.get(lab, lab))
        print("ckpt", lab, [round(v, 2) for v in y])
    ax.set_xticks(x)
    ax.set_xticklabels(TASKS)
    ax.set_ylabel(f"% of nodes needed (p={P0})")
    ax.set_title("Does training change how much of the graph the answer uses?")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(fontsize=7.5)
    save(fig, "checkpoints")


fig_share_vs_p()
fig_causal_check()
fig_depth_by_class()
fig_checkpoints()
