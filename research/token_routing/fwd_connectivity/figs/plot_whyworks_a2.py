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
GOLD_TASKS = ["contradiction", "nq", "outlier"]  # tasks with a gold / other-document split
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


def tmean(lab, f, tasks=None):
    v = [np.asarray(f(pt(lab, t)), float) for t in (tasks or tasks_of(lab)) if pt(lab, t) and f(pt(lab, t)) is not None]
    return np.mean(v, 0) if v else None


def fig_union():
    """share of tokens needed at each block's input, tracing back from the answer, keeping per computation the
    sources holding share p (base, mean of tasks)."""
    fig, ax = plt.subplots(figsize=(5.8, 3.7))
    cols = {"0.5": "#c9dcf3", "0.8": "#8fb8e8", "0.9": C1, "0.95": "#1d579e", "0.99": INK}
    for p in PS:
        y = 100 * tmean(REF, lambda d: d[str(p)]["frac_tokens_by_block"])
        ax.plot(range(32), y, color=cols.get(str(p), C1), lw=1.8, label=f"p = {p}")
        print("union", p, [round(float(y[b]), 1) for b in (31, 30, 28, 24, 16, 7, 0)],
              "nodes%", round(100 * float(tmean(REF, lambda d: d[str(p)]["share_nodes"][0])), 1))
    ax.set_xlabel("block (input)")
    ax.set_ylabel("% of the row's tokens needed")
    ax.set_xlim(31.5, -0.5)
    ax.set_title("Tracing back from the answer: needed tokens per block")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "union_trace")


CLS_SHOW = [("prompt_query", "prompt + query", C6), ("marker", "markers", C4), ("gold", "gold documents", C3),
            ("distractor", "other documents", C2), ("answer", "answer positions", MUTED)]


def fig_flow():
    """where the answer's relevance sits at each block's input, by token class (base vs latest recipe)."""
    labs = [REF] + [l for l in ("recipe_s200", "dense_s200") if l in LABELS][:1]
    fig, axs = plt.subplots(1, len(labs), figsize=(5.2 * len(labs), 3.7), sharey=True, squeeze=False)
    for ax, lab in zip(axs[0], labs):
        ys = []
        for c, name, col in CLS_SHOW:
            y = 100 * tmean(lab, lambda d: d["flow"]["class_share"][c], GOLD_TASKS)
            ys.append(y)
        ax.stackplot(range(32), *ys, colors=[c[2] for c in CLS_SHOW], labels=[c[1] for c in CLS_SHOW], alpha=0.85)
        for b in (7, 16):
            ax.axvline(b, color=INK, ls=":", lw=1)
        ax.set_xlim(31, 0)
        ax.set_xlabel("block (input)")
        ax.set_title(LNAME.get(lab, lab))
        tok = 100 * tmean(lab, lambda d: np.asarray(d["class_tokens"]) / np.sum(d["class_tokens"]), GOLD_TASKS)
        print("token share %", lab, dict(zip(S["classes"], np.round(tok, 1).tolist())))
        print("flow", lab, {c: [round(float(y[b]), 1) for b in (31, 16, 7, 0)] for (c, _, _), y in zip(CLS_SHOW, ys)})
    axs[0][0].set_ylabel("% of answer relevance (contradiction, nq, outlier)")
    axs[0][0].legend(fontsize=7.5, loc="lower left")
    save(fig, "flow_classes")


def fig_causal():
    """answer CE change when blocks run only on (a) the tokens holding share q of relevance vs class-matched
    random tokens, (b) the recipe's 20% / 7% per-document cut chosen by relevance vs at random."""
    qs = [q for q in ("0.8", "0.9") if q in pt(REF, tasks_of(REF)[0])["flow"]["sub"]]
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.7), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axs[0]
    x = np.arange(len(LABELS))
    w = 0.8 / len(qs)
    for k, q in enumerate(qs):
        yf = [float(tmean(l, lambda d: d["flow"]["sub"][q]["dce"][0])) for l in LABELS]
        yr = [float(tmean(l, lambda d: d["flow"]["sub"][q]["dce_rand"][0])) for l in LABELS]
        sh = [100 * float(tmean(l, lambda d: d["flow"]["sub"][q]["share_nodes"][0])) for l in LABELS]
        xx = x + (k - (len(qs) - 1) / 2) * w
        ax.bar(xx, yf, w * 0.42, color=C1, alpha=0.5 + 0.5 * k / max(1, len(qs) - 1), label=f"by relevance, q={q}")
        ax.bar(xx + w * 0.44, yr, w * 0.42, color=MUTED, alpha=0.3 + 0.4 * k / max(1, len(qs) - 1), label=f"random, q={q}")
        print("causal q", q, "flow", np.round(yf, 3).tolist(), "rand", np.round(yr, 3).tolist(), "nodes%", np.round(sh, 1).tolist())
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([LNAME.get(l, l).replace(", ", "\n") for l in LABELS], fontsize=8)
    ax.set_ylabel("answer CE increase (nats / token)")
    ax.set_title("Keep the tokens holding share q of relevance")
    ax.legend(fontsize=7, ncol=2)
    ax = axs[1]
    yf = [float(tmean(l, lambda d: d["flow"]["recipe_cut"]["flow"]["dce"][0])) for l in LABELS]
    yr = [float(tmean(l, lambda d: d["flow"]["recipe_cut"]["random"]["dce"][0])) for l in LABELS]
    ax.bar(x - 0.2, yf, 0.38, color=C1, label="by relevance")
    ax.bar(x + 0.2, yr, 0.38, color=MUTED, alpha=0.6, label="random")
    print("recipe cut flow", np.round(yf, 3).tolist(), "random", np.round(yr, 3).tolist())
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([LNAME.get(l, l).replace(", ", "\n") for l in LABELS], fontsize=8)
    ax.set_title("The recipe's cut (20% @7, 7% @16 per doc)")
    ax.legend(fontsize=8)
    save(fig, "causal_check")


def fig_within_doc():
    """share of a document's relevance held by its top 20% tokens at block 7 and top 7% at block 16 (uniform = 20 / 7)."""
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.5), sharey=False)
    x = np.arange(len(TASKS))
    w = 0.8 / len(LABELS)
    for ax, b, f in ((axs[0], 7, 20), (axs[1], 16, 7)):
        for k, lab in enumerate(LABELS):
            y = [100 * pt(lab, t)["flow"][f"doc_top_share_b{b}"][0] if pt(lab, t) and pt(lab, t)["flow"][f"doc_top_share_b{b}"] else np.nan for t in TASKS]
            ax.bar(x + (k - (len(LABELS) - 1) / 2) * w, y, w * 0.9, color=LCOL.get(lab, C1), label=LNAME.get(lab, lab))
            print("within_doc b", b, lab, [round(v, 1) for v in y])
        ax.axhline(f, color=INK, ls=":", lw=1)
        ax.text(len(TASKS) - 0.5, f, " uniform", va="bottom", ha="right", fontsize=8, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(TASKS, fontsize=8.5)
        ax.set_title(f"block {b}: top {f}% of each document's tokens")
        ax.grid(axis="y", color=GRID, lw=0.8)
    axs[0].set_ylabel("% of the document's relevance")
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    save(fig, "within_doc")


fig_union()
fig_flow()
fig_causal()
fig_within_doc()
