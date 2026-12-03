"""Figures of analysis 3 (model size vs FLOP-drop). python plot_whyworks_a3.py ../data/summary.json ."""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

S = json.load(open(sys.argv[1])); OUT = sys.argv[2]
INK, MUTED = "#1f1f1f", "#6b6b6b"
C = {"ref": MUTED, "k20": "#2a78d6", "k5": "#1baf7a", "k2p5": "#eb6834", "cut3": "#6250d6"}
NAME = {"ref": "dense LoRA", "k20": "recipe (20% / 7%)", "k5": "keep 5% / 1.75%", "k2p5": "keep 2.5% / 0.9%",
        "cut3": "first cut at block 3 (not 7)"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10.5, "axes.titleweight": "bold", "legend.frameon": False,
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
SIZES = ["4b", "9b", "27b"]


def save(fig, n):
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"whyworks_a3_{n}.png"), dpi=160, bbox_inches="tight"); plt.close(fig)


# 1: penalty vs the same-size recipe
fig, ax = plt.subplots(figsize=(6.4, 3.9))
for a in ("k5", "k2p5", "cut3"):
    xs = [i for i, m in enumerate(SIZES) if f"{m}/{a}" in S]
    ys = [S[f"{SIZES[i]}/{a}"]["gap"] for i in xs]; es = [S[f"{SIZES[i]}/{a}"]["gap_se"] for i in xs]
    ax.errorbar(xs, ys, es, fmt="o-", color=C[a], lw=1.8, ms=6, capsize=3)
    ax.annotate(NAME[a], (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", color=C[a], va="center", fontsize=9)
ax.axhline(0, color=MUTED, lw=.8); ax.set_xticks(range(3), ["4B", "9B", "27B*"]); ax.set_xlim(-.3, 3.2)
ax.set_ylabel("extra held-out CE over the\nsame-size recipe (steps 50-75)")
ax.set_title("The penalty for dropping more does not shrink with size", loc="left")
save(fig, "penalty_by_size")
# 2: curves
fig, axs = plt.subplots(1, 3, figsize=(11, 3.7))
for ax, m in zip(axs, SIZES):
    for a in C:
        e = S.get(f"{m}/{a}")
        if e:
            ax.plot(e["curve_pf"][1:], e["curve_ce"][1:], "o-", color=C[a], lw=1.6, ms=4, label=NAME[a])
    ax.axhline(S[f"{m}/k20"]["curve_ce"][0], color=MUTED, ls=":", lw=1)
    ax.set_title(m.upper() + ("* (cuts at 14 / 32)" if m == "27b" else ""), loc="left")
    ax.set_xlabel("training PF"); ax.set_ylim(0, 1.1)
axs[0].set_ylabel("held-out answer CE (dense forward)"); axs[0].legend(fontsize=8)
save(fig, "curves")
# 3: FLOPs to match dense LoRA
fig, ax = plt.subplots(figsize=(6.4, 3.4))
arms = ["k20", "k5", "cut3", "k2p5"]; w = .36
for j, m in enumerate(["4b", "9b"]):
    v = [S[f"{m}/{a}"]["ftm"] for a in arms]
    xs = [i + (j - .5) * w for i in range(len(arms))]
    ax.bar(xs, v, w * .92, color=["#9cc3ef", "#2a78d6"][j], label=m.upper())
    for x, y in zip(xs, v):
        ax.text(x, y + .04, f"{y:.1f}", ha="center", fontsize=8.5, color=INK)
ax.axhline(1, color=MUTED, lw=.8, ls="--"); ax.set_xticks(range(4), ["20/7%", "5/1.75%", "cut at 3", "2.5/0.9%"])
ax.set_ylabel("FLOPs-to-match vs dense LoRA (x)"); ax.legend(fontsize=9)
ax.set_title("Below 1 = dense LoRA is cheaper", loc="left")
save(fig, "ftm")
