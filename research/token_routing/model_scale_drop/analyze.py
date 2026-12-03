"""Model size vs FLOP-drop: score data/elp-msd<size>-<arm>-sd0.json -> data/summary.json, and print the tables.

early = per-row CE averaged over the probes at steps 50 and 75. gap = early(arm) - early(k20), paired over the 144 rows.
matched = CE(arm at its last probe) - CE(k20 read at that cumulative PF, linear between probes).
ftm = PF at which dense LoRA first reaches the arm's last-probe CE / the arm's PF there (None = never reached by step 75).
"""
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = f"{HERE}/data"
OLD = os.environ.get("OLD_4B", "/tmp/claude-3018/keepfrac_len_results/kl16k")  # the pre-existing 4B runs
SIZES, ARMS = ["4b", "9b", "27b"], ["ref", "k20", "k5", "k2p5", "cut3"]


def load(p):
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    pr = [q for q in d["probes"] if q["step"] <= 75]
    r = {"step": [q["step"] for q in pr], "ce": np.array([q["ce"] for q in pr]),
         "pf": np.array([float((q.get("flops") or {}).get("actual_pf", 0)) for q in pr]),
         "dense": float(pr[-1]["flops"]["dense_pf"]), "task": [x["task"] for x in d["rows"]]}
    r["early"] = r["ce"][-2:].mean(0)
    r["s_per_step"] = float(np.median([s["train_s"] for s in d["steps"][3:]]))
    r["peak"] = float(max(s["peak_gib"] for s in d["steps"]))
    return r


R = {m: {a: load(f"{D}/elp-msd{m}-{a}-sd0.json") for a in ARMS} for m in SIZES}
O = {a: {s: load(f"{OLD}/elp-kl16k-{a}-sd{s}.json") for s in (0, 1)} for a in ("ref", "k20", "k5", "k2p5", "k10")}
out = {}
for m in SIZES:
    k = R[m]["k20"]
    for a in ARMS:
        r = R[m][a]
        if r is None:
            continue
        mc = r["ce"].mean(1)
        e = {"pf_total": r["pf"][-1], "x_dense": r["pf"][-1] / r["dense"], "early": r["early"].mean(),
             "last": mc[-1], "curve_step": r["step"], "curve_ce": mc.tolist(), "curve_pf": r["pf"].tolist(),
             "s_per_step": r["s_per_step"], "peak": r["peak"], "eval_size": len(r["early"]),
             "by_task": {t: float(r["early"][[i for i, x in enumerate(r["task"]) if x == t]].mean()) for t in sorted(set(r["task"]))}}
        if a != "k20":
            d = r["early"] - k["early"]
            e["gap"], e["gap_se"] = d.mean(), d.std(ddof=1) / len(d) ** .5
            pf = r["pf"][-1]
            e["k20_at_pf"] = float(np.interp(pf, k["pf"], k["ce"].mean(1))) if pf <= k["pf"][-1] else None
            e["matched"] = None if e["k20_at_pf"] is None else mc[-1] - e["k20_at_pf"]
        ref = R[m]["ref"]
        if ref is not None and a != "ref":
            rc = np.minimum.accumulate(ref["ce"].mean(1)); lv = mc[-1]; e["ftm"] = None
            for i in range(1, len(rc)):
                if rc[i] <= lv:
                    t = (rc[i - 1] - lv) / max(1e-12, rc[i - 1] - rc[i])
                    e["ftm"] = (ref["pf"][i - 1] + t * (ref["pf"][i] - ref["pf"][i - 1])) / r["pf"][-1]
                    break
        out[f"{m}/{a}"] = e
json.dump(out, open(f"{D}/summary.json", "w"), indent=1, default=float)
for k_, e in out.items():
    print(f"{k_:9s} early {e['early']:.3f} last {e['last']:.3f} PF {e['pf_total']:.0f} x_dense {e['x_dense']:.3f} "
          f"gap {e.get('gap', float('nan')):+.3f}±{e.get('gap_se', 0):.3f} matchedPF {e.get('matched')} ftm {e.get('ftm')} "
          f"s/step {e['s_per_step']:.1f} peak {e['peak']:.0f} " + " ".join(f"{t[:4]} {v:.2f}" for t, v in e["by_task"].items()))
print("old 4B (two seeds), early mean and gap to its own k20:")
for a in O:
    for s in (0, 1):
        if O[a][s] and O["k20"][s]:
            print(a, s, round(float(O[a][s]["early"].mean()), 3), "gap", round(float((O[a][s]["early"] - O["k20"][s]["early"]).mean()), 3))
