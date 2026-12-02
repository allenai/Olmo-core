"""Aggregate probe.py outputs into the small summary the figures and the record read (``data/summary.json``).

Every share is computed per row and then averaged over rows (each row weighs the same), per task, then over tasks.
    python analyze.py --probe /data/prasann/grad_composition/paramtype/probe --labels base,dense_s50,recipe_s50 \
        --out research/token_routing/grad_composition/paramtype/data/summary.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

TASKS = ["contradiction", "nq", "outlier", "oolong", "reorder"]
NB = 32
GROUPS = {  # display group -> probe ptypes
    "attn q/k/v/gate": ["attn_q", "attn_k", "attn_v", "attn_gate"],
    "attn out": ["attn_o"],
    "GDN q/k/v": ["gdn_qkv"],
    "GDN out gate": ["gdn_gate"],
    "GDN out": ["gdn_o"],
    "GDN a/b proj (decay, beta)": ["gdn_ab"],
    "GDN A_log/dt_bias/conv": ["gdn_small"],
    "FFN up+gate": ["ffn_up"],
    "FFN down": ["ffn_down"],
    "norms": ["norm"],
    "LM head": ["head"],
    "embeddings": ["emb"],
    "mixer core (no params)": ["core"],
}
STAGE_BLOCKS = {"0-6": range(0, 7), "7-15": range(7, 16), "16-31": range(16, 32)}
GOLDLESS = {"oolong", "reorder"}  # no gold/distractor split: every body token is "body"


def conc(v, qs=(0.5, 0.9)):
    """share of entries (largest first) holding q of the positive mass."""
    v = np.asarray(v, np.float64)
    v = v[v > 0]
    if v.size == 0:
        return [float("nan")] * len(qs)
    s = np.sort(v)[::-1]
    c = np.cumsum(s) / s.sum()
    return [float((np.searchsorted(c, q) + 1) / s.size) for q in qs]


def load(probe, label, task):
    rows = []
    for fj in sorted(glob.glob(f"{probe}/{label}/rows/{task}_*.json")):
        r = json.load(open(fj))
        r["npz"] = fj[:-5] + ".npz"
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta = None
    S = {"tasks": TASKS, "groups": list(GROUPS), "stages": list(STAGE_BLOCKS), "conds": {}}
    for label in a.labels.split(","):
        C = {"per_task": {}}
        for task in TASKS:
            rows = load(a.probe, label, task)
            if not rows:
                continue
            if meta is None:
                meta = json.load(open(f"{a.probe}/{label}/meta.json"))
                PT = {p: i for i, p in enumerate(meta["ptypes"])}
                CL = meta["classes"]
            nv = len(rows[0]["G2"])
            out = {"eval_size": len(rows), "ce": float(np.mean([r["ce"] for r in rows])),
                   "ce_rows": [r["ce"] for r in rows]}
            # (1) gradient share per (block, group), per view; FLOP share per (block, group)
            for v, vn in enumerate(["full", "lora"][:nv]):
                sh = []
                for r in rows:
                    G = np.array(r["G2"][v])  # (NB+1, P)
                    sh.append(G / G.sum())
                sh = np.mean(sh, 0)
                out[f"grad_share_{vn}"] = {g: [float(sh[b, [PT[p] for p in ps]].sum()) for b in range(NB + 1)]
                                           for g, ps in GROUPS.items()}
            for fk in ("flops_dense", "flops_recipe"):
                if fk in rows[0]:
                    fs = np.mean([np.array(r[fk]) / np.sum(r[fk]) for r in rows], 0)
                    out[fk + "_share"] = {g: [float(fs[b, [PT[p] for p in ps]].sum()) for b in range(NB + 1)]
                                          for g, ps in GROUPS.items()}
                    out[fk + "_total"] = float(np.mean([np.sum(r[fk]) for r in rows]))
            # (2) token-class shares per stage x group (projection and energy), per view
            for v, vn in enumerate(["full", "lora"][:nv]):
                for k, kn in enumerate(["proj", "energy"]):
                    res = {}
                    for st, blks in list(STAGE_BLOCKS.items()) + [("all", range(NB + 1))]:
                        for g, ps in list(GROUPS.items()) + [("all", sum(GROUPS.values(), []))]:
                            vals = []
                            for r in rows:
                                M = np.array(r["CL"][v][k])  # (NB+1, P, classes)
                                sub = M[list(blks)][:, [PT[p] for p in ps]].sum((0, 1))
                                tot = sub.sum()
                                if tot == 0:
                                    continue
                                vals.append(sub / tot)
                            if vals:
                                res[f"{st}|{g}"] = np.mean(vals, 0).tolist()
                    out[f"class_share_{vn}_{kn}"] = res
                # token share of each class (for the 'share of tokens' reference)
            out["class_token_share"] = np.mean([np.array(r["class_counts"]) / r["T"] for r in rows], 0).tolist()
            # (3) concentration among document-body tokens by stage x group (needs the per-token arrays)
            cc = {}
            for r in rows:
                z = np.load(r["npz"])
                tok, cls = z["tok"], z["cls"]
                doc = (cls == CL.index("gold")) | (cls == CL.index("distractor"))
                dis = cls == CL.index("distractor") if task not in GOLDLESS else doc
                for v, vn in enumerate(["full", "lora"][:tok.shape[0]]):
                    for k, kn in enumerate(["proj", "energy"]):
                        for si, st in enumerate(STAGE_BLOCKS):
                            for g, ps in [("all", None), ("FFN", ["ffn_up", "ffn_down"]),
                                          ("mixer", ["attn_q", "attn_k", "attn_v", "attn_gate", "attn_o", "gdn_qkv",
                                                     "gdn_ab", "gdn_gate", "gdn_o"])]:
                                arr = tok[v, k, si] if ps is None else tok[v, k, si][[PT[p] for p in ps]]
                                vec = arr.sum(0)
                                cc.setdefault(f"{vn}|{kn}|{st}|{g}", []).append(conc(vec[dis]))
            out["concentration_distractor"] = {k: np.nanmean(np.array(v), 0).tolist() for k, v in cc.items()}
            # (4) routed passes (recipe checkpoints): cos(g_routed, g_dense) per group and stage, and kept counts
            if "routed" in rows[0]:
                R = {}
                for mode in rows[0]["routed"]:
                    for v, vn in enumerate(["full", "lora"][:nv]):
                        for st, blks in list(STAGE_BLOCKS.items()):
                            for g, ps in list(GROUPS.items()) + [("all", sum(GROUPS.values(), []))]:
                                cs = []
                                for r in rows:
                                    D = np.array(r["routed"][mode]["DOT"][v])[list(blks)][:, [PT[p] for p in ps]].sum()
                                    Gr = np.array(r["routed"][mode]["G2"][v])[list(blks)][:, [PT[p] for p in ps]].sum()
                                    Gd = np.array(r["G2"][v])[list(blks)][:, [PT[p] for p in ps]].sum()
                                    if Gr > 0 and Gd > 0:
                                        cs.append(D / np.sqrt(Gr * Gd))
                                if cs:
                                    R[f"{mode}|{vn}|{st}|{g}"] = float(np.mean(cs))
                    R[f"{mode}|ce"] = float(np.mean([r["routed"][mode]["ce"] for r in rows]))
                    R[f"{mode}|kept"] = {b: float(np.mean([r["routed"][mode]["kept"][b] / r["T"] for r in rows]))
                                         for b in rows[0]["routed"][mode]["kept"]}
                out["routed"] = R
                # captured projection share of the dense gradient by the kept tokens (dense-pass arrays)
                cap = {}
                rng = np.random.default_rng(0)
                for r in rows:
                    z = np.load(r["npz"])
                    tok, cid, body = z["tok"], z["cid"], z["body"]
                    k7, k16 = z["kept_router_7"], z["kept_router_16"]
                    for si, st, kept in ((1, "7-15", k7), (2, "16-31", k16)):
                        for v, vn in enumerate(["full", "lora"][:tok.shape[0]]):
                            P = tok[v, 0, si]  # (ptypes, T)
                            keep = np.zeros(len(cid), bool)
                            keep[kept] = True
                            nb = ~body  # non-body always kept
                            sel = {"router": keep}
                            # random / oracle with the router's per-document body counts
                            score = tok[v, 0, si].sum(0)
                            rnd, ora = nb.copy(), nb.copy()
                            for d in np.unique(cid[body & keep]):
                                cand = np.flatnonzero(body & (cid == d))
                                n = int((keep & body & (cid == d)).sum())
                                rnd[rng.choice(cand, n, replace=False)] = True
                                ora[cand[np.argsort(-score[cand])[:n]]] = True
                            sel["random"], sel["oracle"] = rnd, ora
                            tot = P.sum(1)
                            for m, s in sel.items():
                                for g, ps in list(GROUPS.items()) + [("all", sum(GROUPS.values(), []))]:
                                    ii = [meta["ptypes"].index(p) for p in ps]
                                    t = tot[ii].sum()
                                    if t > 0:
                                        cap.setdefault(f"{m}|{vn}|{st}|{g}", []).append(float(P[ii][:, s].sum() / t))
                out["captured_share"] = {k: float(np.mean(v)) for k, v in cap.items()}
            C["per_task"][task] = out
        S["conds"][label] = C
    S["meta"] = meta
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(S, open(a.out, "w"))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
