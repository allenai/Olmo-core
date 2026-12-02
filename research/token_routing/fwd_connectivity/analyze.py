"""Aggregate fwd_trace.py outputs into data/summary.json (small; the figures and the record read it).

    python analyze.py --root /data/prasann/fwd_connectivity/out --labels base,dense_s50,... --out data/summary.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

NB = 32
CLASSES = ["gold", "distractor", "marker", "prompt_query", "answer"]
RECIPE_CUTS = {7: 0.2, 16: 0.07}


def mse(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    return [float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0]


def row_stats(rec, z, ps, attn_blocks):
    T = rec["T"]
    In = np.unpackbits(z["In"], axis=-1)[:, :, :T].astype(bool)  # (P, NB, T)
    cls, cid, body = z["cls"], z["cid"], z["body"]
    out = {}
    nin, nmix, nffn = (z[k].astype(np.float32) for k in ("norm_in", "norm_mix", "norm_ffn"))
    for pi, p in enumerate(ps):
        I = In[pi]
        d = {"share_nodes": float(I.mean())}
        # tokens needed at the input of each block, overall and per class
        d["frac_tokens_by_block"] = I.mean(1).tolist()
        d["frac_class_by_block"] = {c: (I[:, cls == k].mean(1).tolist() if (cls == k).any() else None)
                                    for k, c in enumerate(CLASSES)}
        # first block from which a token is no longer needed (depth it is read to)
        depth = I.sum(0)  # number of blocks whose input needs the token (nested: = last needed block + 1)
        d["depth_mean_by_class"] = {c: (float(depth[cls == k].mean()) if (cls == k).any() else None)
                                    for k, c in enumerate(CLASSES)}
        # body tokens per document needed at the recipe's cut blocks
        for b, f in RECIPE_CUTS.items():
            docs = [c for c in np.unique(cid[body]) if c >= 0]
            fr = [float(I[b, (cid == c) & body].mean()) for c in docs]
            d[f"doc_frac_b{b}"] = float(np.mean(fr)) if fr else None
            d[f"doc_le_recipe_b{b}"] = float(np.mean([x <= f for x in fr])) if fr else None
            d[f"body_frac_b{b}"] = float(I[b, body].mean()) if body.any() else None
        # update size at needed nodes (output of block b needed = input of block b+1; block 31: answer positions)
        pred = np.zeros(T, bool)
        pred[:-1] = cls[1:] == CLASSES.index("answer")
        outn = np.concatenate([I[1:], pred[None]], 0)
        mix_attn = sum(float(nmix[b][outn[b]].sum()) for b in attn_blocks)
        mix_gdn = sum(float(nmix[b][outn[b]].sum()) for b in range(NB) if b not in attn_blocks)
        ffn = float(sum(nffn[b][outn[b]].sum() for b in range(NB)))
        tot = mix_attn + mix_gdn + ffn
        d["update_share"] = {"attention": mix_attn / tot, "deltanet": mix_gdn / tot, "ffn": ffn / tot}
        d["edges"] = rec["edges"][str(p)]
        out[str(p)] = d
    # relevance flow
    R = z["Rin"].astype(np.float64)  # (NB, T), each row sums to 1
    pred = np.zeros(T, bool)
    pred[:-1] = cls[1:] == CLASSES.index("answer")
    f = {}
    for q in (0.5, 0.9):
        srt = -np.sort(-R, axis=1)
        cs = np.cumsum(srt, 1)
        f[f"tokfrac_q{q}"] = ((cs - srt) < q * cs[:, -1:]).mean(1).tolist()
    f["class_share"] = {c: R[:, cls == k].sum(1).tolist() for k, c in enumerate(CLASSES)}
    f["other_tokens_share"] = (1 - R[:, pred].sum(1)).tolist()  # relevance that left the answer positions
    f["mixfrac"] = rec["flow_mixfrac"]
    # within-document concentration at the recipe's cuts: share of a doc's body relevance on its top 20% / 7% tokens
    for b, fr in RECIPE_CUTS.items():
        vals = []
        for c in np.unique(cid[body]):
            if c < 0:
                continue
            r = np.sort(R[b, (cid == c) & body])[::-1]
            if r.sum() <= 0:
                continue
            k = max(1, int(round(fr * r.size)))
            vals.append(r[:k].sum() / r.sum())
        f[f"doc_top_share_b{b}"] = float(np.mean(vals)) if vals else None
    f["body_share"] = R[:, body].sum(1).tolist()
    out["flow"] = f
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S = {"labels": a.labels.split(","), "conds": {}}
    for lab in S["labels"]:
        meta = json.load(open(os.path.join(a.root, lab, "meta.json")))
        ps = meta["ps"]
        S.update(ps=ps, check_ps=meta["check_ps"], classes=CLASSES, attn_blocks=meta["attn_blocks"],
                 piece=meta["piece"])
        per_task = {}
        for fj in sorted(glob.glob(os.path.join(a.root, lab, "rows", "*.json"))):
            rec = json.load(open(fj))
            z = np.load(fj[:-5] + ".npz")
            per_task.setdefault(rec["task"], []).append((rec, row_stats(rec, z, ps, meta["attn_blocks"])))
        C = {}
        for t, rows in per_task.items():
            recs = [r for r, _ in rows]
            st = [s for _, s in rows]
            d = {"eval_size": len(rows), "T_mean": float(np.mean([r["T"] for r in recs])),
                 "ce_full": mse([r["ce_full"] for r in recs]), "acc_full": mse([r["acc_full"] for r in recs]),
                 "n_pieces_mean": float(np.mean([r["n_pieces"] for r in recs])),
                 "class_tokens": np.mean([r["class_counts"] for r in recs], 0).tolist(),
                 "checks": [r["checks"] for r in recs if r.get("checks")]}
            for p in ps:
                P = str(p)
                e = {"share_nodes": mse([s[P]["share_nodes"] for s in st]),
                     "frac_tokens_by_block": np.mean([s[P]["frac_tokens_by_block"] for s in st], 0).tolist(),
                     "edges_by_block": np.mean([s[P]["edges"] for s in st], 0).tolist()}
                for c in CLASSES:
                    v = [s[P]["frac_class_by_block"][c] for s in st if s[P]["frac_class_by_block"][c] is not None]
                    e[f"frac_{c}_by_block"] = np.mean(v, 0).tolist() if v else None
                    v = [s[P]["depth_mean_by_class"][c] for s in st if s[P]["depth_mean_by_class"][c] is not None]
                    e[f"depth_{c}"] = mse(v)
                for b in RECIPE_CUTS:
                    for k in (f"doc_frac_b{b}", f"doc_le_recipe_b{b}", f"body_frac_b{b}"):
                        e[k] = mse([s[P][k] for s in st if s[P][k] is not None])
                for k in ("attention", "deltanet", "ffn"):
                    e[f"update_share_{k}"] = mse([s[P]["update_share"][k] for s in st])
                if P in recs[0]["sub"]:
                    sub = [r["sub"][P] for r in recs]
                    e["ce_sub"] = mse([x["ce"] for x in sub])
                    e["ce_rand"] = mse([x["ce_rand"] for x in sub])
                    e["dce_sub"] = mse([x["ce"] - r["ce_full"] for x, r in zip(sub, recs)])
                    e["dce_rand"] = mse([x["ce_rand"] - r["ce_full"] for x, r in zip(sub, recs)])
                    e["acc_sub"] = mse([x["acc"] for x in sub])
                    e["acc_rand"] = mse([x["acc_rand"] for x in sub])
                d[P] = e
            F = [s["flow"] for s in st]
            fl = {k: np.mean([x[k] for x in F], 0).tolist() for k in ("tokfrac_q0.5", "tokfrac_q0.9",
                                                                    "other_tokens_share", "mixfrac", "body_share")}
            fl["class_share"] = {c: np.mean([x["class_share"][c] for x in F], 0).tolist() for c in CLASSES}
            for b in RECIPE_CUTS:
                fl[f"doc_top_share_b{b}"] = mse([x[f"doc_top_share_b{b}"] for x in F if x[f"doc_top_share_b{b}"] is not None])
            fl["other_tokens_share_b0"] = mse([x["other_tokens_share"][0] for x in F])
            fs = {}
            for q in recs[0]["flow_sub"]:
                sub = [r["flow_sub"][q] for r in recs]
                fs[q] = {"share_nodes": mse([x["share_nodes"] for x in sub]),
                         "dce": mse([x["ce"] - r["ce_full"] for x, r in zip(sub, recs)]),
                         "dce_rand": mse([x["ce_rand"] - r["ce_full"] for x, r in zip(sub, recs)]),
                         "dacc": mse([x["acc"] - r["acc_full"] for x, r in zip(sub, recs)]),
                         "dacc_rand": mse([x["acc_rand"] - r["acc_full"] for x, r in zip(sub, recs)]),
                         "flow_beats_rand": mse([float(x["ce"] < x["ce_rand"]) for x in sub])}
            fl["sub"] = fs
            rc = [r for r in recs if r.get("recipe_cut")]
            if rc:
                fl["recipe_cut"] = {k: {"dce": mse([r["recipe_cut"][k]["ce"] - r["ce_full"] for r in rc]),
                                        "dacc": mse([r["recipe_cut"][k]["acc"] - r["acc_full"] for r in rc])}
                                    for k in rc[0]["recipe_cut"]}
                fl["recipe_cut"]["flow_minus_random"] = mse([r["recipe_cut"]["flow"]["ce"] - r["recipe_cut"]["random"]["ce"]
                                                             for r in rc])
            d["flow"] = fl
            C[t] = d
        S["conds"][lab] = {"meta": meta, "per_task": C}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(S, open(a.out, "w"), separators=(",", ":"))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
