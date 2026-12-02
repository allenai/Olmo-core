"""Key numbers of data/summary.json as ops result rows (JSONL) for `ops result add --json ... --check`.

    python record_results.py data/summary.json data/ops_results.jsonl <git sha>
Metrics (all no-cot teacher-forced gradients, rung 8k, task = one task or mean5 over the five):
  gradcomp_pt_answer_ce                     mean answer CE of the probed checkpoint (saturation check)
  gradcomp_pt_share_<group>_<view>          share of |grad|^2 of a parameter group (view full = weights, lora = adapters)
  gradcomp_pt_flopshare_<group>_<dense|recipe>
  gradcomp_pt_cls_<class>_<stage>_<view>    additive projection share of a token class (gold tasks only)
  gradcomp_pt_cos_<router|random|oracle>_<stage>   cos(routed adapter gradient, dense adapter gradient)
"""
import json
import re
import sys

import numpy as np

S = json.load(open(sys.argv[1]))
out = open(sys.argv[2], "w")
sha = sys.argv[3]
TASKS = S["tasks"]
GOLD = ["contradiction", "nq", "outlier"]
TRAIN = {"base": "q35-4b-base-markerfix", "dense_s50": "gcpt-dense-p5x8k-s200", "dense_s200": "gcpt-dense-p5x8k-s200",
         "recipe_s50": "gcpt-recipe-p5x8k-s200", "recipe_s200": "gcpt-recipe-p5x8k-s200"}
CKPT = {"base": "/data/prasann/ctc_suite/bases/q35-4b-base-markerfix", "dense_s50": "sneetches:/data/prasann/grad_composition/paramtype/runs/gcpt-dense-p5x8k-s200/step50",
        "dense_s200": "sneetches:/data/prasann/grad_composition/paramtype/runs/gcpt-dense-p5x8k-s200/step200",
        "recipe_s50": "sneetches:/data/prasann/grad_composition/paramtype/runs/gcpt-recipe-p5x8k-s200/step50",
        "recipe_s200": "sneetches:/data/prasann/grad_composition/paramtype/runs/gcpt-recipe-p5x8k-s200/step200"}
slug = lambda s: re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")  # noqa: E731
n = 0


def emit(cond, task, metric, value, es):
    global n
    out.write(json.dumps(dict(run_id=f"gcpt-probe-{cond}", train_run=TRAIN[cond], experiment="grad_composition",
                              task=task, rung="8k", metric=metric, value=round(float(value), 5), eval_size=int(es),
                              cot_label="no-cot", eval_backend="paramtype/probe.py (teacher-forced gradient)",
                              ckpt_path=CKPT[cond], git_commit=sha)) + "\n")
    n += 1


for cond, C in S["conds"].items():
    pt = C["per_task"]
    for t, d in pt.items():
        emit(cond, t, "gradcomp_pt_answer_ce", d["ce"], d["eval_size"])
    tasks = [t for t in TASKS if t in pt]
    es = sum(pt[t]["eval_size"] for t in tasks)

    def mean(key, sub, ts=tasks):
        v = [np.array(pt[t][key][sub], float) for t in ts if key in pt[t] and sub in pt[t][key]]
        return np.mean(v, 0) if v else None

    for view in ("full", "lora"):
        if f"grad_share_{view}" not in pt[tasks[0]]:
            continue
        for g in S["groups"]:
            v = mean(f"grad_share_{view}", g)
            if v is not None and v.sum() > 0:
                emit(cond, "mean5", f"gradcomp_pt_share_{slug(g)}_{view}", v.sum(), es)
        for st in ("0-6", "7-15", "16-31"):
            v = mean(f"class_share_{view}_proj", f"{st}|all", [t for t in GOLD if t in pt])
            if v is not None:
                for k, c in enumerate(S["meta"]["classes"]):
                    emit(cond, "mean3gold", f"gradcomp_pt_cls_{c}_{slug(st)}_{view}", v[k],
                         sum(pt[t]["eval_size"] for t in GOLD if t in pt))
    for fk, nm in (("flops_dense_share", "dense"), ("flops_recipe_share", "recipe")):
        if fk in pt[tasks[0]]:
            for g in S["groups"]:
                v = mean(fk, g)
                if v is not None and v.sum() > 0:
                    emit(cond, "mean5", f"gradcomp_pt_flopshare_{slug(g)}_{nm}", v.sum(), es)
    if "routed" in pt[tasks[0]]:
        for m in ("router", "random", "oracle"):
            for st in ("7-15", "16-31"):
                for t in tasks:
                    emit(cond, t, f"gradcomp_pt_cos_{m}_{slug(st)}", pt[t]["routed"][f"{m}|lora|{st}|all"],
                         pt[t]["eval_size"])
                emit(cond, "mean5", f"gradcomp_pt_cos_{m}_{slug(st)}",
                     np.mean([pt[t]["routed"][f"{m}|lora|{st}|all"] for t in tasks]), es)
print(f"{n} rows -> {sys.argv[2]}")
