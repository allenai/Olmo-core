"""Print every fetched run: held-out CE / cumulative PF per probe, s/step, peak GiB, wall, first-step batch hash."""
import glob
import json
import statistics as st
import sys

for f in sorted(g for p in sys.argv[1:] for g in glob.glob(p)):
    d = json.load(open(f))
    pr = [p for p in d["probes"] if p["step"] <= 75]
    s = d["steps"]
    print(f.split("/")[-1], "done", d.get("done"), "|", " ".join(
        f"{p['step']}:{st.mean(p['ce']):.3f}@{(p.get('flops') or {}).get('actual_pf', 0):.0f}" for p in pr),
        "| s/step", round(st.median(x["train_s"] for x in s[3:]), 1) if len(s) > 4 else None,
        "peak", round(max(x["peak_gib"] for x in s), 1) if s else None, "pre", round(d.get("t_pre_train") or 0),
        "wall", round(d.get("process_wall_s") or 0), "hash", s[0]["batch_hash_rank0"] if s else None)
