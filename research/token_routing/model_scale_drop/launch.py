"""Launch analysis 3 (model size vs FLOP-drop) runs on Beaker: kl16k pool, the 225-step schedule stopped at an early
probe, held-out dense CE at each probe. One job per call, arms back to back.

    python3 research/token_routing/model_scale_drop/launch.py --scale 9b --arms k20 [--dry-run]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ELP = os.path.join(os.path.dirname(HERE), "early_loss_proxy")
CK = "/weka/oe-training-default/ai2-llm/checkpoints/prasanns"
LORA = "--lora-rank 64 --lora-blocks 0 --lora-scale 32 --attn-backend flash_2"
# scale -> layers, gpus, micro-batch, probe steps, first / second cut of the recipe (27B: same relative depth)
SCALES = {
    "4b": dict(layers=32, gpus=2, micro=2, steps="0,10,25,50,75", cuts=(7, 16)),
    "9b": dict(layers=32, gpus=2, micro=2, steps="0,10,25,50,75", cuts=(7, 16)),
    "27b": dict(layers=64, gpus=8, micro=1, steps="0,10,25,50", cuts=(14, 32)),
}


def router(layers, c1, k1, c2, k2):
    """The recipe's router flags (``launch_kl.router``) with the cut blocks and layer count as parameters."""
    return (f"--st-keep-token-rule online --st-drop-slots --st-keep-prob 0.0 --st-otr-keep-frac {k1:g} "
            f"--st-otr-explore-frac 0.1 --st-otr-doc-share 1.0 --st-otr-dense-every 0 --st-otr-drop-layer {c1} "
            f"--st-otr-stages {c1}:{k1:g},{c2}:{k2:g} --st-otr-early-lora 64 --st-otr-early-lora-scale 32 "
            f"--st-otr-early-lora-blocks {layers} --attn-backend flash_2")


def arm_spec(scale, arm):
    """``variant,lr,flags`` of one arm. cut3 = first cut at relative depth 3/32, second unchanged."""
    s = SCALES[scale]
    n, (c1, c2) = s["layers"], s["cuts"]
    if arm == "ref":
        return f"full,1e-5,{LORA}"
    k = {"k20": (0.2, 0.07), "k5": (0.05, 0.0175), "k2p5": (0.025, 0.00875), "cut3": (0.2, 0.07)}[arm]
    if arm == "cut3":
        c1 = 3 * n // 32
    return f"softtoken,1e-5,{router(n, c1, k[0], c2, k[1])}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", required=True, choices=list(SCALES))
    ap.add_argument("--arms", required=True)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--minutes", type=int, required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--gpus", type=int, default=0)
    ap.add_argument("--micro", type=int, default=0)
    ap.add_argument("--steps", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    s = SCALES[a.scale]
    cmd = [sys.executable, f"{ELP}/launch_proxy_beaker.py", "--tag", a.tag or f"msd{a.scale}", "--scale", a.scale,
           "--arms", a.arms, "--seeds", a.seeds, "--steps", a.steps or s["steps"], "--sets", "kl16k:48",
           "--heldout", f"{CK}/early_loss_proxy/heldout_kl.npz", "--data", f"{CK}/early_loss_proxy/shards/kl16k",
           "--base", f"{CK}/ctc_suite/bases/q35-{a.scale}-base-markerfix/model_and_optim",
           "--gpus", str(a.gpus or s["gpus"]), "--micro", str(a.micro or s["micro"]),
           "--minutes", str(a.minutes), "--experiment", "sparsity_scale"]
    for arm in a.arms.split(","):
        cmd += ["--custom", f"{arm}={arm_spec(a.scale, arm)}"]
    if a.dry_run:
        cmd.append("--dry-run")
    raise SystemExit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
