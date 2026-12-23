#!/usr/bin/env python3
"""Measure the stage-2 image sources in the ``olmo35`` layout: per-source rows, mean tokens and
loss weights per example (the mixture's ``mean_loss_weight``), documents per example, image-rate
statistics and one rendered example each.

The probe is stage-1's calibration probe: 128 rows per source drawn without replacement with
``numpy.random.RandomState(0)``, the dataset seed 0, epoch 0, the tokenizer of the current text SFT
recipe (``tokenizer.json`` split, think tags promoted) and 65,536-token sequences::

    PYTHONPATH=src python src/scripts/olmo35_sft_mm_probe.py --out <dir> [--sources a,b] [--workers N]

``--mixture v4`` probes the v4 sources (:mod:`olmo_core.data.multimodal.mixtures.olmo35_sft_mm_v4`)
through their ``build_source_config``; ``--n`` and ``--n-per-source name=N,...`` set the rows drawn
per source, and ``--frames-root`` / ``--min-frame-coverage`` reach the EVUD and STAR frame loaders.
``--variant hires`` builds the v4 sources as the ``hires`` variant (H309); without ``--sources`` it
probes the high-res sources that have no ``hires`` measurement yet.

It writes ``<out>/probe.json`` (one entry per source) and ``<out>/renders/<source>.txt``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

N_PROBE = 128
SEED = 0


def _all_sources():
    from olmo_core.data.multimodal.mixtures.image_only_v9 import (
        IMAGE_ONLY_V9_SUBMIXTURES,
    )

    return [s.name for g in IMAGE_ONLY_V9_SUBMIXTURES if g.name != "nlp" for s in g.datasets]


def _config(
    name: str,
    annotation_sampling: str,
    mixture: str = "v1",
    frames: dict | None = None,
    variant: str = "base",
    data_root: str | None = None,
):
    if mixture == "v4":
        import dataclasses

        from olmo_core.data.multimodal.mixtures import olmo35_sft_mm_v4 as v4

        cfg = v4.build_source_config(name, variant=variant, data_root=data_root)
        if frames and name in ("evud_frames", "star_frames"):
            cfg = dataclasses.replace(cfg, **frames)
        return cfg
    from olmo_core.data.multimodal.academic_dataset import AcademicDatasetConfig
    from olmo_core.data.multimodal.mixtures import olmo35_sft_mm_v1 as v1
    from olmo_core.data.multimodal.mixtures.image_only_v9 import (
        get_image_only_v9_source,
    )
    from olmo_core.data.multimodal.olmo35_layout import OLMO35_TOKEN_IDS

    if name in v1.DROPPED:  # measured for the record; not part of v1
        src = get_image_only_v9_source(name)
        assert src is not None
        return AcademicDatasetConfig(
            name=name,
            message_weight=src.message_weight,
            token_ids=OLMO35_TOKEN_IDS,
            message_format="olmo35",
        )
    return v1.build_source_config(name, annotation_sampling=annotation_sampling)


def _render(tokenizer, example, image_ids) -> str:
    ids = example["input_ids"]
    loss = example["loss_masks"]
    labels = example["labels"]
    docs = example.get("document_ids")
    out, run = [], 0
    for i, t in enumerate(ids.tolist()):
        if t in image_ids:
            run += 1
            continue
        if run:
            out.append(f"<image tokens x{run}>")
            run = 0
        piece = tokenizer.decode([t])
        if i > 0 and loss[i - 1] > 0:  # this token is a supervised target
            piece = f"[{piece}]"
        if docs is not None and i > 0 and docs[i] != docs[i - 1]:
            out.append("\n=== next document ===\n")
        out.append(piece)
    if run:
        out.append(f"<image tokens x{run}>")
    eos_targets = int(((labels == tokenizer.eos_token_id) & (loss > 0)).sum())
    return (
        "".join(out)
        + f"\n\n--- supervised tokens shown in [brackets]; EOS targets: {eos_targets}; "
        f"loss weights: {sorted(set(np.round(loss[loss > 0], 4).tolist()))}"
    )


def probe_source(
    name: str,
    annotation_sampling: str,
    renders: str,
    mixture: str = "v1",
    n_probe: int = N_PROBE,
    seed: int = SEED,
    frames: dict | None = None,
    tokenizer_path: str | None = None,
    variant: str = "base",
    data_root: str | None = None,
) -> dict:
    from olmo_core.data.multimodal.olmo35_layout import (
        OLMO35_TOKEN_IDS,
        load_olmo35_sft_tokenizer,
    )

    t0 = time.time()
    tokenizer, _ = (
        load_olmo35_sft_tokenizer(tokenizer_path) if tokenizer_path else load_olmo35_sft_tokenizer()
    )
    image_ids = set(OLMO35_TOKEN_IDS.image_token_ids)
    entry: dict = {"source": name}
    try:
        dataset = _config(name, annotation_sampling, mixture, frames, variant, data_root).build(
            tokenizer
        )
    except Exception as exc:  # noqa: BLE001
        entry["error"] = f"build: {type(exc).__name__}: {exc}"
        entry["traceback"] = traceback.format_exc()[-2000:]
        return entry
    n_rows = len(dataset)
    entry["rows"] = n_rows
    for attr in ("n_rows_total", "n_clips_total"):  # frame loaders: rows before the frame filter
        if hasattr(dataset, attr):
            entry["rows_total"] = int(getattr(dataset, attr))
    rng = np.random.RandomState(seed)
    indices = rng.choice(n_rows, size=min(n_probe, n_rows), replace=False)
    tokens, loss_weight, loss_tokens, documents, crops, image_tokens = [], [], [], [], [], []
    over_length, errors, rendered = 0, [], False
    for index in indices.tolist():
        try:
            get = getattr(dataset, "get", None)
            example = get(index, 0) if get is not None else dataset[index]
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{index}: {type(exc).__name__}: {str(exc)[:200]}")
            continue
        n = len(example["input_ids"])
        tokens.append(n)
        loss_weight.append(float(example["loss_masks"].sum()))
        loss_tokens.append(int((example["loss_masks"] > 0).sum()))
        docs = example.get("document_ids")
        documents.append(int(len(np.unique(docs))) if docs is not None else 1)
        crops.append(int(example["images"].shape[0]))
        image_tokens.append(int(example["token_type_ids"].sum()))
        over_length += int(n > 65_536)
        if not rendered:
            Path(renders, f"{name}.txt").write_text(_render(tokenizer, example, image_ids))
            rendered = True
    entry.update(
        probed=len(tokens),
        errors=len(errors),
        error_examples=errors[:5],
        mean_tokens=float(np.mean(tokens)) if tokens else None,
        mean_loss_weight=float(np.mean(loss_weight)) if tokens else None,
        mean_loss_tokens=float(np.mean(loss_tokens)) if tokens else None,
        mean_documents=float(np.mean(documents)) if tokens else None,
        mean_crops=float(np.mean(crops)) if tokens else None,
        mean_image_tokens=float(np.mean(image_tokens)) if tokens else None,
        max_tokens=int(np.max(tokens)) if tokens else None,
        p50_tokens=float(np.percentile(tokens, 50)) if tokens else None,
        p99_tokens=float(np.percentile(tokens, 99)) if tokens else None,
        p50_loss_weight=float(np.percentile(loss_weight, 50)) if tokens else None,
        p99_loss_weight=float(np.percentile(loss_weight, 99)) if tokens else None,
        max_loss_weight=float(np.max(loss_weight)) if tokens else None,
        over_65536=over_length,
        seconds=round(time.time() - t0, 1),
    )
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sources", default=None, help="Comma-separated; default: all 42")
    parser.add_argument("--annotation-sampling", default="all")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--mixture", choices=("v1", "v4"), default="v1")
    parser.add_argument(
        "--variant",
        choices=("base", "hires", "hires_all", "ratio", "n1", "n4", "n3", "v8_hires75_ratio"),
        default="base",
        help="v4 variant (olmo35_sft_mm_v4.VARIANTS)",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="v4: root of the copied v4 data tree (passed to build_source_config)",
    )
    parser.add_argument("--n", type=int, default=N_PROBE, help="Rows drawn per source")
    parser.add_argument("--n-per-source", default="", help="name=N,... overrides of --n")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--tokenizer", default=None, help="Local copy of the SFT tokenizer (default: the hub id)"
    )
    parser.add_argument("--frames-root", default=None, help="EVUD/STAR frames root (v4)")
    parser.add_argument("--min-frame-coverage", type=float, default=None)
    args = parser.parse_args()
    n_per = {k: int(v) for k, v in (kv.split("=") for kv in args.n_per_source.split(",") if kv)}
    frames: dict = {}
    if args.frames_root is not None:
        frames["frames_root"] = args.frames_root
    if args.min_frame_coverage is not None:
        frames["min_frame_coverage"] = args.min_frame_coverage
    out = Path(args.out)
    renders = out / "renders"
    renders.mkdir(parents=True, exist_ok=True)
    if args.sources:
        names = args.sources.split(",")
    elif args.mixture == "v4":
        from olmo_core.data.multimodal.mixtures import olmo35_sft_mm_v4 as v4

        names = list(v4.missing_mean_tokens(v4.mean_tokens(args.variant)))
    else:
        names = _all_sources()
    results = {}
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(
                probe_source,
                n,
                args.annotation_sampling,
                str(renders),
                args.mixture,
                n_per.get(n, args.n),
                args.seed,
                frames,
                args.tokenizer,
                args.variant,
                args.data_root,
            ): n
            for n in names
        }
        for future in as_completed(futures):
            entry = future.result()
            results[entry["source"]] = entry
            print(json.dumps({k: v for k, v in entry.items() if k != "traceback"}), flush=True)
    from olmo_core.data.multimodal.mixture_weights import compute_flat_mixture_weights
    from olmo_core.data.multimodal.mixtures.image_only_v9 import (
        IMAGE_ONLY_V9_SUBMIXTURES,
    )

    lengths = {"tulu4": 1, **{n: e.get("rows", 0) for n, e in results.items()}}
    if all(lengths.get(s.name) for g in IMAGE_ONLY_V9_SUBMIXTURES for s in g.datasets):
        rates = dict(compute_flat_mixture_weights(IMAGE_ONLY_V9_SUBMIXTURES, lengths))
        for name, rate in rates.items():
            if name in results:
                results[name]["v9_example_rate"] = rate
    (out / "probe.json").write_text(
        json.dumps(
            {
                "probe": {
                    "mixture": args.mixture,
                    "rows_per_source": args.n,
                    "rows_per_source_overrides": n_per,
                    "seed": args.seed,
                    "tokenizer": args.tokenizer,
                    "annotation_sampling": args.annotation_sampling,
                    "host": os.uname().nodename,
                },
                "sources": [results[n] for n in names if n in results],
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
