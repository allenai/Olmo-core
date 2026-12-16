"""Pre-extract uniformly spaced frames of the stage-2 v4 mp4 sources (EVUD, STAR) to JPEGs.

The Olmo 3.5 multimodal SFT shows a video clip as at most 8 still images
(:mod:`olmo_core.data.multimodal.video_frames`), and the TPU image has no video decoder, so the
frames are decoded once, offline, on CPU, by this script. For every distinct clip it writes::

    <output-root>/<source>/frames/<clip key>/00.jpg ... 07.jpg
    <output-root>/<source>/index/part-<shard>-of-<num-shards>.jsonl

Each index line is ``{"key", "video", "start", "end", "fps", "n_video_frames", "timestamps",
"frame_indices", "width", "height", "frames"}`` with ``frames`` relative to
``<output-root>/<source>``; a clip that cannot be decoded gets ``{"key", "video", "error"}``
and is left out by the loaders. The keys are the loaders' own
(:func:`~olmo_core.data.multimodal.video_frames.evud_clip_key`,
:func:`~olmo_core.data.multimodal.video_frames.star_clip_key`).

Frames are the midpoints of ``--num-frames`` equal segments of the clip
(:func:`~olmo_core.data.multimodal.video_frames.uniform_timestamps`): the whole mp4 for EVUD,
``[start, end]`` of the Charades video for STAR. They are decoded sequentially (no seeking),
resized so the long side is at most ``--max-side`` pixels, and saved at ``--jpeg-quality``.
Needs ``opencv-python`` (``cv2``) with its bundled FFmpeg.

Shards are independent (``--shard i --num-shards n``), so a data job can run them in parallel;
a shard whose index part already exists is skipped unless ``--overwrite``.

Examples::

    # 20 clips per source into a scratch directory
    python src/scripts/data/extract_video_frames.py --source evud --limit 20 --output-root /tmp/f
    # one of 16 shards of the full STAR set into the default root
    python src/scripts/data/extract_video_frames.py --source star --shard 3 --num-shards 16
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from multiprocessing import Pool
from typing import Any, Dict, List, Optional

from olmo_core.data.multimodal.video_frames import (
    CHARADES_DIR,
    EVUD_FRAME_SUBSETS,
    EVUD_HOME,
    STAR_HOME,
    VIDEO_FRAMES_ROOT,
    evud_clips,
    star_clips,
    uniform_timestamps,
)

log = logging.getLogger("extract_video_frames")


def _target_indices(
    start: Optional[float], end: Optional[float], fps: float, n_video_frames: int, k: int
) -> tuple:
    """Frame indices (and their times) of the ``k`` segment midpoints of ``[start, end]``."""
    duration = n_video_frames / fps
    lo = 0.0 if start is None else max(0.0, min(start, duration))
    hi = duration if end is None else max(lo, min(end, duration))
    times = uniform_timestamps(lo, hi, k)
    indices = [min(n_video_frames - 1, max(0, int(t * fps))) for t in times]
    return times, indices


def extract_clip(
    clip: Dict[str, Any], out_dir: str, rel_dir: str, *, k: int, max_side: int, quality: int
) -> Dict[str, Any]:
    """Decode the ``k`` frames of one clip into ``out_dir`` and return its index entry."""
    import cv2

    entry: Dict[str, Any] = dict(
        key=clip["key"], video=clip["video"], start=clip["start"], end=clip["end"]
    )
    cap = cv2.VideoCapture(clip["video"])
    try:
        if not cap.isOpened():
            return dict(entry, error="cannot open")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0 or n_meta <= 0:
            return dict(entry, error=f"bad metadata fps={fps} frames={n_meta}")
        times, indices = _target_indices(clip["start"], clip["end"], fps, n_meta, k)
        wanted = sorted(set(indices))
        decoded: Dict[int, Any] = {}
        last = None
        pos = 0
        for target in wanted:
            while pos < target and cap.grab():
                pos += 1
            if pos < target:
                break  # the video is shorter than its metadata says
            ok, frame = cap.read()
            if not ok:
                break
            pos += 1
            decoded[target] = frame
            last = frame
        if last is None:
            return dict(entry, error="no frame decoded")
        short_read = len(decoded) < len(wanted)
        frames = [decoded.get(i, last) for i in indices]
        os.makedirs(out_dir, exist_ok=True)
        rel_paths: List[str] = []
        h, w = frames[0].shape[:2]
        scale = min(1.0, max_side / max(h, w))
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        for j, frame in enumerate(frames):
            if scale < 1.0:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            name = f"{j:02d}.jpg"
            if not cv2.imwrite(
                os.path.join(out_dir, name), frame, [cv2.IMWRITE_JPEG_QUALITY, quality]
            ):
                return dict(entry, error=f"cannot write {name}")
            rel_paths.append(f"{rel_dir}/{name}")
        entry.update(
            fps=fps,
            n_video_frames=n_meta,
            timestamps=[round(t, 3) for t in times],
            frame_indices=indices,
            width=size[0],
            height=size[1],
            frames=rel_paths,
        )
        if short_read:
            entry["short_read"] = True
        return entry
    finally:
        cap.release()


def _work(args) -> Dict[str, Any]:
    clip, src_root, k, max_side, quality = args
    rel_dir = f"frames/{clip['key']}"
    try:
        return extract_clip(
            clip, os.path.join(src_root, rel_dir), rel_dir, k=k, max_side=max_side, quality=quality
        )
    except Exception as exc:  # noqa: BLE001 - record and keep going
        return dict(key=clip["key"], video=clip["video"], error=f"{type(exc).__name__}: {exc}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--source", choices=("evud", "star"), required=True)
    p.add_argument("--output-root", default=VIDEO_FRAMES_ROOT)
    p.add_argument("--num-frames", type=int, default=8)
    p.add_argument("--max-side", type=int, default=768)
    p.add_argument("--jpeg-quality", type=int, default=90)
    p.add_argument("--limit", type=int, default=None, help="Only the first N clips (testing).")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--evud-home", default=EVUD_HOME)
    p.add_argument("--evud-subsets", nargs="+", default=list(EVUD_FRAME_SUBSETS))
    p.add_argument("--star-home", default=STAR_HOME)
    p.add_argument("--charades-dir", default=CHARADES_DIR)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if not 0 <= args.shard < args.num_shards:
        raise SystemExit(f"--shard {args.shard} not in [0, {args.num_shards})")

    if args.source == "evud":
        clips = evud_clips(args.evud_home, args.evud_subsets)
    else:
        clips = star_clips(args.star_home, args.charades_dir)
    if args.limit is not None:
        clips = clips[: args.limit]
    clips = clips[args.shard :: args.num_shards]

    src_root = os.path.join(args.output_root, args.source)
    index_dir = os.path.join(src_root, "index")
    os.makedirs(index_dir, exist_ok=True)
    part = os.path.join(index_dir, f"part-{args.shard:05d}-of-{args.num_shards:05d}.jsonl")
    if os.path.exists(part) and not args.overwrite:
        log.info(f"{part} exists; skipping (pass --overwrite to redo)")
        return
    log.info(f"{args.source}: {len(clips):,} clips -> {src_root} ({args.workers} workers)")
    t0 = time.time()
    jobs = [(c, src_root, args.num_frames, args.max_side, args.jpeg_quality) for c in clips]
    entries = []
    with Pool(args.workers) as pool:
        for i, entry in enumerate(pool.imap(_work, jobs, chunksize=4)):
            entries.append(entry)
            if (i + 1) % 500 == 0:
                log.info(f"{i + 1:,}/{len(jobs):,} clips, {time.time() - t0:.0f}s")
    tmp = part + ".tmp"
    with open(tmp, "w") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")
    os.replace(tmp, part)
    n_err = sum("error" in e for e in entries)
    n_short = sum(bool(e.get("short_read")) for e in entries)
    log.info(
        f"done: {len(entries) - n_err:,} clips extracted, {n_err:,} errors, {n_short:,} short "
        f"reads, {time.time() - t0:.1f}s -> {part}"
    )


if __name__ == "__main__":
    main()
