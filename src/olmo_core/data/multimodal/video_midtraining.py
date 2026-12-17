"""Adaptive multi-FPS video mid-training dataset reading compact path manifests.

Covers v9 Pillar 4 video corpora (Molmo2-Cap, Molmo2-VideoPoint, Molmo2-VideoTrack,
PLM-Video-Human SA-V rcap, Ego4D narrations/summaries/goalstep/NLQ, EgoExo4D keysteps,
Something-Something-v2, RoboVQA human, SpatialVID-HQ pilot) without duplicating raw video files.

Expected prepared Arrow manifest schema:
  - ``id``: string
  - ``video_path``: string (path to MP4/WebM/MKV on disk; empty string if ``frame_paths`` is used)
  - ``start_sec``: float64 (``>= 0.0``)
  - ``end_sec``: float64 (``<= 0.0`` uses full video duration)
  - ``fps_mode``: string (``"high_motion"`` | ``"narrative"`` | ``"long_horizon"``)
  - ``branches``: list of structs ``{"style": str, "prompt": str, "text": str}``
  - optional ``frame_paths``: list of JPEG/PNG frame paths on disk (used when ``video_path`` is empty)
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from olmo_core.config import Config
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from .dataset_compat import BATCH_INDEX, IndexedArrow
from .message_sequence import encode_sft_example
from .pixmo_cap import style_tag_prompt
from .sft_common import (
    AnnotationSampling,
    EpochSeededExamples,
    SftMessageFormat,
    decode_pil_image,
    get_example_with_skip,
    load_hf_dataset,
    load_keep_rows,
    select_annotation,
    truncate_for_format,
    validate_annotation_sampling,
    validate_max_turns_per_doc,
    validate_sft_message_format,
)

__all__ = [
    "VIDEO_FPS_PROFILES",
    "format_timestamp_label",
    "decode_video_frames_pyav",
    "VideoMidtrainingDatasetConfig",
    "VideoMidtrainingDataset",
]

log = logging.getLogger(__name__)

#: Default adaptive multi-FPS profiles matching the v9 recipe plan.
VIDEO_FPS_PROFILES: Dict[str, Dict[str, Any]] = {
    "high_motion": {"fps": 2.0, "max_frames": 32, "frame_max_crops": 1},
    "narrative": {"fps": 1.0, "max_frames": 32, "frame_max_crops": 1},
    "long_horizon": {"fps": 0.25, "max_frames": 64, "frame_max_crops": 1},
}

FrameDecoderFn = Callable[
    [str, float, float, float, int, int],
    Tuple[List[Image.Image], List[float]],
]


def format_timestamp_label(sec: float) -> str:
    """Format a video timestamp as ``[t=MM:SS.ss]`` (e.g. ``[t=00:02.25s]``)."""
    s = max(0.0, float(sec))
    mins = int(s // 60)
    rem = s - 60 * mins
    return f"[t={mins:02d}:{rem:05.2f}s]"


def decode_video_frames_pyav(
    video_path: str,
    start_sec: float,
    end_sec: float,
    fps: float,
    max_frames: int,
    max_side: int = 512,
) -> Tuple[List[Image.Image], List[float]]:
    """Seek-and-sample RGB PIL frames from a video clip using PyAV."""
    import av

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    with av.open(video_path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        tb = float(stream.time_base) if stream.time_base is not None else 1.0 / 30.0
        dur = 0.0
        if stream.duration is not None and stream.time_base is not None:
            dur = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            dur = float(container.duration) / 1_000_000.0

        t0 = max(0.0, float(start_sec))
        t1 = float(end_sec) if end_sec > t0 else (dur if dur > t0 else t0 + 10.0)
        if dur > 0.0:
            t1 = min(t1, dur)
        clip_len = max(0.1, t1 - t0)
        n_target = max(2, min(int(max_frames), int(math.ceil(clip_len * fps)) + 1))
        targets = np.linspace(t0, max(t0, t1 - 1e-3), n_target).tolist()

        if t0 > 1.0:
            try:
                container.seek(int(max(0.0, t0 - 0.5) * 1_000_000), any_frame=False, backward=True)
            except Exception:
                pass

        frames_out: List[Image.Image] = []
        ts_out: List[float] = []
        ti = 0
        last_pil: Optional[Image.Image] = None
        last_t = t0

        for frame in container.decode(stream):
            t_cur = float(frame.pts * tb) if frame.pts is not None else last_t
            if t_cur + 0.05 < targets[ti]:
                continue
            pil = frame.to_image().convert("RGB")
            if max(pil.size) > max_side:
                pil.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
            last_pil = pil
            last_t = t_cur
            while ti < len(targets) and t_cur + 0.05 >= targets[ti]:
                frames_out.append(pil)
                ts_out.append(max(0.0, t_cur - t0))
                ti += 1
            if ti >= len(targets) or (t1 > 0 and t_cur > t1 + 0.5):
                break

        if not frames_out and last_pil is not None:
            frames_out.append(last_pil)
            ts_out.append(0.0)
        if not frames_out:
            raise ValueError(f"Decoded 0 frames from {video_path} [{t0:.2f}, {t1:.2f}]")
        return frames_out, ts_out


@dataclass
class VideoMidtrainingDatasetConfig(Config):
    """Configuration for :class:`VideoMidtrainingDataset`."""

    dataset_path: str
    split: str = "train"
    video_path_column: str = "video_path"
    frame_paths_column: str = "frame_paths"
    start_sec_column: str = "start_sec"
    end_sec_column: str = "end_sec"
    fps_mode_column: str = "fps_mode"
    branches_column: str = "branches"
    style: Optional[str] = None
    default_fps_mode: str = "narrative"
    fps_override: Optional[float] = None
    max_frames_override: Optional[int] = None
    frame_max_crops: int = 1
    frame_max_side: int = 512
    max_sequence_length: int = 8192
    loss_token_weighting: str = "none"
    message_weight: Optional[float] = None
    message_format: SftMessageFormat = "document"
    annotation_sampling: AnnotationSampling = "sequence"
    max_turns_per_doc: Optional[int] = None
    seed: int = 0
    keep_rows_path: Optional[str] = None
    token_ids: Molmo2TokenIds = field(default_factory=Molmo2TokenIds, repr=False)

    def __post_init__(self) -> None:
        validate_sft_message_format(self.message_format)
        validate_annotation_sampling(self.annotation_sampling, self.loss_token_weighting)
        validate_max_turns_per_doc(self.max_turns_per_doc, self.annotation_sampling)
        if self.default_fps_mode not in VIDEO_FPS_PROFILES:
            raise OLMoConfigurationError(
                f"default_fps_mode must be one of {tuple(VIDEO_FPS_PROFILES)}, got {self.default_fps_mode!r}"
            )
        if self.frame_max_crops < 1:
            raise OLMoConfigurationError(f"frame_max_crops must be >= 1, got {self.frame_max_crops!r}")
        if self.fps_override is not None and self.fps_override <= 0:
            raise OLMoConfigurationError(f"fps_override must be > 0, got {self.fps_override!r}")
        if self.max_frames_override is not None and self.max_frames_override < 1:
            raise OLMoConfigurationError(
                f"max_frames_override must be >= 1, got {self.max_frames_override!r}"
            )

    def build(
        self, tokenizer, *, frame_decoder: Optional[FrameDecoderFn] = None
    ) -> "VideoMidtrainingDataset":
        return VideoMidtrainingDataset(self, tokenizer, frame_decoder=frame_decoder)


class VideoMidtrainingDataset(EpochSeededExamples):
    """Map-style dataset for adaptive multi-FPS video manifests with shared-video prefix branching."""

    def __init__(
        self,
        config: VideoMidtrainingDatasetConfig,
        tokenizer,
        *,
        frame_decoder: Optional[FrameDecoderFn] = None,
    ):
        self.config = config
        self.tokenizer = tokenizer
        self._frame_decoder: FrameDecoderFn = frame_decoder or decode_video_frames_pyav
        if os.path.isfile(os.path.join(config.dataset_path, BATCH_INDEX)):
            self._data: Any = IndexedArrow(config.dataset_path)
        else:
            self._data = load_hf_dataset(config.dataset_path, split=config.split)
        cols = set(self._data.column_names)
        if config.branches_column not in cols:
            raise OLMoConfigurationError(
                f"{config.dataset_path!r} lacks column {config.branches_column!r} (has {sorted(cols)})"
            )
        if config.video_path_column not in cols and config.frame_paths_column not in cols:
            raise OLMoConfigurationError(
                f"{config.dataset_path!r} lacks {config.video_path_column!r} and {config.frame_paths_column!r}"
            )
        self._keep: Optional[np.ndarray] = (
            load_keep_rows(config.keep_rows_path, len(self._data), config.dataset_path)
            if config.keep_rows_path is not None
            else None
        )
        self._warned = 0
        log.info(
            "VideoMidtraining (%s): %d / %d rows (default_fps_mode=%s, frame_max_crops=%d)",
            config.dataset_path,
            len(self),
            len(self._data),
            config.default_fps_mode,
            config.frame_max_crops,
        )

    def __len__(self) -> int:
        return len(self._data) if self._keep is None else len(self._keep)

    def _resolve_profile(self, row: Dict[str, Any]) -> Tuple[float, int, int]:
        cfg = self.config
        mode = str(row.get(cfg.fps_mode_column) or cfg.default_fps_mode).strip()
        prof = VIDEO_FPS_PROFILES.get(mode, VIDEO_FPS_PROFILES[cfg.default_fps_mode])
        fps = float(cfg.fps_override if cfg.fps_override is not None else prof["fps"])
        max_frames = int(
            cfg.max_frames_override if cfg.max_frames_override is not None else prof["max_frames"]
        )
        frame_crops = int(cfg.frame_max_crops)
        return fps, max_frames, frame_crops

    def _load_frames(self, row: Dict[str, Any]) -> Tuple[List[Image.Image], List[float], int]:
        cfg = self.config
        fps, max_frames, frame_crops = self._resolve_profile(row)
        vpath = str(row.get(cfg.video_path_column) or "").strip()
        if vpath:
            start_sec = float(row.get(cfg.start_sec_column) or 0.0)
            end_sec = float(row.get(cfg.end_sec_column) or 0.0)
            frames, ts = self._frame_decoder(
                vpath, start_sec, end_sec, fps, max_frames, cfg.frame_max_side
            )
            return frames, ts, frame_crops
        fpaths = list(row.get(cfg.frame_paths_column) or [])
        if not fpaths:
            raise ValueError("row has neither video_path nor frame_paths")
        if len(fpaths) > max_frames:
            idxs = np.linspace(0, len(fpaths) - 1, max_frames).round().astype(int).tolist()
            fpaths = [fpaths[i] for i in idxs]
        frames = [decode_pil_image(p) for p in fpaths]
        ts = [i / max(fps, 1e-3) for i in range(len(frames))]
        return frames, ts, frame_crops

    def _extract_turns(self, row: Dict[str, Any]) -> List[Tuple[str, str]]:
        cfg = self.config
        raw_branches = row.get(cfg.branches_column) or []
        turns: List[Tuple[str, str]] = []
        for b in raw_branches:
            style = str(b.get("style") or cfg.style or "").strip()
            prompt = str(b.get("prompt") or "").strip()
            text = str(b.get("text") or "").strip()
            if (not style and not prompt) or not text:
                continue
            user_msg = (
                f"{style_tag_prompt(style)} {prompt}"
                if (style and prompt)
                else (prompt or style_tag_prompt(style))
            )
            turns.append((user_msg, text))
        if not turns:
            raise ValueError("no valid video branches")
        return turns

    def _build(self, index: int, epoch: Optional[int] = None) -> Dict[str, np.ndarray]:
        cfg = self.config
        row_idx = index if self._keep is None else int(self._keep[index])
        row = self._data[row_idx]
        rng = self.epoch_rng(index, epoch)
        frames, timestamps, frame_crops = self._load_frames(row)
        turns = self._extract_turns(row)
        if cfg.annotation_sampling == "one" and len(turns) > 1:
            k = select_annotation(cfg.seed, index, self.resolve_epoch(epoch), len(turns))
            turns = [turns[k]]
        labels = [format_timestamp_label(t) for t in timestamps]
        seq = encode_sft_example(
            self.tokenizer,
            frames,
            turns,
            max_crops=frame_crops,
            max_images=len(frames),
            image_labels=labels,
            per_image_max_crops=[frame_crops] * len(frames),
            loss_token_weighting=cfg.loss_token_weighting,
            message_weight=cfg.message_weight,
            token_ids=cfg.token_ids,
            message_format=cfg.message_format,
            shuffle_rng=rng,
            branches_as_documents=cfg.annotation_sampling == "documents",
            branches_as_sequence=cfg.annotation_sampling == "sequence",
            max_branches_per_doc=cfg.max_turns_per_doc,
            document_token_budget=cfg.max_sequence_length,
        )
        return truncate_for_format(seq, cfg.max_sequence_length, cfg.token_ids, cfg.message_format)

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        return get_example_with_skip(self, index, len(self))
