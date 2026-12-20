"""Adaptive multi-FPS video mid-training dataset reading compact path manifests.

Covers v9 Pillar 4 video corpora (Molmo2-Cap, Molmo2-VideoPoint, Molmo2-VideoTrack,
PLM-Video-Human SA-V rcap, Ego4D narrations/summaries/NLQ, EgoExo4D keysteps,
Something-Something-v2, RoboVQA human, SpatialVID-HQ pilot) without duplicating raw video files.

Expected prepared Arrow manifest schema:
  - ``id``: string
  - ``video_path``: string (path to MP4/WebM/MKV on disk)
  - ``start_sec``: float64 (``>= 0.0``)
  - ``end_sec``: float64 (``<= 0.0`` uses full video duration)
  - ``fps_mode``: string (``"high_motion"`` | ``"narrative"`` | ``"long_horizon"``)
  - ``branches``: list of structs ``{"style": str, "prompt": str, "text": str, optional "meta_json": str}``
"""

from __future__ import annotations

import inspect
import json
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
from .grounding import (
    format_box_inline,
    format_multi_image_points_tag,
    format_video_track_tag,
    validate_coord_format,
)
from .message_sequence import encode_sft_example
from .pixmo_cap import style_tag_prompt
from .sft_common import (
    AnnotationSampling,
    EpochSeededExamples,
    SftMessageFormat,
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

#: Default adaptive multi-FPS profiles for v9 video corpora.
VIDEO_FPS_PROFILES: Dict[str, Dict[str, Any]] = {
    "high_motion": {"fps": 2.0, "max_frames": 32},
    "narrative": {"fps": 1.0, "max_frames": 32},
    "long_horizon": {"fps": 0.25, "max_frames": 64},
}

FrameDecoderFn = Callable[
    ...,
    Tuple[List[Image.Image], List[float]],
]


def format_timestamp_label(sec: float) -> str:
    """Format a video timestamp as ``[t=MM:SS.ss]`` (e.g. ``[t=00:02.25s]``)."""
    s = max(0.0, float(sec))
    mins = int(s // 60)
    rem = s - 60 * mins
    return f"[t={mins:02d}:{rem:05.2f}s]"


def _build_target_times(
    t0: float,
    t1: float,
    fps: float,
    max_frames: int,
    required_times: Optional[Sequence[float]] = None,
    *,
    exact_required_times: bool = False,
    exact_span_grace_sec: float = 0.05,
) -> List[float]:
    """Compute sorted absolute target timestamps in ``[t0, t1]``, prioritizing ``required_times``
    (given clip-relative to ``t0``) so labelled/teacher frames are always decoded.

    When ``exact_required_times=True``, validates unmodified clip-relative timestamps against
    the actual clip span ``[0, max(0, t1 - t0) + exact_span_grace_sec]`` WITHOUT clamping,
    enforces strictly increasing distinct finite timestamps (``>= 2``), and raises ``ValueError``
    on any missing, non-numeric, unordered, duplicate, out-of-span, or over-budget grid.
    """
    actual_clip_len = max(0.0, t1 - t0)
    clip_len = max(0.1, actual_clip_len)
    n_uniform = max(2, min(int(max_frames), int(math.ceil(clip_len * fps)) + 1))
    uniform = np.linspace(t0, max(t0, t1 - 1e-3), n_uniform).tolist()

    if required_times is None or len(required_times) == 0:
        if exact_required_times:
            raise ValueError(
                "exact_required_times=True requires a non-empty teacher frame grid (>= 2 timestamps)"
            )
        return uniform

    raw_vals: List[float] = []
    for idx, x in enumerate(required_times):
        if isinstance(x, bool):
            raise ValueError(f"Boolean teacher timestamp at index {idx}: {x!r}")
        try:
            raw_vals.append(float(x))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Non-numeric teacher timestamp at index {idx}: {x!r}") from exc

    if exact_required_times:
        if len(raw_vals) < 2:
            raise ValueError(
                f"exact_required_times=True requires >= 2 teacher timestamps, got {len(raw_vals)}"
            )
        for idx, r in enumerate(raw_vals):
            if not math.isfinite(r):
                raise ValueError(f"Non-finite teacher timestamp at index {idx}: {r!r}")
            if r < -1e-3:
                raise ValueError(f"Negative clip-relative teacher timestamp at index {idx}: {r}")
            if r > actual_clip_len + exact_span_grace_sec:
                raise ValueError(
                    f"Teacher timestamp {r:.3f}s at index {idx} exceeds actual clip span "
                    f"{actual_clip_len:.3f}s ([{t0:.2f}s, {t1:.2f}s], grace={exact_span_grace_sec:.3f}s); "
                    f"verify clip start_sec/end_sec offsets"
                )
            if idx > 0 and r <= raw_vals[idx - 1] + 1e-6:
                raise ValueError(
                    f"Teacher timestamps must be strictly increasing: index {idx} ({r:.4f}s) <= "
                    f"{raw_vals[idx - 1]:.4f}s"
                )
        if len(raw_vals) > max_frames:
            raise ValueError(
                f"exact_required_times=True requires {len(raw_vals)} unique teacher frames, "
                f"exceeding max_frames={max_frames}; use fps_mode='long_horizon' or increase "
                f"max_frames_override >= {len(raw_vals)} and max_sequence_length >= 16384"
            )
        # Return unmodified absolute timestamps (NO silent clamping to t1!) so residual checks
        # compare decoded PTS directly against the original requested timestamps.
        return [t0 + max(0.0, r) for r in raw_vals]

    # Non-exact mode: convert clip-relative required times to clamped absolute times and dedupe
    # within 0.12 s before merging with uniform filler frames.
    req_abs: List[float] = []
    for r in sorted(raw_vals):
        ab = min(max(t0 + r, t0), max(t0, t1))
        if not req_abs or abs(ab - req_abs[-1]) >= 0.12:
            req_abs.append(ab)

    if len(req_abs) >= max_frames:
        idxs = np.linspace(0, len(req_abs) - 1, max_frames).round().astype(int).tolist()
        return [req_abs[i] for i in idxs]

    merged = list(req_abs)
    for u in uniform:
        if len(merged) >= max_frames:
            break
        if all(abs(u - m) >= 0.15 for m in merged):
            merged.append(u)
    merged.sort()
    return merged


def decode_video_frames_pyav(
    video_path: str,
    start_sec: float,
    end_sec: float,
    fps: float,
    max_frames: int,
    max_side: int = 512,
    required_times: Optional[Sequence[float]] = None,
    *,
    exact_required_times: bool = False,
    exact_time_tol_sec: float = 0.25,
) -> Tuple[List[Image.Image], List[float]]:
    """Seek-and-sample RGB PIL frames from a video clip using PyAV.

    Uses exact nearest-PTS frame selection (never biasing early by a fixed lookahead margin)
    with direct keyframe seeking across sparse gaps (>= 2.5 s) and automatic backward fallback
    if a container seek overshoots the target timestamp.
    """
    import av

    if exact_required_times:
        if isinstance(start_sec, bool) or isinstance(end_sec, bool):
            raise ValueError(
                f"Boolean clip bounds in exact mode: start_sec={start_sec!r}, end_sec={end_sec!r}"
            )
        if not math.isfinite(float(start_sec)) or not math.isfinite(float(end_sec)):
            raise ValueError(
                f"Non-finite clip bounds in exact mode: start_sec={start_sec!r}, end_sec={end_sec!r}"
            )
        if float(start_sec) < 0.0:
            raise ValueError(f"Negative start_sec={start_sec} not allowed in exact mode")
        if float(end_sec) < 0.0:
            raise ValueError(f"Negative end_sec={end_sec} not allowed in exact mode")
        if float(end_sec) > 0.0 and float(end_sec) <= float(start_sec):
            raise ValueError(
                f"Invalid clip bounds in exact mode: end_sec={end_sec} <= start_sec={start_sec}"
            )
        if not math.isfinite(float(exact_time_tol_sec)) or float(exact_time_tol_sec) <= 0.0:
            raise ValueError(f"exact_time_tol_sec must be > 0, got {exact_time_tol_sec!r}")

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    with av.open(video_path) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {video_path}")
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
            if t0 >= dur - 1e-2:
                raise ValueError(f"start_sec={t0:.2f} >= video duration={dur:.2f} for {video_path}")
            if exact_required_times and float(end_sec) > 0.0 and float(end_sec) > dur + 0.25:
                raise ValueError(
                    f"end_sec={float(end_sec):.3f}s exceeds video duration={dur:.3f}s for {video_path} "
                    "in exact_required_times mode (refusing to silently clamp)"
                )
            t1 = min(t1, dur)

        targets = _build_target_times(
            t0,
            t1,
            fps,
            max_frames,
            required_times=required_times,
            exact_required_times=exact_required_times,
        )

        frames_out: List[Image.Image] = []
        ts_out: List[float] = []
        cur_stream_t = -1e9
        prev_t: Optional[float] = None
        prev_pil: Optional[Image.Image] = None
        cur_t: Optional[float] = None
        cur_pil: Optional[Image.Image] = None
        decoder = None

        def _resize(frame) -> Image.Image:
            pil = frame.to_image().convert("RGB")
            if max(pil.size) > max_side:
                pil.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
            return pil

        def _seek_before(target_t: float):
            """Seek backward with safety margin and verify first decoded frame doesn't overshoot."""
            nonlocal cur_stream_t, prev_t, prev_pil, cur_t, cur_pil
            for backoff in (1.0, 5.0, target_t + 1.0):
                seek_s = max(0.0, target_t - backoff)
                try:
                    container.seek(int(seek_s * 1_000_000), any_frame=False, backward=True)
                except Exception:
                    container.seek(0, any_frame=False, backward=True)
                    seek_s = 0.0
                dec = container.decode(stream)
                prev_t = None
                prev_pil = None
                cur_t = None
                cur_pil = None
                cur_stream_t = -1e9
                if seek_s <= 0.0:
                    return dec
                # Peek first frame to ensure container seek did not land past target_t.
                try:
                    first_fr = next(dec)
                except StopIteration:
                    return iter(())
                ft = float(first_fr.pts * tb) if first_fr.pts is not None else 0.0
                if ft <= target_t + 0.04:
                    cur_stream_t = ft
                    if ft >= target_t - 0.5:
                        cur_t = ft
                        cur_pil = _resize(first_fr)
                    else:
                        # Frame is before window; keep decoding normally from dec.
                        cur_t = ft
                        cur_pil = None
                    return dec
            return container.decode(stream)

        ti = 0
        if targets[0] > 1.5:
            decoder = _seek_before(targets[0])
        else:
            decoder = container.decode(stream)

        last_emitted_t = -1e9

        def _emit_nearest(
            target_t: float,
            p_t: Optional[float],
            p_pil: Optional[Image.Image],
            c_t: float,
            c_pil: Image.Image,
        ) -> None:
            nonlocal last_emitted_t
            use_prev = (
                p_pil is not None
                and p_t is not None
                and p_t >= last_emitted_t - 1e-6
                and abs(target_t - p_t) <= abs(c_t - target_t)
            )
            chosen_pil, chosen_t = (p_pil, p_t) if use_prev else (c_pil, c_t)
            assert chosen_pil is not None and chosen_t is not None
            frames_out.append(chosen_pil)
            # In exact mode, NEVER clamp `chosen_t - t0` to 0.0 (which would mask pre-clip drift!).
            ts_out.append((chosen_t - t0) if exact_required_times else max(0.0, chosen_t - t0))
            last_emitted_t = chosen_t

        while ti < len(targets):
            target_t = targets[ti]
            # Satisfy target immediately if our buffered current frame already reached/passed it.
            if cur_t is not None and cur_pil is not None and cur_t >= target_t:
                _emit_nearest(target_t, prev_t, prev_pil, cur_t, cur_pil)
                ti += 1
                continue

            # Keyframe-jump across large gaps (>= 2.5 s) instead of decoding every frame.
            if cur_stream_t > -1e8 and (target_t - cur_stream_t) >= 2.5:
                decoder = _seek_before(target_t)
                if cur_t is not None and cur_pil is not None and cur_t >= target_t:
                    _emit_nearest(target_t, prev_t, prev_pil, cur_t, cur_pil)
                    ti += 1
                    continue

            reached = False
            for frame in decoder:
                t_fr = float(frame.pts * tb) if frame.pts is not None else max(0.0, cur_stream_t)
                cur_stream_t = t_fr
                if t_fr < target_t:
                    if t_fr >= target_t - 0.5:
                        prev_t = t_fr
                        prev_pil = _resize(frame)
                    cur_t = t_fr
                    cur_pil = None
                    continue
                # First frame with t_fr >= target_t: evaluate nearest-PTS between prev and cur!
                fr_pil = _resize(frame)
                cur_t = t_fr
                cur_pil = fr_pil
                while ti < len(targets) and cur_t >= targets[ti]:
                    _emit_nearest(targets[ti], prev_t, prev_pil, cur_t, cur_pil)
                    ti += 1
                prev_t = cur_t
                prev_pil = cur_pil
                reached = True
                break

            if not reached:
                # Reached EOF before remaining targets.
                eof_pil = cur_pil or prev_pil
                eof_t = cur_t if cur_pil is not None else prev_t
                if exact_required_times:
                    # In exact mode, NEVER silently repeat frames at EOF! Allow only a single
                    # final requested timestamp within exact_time_tol_sec of a distinct unseen frame.
                    if (
                        ti == len(targets) - 1
                        and eof_pil is not None
                        and eof_t is not None
                        and eof_t > last_emitted_t + 1e-6
                        and abs(eof_t - targets[ti]) <= exact_time_tol_sec
                    ):
                        frames_out.append(eof_pil)
                        ts_out.append(eof_t - t0)
                        last_emitted_t = eof_t
                        ti += 1
                    else:
                        raise ValueError(
                            f"exact_required_times=True reached EOF on {video_path} with "
                            f"{len(targets) - ti} unsatisfied teacher timestamps starting at "
                            f"{targets[ti] - t0:.3f}s (last decoded PTS={eof_t})"
                        )
                elif eof_pil is not None and eof_t is not None:
                    while ti < len(targets):
                        frames_out.append(eof_pil)
                        ts_out.append(max(0.0, eof_t - t0))
                        ti += 1
                break

        if not frames_out:
            raise ValueError(f"Decoded 0 frames from {video_path} [{t0:.2f}, {t1:.2f}]")
        if exact_required_times:
            if len(frames_out) != len(targets) or len(ts_out) != len(targets):
                raise ValueError(
                    f"exact_required_times=True lost required teacher frames on {video_path}: "
                    f"decoded {len(frames_out)}/{len(targets)} requested timestamps"
                )
            for i in range(1, len(ts_out)):
                if ts_out[i] <= ts_out[i - 1] + 1e-6:
                    raise ValueError(
                        f"exact_required_times=True produced duplicate or non-increasing physical "
                        f"PTS on {video_path}: ts[{i - 1}]={ts_out[i - 1]:.4f}s -> "
                        f"ts[{i}]={ts_out[i]:.4f}s (requested {targets[i - 1] - t0:.4f}s -> "
                        f"{targets[i] - t0:.4f}s)"
                    )
            max_dt = max(abs(ts_out[i] - (targets[i] - t0)) for i in range(len(targets)))
            if max_dt > exact_time_tol_sec:
                worst_i = max(range(len(targets)), key=lambda i: abs(ts_out[i] - (targets[i] - t0)))
                raise ValueError(
                    f"exact_required_times=True timestamp parity mismatch on {video_path} "
                    f"[{t0:.2f}s, {t1:.2f}s]: frame {worst_i} requested {targets[worst_i] - t0:.3f}s, "
                    f"decoded {ts_out[worst_i]:.3f}s (|dt|={max_dt:.3f}s > tol={exact_time_tol_sec:.3f}s)"
                )
        return frames_out, ts_out


@dataclass
class VideoMidtrainingDatasetConfig(Config):
    """Configuration for :class:`VideoMidtrainingDataset`."""

    dataset_path: str
    split: str = "train"
    video_path_column: str = "video_path"
    start_sec_column: str = "start_sec"
    end_sec_column: str = "end_sec"
    fps_mode_column: str = "fps_mode"
    branches_column: str = "branches"
    required_times_column: str = "required_times"
    """Optional row column carrying clip-relative teacher-sampled frame timestamps (list of floats
    or JSON float list). Also checks ``teacher_frame_times`` if present."""
    preserve_required_times_exact: bool = False
    """When ``True`` and a row/branch provides ``>= 2`` teacher-sampled ``required_times``, decode
    ONLY those exact timestamps (subject to ``eff_max_frames``) without injecting extra filler frames."""
    exact_time_tol_sec: float = 0.25
    """Maximum allowed per-frame timestamp drift (seconds) when ``preserve_required_times_exact=True``."""
    style: Optional[str] = None
    default_fps_mode: str = "narrative"
    fps_override: Optional[float] = None
    max_frames_override: Optional[int] = None
    frame_max_crops: int = 0
    """Per-frame high-res crop count: ``0`` (default) uses a single overview crop (~198 vision
    tokens/frame, eliminating duplicate 1x1 tiles); ``>= 1`` adds tiled crops."""
    frame_max_side: int = 512
    coord_format: str = "html-v2"
    """Coordinate encoding for structured video pointing/tracking targets and masklet cue boxes."""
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
        validate_coord_format(self.coord_format)
        if self.default_fps_mode not in VIDEO_FPS_PROFILES:
            raise OLMoConfigurationError(
                f"default_fps_mode must be one of {tuple(VIDEO_FPS_PROFILES)}, got {self.default_fps_mode!r}"
            )
        if self.frame_max_crops < 0:
            raise OLMoConfigurationError(
                f"frame_max_crops must be >= 0, got {self.frame_max_crops!r}"
            )
        if self.max_sequence_length < 1024:
            raise OLMoConfigurationError(
                f"VideoMidtrainingDataset requires max_sequence_length >= 1024, got {self.max_sequence_length!r}"
            )
        if self.fps_override is not None and self.fps_override <= 0:
            raise OLMoConfigurationError(f"fps_override must be > 0, got {self.fps_override!r}")
        if self.max_frames_override is not None and self.max_frames_override < 1:
            raise OLMoConfigurationError(
                f"max_frames_override must be >= 1, got {self.max_frames_override!r}"
            )
        if self.preserve_required_times_exact:
            if not math.isfinite(float(self.exact_time_tol_sec)) or not (
                0.0 < float(self.exact_time_tol_sec) <= 0.25
            ):
                raise OLMoConfigurationError(
                    f"exact_time_tol_sec must be in (0.0, 0.25], got {self.exact_time_tol_sec!r}"
                )
            configured_max_frames = (
                self.max_frames_override
                if self.max_frames_override is not None
                else int(VIDEO_FPS_PROFILES[self.default_fps_mode]["max_frames"])
            )
            if configured_max_frames > 32 and self.max_sequence_length < 16384:
                raise OLMoConfigurationError(
                    f"preserve_required_times_exact=True with configured max_frames={configured_max_frames} "
                    f"(default_fps_mode={self.default_fps_mode!r}, max_frames_override={self.max_frames_override!r}) "
                    f"requires max_sequence_length >= 16384, got {self.max_sequence_length}"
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
        if frame_decoder is None:
            try:
                import av  # noqa: F401
            except ImportError as exc:
                raise OLMoConfigurationError(
                    "VideoMidtrainingDataset requires PyAV (`pip install av` or install the "
                    "`ai2-olmo-core[video]` extra), but `import av` failed."
                ) from exc
            self._frame_decoder: FrameDecoderFn = decode_video_frames_pyav
        else:
            self._frame_decoder = frame_decoder
        if os.path.isfile(os.path.join(config.dataset_path, BATCH_INDEX)):
            self._data: Any = IndexedArrow(config.dataset_path)
        else:
            self._data = load_hf_dataset(config.dataset_path, split=config.split)
        cols = set(self._data.column_names)
        for req in (config.branches_column, config.video_path_column):
            if req not in cols:
                raise OLMoConfigurationError(
                    f"{config.dataset_path!r} lacks column {req!r} (has {sorted(cols)})"
                )
        self._keep: Optional[np.ndarray] = (
            load_keep_rows(config.keep_rows_path, len(self._data), config.dataset_path)
            if config.keep_rows_path is not None
            else None
        )
        self._warned = 0
        log.info(
            "VideoMidtraining (%s): %d / %d rows (default_fps_mode=%s, frame_max_crops=%d, coord_format=%s)",
            config.dataset_path,
            len(self),
            len(self._data),
            config.default_fps_mode,
            config.frame_max_crops,
            config.coord_format,
        )

    def __len__(self) -> int:
        return len(self._data) if self._keep is None else len(self._keep)

    def _resolve_profile(self, row: Dict[str, Any]) -> Tuple[float, int]:
        cfg = self.config
        raw_mode = row.get(cfg.fps_mode_column)
        mode = str(raw_mode).strip() if raw_mode else cfg.default_fps_mode
        if mode not in VIDEO_FPS_PROFILES:
            raise ValueError(
                f"Unknown fps_mode {mode!r}; expected one of {tuple(VIDEO_FPS_PROFILES)}"
            )
        prof = VIDEO_FPS_PROFILES[mode]
        fps = float(cfg.fps_override if cfg.fps_override is not None else prof["fps"])
        max_frames = int(
            cfg.max_frames_override if cfg.max_frames_override is not None else prof["max_frames"]
        )
        return fps, max_frames

    def _parse_branch_meta(self, branch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        raw_meta = branch.get("meta_json")
        if not raw_meta:
            return None
        if isinstance(raw_meta, dict):
            return raw_meta
        return json.loads(raw_meta)

    def _parse_float_seq(self, val: Any, *, strict: bool = False) -> List[float]:
        if val is None:
            return []
        if isinstance(val, str):
            if not val.strip():
                return []
            try:
                val = json.loads(val)
            except json.JSONDecodeError as exc:
                if strict:
                    raise OLMoConfigurationError(
                        f"Invalid JSON in teacher timestamp field: {val!r}"
                    ) from exc
                raise
        if isinstance(val, np.ndarray):
            seq: Sequence[Any] = val.reshape(-1).tolist()
        elif isinstance(val, (list, tuple)):
            seq = val
        else:
            if strict:
                raise OLMoConfigurationError(
                    f"Teacher timestamp field must be a sequence of floats, got {type(val).__name__}"
                )
            return []
        out: List[float] = []
        for idx, x in enumerate(seq):
            if isinstance(x, bool):
                if strict:
                    raise OLMoConfigurationError(
                        f"Boolean value at teacher timestamp index {idx}: {x!r}"
                    )
                raise ValueError(f"Boolean timestamp at index {idx}: {x!r}")
            try:
                fv = float(x)
            except (TypeError, ValueError) as exc:
                if strict:
                    raise OLMoConfigurationError(
                        f"Non-numeric teacher timestamp at index {idx}: {x!r}"
                    ) from exc
                raise
            if strict and not math.isfinite(fv):
                raise OLMoConfigurationError(f"Non-finite teacher timestamp at index {idx}: {x!r}")
            out.append(fv)
        return out

    def _collect_required_times(
        self, row: Dict[str, Any], raw_branches: Sequence[Dict[str, Any]]
    ) -> Tuple[List[float], bool]:
        """Collect clip-relative required frame timestamps from row metadata and branches.

        Returns ``(timestamps, has_teacher_grid)`` where ``has_teacher_grid`` is ``True`` when
        explicit ``required_times`` / ``teacher_frame_times`` were supplied.
        """
        cfg = self.config
        strict = bool(cfg.preserve_required_times_exact)
        teacher_grids: List[Tuple[str, List[float]]] = []

        seen_row_cols: List[str] = []
        for col in (cfg.required_times_column, "teacher_frame_times"):
            if not col or col in seen_row_cols:
                continue
            seen_row_cols.append(col)
            if row.get(col) is not None:
                parsed = self._parse_float_seq(row.get(col), strict=strict)
                if parsed:
                    teacher_grids.append((f"row.{col}", parsed))

        for bi, b in enumerate(raw_branches):
            meta = self._parse_branch_meta(b)
            if not meta:
                continue
            for key in ("required_times", "teacher_frame_times"):
                if meta.get(key) is not None:
                    parsed = self._parse_float_seq(meta.get(key), strict=strict)
                    if parsed:
                        teacher_grids.append((f"branch[{bi}].{key}", parsed))

        if teacher_grids:
            if strict:
                ref_src, ref_grid = teacher_grids[0]
                for other_src, other_grid in teacher_grids[1:]:
                    if len(other_grid) != len(ref_grid) or any(
                        abs(a - b) > 1e-4 for a, b in zip(ref_grid, other_grid)
                    ):
                        raise OLMoConfigurationError(
                            f"Conflicting teacher timestamp grids between {ref_src} "
                            f"(len={len(ref_grid)}, first={ref_grid[:3]}) and {other_src} "
                            f"(len={len(other_grid)}, first={other_grid[:3]})"
                        )
                return list(ref_grid), True
            req: List[float] = []
            for _, g in teacher_grids:
                req.extend(g)
            return req, True

        req = []
        has_teacher_grid = False

        for b in raw_branches:
            meta = self._parse_branch_meta(b)
            if not meta:
                continue
            kind = meta.get("kind")
            if kind in ("video_points", "video_tracks"):
                for ev in meta.get("events") or ():
                    req.append(float(ev["t"]))
            elif kind == "sav_rcap":
                ws = float(meta.get("window_start", 0.0))
                we = float(meta.get("window_end", 1e9))
                mboxes = meta.get("masklet_boxes") or ()
                # Require the earliest non-empty masklet frame inside the caption window.
                in_win = [
                    float(mb["t"]) for mb in mboxes if ws - 0.15 <= float(mb["t"]) <= we + 0.15
                ]
                if in_win:
                    req.append(min(in_win))
                elif mboxes:
                    req.append(float(mboxes[0]["t"]))
            elif kind in ("temporal_steps", "event_localization", "state_changes"):
                for tkey in ("start_sec", "end_sec", "t_before", "t_after"):
                    if meta.get(tkey) is not None:
                        req.append(float(meta[tkey]))
                for st in meta.get("intervals") or ():
                    if isinstance(st, dict):
                        for tkey in ("start_sec", "end_sec", "t_before", "t_after"):
                            if st.get(tkey) is not None:
                                req.append(float(st[tkey]))
        return req, has_teacher_grid

    def _budget_max_frames(self, max_frames: int, raw_branches: Sequence[Dict[str, Any]]) -> int:
        cfg = self.config
        # Overview-only frame: 198 image tokens + ~8 timestamp tokens = ~206 tokens/frame.
        # 1 high-res tile + overview: 410 image tokens + ~8 timestamp tokens = ~418 tokens/frame.
        tokens_per_frame = 208 if cfg.frame_max_crops == 0 else 420
        # Estimate text token budget so frames + text fit inside max_sequence_length.
        text_chars = sum(
            len(str(b.get("prompt") or "")) + len(str(b.get("text") or "")) for b in raw_branches
        )
        # Account for structured point events when text is rendered at load time.
        for b in raw_branches:
            meta = self._parse_branch_meta(b)
            if meta and meta.get("kind") in ("video_points", "video_tracks"):
                text_chars += 60 * len(meta.get("events") or ())
        est_text_tokens = max(512, min(cfg.max_sequence_length // 2, int(text_chars / 3.0) + 256))
        avail_for_video = max(tokens_per_frame * 2, cfg.max_sequence_length - est_text_tokens)
        return max(2, min(max_frames, avail_for_video // tokens_per_frame))

    def _load_frames(
        self, row: Dict[str, Any], raw_branches: Sequence[Dict[str, Any]]
    ) -> Tuple[List[Image.Image], List[float]]:
        cfg = self.config
        fps, max_frames = self._resolve_profile(row)
        eff_max_frames = self._budget_max_frames(max_frames, raw_branches)
        req_times, has_teacher_grid = self._collect_required_times(row, raw_branches)
        vpath = str(row.get(cfg.video_path_column) or "").strip()
        if not vpath:
            if cfg.preserve_required_times_exact:
                raise OLMoConfigurationError("row has empty video_path in exact mode")
            raise ValueError("row has empty video_path")
        raw_start = row.get(cfg.start_sec_column)
        raw_end = row.get(cfg.end_sec_column)
        try:
            if isinstance(raw_start, bool) or isinstance(raw_end, bool):
                raise ValueError(f"boolean bounds: start={raw_start!r}, end={raw_end!r}")
            start_sec = 0.0 if raw_start is None else float(raw_start)
            end_sec = 0.0 if raw_end is None else float(raw_end)
        except (TypeError, ValueError) as exc:
            if cfg.preserve_required_times_exact:
                raise OLMoConfigurationError(
                    f"Video {vpath} has invalid start_sec/end_sec metadata: {exc}"
                ) from exc
            raise
        if cfg.preserve_required_times_exact:
            if not math.isfinite(start_sec) or not math.isfinite(end_sec):
                raise OLMoConfigurationError(
                    f"Video {vpath} has non-finite bounds: start_sec={start_sec!r}, end_sec={end_sec!r}"
                )
            if start_sec < 0.0 or end_sec < 0.0:
                raise OLMoConfigurationError(
                    f"Video {vpath} has negative bounds: start_sec={start_sec}, end_sec={end_sec}"
                )
            if end_sec > 0.0 and end_sec <= start_sec:
                raise OLMoConfigurationError(
                    f"Video {vpath} has invalid bounds end_sec={end_sec} <= start_sec={start_sec}"
                )
            if not has_teacher_grid or len(req_times) < 2:
                raise OLMoConfigurationError(
                    f"preserve_required_times_exact=True requires a valid teacher frame grid "
                    f"(>= 2 timestamps in {cfg.required_times_column!r}/'teacher_frame_times'), "
                    f"but video {vpath} supplied {len(req_times)} timestamps."
                )
            for ti_idx, rt in enumerate(req_times):
                if not math.isfinite(rt) or rt < -1e-3:
                    raise OLMoConfigurationError(
                        f"Video {vpath} has invalid teacher timestamp {rt!r} at index {ti_idx}"
                    )
                if ti_idx > 0 and rt <= req_times[ti_idx - 1] + 1e-6:
                    raise OLMoConfigurationError(
                        f"Video {vpath} has duplicate or unordered teacher timestamps: "
                        f"{req_times[ti_idx - 1]:.4f}s -> {rt:.4f}s"
                    )
            if end_sec > start_sec and max(req_times) > (end_sec - start_sec) + 0.05:
                raise OLMoConfigurationError(
                    f"Video {vpath} teacher timestamp {max(req_times):.3f}s exceeds actual clip span "
                    f"{end_sec - start_sec:.3f}s ([{start_sec:.2f}s, {end_sec:.2f}s])."
                )
        if req_times:
            exact_req = cfg.preserve_required_times_exact and has_teacher_grid
            # Count unique required timestamps that must survive decoding.
            n_req_unique = len({round(float(x), 6) for x in req_times})
            if exact_req:
                if n_req_unique < len(req_times):
                    raise OLMoConfigurationError(
                        f"Video {vpath} has duplicate teacher timestamps "
                        f"({n_req_unique}/{len(req_times)} unique)."
                    )
                if n_req_unique > max_frames:
                    raise OLMoConfigurationError(
                        f"Video {vpath} requires {n_req_unique} exact teacher frames, exceeding "
                        f"profile max_frames={max_frames} (row fps_mode={row.get(cfg.fps_mode_column)!r}, "
                        f"default_fps_mode={cfg.default_fps_mode!r}, max_frames_override={cfg.max_frames_override!r}). "
                        f"Set row fps_mode='long_horizon' or max_frames_override >= {n_req_unique}."
                    )
                if n_req_unique > eff_max_frames:
                    raise OLMoConfigurationError(
                        f"Video {vpath} requires {n_req_unique} exact teacher frames, exceeding "
                        f"sequence-budgeted eff_max_frames={eff_max_frames} at "
                        f"max_sequence_length={cfg.max_sequence_length}. "
                        f"Increase max_sequence_length >= 16384 for long-horizon teacher frame parity."
                    )
                # In exact mode, NEVER fall back past TypeError or missing media (which could drop
                # the teacher grid or silently substitute another training example via row skipping)!
                exact_tol = float(cfg.exact_time_tol_sec)
                dec_kwargs: Dict[str, Any] = {
                    "required_times": req_times,
                    "exact_required_times": True,
                }
                try:
                    sig_params = inspect.signature(self._frame_decoder).parameters
                    if "exact_time_tol_sec" in sig_params or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                    ):
                        dec_kwargs["exact_time_tol_sec"] = exact_tol
                except (TypeError, ValueError):
                    pass
                try:
                    frames, ts = self._frame_decoder(
                        vpath,
                        start_sec,
                        end_sec,
                        fps,
                        eff_max_frames,
                        cfg.frame_max_side,
                        **dec_kwargs,
                    )
                except OLMoConfigurationError:
                    raise
                except Exception as exc:
                    raise OLMoConfigurationError(
                        f"Exact teacher-frame parity decoding failed for {vpath}: {exc}"
                    ) from exc
                if len(frames) != len(req_times) or len(ts) != len(req_times):
                    raise OLMoConfigurationError(
                        f"Video {vpath} decoded {len(frames)}/{len(req_times)} exact teacher frames"
                    )
                for ti_idx in range(1, len(ts)):
                    if float(ts[ti_idx]) <= float(ts[ti_idx - 1]) + 1e-6:
                        raise OLMoConfigurationError(
                            f"Video {vpath} exact decoding returned duplicate or non-increasing "
                            f"PTS: {ts[ti_idx - 1]:.4f}s -> {ts[ti_idx]:.4f}s"
                        )
                for ti_idx, (got_t, req_t) in enumerate(zip(ts, req_times)):
                    if (
                        not math.isfinite(float(got_t))
                        or float(got_t) < -exact_tol
                        or abs(float(got_t) - float(req_t)) > exact_tol
                    ):
                        raise OLMoConfigurationError(
                            f"Video {vpath} exact timestamp drift exceeded tolerance at frame {ti_idx}: "
                            f"requested {req_t:.3f}s, decoded {got_t:.3f}s (|dt|={abs(float(got_t) - float(req_t)):.3f}s > tol={exact_tol:.3f}s)"
                        )
                return frames, ts
            if has_teacher_grid and n_req_unique > eff_max_frames and self._warned < 5:
                self._warned += 1
                log.warning(
                    "Video %s requires %d teacher frames but max_sequence_length=%d budgets only %d "
                    "frames (increase max_sequence_length >= 16384 for 48-frame long-horizon parity).",
                    vpath,
                    n_req_unique,
                    cfg.max_sequence_length,
                    eff_max_frames,
                )
            try:
                frames, ts = self._frame_decoder(
                    vpath,
                    start_sec,
                    end_sec,
                    fps,
                    eff_max_frames,
                    cfg.frame_max_side,
                    required_times=req_times,
                    exact_required_times=False,
                )
            except TypeError:
                try:
                    frames, ts = self._frame_decoder(
                        vpath,
                        start_sec,
                        end_sec,
                        fps,
                        eff_max_frames,
                        cfg.frame_max_side,
                        required_times=req_times,
                    )
                except TypeError:
                    # Backward compatibility for simple mock decoders in non-exact tests.
                    frames, ts = self._frame_decoder(
                        vpath, start_sec, end_sec, fps, eff_max_frames, cfg.frame_max_side
                    )
            return frames, ts
        return self._frame_decoder(
            vpath, start_sec, end_sec, fps, eff_max_frames, cfg.frame_max_side
        )

    def _extract_turns(
        self, raw_branches: Sequence[Dict[str, Any]], shown_ts: Sequence[float]
    ) -> List[Tuple[str, str]]:
        cfg = self.config
        ts_arr = np.asarray(shown_ts, dtype=np.float64)
        turns: List[Tuple[str, str]] = []
        for b in raw_branches:
            style = str(b.get("style") or cfg.style or "").strip()
            prompt = str(b.get("prompt") or "").strip()
            text = str(b.get("text") or "").strip()
            meta = self._parse_branch_meta(b)

            if meta is not None:
                kind = meta.get("kind")
                if kind in ("video_points", "video_tracks"):
                    label = str(meta.get("label") or "").strip()
                    events = meta.get("events") or []
                    if not events:
                        text = "There are none."
                    else:
                        # Match each displayed frame to its CLOSEST event within <= 0.25s
                        # (1-to-1 greedy in ascending |dt| so an exact match ALWAYS beats a nearby offset).
                        cand_pairs: List[Tuple[float, int, int]] = []
                        if len(ts_arr) > 0:
                            for ei, ev in enumerate(events):
                                pts = ev.get("points") or []
                                if not pts:
                                    continue
                                t_ev = float(ev["t"])
                                diffs = np.abs(ts_arr - t_ev)
                                for fi in range(len(ts_arr)):
                                    dt = float(diffs[fi])
                                    if dt <= 0.25:
                                        cand_pairs.append((dt, ei, fi))
                        cand_pairs.sort(key=lambda x: (x[0], x[2], x[1]))
                        matched_fi: Dict[int, int] = {}
                        used_ei: set[int] = set()
                        for _dt, ei, fi in cand_pairs:
                            if fi in matched_fi or ei in used_ei:
                                continue
                            matched_fi[fi] = ei
                            used_ei.add(ei)
                        lines: List[str] = []
                        for fi in sorted(matched_fi.keys()):
                            ev = events[matched_fi[fi]]
                            pts = ev.get("points") or []
                            if kind == "video_tracks":
                                tids = ev.get("track_ids") or list(range(1, len(pts) + 1))
                                tag = format_video_track_tag(
                                    fi + 1,
                                    list(zip(tids, pts)),
                                    label,
                                    coord_format=cfg.coord_format,
                                )
                            else:
                                tag = format_multi_image_points_tag(
                                    [(fi + 1, pts)], label, coord_format=cfg.coord_format
                                )
                            lines.append(f"{format_timestamp_label(float(ts_arr[fi]))} {tag}")
                        if not lines:
                            continue
                        text = "\n".join(lines)
                elif kind == "sav_rcap":
                    ws = float(meta.get("window_start", 0.0))
                    we = float(meta.get("window_end", 0.0))
                    subj = str(meta.get("subject") or "the subject").strip()
                    mboxes = meta.get("masklet_boxes") or []
                    if not mboxes or len(ts_arr) == 0:
                        continue
                    mb_ts = np.asarray([float(mb["t"]) for mb in mboxes], dtype=np.float64)
                    # Find the FIRST shown frame inside the caption window with a non-empty masklet box.
                    chosen_fi: Optional[int] = None
                    chosen_box: Optional[Sequence[float]] = None
                    for fi, t_show in enumerate(shown_ts):
                        if not (ws - 0.15 <= t_show <= we + 0.15):
                            continue
                        mi = int(np.argmin(np.abs(mb_ts - t_show)))
                        if abs(float(mb_ts[mi]) - t_show) <= 0.35:
                            chosen_fi = fi
                            chosen_box = mboxes[mi]["box"]
                            break
                    if chosen_fi is None or chosen_box is None:
                        continue
                    box_str = format_box_inline(chosen_box, coord_format=cfg.coord_format)
                    t_cue = format_timestamp_label(float(shown_ts[chosen_fi]))
                    prompt = (
                        f"Describe what happens to {subj} at {box_str} in frame {t_cue} "
                        f"during {format_timestamp_label(ws)}-{format_timestamp_label(we)}."
                    )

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
        raw_branches = list(row.get(cfg.branches_column) or [])
        if not raw_branches:
            raise ValueError("empty video branches")
        frames, timestamps = self._load_frames(row, raw_branches)
        turns = self._extract_turns(raw_branches, timestamps)
        if cfg.annotation_sampling == "one" and len(turns) > 1:
            k = select_annotation(cfg.seed, index, self.resolve_epoch(epoch), len(turns))
            turns = [turns[k]]
        labels = [format_timestamp_label(t) for t in timestamps]
        seq = encode_sft_example(
            self.tokenizer,
            frames,
            turns,
            max_crops=cfg.frame_max_crops,
            max_images=len(frames),
            image_labels=labels,
            per_image_max_crops=[cfg.frame_max_crops] * len(frames),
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
        if self.config.preserve_required_times_exact:
            # Exact-parity regenerated video datasets NEVER silently substitute another example!
            try:
                return self._build(index)
            except OLMoConfigurationError:
                raise
            except Exception as exc:
                raise OLMoConfigurationError(
                    f"Exact-mode video row {index} failed without substitution: {exc}"
                ) from exc
        return get_example_with_skip(self, index, len(self))
