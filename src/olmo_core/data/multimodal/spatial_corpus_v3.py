"""Molmo3's Spatial Corpus V3 (``spatial_corpus_v3``) for Olmo 3.5 multimodal SFT.

Ports mm_olmo's ``SpatialCorpusV3Config`` (``olmo/data/spatial_corpus_v3.py``) as the Molmo3
release stage 2 trains it (``_spatial_v3`` in ``launch_scripts/train_molmo3_stage2.py``, the
members of ``scripts/spatial/corpus_v3.yaml``, mm_olmo main ``56751718``). The corpus is one
parquet schema for every component: each row is a visual context (1 image, up to 32 images, or
up to 32 video frames) with several question-answer pairs about it. Frames are byte ranges in
uncompressed per-scene TARs (``scene_v1/<dataset>/<scene>.tar`` for ``core``,
``corpus_v3/spar/media/*.tar`` for SPAR) or encoded images embedded in the parquet (maptrace and
MSMU).

The seven release members and their passes (:data:`SPATIAL_V3_MEMBERS`, :data:`RELEASE_PASSES`)
are one source here: index ``i`` of the dataset falls in one member's block of
``round(rows * passes)`` indices, so the members keep the release's row ratios inside the
source while the v4 mixture sets the source's share of the tokens.

Differences from the release, all deliberate:

* **At most** :attr:`~SpatialCorpusV3DatasetConfig.max_images` **(8) images per example**, as
  images, not video. A row with more frames keeps 8: first every frame a kept question names
  ("frame 3", "image 12", "images 4 and 9"), and every frame carrying a drawn marker (when more
  than 8 do, as in about 3,000 navigation rows of 16 unordered views, a subset on which every
  marker id is still drawn, :func:`marker_cover`), then the rest spread uniformly over the
  remaining frames, all in their original order. Questions are
  taken in a random order (per row and epoch) while the frames they name still fit; the others
  are dropped for that epoch. Frame numbers in the kept questions, answers and options are
  renumbered to the new image positions (:func:`select_frames`, :func:`renumber_frame_refs`).
  Questions whose evidence is spread over the dropped frames (counting over a 32-frame walk)
  can lose some of it; the release saw all 32.
* **One crop per image for multi-image rows** (:attr:`multi_image_max_crops`), as the release's
  ``multiview_resize`` resizes each view to a single crop; single images keep
  :attr:`max_crops` (8) as the release keeps its normal crops for them. The OLMo-core image
  processor always adds the global view, so a "one crop" image is the global view plus one tile.
* **Image answers with points use Molmo2 text points** (:attr:`text_points`). Two answer forms
  hold image coordinates: SPAR's observer position (``camera_motion_infer``, about 1.5% of SPAR
  QAs: ``"(800,624),1.1"`` on a 0-1000 grid, a point in the first image plus a depth) and
  MSMU's "What is the coordinate of X?" (3.9% of MSMU QAs: ``"(0.35,0.47)"`` on a 0-1 grid).
  Both become ``<points coords="1 1 800 624">observer</points>`` with the surrounding text kept,
  and the SPAR question loses its text example of the answer format, as Molmo3's V2.5 loader
  did (``coords_as_points``). SPAR's ``position_matching`` boxes (``<box>[x1, y1, x2, y2]</box>``,
  about 3.6% of SPAR QAs) are boxes, not points, and stay text; a ``<box>A</box>`` letter answer
  is unwrapped to ``A`` (V2.5). Coordinates in questions stay text, as in the release.
* **Prompts are natural language, without Molmo3's style tags.** Multiple-choice questions use
  the OLMo-core multiple-choice templates (``a_okvqa_mc`` for one image, ``mantis_instruct_mc``
  for several, the order of the options as stored); the rest are ``user_qa`` turns with the
  stored question (maptrace and SPAR questions already spell out their options and answer
  format).
* **Loss weight.** The release weights the corpus ``MessageWeight(2.5, root_subsegments=True,
  root_length=True)``; under ``olmo35`` every response token weighs 1 times
  :attr:`message_weight` (``None`` here: the v4 mixture sets the source's share).

The MSMU-test ScanNet++ scene exclusion of the release (:data:`MSMU_SCANNETPP_SCENES`, applied to
the core members: 8,014 main rows and 130 navigation_realscan rows) is kept.
"""

from __future__ import annotations

import json
import logging
import os
import re
from bisect import bisect_right
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from io import BytesIO
from math import gcd
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from olmo_core.config import Config
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from .grounding import format_points_tag
from .message_sequence import encode_sft_example
from .sft_common import EpochSeededExamples, SftMessageFormat, truncate_for_format
from .sft_formatter import SftFormatter

__all__ = [
    "SPATIAL_CORPUS_V3_DATA",
    "SPATIAL_V3_MEMBERS",
    "RELEASE_PASSES",
    "RELEASE_LOSS_WEIGHT",
    "MSMU_SCANNETPP_SCENES",
    "SpatialCorpusV3DatasetConfig",
    "SpatialCorpusV3Dataset",
    "select_frames",
    "marker_cover",
    "frame_refs",
    "renumber_frame_refs",
    "spar_answer_points",
    "msmu_answer_points",
    "render_spar_markers",
    "draw_point_markers",
]

log = logging.getLogger(__name__)

#: The directory holding ``corpus_v3/`` and ``scene_v1/`` (yeonseokj's deployment, which the
#: release reads). Point :attr:`SpatialCorpusV3DatasetConfig.data_root` at a copy laid out the
#: same way (``<copy>/corpus_v3``, ``<copy>/scene_v1``), e.g.
#: ``/weka/oe-training-default/jasonr/mmsft-v4-data/spatial_corpus_v3``.
SPATIAL_CORPUS_V3_DATA = "/weka/oe-training-default/yeonseokj/spatial"

#: Release members: name -> (component, manifest shard groups, where TAR frames live).
SPATIAL_V3_MEMBERS: Dict[str, Tuple[str, Tuple[str, ...], str]] = {
    "core_main": ("core", ("main",), "scene"),
    "core_navigation": ("core", ("navigation",), "scene"),
    "core_navigation_hm3d": ("core", ("navigation_hm3d",), "scene"),
    "core_navigation_realscan": ("core", ("navigation_realscan",), "scene"),
    "core_maptrace": ("core", ("maptrace",), "scene"),
    "spar": ("spar", (), "component"),
    "msmu": ("msmu", (), "component"),
}

#: Release passes per member (``SPATIAL_V3_PASSES``); members not named take 1.0.
RELEASE_PASSES: Dict[str, float] = {
    "core_main": 1.0,
    "core_navigation": 1.0,
    "core_navigation_hm3d": 1.0,
    "core_navigation_realscan": 1.0,
    "core_maptrace": 3.0,
    "spar": 1.5,
    "msmu": 2.0,
}

#: The release's message weight for the corpus (root-weighted, ``SPATIAL_V3_WEIGHT``). Not
#: applied by default: the v4 mixture sets the source's share.
RELEASE_LOSS_WEIGHT = 2.5

#: ScanNet++ scenes of MSMU's test images, kept out of the core members (``MSMU_SCANNETPP_SCENES``,
#: train_molmo3_stage2.py).
MSMU_SCANNETPP_SCENES: Tuple[str, ...] = (
    "05d3c8c6f0",
    "1204e08f17",
    "1366d5ae89",
    "1831b3823a",
    "1841a0b525",
    "25927bb04c",
    "30966f4c6e",
    "40b56bf310",
    "4318f8bb3c",
    "5ea3e738c3",
    "6855e1ac32",
    "7079b59642",
    "8890d0a267",
    "9460c8889d",
    "9859de300f",
)

CAPABILITIES = frozenset(
    {
        "comparative_measurement",
        "numerical_measurement",
        "counting_existence",
        "spatial_relations_localization",
        "orientation_alignment",
        "perspective_view_transformation",
        "symbolic_abstract_reasoning",
        "temporal_ordering",
        "motion_reasoning",
        "navigation_path_planning",
    }
)
TIMINGS = frozenset({None, "native", "playback", "nominal_sensor_rate"})
EXTRA_KEYS = frozenset({"visual_references", "markers", "acceptable_answers", "style"})
INPUT_KINDS = frozenset({"single", "multi", "video"})
#: The release's frame limits per input kind (``max_images=32, max_frames=32``).
RELEASE_MAX_FRAMES = 32
#: mm_olmo ``spatial_protocol.DIRECT_INSTRUCTION`` (the ``spatial_mc`` style's letter protocol).
DIRECT_INSTRUCTION = "Answer with the option's letter from the given choices directly."

# ---------------------------------------------------------------------------
# Frame references and subsampling
# ---------------------------------------------------------------------------

_REF_WORD = r"(?:frame|image|view|picture|photo)s?"
_NOT_UNIT = r"(?!\d|\.\d|\s*(?:m\b|cm\b|mm\b|meters?\b|metres?\b|°|%|degrees?\b|seconds?\b|s\b))"
#: A reference span: "frame 3", "Image 12", "images 4 and 9", "frames 2, 5, and 7",
#: "image 3 or image 5". Numbers followed by a unit are never part of a list ("frame 3 and 2 m").
_REF_SPAN_RE = re.compile(
    rf"\b{_REF_WORD}\s*#?\s*\d+{_NOT_UNIT}"
    rf"(?:\s*(?:,\s*and|,\s*or|,|and|or|&)\s*(?:{_REF_WORD}\s*#?\s*)?\d+{_NOT_UNIT})*",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"\d+")


def frame_refs(text: Optional[str]) -> Set[int]:
    """The 1-based frame numbers ``text`` names ("frame 3", "images 4 and 9", ...).

    :param text: A question, answer or option (``None`` is empty).
    """
    if not text:
        return set()
    refs: Set[int] = set()
    for span in _REF_SPAN_RE.finditer(text):
        refs.update(int(n) for n in _NUMBER_RE.findall(span.group(0)))
    return refs


def renumber_frame_refs(text: Optional[str], mapping: Dict[int, int]) -> Optional[str]:
    """Rewrite the 1-based frame numbers ``text`` names through ``mapping``.

    :param text: A question, answer or option.
    :param mapping: Old 1-based frame number -> new 1-based image number.

    :raises KeyError: If ``text`` names a frame ``mapping`` does not hold.
    """
    if not text:
        return text

    def span(m: "re.Match[str]") -> str:
        return _NUMBER_RE.sub(lambda n: str(mapping[int(n.group(0))]), m.group(0))

    return _REF_SPAN_RE.sub(span, text)


def select_frames(
    n_frames: int,
    qa_refs: Sequence[Set[int]],
    required: Set[int],
    max_images: int,
    rng: np.random.RandomState,
) -> Tuple[List[int], List[int]]:
    """Which frames and questions a row keeps under ``max_images``.

    With ``n_frames <= max_images`` every frame and question is kept. Otherwise the questions are
    visited in a random order and kept while the union of the frames they name (plus
    ``required``) still fits; the remaining slots go to the other frames spread uniformly over
    them (first and last included), and frames keep their order.

    :param n_frames: Frames in the row.
    :param qa_refs: Per question, the 0-based frames it names.
    :param required: 0-based frames that must be kept (frames with drawn markers).
    :param max_images: The image budget.
    :param rng: The row's random stream.

    :returns: ``(kept 0-based frames in order, kept question indices in order)``.

    :raises ValueError: If ``required`` alone exceeds the budget, or no question fits.
    """
    if n_frames <= max_images:
        return list(range(n_frames)), list(range(len(qa_refs)))
    if len(required) > max_images:
        raise ValueError(f"{len(required)} marked frames exceed max_images={max_images}")
    chosen = set(required)
    kept_qas = []
    for q in rng.permutation(len(qa_refs)):
        refs = qa_refs[int(q)]
        if any(not 0 <= r < n_frames for r in refs):
            continue  # names a frame the row does not have: cannot be renumbered
        if len(chosen | refs) <= max_images:
            chosen |= refs
            kept_qas.append(int(q))
    if not kept_qas:
        raise ValueError("No question's frames fit max_images")
    free = max_images - len(chosen)
    candidates = [i for i in range(n_frames) if i not in chosen]
    if free > 0:
        picks = np.unique(np.round(np.linspace(0, len(candidates) - 1, free)).astype(int))
        chosen.update(candidates[int(p)] for p in picks)
    return sorted(chosen), sorted(kept_qas)


def marker_cover(frame_markers: Dict[int, Set[Any]], max_images: int) -> Set[int]:
    """The marked frames a row must keep: all of them when they fit ``max_images``, otherwise a
    greedy cover in which every marker id is drawn on at least one kept frame (ties go to the
    earlier frame), so each marked object stays identifiable.

    :param frame_markers: 0-based frame -> marker ids drawn on it.
    :param max_images: The image budget.

    :raises ValueError: If even the cover needs more than ``max_images`` frames.
    """
    if len(frame_markers) <= max_images:
        return set(frame_markers)
    uncovered = set().union(*frame_markers.values())
    cover: Set[int] = set()
    while uncovered:
        best = max(sorted(frame_markers), key=lambda f: len(frame_markers[f] & uncovered))
        cover.add(best)
        uncovered -= frame_markers[best]
    if len(cover) > max_images:
        raise ValueError(f"Covering the markers needs {len(cover)} > {max_images} frames")
    return cover


# ---------------------------------------------------------------------------
# Answers with image coordinates -> Molmo2 text points
# ---------------------------------------------------------------------------

_SPAR_BOXED_LETTER_RE = re.compile(r"^<box>([A-Z])</box>$")
_SPAR_XY_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")
# camera_motion_infer's fill instruction ends in a text example, e.g. ", like this: (200, 500),1.2"
# (mm_olmo spatial_training._SPAR_XY_EXAMPLE_RE).
_SPAR_XY_EXAMPLE_RE = re.compile(r",[^,]*\(\s*\d+\s*,\s*\d+\s*\)\s*,\s*\d+(?:\.\d+)?")
_SPAR_OBSERVER_Q_RE = re.compile(r"observer|image[- ]plane", re.IGNORECASE)
_MSMU_XY_RE = re.compile(r"\(\s*(\d*\.?\d+)\s*,\s*(\d*\.?\d+)\s*\)")
_MSMU_COORD_Q_RE = re.compile(r"coordinates? of\s+(.+?)\s*\??\s*$", re.IGNORECASE)
_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)
#: The label of SPAR's observer-position point.
SPAR_OBSERVER_LABEL = "observer"


def spar_answer_points(question: str, answer: str, has_markers: bool) -> Tuple[str, str, bool]:
    """SPAR answers with image coordinates in Molmo2 text points.

    The observer-position answers (``camera_motion_infer``: no markers, an observer question,
    ``(x, y)`` on SPAR's 0-1000 grid in the first image) become a ``<points>`` tag labelled
    :data:`SPAR_OBSERVER_LABEL`, and the question's text example of the answer format is dropped
    (it would contradict the tag). ``<box>A</box>`` letters are unwrapped; boxes stay text.

    :returns: ``(question, answer, converted)``.
    """
    letter = _SPAR_BOXED_LETTER_RE.match(answer.strip())
    if letter:
        return question, letter.group(1), False
    if has_markers or not _SPAR_OBSERVER_Q_RE.search(question) or not _SPAR_XY_RE.search(answer):
        return question, answer, False

    def tag(m: "re.Match[str]") -> str:
        x, y = float(m.group(1)) / 1000.0, float(m.group(2)) / 1000.0
        return format_points_tag([(x, y)], SPAR_OBSERVER_LABEL)

    return _SPAR_XY_EXAMPLE_RE.sub("", question), _SPAR_XY_RE.sub(tag, answer), True


def msmu_answer_points(question: str, answer: str) -> Tuple[str, bool]:
    """MSMU's "What is the coordinate of X?" answers (0-1 ``(x, y)``) as Molmo2 text points
    labelled with ``X`` (leading article dropped). Other answers are returned unchanged.

    :returns: ``(answer, converted)``.
    """
    q = _MSMU_COORD_Q_RE.search(question)
    if not q or not _MSMU_XY_RE.search(answer):
        return answer, False
    label = _ARTICLE_RE.sub("", q.group(1).strip()).strip()
    if not label:
        return answer, False
    values = [float(v) for m in _MSMU_XY_RE.finditer(answer) for v in m.groups()]
    if any(not 0.0 <= v <= 1.0 for v in values):
        return answer, False

    def tag(m: "re.Match[str]") -> str:
        return format_points_tag([(float(m.group(1)), float(m.group(2)))], label)

    return _MSMU_XY_RE.sub(tag, answer), True


# ---------------------------------------------------------------------------
# Markers drawn into the visual context
# ---------------------------------------------------------------------------


def draw_point_markers(image, references: Sequence[Dict[str, Any]]):
    """Core ``visual_references``: numbered red dots at normalized points (mm_olmo
    ``spatial_corpus.draw_markers``)."""
    from PIL import ImageDraw, ImageFont

    image = image.copy()
    draw = ImageDraw.Draw(image)
    width, height = image.size
    radius = max(4, round(min(width, height) * 0.009))
    font = ImageFont.load_default(size=max(14, radius * 3))
    for reference in references:
        if reference["kind"] != "point":
            raise ValueError(f"Unsupported visual reference: {reference['kind']}")
        x, y = np.asarray(reference["xy"], dtype=np.float64) * [width, height]
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill="#f1254b",
            outline="white",
            width=2,
        )
        text = str(reference["marker_id"])
        bounds = draw.textbbox((0, 0), text, font=font, stroke_width=2)
        tx = min(max(x + radius + 3, 2), width - (bounds[2] - bounds[0]) - 3)
        ty = min(max(y - radius, 2), height - (bounds[3] - bounds[1]) - 3)
        draw.text((tx, ty), text, font=font, fill="white", stroke_width=2, stroke_fill="#740920")
    return image


# SPAR's marker placement (mm_olmo ``spatial_spar_markers``, after LogosRoboticsGroup/SPAR
# ``datasets/draw_marker.py`` at 54465ac9). Image-index order differs between tasks.
_SPAR_SINGLE = {
    "obj_spatial_relation_oo": ("bbox", "red blue"),
    "depth_prediction_oc": ("point", "red blue"),
    "depth_prediction_oo": ("point", "red blue green"),
    "distance_prediction_oc": ("point", "red"),
    "distance_prediction_oo": ("point", "red blue"),
    "distance_infer_center_oo": ("point", "red blue green"),
    "spatial_volume_infer": ("bbox", "red"),
    "spatial_imagination_oc": ("bbox", "red blue green"),
    "spatial_imagination_oo": ("bbox", "red blue green yellow"),
}
_SPAR_MULTI = {
    "depth_prediction_oc_mv": ("point", "red blue"),
    "depth_prediction_oo_mv": ("point", "red blue green"),
    "distance_prediction_oc_mv": ("point", "red"),
    "distance_prediction_oo_mv": ("point", "red blue"),
    "distance_prediction_oo_video": ("point", "red blue"),
    "distance_infer_center_oo_mv": ("point", "red green blue"),
    "spatial_imagination_oc_mv": ("bbox", "green blue red"),
    "spatial_imagination_oo_mv": ("bbox", "green blue red yellow"),
    "obj_frame_locate": ("bbox", "red"),
}
_SPAR_NO_MARKERS = frozenset(
    {
        "distance_infer_center_oc",
        "distance_infer_center_oc_mv",
        "view_change_infer",
        "camera_motion_infer",
        "appearance_order",
        "room_size",
        "obj_count",
        "nav",
        "spatial_imagination_oc_video_hard",
        "spatial_imagination_oo_video_hard",
    }
)


def render_spar_markers(images: List[Any], row: Dict[str, Any]) -> List[Any]:
    """Draw SPAR's task markers (boxes and dots, 0-1000 coordinates) into the images.

    A port of mm_olmo ``render_markers`` for the PIL-drawn tasks. The OpenCV-labelled video tasks
    (``spatial_imagination_map_mv``, ``*_video``) are not in Corpus V3's SPAR component and raise.

    :raises ValueError: On an unknown or unsupported task, or inconsistent marker data.
    """
    from PIL import ImageDraw

    task = row["qa_type"]
    if task in _SPAR_NO_MARKERS:
        return images
    images = [im.copy() for im in images]
    fourth = "black" if row.get("black_bbox") and not row.get("yellow_bbox") else "yellow"

    def image_at(index):
        if not isinstance(index, int) or not 0 <= index < len(images):
            raise ValueError("SPAR marker references an invalid image index")
        return images[index]

    def coords(index, values, kind):
        im = image_at(index)
        v = np.asarray(values, dtype=float)
        scale = [im.width, im.height] * (2 if kind == "bbox" else 1)
        if v.shape != (len(scale),) or not np.isfinite(v).all():
            raise ValueError("Invalid normalized SPAR marker coordinates")
        return v / 1000 * scale

    def draw(index, kind, color):
        data = row.get(color + "_" + kind)
        if not data:
            raise ValueError(f"Missing SPAR {color} {kind}")
        c = coords(index, data[0], kind)
        canvas = ImageDraw.Draw(image_at(index))
        if kind == "point":
            x, y = map(int, c)
            canvas.ellipse((x - 20, y - 20, x + 20, y + 20), fill=color)
        else:
            canvas.rectangle(
                tuple(map(int, c + [-17.5, -17.5, 17.5, 17.5])), outline=color, width=20
            )

    if task in _SPAR_SINGLE:
        if len(images) != 1:
            raise ValueError("Single-view SPAR task has multiple images")
        kind, colors = _SPAR_SINGLE[task]
        for color in colors.replace("yellow", fourth).split():
            draw(0, kind, color)
    elif task in _SPAR_MULTI:
        kind, colors = _SPAR_MULTI[task]
        color_list = colors.replace("yellow", fourth).split()
        indices = row[kind + "_img_idx"][0]
        if len(indices) != len(color_list):
            raise ValueError("SPAR marker/image-index count mismatch")
        placements = list(zip(indices, color_list))
        if task in {"spatial_imagination_oc_mv", "spatial_imagination_oo_mv"}:
            # The author paints red first, then green/blue/yellow; markers can share a frame.
            order = [2, 0, 1] + ([3] if len(placements) == 4 else [])
            placements = [placements[i] for i in order]
        for index, color in placements:
            draw(index, kind, color)
    elif task == "position_matching":
        draw(0, "bbox", "red")
    elif task in ("obj_spatial_relation_oc_mv", "obj_spatial_relation_oo_mv"):
        colors_present = [c for c in ("red", "blue", "green") if row.get(c + "_bbox")]
        indices = row["bbox_img_idx"][0]
        if task == "obj_spatial_relation_oc_mv":
            indices = [indices[0]] * len(colors_present)
        if not colors_present or len(indices) != len(colors_present):
            raise ValueError("SPAR relation marker/image-index count mismatch")
        for index, color in zip(indices, colors_present):
            draw(index, "bbox", color)
    else:
        raise ValueError(f"Unsupported SPAR marker task: {task}")
    return images


# ---------------------------------------------------------------------------
# Media
# ---------------------------------------------------------------------------


def _read_tar_frames(root: str, frames: Sequence[Dict[str, Any]], contiguous: bool) -> List[Any]:
    """RGB frames from TAR byte ranges under ``root``, adjacent members read together
    (mm_olmo ``spatial_corpus.read_frames``)."""
    from PIL import Image

    from olmo_core.io import get_bytes_range

    grouped: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    for i, frame in enumerate(frames):
        grouped.setdefault(frame["tar"], []).append((i, frame))
    images: List[Any] = [None] * len(frames)
    for tar, members in grouped.items():
        path = os.path.join(root, tar)
        ordered = sorted(members, key=lambda item: item[1]["offset"])
        runs: List[List[Tuple[int, Dict[str, Any]]]] = []
        for item in ordered:
            prev = runs[-1][-1][1] if runs else None
            if (
                contiguous
                and prev is not None
                and item[1]["offset"] - (prev["offset"] + prev["size"]) <= 2048
            ):
                runs[-1].append(item)
            else:
                runs.append([item])
        for run in runs:
            start = run[0][1]["offset"]
            size = run[-1][1]["offset"] + run[-1][1]["size"] - start
            data = get_bytes_range(path, start, size)
            if len(data) != size:
                raise ValueError(f"Short TAR read: {path} offset={start} size={size}")
            for i, frame in run:
                offset = frame["offset"] - start
                with Image.open(BytesIO(data[offset : offset + frame["size"]])) as image:
                    images[i] = image.convert("RGB")
    return images


def _frame_source(frame: Dict[str, Any]) -> str:
    sources = [k for k in ("tar", "path", "image") if frame.get(k) is not None]
    if len(sources) != 1:
        raise ValueError(f"Frame {frame['frame_id']} needs exactly one of tar/path/image")
    return sources[0]


def _read_images(
    tar_root: str, folder: str, frames: Sequence[Dict[str, Any]], contiguous: bool
) -> List[Any]:
    from PIL import Image

    images: List[Any] = [None] * len(frames)
    tar_ix = []
    for i, frame in enumerate(frames):
        source = _frame_source(frame)
        if source == "tar":
            tar_ix.append(i)
            continue
        media = (
            BytesIO(frame["image"]) if source == "image" else os.path.join(folder, frame["path"])
        )
        with Image.open(media) as image:
            images[i] = image.convert("RGB")
    if tar_ix:
        tar_images = _read_tar_frames(tar_root, [frames[i] for i in tar_ix], contiguous)
        for i, image in zip(tar_ix, tar_images):
            images[i] = image
    return images


# ---------------------------------------------------------------------------
# Config and dataset
# ---------------------------------------------------------------------------


@dataclass
class SpatialCorpusV3DatasetConfig(Config):
    """mm_olmo ``SpatialCorpusV3Config`` x the release's seven members, as one source."""

    data_root: str = SPATIAL_CORPUS_V3_DATA
    """Directory holding ``corpus_v3/`` and ``scene_v1/`` (see :data:`SPATIAL_CORPUS_V3_DATA`)."""

    passes: Dict[str, float] = field(default_factory=lambda: dict(RELEASE_PASSES))
    """Member -> passes: each member contributes ``round(rows * passes)`` indices. Members left out
    are not used. Defaults to the release's (:data:`RELEASE_PASSES`)."""

    exclude_scenes: Tuple[str, ...] = MSMU_SCANNETPP_SCENES
    """Scene ids whose rows are dropped from the core members (a frame in ``.../<scene>.tar``)."""

    max_images: int = 8
    """Images per example; rows with more frames are subsampled (see the module docstring)."""

    max_crops: int = 8
    """Crops for single-image rows."""

    multi_image_max_crops: int = 1
    """Crops per image for multi-image and video rows (the release resizes each view)."""

    text_points: bool = True
    """Render SPAR observer positions and MSMU coordinates in Molmo2 text points."""

    loss_token_weighting: str = "root_subsegments_root_tokens"
    """The release's root weighting (``qwen3`` layout only; ``olmo35`` weighs tokens equally)."""

    message_weight: Optional[float] = None
    """Response-token weight (the release's 2.5 is :data:`RELEASE_LOSS_WEIGHT`)."""

    token_ids: Molmo2TokenIds = field(default_factory=Molmo2TokenIds)
    """Image token IDs of the language model (set by the mixture)."""

    message_format: SftMessageFormat = "olmo35"
    """``olmo35`` (the Olmo 3.5 chat template) or ``qwen3`` (the released Molmo2 layout)."""

    max_sequence_length: Optional[int] = None
    """Tail-truncate the built sequence to this many tokens."""

    seed: int = 0

    def validate(self):
        if not self.passes:
            raise OLMoConfigurationError("passes must name at least one member")
        unknown = sorted(set(self.passes) - set(SPATIAL_V3_MEMBERS))
        if unknown:
            raise OLMoConfigurationError(
                f"Unknown spatial corpus V3 members {unknown}; known: {sorted(SPATIAL_V3_MEMBERS)}"
            )
        if any(not p > 0 for p in self.passes.values()):
            raise OLMoConfigurationError(f"passes must be positive: {self.passes}")
        if not 1 <= self.max_images <= RELEASE_MAX_FRAMES:
            raise OLMoConfigurationError(f"max_images must be in [1, {RELEASE_MAX_FRAMES}]")
        if self.max_crops < 1 or self.multi_image_max_crops < 1:
            raise OLMoConfigurationError("max_crops and multi_image_max_crops must be >= 1")
        if self.message_format == "document":
            raise OLMoConfigurationError("The spatial corpus is a chat source (qwen3 or olmo35)")
        if any(not re.fullmatch(r"[A-Za-z0-9_\-]+", s) for s in self.exclude_scenes):
            raise OLMoConfigurationError(
                f"Invalid scene ids in exclude_scenes: {self.exclude_scenes}"
            )

    @property
    def corpus_root(self) -> str:
        return os.path.join(self.data_root, "corpus_v3")

    @property
    def scene_root(self) -> str:
        return os.path.join(self.data_root, "scene_v1")

    def build(self, tokenizer) -> "SpatialCorpusV3Dataset":
        self.validate()
        return SpatialCorpusV3Dataset(self, tokenizer)


def _select_shards(manifest: Dict[str, Any], groups: Sequence[str]) -> List[Dict[str, Any]]:
    """mm_olmo ``select_shards``: the manifest shards of ``groups`` (all when empty)."""
    shards = manifest["shards"]
    if sum(s["n_rows"] for s in shards) != manifest["n_rows"]:
        raise ValueError("Manifest shard rows do not sum to n_rows")
    if not groups:
        return list(shards)
    if any(not isinstance(s.get("group"), str) for s in shards):
        raise ValueError("Group selection requires a `group` on every manifest shard")
    unknown = set(groups) - {s["group"] for s in shards}
    if unknown:
        raise ValueError(f"Unknown groups: {sorted(unknown)}")
    return [s for s in shards if s["group"] in groups]


def _scene_rows(path: str, scenes: Sequence[str]) -> np.ndarray:
    """Rows of a shard with a frame in a ``scenes`` TAR (``.../<scene>.tar``, ``..._<scene>.tar``),
    mm_olmo ``scene_rows``."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    frames = pq.ParquetFile(path).read(columns=["frames.list.element.tar"])["frames"]
    frames = frames.combine_chunks()
    pattern = f"(^|/|_)({'|'.join(map(re.escape, scenes))})\\.tar$"
    tars = pc.struct_field(frames.flatten(), "tar").cast("string")
    hit = pc.fill_null(pc.match_substring_regex(tars, pattern), False)
    parents = np.asarray(pc.list_parent_indices(frames))
    return np.unique(parents[np.asarray(hit, dtype=bool)])


@dataclass
class _Member:
    name: str
    component: str
    folder: str
    tar_root: str
    groups: List[Tuple[str, int]]  # (shard path, row group)
    starts: List[int]  # first raw row of each row group
    keep: Optional[np.ndarray]  # raw rows kept after the scene exclusion (None: all)
    n_rows: int
    length: int  # indices this member contributes: round(n_rows * passes)
    stride: int  # odd multiplier of the index -> row map, coprime to n_rows


class SpatialCorpusV3Dataset(EpochSeededExamples):
    """Map-style dataset over the selected members' blocks (see the module docstring)."""

    _ROW_GROUP_CACHE = 4

    def __init__(self, config: SpatialCorpusV3DatasetConfig, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self._formatter = SftFormatter(seed=config.seed)
        self._row_groups: "OrderedDict[Tuple[str, int], Any]" = OrderedDict()
        self._members: List[_Member] = []
        self._offsets: List[int] = []
        total = 0
        for name in SPATIAL_V3_MEMBERS:
            if name not in config.passes:
                continue
            member = self._load_member(name, config.passes[name])
            self._members.append(member)
            self._offsets.append(total)
            total += member.length
            log.info(
                "Spatial corpus V3 %s: %d rows x %.2f passes = %d examples",
                name,
                member.n_rows,
                config.passes[name],
                member.length,
            )
        self._len = total

    def _load_member(self, name: str, passes: float) -> _Member:
        import pyarrow.parquet as pq

        cfg = self.config
        component, groups, tar_root = SPATIAL_V3_MEMBERS[name]
        folder = os.path.join(cfg.corpus_root, component)
        with open(os.path.join(folder, "manifest.json")) as f:
            manifest = json.load(f)
        shards = _select_shards(manifest, groups)
        paths = [os.path.join(folder, s["file"]) for s in shards]
        with ThreadPoolExecutor(16) as pool:
            metas = list(pool.map(pq.read_metadata, paths))
        row_groups: List[Tuple[str, int]] = []
        starts: List[int] = []
        offsets: Dict[str, int] = {}
        total = 0
        for shard, path, meta in zip(shards, paths, metas):
            if meta.num_rows != shard["n_rows"]:
                raise OLMoConfigurationError(f"Shard rows do not match the manifest: {path}")
            offsets[path] = total
            for g in range(meta.num_row_groups):
                starts.append(total)
                row_groups.append((path, g))
                total += meta.row_group(g).num_rows
        if not total:
            raise OLMoConfigurationError(f"No rows in spatial corpus V3 member {name}")
        keep = None
        if component == "core" and cfg.exclude_scenes:
            scenes = list(cfg.exclude_scenes)
            with ThreadPoolExecutor(32) as pool:
                hits = list(pool.map(lambda p: offsets[p] + _scene_rows(p, scenes), paths))
            dropped = np.concatenate(hits) if hits else np.zeros(0, dtype=np.int64)
            keep = np.setdiff1d(np.arange(total), dropped)
            log.info("Spatial corpus V3 %s: excluded %d rows of %s", name, len(dropped), scenes)
        n_rows = total if keep is None else len(keep)
        if not n_rows:
            raise OLMoConfigurationError(f"Spatial corpus V3 member {name} has no rows left")
        stride = 2654435761 % n_rows or 1
        while gcd(stride, n_rows) != 1:
            stride += 1
        return _Member(
            name=name,
            component=component,
            folder=folder,
            tar_root=folder if tar_root == "component" else cfg.scene_root,
            groups=row_groups,
            starts=starts,
            keep=keep,
            n_rows=n_rows,
            length=max(1, int(round(n_rows * passes))),
            stride=stride,
        )

    def __len__(self) -> int:
        return self._len

    @property
    def member_lengths(self) -> Dict[str, int]:
        """Indices per member (``round(rows * passes)``)."""
        return {m.name: m.length for m in self._members}

    def locate(self, index: int, epoch: int = 0) -> Tuple[str, int]:
        """The ``(member, row)`` index ``index`` reads in ``epoch``.

        A member's block maps its indices onto rows by an affine bijection per pass whose offset
        rotates with the epoch, so a fractional pass repeats a different subset each epoch.
        """
        if not 0 <= index < self._len:
            raise IndexError(index)
        k = bisect_right(self._offsets, index) - 1
        member = self._members[k]
        j = index - self._offsets[k]
        shift = (self.config.seed * 1_000_003 + epoch * 7_919 + k * 104_729) % member.n_rows
        return member.name, (j * member.stride + shift) % member.n_rows

    def _member(self, name: str) -> _Member:
        return next(m for m in self._members if m.name == name)

    def _read_row(self, member: _Member, row: int) -> Dict[str, Any]:
        import pyarrow.parquet as pq

        raw = int(member.keep[row]) if member.keep is not None else row
        g = bisect_right(member.starts, raw) - 1
        key = member.groups[g]
        table = self._row_groups.get(key)
        if table is None:
            table = pq.ParquetFile(key[0]).read_row_group(key[1])
            self._row_groups[key] = table
            while len(self._row_groups) > self._ROW_GROUP_CACHE:
                self._row_groups.popitem(last=False)
        else:
            self._row_groups.move_to_end(key)
        return table.slice(raw - member.starts[g], 1).to_pylist()[0]

    def format_row(
        self, row: Dict[str, Any], member: _Member, rng: np.random.RandomState
    ) -> Dict[str, Any]:
        """One corpus row as images + formatter messages (the release's ``format_row`` with the
        frame cap, the point answers and the OLMo-core styles)."""
        cfg = self.config
        kind, frames, qas = row["input_kind"], row["frames"], row["qas"]
        limits = dict(single=1, multi=RELEASE_MAX_FRAMES, video=RELEASE_MAX_FRAMES)
        if kind not in limits or not 0 < len(frames) <= limits[kind]:
            raise ValueError(f"Invalid {kind} frame count {len(frames)}")
        if row["frame_count"] != len(frames):
            raise ValueError("Declared frame count does not match the frames")
        if not qas or row["n_qas"] != len(qas):
            raise ValueError("Invalid QA count")
        if row["timing"] not in TIMINGS:
            raise ValueError(f"Unknown timing: {row['timing']}")
        extras = [_parse_extra(q) for q in qas]
        references = [e.get("visual_references", []) for e in extras]
        markers = [e.get("markers") for e in extras]
        if any(r != references[0] for r in references) or any(m != markers[0] for m in markers):
            raise ValueError("QAs with different marker overlays need separate rows")
        refs0, markers0 = references[0], markers[0]
        if refs0 and markers0:
            raise ValueError("A row cannot combine visual_references and SPAR markers")

        frame_ids = [f["frame_id"] for f in frames]
        if {r["frame_id"] for r in refs0} - set(frame_ids):
            raise ValueError("Marker references a frame outside the visual context")
        frame_markers: Dict[int, Set[Any]] = {}
        for r in refs0:
            frame_markers.setdefault(frame_ids.index(r["frame_id"]), set()).add(r["marker_id"])
        marked = marker_cover(frame_markers, cfg.max_images)
        n = len(frames)
        qa_refs: List[Set[int]] = []
        if n > cfg.max_images:
            for qa in qas:
                texts = [qa["question"], qa["answer"], *(qa["choices"] or [])]
                qa_refs.append({r - 1 for t in texts for r in frame_refs(t)})
        else:
            qa_refs = [set() for _ in qas]
        kept_frames, kept_qas = select_frames(n, qa_refs, marked, cfg.max_images, rng)
        mapping = {old + 1: new + 1 for new, old in enumerate(kept_frames)}
        renumber = n > cfg.max_images

        sel = [frames[i] for i in kept_frames]
        images = _read_images(member.tar_root, member.folder, sel, contiguous=kind == "video")
        if refs0:
            images = [
                draw_point_markers(im, [r for r in refs0 if r["frame_id"] == f["frame_id"]])
                for im, f in zip(images, sel)
            ]
        if markers0:
            if renumber:
                raise ValueError("SPAR markers on a subsampled row")
            images = render_spar_markers(images, markers0)

        multi = len(images) > 1
        messages = []
        converted = 0
        for qi in kept_qas:
            qa, extra = qas[qi], extras[qi]
            msg, did = self.format_qa(
                qa, extra, member.component, multi, bool(markers0), mapping if renumber else None
            )
            messages.append(msg)
            converted += int(did)
        return dict(
            image=images,
            message_list=messages,
            metadata=dict(
                row_id=row["row_id"],
                member=member.name,
                input_kind=kind,
                n_frames=n,
                kept_frames=kept_frames,
                qa_ids=[qas[i]["qa_id"] for i in kept_qas],
                point_answers=converted,
            ),
        )

    def format_qa(
        self,
        qa: Dict[str, Any],
        extra: Dict[str, Any],
        component: str,
        multi_image: bool,
        has_markers: bool,
        mapping: Optional[Dict[int, int]],
    ) -> Tuple[Dict[str, Any], bool]:
        """One QA as a formatter message (the release's ``format_qa``, OLMo-core styles).

        :returns: ``(message, whether the answer was converted to text points)``.
        """
        if qa["capability"] not in CAPABILITIES:
            raise ValueError(f"Unknown capability {qa['capability']!r}: {qa['qa_id']}")
        question, answer = qa["question"], qa["answer"]
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Empty question: {qa['qa_id']}")
        choices = list(qa["choices"] or [])
        index = qa["answer_index"]
        mc = bool(choices) and index is not None and index >= 0
        style = extra.get("style")
        if "acceptable_answers" in extra:
            acceptable = extra["acceptable_answers"]
            if (
                mc
                or not isinstance(answer, str)
                or not isinstance(acceptable, list)
                or answer not in acceptable
            ):
                raise ValueError(f"Invalid acceptable_answers: {qa['qa_id']}")
        if mapping is not None:
            question = renumber_frame_refs(question, mapping)
            answer = renumber_frame_refs(answer, mapping)
            choices = [renumber_frame_refs(c, mapping) for c in choices]
        if mc:
            if index >= len(choices):
                raise ValueError(f"Invalid answer index: {qa['qa_id']}")
            if style == "spatial_mc":
                options = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(choices))
                prompt = f"{question}\n{options}\n{DIRECT_INSTRUCTION}"
                return dict(prompt=prompt, answer=chr(65 + index), style="user_qa"), False
            mc_style = "mantis_instruct_mc" if multi_image else "a_okvqa_mc"
            return dict(question=question, options=choices, answer_idx=index, style=mc_style), False
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Empty answer: {qa['qa_id']}")
        converted = False
        if self.config.text_points:
            if component == "spar":
                question, answer, converted = spar_answer_points(question, answer, has_markers)
            elif component == "msmu":
                answer, converted = msmu_answer_points(question, answer)
        return dict(question=question, answer=answer, style="user_qa"), converted

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        return self._build(index)

    def _build(self, index: int, epoch: Optional[int] = None) -> Dict[str, np.ndarray]:
        cfg = self.config
        epoch = self.resolve_epoch(epoch)
        name, row_index = self.locate(index, epoch)
        member = self._member(name)
        rng = self.epoch_rng(index, epoch)
        row = self._read_row(member, row_index)
        try:
            formatted = self.format_row(row, member, rng)
        except Exception as e:
            raise ValueError(f"spatial corpus V3 {name} row {row.get('row_id')}: {e}") from e
        turns = self._formatter.format_branches(formatted, index=index, rng=rng)
        images = formatted["image"]
        seq = encode_sft_example(
            self.tokenizer,
            images,
            turns,
            max_crops=cfg.max_crops if len(images) == 1 else cfg.multi_image_max_crops,
            max_images=cfg.max_images,
            loss_token_weighting=cfg.loss_token_weighting,
            message_weight=cfg.message_weight,
            shuffle_rng=rng,
            token_ids=cfg.token_ids,
            message_format=cfg.message_format,
        )
        return truncate_for_format(seq, cfg.max_sequence_length, cfg.token_ids, cfg.message_format)


def _parse_extra(qa: Dict[str, Any]) -> Dict[str, Any]:
    extra = json.loads(qa["extra_json"] or "{}")
    if not isinstance(extra, dict):
        raise ValueError(f"extra_json must be an object: {qa['qa_id']}")
    unknown = set(extra) - EXTRA_KEYS
    if unknown:
        raise ValueError(f"Unknown extra_json keys {sorted(unknown)}: {qa['qa_id']}")
    return extra
