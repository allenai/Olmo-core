"""Point/grounding formatting for Molmo2 pointing & counting data.

Dependency-free port of the single-image path of ``mm_olmo``'s
``GroundingPreprocessor`` (``olmo/models/molmo2/grounding_formatter.py``, the
``html-v2`` format used by stage-1) plus the pointing / counting answer assembly
(``get_point_string`` in ``olmo/data/data_formatter.py``).

A set of points for one image is rendered as::

    <points coords="1 1 XXX YYY 2 XXX YYY ...">label</points>

where the leading ``1`` is the (single) image index, then ``PTID X Y`` per point,
with X/Y scaled to 0-1000 (3-digit, zero-padded) and points sorted by (x, y).
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

import numpy as np

from olmo_core.exceptions import OLMoConfigurationError

__all__ = [
    "COORD_FORMATS",
    "COORD_TOKENS",
    "validate_coord_format",
    "format_coord",
    "format_point_inline",
    "format_box_inline",
    "format_points_tag",
    "format_multi_image_points_tag",
    "format_video_track_tag",
    "parse_points_tag",
    "format_boxes_tag",
    "parse_boxes_tag",
    "boxes_answer",
    "pointing_answer",
    "multi_image_pointing_answer",
    "POINTING_PROMPTS",
    "SENTENCE_POINTING_PROMPTS",
    "POINT_COUNT_PROMPTS",
    "BOX_PROMPTS",
    "NON_EXHAUSTIVE_BOX_PROMPTS",
    "GUI_GROUNDING_PROMPTS",
    "GUI_CLICK_INTERACTIVE_PROMPTS",
    "GUI_BOX_INTERACTIVE_PROMPTS",
    "GUI_CLICK_TEXT_PROMPTS",
    "GUI_BOX_TEXT_PROMPTS",
    "GUI_OCR_BOX_PROMPTS",
    "REGION_CAPTION_PROMPTS",
    "MULTI_IMAGE_POINTING_PROMPTS",
    "MULTI_IMAGE_POINT_COUNT_PROMPTS",
]

#: Supported coordinate encodings inside ``<points coords="...">`` tags.
#:
#: * ``"html-v2"``: default Molmo2/v8 3-digit zero-padded integers (``042 789``).
#: * ``"spaced_digits"``: space-separated single digits in ``000..999`` (``0 4 2 7 8 9``), avoiding
#:   1,000-token multi-digit BPE merges on ``dolma2`` without resizing the vocabulary.
#: * ``"coord_tokens"``: dedicated single-digit tokens ``<|coord_0|>..<|coord_9|>``
#:   (``<|coord_0|><|coord_4|><|coord_2|> <|coord_7|><|coord_8|><|coord_9|>``), matching Qwen3's
#:   3-tokens-per-coordinate length with 10 shared digit embeddings.
COORD_FORMATS: Tuple[str, ...] = ("html-v2", "spaced_digits", "coord_tokens")

#: Dedicated single-digit coordinate tokens used when ``coord_format="coord_tokens"``.
COORD_TOKENS: Tuple[str, ...] = tuple(f"<|coord_{d}|>" for d in range(10))

_COORD_TOKEN_TO_DIGIT = {tok: str(d) for d, tok in enumerate(COORD_TOKENS)}
_COORD_TOKEN_RE = re.compile(r"<\|coord_([0-9])\|>")
_POINTS_TAG_RE = re.compile(r'<points\s+coords="([^"]*)">.*?</points>', re.S)
_BOXES_TAG_RE = re.compile(r'<boxes\s+coords="([^"]*)">.*?</boxes>', re.S)


def validate_coord_format(coord_format: str) -> str:
    """Validate that ``coord_format`` is one of :data:`COORD_FORMATS`."""
    if coord_format not in COORD_FORMATS:
        raise OLMoConfigurationError(
            f"coord_format must be one of {COORD_FORMATS}, got {coord_format!r}"
        )
    return coord_format


def _scale_point(x: float, y: float, *, max_val: int = 1000) -> Tuple[int, int]:
    """Clamp to [0,1] then scale to integer coordinates in ``[0, max_val]``."""
    x = min(max(float(x), 0.0), 1.0)
    y = min(max(float(y), 0.0), 1.0)
    return min(round(1000 * x), max_val), min(round(1000 * y), max_val)


def format_coord(val: int, coord_format: str = "html-v2") -> str:
    """Format one integer coordinate (0-1000, or 0-999 for ``spaced_digits``)."""
    validate_coord_format(coord_format)
    if coord_format == "html-v2":
        return f"{val:03d}"
    if coord_format == "spaced_digits":
        clamped = min(max(int(val), 0), 999)
        return " ".join(f"{clamped:03d}")
    # coord_tokens
    return "".join(COORD_TOKENS[int(ch)] for ch in f"{val:03d}")


def format_points_tag(
    points_norm: Sequence[Sequence[float]],
    label: str,
    *,
    coord_format: str = "html-v2",
) -> str:
    """Render normalized (0-1) points for a single image as a ``<points>`` tag.

    :param points_norm: ``(N, 2)`` array-like of already-normalized ``(x, y)`` in [0, 1].
    :param label: The object label / text inside the tag.
    :param coord_format: One of :data:`COORD_FORMATS` (default ``"html-v2"``).

    :returns: ``<points coords="1 1 XXX YYY ...">label</points>``; empty string if no points.
    """
    validate_coord_format(coord_format)
    max_val = 999 if coord_format == "spaced_digits" else 1000
    pts = [_scale_point(x, y, max_val=max_val) for x, y in points_norm]
    if not pts:
        return ""
    # Sort by (x, y) after rounding (matches build_single_image_coordinates).
    pts.sort()
    body = " ".join(
        f"{i} {format_coord(x, coord_format)} {format_coord(y, coord_format)}"
        for i, (x, y) in enumerate(pts, start=1)
    )
    coord_str = f"1 {body}"  # leading "1" is the single image index
    return f'<points coords="{coord_str}">{label}</points>'


def pointing_answer(
    points_norm: Sequence[Sequence[float]],
    label: str,
    style: str,
    count: Optional[int] = None,
    *,
    coord_format: str = "html-v2",
) -> str:
    """Assemble the assistant answer text (matches ``get_point_string``).

    :param points_norm: normalized ``(N, 2)`` points.
    :param label: object label.
    :param style: ``"pointing"``/``"point"``/``"cosyn_point"``/``"gui_point"`` (just the
        points tag) or ``"point_count"`` (``Counting the <points…> shows a total of N.``).
    :param count: number of points; defaults to ``len(points_norm)``.
    :param coord_format: One of :data:`COORD_FORMATS` (default ``"html-v2"``).
    """
    validate_coord_format(coord_format)
    n = len(points_norm) if count is None else count
    if n == 0:
        return "There are none."
    tag = format_points_tag(points_norm, label, coord_format=coord_format)
    if style in ("point_count", "point_then_count"):
        return f"Counting the {tag} shows a total of {n}."
    if style in ("count_then_point", "count_point"):
        return f"There are {n} {tag}."
    if style == "count":
        return str(n)
    # "pointing" / "point" / "cosyn_point" / "gui_point" / None
    return tag


def normalize_points(
    xy: np.ndarray, point_scale: Optional[float], image_size: Optional[Tuple[int, int]]
) -> np.ndarray:
    """Normalize raw ``(N, 2)`` points to [0, 1] (matches ``normalize_coordinates``).

    :param xy: raw ``(N, 2)`` points.
    :param point_scale: if set, divide by this scalar (e.g. 100 for 0-100 percent coords).
    :param image_size: ``(w, h)`` to divide by when ``point_scale`` is None (pixel coords).
    """
    xy = np.asarray(xy, dtype=np.float64)
    if xy.size == 0:
        return xy.reshape(0, 2)
    if point_scale is not None:
        return xy / float(point_scale)
    assert image_size is not None, "image_size required when point_scale is None (pixel coords)"
    w, h = image_size
    out = xy.copy()
    out[:, 0] /= float(w)
    out[:, 1] /= float(h)
    return out


# Prompt pools (verbatim from mm_olmo GENERAL_PROMPTS_V1; one is sampled per branch,
# `{label}` filled with the object label). data_formatter.py:257 / :302.
POINTING_PROMPTS: Tuple[str, ...] = (
    "Point to {label}\nPlease say 'There are none.' if it is not in the image.",
    'Point to all occurrences of "{label}"',
    "Point to any {label} in the image",
    "Point to any {label} in the image.",
    "Point: Where are the {label}",
    "Show me where the {label} are",
    "Can you show me where the {label} are?",
    "Show me where the {label} are",
    "Show me where a {label} is",
    "Show me where a {label} is.",
    "If there are any {label} in the image? Show me where they are.",
    "Where are the {label}?",
    "Generate a list of points showing where the {label} are.",
    'Find the "{label}".',
    'Find a "{label}".',
    "Locate all {label}.",
    "Locate an {label}.",
    "Locate a {label}.",
    "Locate every {label}.",
    "Locate {label}.",
    "Locate the {label}.",
    "Object: {label}\nInstruction: Point to the object.",
    "find {label}",
    "find {label}.",
    "Point to every {label}",
    "find any {label} in the picture",
    "Find the {label}",
    "Find any {label}",
    "Point to a {label}",
    "Point to an {label}",
    "Look for {label} in the image and show me where they are.",
    "Help me find an object in the image by pointing to them.\nObject: {label}.",
    "I am looking for {label}, where can they be found in the image?",
    "Can you see any {label} in the image? Point to them.",
    "Point out each {label} in the image.",
    "Point out every {label} in the image.",
    "Point to the {label} in the image.",
    "Locate each {label} in the image.",
    "Can you point out all {label} in this image?",
    "Please find {label} and show me where they are.",
    "If there are any {label} present, indicate their positions.",
    "If there is a {label} present, indicate its positions.",
    "show me all visible {label}",
)
POINT_COUNT_PROMPTS: Tuple[str, ...] = (
    "How many {label} are there?",
    "How many {label}?",
    "How many {label}.",
    "how many {label}.",
    "how many {label}?",
    'How many "{label}" are there in the image?',
    "How many {label} are there in the image?",
    "Tell me how many {label} there are",
    "Tell me how many {label} there are and point to them.",
    "how many {label}",
    "Tell me where each {label} is.",
    "Tell me how many {label} are in the image",
    "count {label}",
    "count every {label}",
    "count each {label}",
    "count {label}.",
    "Count the {label}.",
    "How many {label} do you see?",
    "How many {label} are visible?",
    "Count all the {label}",
    "how mmny {label}?",
    "Count every {label} in the picture.",
    "Count all the {label}",
    "Count each {label}",
    "Point to and count the {label} in the picture.",
    "Point and count {label}",
    "Point to every {label}",
    "Locate the {label} and count them",
    "Locate every {label} and count them",
    "Find all the {label}. How many are there?",
    "Find each {label}. How many are there?",
    "Point at {label} and then tell me the count.",
    "What is the total number of {label} in the image?",
    "What is the number of {label}?",
    "In this image, how many {label} are there?",
    "In all the picture, how many {label} are there?",
    "Point at the {label} and then count them.",
    "Point to all the visible {label} output the total count.",
    "Point to all the {label} visible and output the total count. \nPlease say 'There are none.' if it is not in the image.",
    'Point to all occurrences of "{label}" and output the total count.',
    "Show me where the {label} are and output the total count.",
    "Where are the {label}? How many are there?",
    "Generate list of points showing where the {label} are and output the total count.",
    "Object: {label}\nInstruction: Point to the object and output the total count.",
    "find any {label} in the picture and output the total count.",
    "Can you see any {label} in the image? Point to them and output the total count.",
    "Can you point out all {label} in this image? How many are there?",
    "If there are any {label} present, indicate their positions and output the total count.",
    "How many {label} are there in the image? Point to them and output the total count.",
    "How many {label} are there in the image?",
    "Give me the count of {label} in the image.",
    "How many {label} are visible in the image?",
    "How many {label} are there?",
    "In the image, how many {label} are there?",
    "Can you count the number of {label} in the image?",
    "Can you count every {label} in the picture?",
    "Can you see any {label} in the image? How many are there?",
    "Are there any {label} in the image? How many are there?",
    "If you see any {label} in the image, give me the count. Otherwise, say 'There are none.'",
    "Object: {label}\nInstruction: How many are there?",
)


# ---------------------------------------------------------------------------
# Multi-image pointing (mm_olmo UnifiedPointFormatter.format_multi_image_points,
# pointing_format="html-v2": image groups joined by ";")
# ---------------------------------------------------------------------------

# Per-image group separator inside ``coords="..."``. mm_olmo html-v1 uses "\t",
# html-v2 (Molmo2 stage-2, ``get_model``) uses ";". Single-image answers are
# identical under both.
MULTI_IMAGE_COORD_SEP = ";"


def format_multi_image_points_tag(
    points_by_image: Sequence[Tuple[int, Sequence[Sequence[float]]]],
    label: str,
    *,
    coord_format: str = "html-v2",
) -> str:
    """Render normalized points spanning several images as one ``<points>`` tag.

    Matches mm_olmo ``_build_multi_image_coordinates``: each image contributes
    ``"{image_index} {i x y ...}"`` with per-image (x, y)-sorted points and point
    indices *continuing* across images; groups are joined by
    :data:`MULTI_IMAGE_COORD_SEP`.

    :param points_by_image: ``[(image_index_1based, points_norm), ...]`` in display
        order; ``points_norm`` are already-normalized ``(x, y)`` in [0, 1].
    :param label: text inside the tag.
    :param coord_format: One of :data:`COORD_FORMATS` (default ``"html-v2"``).
    """
    validate_coord_format(coord_format)
    max_val = 999 if coord_format == "spaced_digits" else 1000
    on = 1
    groups = []
    for image_index, pts_norm in points_by_image:
        pts = [_scale_point(x, y, max_val=max_val) for x, y in pts_norm]
        pts.sort()
        body = " ".join(
            f"{i} {format_coord(x, coord_format)} {format_coord(y, coord_format)}"
            for i, (x, y) in enumerate(pts, start=on)
        )
        on += len(pts)
        groups.append(f"{image_index} {body}")
    coord_str = MULTI_IMAGE_COORD_SEP.join(groups)
    return f'<points coords="{coord_str}">{label}</points>'


def format_video_track_tag(
    frame_index: int,
    id_points: Sequence[Tuple[int, Sequence[float]]],
    label: str,
    *,
    coord_format: str = "html-v2",
) -> str:
    """Render per-frame object track points preserving persistent 1-based object IDs.

    Unlike :func:`format_multi_image_points_tag`, points are ordered by persistent ``track_id``
    rather than spatial ``(x, y)`` so multi-object identities remain stable across frames even
    when trajectories cross.
    """
    validate_coord_format(coord_format)
    max_val = 999 if coord_format == "spaced_digits" else 1000
    ordered = sorted(id_points, key=lambda item: int(item[0]))
    body = " ".join(
        f"{int(tid)} {format_coord(x, coord_format)} {format_coord(y, coord_format)}"
        for tid, pt in ordered
        for x, y in [_scale_point(float(pt[0]), float(pt[1]), max_val=max_val)]
    )
    return f'<tracks coords="{frame_index} {body}">{label}</tracks>'


def parse_points_tag(
    tag: str,
    *,
    coord_format: Optional[str] = None,
) -> List[Tuple[int, List[Tuple[float, float]]]]:
    """Parse a single- or multi-image ``<points coords="...">`` tag back to normalized ``[0, 1]``
    coordinates grouped by 1-based image index.

    Supports all :data:`COORD_FORMATS`. When ``coord_format`` is ``None``, automatically detects
    ``"coord_tokens"`` if ``<|coord_`` markers are present, otherwise assumes ``"html-v2"`` unless
    a group's token stream matches the 7-token-per-point ``"spaced_digits"`` layout.
    """
    m = _POINTS_TAG_RE.search(tag)
    if not m:
        return []
    raw_coords = m.group(1).strip()
    if not raw_coords:
        return []
    resolved = coord_format
    if resolved is not None:
        validate_coord_format(resolved)
    elif "<|coord_" in raw_coords:
        resolved = "coord_tokens"

    out: List[Tuple[int, List[Tuple[float, float]]]] = []
    for group in raw_coords.split(MULTI_IMAGE_COORD_SEP):
        group = group.strip()
        if not group:
            continue
        if resolved == "coord_tokens":
            group = _COORD_TOKEN_RE.sub(r"\1", group)
        toks = group.split()
        if len(toks) < 4:
            continue
        image_idx = int(toks[0])
        rest = toks[1:]
        use_spaced = resolved == "spaced_digits"
        if resolved is None and len(rest) % 7 == 0:
            # html-v2 coordinates are always 3-4 digits (000..1000), whereas spaced_digits
            # emits six single-digit tokens per point.
            use_spaced = all(
                len(rest[k + d]) == 1 and rest[k + d].isdigit()
                for k in range(0, len(rest), 7)
                for d in range(1, 7)
            )
        pts: List[Tuple[float, float]] = []
        if use_spaced:
            for k in range(0, len(rest) - 6, 7):
                x = int("".join(rest[k + 1 : k + 4])) / 1000.0
                y = int("".join(rest[k + 4 : k + 7])) / 1000.0
                pts.append((x, y))
        else:
            for k in range(0, len(rest) - 2, 3):
                x = int(rest[k + 1]) / 1000.0
                y = int(rest[k + 2]) / 1000.0
                pts.append((x, y))
        out.append((image_idx, pts))
    return out


def multi_image_pointing_answer(
    points_by_image: Sequence[Tuple[int, Sequence[Sequence[float]]]],
    label: str,
    style: str,
    *,
    coord_format: str = "html-v2",
) -> str:
    """Assemble the assistant answer for multi-image pointing styles.

    Same phrasing as the single-image :func:`pointing_answer`
    (mm_olmo ``build_point_output``), with the count summed over all images.
    """
    validate_coord_format(coord_format)
    n = sum(len(p) for _, p in points_by_image)
    if n == 0:
        return "There are none."
    tag = format_multi_image_points_tag(points_by_image, label, coord_format=coord_format)
    if style in ("multi_image_point_then_count", "point_then_count", "point_count"):
        return f"Counting the {tag} shows a total of {n}."
    if style in ("multi_image_count_then_point", "count_then_point"):
        return f"There are {n} {tag}."
    if style in ("multi_image_counting", "count"):
        return str(n)
    return tag


# Verbatim active entries of mm_olmo GENERAL_PROMPTS_V1["multi_image_pointing"] /
# ["multi_image_point_then_count"] (data_formatter.py:414-460; commented-out
# entries omitted). `{selected_images}` is "all images" or "image_1, image_2, ...".
MULTI_IMAGE_POINTING_PROMPTS: Tuple[str, ...] = (
    "Find {selected_label} in {selected_images}.",
    "find {selected_label} in {selected_images}.",
    "Point to {selected_label} in {selected_images}.",
    "Point to any {selected_label} in {selected_images}.",
    "Point to all {selected_label} in {selected_images}.",
    'Point to all occurrences of "{selected_label}" in {selected_images}.',
    "Can you point to {selected_label} in {selected_images}?",
    "Show me where the {selected_label} are in {selected_images}?",
    "Show me where a {selected_label} is in {selected_images}?",
    "Show me where a {selected_label} is in {selected_images}.",
    "In {selected_images}, point to {selected_label}.",
)
MULTI_IMAGE_POINT_COUNT_PROMPTS: Tuple[str, ...] = (
    "How many {selected_label} are there in {selected_images}?",
    "how many {selected_label} are there in {selected_images}?",
    "How many {selected_label} are there in {selected_images}.",
    "count {selected_label} in {selected_images}?",
    "count every {selected_label} in {selected_images}?",
    "count each {selected_label} in {selected_images}?",
    "count {selected_label} in {selected_images}.",
    "Count the {selected_label} in {selected_images}.",
    "Point then count {selected_label} in {selected_images}.",
    "Point and count {selected_label} in {selected_images}.",
    "Can you point and count {selected_label} in {selected_images}?",
    "Can you point then count {selected_label} in {selected_images}?",
    "Point to {selected_label} in {selected_images}, then count them.",
    "Point to all {selected_label} in {selected_images}, then count them.",
)


# ---------------------------------------------------------------------------
# 2D bounding-box grounding helpers (shared coord_format with pointing)
# ---------------------------------------------------------------------------


def _scale_box(
    x1: float, y1: float, x2: float, y2: float, *, max_val: int = 1000
) -> Tuple[int, int, int, int]:
    sx1, sy1 = _scale_point(min(x1, x2), min(y1, y2), max_val=max_val)
    sx2, sy2 = _scale_point(max(x1, x2), max(y1, y2), max_val=max_val)
    return sx1, sy1, max(sx1, sx2), max(sy1, sy2)


def format_point_inline(
    pt_norm: Sequence[float],
    *,
    coord_format: str = "html-v2",
) -> str:
    """Render one normalized ``(x, y)`` point for use inside a prompt, obeying ``coord_format``."""
    validate_coord_format(coord_format)
    max_val = 999 if coord_format == "spaced_digits" else 1000
    x, y = _scale_point(float(pt_norm[0]), float(pt_norm[1]), max_val=max_val)
    return f"[{format_coord(x, coord_format)}, {format_coord(y, coord_format)}]"


def format_box_inline(
    box_norm: Sequence[float],
    *,
    coord_format: str = "html-v2",
) -> str:
    """Render one normalized ``(x1, y1, x2, y2)`` box for use inside a prompt, obeying
    ``coord_format``."""
    validate_coord_format(coord_format)
    max_val = 999 if coord_format == "spaced_digits" else 1000
    x1, y1, x2, y2 = _scale_box(
        float(box_norm[0]),
        float(box_norm[1]),
        float(box_norm[2]),
        float(box_norm[3]),
        max_val=max_val,
    )
    return (
        f"[{format_coord(x1, coord_format)}, {format_coord(y1, coord_format)}, "
        f"{format_coord(x2, coord_format)}, {format_coord(y2, coord_format)}]"
    )


def format_boxes_tag(
    boxes_norm: Sequence[Sequence[float]],
    label: str,
    *,
    img_idx: int = 1,
    coord_format: str = "html-v2",
) -> str:
    """Render normalized (0-1) ``[x1, y1, x2, y2]`` boxes for one image as a ``<boxes>`` tag.

    Follows the same layout and ``coord_format`` convention as :func:`format_points_tag`::

        <boxes coords="1 1 X1 Y1 X2 Y2 2 X1 Y1 X2 Y2 ...">label</boxes>

    where leading ``img_idx`` is the 1-based image index and boxes are sorted by ``(x1, y1, x2, y2)``.
    """
    validate_coord_format(coord_format)
    max_val = 999 if coord_format == "spaced_digits" else 1000
    scaled = [
        _scale_box(b[0], b[1], b[2], b[3], max_val=max_val)
        for b in boxes_norm
        if len(b) >= 4
    ]
    if not scaled:
        return ""
    scaled.sort()
    body = " ".join(
        f"{i} {format_coord(x1, coord_format)} {format_coord(y1, coord_format)} "
        f"{format_coord(x2, coord_format)} {format_coord(y2, coord_format)}"
        for i, (x1, y1, x2, y2) in enumerate(scaled, start=1)
    )
    return f'<boxes coords="{img_idx} {body}">{label}</boxes>'


def parse_boxes_tag(text: str) -> List[Tuple[int, List[Tuple[float, float, float, float]]]]:
    """Parse ``<boxes coords="...">`` tags across all three ``coord_format`` encodings."""
    out: List[Tuple[int, List[Tuple[float, float, float, float]]]] = []
    for m in _BOXES_TAG_RE.finditer(text):
        raw = m.group(1).strip()
        if not raw:
            continue
        is_coord_tokens = "<|coord_" in raw
        normalized = _COORD_TOKEN_RE.sub(r"\1", raw) if is_coord_tokens else raw
        toks = normalized.split()
        if len(toks) < 6:
            continue
        img_idx = int(toks[0])
        rest = toks[1:]
        # Detect spaced_digits: each box has 1 box_id + 4*3 single digits = 13 tokens
        boxes: List[Tuple[float, float, float, float]] = []
        if not is_coord_tokens and len(rest) % 13 == 0 and all(len(t) == 1 for t in rest[1:13]):
            for k in range(0, len(rest), 13):
                x1 = int("".join(rest[k + 1 : k + 4])) / 1000.0
                y1 = int("".join(rest[k + 4 : k + 7])) / 1000.0
                x2 = int("".join(rest[k + 7 : k + 10])) / 1000.0
                y2 = int("".join(rest[k + 10 : k + 13])) / 1000.0
                boxes.append((x1, y1, x2, y2))
        elif len(rest) % 5 == 0:
            for k in range(0, len(rest), 5):
                x1 = int(rest[k + 1]) / 1000.0
                y1 = int(rest[k + 2]) / 1000.0
                x2 = int(rest[k + 3]) / 1000.0
                y2 = int(rest[k + 4]) / 1000.0
                boxes.append((x1, y1, x2, y2))
        if boxes:
            out.append((img_idx, boxes))
    return out


def boxes_answer(
    boxes_norm: Sequence[Sequence[float]],
    label: str,
    *,
    coord_format: str = "html-v2",
) -> str:
    """Assemble a 2D bounding-box grounding answer."""
    validate_coord_format(coord_format)
    if not boxes_norm:
        return "There are none."
    return format_boxes_tag(boxes_norm, label, coord_format=coord_format)


BOX_PROMPTS: Tuple[str, ...] = (
    "Locate {label} with bounding boxes.",
    "Detect all instances of {label} in the image.",
    'Find the bounding box for "{label}".',
    "Provide bounding boxes for {label}.",
    "Locate the region matching: {label}",
    "Where is {label} located? Return bounding boxes.",
)

# Non-exhaustive 2D box grounding (e.g. VGPhraseCut / VG regions where boxes are not guaranteed
# exhaustive across the scene). Never claims "Detect all instances".
NON_EXHAUSTIVE_BOX_PROMPTS: Tuple[str, ...] = (
    "Provide a bounding box for {label}.",
    'Locate "{label}" with a bounding box.',
    "Draw a bounding box around {label}.",
    "Find the region matching: {label}",
)

# Full-sentence region descriptions (e.g. cap_region_points): avoids pasting sentences into
# noun-phrase templates ("Locate every A vibrant image...").
SENTENCE_POINTING_PROMPTS: Tuple[str, ...] = (
    "Point to the region described: {label}",
    "Locate the region matching this description: {label}",
    "Indicate a point on the region described as: {label}",
)

# GUI click-point prompts (interactive controls) -> always emit <points>.
GUI_CLICK_INTERACTIVE_PROMPTS: Tuple[str, ...] = (
    "Click on {label}.",
    "Point to the interactive element: {label}",
    "Click the UI control matching: {label}",
    'Point to where to click for "{label}".',
)

# GUI bounding-box prompts (interactive controls) -> always emit <boxes>.
GUI_BOX_INTERACTIVE_PROMPTS: Tuple[str, ...] = (
    "Draw a bounding box around {label}.",
    "Give the bounding box of the UI element: {label}",
    'Return the bounding box for the control "{label}".',
    "Provide the bounding box for: {label}",
)

# GUI click-point prompts (static on-screen text, e.g. GUIEnv) -> always emit <points>.
GUI_CLICK_TEXT_PROMPTS: Tuple[str, ...] = (
    'Point to the text "{label}".',
    'Where is the text "{label}" located? Give a point.',
    'Click on the text "{label}".',
)

# GUI bounding-box prompts (static on-screen text, e.g. GUIEnv) -> always emit <boxes>.
GUI_BOX_TEXT_PROMPTS: Tuple[str, ...] = (
    'Draw a bounding box around the text "{label}".',
    'Where is the text "{label}"? Give the bounding box.',
    'Give the bounding box of the text "{label}".',
)

# Box-to-text OCR prompts (GUIEnv bbox2text, DocLayNet region OCR) — distinct from descriptive
# REGION_CAPTION_PROMPTS.
GUI_OCR_BOX_PROMPTS: Tuple[str, ...] = (
    "Read the text in {box}.",
    "Transcribe the text inside the bounding box {box}.",
    "What text appears in {box}?",
)

# Retained alias for interactive box prompts.
GUI_GROUNDING_PROMPTS: Tuple[str, ...] = GUI_BOX_INTERACTIVE_PROMPTS

REGION_CAPTION_PROMPTS: Tuple[str, ...] = (
    "Describe the region {box}.",
    "What is shown inside the bounding box {box}?",
    "Caption the image region {box}.",
)
