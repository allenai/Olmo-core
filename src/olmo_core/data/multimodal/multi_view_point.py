"""Molmo3's release multi-view pointing (MVP) data, 2-D legs, in the Molmo2 text-point format.

Ports the 2-D half of mm_olmo's ``build_mvp_mixture`` (``olmo/data/multi_view_point_mixtures.py``)
with the arguments ``release_stage2`` passes it (``launch_scripts/train_molmo3_stage2.py``,
``REPLAY_V11_MVP`` + ``MVP_RELEASE_KW``, main ``56751718``): ``slot=True, verified4=True,
ref_shuffle=True, refexp_share=0.13, allgp=8, allgp_weight=1.5, p6_split=True,
short_prompt_slot0=True, p_qring=0, abs_rate=0, refexp_tag="refexp_v4", refexp_verified4=True,
refexp_region_share=0.04, cp_ref_point=True, multi_share=0.04, wrist=True, nv_dup=1.0``. The 3-D legs
(``mvp_3d*``, ``mvp_molmospaces_3d*``) are not ported.

**Legs** (:data:`MVP_2D_LEGS`, weights :data:`MVP_RELEASE_LEG_EXAMPLES`):

* ``mvp_2d_<source>``: the audited ``verified4`` 2-D rows of one source. Nine sources are
  *grouped*: their rows plus the label-balanced extra points of ``allgp_v3`` are cut into examples
  of at most 8 queries over one view tuple; kubric and the driving sources (argoverse2, nuscenes,
  waymo) stay one query per example. RH20T's P6 hard-occlusion rows train ungrouped in their own
  leg ``mvp_2d_rh20t_p6``. Every example whose answer has a not-visible view appears twice
  (``nv_dup=1.0``).
* ``mvp_molmospaces``: the MolmoSpaces (ProcTHOR) rows in the 2-D grammar plus their extra points,
  grouped.
* ``mvp_crosspoint``: audited CrossPoint-378K (cross-view correspondence pointing, single-image
  grounding, and multiple-choice / text questions). In correspondence pointing rows the reference
  point is an *input* point: the red-dot frame is swapped for its unmarked original and the
  prompt names the point.
* ``mvp_2d_refexp`` / ``mvp_molmospaces_refexp``: the same rows with the reference named by a
  referring expression (``refexp_v4`` sidecar) instead of a coordinate.
* ``mvp_2d_refexp_region`` / ``mvp_molmospaces_refexp_region``: ``refexp_v3`` region rows, named
  by ``refexp_v4`` expressions.
* ``mvp_2d_multi`` / ``mvp_molmospaces_multi``: several referents in one question ("A and B"), one
  answer block per object.
* ``mvp_2d_rh20t_wrist``: RH20T wrist <-> fixed-camera rows.

**Rendering.** Molmo3 trains these answers as native point tokens, one slot per view: ``Image k:
<point>`` where the point is visible, else ``Image k: hidden.`` / ``out of frame.`` / ``not
visible.`` (mm_olmo ``_mvp_slot_answer``). Here each visible slot is a Molmo2 text-point tag in
the multi-image convention of :func:`~.grounding.format_multi_image_points_tag` (the image index
is the view's 1-based position as presented, point ids restart at 1 per slot, coordinates on the
0-1000 grid), with the empty label :data:`MVP_POINT_LABEL`::

    Image 1: <points coords="1 1 175 597"></points>
    Image 2: not visible.
    Image 3: <points coords="3 1 274 573"></points>

An input point (the coordinate query, the CrossPoint reference) is the same tag in the prompt.
mm_olmo's Molmo2 formatter would render these label-less groundings without a closing tag; the
empty label keeps the tag the one OLMo-core's pointing sources and decoders use.

**Views** follow the release: the views are shuffled per draw (``ref_shuffle``) and the prompt
names the reference image; each view is one image of the example with the source's crop budget
(Molmo3 stage 2 gave each image of a multi-image example ``max_multi_image_crops=8`` crops of the
overlap-and-resize preprocessor, up to ``max_images=8``; the MVP legs did not use its
``multiview_resize`` path, which only the spatial corpus did). ``max_crops`` is the crop budget
per view.

**Grouped queries.** mm_olmo trains a group's queries as separate conversations over the shared
views (``group_turns=False``); the ``olmo35`` layout serializes several conversations about one
example as later turns of one conversation (see
:func:`~.message_sequence.encode_sft_example`), so a group becomes a multi-turn conversation with
the images once. A group of ``n`` queries weighs ``min(1, 1.5 / n)`` per loss token on top of the
leg's message weight, as in mm_olmo.

**Paths.** The jsonl files store absolute image paths under ``/weka/oe-training-default/chrisk``.
``data_root`` points at the MVP data directory (default :data:`MVP_HOME`, the original) and
``path_prefix_map`` rewrites image-path prefixes, so a copied tree is read by setting both, e.g.
with :func:`mvp_copied_tree_paths`.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from os.path import join
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from olmo_core.config import Config
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from .grounding import format_multi_image_points_tag
from .message_sequence import encode_sft_example
from .sft_common import (
    EpochSeededExamples,
    SftMessageFormat,
    truncate_for_format,
    validate_sft_message_format,
)

__all__ = [
    "CHRISK_ROOT",
    "MMSFT_V4_DATA",
    "MVP_2D_LEGS",
    "MVP_HOME",
    "MVP_POINT_LABEL",
    "MVP_RELEASE_LEG_EXAMPLES",
    "MVP_RELEASE_MESSAGE_WEIGHT",
    "MvpLeg",
    "MultiViewPointLegDataset",
    "MultiViewPointLegDatasetConfig",
    "MultiViewPoint2DMixtureDataset",
    "MultiViewPoint2DMixtureDatasetConfig",
    "mvp_copied_tree_paths",
    "mvp_point_tag",
    "parse_mvp_response",
    "rewrite_path",
]

log = logging.getLogger(__name__)

CHRISK_ROOT = "/weka/oe-training-default/chrisk/"
"""The prefix every MVP image path and the MVP data directory share."""

MVP_HOME = "/weka/oe-training-default/chrisk/data/multi_view_point"
"""mm_olmo's ``MVP_HOME``: the MVP jsonl files and CrossPoint images (the original location)."""

MMSFT_V4_DATA = "/weka/oe-training-default/jasonr/mmsft-v4-data"
"""Root of the copied stage-2 v4 data; the MVP tree goes under ``mvp/`` (see
:func:`mvp_copied_tree_paths`)."""

MVP_POINT_LABEL = ""
"""Label of every MVP point tag: the answers point at "the same physical point", which has no
name, and Molmo3's groundings carry no label."""

MVP_RELEASE_MESSAGE_WEIGHT = 0.2 * 2.284
"""Per-token loss weight of every release MVP leg: Molmo3's grounding weight 0.2 times
``release_stage2``'s ``grounding_weight_scale["multi_view"] = 2.284`` (no root-length or
root-subsegment scaling)."""

MVP_GROUP_POINTS = 8
"""``allgp``: at most this many same-view queries per grouped example."""
MVP_GROUP_WEIGHT = 1.5
"""``allgp_weight``: a grouped example of ``n`` queries weighs ``min(1, 1.5 / n)`` per token."""
MVP_REFEXP_TAG = "refexp_v4"
MVP_MULTI_TAG = "multi_v1"
MVP_NV_DUP_SEED = 20261119
"""mm_olmo ``_MVP_NV_DUP_SEED`` (only matters for ``nv_dup < 1``)."""

MVP_VERIFIED4_2D_SOURCES: Tuple[str, ...] = (
    "adt",
    "aea",
    "argoverse2",
    "dl3dv",
    "hocap",
    "kubric",
    "maniskill3",
    "nuscenes",
    "nymeria_dense",
    "oakink2",
    "rh20t",
    "uco3d_occ",
    "waymo",
)
"""The sources of the ``verified4`` 2-D file (mm_olmo ``MVP_VERIFIED4_SOURCE_ROWS["2d"]``)."""
MVP_UNGROUPED_2D_SOURCES: Tuple[str, ...] = ("kubric", "argoverse2", "nuscenes", "waymo")
"""mm_olmo ``MVP_ALLGP_BALANCED_UNGROUPED["2d"]``: trained one query per example, no extras."""

_P6_TUPLE_RE = re.compile(r"__p6w\d+p\d+$")


@dataclass(frozen=True)
class MvpLeg:
    """One release MVP 2-D leg (an mm_olmo ``SubMixture`` of ``build_mvp_mixture``)."""

    kind: str
    """``"coords"`` (reference as an input point), ``"refexp"`` (named by an expression),
    ``"multi"`` (several referents) or ``"crosspoint"``."""
    file: str
    """The leg's jsonl, relative to ``data_root``."""
    extra_file: Optional[str] = None
    """``allgp_v3`` extra points appended to the leg's rows (grouped legs)."""
    source: Optional[str] = None
    """Keep only rows of this ``source`` (``include_domain``)."""
    p6_rows: Optional[bool] = None
    """``True``: only RH20T's P6 hard-occlusion rows; ``False``: every row but them."""
    group_points: int = 0
    """Group up to this many same-view queries per example (0: one query per example)."""
    nv_dup: float = 0.0
    """Repeat this share of the examples with a not-visible answer once more."""
    multi_leg: Optional[str] = None
    """The ``leg`` of the multi-referent sidecar rows (``multi`` legs)."""


def _build_legs() -> Dict[str, MvpLeg]:
    v4 = "verified4/2d/train.sft.jsonl"
    allgp = "allgp_v3/2d/train.sft.jsonl"
    legs: Dict[str, MvpLeg] = {}
    for src in MVP_VERIFIED4_2D_SOURCES:
        if src in MVP_UNGROUPED_2D_SOURCES:
            legs[f"mvp_2d_{src}"] = MvpLeg("coords", v4, source=src, nv_dup=1.0)
        else:
            legs[f"mvp_2d_{src}"] = MvpLeg(
                "coords",
                v4,
                extra_file=allgp,
                source=src,
                p6_rows=False if src == "rh20t" else None,
                group_points=MVP_GROUP_POINTS,
                nv_dup=1.0,
            )
        if src == "rh20t":
            legs["mvp_2d_rh20t_p6"] = MvpLeg("coords", v4, source=src, p6_rows=True, nv_dup=1.0)
    ms = "verified2/molmospaces_as2d/train.sft.jsonl"
    legs["mvp_crosspoint"] = MvpLeg("crosspoint", "verified2/crosspoint/train.sft.jsonl")
    legs["mvp_molmospaces"] = MvpLeg(
        "coords",
        ms,
        extra_file="allgp_v3/molmospaces_as2d/train.sft.jsonl",
        group_points=MVP_GROUP_POINTS,
    )
    legs["mvp_2d_refexp"] = MvpLeg("refexp", v4)
    legs["mvp_molmospaces_refexp"] = MvpLeg("refexp", ms)
    legs["mvp_2d_refexp_region"] = MvpLeg("refexp", "refexp_v3/2d/train.sft.jsonl")
    legs["mvp_molmospaces_refexp_region"] = MvpLeg(
        "refexp", "refexp_v3/molmospaces_as2d/train.sft.jsonl"
    )
    multi = f"refexp/{MVP_MULTI_TAG}.jsonl"
    legs["mvp_2d_multi"] = MvpLeg("multi", multi, multi_leg="2d")
    legs["mvp_molmospaces_multi"] = MvpLeg("multi", multi, multi_leg="molmospaces_as2d")
    legs["mvp_2d_rh20t_wrist"] = MvpLeg("coords", "wrist_v1/2d/train.sft.jsonl")
    return legs


MVP_2D_LEGS: Dict[str, MvpLeg] = _build_legs()
"""Every release 2-D leg, by its mm_olmo ``SubMixture`` name."""

MVP_RELEASE_LEG_EXAMPLES: Dict[str, int] = {
    "mvp_2d_adt": 148_934,
    "mvp_2d_aea": 6_810,
    "mvp_2d_argoverse2": 26_949,
    "mvp_2d_dl3dv": 86_834,
    "mvp_2d_hocap": 60_208,
    "mvp_2d_kubric": 71_693,
    "mvp_2d_maniskill3": 6_212,
    "mvp_2d_nuscenes": 39_308,
    "mvp_2d_nymeria_dense": 10_385,
    "mvp_2d_oakink2": 10_709,
    "mvp_2d_rh20t": 79_587,
    "mvp_2d_rh20t_p6": 54_352,
    "mvp_2d_uco3d_occ": 226_401,
    "mvp_2d_waymo": 21_223,
    "mvp_crosspoint": 795_252,
    "mvp_molmospaces": 795_252,
    "mvp_2d_refexp": 111_649,
    "mvp_molmospaces_refexp": 111_649,
    "mvp_2d_refexp_region": 53_942,
    "mvp_molmospaces_refexp_region": 25_509,
    "mvp_2d_multi": 52_498,
    "mvp_molmospaces_multi": 52_498,
    "mvp_2d_rh20t_wrist": 94_291,
}
"""Examples ``release_stage2`` draws from each 2-D leg (its ``multi_view`` group of 3,769,152
examples; the 3-D legs take the remaining 724,135). They equal ``build_mvp_mixture``'s leg rates
under the release arguments times the group's scale: e.g. ``mvp_crosspoint`` and
``mvp_molmospaces`` at rate 0.5, ``mvp_2d_<source>`` at ``0.5 * rows / 49,162``, the twins at
``1.9 * 0.09 / 0.87 * 0.5 / 1.4``, the wrist leg at ``0.5 * 5,829 / 49,162``. The within-group
proportions of the 2-D legs are these numbers' ratios."""

# -- prompts (mm_olmo olmo/eval/multi_view_point_utils.py, verbatim) ----------------------------

_COORDS_PROMPT_SLOT0 = "Track this point from Image 1 through all {n} images: {point}"
"""Slot 0 of mm_olmo's coords short bank (``short_prompt_slot0=True`` always uses it)."""

_REFEXP_BANK: Tuple[str, ...] = (
    "In Image {ref}, find {expression}. Track that point through all {n} images.",
    "Image {ref} shows {expression}. Where is that point in each of the {n} images?",
    "Find {expression} in Image {ref}, then point to the same physical point in every image.",
    "For each of the {n} images, point to {expression} as seen in Image {ref}.",
    "Same scene, {n} views. Locate {expression} from Image {ref} in each view.",
    "Give the location in each image of {expression}, as identified in Image {ref}.",
    "Which pixel in each of the {n} images is {expression} from Image {ref}?",
    "Follow {expression} from Image {ref} into every one of the {n} photos.",
    "Image {ref} is the reference. Locate {expression} in it and in each of the other views.",
    "Point to {expression} (identified in Image {ref}) in all {n} images, or not_visible where it "
    "is hidden or out of frame.",
    "Find {expression} from Image {ref} in every image; write not_visible if it is not there.",
    "Image {ref} contains {expression}. Point to it in each of the {n} images, using not_visible "
    "when it cannot be seen.",
)
"""mm_olmo ``_SHORT_MVP_REFEXP_BANK``."""

_MULTI_BANK: Tuple[str, ...] = (
    "In Image {ref}, find {expression}. Track each of them through all {n} images, one block per "
    "object.",
    "Image {ref} shows {expression}. For each object, in the order named, where is it in each of "
    "the {n} images?",
    "Find {expression} in Image {ref}, then point to each of them in every image, one object at a "
    "time.",
    "Take each of {expression} in Image {ref} in turn and point to it in all {n} images.",
    "Same scene, {n} views. Locate each of {expression} from Image {ref} in every view, object by "
    "object.",
    "Give each of {expression} from Image {ref} its own block, with its location in each of the "
    "{n} images.",
    "Image {ref} is the reference. Find {expression} in it, then track every one of them through "
    "the other views.",
    "Point to each of {expression} (identified in Image {ref}) in all {n} images, one block per "
    "object, or not_visible where it is hidden or out of frame.",
)
"""mm_olmo ``_SHORT_MVP_MULTI_BANK``."""

_HIDDEN_TEXT = {"out_of_frame": "out of frame", "occluded": "hidden", "not_visible": "not visible"}
"""mm_olmo ``_MVP_HIDDEN_TEXT``: a slot's text when the point is not visible."""

# -- CrossPoint (mm_olmo olmo/data/crosspoint_datasets.py) --------------------------------------

_CP_DATA_DIR = "multi_view_point_eval/eval/crosspoint/data"
"""CrossPoint image references are relative to this directory under ``data_root``."""
_CP_CLEAN_MAP = "crosspoint_refpt_v1/train_clean_map.json"
"""Red-dot frame -> unmarked frame (mm_olmo ``CP_REFPT_DIR``)."""
_CP_JSON_SENTENCE_RE = re.compile(r"\s*Output the coordinates in JSON format\.")
_CP_POINT_2D_RE = re.compile(
    r'"point_2d"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]'
)
_CP_REF_XY_RE = re.compile(r"\[\s*(\d+)\s*,\s*(\d+)\s*\]")
_CP_RED_DOT_INTRO = "A red point is marked on the first image. "
_CP_RED_DOT_REF = "the red dot in image 1"
_CP_PLACEHOLDER = "\x00POINT\x00"

_MVP_LINE_RE = re.compile(r"^Image (\d+): (.*)$")
_MVP_POINT_RE = re.compile(r'<point\s+x="(-?[\d.]+)"\s+y="(-?[\d.]+)"\s*>')


# -- paths ---------------------------------------------------------------------------------------


def rewrite_path(path: str, prefix_map: Sequence[Tuple[str, str]]) -> str:
    """``path`` with its first matching prefix in ``prefix_map`` replaced.

    :param path: An absolute image path as stored in the MVP jsonl.
    :param prefix_map: ``(old_prefix, new_prefix)`` pairs, tried in order.
    """
    for old, new in prefix_map:
        if path.startswith(old):
            return new + path[len(old) :]
    return path


def mvp_copied_tree_paths(dest_root: str = join(MMSFT_V4_DATA, "mvp")) -> Dict[str, Any]:
    """``data_root`` and ``path_prefix_map`` for a copy of the MVP data laid out as the copy
    manifest says: everything under ``/weka/oe-training-default/chrisk/`` copied to
    ``<dest_root>/chrisk/`` with its relative path kept.

    :param dest_root: Where the ``chrisk/`` tree was copied to.

    :returns: Keyword arguments for :class:`MultiViewPoint2DMixtureDatasetConfig` /
        :class:`MultiViewPointLegDatasetConfig`.
    """
    new = join(dest_root, "chrisk") + "/"
    return dict(
        data_root=new + MVP_HOME[len(CHRISK_ROOT) :],
        path_prefix_map=((CHRISK_ROOT, new),),
    )


# -- answers and prompts --------------------------------------------------------------------------


def parse_mvp_response(
    response: str, n_images: int
) -> List[Tuple[str, Optional[Tuple[float, float]]]]:
    """Parse a baked MVP answer into ``(kind, xy)`` per view, in file order.

    ``kind`` is ``"point"`` (``xy`` in 0-100 of that view) or one of ``"not_visible"``,
    ``"occluded"``, ``"out_of_frame"`` (``xy`` is ``None``).

    :raises ValueError: On a line outside the baked grammar or a view count other than
        ``n_images``.
    """
    out: Dict[int, Tuple[str, Optional[Tuple[float, float]]]] = {}
    for line in response.split("\n"):
        m = _MVP_LINE_RE.match(line)
        if not m:
            raise ValueError(f"MVP: unparsable answer line {line!r}")
        k, content = int(m.group(1)), m.group(2).strip()
        p = _MVP_POINT_RE.fullmatch(content)
        if p:
            out[k] = ("point", (float(p.group(1)), float(p.group(2))))
        elif content in _HIDDEN_TEXT:
            out[k] = (content, None)
        else:
            raise ValueError(f"MVP: unrecognized answer {content!r} in {line!r}")
    if sorted(out) != list(range(1, n_images + 1)):
        raise ValueError(f"MVP: answer views {sorted(out)} do not match {n_images} images")
    return [out[k] for k in range(1, n_images + 1)]


def mvp_point_tag(view: int, xy: Tuple[float, float], scale: float = 100.0) -> str:
    """One point on view ``view`` (1-based, as presented) as a Molmo2 text-point tag.

    :param view: The view's 1-based position in the example.
    :param xy: The point, in ``[0, scale]`` per axis.
    :param scale: ``100`` for MVP's percent coordinates.
    """
    return format_multi_image_points_tag(
        [(view, [(xy[0] / scale, xy[1] / scale)])], MVP_POINT_LABEL
    )


def _slot_answer(parsed: Sequence[Tuple[str, Optional[Tuple[float, float]]]]) -> str:
    """mm_olmo ``_mvp_slot_answer`` in text points: one line per view (presented order)."""
    lines = []
    for k, (kind, xy) in enumerate(parsed, start=1):
        if kind == "point":
            assert xy is not None
            lines.append(f"Image {k}: {mvp_point_tag(k, xy)}")
        else:
            lines.append(f"Image {k}: {_HIDDEN_TEXT[kind]}.")
    return "\n".join(lines)


def _permute(parsed: Sequence[Any], perm: Sequence[int]) -> List[Any]:
    """Views in presented order: position ``j`` holds original view ``perm[j]``."""
    return [parsed[i] for i in perm]


def _coords_prompt(n: int, ref: int, ref_xy: Tuple[float, float]) -> str:
    """mm_olmo ``_mvp_coords_query`` (short bank, slot 0) with the input point as a tag."""
    text = _COORDS_PROMPT_SLOT0.replace("Image 1", f"Image {ref}")
    return text.format(n=n, point=mvp_point_tag(ref, ref_xy))


def _join_expressions(texts: Sequence[str]) -> str:
    """mm_olmo ``join_mvp_expressions``: ``A and B`` / ``A, B and C``."""
    return texts[0] if len(texts) == 1 else f"{', '.join(texts[:-1])} and {texts[-1]}"


def _response_sha(image_urls: Sequence[str], response: str) -> str:
    """mm_olmo ``mvp_response_sha``: the key of a row in the expression sidecar."""
    return hashlib.sha256((json.dumps(list(image_urls)) + response).encode()).hexdigest()[:16]


# -- jsonl access --------------------------------------------------------------------------------

_SOURCE_RE = re.compile(rb'"source": "([^"]*)"')
_TUPLE_ID_RE = re.compile(rb'"tuple_id": "([^"]*)"')
_IMAGE_URLS_RE = re.compile(rb'"image_urls": (\[[^\]]*\])')
_N_NOT_VISIBLE_RE = re.compile(rb'"n_not_visible": (\d+)')


@dataclass
class _JsonlIndex:
    """Line offsets of a jsonl plus the fields the MVP legs filter and group on, read without
    parsing whole rows (the extra-point files are up to 1.6 GB)."""

    path: str
    starts: np.ndarray
    ends: np.ndarray
    sources: np.ndarray  # object array of str (or None)
    p6: np.ndarray  # bool
    nv: np.ndarray  # bool: the answer has a view that is not visible
    view_keys: np.ndarray  # S16 digest of the view tuple

    def __len__(self) -> int:
        return len(self.starts)

    def row(self, i: int) -> Dict[str, Any]:
        """Parse row ``i``."""
        with open(self.path, "rb") as f:
            f.seek(int(self.starts[i]))
            return json.loads(f.read(int(self.ends[i] - self.starts[i])))


@functools.lru_cache(maxsize=None)
def _scan_mvp_jsonl(path: str) -> _JsonlIndex:
    starts: List[int] = []
    ends: List[int] = []
    sources: List[Optional[str]] = []
    p6: List[bool] = []
    nv: List[bool] = []
    keys: List[bytes] = []
    interned: Dict[bytes, str] = {}
    pos = 0
    with open(path, "rb") as f:
        for line in f:
            end = pos + len(line.rstrip(b"\n"))
            if end > pos:
                starts.append(pos)
                ends.append(end)
                m = _SOURCE_RE.search(line)
                if m:
                    sources.append(interned.setdefault(m.group(1), m.group(1).decode()))
                else:
                    sources.append(None)
                t = _TUPLE_ID_RE.search(line)
                p6.append(bool(t and _P6_TUPLE_RE.search(t.group(1).decode())))
                n = _N_NOT_VISIBLE_RE.search(line)
                if n is None:
                    raise ValueError(f"{path}: row {len(starts) - 1} has no n_not_visible")
                nv.append(int(n.group(1)) > 0)
                u = _IMAGE_URLS_RE.search(line)
                if u is None:
                    raise ValueError(f"{path}: row {len(starts) - 1} has no image_urls")
                keys.append(hashlib.blake2b(u.group(1), digest_size=16).digest())
            pos += len(line)
    return _JsonlIndex(
        path=path,
        starts=np.asarray(starts, dtype=np.int64),
        ends=np.asarray(ends, dtype=np.int64),
        sources=np.asarray(sources, dtype=object),
        p6=np.asarray(p6, dtype=bool),
        nv=np.asarray(nv, dtype=bool),
        view_keys=np.asarray(keys, dtype="S16"),
    )


@functools.lru_cache(maxsize=None)
def _refexp_sidecar(path: str) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """mm_olmo ``_mvp_refexp``: records with an expression, by (tuple_id, response sha)."""
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("expression"):
                    out[(r["tuple_id"], r["response_sha"])] = dict(
                        expression=r["expression"], paraphrases=list(r.get("paraphrases") or [])
                    )
    return out


def _load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# -- one leg --------------------------------------------------------------------------------------


@dataclass
class _Common:
    """Fields shared by the MVP configs."""

    data_root: str = MVP_HOME
    """The MVP data directory (mm_olmo ``MVP_HOME``); leg files and CrossPoint images are read
    relative to it."""
    path_prefix_map: Tuple[Tuple[str, str], ...] = ()
    """``(old, new)`` prefixes rewritten in the absolute image paths of the jsonl files, for a
    copied tree (:func:`mvp_copied_tree_paths`). Empty: read the paths as stored."""
    max_crops: int = 8
    """Crop budget per view (Molmo3 stage 2: ``max_multi_image_crops=8``)."""
    max_images: int = 8
    """Most views per example (Molmo3 stage 2: ``max_images=8``); a row with more is refused, since
    dropping views would orphan their answer lines."""
    loss_token_weighting: str = "none"
    message_weight: Optional[float] = MVP_RELEASE_MESSAGE_WEIGHT
    """Per-token loss weight of the leg (a grouped example is further scaled by
    ``min(1, 1.5 / n)``)."""
    token_ids: Molmo2TokenIds = field(default_factory=Molmo2TokenIds)
    """Image token IDs of the selected language-model tokenizer (set by the mixture)."""
    message_format: SftMessageFormat = "olmo35"
    max_sequence_length: Optional[int] = None
    """Tail-truncate the built sequence to this many tokens."""
    seed: int = 0

    def _validate_common(self) -> None:
        validate_sft_message_format(self.message_format)
        if self.max_crops < 1:
            raise OLMoConfigurationError("max_crops must be at least 1")
        if self.max_images < 2:
            raise OLMoConfigurationError("max_images must be at least 2 (MVP rows are multi-view)")
        if self.message_weight is not None and self.message_weight <= 0:
            raise OLMoConfigurationError("message_weight must be positive")
        for pair in self.path_prefix_map:
            if len(pair) != 2 or not all(isinstance(p, str) and p for p in pair):
                raise OLMoConfigurationError(
                    f"path_prefix_map entries must be (old, new) prefixes, got {pair!r}"
                )


@dataclass
class MultiViewPointLegDatasetConfig(_Common, Config):
    """One release MVP 2-D leg (a key of :data:`MVP_2D_LEGS`)."""

    leg: str = "mvp_crosspoint"

    def validate(self):
        if self.leg not in MVP_2D_LEGS:
            raise OLMoConfigurationError(
                f"unknown MVP leg {self.leg!r}; expected one of {sorted(MVP_2D_LEGS)}"
            )
        self._validate_common()

    def build(self, tokenizer) -> "MultiViewPointLegDataset":
        self.validate()
        return MultiViewPointLegDataset(self, tokenizer)


class MultiViewPointLegDataset(EpochSeededExamples):
    """Map-style dataset over one MVP leg's examples (after filtering, grouping and ``nv_dup``)."""

    def __init__(self, config: Any, tokenizer, leg: Optional[str] = None):
        self.config = config
        self.tokenizer = tokenizer
        self.name = leg or config.leg
        self.leg = MVP_2D_LEGS[self.name]
        # Each example: list of (file index, row index) members.
        self._files: List[_JsonlIndex] = []
        self._rows: List[Dict[str, Any]] = []  # parsed rows of the small legs
        self._examples: List[List[Tuple[int, int]]] = []
        self._cp_clean_map: Dict[str, str] = {}
        self._refexp: Dict[Tuple[str, str], Dict[str, Any]] = {}
        kind = self.leg.kind
        if kind == "coords":
            self._init_coords()
        elif kind == "refexp":
            self._init_refexp()
        elif kind == "multi":
            self._init_multi()
        elif kind == "crosspoint":
            self._init_crosspoint()
        else:
            raise ValueError(f"unknown MVP leg kind {kind!r}")
        log.info("MVP leg %s: %d examples", self.name, len(self._examples))

    def _path(self, rel: str) -> str:
        return join(self.config.data_root, rel)

    def _image(self, path: str) -> str:
        return rewrite_path(path, self.config.path_prefix_map)

    # -- building --------------------------------------------------------------------------------

    def _init_coords(self) -> None:
        leg = self.leg
        files = [_scan_mvp_jsonl(self._path(leg.file))]
        if leg.extra_file:
            files.append(_scan_mvp_jsonl(self._path(leg.extra_file)))
        self._files = files
        members: List[Tuple[int, int]] = []
        for fi, index in enumerate(files):
            keep = np.ones(len(index), dtype=bool)
            if leg.source is not None:
                keep &= index.sources == leg.source
            if leg.p6_rows is not None:
                keep &= index.p6 == leg.p6_rows
            members.extend((fi, int(r)) for r in np.flatnonzero(keep))
        if not members:
            raise OLMoConfigurationError(f"MVP leg {self.name}: no rows")
        if leg.group_points:
            # mm_olmo `_group_mvp_rows`: same-view rows in file order, in chunks.
            by_key: Dict[bytes, List[Tuple[int, int]]] = {}
            for m in members:
                by_key.setdefault(bytes(files[m[0]].view_keys[m[1]]), []).append(m)
            examples = [
                idxs[s : s + leg.group_points]
                for idxs in by_key.values()
                for s in range(0, len(idxs), leg.group_points)
            ]
        else:
            examples = [[m] for m in members]
        self._examples = self._nv_dup(examples, lambda m: bool(files[m[0]].nv[m[1]]))

    def _nv_dup(self, examples: List[List[Any]], is_nv) -> List[List[Any]]:
        """mm_olmo ``_maybe_nv_dup``: append a seeded share of the not-visible examples again."""
        if not self.leg.nv_dup:
            return examples
        nv = [i for i, ex in enumerate(examples) if any(is_nv(m) for m in ex)]
        extra = np.random.RandomState(MVP_NV_DUP_SEED).choice(
            nv, int(round(self.leg.nv_dup * len(nv))), replace=False
        )
        return examples + [examples[i] for i in sorted(extra.tolist())]

    def _init_refexp(self) -> None:
        index = _scan_mvp_jsonl(self._path(self.leg.file))
        self._files = [index]
        self._refexp = _refexp_sidecar(self._path(f"refexp/{MVP_REFEXP_TAG}.jsonl"))
        keep = []
        for i in range(len(index)):
            row = index.row(i)
            if (str(row.get("tuple_id")), _response_sha(row["image_urls"], row["response"])) in (
                self._refexp
            ):
                keep.append(i)
        if not keep:
            raise OLMoConfigurationError(f"MVP leg {self.name}: no row has an expression")
        self._examples = [[(0, i)] for i in keep]

    def _init_multi(self) -> None:
        rows = [r for r in _load_jsonl(self._path(self.leg.file)) if r["leg"] == self.leg.multi_leg]
        if not rows:
            raise OLMoConfigurationError(f"MVP leg {self.name}: no rows for {self.leg.multi_leg}")
        self._rows = rows
        self._examples = [[(-1, i)] for i in range(len(rows))]

    def _init_crosspoint(self) -> None:
        with open(self._path(_CP_CLEAN_MAP)) as f:
            self._cp_clean_map = json.load(f)
        rows = []
        dropped = 0
        for r in _load_jsonl(self._path(self.leg.file)):
            if not r.get("images"):
                continue
            try:
                _crosspoint_text(r, self._cp_clean_map)
            except ValueError:
                dropped += 1
                continue
            rows.append(r)
        if dropped:
            log.warning("MVP leg %s: dropped %d rows with no usable reference", self.name, dropped)
        self._rows = rows
        self._examples = [[(-1, i)] for i in range(len(rows))]

    # -- formatting ------------------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._examples)

    def _member_row(self, member: Tuple[int, int]) -> Dict[str, Any]:
        fi, i = member
        return self._rows[i] if fi < 0 else self._files[fi].row(i)

    def format_example(
        self, i: int, rng: np.random.RandomState
    ) -> Tuple[List[str], List[Tuple[str, str]], float]:
        """Example ``i`` as ``(image paths, turns, weight multiplier)``: the views in presented
        order (paths rewritten), one ``(prompt, answer)`` per query, and the group's
        ``min(1, 1.5 / n)`` (1 for an ungrouped example)."""
        rows = [self._member_row(m) for m in self._examples[i]]
        kind = self.leg.kind
        if kind == "coords":
            return self._format_coords(rows, rng)
        if kind == "refexp":
            return self._format_refexp(rows[0], rng)
        if kind == "multi":
            return self._format_multi(rows[0], rng)
        return self._format_crosspoint(rows[0])

    def _check_views(self, n: int) -> None:
        if n > self.config.max_images:
            raise ValueError(
                f"MVP row has {n} views, more than max_images={self.config.max_images}"
            )

    def _format_coords(self, rows: List[Dict[str, Any]], rng):
        urls = list(rows[0]["image_urls"])
        if any(list(r["image_urls"]) != urls for r in rows):
            raise ValueError("MVP group mixes view tuples")
        n = len(urls)
        self._check_views(n)
        perm = rng.permutation(n).tolist()  # ref_shuffle: one view order for the whole group
        ref = perm.index(0) + 1
        turns = []
        for row in rows:
            parsed = parse_mvp_response(row["response"], row["n_images"])
            if len(parsed) != n:
                raise ValueError("MVP: n_images does not match image_urls")
            # mm_olmo `_mvp_ref_xy`: rows without `reference_dot_xy` take Image 1's answer.
            ref_xy: Any = row.get("reference_dot_xy") or parsed[0][1]
            if ref_xy is None:
                raise ValueError("MVP: the reference view has no point")
            turns.append(
                (
                    _coords_prompt(n, ref, (float(ref_xy[0]), float(ref_xy[1]))),
                    _slot_answer(_permute(parsed, perm)),
                )
            )
        weight = min(1.0, MVP_GROUP_WEIGHT / len(rows)) if self.leg.group_points else 1.0
        return [self._image(urls[j]) for j in perm], turns, weight

    def _format_refexp(self, row: Dict[str, Any], rng):
        urls = list(row["image_urls"])
        n = len(urls)
        self._check_views(n)
        perm = rng.permutation(n).tolist()
        ref = perm.index(0) + 1
        side = self._refexp[(str(row.get("tuple_id")), _response_sha(urls, row["response"]))]
        pool = [side["expression"]] + side["paraphrases"]
        expression = pool[rng.randint(len(pool))]
        prompt = _REFEXP_BANK[rng.randint(len(_REFEXP_BANK))].format(
            n=n, ref=ref, expression=expression
        )
        answer = _slot_answer(_permute(parse_mvp_response(row["response"], n), perm))
        return [self._image(urls[j]) for j in perm], [(prompt, answer)], 1.0

    def _format_multi(self, row: Dict[str, Any], rng):
        members = [row["members"][j] for j in rng.permutation(len(row["members"]))]
        urls = list(members[0]["image_urls"])
        if any(list(m["image_urls"]) != urls for m in members):
            raise ValueError(f"MVP multi record {row.get('id')} mixes view tuples")
        n = len(urls)
        self._check_views(n)
        perm = rng.permutation(n).tolist()
        blocks = [
            _slot_answer(_permute(parse_mvp_response(m["response"], n), perm)) for m in members
        ]
        answer = (
            blocks[0]
            if len(blocks) == 1
            else "\n".join(f"Object {k + 1}:\n{b}" for k, b in enumerate(blocks))
        )
        expression = _join_expressions(
            [m["expressions"][rng.randint(len(m["expressions"]))] for m in members]
        )
        ref = perm.index(0) + 1
        prompt = _MULTI_BANK[rng.randint(len(_MULTI_BANK))].format(
            n=n, ref=ref, expression=expression
        )
        return [self._image(urls[j]) for j in perm], [(prompt, answer)], 1.0

    def _format_crosspoint(self, row: Dict[str, Any]):
        """mm_olmo ``CrossPointSftConfig(structured=True, json_prompt=False, verified2=True,
        ref_point=True)``, the point groundings rendered as text."""
        cp_dir = join(self.config.data_root, _CP_DATA_DIR)
        rels, prompt, answer, ref_px = _crosspoint_text(row, self._cp_clean_map)
        paths = [join(cp_dir, r) for r in rels]
        if "point_2d" not in answer:
            return paths, [(prompt, answer)], 1.0
        # Pixel coordinates need the image sizes: the answer points into the last image, the
        # reference into the (unmarked) first.
        sizes = [_image_size(p) for p in paths]
        if ref_px is not None:
            w, h = sizes[0]
            prompt = prompt.replace(
                _CP_PLACEHOLDER, mvp_point_tag(1, (ref_px[0] / w, ref_px[1] / h), scale=1.0)
            )
        m = _CP_POINT_2D_RE.search(answer)
        assert m is not None
        w, h = sizes[-1]
        tag = mvp_point_tag(len(paths), (float(m.group(1)) / w, float(m.group(2)) / h), scale=1.0)
        text = _CP_POINT_2D_RE.sub(_CP_PLACEHOLDER, answer, count=1)
        text = re.sub(r"\{\s*" + re.escape(_CP_PLACEHOLDER) + r"\s*\}", _CP_PLACEHOLDER, text)
        return paths, [(prompt, text.strip().replace(_CP_PLACEHOLDER, tag))], 1.0

    # -- encoding --------------------------------------------------------------------------------

    def __getitem__(self, i: int) -> Dict[str, np.ndarray]:
        return self._build(i)

    def _build(self, i: int, epoch: Optional[int] = None) -> Dict[str, np.ndarray]:
        rng = self.epoch_rng(i, epoch)
        return encode_mvp_example(self, *self.format_example(i, rng), rng)


def _image_size(path: str) -> Tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return im.size


def _crosspoint_text(
    row: Dict[str, Any], clean_map: Mapping[str, str]
) -> Tuple[List[str], str, str, Optional[Tuple[float, float]]]:
    """A CrossPoint row's image references, prompt, raw answer and (correspondence pointing
    rows) reference pixel; the prompt holds :data:`_CP_PLACEHOLDER` where the reference point
    goes. Mirrors mm_olmo ``CrossPointSftConfig.format_example`` / ``_ref_as_point``.

    :raises ValueError: If a correspondence pointing row cannot be given its reference point.
    """
    rels = list(row["images"])
    user = next(m["content"] for m in row["messages"] if m["role"] == "user")
    answer = next(m["content"] for m in row["messages"] if m["role"] == "assistant")
    prompt = user.replace("<image>", "").lstrip("\n").strip()
    if "point_2d" not in answer:
        return rels, prompt, answer, None
    if not _CP_POINT_2D_RE.search(answer):
        raise ValueError(f"CrossPoint: no point_2d in {answer!r}")
    prompt = _CP_JSON_SENTENCE_RE.sub("", prompt).strip()
    if row["type"] != "cross_correspondence":
        return rels, prompt, answer, None
    x, y = row["point1"]
    if "/visual_image/" in rels[0]:
        if rels[0] not in clean_map:
            raise ValueError(f"CrossPoint: no unmarked frame for {rels[0]}")
        rels[0] = clean_map[rels[0]]
        if prompt.count(_CP_RED_DOT_INTRO) != 1 or prompt.count(_CP_RED_DOT_REF) != 1:
            raise ValueError(f"CrossPoint: not a red-dot correspondence prompt: {prompt!r}")
        prompt = prompt.replace(_CP_RED_DOT_INTRO, "").replace(
            _CP_RED_DOT_REF, f"the point {_CP_PLACEHOLDER} in image 1"
        )
    else:
        m = _CP_REF_XY_RE.search(prompt)
        if (
            m is None
            or [int(m.group(1)), int(m.group(2))] != [x, y]
            or _CP_REF_XY_RE.search(prompt, m.end())
        ):
            raise ValueError(f"CrossPoint: no single [x, y] == point1 in {prompt!r}")
        prompt = prompt[: m.start()] + _CP_PLACEHOLDER + prompt[m.end() :]
    return rels, prompt, answer, (float(x), float(y))


def encode_mvp_example(
    dataset: Any,
    paths: Sequence[str],
    turns: Sequence[Tuple[str, str]],
    weight: float,
    rng: np.random.RandomState,
) -> Dict[str, np.ndarray]:
    """Encode a formatted MVP example with ``dataset.config``'s layout and crop budget."""
    from PIL import Image

    cfg = dataset.config
    images = [Image.open(p).convert("RGB") for p in paths]
    message_weight = cfg.message_weight
    if weight != 1.0:
        message_weight = weight * (1.0 if message_weight is None else message_weight)
    seq = encode_sft_example(
        dataset.tokenizer,
        images,
        [[t] for t in turns],
        max_crops=cfg.max_crops,
        max_images=cfg.max_images,
        loss_token_weighting=cfg.loss_token_weighting,
        message_weight=message_weight,
        shuffle_rng=rng,
        token_ids=cfg.token_ids,
        message_format=cfg.message_format,
    )
    return truncate_for_format(seq, cfg.max_sequence_length, cfg.token_ids, cfg.message_format)


# -- the 2-D legs as one source -------------------------------------------------------------------


@dataclass
class MultiViewPoint2DMixtureDatasetConfig(_Common, Config):
    """The release MVP 2-D legs as one source (v4's ``mvp_2d``), each leg at its release share.

    The dataset's index is a fixed interleaving of slots, each leg holding slots in proportion to
    its weight, so drawing the source's examples uniformly draws the legs at the release
    proportions. A leg's slots walk a seeded permutation of its examples, advancing by the leg's
    slot count each epoch, so a leg with fewer slots than examples rotates through all of them.
    """

    legs: Tuple[str, ...] = tuple(MVP_2D_LEGS)
    """The legs to include (default: every 2-D leg)."""
    leg_weights: Optional[Dict[str, float]] = None
    """Relative example weight of each leg; ``None``: :data:`MVP_RELEASE_LEG_EXAMPLES`."""
    virtual_length: Optional[int] = None
    """Slots in the index; ``None``: the legs' total example count."""

    def resolved_leg_weights(self) -> Dict[str, float]:
        """The weight of each included leg."""
        return {leg: float(self._weights()[leg]) for leg in self.legs}

    def _weights(self) -> Mapping[str, float]:
        if self.leg_weights is None:
            return {k: float(v) for k, v in MVP_RELEASE_LEG_EXAMPLES.items()}
        return self.leg_weights

    def validate(self):
        self._validate_common()
        if not self.legs:
            raise OLMoConfigurationError("legs must name at least one MVP leg")
        unknown = [leg for leg in self.legs if leg not in MVP_2D_LEGS]
        if unknown:
            raise OLMoConfigurationError(f"unknown MVP legs {unknown}")
        if len(set(self.legs)) != len(self.legs):
            raise OLMoConfigurationError(f"legs has duplicates: {self.legs}")
        weights = self._weights()
        missing = [leg for leg in self.legs if leg not in weights]
        if missing:
            raise OLMoConfigurationError(f"leg_weights has no weight for {missing}")
        if any(weights[leg] <= 0 for leg in self.legs):
            raise OLMoConfigurationError("leg weights must be positive")
        if self.virtual_length is not None and self.virtual_length < len(self.legs):
            raise OLMoConfigurationError("virtual_length must give every leg a slot")

    def build(self, tokenizer) -> "MultiViewPoint2DMixtureDataset":
        self.validate()
        return MultiViewPoint2DMixtureDataset(self, tokenizer)


def _allocate_slots(weights: Sequence[float], total: int) -> np.ndarray:
    """Largest-remainder split of ``total`` slots by ``weights``; a leg rounded to no slot gets
    one, taken from the largest leg."""
    w = np.asarray(weights, dtype=np.float64)
    exact = w / w.sum() * total
    counts = np.floor(exact).astype(np.int64)
    rest = total - int(counts.sum())
    counts[np.argsort(-(exact - counts), kind="stable")[:rest]] += 1
    for k in np.flatnonzero(counts == 0):
        counts[int(np.argmax(counts))] -= 1
        counts[k] = 1
    return counts


class MultiViewPoint2DMixtureDataset(EpochSeededExamples):
    """Map-style dataset over the slots of :class:`MultiViewPoint2DMixtureDatasetConfig`."""

    def __init__(self, config: MultiViewPoint2DMixtureDatasetConfig, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self.legs = [MultiViewPointLegDataset(config, tokenizer, leg=name) for name in config.legs]
        weights = config.resolved_leg_weights()
        total = config.virtual_length or sum(len(d) for d in self.legs)
        self.slots = _allocate_slots([weights[d.name] for d in self.legs], total)
        rng = np.random.RandomState(config.seed)
        slot_leg = np.repeat(np.arange(len(self.legs)), self.slots)
        rng.shuffle(slot_leg)
        self._slot_leg = slot_leg
        self._slot_pos = np.empty(total, dtype=np.int64)
        for k in range(len(self.legs)):
            where = np.flatnonzero(slot_leg == k)
            self._slot_pos[where] = np.arange(len(where))
        self._leg_perm = [rng.permutation(len(d)) for d in self.legs]
        for d, s in zip(self.legs, self.slots):
            log.info("MVP 2-D mixture: leg %s, %d slots over %d examples", d.name, s, len(d))

    def __len__(self) -> int:
        return len(self._slot_leg)

    def locate(self, i: int, epoch: Optional[int] = None) -> Tuple[int, int]:
        """The ``(leg position, leg example)`` slot ``i`` holds at ``epoch``."""
        k = int(self._slot_leg[i])
        n = len(self._leg_perm[k])
        j = int(self._slot_pos[i]) + self.resolve_epoch(epoch) * int(self.slots[k])
        return k, int(self._leg_perm[k][j % n])

    def format_example(
        self, i: int, rng: np.random.RandomState, epoch: Optional[int] = None
    ) -> Tuple[List[str], List[Tuple[str, str]], float]:
        """Slot ``i`` formatted by its leg (see :meth:`MultiViewPointLegDataset.format_example`)."""
        k, j = self.locate(i, epoch)
        return self.legs[k].format_example(j, rng)

    def __getitem__(self, i: int) -> Dict[str, np.ndarray]:
        return self._build(i)

    def _build(self, i: int, epoch: Optional[int] = None) -> Dict[str, np.ndarray]:
        rng = self.epoch_rng(i, epoch)
        return encode_mvp_example(self, *self.format_example(i, rng, epoch), rng)
