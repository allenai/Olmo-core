"""Embodied-reasoning (ER) sources of the Molmo3 stage-2 release, for the Olmo 3.5 SFT mixture.

Ports the ``er_v8`` legs that multimodal SFT stage-2 v4 keeps (mm_olmo ``launch_scripts/sft_er.py``
``er_v8`` = ``er_v6nvcall3_v9c6_dpmcq13_ptprompt_ynmc_fit80x0.6``, with the stage-2 overrides of
``train_molmo3_stage2.py`` ``_er``), one config per v4 source key:

=====================  ================================  ==========================================
v4 key                 config                            mm_olmo legs
=====================  ================================  ==========================================
``er_robopoint``       :class:`ErRoboPointDatasetConfig`  ``robopoint_native_point``
``er_refspatial``      :class:`ErRefSpatialDatasetConfig` ``refspatial_sft_{2d_reasoning,
                                                         3d_reasoning,3d_vacant,simulator}_ptok``
``er_spatial_qa``      :class:`ErSpatialQaDatasetConfig`  ``sat_train``, ``sensenova_si_yesno_mc``,
                                                         ``embspatial_sft``
``er_traces``          :class:`ErTracesDatasetConfig`     ``{droid,oxe,hoi4d}_trace_native``
``er_fit_yesno``       :class:`ErFitYesNoDatasetConfig`   ``refspatial_fit_yesno_y80``
``er_dopoints_mcq``    :class:`DoPointsMcqDatasetConfig`  ``dopoints_mcq_v013``
=====================  ================================  ==========================================

**Rows.** Every leg reads the same rows as the release: the ``er_v8`` row subsets
(``RandomSubsetConfig(seed=20260923)``, :data:`ER_SUBSET_SEED`; the source's row count is pinned
and a mismatch is an error) and the stage-2 yes/no redraw to half yes on RefSpatial
``3d_reasoning`` and SAT (``YesNoBalanceConfig(seed=20261022)``, :data:`ER_YESNO_SEED`), computed
with the same permutations, so the kept and redrawn row indices are mm_olmo's. A config with
several legs is one dataset whose index space gives each leg its ``er_v8`` draw count
(:data:`ER_V8_DRAWS`), so sampling it uniformly reproduces the release's leg proportions and the
v4 builder needs a single share for it.

**Answers.** Molmo3 trains the pointing legs with its native point tokens. Here every point is
rendered in the Molmo2 text-point format the other OLMo-core pointing loaders emit
(:func:`~olmo_core.data.multimodal.grounding.format_points_tag`, 0-1000 grid):

* RoboPoint and the RefSpatial tuple turns: ``<points coords="1 1 XXX YYY ...">label</points>``
  with the short label mm_olmo derives (``robopoint_label`` / ``refspatial_label``), behind the
  release's ``"Point to ..."`` prompt (``point_prompt=True``); RoboPoint keeps one random target
  point (``max_points=1``).
* RefSpatial ``text_points=True``: every [0, 1] ``(x, y)`` written into a question or a prose
  answer becomes a one-point tag ``<points coords="1 1 XXX YYY"></points>``. mm_olmo's point
  carries no label (Molmo2 would render an unclosed tag); the tag is closed with an empty label
  so the stock ``<points ...>...</points>`` parsers read it.
* Traces: one tag holding the waypoints **in trajectory order** (point ids follow the order,
  no sort), labelled with the task instruction.

Multiple-choice legs go through :class:`~olmo_core.data.multimodal.sft_formatter.SftFormatter`'s
``options`` / ``answer_idx`` path (``a_okvqa_mc`` for one image, ``mantis_instruct_mc`` for
several), the same templating (:mod:`~olmo_core.data.multimodal.multiple_choice_templates`) as the
academic ``a_okvqa_mc`` source. DoPoints-MCQ keeps the release's ERQA surface instead: choices
inline in the question and a bare letter as the answer.

**Data.** Read from the release's Weka locations (:data:`ER_DATA_ROOT`, the ``ER_DATA_DIR`` symlink
farm of the release job spec, and :data:`DOPOINTS_MCQ_ROOT`); every config takes the root as a
field so a copied tree laid out the same way can be used instead.

**Contamination.** FSD (``fsd_free_point``, ``fsd_trace``: VABench-P/V in-domain) and VST
(CC-BY-NC) are not ported, by owner decision; ``bridge`` traces are refused because ``oxe`` is a
strict superset of them. DoPoints-MCQ reads only its ``train`` split and refuses rows whose id or
image is in the release's ``eval`` split. EmbSpatial-SFT shares no frame with EmbSpatial-Bench,
but its Matterport3D third is in-domain for that benchmark.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import string
from dataclasses import dataclass, field
from os.path import join
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from olmo_core.config import Config
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from .grounding import _scale_point, format_points_tag
from .message_sequence import encode_sft_example
from .pixmo_points import (
    AnnotationSampling,
    _validate_annotation_sampling,
    select_annotation,
)
from .sft_common import (
    EpochSeededExamples,
    SftMessageFormat,
    truncate_for_format,
    validate_sft_message_format,
)
from .sft_formatter import SftFormatter

__all__ = [
    "ER_DATA_ROOT",
    "DOPOINTS_MCQ_ROOT",
    "ER_SUBSET_SEED",
    "ER_YESNO_SEED",
    "ER_V8_DRAWS",
    "ER_V8_ROWS",
    "ErRoboPointDatasetConfig",
    "ErRefSpatialDatasetConfig",
    "ErSpatialQaDatasetConfig",
    "ErTracesDatasetConfig",
    "ErFitYesNoDatasetConfig",
    "DoPointsMcqDatasetConfig",
    "ErDataset",
    "point_to_request",
    "robopoint_label",
    "refspatial_label",
    "text_points_to_tags",
    "format_ordered_points_tag",
    "random_subset_indices",
    "balanced_positions",
]

log = logging.getLogger(__name__)

#: The release's ``ER_DATA_DIR`` (job spec of the Molmo3 stage-2 runs): ``torch_datasets/`` holds
#: the converted Arrow sources, ``spatial_data/`` the raw media. Both are symlink farms into
#: jaehyeons/, jasonr/ and suhwanc/ trees; a copy must dereference them.
ER_DATA_ROOT = "/weka/oe-training-default/jaehyeons/er-data"
#: mm_olmo's ``DEFAULT_DOPOINTS_MCQ_HOME``: ``<version>/{train,eval}/{questions.json,images/}``.
DOPOINTS_MCQ_ROOT = "/weka/oe-training-default/suhwanc/datasets/dopoint-mcq"

#: ``sft_er.ER_SUBSET_SEED``: the permutation seed of every ``er_v8`` row subset.
ER_SUBSET_SEED = 20260923
#: ``train_molmo3_stage2.ER_YESNO_SEED``: the seed of the stage-2 yes/no redraw.
ER_YESNO_SEED = 20261022
#: ``RefSpatialFitYesNoConfig.seed``: the seed of the fit leg's own yes-rate redraw.
ER_FIT_YESNO_SEED = 20261101

#: ``er_v8`` rows per leg: (rows in the source's train split, rows kept by the subset).
ER_V8_ROWS: Dict[str, Tuple[int, int]] = {
    "robopoint": (664_530, 664_530),
    "refspatial_2d_reasoning": (460_145, 388_755),
    "refspatial_3d_reasoning": (351_385, 339_719),
    "refspatial_3d_vacant": (231_042, 231_042),
    "refspatial_simulator": (245_414, 245_414),
    "sat_train": (170_336, 117_448),
    "sensenova_si_yesno_mc": (49_645, 49_645),
    "embspatial_sft": (24_453, 24_453),
    "droid_trace": (12_669, 12_669),
    "oxe_trace": (41_024, 41_024),
    "hoi4d_trace": (12_365, 12_365),
    "refspatial_fit_yesno_y80": (77_253, 77_253),
    "dopoints_mcq_v013": (2_880, 2_880),
}

#: ``er_v8`` draws per leg (``sft_er.ER_SUBSET_QUOTAS["er_v6nvcall3_v9c6"]`` plus the DoPoints and
#: fit groups). Only the ratios inside one config matter: they set its legs' proportions.
ER_V8_DRAWS: Dict[str, int] = {
    "robopoint": 1_265_954,
    "refspatial_2d_reasoning": 388_755,
    "refspatial_3d_reasoning": 339_719,
    "refspatial_3d_vacant": 231_042,
    "refspatial_simulator": 245_414,
    "sat_train": 117_448,
    "sensenova_si_yesno_mc": 49_645,
    "embspatial_sft": 24_453,
    "droid_trace": 45_648,
    "oxe_trace": 82_142,
    "hoi4d_trace": 45_096,
    "refspatial_fit_yesno_y80": 46_352,
    "dopoints_mcq_v013": 17_280,
}

#: Legs redrawn to half yes by stage 2 (``ER_YESNO_LEGS`` minus ``sensenova_si_yesno``, which
#: release_stage2 excludes).
ER_YESNO_BALANCED = ("refspatial_3d_reasoning", "sat_train")

_TORCH = "torch_datasets"
_SPATIAL_SFT = join(_TORCH, "spatial_sft")
_SPATIAL_RAW = "spatial_data"


# ---------------------------------------------------------------------------
# Point rendering (Molmo2 text points)
# ---------------------------------------------------------------------------


def format_ordered_points_tag(points_norm: Sequence[Sequence[float]], label: str) -> str:
    """A Molmo2 ``<points>`` tag that keeps the points in the given order.

    :func:`~olmo_core.data.multimodal.grounding.format_points_tag` sorts points by ``(x, y)``,
    which would destroy a trajectory; here point ``k`` is the ``k``-th waypoint.

    :param points_norm: ``(N, 2)`` normalized ``(x, y)`` in [0, 1], in trajectory order.
    :param label: Text inside the tag.

    :returns: ``<points coords="1 1 XXX YYY 2 XXX YYY ...">label</points>``.

    :raises ValueError: If there are no points.
    """
    pts = [_scale_point(x, y) for x, y in points_norm]
    if not pts:
        raise ValueError("a trace needs at least one point")
    body = " ".join(f"{i} {x:03d} {y:03d}" for i, (x, y) in enumerate(pts, start=1))
    return f'<points coords="1 {body}">{label}</points>'


# A [0, 1] point written into a question or a prose answer, e.g. "point (0.243, 0.392)"
# (mm_olmo ``er_spatial_datasets._TEXT_POINT_RE``).
_TEXT_POINT_RE = re.compile(
    r"\(\s*(-?(?:0?\.\d+|[01](?:\.0+)?))\s*,\s*(-?(?:0?\.\d+|[01](?:\.0+)?))\s*\)"
)


def text_points_to_tags(text: str) -> str:
    """Replace every [0, 1] ``(x, y)`` in ``text`` by a one-point Molmo2 tag.

    The text-form twin of mm_olmo's ``_text_points_as_groundings`` (RefSpatial
    ``text_points=True``): ``"point (0.243, 0.392)"`` becomes
    ``'point <points coords="1 1 243 392"></points>'``. The point has no label in mm_olmo; the tag
    is closed with an empty one.
    """

    def to_tag(m: re.Match) -> str:
        x, y = np.clip([float(m.group(1)), float(m.group(2))], 0, 1)
        return format_points_tag([(float(x), float(y))], "")

    return _TEXT_POINT_RE.sub(to_tag, text)


# ---------------------------------------------------------------------------
# Prompt rewriting and labels (verbatim ports of mm_olmo er_sft_datasets / er_spatial_datasets)
# ---------------------------------------------------------------------------

_POINT_RE = re.compile(r"\(\s*([0-9]*\.?[0-9]+)\s*,\s*([0-9]*\.?[0-9]+)\s*\)")
_FORMAT_INSTRUCTION_RE = re.compile(
    r"\s*Your answer should be formatted.*$", re.IGNORECASE | re.DOTALL
)
_RP_VERB_RE = re.compile(
    r"^(?:please\s+)?(?:locate|pinpoint|determine|select|spot|find|identify|mark|"
    r"recognize|specify|point\s+out|point\s+to|indicate|highlight|detect|choose|pick)\s+"
    r"(?:and\s+(?:mark|identify|pinpoint|indicate|highlight|select)\s+)?",
    re.IGNORECASE,
)
_RP_QUANT_RE = re.compile(
    r"^(?:(?:one\s+or\s+more|one\s+or\s+several|several|a\s+few|some|any\s+number\s+of|"
    r"any|multiple|a\s+couple\s+of|one|a|an|the)\s+)?(?:specific\s+|particular\s+)?"
    r"(?:spots?|points?|locations?|places?|positions?)\s+"
    r"(?:(?:that\s+(?:is|are)\s+)?(?:located|situated|positioned|found|lying)\s+)?"
    r"(?:on|upon|within|inside|in|at|of|onto|across|to)\s+",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_DOUBLED_ARTICLE_RE = re.compile(r"\b(the|a|an)\s+\1\b", re.IGNORECASE)
_ASK_LOCATION_RE = re.compile(
    r"^(?:please\s+)?(?:"
    r"what\s+is\s+the\s+(?:2d\s+|exact\s+)?(?:location|position|coordinates?)\s+of|"
    r"give\s+me\s+the\s+(?:2d\s+)?(?:location|position|coordinates?)\s+of|"
    r"where\s+(?:is|are|can\s+i\s+find)|"
    r"cho(?:o)?se\s+the\s+(?:point|location|position)\s+of|"
    r"can\s+you\s+(?:find|locate|point\s+to|point\s+out|identify|show\s+me))\s+",
    re.IGNORECASE,
)
_PERSPECTIVE_RE = re.compile(
    r"^(from\s+(?:a\s+real-world|the\s+image's|the\s+camera's|the\s+viewer's)\s+"
    r"perspective,\s*)",
    re.IGNORECASE,
)
_PROVIDE_COORDS_RE = re.compile(
    r"(?:\s*,?\s*and\s+|\s*please\s+)provide\s+(?:its|the|their)\s+(?:2d\s+)?" r"coordinates\s*\.?",
    re.IGNORECASE,
)
_AND_VERB_RE = re.compile(
    r"^and\s+(?:point\s+out|point\s+to|"
    r"\w+(?=\s+(?:one\s+or\s+(?:more|several|multiple)|several|a\s+few|some|any|multiple|"
    r"a\s+couple\s+of|a|an|the)\s))\s+",
    re.IGNORECASE,
)


def _tidy_label(label: str) -> str:
    """mm_olmo ``tidy_label``: trim punctuation, collapse "the the", drop a leading "the "."""
    label = _DOUBLED_ARTICLE_RE.sub(r"\1", label.strip()).strip(" .!?,;:")
    label = re.sub(r"^the\s+", "", label, flags=re.IGNORECASE)
    return label.strip()


def point_to_request(question: str) -> str:
    """Restate a location request as ``"Point to ..."`` (mm_olmo ``point_to_request``).

    Every sentence that opens with a locate verb or asks for a location becomes
    ``"Point to X."``, its quantifier dropped and the referring expression kept; a RefSpatial
    frame-of-reference prefix stays in front, other sentences are kept, and a sentence repeated
    by the rewrite is kept once. Strip the answer-format directive first.

    :param question: The directive-free question.

    :returns: The restated question.
    """
    text = _PROVIDE_COORDS_RE.sub(" ", question).strip()
    text = _DOUBLED_ARTICLE_RE.sub(r"\1", text)
    out: List[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        pm = _PERSPECTIVE_RE.match(sentence)
        prefix = pm.group(1) if pm else ""
        body = sentence[len(prefix) :]
        m = _ASK_LOCATION_RE.match(body) or _RP_VERB_RE.match(body)
        if m:
            rest = _AND_VERB_RE.sub("", body[m.end() :].lstrip(), count=1)
            rest = _RP_QUANT_RE.sub("", rest, count=1).strip()
            rest = rest.rstrip(" ?.!")
            if rest:
                lead = "point to " if prefix else "Point to "
                sentence = f"{prefix}{lead}{rest}."
        if not out or sentence != out[-1]:
            out.append(sentence)
    return " ".join(out)


def robopoint_label(question: str) -> str:
    """The relational phrase after RoboPoint's locate verb (mm_olmo ``robopoint_label``).

    :param question: The raw RoboPoint question.

    :returns: e.g. ``"another item next to the one that is highlighted"``; the whole question when
        no sentence opens with a known verb.
    """
    sentences = [s for s in _SENTENCE_SPLIT_RE.split(question.strip()) if s.strip()]
    for sentence in reversed(sentences):
        m = _RP_VERB_RE.match(sentence.strip())
        if not m:
            continue
        rest = sentence.strip()[m.end() :]
        rest = _RP_QUANT_RE.sub("", rest, count=1)
        rest = _tidy_label(rest)
        if rest:
            return rest
    return _tidy_label(question) or question.strip()


_RS_DIRECTIVE_TAIL_RE = re.compile(
    r"\s*(?:Please\s+)?(?:provide|give)\s+(?:me\s+)?its\s+2D\s+coordinates?\.?", re.IGNORECASE
)
_RS_AND_PROVIDE_RE = re.compile(r"\s*and\s+provide\s+its\s+2D\s+coordinates?", re.IGNORECASE)
_RS_PERSPECTIVE_RE = re.compile(
    r"^(?:From\s+(?:the\s+image's|a\s+real-world|the\s+camera's|the\s+viewer's)\s+perspective,?\s*"
    r"|In\s+the\s+image,?\s*|Within\s+the\s+image,?\s*)",
    re.IGNORECASE,
)
_RS_CONTEXT_RE = re.compile(r"^there\s+(?:is|are)\s+", re.IGNORECASE)
_RS_LEAD_RE = re.compile(
    r"^(?:please\s+)?(?:can\s+you\s+|could\s+you\s+|would\s+you\s+)?"
    r"(?:what\s+is\s+the\s+(?:2d\s+)?(?:location|position|coordinates?)\s+of"
    r"|where\s+is|where\s+can\s+i\s+find|where\s+would\s+i\s+find|where\s+are"
    r"|give\s+me\s+the\s+(?:2d\s+)?(?:location|position)\s+of"
    r"|tell\s+me\s+the\s+(?:2d\s+)?(?:location|position)\s+of"
    r"|show\s+me|locate|pinpoint|find|identify|select|choose|chose|point\s+out|point\s+to"
    r"|point|detect|mark|highlight|spot|determine|recognize|specify|indicate|which)\s+",
    re.IGNORECASE,
)
_RS_QUANT_RE = re.compile(
    r"^(?:(?:one\s+or\s+more|one\s+or\s+several|several|a\s+few|some|any\s+number\s+of|any|"
    r"multiple|a\s+couple\s+of|one|a|an|the)\s+)?(?:specific\s+)?"
    r"(?:spots?|points?|locations?|places?|positions?|coordinates?)\s+"
    r"(?:(?:that\s+(?:is|are)\s+)?(?:located|situated|positioned|lying)\s+)?"
    r"(?:on|upon|within|inside|in|at|of|onto|to)\s+",
    re.IGNORECASE,
)
_RS_ALL_OCC_RE = re.compile(r"^(?:all\s+occurrences\s+of|all|any)\s+", re.IGNORECASE)
_RS_TRAIL_RE = re.compile(
    r"(?:,?\s*in\s+(?:the|this)\s+(?:image|picture|photo)|\s+is\s+located|\s+located)?"
    r"\s*[?.!]*\s*$",
    re.IGNORECASE,
)
_RS_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.?!])\s*(?=[A-Z])")
_RS_PRONOUN_RE = re.compile(r"^(?:it|them|this|that|these|those)\b", re.IGNORECASE)


def _refspatial_label_from_sentence(sentence: str) -> Optional[str]:
    s = _RS_PERSPECTIVE_RE.sub("", sentence.strip())
    m = _RS_LEAD_RE.match(s)
    if not m:
        return None
    rest = s[m.end() :]
    m = _RS_LEAD_RE.match(rest)
    if m:
        rest = rest[m.end() :]
    rest = _RS_QUANT_RE.sub("", rest, count=1)
    rest = _RS_ALL_OCC_RE.sub("", rest, count=1)
    rest = _RS_TRAIL_RE.sub("", rest, count=1)
    return _tidy_label(rest) or None


def refspatial_label(question: str) -> str:
    """The referent of a RefSpatial tuple-turn question (mm_olmo ``refspatial_label``).

    :param question: The question, directive included or not.

    :returns: e.g. ``"transparent glass at upper center"``; the directive-free question when no
        sentence opens with a known lead.
    """
    q = _FORMAT_INSTRUCTION_RE.sub("", question).strip()
    q = _RS_AND_PROVIDE_RE.sub("", q)
    q = _RS_DIRECTIVE_TAIL_RE.sub("", q).strip()
    sentences = [s.strip() for s in _RS_SENTENCE_SPLIT_RE.split(q) if s.strip()]
    context = None
    for sentence in sentences:
        bare = _RS_PERSPECTIVE_RE.sub("", sentence)
        if _RS_CONTEXT_RE.match(bare):
            context = _tidy_label(_RS_CONTEXT_RE.sub("", bare, count=1))
            continue
        label = _refspatial_label_from_sentence(sentence)
        if label and _RS_PRONOUN_RE.match(label) and context:
            return context
        if label:
            return label
    if context:
        return context
    return _tidy_label(q) or q


_IMAGE_TOKEN_RE = re.compile(r"(<image>|<\|image_pad\|>|<\|vision_start\|>|<\|vision_end\|>)\s*")
_FRAMES_PREFIX_RE = re.compile(r"^These are frames of a video\.\s*", re.MULTILINE)
_SIGNED_TUPLE_ONLY_RE = re.compile(r"^\s*\[\s*(\(\s*-?[0-9.]+\s*,\s*-?[0-9.]+\s*\)\s*,?\s*)+\]\s*$")
_SIGNED_POINT_RE = re.compile(r"\(\s*(-?[0-9]*\.?[0-9]+)\s*,\s*(-?[0-9]*\.?[0-9]+)\s*\)")


def _clean_question(question: str) -> str:
    question = _IMAGE_TOKEN_RE.sub("", question)
    question = _FRAMES_PREFIX_RE.sub("", question)
    return question.strip()


def _pointing_message(question: str, points: np.ndarray, label: str) -> Dict[str, Any]:
    """A ``pointing`` message the formatter renders as a Molmo2 ``<points>`` tag (mm_olmo
    ``native_pointing_message``): the question verbatim, the label kept in case."""
    points = np.clip(np.asarray(points, dtype=np.float64).reshape(-1, 2), 0, 1)
    if len(points) == 0:
        raise ValueError("a pointing message needs at least one point")
    label = (label or "").strip()
    if not label:
        raise ValueError("a pointing message needs a non-empty label")
    return dict(
        question=question, label_cased=label, points=points, point_scale=1, style="pointing"
    )


def refspatial_turn_message(question: str, answer: str) -> Dict[str, Any]:
    """One RefSpatial turn as stage 2 trains it (mm_olmo ``_tuple_answer_message`` with
    ``native_points``, ``point_prompt`` and ``text_points`` on, one image).

    A tuple-only answer becomes a ``pointing`` message: the request restated as
    ``"Point to ..."`` (directive dropped), the referent as label. Any other turn is ``user_qa``
    with its directive dropped and every in-text point turned into a tag
    (:func:`text_points_to_tags`).

    :param question: The cleaned question.
    :param answer: The raw answer.
    """
    if _SIGNED_TUPLE_ONLY_RE.match(answer):
        points = np.clip(
            np.asarray(
                [(float(x), float(y)) for x, y in _SIGNED_POINT_RE.findall(answer)],
                dtype=np.float32,
            ),
            0,
            1,
        )
        label = refspatial_label(question)
        question = point_to_request(_FORMAT_INSTRUCTION_RE.sub("", question).strip())
        return _pointing_message(question, points, label)
    question = _FORMAT_INSTRUCTION_RE.sub("", question).strip()
    return dict(
        question=text_points_to_tags(question),
        answer=text_points_to_tags(answer.strip()),
        style="user_qa",
    )


# Trace prompt rewrites (mm_olmo ``_BENCHMARK_PROMPT_REWRITES``): arm traces to ShareRobot-V's
# clause, manipulated-object traces to VABench-V's. hoi4d is not rewritten.
_SHAREROBOT_ARM_CLAUSE = (
    "trace the movement trajectory of the robotic arm (not the manipulated "
    "object) as it moves to complete the task"
)
_VABENCH_OBJECT_CLAUSE = (
    "mark the manipulated object-centric waypoints to guide the robot to "
    "successfully complete the task"
)
_TRACE_PROMPT_REWRITES = (
    (re.compile(r"(instruction is: .*?)[\s.?!]*(?= Use (?:2D|3D) points)", re.S), r"\1."),
    (
        re.compile(
            r"trace the movement trajectory of the (?:the )?robot arm "
            r"as it moves to complete the task"
        ),
        _SHAREROBOT_ARM_CLAUSE,
    ),
    (
        re.compile(
            r"trace the movement trajectory of the manipulated object "
            r"\(not the robot arm\) as it moves to complete the task"
        ),
        _VABENCH_OBJECT_CLAUSE,
    ),
)

# EmbSpatial-SFT distractor phrasing (mm_olmo ``_EMBSPATIAL_PHRASES``).
_EMBSPATIAL_PHRASES = {
    "left": ["left of", "at the left side of", "on the left side of"],
    "right": ["right of", "at the right side of", "on the right side of"],
    "above": ["above"],
    "under": ["beneath", "below", "under"],
}
_EMBSPATIAL_OPTIONS_RE = re.compile(r"\s*Options:\s*(.+?)\s*\.?\s*$", re.DOTALL)

# SenseNova-SI yes/no slice (mm_olmo ``SenseNovaSftConfig``).
_SENSENOVA_YES_NO_RE = re.compile(r"^\s*(yes|no)\b", re.I)
_SENSENOVA_OPTION_BLOCK_RE = re.compile(
    r"\s*Please choose the correct answer from the following options:\s*\n(.*)$", re.S
)
_SENSENOVA_QUOTED_OPTION_RE = re.compile(r"^'(.*)'\.?$")

# ERQA's answer-format instruction (mm_olmo ``robobrain_erqa_datasets.ERQA_INSTRUCTION``).
ERQA_INSTRUCTION = (
    "Please answer directly with only the letter of the correct option and nothing else."
)


def render_choice_block(stem: str, options: Sequence[str]) -> str:
    """ERQA's question surface (mm_olmo ``render_choice_block``):
    ``"<stem> Choices: A. x. B. y. ... <instruction>"``."""
    block = " ".join(f"{chr(ord('A') + i)}. {option}." for i, option in enumerate(options))
    return f"{stem} Choices: {block} {ERQA_INSTRUCTION}"


# ---------------------------------------------------------------------------
# Row selection (verbatim ports of mm_olmo random_subset)
# ---------------------------------------------------------------------------

_YES_NO_BALANCE_RE = re.compile(r"^\W*(yes|no)\b", re.I)


def random_subset_indices(rows: int, n: int, seed: int) -> np.ndarray:
    """The rows ``RandomSubsetConfig(n=n, seed=seed)`` keeps: the first ``n`` of one seeded
    permutation, sorted.

    :raises OLMoConfigurationError: If ``n`` is not in ``1..rows``.
    """
    if not 0 < n <= rows:
        raise OLMoConfigurationError(f"cannot keep {n:,} of {rows:,} rows")
    perm = np.random.RandomState(seed).permutation(rows)
    return np.sort(perm[:n])


def _draw(rows: np.ndarray, k: int, rng: np.random.RandomState) -> np.ndarray:
    if not k:
        return rows[:0]
    reps, rest = divmod(k, len(rows))
    return np.concatenate([np.tile(rows, reps), rng.choice(rows, rest, replace=False)])


def balanced_positions(
    n_yes: np.ndarray, n_no: np.ndarray, yes_fraction: float, seed: int
) -> np.ndarray:
    """mm_olmo ``balanced_positions``: as many positions as rows, with the all-yes and all-no rows
    redrawn so ``yes_fraction`` of the yes/no answers are yes; other rows are kept once.

    :param n_yes: Yes answers per row.
    :param n_no: No answers per row.
    :param yes_fraction: Target yes rate.
    :param seed: Redraw seed.

    :returns: Sorted row positions (with repeats).
    """
    yes = np.flatnonzero((n_yes > 0) & (n_no == 0))
    no = np.flatnonzero((n_no > 0) & (n_yes == 0))
    kept = np.setdiff1d(np.arange(len(n_yes)), np.concatenate([yes, no]))
    kept_yes, kept_no = n_yes[kept].sum(), n_no[kept].sum()
    a = n_yes[yes].mean() if len(yes) else 1.0
    b = n_no[no].mean() if len(no) else 1.0
    t, rows = yes_fraction, len(yes) + len(no)
    k = (t * (kept_yes + kept_no + b * rows) - kept_yes) / (a * (1 - t) + t * b)
    n_yes_rows = int(round(np.clip(k, 0, rows)))
    for pool, need in ((yes, n_yes_rows), (no, rows - n_yes_rows)):
        if need and not len(pool):
            raise ValueError(f"cannot draw {need} rows from an empty yes/no class")
    rng = np.random.RandomState(seed)
    return np.sort(
        np.concatenate([kept, _draw(yes, n_yes_rows, rng), _draw(no, rows - n_yes_rows, rng)])
    )


def _yes_no_counts(answers: Sequence[Sequence[str]]) -> Tuple[np.ndarray, np.ndarray]:
    n_yes = np.zeros(len(answers), np.int32)
    n_no = np.zeros(len(answers), np.int32)
    for i, row in enumerate(answers):
        labels = [m.group(1).lower() for m in map(_YES_NO_BALANCE_RE.match, row) if m]
        n_yes[i], n_no[i] = labels.count("yes"), labels.count("no")
    return n_yes, n_no


# ---------------------------------------------------------------------------
# Legs
# ---------------------------------------------------------------------------


def _load_train(path: str):
    from .dataset_compat import load_from_disk_compat

    if not os.path.isdir(path):
        raise OLMoConfigurationError(f"ER source {path!r} not found")
    ds = load_from_disk_compat(path)
    return ds["train"] if hasattr(ds, "keys") else ds


class _Leg:
    """One ``er_v8`` leg: a source's train split seen through the release's row selection.

    ``positions`` index the source's train split (repeats allowed, after a yes/no redraw);
    :meth:`format` turns position ``k`` into an SftFormatter example.
    """

    name: str
    positions: np.ndarray

    def __len__(self) -> int:
        return len(self.positions)

    def format(self, k: int, rng: np.random.RandomState) -> Dict[str, Any]:
        raise NotImplementedError


def _select_rows(
    name: str,
    rows: int,
    *,
    expect_rows: bool,
    answers_fn=None,
) -> np.ndarray:
    """``er_v8``'s row subset of leg ``name`` (and the stage-2 yes/no redraw when it has one)."""
    full, keep = ER_V8_ROWS[name]
    if expect_rows and rows != full:
        raise OLMoConfigurationError(
            f"{name}: the train split has {rows:,} rows but er_v8 was solved against "
            f"{full:,}; the source changed (pass expect_er_v8_rows=False to train it anyway, "
            "without the release's row subset)"
        )
    if not expect_rows:
        indices = np.arange(rows)
    elif keep == full:
        indices = np.arange(rows)
    else:
        indices = random_subset_indices(rows, keep, ER_SUBSET_SEED)
    if name in ER_YESNO_BALANCED and answers_fn is not None:
        n_yes, n_no = _yes_no_counts(answers_fn(indices))
        positions = balanced_positions(n_yes, n_no, 0.5, ER_YESNO_SEED)
        before = n_yes.sum() / max(1, n_yes.sum() + n_no.sum())
        after = n_yes[positions].sum() / max(1, n_yes[positions].sum() + n_no[positions].sum())
        log.info("%s: yes rate %.3f -> %.3f (yes/no redraw)", name, before, after)
        indices = indices[positions]
    return indices


class _RoboPointLeg(_Leg):
    def __init__(self, root: str, expect_rows: bool):
        self.name = "robopoint"
        home = join(root, _TORCH, "robopoint")
        self.data = _load_train(join(home, "dataset"))
        self.image_dir = join(home, "images")
        self.positions = _select_rows(self.name, len(self.data), expect_rows=expect_rows)

    def format(self, k, rng):
        ex = self.data[int(self.positions[k])]
        points = np.clip(np.asarray(ex["points"], dtype=np.float32), 0, 1)
        if len(points) > 1:  # max_points=1
            points = points[np.sort(rng.choice(len(points), 1, replace=False))]
        message = _pointing_message(
            point_to_request(ex["question"]), points, robopoint_label(ex["question"])
        )
        return dict(image=join(self.image_dir, ex["image"]), message_list=[message])


#: RefSpatial subsets -> image directory under ``spatial_data/``.
REFSPATIAL_IMAGE_DIRS: Dict[str, str] = {
    "2d_reasoning": "RefSpatial/2D/image",
    "3d_reasoning": "RefSpatial/3D/image",
    "3d_vacant": "RefSpatial/3D/image",
    "simulator": "RefSpatial/Simulator/image",
}


class _RefSpatialLeg(_Leg):
    def __init__(self, root: str, subset: str, expect_rows: bool):
        self.name = f"refspatial_{subset}"
        self.data = _load_train(join(root, _SPATIAL_SFT, self.name))
        self.image_dir = join(root, _SPATIAL_RAW, REFSPATIAL_IMAGE_DIRS[subset])
        self.positions = _select_rows(
            self.name,
            len(self.data),
            expect_rows=expect_rows,
            answers_fn=lambda idx: self.data.select_columns(["answers"]).select(idx)["answers"],
        )

    def format(self, k, rng):
        ex = self.data[int(self.positions[k])]
        if len(ex["images"]) != 1:
            raise ValueError(f"RefSpatial {ex['example_id']}: expected one image")
        messages = [
            refspatial_turn_message(_clean_question(q), a)
            for q, a in zip(ex["questions"], ex["answers"])
        ]
        return dict(image=join(self.image_dir, ex["images"][0]), message_list=messages)


def _decode_image(image):
    from PIL import Image

    if isinstance(image, dict) and "bytes" in image:
        image = image["bytes"]
    if isinstance(image, bytes):
        image = Image.open(io.BytesIO(image)).convert("RGB")
    return image


def _mc_example(images: List[Any], question: str, options: List[str], answer: str, rng):
    """SAT / SenseNova / EmbSpatial MC: options shuffled per example, ``a_okvqa_mc`` for one
    image and ``mantis_instruct_mc`` for several."""
    order = rng.permutation(len(options))
    options = [options[i] for i in order]
    return dict(
        style="mantis_instruct_mc" if len(images) > 1 else "a_okvqa_mc",
        image=images if len(images) > 1 else images[0],
        question=question,
        options=options,
        answer_idx=options.index(answer),
    )


class _SatLeg(_Leg):
    def __init__(self, root: str, expect_rows: bool):
        self.name = "sat_train"
        self.data = _load_train(join(root, _SPATIAL_SFT, "sat_train"))
        self.positions = _select_rows(
            self.name,
            len(self.data),
            expect_rows=expect_rows,
            answers_fn=lambda idx: [
                [str(a)]
                for a in self.data.select_columns(["correct_answer"]).select(idx)["correct_answer"]
            ],
        )

    def format(self, k, rng):
        ex = self.data[int(self.positions[k])]
        images = [_decode_image(image) for image in ex["image_bytes"]]
        options = [str(x) for x in ex["answers"]]
        answer = str(ex["correct_answer"])
        if answer not in options:
            raise ValueError(f"SAT answer {answer!r} not in options {options}")
        return _mc_example(images, ex["question"].strip(), options, answer, rng)


class _SenseNovaYesNoLeg(_Leg):
    def __init__(self, root: str, expect_rows: bool):
        self.name = "sensenova_si_yesno_mc"
        data = _load_train(join(root, _SPATIAL_SFT, "sensenova_si"))
        keep = [
            i
            for i, a in enumerate(data.select_columns(["answer"])["answer"])
            if _SENSENOVA_YES_NO_RE.match(a or "")
        ]
        self.data = data.select(keep)
        self.image_dir = join(root, _SPATIAL_RAW, "SenseNova-SI-800K")
        self.positions = _select_rows(self.name, len(self.data), expect_rows=expect_rows)

    @staticmethod
    def as_options(question: str, answer: str) -> Tuple[str, List[str], str]:
        """(stem, options, answer) of a yes/no-slice row (mm_olmo ``_as_options``)."""
        block = _SENSENOVA_OPTION_BLOCK_RE.search(question)
        if block:
            options = []
            for line in block.group(1).strip().split("\n"):
                m = _SENSENOVA_QUOTED_OPTION_RE.match(line.strip())
                if m is None:
                    raise ValueError(f"SenseNova option line {line!r} in {question!r}")
                options.append(m.group(1).strip())
            answer = answer.strip().rstrip(".")
            if answer not in options:
                raise ValueError(f"SenseNova answer {answer!r} not in options {options}")
            return question[: block.start()].strip(), options, answer
        m = _SENSENOVA_YES_NO_RE.match(answer)
        if m is None:
            raise ValueError(f"SenseNova answer {answer!r} is not yes/no")
        return question.strip(), ["yes", "no"], m.group(1).lower()

    def format(self, k, rng):
        ex = self.data[int(self.positions[k])]
        images = [join(self.image_dir, f) for f in ex["images"]]
        question, options, answer = self.as_options(ex["question"], ex["answer"])
        return _mc_example(images, question, options, answer, rng)


class _EmbSpatialLeg(_Leg):
    def __init__(self, root: str, expect_rows: bool):
        self.name = "embspatial_sft"
        self.data = _load_train(join(root, _SPATIAL_SFT, "embspatial_sft"))
        self.image_dir = join(root, _SPATIAL_RAW, "EmbSpatial-SFT")
        self.positions = _select_rows(self.name, len(self.data), expect_rows=expect_rows)

    def format(self, k, rng):
        ex = self.data[int(self.positions[k])]
        question = ex["questions"][rng.randint(len(ex["questions"]))]
        relation, answer = ex["relation"], ex["answer"]
        if relation in _EMBSPATIAL_PHRASES:
            subject, reference = ex["objects"][0], ex["objects"][1]
            options = [answer]
            for other, phrases in _EMBSPATIAL_PHRASES.items():
                if other == relation:
                    continue
                phrase = phrases[rng.randint(len(phrases))]
                options.append(f"The {subject} is {phrase} the {reference}.")
        else:
            match = _EMBSPATIAL_OPTIONS_RE.search(question)
            if match is None:
                raise ValueError(f"EmbSpatial-SFT {ex['example_id']}: no inline options")
            options = [o.strip() for o in match.group(1).split(";") if o.strip()]
            question = question[: match.start()].strip()
            if answer not in options:
                raise ValueError(f"EmbSpatial-SFT {ex['example_id']}: {answer!r} not in {options}")
        return _mc_example(
            [join(self.image_dir, ex["image"])], question.strip(), options, answer, rng
        )


#: Trace subsets -> whether their prompts are rewritten to the benchmark wording.
TRACE_SUBSETS: Dict[str, bool] = {"droid": True, "oxe": True, "hoi4d": False}


class _TraceLeg(_Leg):
    def __init__(self, root: str, subset: str, expect_rows: bool):
        self.name = f"{subset}_trace"
        self.align = TRACE_SUBSETS[subset]
        self.home = join(root, _TORCH, "trace_sft")
        self.data = _load_train(join(self.home, f"dataset_{subset}"))
        self.positions = _select_rows(self.name, len(self.data), expect_rows=expect_rows)

    def format(self, k, rng):
        ex = self.data[int(self.positions[k])]
        points = np.clip(np.asarray(ex["points"], dtype=np.float64), 0, 1000) / 1000.0
        question = ex["question"]
        if self.align:
            for pat, repl in _TRACE_PROMPT_REWRITES:
                question = pat.sub(repl, question)
        answer = format_ordered_points_tag(points, ex["label"])
        message = dict(question=question, answer=answer, style="user_qa")
        return dict(image=join(self.home, ex["image"]), message_list=[message])


class _FitYesNoLeg(_Leg):
    def __init__(self, root: str, expect_rows: bool, yes_fraction: float = 0.8):
        self.name = "refspatial_fit_yesno_y80"
        data = _load_train(join(root, _SPATIAL_SFT, "refspatial_fit_yesno"))
        polarity = np.array(data.select_columns(["polarity"])["polarity"])
        geometry = np.array(data.select_columns(["geometry"])["geometry"])
        # drop_unclear, drop_inconsistent, keep_stated (the release defaults)
        positions = np.flatnonzero((polarity != "unclear") & (geometry != "disagree"))
        if expect_rows and len(positions) != ER_V8_ROWS[self.name][0]:
            raise OLMoConfigurationError(
                f"{self.name}: {len(positions):,} rows pass the release filters, er_v8 has "
                f"{ER_V8_ROWS[self.name][0]:,}"
            )
        n_yes = (polarity[positions] == "yes").astype(np.int64)
        n_no = (polarity[positions] == "no").astype(np.int64)
        self.positions = positions[balanced_positions(n_yes, n_no, yes_fraction, ER_FIT_YESNO_SEED)]
        self.data = data
        self.image_dir = join(root, _SPATIAL_RAW, REFSPATIAL_IMAGE_DIRS["3d_reasoning"])

    def format(self, k, rng):
        ex = self.data[int(self.positions[k])]
        options = ["Yes", "No"] if rng.random() < 0.5 else ["No", "Yes"]
        return dict(
            style="a_okvqa_mc",
            image=join(self.image_dir, ex["image"]),
            question=ex["question"],
            options=options,
            answer_idx=options.index("Yes" if ex["polarity"] == "yes" else "No"),
        )


_BARE_LETTER_RE = re.compile(r"[A-Z]")


class _DoPointsMcqLeg(_Leg):
    def __init__(self, root: str, version: str, max_images: int, expect_rows: bool):
        self.name = f"dopoints_mcq_{version}"
        split_dir = join(root, version, "train")
        with open(join(split_dir, "questions.json")) as fh:
            raw = json.load(fh)
        heldout_ids, heldout_images = self._heldout(join(root, version))
        rows, dropped = [], 0
        for q in raw:
            images = q["image"] if isinstance(q["image"], list) else [q["image"]]
            if q["id"] in heldout_ids or any(os.path.basename(i) in heldout_images for i in images):
                raise OLMoConfigurationError(
                    f"DoPoints-MCQ {version}: train row {q['id']} overlaps the eval split"
                )
            if len(images) > max_images:
                dropped += 1
                continue
            if len(q["options"]) != 4 or not 0 <= q["answer_index"] < 4:
                raise ValueError(f"DoPoints-MCQ {q['id']}: expected 4 options")
            rows.append(
                dict(
                    images=[join(split_dir, rel) for rel in images],
                    question=q["question"].strip(),
                    options=[o.strip() for o in q["options"]],
                    answer_index=int(q["answer_index"]),
                )
            )
        log.info(
            "DoPoints-MCQ %s: %d rows (dropped %d over %d images)",
            version,
            len(rows),
            dropped,
            max_images,
        )
        self.rows = rows
        if expect_rows and self.name in ER_V8_ROWS and len(rows) != ER_V8_ROWS[self.name][0]:
            raise OLMoConfigurationError(
                f"{self.name}: {len(rows):,} rows, er_v8 has {ER_V8_ROWS[self.name][0]:,}"
            )
        self.positions = np.arange(len(rows))

    @staticmethod
    def _heldout(version_dir: str) -> Tuple[set, set]:
        """Ids and image file names of the release's eval split (never trained on)."""
        eval_questions = join(version_dir, "eval", "questions.json")
        if not os.path.isfile(eval_questions):
            raise OLMoConfigurationError(
                f"DoPoints-MCQ eval split {eval_questions!r} not found, so train/eval overlap "
                "cannot be checked"
            )
        with open(eval_questions) as fh:
            raw = json.load(fh)
        ids, images = set(), set()
        for q in raw:
            ids.add(q["id"])
            for i in q["image"] if isinstance(q["image"], list) else [q["image"]]:
                images.add(os.path.basename(i))
        return ids, images

    def format(self, k, rng):
        ex = self.rows[int(self.positions[k])]
        options = [o.rstrip(".") for o in ex["options"]]
        answer_idx = ex["answer_index"]
        shuffle = True
        if all(_BARE_LETTER_RE.fullmatch(o) for o in options):
            # bare_letter_options="identity": the option letter is the label, ERQA's surface
            gold = options[answer_idx]
            options = sorted(options)
            answer_idx = options.index(gold)
            shuffle = False
        if shuffle:
            order = rng.permutation(len(options))
            options = [options[i] for i in order]
            answer_idx = list(order).index(answer_idx)
        images = ex["images"]
        return dict(
            image=images if len(images) > 1 else images[0],
            question=render_choice_block(ex["question"], options),
            answer=string.ascii_uppercase[answer_idx],
            style="mantis_instruct_mc" if len(images) > 1 else "a_okvqa_mc",
        )


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def _slot_table(sizes: Sequence[int], draws: Optional[Sequence[int]], seed: int):
    """(leg id, position) per dataset index: each leg's positions, repeated to its draws.

    A leg with ``R`` positions and ``D`` draws fills ``D`` slots: every position ``D // R`` times
    and a seeded ``D % R`` of them once more.
    """
    leg_ids, rows = [], []
    for j, size in enumerate(sizes):
        d = size if draws is None else int(draws[j])
        reps, rest = divmod(d, size)
        extra = np.sort(np.random.RandomState(seed + j).choice(size, rest, replace=False))
        r = np.concatenate([np.tile(np.arange(size), reps), extra])
        rows.append(r.astype(np.int64))
        leg_ids.append(np.full(len(r), j, dtype=np.int16))
    return np.concatenate(leg_ids), np.concatenate(rows)


class ErDataset(EpochSeededExamples):
    """Map-style dataset over one or more ER legs; see the module docstring.

    Index ``i`` maps to a (leg, row) slot; the row is formatted by its leg, templated by
    :class:`~olmo_core.data.multimodal.sft_formatter.SftFormatter` and encoded. All draws of an
    example come from one RNG stream per ``(seed, index, epoch)``.
    """

    def __init__(self, config: "_ErConfigBase", tokenizer, legs: List[_Leg]):
        self.config = config
        self.tokenizer = tokenizer
        self.legs = legs
        draws = [ER_V8_DRAWS[leg.name] for leg in legs] if len(legs) > 1 else None
        self._leg_ids, self._rows = _slot_table([len(leg) for leg in legs], draws, ER_SUBSET_SEED)
        self._formatter = SftFormatter(seed=config.seed)
        log.info(
            "%s: %s, %d slots",
            type(config).__name__,
            ", ".join(f"{leg.name} {len(leg):,} rows" for leg in legs),
            len(self._rows),
        )

    def __len__(self) -> int:
        return len(self._rows)

    def leg_of(self, index: int) -> str:
        """The name of the leg index ``index`` is drawn from."""
        return self.legs[int(self._leg_ids[index])].name

    def format_example(self, index: int, epoch: Optional[int] = None) -> Dict[str, Any]:
        """The formatter input of index ``index`` (images and messages), before templating."""
        return self._format(index, self.epoch_rng(index, epoch))

    def _format(self, index: int, rng: np.random.RandomState) -> Dict[str, Any]:
        leg = self.legs[int(self._leg_ids[index])]
        return leg.format(int(self._rows[index]), rng)

    def format_branches(
        self, index: int, epoch: Optional[int] = None
    ) -> List[List[Tuple[str, str]]]:
        """The ``(user, assistant)`` branches of index ``index`` for ``epoch``, as trained."""
        rng = self.epoch_rng(index, epoch)
        return self._branches(index, epoch, rng)[1]

    def _branches(self, index, epoch, rng):
        cfg = self.config
        formatted = self._format(index, rng)
        branches = self._formatter.format_branches(formatted, index=index, rng=rng)
        sampling = getattr(cfg, "annotation_sampling", "all")
        if sampling == "one" and len(branches) > 1:
            k = select_annotation(cfg.seed, index, self.resolve_epoch(epoch), len(branches))
            branches = [branches[k]]
        return formatted, branches

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self._build(index)

    def _build(self, index: int, epoch: Optional[int] = None) -> Dict[str, Any]:
        from PIL import Image

        cfg = self.config
        rng = self.epoch_rng(index, epoch)
        formatted, branches = self._branches(index, epoch, rng)
        images = formatted["image"]
        images = images if isinstance(images, list) else [images]
        images = [Image.open(im).convert("RGB") if isinstance(im, str) else im for im in images]
        seq = encode_sft_example(
            self.tokenizer,
            images if len(images) > 1 else images[0],
            branches,
            max_crops=cfg.max_crops,
            max_images=cfg.max_images,
            p_high_res=cfg.p_high_res if len(images) == 1 else 0.0,
            loss_token_weighting=cfg.loss_token_weighting,
            message_weight=cfg.message_weight,
            token_ids=cfg.token_ids,
            message_format=cfg.message_format,
            shuffle_rng=rng,
            branches_as_documents=getattr(cfg, "annotation_sampling", "all") == "documents",
            document_token_budget=cfg.max_sequence_length,
        )
        return truncate_for_format(seq, cfg.max_sequence_length, cfg.token_ids, cfg.message_format)


# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------


@dataclass
class _ErConfigBase(Config):
    """Fields shared by the ER configs."""

    er_data_root: str = ER_DATA_ROOT
    """Root laid out like the release's ``ER_DATA_DIR`` (``torch_datasets/``, ``spatial_data/``)."""
    expect_er_v8_rows: bool = True
    """Require each source to have the row count ``er_v8`` was solved against and apply its row
    subset; ``False`` trains every row of whatever is on disk."""
    max_crops: int = 8
    p_high_res: float = 0.0
    """Probability that a single-image example's image is cut into up to 24 crops instead of
    ``max_crops`` (Molmo2's per-example high-resolution draw). Multi-image rows keep
    ``max_crops``. 0 keeps every example at ``max_crops``."""
    max_images: int = 5
    """Images per example (mm_olmo stage 2's ``MAX_IMAGES_PER_EXAMPLE``); later images are cut."""
    loss_token_weighting: str = "root_subsegments_root_tokens"
    """mm_olmo stage 2's default; the grounding legs use ``"none"`` with ``message_weight`` (its
    ``GROUNDING_MESSAGE_WEIGHT`` has no root weighting)."""
    message_weight: Optional[float] = None
    token_ids: Molmo2TokenIds = field(default_factory=Molmo2TokenIds)
    """Image token IDs of the language model (the mixture sets them)."""
    message_format: SftMessageFormat = "qwen3"
    """``qwen3`` (released Molmo2) or ``olmo35`` (the Olmo 3.5 text SFT chat template)."""
    max_sequence_length: Optional[int] = None
    """Tail-truncate the built sequence to this many tokens; ``None`` leaves it whole."""
    seed: int = 0

    def validate(self):
        validate_sft_message_format(self.message_format)
        if self.max_crops < 1 or self.max_images < 1:
            raise OLMoConfigurationError("max_crops and max_images must be at least 1")
        if self.message_weight is not None and self.message_weight <= 0:
            raise OLMoConfigurationError("message_weight must be positive")

    def _legs(self) -> List[_Leg]:
        raise NotImplementedError

    def build(self, tokenizer) -> ErDataset:
        """Validate, read the legs and build the dataset."""
        self.validate()
        return ErDataset(self, tokenizer, self._legs())


@dataclass
class ErRoboPointDatasetConfig(_ErConfigBase):
    """``er_robopoint``: RoboPoint object/free-space pointing (mm_olmo
    ``RoboPointConfig(native_points=True, point_prompt=True, max_points=1)``,
    ``robopoint_native_point``), 664,530 rows. ``"Point to ..."`` prompt, one random target point
    as a Molmo2 ``<points>`` tag labelled with the relational phrase."""

    loss_token_weighting: str = "none"
    message_weight: Optional[float] = 0.2

    def _legs(self) -> List[_Leg]:
        return [_RoboPointLeg(self.er_data_root, self.expect_er_v8_rows)]


#: The RefSpatial subsets of ``er_v8``.
REFSPATIAL_SUBSETS: Tuple[str, ...] = ("2d_reasoning", "3d_reasoning", "3d_vacant", "simulator")


@dataclass
class ErRefSpatialDatasetConfig(_ErConfigBase):
    """``er_refspatial``: RefSpatial ``2d_reasoning`` / ``3d_reasoning`` / ``3d_vacant`` /
    ``simulator`` (mm_olmo ``RefSpatialSftConfig(native_points=True, point_prompt=True,
    text_points=True)``, ``refspatial_sft_<subset>_ptok``), one image with all its QA turns as
    sibling branches. Rows: the ``er_v8`` subsets (2d_reasoning 388,755 of 460,145, 3d_reasoning
    339,719 of 351,385, the others whole), 3d_reasoning redrawn to half yes; legs weighted by their
    ``er_v8`` draws (:data:`ER_V8_DRAWS`)."""

    subsets: Tuple[str, ...] = REFSPATIAL_SUBSETS
    loss_token_weighting: str = "none"
    message_weight: Optional[float] = 0.2
    annotation_sampling: AnnotationSampling = "all"
    """``"all"`` trains every turn of an image as a sibling branch (the release); ``"one"`` one
    turn per example and epoch; ``"documents"`` each turn as its own document."""

    def validate(self):
        super().validate()
        _validate_annotation_sampling(self.annotation_sampling)
        bad = [s for s in self.subsets if s not in REFSPATIAL_SUBSETS]
        if bad or not self.subsets or len(set(self.subsets)) != len(self.subsets):
            raise OLMoConfigurationError(
                f"subsets must be distinct members of {REFSPATIAL_SUBSETS}, got {self.subsets}"
            )

    def _legs(self) -> List[_Leg]:
        return [_RefSpatialLeg(self.er_data_root, s, self.expect_er_v8_rows) for s in self.subsets]


#: The spatial-QA legs of ``er_v8`` that v4 keeps (VST is not ported: CC-BY-NC).
SPATIAL_QA_LEGS: Tuple[str, ...] = ("sat_train", "sensenova_si_yesno_mc", "embspatial_sft")


@dataclass
class ErSpatialQaDatasetConfig(_ErConfigBase):
    """``er_spatial_qa``: SAT (117,448 of 170,336 rows, redrawn to half yes), the SenseNova-SI
    yes/no slice as two-option MC (49,645) and EmbSpatial-SFT (24,453), all multiple choice
    (mm_olmo ``SatSftConfig``, ``SenseNovaSftConfig(yes_no_only=True, yes_no_as_options=True)``,
    ``EmbSpatialSftConfig``); legs weighted by their ``er_v8`` draws."""

    legs: Tuple[str, ...] = SPATIAL_QA_LEGS

    def validate(self):
        super().validate()
        bad = [s for s in self.legs if s not in SPATIAL_QA_LEGS]
        if bad or not self.legs or len(set(self.legs)) != len(self.legs):
            raise OLMoConfigurationError(
                f"legs must be distinct members of {SPATIAL_QA_LEGS}, got {self.legs}"
            )

    def _legs(self) -> List[_Leg]:
        build = {"sat_train": _SatLeg, "sensenova_si_yesno_mc": _SenseNovaYesNoLeg}
        build["embspatial_sft"] = _EmbSpatialLeg
        return [build[name](self.er_data_root, self.expect_er_v8_rows) for name in self.legs]


@dataclass
class ErTracesDatasetConfig(_ErConfigBase):
    """``er_traces``: Embodied-R1.5 2-D visual traces of DROID, OXE and HOI4D (mm_olmo
    ``TraceSftConfig(subset=..., native_points=True)``), the answer one ``<points>`` tag with the
    waypoints in trajectory order. Legs weighted by their ``er_v8`` draws. ``fsd`` (VABench-V
    in-domain) and ``bridge`` (a subset of ``oxe``) are refused."""

    subsets: Tuple[str, ...] = tuple(TRACE_SUBSETS)
    loss_token_weighting: str = "none"
    message_weight: Optional[float] = 0.2

    def validate(self):
        super().validate()
        bad = [s for s in self.subsets if s not in TRACE_SUBSETS]
        if bad or not self.subsets or len(set(self.subsets)) != len(self.subsets):
            raise OLMoConfigurationError(
                f"subsets must be distinct members of {tuple(TRACE_SUBSETS)} (fsd and bridge are "
                f"not ported), got {self.subsets}"
            )

    def _legs(self) -> List[_Leg]:
        return [_TraceLeg(self.er_data_root, s, self.expect_er_v8_rows) for s in self.subsets]


@dataclass
class ErFitYesNoDatasetConfig(_ErConfigBase):
    """``er_fit_yesno``: RefSpatial 3d_reasoning placement turns rewritten as
    RoboSpatial-compatibility yes/no questions (mm_olmo ``RefSpatialFitYesNoConfig(
    yes_fraction=0.8)``, ``refspatial_fit_yesno_y80``): 77,253 rows after the release filters,
    redrawn to 80% yes, a two-option ``a_okvqa_mc``."""

    def _legs(self) -> List[_Leg]:
        return [_FitYesNoLeg(self.er_data_root, self.expect_er_v8_rows)]


@dataclass
class DoPointsMcqDatasetConfig(_ErConfigBase):
    """``er_dopoints_mcq``: DoPoints-MCQ (mm_olmo ``DoPointsMcqConfig(version="v013",
    shuffle_options=True, max_images=2, bare_letter_options="identity")``), 2,880 train rows,
    ERQA surface: choices inline, bare letter answer. Only the ``train`` split is read, and a row
    overlapping the ``eval`` split fails the build."""

    dopoints_root: str = DOPOINTS_MCQ_ROOT
    """Root laid out like :data:`DOPOINTS_MCQ_ROOT`."""
    version: str = "v013"
    max_images: int = 2
    """Rows with more images are dropped (the release's ER driver trained at 2)."""

    def validate(self):
        super().validate()
        if self.version not in ("v011", "v013"):
            raise OLMoConfigurationError(f"unknown DoPoints-MCQ version {self.version!r}")

    def _legs(self) -> List[_Leg]:
        return [
            _DoPointsMcqLeg(
                self.dopoints_root, self.version, self.max_images, self.expect_er_v8_rows
            )
        ]
