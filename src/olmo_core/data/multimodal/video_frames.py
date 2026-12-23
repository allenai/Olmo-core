"""Video QA sources trained as still frames (Olmo 3.5 multimodal SFT stage-2 v4).

The language model has no video path, so each clip is shown as at most :data:`MAX_FRAMES` (8)
still images in temporal order through the multi-image machinery of
:func:`~olmo_core.data.multimodal.message_sequence.encode_sft_example` (``Image 1`` ...
``Image 8`` before the image blocks, one crop per frame by default), and the first user turn
says that the images are frames of a video, in order. Four Molmo3 sources are ported:

* **RoboVQA-STAR** (:class:`Er15QaFramesDatasetConfig`, ``subset="robovqa_star"``): mm_olmo
  ``Er15QaConfig(subset="robovqa_star", frames_as_video=True, holdout_path=.../robovqa.json)``
  with stage 2's ``YesNoBalanceConfig(yes_fraction=0.5)``. Every row is 8 JPEG frames of one
  clip and an original RoboVQA question; the answer is the raw text (mm_olmo ``user_qa``). The
  2,000 rows in the ER1.5 hold-out file are dropped and the all-yes / all-no rows are redrawn so
  half of the yes/no answers are yes (:func:`balanced_positions`, ported verbatim).
* **EgoPlan** (:class:`Er15QaFramesDatasetConfig`, ``subset="egoplan"``): mm_olmo
  ``Er15QaConfig(subset="egoplan", mc_as_options=True)``. A frame list of up to 32 frames plus
  one current-observation image; here 7 uniformly spaced frames and the observation as the 8th
  image. The inline ``"A. .. B. .."`` block is parsed back into options
  (:func:`parse_inline_multiple_choice`, ported) and rendered by
  :meth:`~olmo_core.data.multimodal.sft_formatter.SftFormatter.template_options`
  (:mod:`~olmo_core.data.multimodal.multiple_choice_templates`).
* **EVUD** (:class:`EvudFramesDatasetConfig`): the three egocentric members of mm_olmo's
  ``EVUD_SFT_DATASETS_V6`` (``ego4d_vqa``, ``ego4d_vqa_gemini``, ``hm3d_captioning``), mm_olmo
  ``EvudConfig``: short-answer QA (``video_short_answer``) and short captions
  (``video_short_caption``). The members are concatenated, so they are drawn row-proportionally,
  as the ``er_evud`` group did.
* **STAR** (:class:`StarFramesDatasetConfig`): mm_olmo ``STARConfig(max_per_video=10)`` of
  ``video_academic``. Each trimmed Charades clip carries its questions twice, open-ended
  (``video_short_answer``) and four-way multiple choice, in groups of at most 10.

**No video decoder at training time.** EVUD and STAR are mp4. Their frames are extracted
offline, on CPU, by ``src/scripts/data/extract_video_frames.py`` into
``<frames_root>/<source>/frames/<clip key>/NN.jpg`` with a JSONL index under
``<frames_root>/<source>/index/``; the loaders read only those JPEGs and the annotation JSON.
RoboVQA-STAR and EgoPlan are already frame lists and are read directly.

**Frame sampling is fixed, not random**: the midpoint of each of ``k`` equal segments
(:func:`uniform_frame_indices` for frame lists, :func:`uniform_timestamps` for mp4), so a
clip shows the same frames every epoch. The per-example RNG stream (``(seed, index, epoch)``)
draws only the prompt wording, MC templating, option order and turn order.

**Turns.** A clip with several questions (EVUD Gemini's 7, STAR's up to 10) is one multi-turn
conversation in shuffled order, the frames once at its start; the frame sentence is on the
first user turn only. Short-answer turns keep mm_olmo's ``"video_short_answer:"`` style tag
and its short-answer templates (``GENERAL_PROMPTS_V1["video_short_answer"]``), caption turns
its video short-caption prompts, and multiple-choice turns are untagged, as under mm_olmo's
``demo_or_style_v2`` system prompt.

Data roots default to the original Weka locations; every root is a config field so the
integrator can point all four at the copied tree under :data:`MMSFT_V4_DATA`.
"""

from __future__ import annotations

import glob
import json
import logging
import os
import re
from dataclasses import dataclass, field
from os.path import join
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from olmo_core.config import Config
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from .message_sequence import encode_sft_example
from .paths import MOLMO_DATA_DIR
from .sft_common import (
    EpochSeededExamples,
    SftMessageFormat,
    get_example_with_skip,
    truncate_for_format,
)
from .sft_formatter import SHORT_CAPTION_PROMPTS, SftFormatter

__all__ = [
    "MMSFT_V4_DATA",
    "VIDEO_FRAMES_ROOT",
    "ER15_QA_HOME",
    "ER15_HOLDOUT_DIR",
    "ER15_HOLDOUT_FILES",
    "ER15_FRAME_SUBSETS",
    "ER_YESNO_SEED",
    "EVUD_HOME",
    "EVUD_FRAME_SUBSETS",
    "STAR_HOME",
    "CHARADES_DIR",
    "MAX_FRAMES",
    "VIDEO_SHORT_ANSWER_PROMPTS",
    "VIDEO_SHORT_CAPTION_PROMPTS",
    "uniform_frame_indices",
    "uniform_timestamps",
    "frames_preamble",
    "balanced_positions",
    "parse_inline_multiple_choice",
    "evud_clip_key",
    "star_clip_key",
    "evud_clips",
    "star_clips",
    "load_frame_index",
    "Er15QaFramesDatasetConfig",
    "Er15QaFramesDataset",
    "EvudFramesDatasetConfig",
    "EvudFramesDataset",
    "StarFramesDatasetConfig",
    "StarFramesDataset",
]

log = logging.getLogger(__name__)

MMSFT_V4_DATA = "/weka/oe-training-default/jasonr/mmsft-v4-data"
"""Root of the copied stage-2 v4 data tree; the integrator points the sources' roots under it."""

VIDEO_FRAMES_ROOT = join(MMSFT_V4_DATA, "frames")
"""Where ``src/scripts/data/extract_video_frames.py`` writes the EVUD and STAR frames by default:
``<root>/<source>/frames/<clip key>/NN.jpg`` plus ``<root>/<source>/index/*.jsonl``."""

ER15_QA_HOME = (
    "/weka/oe-training-default/suhwanc/datasets/embodied-r1.5/derived/er15-embodied-qa-v1"
)
"""The Embodied-R1.5 embodied-QA v1 pack (mm_olmo ``ER15_QA_DATA_HOME``): one
``<component>/samples`` HF dataset per component, media behind ``<component>/media``."""

ER15_HOLDOUT_DIR = "/weka/oe-training-default/chrisk/er-data/er15_holdouts"
"""mm_olmo ``ER15_HOLDOUT_DIR``: JSON lists of ``example_id`` carved out as eval rows."""

ER15_HOLDOUT_FILES: Dict[str, str] = {"robovqa_star": "robovqa.json"}
"""The hold-out file of each component that has one. EgoPlan has none: its frames are all
EPIC-Kitchens, while EgoPlan-Bench2 (the ``egoplan2`` eval) is all Ego4D."""

ER15_FRAME_SUBSETS: Tuple[str, ...] = ("robovqa_star", "egoplan")

ER_YESNO_SEED = 20261022
"""mm_olmo stage 2's ``ER_YESNO_SEED`` (``train_molmo3_stage2.py``) for the yes/no redraw."""

EVUD_HOME = "/weka/oe-training-default/jaehyeons/molmo-er/data/data/spatial_data/EVUD"
"""mm_olmo ``EVUD_HOME`` with the ``$ER_DATA_DIR/spatial_data`` symlink resolved; the loader
reads only ``ft_json/<subset>.json`` here (the mp4s are read by the extraction script)."""

EVUD_FRAME_SUBSETS: Tuple[str, ...] = ("ego4d_vqa", "ego4d_vqa_gemini", "hm3d_captioning")
"""mm_olmo ``EVUD_SFT_DATASETS_V6``: EVUD without ``vsr`` and ``egoclip``."""

STAR_HOME = join(MOLMO_DATA_DIR, "video_datasets", "STAR")
CHARADES_DIR = join(MOLMO_DATA_DIR, "video_datasets", "Charades", "Charades_v1")

MAX_FRAMES = 8
"""Most images a clip is shown as."""

# mm_olmo `_BAD_MEDIA_PREFIX`: robovqa_star stores `media/robovqa_train/robovqa_075365/01.jpg`
# while the release has no `robovqa_train/` directory.
_BAD_MEDIA_PREFIX = {"robovqa_star": "robovqa_train"}
_ER15_REPORT_SCHEMA_VERSION = 2
_MEDIA_TOKEN_RE = re.compile(r"(?:<image>|<video>)(\s*)", re.IGNORECASE)

# mm_olmo GENERAL_PROMPTS_V1["short_answer"] with "image" -> "video" (data_formatter.py:56, 759).
VIDEO_SHORT_ANSWER_PROMPTS: Tuple[str, ...] = tuple(
    p.replace("image", "video")
    for p in (
        "Answer this question very briefly\n{question}",
        "{question} Answer with a few words",
        "{question} Respond very briefly",
        "{question} Answer directly without any details, explanation, or elaboration",
        "I have a question about this image, please answer it very briefly: {question}",
        "Question: {question} Short Answer:",
        "Question: {question}\nShort Answer:",
        "{question}\nAnswer the question as briefly as possible.",
        "Answer very briefly:\n{question}",
        'The question "{question}" can be answered using the image. A short answer is',
        "{question} Based on the image, respond to this question with a short answer:",
        "{question} Short answer:",
        "{question} A short answer to the question is",
        "Give a short, matter-of-fact answer to this question: {question}",
        "Give me a simple, direct answer to this question, do not elaborate or explain your "
        "answer:\n{question}",
    )
)

# mm_olmo GENERAL_PROMPTS_V1["video_short_caption"] (data_formatter.py:756).
VIDEO_SHORT_CAPTION_PROMPTS: Tuple[str, ...] = tuple(
    p.replace("image", "video").replace("picture", "video").replace("photo", "video")
    for p in SHORT_CAPTION_PROMPTS
)

_VIDEO_SHORT_ANSWER_TAG = "video_short_answer: "

_FRAME_PREAMBLES: Tuple[str, ...] = (
    "The {n} images are frames of a video, in temporal order.",
    "Images 1-{n} are evenly spaced frames from one video, shown in order.",
    "These {n} images are frames sampled from a video, earliest first.",
    "Here are {n} frames from a video, in chronological order.",
)
_OBSERVATION_PREAMBLES: Tuple[str, ...] = (
    "Images 1-{n} are frames of a video showing my progress so far, in temporal order; "
    "Image {m} is my current observation.",
    "The first {n} images are frames from a video of what I have done so far, in order, and "
    "the last image (Image {m}) shows my current view.",
)


def uniform_frame_indices(n: int, k: int) -> List[int]:
    """Indices of ``k`` uniformly spaced frames of an ``n``-frame list: the midpoint of each of
    ``k`` equal segments, or every frame when ``n <= k``. Fixed for a given ``(n, k)``.

    :raises ValueError: If ``n`` or ``k`` is below 1.
    """
    if n < 1 or k < 1:
        raise ValueError(f"need n >= 1 and k >= 1, got n={n}, k={k}")
    if n <= k:
        return list(range(n))
    return [int((i + 0.5) * n / k) for i in range(k)]


def uniform_timestamps(start: float, end: float, k: int) -> List[float]:
    """Times (seconds) of ``k`` uniformly spaced frames of the span ``[start, end]``: the
    midpoint of each of ``k`` equal segments, as :func:`uniform_frame_indices` for frame lists.

    :raises ValueError: If ``end < start`` or ``k`` is below 1.
    """
    if k < 1 or end < start:
        raise ValueError(f"need k >= 1 and end >= start, got [{start}, {end}], k={k}")
    step = (end - start) / k
    return [start + (i + 0.5) * step for i in range(k)]


def frames_preamble(
    n_frames: int, rng: np.random.RandomState, *, with_observation: bool = False
) -> str:
    """The sentence telling the model the images are video frames in temporal order.

    :param n_frames: How many images are video frames.
    :param rng: The example's RNG stream (picks the wording).
    :param with_observation: One more image follows the frames: the current observation
        (EgoPlan).
    """
    if with_observation:
        if n_frames == 1:
            return "Image 1 is a frame of a video of my progress so far; Image 2 is my current observation."
        pool = _OBSERVATION_PREAMBLES
        return pool[rng.randint(len(pool))].format(n=n_frames, m=n_frames + 1)
    if n_frames == 1:
        return "The image is a frame of a video."
    return _FRAME_PREAMBLES[rng.randint(len(_FRAME_PREAMBLES))].format(n=n_frames)


def balanced_positions(
    n_yes: np.ndarray, n_no: np.ndarray, yes_fraction: float, seed: int
) -> np.ndarray:
    """Row positions, as many as rows, with the all-yes and all-no rows redrawn so that
    ``yes_fraction`` of the yes/no answers are yes (as near as the row counts allow).

    Verbatim port of mm_olmo ``random_subset.balanced_positions`` (``YesNoBalanceConfig``):
    rows with no yes/no answer, or with both, are kept once; the minority class is tiled and
    topped up without replacement, the majority class subsampled without replacement.

    :raises ValueError: If a class must be drawn from but has no rows.
    """
    yes = np.flatnonzero((n_yes > 0) & (n_no == 0))
    no = np.flatnonzero((n_no > 0) & (n_yes == 0))
    kept = np.setdiff1d(np.arange(len(n_yes)), np.concatenate([yes, no]))
    kept_yes, kept_no = n_yes[kept].sum(), n_no[kept].sum()
    a = n_yes[yes].mean() if len(yes) else 1.0
    b = n_no[no].mean() if len(no) else 1.0
    t, rows = yes_fraction, len(yes) + len(no)
    # solves (kept_yes + a*k) / (kept_yes + kept_no + a*k + b*(rows - k)) = t for k yes rows
    k = (t * (kept_yes + kept_no + b * rows) - kept_yes) / (a * (1 - t) + t * b)
    n_yes_rows = int(round(np.clip(k, 0, rows)))
    for pool, need in ((yes, n_yes_rows), (no, rows - n_yes_rows)):
        if need and not len(pool):
            raise ValueError(f"cannot draw {need} rows from an empty yes/no class")
    rng = np.random.RandomState(seed)
    return np.sort(
        np.concatenate([kept, _draw(yes, n_yes_rows, rng), _draw(no, rows - n_yes_rows, rng)])
    )


def _draw(rows: np.ndarray, k: int, rng: np.random.RandomState) -> np.ndarray:
    if not k:
        return rows[:0]
    reps, rest = divmod(k, len(rows))
    return np.concatenate([np.tile(rows, reps), rng.choice(rows, rest, replace=False)])


_MC_DIRECTIVE_RE = re.compile(
    r"\s*Please answer directly with the correct option\.?\s*$", re.IGNORECASE
)
_MC_OPTION_START_RE = re.compile(r"(?:^|(?<=\s))([A-H])\.\s")


def parse_inline_multiple_choice(
    question: str, answer: str
) -> Optional[Tuple[str, List[str], int]]:
    """Split an inline ``"stem A. x. B. y. ..."`` question into ``(stem, options, answer_idx)``.

    Port of mm_olmo ``er15_qa_datasets.parse_inline_multiple_choice``: media markers and the
    trailing ``"Please answer directly with the correct option."`` are dropped, option texts
    lose a trailing period.

    :returns: ``None`` when the text is not an inline multiple-choice block (fewer than two
        options, labels not ``A, B, C, ...`` in order, an empty stem or option, or an answer that
        is not one letter in range).
    """
    text = _MEDIA_TOKEN_RE.sub("", question)
    text = re.sub(r"\s+", " ", text).strip()
    text = _MC_DIRECTIVE_RE.sub("", text)
    starts = list(_MC_OPTION_START_RE.finditer(text))
    n = len(starts)
    if n < 2 or [m.group(1) for m in starts] != [chr(ord("A") + k) for k in range(n)]:
        return None
    stem = text[: starts[0].start()].strip()
    options = []
    for k, m in enumerate(starts):
        end = starts[k + 1].start() if k + 1 < n else len(text)
        options.append(text[m.end() : end].strip().rstrip(".").strip())
    letter = answer.strip().strip("()").rstrip(".").strip()
    if not stem or not all(options) or len(letter) != 1:
        return None
    answer_idx = ord(letter.upper()) - ord("A")
    if not 0 <= answer_idx < n:
        return None
    return stem, options, answer_idx


def _strip_media(text: str) -> str:
    return re.sub(r"[ \t]+", " ", _MEDIA_TOKEN_RE.sub(r"\1", text)).strip()


# ---------------------------------------------------------------------------------------------
# Clip enumeration (shared with src/scripts/data/extract_video_frames.py so the keys agree)
# ---------------------------------------------------------------------------------------------


def evud_clip_key(video: str) -> str:
    """Frame-index key of an EVUD clip: its ``video`` path relative to the EVUD root, without
    ``.mp4`` (``ego4d_vqa_videos/<video>/<clip>/<annotation>/0``)."""
    return video[: -len(".mp4")] if video.endswith(".mp4") else video


def star_clip_key(video_id: str, start: Any, end: Any) -> str:
    """Frame-index key of a STAR clip, mm_olmo's ``clip_id``: ``f"{video_id}_{start}_{end}"``
    with ``start`` and ``end`` as Python floats (``TJZ0P_7.7_15.7``)."""
    return f"{video_id}_{float(start)}_{float(end)}"


def _load_evud_rows(evud_home: str, subset: str) -> List[Dict[str, Any]]:
    """mm_olmo ``EvudConfig.build_data`` for one video member: rows with at least one
    non-empty ``(question, answer)`` turn."""
    path = join(evud_home, "ft_json", f"{subset}.json")
    if not os.path.isfile(path):
        raise OLMoConfigurationError(f"EVUD annotations {path!r} not found")
    with open(path) as f:
        raw = json.load(f)
    rows = []
    for row in raw:
        conv = row["conversations"]
        turns = []
        for q, a in zip(conv[::2], conv[1::2]):
            if q["from"] != "human" or a["from"] != "gpt":
                continue
            question = re.sub(r"(<video>|<image>)\s*", "", q["value"]).strip()
            answer = a["value"].strip()
            if question and answer:
                turns.append((question, answer))
        if turns:
            rows.append(
                dict(example_id=str(row["id"]), subset=subset, video=row["video"], turns=turns)
            )
    return rows


def evud_clips(
    evud_home: str = EVUD_HOME, subsets: Sequence[str] = EVUD_FRAME_SUBSETS
) -> List[Dict[str, Any]]:
    """The distinct EVUD clips of ``subsets``: ``{"key", "video" (absolute mp4 path), "start":
    None, "end": None}`` (the whole clip is sampled), in first-seen order."""
    seen: Dict[str, Dict[str, Any]] = {}
    for subset in subsets:
        for row in _load_evud_rows(evud_home, subset):
            key = evud_clip_key(row["video"])
            if key not in seen:
                seen[key] = dict(key=key, video=join(evud_home, row["video"]), start=None, end=None)
    return list(seen.values())


def _load_star_json(star_home: str, split: str = "train") -> List[Dict[str, Any]]:
    for name in (f"STAR_{split}_compressed.json", f"STAR_{split}_qa.json", f"STAR_{split}.json"):
        path = join(star_home, name)
        if os.path.isfile(path):
            with open(path) as f:
                return json.load(f)
    raise OLMoConfigurationError(f"No STAR {split} annotations under {star_home!r}")


def star_clips(
    star_home: str = STAR_HOME, charades_dir: str = CHARADES_DIR
) -> List[Dict[str, Any]]:
    """The distinct STAR train clips: ``{"key", "video" (absolute Charades mp4), "start",
    "end"}`` in first-seen order (mm_olmo ``STARConfig`` groups questions by the same clip)."""
    seen: Dict[str, Dict[str, Any]] = {}
    for ex in _load_star_json(star_home):
        key = star_clip_key(ex["video_id"], ex["start"], ex["end"])
        if key not in seen:
            seen[key] = dict(
                key=key,
                video=join(charades_dir, f"{ex['video_id']}.mp4"),
                start=float(ex["start"]),
                end=float(ex["end"]),
            )
    return list(seen.values())


def load_frame_index(frames_root: str, source: str) -> Dict[str, List[str]]:
    """Clip key -> absolute JPEG paths of the frames extracted for ``source`` (``evud`` /
    ``star``), read from ``<frames_root>/<source>/index/*.jsonl``. Clips the extractor could not
    decode (an ``error`` entry) are left out.

    :raises OLMoConfigurationError: If there is no index at all.
    """
    src_root = join(frames_root, source)
    parts = sorted(glob.glob(join(src_root, "index", "*.jsonl")))
    if not parts:
        raise OLMoConfigurationError(
            f"No frame index under {join(src_root, 'index')!r}: run "
            f"src/scripts/data/extract_video_frames.py --source {source} --output-root {frames_root}"
        )
    index: Dict[str, List[str]] = {}
    for part in parts:
        with open(part) as f:
            for line in f:
                entry = json.loads(line)
                if entry.get("frames"):
                    index[entry["key"]] = [join(src_root, p) for p in entry["frames"]]
    return index


def _require_coverage(name: str, n_with: int, n_all: int, min_coverage: float) -> None:
    if n_all == 0:
        raise OLMoConfigurationError(f"{name}: no rows")
    if n_with / n_all < min_coverage:
        raise OLMoConfigurationError(
            f"{name}: extracted frames cover {n_with:,} of {n_all:,} rows "
            f"({100 * n_with / n_all:.2f}% < {100 * min_coverage:.2f}%); finish the frame "
            "extraction (src/scripts/data/extract_video_frames.py) or lower min_frame_coverage"
        )
    if n_with < n_all:
        log.warning(f"{name}: {n_all - n_with:,} of {n_all:,} rows have no extracted frames")


def _open_rgb(path: str):
    from PIL import Image

    with Image.open(path) as im:
        return im.convert("RGB")


# ---------------------------------------------------------------------------------------------
# Shared dataset machinery
# ---------------------------------------------------------------------------------------------

#: One turn before rendering: (kind, payload). Kinds: ``"qa"`` raw question/answer (``user_qa``),
#: ``"short_answer"`` (``video_short_answer``), ``"mc"`` (question/options/answer_idx),
#: ``"caption"`` (``video_short_caption``).
_Turn = Tuple[str, Dict[str, Any]]


@dataclass
class _FramesConfigBase(Config):
    """Fields every frames source shares."""

    max_frames: int = MAX_FRAMES
    """Most images a clip is shown as (EgoPlan: frames + its current observation)."""
    max_crops: int = 1
    """Crops per frame (``1``: one crop each)."""
    max_sequence_length: Optional[int] = None
    """Tail-truncate the built sequence to this many tokens; ``None`` leaves it whole."""
    loss_token_weighting: str = "none"
    message_weight: Optional[float] = None
    token_ids: Molmo2TokenIds = field(default_factory=Molmo2TokenIds)
    """Image token IDs of the language model (the mixture sets them)."""
    message_format: SftMessageFormat = "qwen3"
    """``qwen3`` (released Molmo2) or ``olmo35`` (the Olmo 3.5 text SFT chat template)."""
    seed: int = 0

    def _validate_common(self) -> None:
        if self.max_frames < 2:
            raise OLMoConfigurationError(f"max_frames={self.max_frames} must be >= 2")
        if self.max_crops < 1:
            raise OLMoConfigurationError(f"max_crops={self.max_crops} must be >= 1")


class _FramesDataset(EpochSeededExamples):
    """``format_row`` -> frame paths + turns -> one multi-image conversation."""

    config: Any
    tokenizer: Any
    _formatter: SftFormatter
    _warned: int = 0

    def __len__(self) -> int:
        raise NotImplementedError

    def clip(self, index: int, rng: np.random.RandomState) -> Tuple[List[str], List[_Turn], bool]:
        """Frame paths (in temporal order), the clip's turns, and whether the last image is a
        current observation rather than a frame."""
        raise NotImplementedError

    def format_row(
        self, index: int, rng: np.random.RandomState
    ) -> Tuple[List[str], List[Tuple[str, str]]]:
        """The image paths and the rendered ``(user, assistant)`` turns of row ``index``."""
        paths, turns, with_observation = self.clip(index, rng)
        if not paths:
            raise ValueError(f"row {index} has no frames")
        n_frames = len(paths) - 1 if with_observation else len(paths)
        rendered = []
        for k, (kind, msg) in enumerate(turns):
            tag, body, answer = self._render(kind, msg, rng)
            if k == 0:
                preamble = frames_preamble(n_frames, rng, with_observation=with_observation)
                body = f"{preamble}\n{body}"
            if not str(answer).strip():
                raise ValueError(f"row {index} has an empty answer")
            rendered.append((tag + body, answer))
        return paths, rendered

    def _render(
        self, kind: str, msg: Dict[str, Any], rng: np.random.RandomState
    ) -> Tuple[str, str, str]:
        if kind == "qa":
            return "", msg["question"], msg["answer"]
        if kind == "short_answer":
            template = VIDEO_SHORT_ANSWER_PROMPTS[rng.randint(len(VIDEO_SHORT_ANSWER_PROMPTS))]
            return _VIDEO_SHORT_ANSWER_TAG, template.format(question=msg["question"]), msg["answer"]
        if kind == "caption":
            prompt = VIDEO_SHORT_CAPTION_PROMPTS[rng.randint(len(VIDEO_SHORT_CAPTION_PROMPTS))]
            return "", prompt, msg["text"]
        if kind == "mc":
            prompt, output, _ = self._formatter.template_options(
                dict(
                    question=msg["question"], options=msg["options"], answer_idx=msg["answer_idx"]
                ),
                True,
                rng,
            )
            return "", prompt, str(output)
        raise ValueError(f"unknown turn kind {kind!r}")

    def _build(self, index: int, epoch: Optional[int] = None) -> Dict[str, Any]:
        cfg = self.config
        rng = self.epoch_rng(index, epoch)
        paths, turns = self.format_row(index, rng)
        images = [_open_rgb(p) for p in paths]
        seq = encode_sft_example(
            self.tokenizer,
            images,
            [turns],
            max_crops=cfg.max_crops,
            max_images=len(images),
            loss_token_weighting=cfg.loss_token_weighting,
            message_weight=cfg.message_weight,
            shuffle_rng=rng,
            token_ids=cfg.token_ids,
            message_format=cfg.message_format,
        )
        return truncate_for_format(seq, cfg.max_sequence_length, cfg.token_ids, cfg.message_format)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return get_example_with_skip(self, index, len(self))


def _shuffled(turns: List[_Turn], rng: np.random.RandomState) -> List[_Turn]:
    if len(turns) < 2:
        return turns
    return [turns[i] for i in rng.permutation(len(turns))]


# ---------------------------------------------------------------------------------------------
# RoboVQA-STAR and EgoPlan (ER1.5 frame lists)
# ---------------------------------------------------------------------------------------------


@dataclass
class Er15QaFramesDatasetConfig(_FramesConfigBase):
    """RoboVQA-STAR or EgoPlan from the ER1.5 embodied-QA pack, as still frames.

    See the module docstring. The v4 kwargs: ``subset="robovqa_star", yes_fraction=0.5`` and
    ``subset="egoplan"``.
    """

    subset: str = "robovqa_star"
    """``"robovqa_star"`` or ``"egoplan"`` (:data:`ER15_FRAME_SUBSETS`)."""
    root: str = ER15_QA_HOME
    """The ER1.5 pack (``<root>/<subset>/{samples,media,report.json}``)."""
    holdout_dir: Optional[str] = ER15_HOLDOUT_DIR
    """Directory of the ER1.5 hold-out id files (:data:`ER15_HOLDOUT_FILES`). Required for a
    component that has one; ``None`` is refused for those."""
    yes_fraction: Optional[float] = None
    """Redraw all-yes / all-no rows so this fraction of yes/no answers is yes (stage 2: 0.5 on
    ``robovqa_star``); ``None`` keeps the rows as they are."""
    yes_seed: int = ER_YESNO_SEED
    """Seed of the yes/no redraw."""

    def validate(self) -> None:
        """:raises OLMoConfigurationError: On an unknown subset, a missing hold-out for a
        component that has one, or an out-of-range setting."""
        self._validate_common()
        if self.subset not in ER15_FRAME_SUBSETS:
            raise OLMoConfigurationError(
                f"subset={self.subset!r}; expected one of {ER15_FRAME_SUBSETS}"
            )
        if self.subset in ER15_HOLDOUT_FILES and self.holdout_dir is None:
            raise OLMoConfigurationError(
                f"{self.subset} has eval rows carved out in {ER15_HOLDOUT_FILES[self.subset]}; "
                "holdout_dir must be set"
            )
        if self.yes_fraction is not None and not 0.0 < self.yes_fraction < 1.0:
            raise OLMoConfigurationError(f"yes_fraction={self.yes_fraction} must be in (0, 1)")

    def build(self, tokenizer) -> "Er15QaFramesDataset":
        return Er15QaFramesDataset(self, tokenizer)


class Er15QaFramesDataset(_FramesDataset):
    """See :class:`Er15QaFramesDatasetConfig`."""

    def __init__(self, config: Er15QaFramesDatasetConfig, tokenizer):
        import pyarrow as pa
        import pyarrow.compute as pc

        from .dataset_compat import load_from_disk_compat

        config.validate()
        self.config = config
        self.tokenizer = tokenizer
        self._formatter = SftFormatter(seed=config.seed)
        self._component_dir = join(config.root, config.subset)
        report_path = join(self._component_dir, "report.json")
        if not os.path.isfile(report_path):
            raise OLMoConfigurationError(f"Missing ER1.5 QA build report {report_path!r}")
        with open(report_path) as f:
            report = json.load(f)
        if (
            report.get("status") != "complete"
            or report.get("schema_version") != _ER15_REPORT_SCHEMA_VERSION
        ):
            raise OLMoConfigurationError(
                f"ER1.5 component {config.subset} is not a complete schema-v2 build: "
                f"status={report.get('status')} schema={report.get('schema_version')}"
            )
        self._data = load_from_disk_compat(join(self._component_dir, "samples"))
        table = self._data.data
        rows = np.arange(len(self._data), dtype=np.int64)
        self.n_holdout = 0
        holdout_file = ER15_HOLDOUT_FILES.get(config.subset)
        if holdout_file is not None:
            assert config.holdout_dir is not None
            path = join(config.holdout_dir, holdout_file)
            if not os.path.isfile(path):
                raise OLMoConfigurationError(f"ER1.5 hold-out file {path!r} not found")
            with open(path) as f:
                ids = pa.array(sorted(set(json.load(f))), type=pa.string())
            drop = pc.is_in(table.column("example_id"), value_set=ids)
            drop_np = drop.to_numpy(zero_copy_only=False)
            self.n_holdout = int(drop_np.sum())
            rows = rows[~drop_np]
        self.n_rows = len(rows)
        if config.yes_fraction is not None:
            n_yes, n_no = self._yes_no_counts(table.column("chat"), rows)
            positions = balanced_positions(n_yes, n_no, config.yes_fraction, config.yes_seed)
            before = n_yes.sum() / max(1, n_yes.sum() + n_no.sum())
            after = n_yes[positions].sum() / max(1, n_yes[positions].sum() + n_no[positions].sum())
            log.info(
                f"er15 {config.subset}: yes rate of yes/no answers {before:.3f} -> {after:.3f} "
                f"(target {config.yes_fraction}, seed {config.yes_seed})"
            )
            rows = rows[positions]
        self._rows = rows

    @staticmethod
    def _yes_no_counts(chat, rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Per-row yes / no answer counts (mm_olmo ``yes_no_counts``: an answer matching
        ``^\\W*(yes|no)\\b``), read from the raw ``chat`` JSON without decoding it."""
        import pyarrow as pa
        import pyarrow.compute as pc

        chat = chat.take(pa.array(rows))
        counts = []
        for word in ("yes", "no"):
            hit = pc.match_substring_regex(
                chat, rf'"from": "gpt", "value": "\W*{word}\b', ignore_case=True
            )
            counts.append(hit.to_numpy(zero_copy_only=False).astype(np.int32))
        return counts[0], counts[1]

    def __len__(self) -> int:
        return len(self._rows)

    def _resolve(self, ref: str) -> str:
        bad = _BAD_MEDIA_PREFIX.get(self.config.subset)
        if bad:
            parts = ref.split("/")
            if len(parts) > 2 and parts[1] == bad:
                ref = "/".join([parts[0]] + parts[2:])
        return join(self._component_dir, ref)

    def raw_row(self, index: int) -> Dict[str, Any]:
        """The pack row behind dataset index ``index``."""
        return self._data[int(self._rows[index])]

    def clip(self, index: int, rng: np.random.RandomState) -> Tuple[List[str], List[_Turn], bool]:
        ex = self.raw_row(index)
        turns = json.loads(ex["chat"])
        roles = [t.get("from") for t in turns]
        if len(turns) != 2 or roles != ["human", "gpt"]:
            raise ValueError(f"{ex['example_id']}: expected one human/gpt pair, got {roles}")
        human, gpt = str(turns[0].get("value", "")), str(turns[1].get("value", "")).strip()
        images = [self._resolve(r) for r in ex["image_media"]]
        videos = [[self._resolve(r) for r in g] for g in ex["video_media"]]
        k = self.config.max_frames
        if self.config.subset == "robovqa_star":
            if videos or not images:
                raise ValueError(f"{ex['example_id']}: expected a frame list as images")
            paths = [images[i] for i in uniform_frame_indices(len(images), k)]
            question = _strip_media(human)
            if not question:
                raise ValueError(f"{ex['example_id']}: empty question")
            return paths, [("qa", dict(question=question, answer=gpt))], False
        # egoplan: one frame-list video + one current-observation image, inline MC.
        if len(videos) != 1 or len(images) != 1:
            raise ValueError(
                f"{ex['example_id']}: expected 1 video and 1 observation image, "
                f"got {len(videos)} and {len(images)}"
            )
        frames = videos[0]
        paths = [frames[i] for i in uniform_frame_indices(len(frames), k - 1)] + images
        parsed = parse_inline_multiple_choice(human, gpt)
        if parsed is None:
            raise ValueError(f"{ex['example_id']}: not an inline multiple-choice row")
        stem, options, answer_idx = parsed
        return paths, [("mc", dict(question=stem, options=options, answer_idx=answer_idx))], True


# ---------------------------------------------------------------------------------------------
# EVUD and STAR (offline-extracted mp4 frames)
# ---------------------------------------------------------------------------------------------


@dataclass
class EvudFramesDatasetConfig(_FramesConfigBase):
    """The egocentric EVUD members (mm_olmo ``EVUD_SFT_DATASETS_V6``) as still frames read from
    the offline extraction (``src/scripts/data/extract_video_frames.py --source evud``)."""

    subsets: Tuple[str, ...] = EVUD_FRAME_SUBSETS
    """Members to concatenate (a subset of :data:`EVUD_FRAME_SUBSETS`)."""
    evud_home: str = EVUD_HOME
    """EVUD root; only ``ft_json/`` is read."""
    frames_root: str = VIDEO_FRAMES_ROOT
    """Root of the extracted frames (``<frames_root>/evud/...``)."""
    min_frame_coverage: float = 0.99
    """Fewest share of rows that must have extracted frames; the build fails below it."""

    def validate(self) -> None:
        """:raises OLMoConfigurationError: On an unknown or empty member list or bad coverage."""
        self._validate_common()
        bad = [s for s in self.subsets if s not in EVUD_FRAME_SUBSETS]
        if bad or not self.subsets:
            raise OLMoConfigurationError(
                f"subsets={self.subsets}: expected a non-empty subset of {EVUD_FRAME_SUBSETS} "
                "(vsr is single-image and egoclip is not in the release)"
            )
        if not 0.0 <= self.min_frame_coverage <= 1.0:
            raise OLMoConfigurationError("min_frame_coverage must be in [0, 1]")

    def build(self, tokenizer) -> "EvudFramesDataset":
        return EvudFramesDataset(self, tokenizer)


class EvudFramesDataset(_FramesDataset):
    """See :class:`EvudFramesDatasetConfig`."""

    def __init__(self, config: EvudFramesDatasetConfig, tokenizer):
        config.validate()
        self.config = config
        self.tokenizer = tokenizer
        self._formatter = SftFormatter(seed=config.seed)
        index = load_frame_index(config.frames_root, "evud")
        rows = [r for s in config.subsets for r in _load_evud_rows(config.evud_home, s)]
        self.n_rows_total = len(rows)
        self._rows = []
        for r in rows:
            frames = index.get(evud_clip_key(r["video"]))
            if frames:
                self._rows.append(dict(r, frames=frames))
        _require_coverage("evud", len(self._rows), self.n_rows_total, config.min_frame_coverage)

    def __len__(self) -> int:
        return len(self._rows)

    def clip(self, index: int, rng: np.random.RandomState) -> Tuple[List[str], List[_Turn], bool]:
        row = self._rows[index]
        frames = row["frames"]
        paths = [frames[i] for i in uniform_frame_indices(len(frames), self.config.max_frames)]
        if row["subset"] == "hm3d_captioning":
            # mm_olmo: no `question`, the formatter draws a caption prompt; EVUD's canned
            # "What is happening in the video?" is not carried.
            return paths, [("caption", dict(text=row["turns"][0][1]))], False
        turns: List[_Turn] = [("short_answer", dict(question=q, answer=a)) for q, a in row["turns"]]
        return paths, _shuffled(turns, rng), False


def _split_into_groups(lst: List[Any], max_group_size: int) -> List[List[Any]]:
    """mm_olmo ``util.split_into_groups``: the fewest groups of at most ``max_group_size``,
    sizes as even as possible."""
    if max_group_size == 1:
        return [[x] for x in lst]
    n_groups = (len(lst) + max_group_size - 1) // max_group_size
    per_group, remainder = divmod(len(lst), n_groups)
    groups, ix = [], 0
    for _ in range(n_groups):
        size = per_group + (1 if remainder > 0 else 0)
        remainder -= 1
        groups.append(lst[ix : ix + size])
        ix += size
    return groups


@dataclass
class StarFramesDatasetConfig(_FramesConfigBase):
    """STAR train (mm_olmo ``STARConfig(max_per_video=10)``) as still frames read from the
    offline extraction (``src/scripts/data/extract_video_frames.py --source star``).

    mm_olmo trains each question twice, open-ended and multiple choice, as attention-isolated
    sibling branches. Here a clip's questions are later turns of ONE conversation, where the
    second form of a question would see the answer to the first, so with ``answer_type="all"``
    each question appears once per example, in a form drawn per ``(seed, index, epoch)``
    (both forms over epochs). Questions are grouped as mm_olmo groups messages
    (``split_into_groups``), at most ``max_per_clip`` per example: 5 questions is mm_olmo's 10
    messages, so the example count is mm_olmo's.
    """

    star_home: str = STAR_HOME
    """STAR annotations root (``STAR_train_compressed.json``)."""
    frames_root: str = VIDEO_FRAMES_ROOT
    """Root of the extracted frames (``<frames_root>/star/...``)."""
    answer_type: str = "all"
    """``"open_ended"``, ``"multi_choice"`` or ``"all"`` (either form, drawn per example)."""
    max_per_clip: int = 5
    """Most questions per example (mm_olmo ``max_per_video=10`` messages, two per question)."""
    min_frame_coverage: float = 0.99
    """Fewest share of clips that must have extracted frames; the build fails below it."""

    def validate(self) -> None:
        """:raises OLMoConfigurationError: On an out-of-range setting."""
        self._validate_common()
        if self.answer_type not in ("open_ended", "multi_choice", "all"):
            raise OLMoConfigurationError(f"answer_type={self.answer_type!r}")
        if self.max_per_clip < 1:
            raise OLMoConfigurationError("max_per_clip must be >= 1")
        if not 0.0 <= self.min_frame_coverage <= 1.0:
            raise OLMoConfigurationError("min_frame_coverage must be in [0, 1]")

    def build(self, tokenizer) -> "StarFramesDataset":
        return StarFramesDataset(self, tokenizer)


class StarFramesDataset(_FramesDataset):
    """See :class:`StarFramesDatasetConfig`."""

    def __init__(self, config: StarFramesDatasetConfig, tokenizer):
        config.validate()
        self.config = config
        self.tokenizer = tokenizer
        self._formatter = SftFormatter(seed=config.seed)
        index = load_frame_index(config.frames_root, "star")
        # clip key -> one list of alternative forms per question
        clip_questions: Dict[str, List[List[_Turn]]] = {}
        self.n_no_answer = 0
        for ex in _load_star_json(config.star_home):
            key = star_clip_key(ex["video_id"], ex["start"], ex["end"])
            forms: List[_Turn] = []
            if config.answer_type in ("open_ended", "all"):
                forms.append(("short_answer", dict(question=ex["question"], answer=ex["answer"])))
            if config.answer_type in ("multi_choice", "all"):
                options = [c["choice"] for c in ex["choices"]]
                # mm_olmo `format_options_and_answer`: the last choice equal to the answer.
                hits = [i for i, o in enumerate(options) if o == ex["answer"]]
                if hits:
                    forms.append(
                        ("mc", dict(question=ex["question"], options=options, answer_idx=hits[-1]))
                    )
                else:
                    self.n_no_answer += 1
            questions = clip_questions.setdefault(key, [])
            if forms:
                questions.append(forms)
        self.n_clips_total = sum(1 for q in clip_questions.values() if q)
        self._rows: List[Tuple[List[str], List[List[_Turn]]]] = []
        n_clips = 0
        for key, questions in clip_questions.items():
            frames = index.get(key)
            if not questions or not frames:
                continue
            n_clips += 1
            for group in _split_into_groups(questions, config.max_per_clip):
                self._rows.append((frames, group))
        _require_coverage("star", n_clips, self.n_clips_total, config.min_frame_coverage)

    def __len__(self) -> int:
        return len(self._rows)

    def clip(self, index: int, rng: np.random.RandomState) -> Tuple[List[str], List[_Turn], bool]:
        frames, group = self._rows[index]
        paths = [frames[i] for i in uniform_frame_indices(len(frames), self.config.max_frames)]
        turns = [forms[rng.randint(len(forms))] for forms in group]
        return paths, _shuffled(turns, rng), False
