"""Object-affordance pointing (Molmo3 stage 2's ``affordance`` group).

Ports mm_olmo's ``AffordancePointTrainConfig`` (``olmo/data/affordance_datasets.py:127``, main
``56751718``) over its two contamination-filtered releases: HOVA (3DOI, Ego4D, EPIC-KITCHENS and
HANDAL frames, 169,720 positive train rows, 169,529 after the eval filter) and ReasonAff (4,185
positive train rows, 3,651 after it). Every row
asks one free-form affordance question about one image ("I am about to fold this clothing item,
where should I place my hand?") and is answered with one point per part-mask component.

Rendering, in the Molmo2 text-point format the other pointing sources use:

* the **question** is the row's ``problem`` verbatim. With :attr:`~AffordancePointsDatasetConfig.
  bare_prompt_rate` an imperative "Point to the ..." question is asked as the bare noun phrase
  ("the handle of the mug"), as Molmo3's release does for HOVA at 0.5;
* the **answer** is ``<points coords="1 1 XXX YYY ...">label</points>``. Molmo3 gives these rows
  no label (its point tokens carry none; its text path would fall back to the whole question), so
  the label is the row's object: HOVA's ``label_noun`` ("laundry machine") and ReasonAff's object
  and part ("bucket handle"). ``answer_label="question"`` reproduces mm_olmo's text fallback.

Filters:

* only the ``train`` split of each ``release.parquet`` (``val`` is the builder's held-out split;
  the two share no image). Never the raw ``affordance-R1`` train parquet, which near-duplicates
  65.5% of the ReasonAff test images;
* negatives (zero-point rows) dropped, as in the release (``drop_negatives``);
* :data:`HOVA_EGO4D_TEST_NEAR_DUPS` and :data:`REASONAFF_EVAL_NEAR_DUPS`
  (``exclude_eval_near_duplicates``): images the release kept that near-duplicate (NCC >= 0.95)
  an affordance test image. The builders NCC-deduplicated both releases against the ReasonAff test
  split and the AFF eval before release; a later recheck found 97 HOVA Ego4D frames that are
  adjacent frames of the HOVA Ego4D test split (``ego4d_dup_intent.parquet``), and ReasonAff,
  whose photos come from AGD20K, shares 83 photos with the ``agd20k_gt`` eval set. Molmo3 trained
  on both; this port drops them.

The parquets embed the image bytes (HOVA 19.9 GB), so only the metadata columns are held in
memory; an example reads its image from its parquet row group.
"""

from __future__ import annotations

import functools
import io
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np

from olmo_core.config import Config
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_tokens import Molmo2TokenIds

from .grounding import normalize_points, pointing_answer
from .message_sequence import encode_sft_example
from .sft_common import (
    EpochSeededExamples,
    SftMessageFormat,
    sft_example_rng,
    truncate_for_format,
    validate_sft_message_format,
)

__all__ = [
    "AFFORDANCE_DATA_ROOT",
    "AFFORDANCE_SUBSETS",
    "HOVA_EGO4D_TEST_NEAR_DUPS",
    "REASONAFF_EVAL_NEAR_DUPS",
    "AffordancePointsDatasetConfig",
    "AffordancePointsDataset",
    "bare_phrase",
]

log = logging.getLogger(__name__)

AFFORDANCE_DATA_ROOT = "/weka/oe-training-default/chrisk/data/affordance/object/points_train"
"""Root of the affordance releases (mm_olmo ``AFFORDANCE_TRAIN``); the v4 copy lives under the
``affordance/points_train`` subpath of the stage-2 v4 data tree."""

AFFORDANCE_SUBSETS: Dict[str, str] = {
    "hova": "hova/out/release.parquet",
    "reasonaff": "reasonaff/out/release.parquet",
}
"""Each subset's release parquet, relative to :data:`AFFORDANCE_DATA_ROOT`."""

AnswerLabel = Literal["object", "question"]

_METADATA_COLUMNS = ("id", "problem", "points", "img_width", "img_height", "split", "is_negative")
_LABEL_COLUMNS = {
    "hova": ("label_noun", "image_id"),
    "reasonaff": ("object_class", "part_name", "group_id"),
}

_IMPERATIVE = re.compile(
    r"^(?:point to|point at|find|show me|locate|indicate|identify|mark|highlight)\s+(?=the\b)",
    re.I,
)


def bare_phrase(question: str) -> str:
    """``question`` as a bare noun phrase if it is an imperative followed by "the ...", else
    unchanged (mm_olmo ``_bare_phrase``).

    :param question: An affordance question.

    :returns: E.g. ``"the handle of the mug"`` for ``"Point to the handle of the mug."``.
    """
    m = _IMPERATIVE.match(question)
    if not m:
        return question
    return question[m.end() :].rstrip(" .")


@dataclass
class AffordancePointsDatasetConfig(Config):
    """Affordance pointing from one release parquet (see the module docstring)."""

    subset: str = "hova"
    """``"hova"`` or ``"reasonaff"`` (:data:`AFFORDANCE_SUBSETS`)."""
    data_root: str = AFFORDANCE_DATA_ROOT
    """Directory holding the releases, laid out as :data:`AFFORDANCE_SUBSETS`."""
    split: str = "train"
    """The release split to read: ``"train"``, or ``"val"`` for inspection only."""
    drop_negatives: bool = True
    """Drop the zero-point rows, as the release does (they would answer "There are none.")."""
    bare_prompt_rate: float = 0.0
    """Chance an imperative "Point to the ..." question is asked as its bare noun phrase (the
    release uses 0.5 for HOVA, 0 for ReasonAff)."""
    exclude_eval_near_duplicates: bool = True
    """Drop :data:`HOVA_EGO4D_TEST_NEAR_DUPS` / :data:`REASONAFF_EVAL_NEAR_DUPS`."""
    answer_label: AnswerLabel = "object"
    """Text inside the points tag: the row's object (``"object"``) or its question
    (``"question"``, mm_olmo's text-format fallback)."""
    max_crops: int = 8
    p_high_res: float = 0.0
    """Probability that an example's image is cut into up to 24 crops instead of ``max_crops``
    (Molmo2's per-example high-resolution draw; see :class:`.academic_dataset.AcademicDatasetConfig`).
    0 keeps every example at ``max_crops``."""
    loss_token_weighting: str = "none"
    message_weight: Optional[float] = None
    max_sequence_length: Optional[int] = None
    """Tail-truncate the built sequence to this many tokens (``None``: no limit)."""
    token_ids: Molmo2TokenIds = field(default_factory=Molmo2TokenIds)
    """Image token IDs of the language model (set by the mixture)."""
    message_format: SftMessageFormat = "qwen3"
    """``"qwen3"`` (released Molmo2) or ``"olmo35"`` (the Olmo 3.5 chat template)."""
    seed: int = 0

    def validate(self):
        if self.subset not in AFFORDANCE_SUBSETS:
            raise OLMoConfigurationError(
                f"subset must be one of {sorted(AFFORDANCE_SUBSETS)}, got {self.subset!r}"
            )
        if self.split not in ("train", "val"):
            raise OLMoConfigurationError(f"split must be 'train' or 'val', got {self.split!r}")
        if not 0.0 <= self.bare_prompt_rate <= 1.0:
            raise OLMoConfigurationError("bare_prompt_rate must be in [0, 1]")
        if self.answer_label not in ("object", "question"):
            raise OLMoConfigurationError(
                f"answer_label must be 'object' or 'question', got {self.answer_label!r}"
            )
        if self.max_crops < 1:
            raise OLMoConfigurationError("max_crops must be positive")
        validate_sft_message_format(self.message_format)

    @property
    def parquet_path(self) -> str:
        """This subset's release parquet."""
        return os.path.join(self.data_root, AFFORDANCE_SUBSETS[self.subset])

    def build(self, tokenizer) -> "AffordancePointsDataset":
        self.validate()
        return AffordancePointsDataset(self, tokenizer)


@functools.lru_cache(maxsize=4)
def _parquet_file(path: str, pid: int):
    import pyarrow.parquet as pq

    del pid  # part of the key only: a forked worker opens its own handle
    return pq.ParquetFile(path)


class AffordancePointsDataset(EpochSeededExamples):
    """Map-style affordance pointing over the kept rows of one release parquet."""

    def __init__(self, config: AffordancePointsDatasetConfig, tokenizer):
        import pyarrow.parquet as pq

        self.config = config
        self.tokenizer = tokenizer
        self._warned = 0
        pf = pq.ParquetFile(config.parquet_path)
        columns = list(_METADATA_COLUMNS) + list(_LABEL_COLUMNS[config.subset])
        table = pf.read(columns=columns)
        meta = {c: table.column(c).to_pylist() for c in columns}
        n = table.num_rows
        keep = np.array([s == config.split for s in meta["split"]], dtype=bool)
        if config.drop_negatives:
            keep &= ~np.array(meta["is_negative"], dtype=bool)
        if config.exclude_eval_near_duplicates:
            keep &= ~self._near_duplicate_mask(meta, n)
        self._rows = np.flatnonzero(keep)
        self._meta = meta
        sizes = [pf.metadata.row_group(g).num_rows for g in range(pf.metadata.num_row_groups)]
        self._group_starts = np.concatenate([[0], np.cumsum(sizes)])
        log.info("affordance %s/%s: %d of %d rows kept", config.subset, config.split, len(self), n)

    def _near_duplicate_mask(self, meta: Dict[str, List[Any]], n: int) -> np.ndarray:
        if self.config.subset == "hova":
            dups = {f"ego4d/{name}" for name in HOVA_EGO4D_TEST_NEAR_DUPS}
            return np.array([i in dups for i in meta["image_id"]], dtype=bool)
        groups = set(REASONAFF_EVAL_NEAR_DUPS)
        return np.array([g in groups for g in meta["group_id"]], dtype=bool)

    def __len__(self) -> int:
        return len(self._rows)

    def label(self, row: int) -> str:
        """The answer label of parquet row ``row``."""
        m = self._meta
        if self.config.answer_label == "question":
            return str(m["problem"][row])
        if self.config.subset == "hova":
            return str(m["label_noun"][row]).strip().lower()
        obj = str(m["object_class"][row] or "").strip()
        part = str(m["part_name"][row] or "").strip()
        return " ".join(x for x in (obj, part) if x).lower()

    def format_row(self, index: int, rng: np.random.RandomState) -> Tuple[str, str]:
        """``(question, answer)`` of kept row ``index``."""
        cfg = self.config
        row = int(self._rows[index])
        m = self._meta
        question = str(m["problem"][row])
        label = self.label(row)
        if cfg.bare_prompt_rate and rng.random() < cfg.bare_prompt_rate:
            question = bare_phrase(question)
        w, h = int(m["img_width"][row]), int(m["img_height"][row])
        xy = np.asarray(m["points"][row] or [], dtype=np.float64).reshape(-1, 2)
        norm = normalize_points(xy, point_scale=None, image_size=(w, h)) if len(xy) else xy
        return question, pointing_answer(norm, label, "pointing")

    def load_image(self, index: int):
        """The decoded image of kept row ``index``."""
        from PIL import Image

        row = int(self._rows[index])
        group = int(np.searchsorted(self._group_starts, row, side="right") - 1)
        pf = _parquet_file(self.config.parquet_path, os.getpid())
        cell = pf.read_row_group(group, columns=["image"]).column(0)[
            row - int(self._group_starts[group])
        ]
        return Image.open(io.BytesIO(cell.as_py()["bytes"])).convert("RGB")

    def __getitem__(self, index: int) -> Dict[str, np.ndarray]:
        return self._build(index)

    def _build(self, index: int, epoch: Optional[int] = None) -> Dict[str, np.ndarray]:
        cfg = self.config
        rng = sft_example_rng(cfg.seed, index, self.resolve_epoch(epoch), cfg.message_format)
        question, answer = self.format_row(index, rng)
        seq = encode_sft_example(
            self.tokenizer,
            self.load_image(index),
            [(question, answer)],
            max_crops=cfg.max_crops,
            p_high_res=cfg.p_high_res,
            loss_token_weighting=cfg.loss_token_weighting,
            message_weight=cfg.message_weight,
            shuffle_rng=rng,
            token_ids=cfg.token_ids,
            message_format=cfg.message_format,
        )
        return truncate_for_format(seq, cfg.max_sequence_length, cfg.token_ids, cfg.message_format)


HOVA_EGO4D_TEST_NEAR_DUPS: Tuple[str, ...] = (
    "0377792b-7b1e-4d67-86fd-f50c9257ea85_0023710.jpg",
    "0a76a002-ec78-4f91-b4b1-0c9f4a9ab8e5_0025978.jpg",
    "0c8c2f4b-a006-47ca-8826-133af1dfb632_0000190.jpg",
    "13b99328-83c3-46ac-bf83-43cba4473489_0006300.jpg",
    "150c7fa0-941b-4565-aff6-e83c7b6daf31_0063958.jpg",
    "1fae6ecb-2ad9-4160-b388-c34e7d018915_0026486.jpg",
    "28313dbe-ad68-43cb-bb72-602d5600d15a_0008905.jpg",
    "291953b9-d7f3-403b-8b8a-7aa935847064_0001226.jpg",
    "2967f13e-d2af-4154-b593-d38d61e223d7_0053562.jpg",
    "2c84e6a0-2a0b-4de8-ae99-aedbc871dffa_0000723.jpg",
    "2c84e6a0-2a0b-4de8-ae99-aedbc871dffa_0008625.jpg",
    "2d29b45a-169b-453f-8050-98ec147b0ccf_0016494.jpg",
    "2d29b45a-169b-453f-8050-98ec147b0ccf_0016547.jpg",
    "2d8e9dad-9b5a-4d0a-b749-591121c8f84b_0022580.jpg",
    "2d8e9dad-9b5a-4d0a-b749-591121c8f84b_0022742.jpg",
    "33052ab8-d0af-414c-8655-3046c6990f3c_0012258.jpg",
    "3410d16d-3450-440c-bd3c-e8140e1facce_0052343.jpg",
    "36bff607-9c5d-43f4-97d2-38ad79e5220c_0007936.jpg",
    "38473fe0-8311-44f0-a976-46a1eef5c6d6_0003241.jpg",
    "3a441dbe-7d0e-4781-8fbb-d47342735581_0032643.jpg",
    "3b8a77f0-153c-4e93-82f9-ae2aa84596ed_0039950.jpg",
    "3e08beb0-9108-4e77-b2ae-80f91ceac474_0003644.jpg",
    "3e08beb0-9108-4e77-b2ae-80f91ceac474_0003968.jpg",
    "3e4ffe07-a54f-42b6-9a0b-b093adad26e8_0122011.jpg",
    "4220db3a-4708-4fd1-ab67-0ef1586906cd_0003710.jpg",
    "439a78ee-4776-4b70-9ac2-896f9f22f44c_0011538.jpg",
    "45e463b2-bdd5-407a-ab5c-8a5c5534e078_0003571.jpg",
    "460e3501-ff8e-4dcf-b47b-c298b9c46006_0002952.jpg",
    "4894e32d-7aab-4717-981c-9bfc1eac6aa4_0070791.jpg",
    "4aeb7f3c-855a-4c66-b3d9-02b0eb963883_0009150.jpg",
    "4f52acb9-9f42-4424-a4ac-2d3bc8fd5a5f_0019225.jpg",
    "50f3b696-607d-4a2b-964d-58f4ebd7f019_0094660.jpg",
    "51224e32-3d6c-4148-9eea-7b73da751f25_0007236.jpg",
    "5122adb8-0559-4f92-8077-4a99463ca09d_0025015.jpg",
    "542bd8e2-37a1-49be-8f4c-0fedeb1cc9f1_0001506.jpg",
    "5a578256-a7ac-4c36-87be-d77e6f743aee_0004543.jpg",
    "5c2e910c-84e0-4042-b5d6-880a731c3e67_0000962.jpg",
    "5c2e910c-84e0-4042-b5d6-880a731c3e67_0002205.jpg",
    "5c2e910c-84e0-4042-b5d6-880a731c3e67_0003775.jpg",
    "63b9e64a-60ae-4d86-81fa-2253776cc8e9_0006809.jpg",
    "6b889d80-1c10-413c-9532-fbd629305a43_0058055.jpg",
    "6d9f116a-3602-480b-a635-f7109250c8aa_0009401.jpg",
    "70c8bd4f-bfe1-4fb5-82ad-7d763cc28935_0004665.jpg",
    "70d5b21a-832a-4f4d-af82-807731a08ece_0029632.jpg",
    "712ef11e-dc19-4fe1-ae66-0d9ec934196e_0057507.jpg",
    "73139ac7-aa0a-4119-bf90-81a94a3f8c55_0010302.jpg",
    "763509f4-203d-4e4b-bb42-67eb9839874b_0003132.jpg",
    "7844c399-e3ce-42f7-a31b-324d477217aa_0025127.jpg",
    "799cca28-da4a-463b-8ac6-f69a0b496c45_0074916.jpg",
    "7b016e40-d10a-43b3-9222-cb4787a95432_0002766.jpg",
    "7b016e40-d10a-43b3-9222-cb4787a95432_0008098.jpg",
    "7b354894-82a8-4110-860b-44d4d7798373_0027712.jpg",
    "7bc5387f-93a3-48ca-bd33-bd01fbb43c54_0003027.jpg",
    "826e419a-8788-484f-9543-550964666762_0053959.jpg",
    "85c33c5b-b611-452e-afc4-fb9963206e38_0008460.jpg",
    "87e3ea8a-ea85-45ff-a5ef-8a9ac28cc221_0018525.jpg",
    "8c1b30cd-f67f-479a-b723-7367528ccb8e_0028804.jpg",
    "918c1f07-e923-4ca7-bebc-779c3ef01222_0000631.jpg",
    "93357145-49fb-4128-b5da-25bc9602daf0_0045212.jpg",
    "93f78437-229d-4824-a8c1-68d9b17e754d_0009031.jpg",
    "946c850d-de94-4056-8c44-abce8f395a04_0022033.jpg",
    "952f40df-b1d7-4562-afe4-2a4ff569e949_0070853.jpg",
    "97e4effd-1b19-4e02-982d-692f8cb21b9f_0010537.jpg",
    "99fa0600-e9a0-46bb-bb9c-15db7e3e7214_0021213.jpg",
    "99fa0600-e9a0-46bb-bb9c-15db7e3e7214_0021565.jpg",
    "9a63a726-df18-4114-9113-86e04fba8eff_0032545.jpg",
    "9b9364bc-a51c-43a1-a82e-628c4078d5c2_0003781.jpg",
    "a0d60a9f-380d-42d8-b73d-b652f639b060_0018751.jpg",
    "a2782998-77b3-47a5-ac62-ce483a420711_0021204.jpg",
    "a2782998-77b3-47a5-ac62-ce483a420711_0044720.jpg",
    "a3c4eb3f-2d62-4730-8476-6c161d0a75ea_0001421.jpg",
    "a69ae4a8-8e1d-47c1-bbd0-de2bb4a33fca_0011470.jpg",
    "a77c0e56-3880-48bf-b6bf-9d46c6a42fc7_0309745.jpg",
    "a80515ff-59ca-4d48-8769-94ca8d588973_0000695.jpg",
    "ab23f96e-d41f-411f-9923-c6d7ed0c0eb7_0009869.jpg",
    "ab5dc330-1bd2-40f2-87c1-dffd374e19a1_0029136.jpg",
    "aeadb544-fd9f-4bb8-bfbd-fbefd899ec8e_0018543.jpg",
    "b6ae365a-dd70-42c4-90d6-e0351778d991_0008834.jpg",
    "bcb6ca41-64ea-4c2b-90c7-1e523a5a324e_0041635.jpg",
    "c431062e-857c-4e9f-ad5c-94f925acc822_0015138.jpg",
    "c6c0171a-50b6-4541-b7d8-daee89bef013_0012592.jpg",
    "ca904341-e8f2-4d13-953f-fd7c8e276973_0030276.jpg",
    "ca904341-e8f2-4d13-953f-fd7c8e276973_0030291.jpg",
    "cd8282c8-528e-4da8-97d2-2987ca818ff0_0008029.jpg",
    "d2de811c-9255-4c4f-8a54-a2fc65527f59_0028716.jpg",
    "d6e25033-e0dd-47e0-8ef5-b0cb7ba56818_0030507.jpg",
    "d78e3794-6f26-4e01-a2ce-08696774c056_0026580.jpg",
    "d8c894ab-7b08-4983-9e80-fdb5d6ee0202_0143748.jpg",
    "da32ff6e-27b2-47e6-b38f-dbf7a36b5f4d_0015447.jpg",
    "dc496391-e201-4f7a-a2b9-1aca69a171e7_0080879.jpg",
    "e9ab9c6c-acbf-45e7-bc5d-d7b305973f37_0065446.jpg",
    "edc1869c-8a97-44fd-ab47-63fda4a54df9_0001851.jpg",
    "f19d037c-2731-4f4f-a850-bfbcb20d6f68_0033475.jpg",
    "f323d145-bed9-41ad-94e4-7a9d12db9825_0015241.jpg",
    "f3e79f6b-3b27-4aa6-a270-55a6424fd974_0017172.jpg",
    "f3e79f6b-3b27-4aa6-a270-55a6424fd974_0017217.jpg",
    "fa21a282-6099-45cd-a4a7-39daf7973ec0_0030642.jpg",
)
"""HOVA Ego4D train frames (``image_id`` without the ``ego4d/`` prefix) that near-duplicate a HOVA
Ego4D test frame (NCC >= 0.95): ``train_img`` of the builder's recheck
``hova/out/ego4d_dup_intent.parquet``. 97 frames, 191 positive train rows."""

REASONAFF_EVAL_NEAR_DUPS: Tuple[str, ...] = (
    "02dd451c37168e9270e1eed8298fbdfb5116ef00",
    "03b3bec4253715e8d48d06a4953615fda11a094f",
    "06b15d69aa2687cb9accc2f0e36f483f5d08dab7",
    "0a8de2030c4360d467367c405fc729fae9543d0f",
    "0e5d484428ee7e1dbceaf59f604845597e4434c4",
    "0feb0e2e4c200f6faebd3bfb74974b7c6e1aaacc",
    "15823b83a76c1402d4d7ee924ab02fb86f6cef4a",
    "192b89ea824fff37afeda84d905e84ecc8845d4b",
    "19ffde84f5f40def5b42361651912ebdbfd74b12",
    "1aff7de5c6049fa53c18fed442ea4962450a3206",
    "1c91cd9355f65f6fe60cc8fa214d66382d75d5c3",
    "2133191fb6a262c76ae6ccc3ed2e214c271a968f",
    "2c15e07fbcd34ef91806bd5e280373fbb740623a",
    "2cb983c986c5475736300b23f253e757255239c5",
    "2e799e2ed3cff1921159bef5744cff370a8a83e5",
    "300d98655bdee5e32939c0d959b0b58fc5e3e62e",
    "321e062c2e30520c5aff6fd47e9c3053ab691856",
    "3281012915195ae08b10c6dad9fb1b410b3b24ab",
    "361b39fb34d961701e996f1b8cec5d48874607cc",
    "3cdfb2ad7e1ec88086b688a1fa7c9109dffbcd42",
    "425a3aa09244920d3d12ce30053ca60b340a4132",
    "4573f5b14bdfd340ac878695c6d5cb48cc385d82",
    "47b8056a62e579f002dea94b64914f7cb3f9d13c",
    "4d800285770fa6f0f992ade4139b700cea0eafa5",
    "50d928d8c59de85169c87b29c89ad2d72176a6bb",
    "55f8a55574d1a67cc1dbc0d9cebdb62e7f70936b",
    "59c7c2920b1e3c20ddcc73cd95e432bfeab8c943",
    "5dcae7dedeae22cb6864d4cc3809c1458c9dcf77",
    "5f1ed3275031b054665689ce5fcbc3ada1bbb33b",
    "601fb23ca65f5cd9fad7a526b83e212c11aca974",
    "605e46c1c7be61f14b93df469be055807b5434f5",
    "64337e45b26241f14ccc60adec0f70853e0ea809",
    "64d318951970d425bcb49bfead8e87a0f12cc789",
    "6a02fbc245e8238384e4fc1daf9d8a2798fb2dbc",
    "6b2ff1fa137202a52c963dcca106b8a0462fcee1",
    "70cd1fd37ebb8d93882f5c80415ea2716bc6e23a",
    "725d9b83665a168d7829105dade3d792f487ff0d",
    "73d265e39d0b5ecac8887074bf27890706cf6b70",
    "77d5560de4d407d1b8b6b0a4bf5ab5383716f22b",
    "7b3ec7d83c12e9ea068bee2fa9c8ba8e5ca62d6f",
    "7dacda5b3f2ef4d774417ec2320a494dbe34c024",
    "80c8302c62715acaa63ccd85d7b1800921132373",
    "8297f80c9b670f676cdec03fb1b9a1e1052b2bb5",
    "82e95bb26a4f3bd57b4a9bf8e650abbe03bf4378",
    "862487dfd2440556aeafade72c5bd180f3fb8e21",
    "89810a1d799813cde16bb432a31c4cc79488fdaf",
    "927a84e00857828b9940ab89fed63ce712c7efbf",
    "96eb55d472bb4e27466ade98aae6ee78a3dfef38",
    "9d5f04fe7b69efeda520537248325fd4880ae96a",
    "9fbe5948b969774ab59ece1232d5192322f2180b",
    "a197f394e25c288ba3c5051234c2e0501867d426",
    "a3e6b767090e7e0b02878424fb1f47a11490987a",
    "a4e323e4e6248a69ef5e75bf49ad4a86e2fd76c5",
    "a7e542f9c74e598c9adfbc14b48f539a61c70fa1",
    "a87ce455984aaeec2900356fa5d32f445e3ed7d8",
    "a88ecceb37b0d054cc24198ee54df1bc99061bdc",
    "aa047d84d45fa3ae63a1921d4cf38458cde79c15",
    "aa14095267c7a4816cf0069cf2c7fb8ed3a88e94",
    "aa904e1eaf734703cd3fd06a680725860ca2fc3e",
    "afcc06a19de0cab14c65995b35d02e1fff3bf6b0",
    "b05f89824a5260625a6b12f276c1415530815ded",
    "b06839f8e8a62bf7bb6b4ab7f3dd38b3113562ac",
    "b2a0d2028a72d1083b640441d7cff6a20b5689d7",
    "b5666ee0070e46534028e29737f98ce2aca77acf",
    "b63c8994bb3bf3d47e30b1c5602429bf7628c08d",
    "b85c5f59506ebb3641a8fbd7febf8dd985070bec",
    "b8a91d0e205f568d6a2b29ff3b78f226ea59f396",
    "bb849f301803ff3d0e444370326fa66bb6f14a30",
    "bc39aaf20eb0f30830cb1d720966153e4a452509",
    "bee6f4b6a1438cfb7815e312187c876c10c2e847",
    "c444261f3adde511ed4674ebcc6530fe7e6b8cec",
    "c8a89414620e96ce32938a18fe6406f7191b7b8e",
    "c8a8a2ae08f9183df9651b28b812218ac84abe8a",
    "cad16c24f26183376735c4a3a73b8e2501f2ef82",
    "cb70fdb33e0531b92a91e68aa81adbe72a86c6ae",
    "d27a3c4f5b8377afe03ab83179266393b3a8bdd4",
    "d6a3425f079cedd528d2e004c94ab1c0459e95a2",
    "e3a54872746ac8e1ad1dd42eb62a58d0d08455bf",
    "e417ad0b4567f16f60a8f3df17431009009d083d",
    "ea52e82e8985a9af05a6e4ef4b72e42a20df565a",
    "f623b31e6425efffc6ca3dbf55a0baa5df2ca68a",
    "f72d0218bd6b31e583d26d28e8830e9c7771f282",
    "fcb79e0fbc583ab891a1a41c221b31b2c7a1524a",
    "febe5e1e829a2e1039b75c68ff091494852fc7cc",
)
"""ReasonAff train ``group_id`` s (one per photo) whose photo near-duplicates an affordance eval
image: NCC >= 0.95 on 32x32 grayscale thumbnails, measured 2026-12-16 against every set under
``chrisk/data/affordance/object/molmo_evals``. 83 are ``agd20k_gt`` photos (the builder's
``agd20k_inverse.parquet`` counts the same 83) and one is a ``reasonaff_test`` photo at NCC 0.967;
84 photos, 534 of the 4,185 positive train rows."""
