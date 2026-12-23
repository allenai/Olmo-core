"""Spatial Corpus V3 (:mod:`olmo_core.data.multimodal.spatial_corpus_v3`) on a synthetic corpus
written in the release's layout, plus a real-data smoke gated on the weka path."""

from __future__ import annotations

import io
import json
import os
import tarfile
from pathlib import Path

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
from PIL import Image  # noqa: E402

from olmo_core.data.multimodal.spatial_corpus_v3 import (  # noqa: E402
    MSMU_SCANNETPP_SCENES,
    RELEASE_PASSES,
    SPATIAL_CORPUS_V3_DATA,
    SpatialCorpusV3DatasetConfig,
    frame_refs,
    marker_cover,
    msmu_answer_points,
    renumber_frame_refs,
    select_frames,
    spar_answer_points,
)
from olmo_core.exceptions import OLMoConfigurationError  # noqa: E402

OLMO35_TOKENIZER_DIR = (
    "/weka/oe-training-default/jasonr/mmsft-eval/tokenizers/dolma2-tokenizer-olmo35-8b97170"
)


# ---------------------------------------------------------------------------
# Frame references and subsampling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, refs",
    [
        ("Take the viewpoint in frame 3. Where is the sink?", {3}),
        ("Compare the headings in images 15 and 1.", {15, 1}),
        ("frames 2, 5, and 7 show the bed", {2, 5, 7}),
        ("between image 12 and image 5", {12, 5}),
        ("image 16's heading", {16}),
        ("Image 1 → Image 2 → Image 4", {1, 2, 4}),
        ("the camera of frame 3 and 2 m away", {3}),
        ("objects within 3 m of the camera", set()),
        ("Assume the camera in image 4 views the window", {4}),
        # SPAR's 0-based "Frame-0" is not a reference (SPAR rows are never subsampled).
        ("Frame indices start at 0 (Frame-0 is the first image)", set()),
        (None, set()),
    ],
)
def test_frame_refs(text, refs):
    assert frame_refs(text) == refs


def test_renumber_frame_refs():
    mapping = {3: 1, 15: 2, 1: 3, 16: 4}
    assert renumber_frame_refs("frame 3, then images 15 and 1.", mapping) == (
        "frame 1, then images 2 and 3."
    )
    assert (
        renumber_frame_refs("image 16's heading, 3 m away", mapping)
        == "image 4's heading, 3 m away"
    )
    with pytest.raises(KeyError):
        renumber_frame_refs("frame 9", mapping)


def test_select_frames_keeps_everything_under_the_budget():
    frames, qas = select_frames(5, [set(), {1}], set(), 8, np.random.RandomState(0))
    assert frames == [0, 1, 2, 3, 4] and qas == [0, 1]


def test_select_frames_uniform_without_refs():
    frames, qas = select_frames(32, [set()] * 3, set(), 8, np.random.RandomState(0))
    assert frames == [0, 4, 9, 13, 18, 22, 27, 31]
    assert qas == [0, 1, 2]


def test_select_frames_keeps_named_and_marked_frames_in_order():
    refs = [{20}, {29}, {3, 30}]
    frames, qas = select_frames(32, refs, {10}, 8, np.random.RandomState(1))
    assert len(frames) == 8 and frames == sorted(frames)
    assert {20, 29, 3, 30, 10} <= set(frames)
    assert qas == [0, 1, 2]


def test_select_frames_drops_questions_that_do_not_fit():
    refs = [set(range(0, 6)), set(range(10, 16)), set()]
    for seed in range(5):
        frames, qas = select_frames(16, refs, set(), 8, np.random.RandomState(seed))
        assert len(frames) == 8
        assert 2 in qas and len(qas) == 2  # one of the two six-frame questions fits
        for q in qas:
            assert refs[q] <= set(frames)


def test_select_frames_skips_out_of_range_refs_and_raises_when_nothing_fits():
    with pytest.raises(ValueError):
        select_frames(10, [set(range(10))], set(), 8, np.random.RandomState(0))
    frames, qas = select_frames(10, [{12}, set()], set(), 8, np.random.RandomState(0))
    assert qas == [1]
    with pytest.raises(ValueError):
        select_frames(16, [set()], set(range(9)), 8, np.random.RandomState(0))


def test_select_frames_is_deterministic_per_stream():
    refs = [{i} for i in range(16)]
    a = select_frames(16, refs, set(), 8, np.random.RandomState(7))
    b = select_frames(16, refs, set(), 8, np.random.RandomState(7))
    c = select_frames(16, refs, set(), 8, np.random.RandomState(8))
    assert a == b and a != c


def test_marker_cover():
    assert marker_cover({0: {1}, 3: {2}}, 8) == {0, 3}
    frame_markers = {i: {1 + i % 3} for i in range(12)}
    frame_markers[5] = {1, 2, 3}
    assert marker_cover(frame_markers, 8) == {5}
    with pytest.raises(ValueError):
        marker_cover({i: {i} for i in range(9)}, 8)


# ---------------------------------------------------------------------------
# Point answers
# ---------------------------------------------------------------------------


def test_spar_observer_answer_becomes_text_points():
    q = (
        "Identify the observer's position in the second image relative to the first image. "
        "Provide (X, Y) in the image plane and depth in meters. Your response must strictly "
        "contain a 2D coordinate and a depth, in this format: (200, 500),1.2."
    )
    q2, a2, converted = spar_answer_points(q, "(800,624),1.1", has_markers=False)
    assert converted
    assert a2 == '<points coords="1 1 800 624">observer</points>,1.1'
    assert "(200, 500)" not in q2 and q2.endswith("a 2D coordinate and a depth.")
    _, a3, _ = spar_answer_points(
        "Where does the observer of the second image appear? Give image-plane coordinates.",
        "It is at (15,27), at a depth of 0.8 meters.",
        has_markers=False,
    )
    assert (
        a3 == 'It is at <points coords="1 1 015 027">observer</points>, at a depth of 0.8 meters.'
    )


def test_spar_boxes_stay_text_and_box_letters_unwrap():
    q = "What is the bounding box of chair in the second image?"
    assert spar_answer_points(q, "<box>[911, 19, 1000, 995]</box>", True) == (
        q,
        "<box>[911, 19, 1000, 995]</box>",
        False,
    )
    assert spar_answer_points(q, "<box>B</box>", True) == (q, "B", False)
    # Coordinates in a marker task's answer are not observer points.
    assert spar_answer_points("observer (1, 2)?", "(1,2)", True)[2] is False


def test_msmu_coordinate_answers_become_text_points():
    a, converted = msmu_answer_points(
        "What is the coordinate of the binder ?", "It is located at (0.35,0.47) in the image."
    )
    assert converted
    assert a == 'It is located at <points coords="1 1 350 470">binder</points> in the image.'
    a, converted = msmu_answer_points("What is the coordinate of the cup ?", "(0.42,0.43).")
    assert a == '<points coords="1 1 420 430">cup</points>.'
    assert msmu_answer_points("What object is at (0.1,0.2)?", "It is the bed.") == (
        "It is the bed.",
        False,
    )


# ---------------------------------------------------------------------------
# A synthetic corpus in the release layout
# ---------------------------------------------------------------------------

FRAME_TYPE = pa.struct(
    [
        ("frame_id", pa.string()),
        ("tar", pa.string()),
        ("offset", pa.int64()),
        ("size", pa.int64()),
        ("time_s", pa.float64()),
        ("path", pa.string()),
        ("image", pa.binary()),
    ]
)
QA_TYPE = pa.struct(
    [
        ("qa_id", pa.string()),
        ("capability", pa.string()),
        ("question", pa.string()),
        ("answer", pa.string()),
        ("choices", pa.list_(pa.string())),
        ("answer_index", pa.int32()),
        ("extra_json", pa.string()),
    ]
)
SCHEMA = pa.schema(
    [
        ("row_id", pa.string()),
        ("input_kind", pa.string()),
        ("frame_count", pa.int32()),
        ("frames", pa.list_(FRAME_TYPE)),
        ("timing", pa.string()),
        ("n_qas", pa.int32()),
        ("qas", pa.list_(QA_TYPE)),
    ]
)


def _jpeg(value: int, size=(64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (value % 256, 40, 200)).save(buf, format="JPEG")
    return buf.getvalue()


def _write_tar(path: Path, n: int) -> list:
    """A TAR of ``n`` JPEG frames; returns ``(frame_id, offset, size)`` per member."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as tar:
        for i in range(n):
            data = _jpeg(i * 9)
            info = tarfile.TarInfo(f"frame_{i:03d}.jpg")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    with tarfile.open(path) as tar:
        return [(m.name, m.offset_data, m.size) for m in tar.getmembers()]


def _qa(
    qid,
    question,
    answer,
    choices=None,
    index=None,
    extra=None,
    cap="spatial_relations_localization",
):
    return dict(
        qa_id=qid,
        capability=cap,
        question=question,
        answer=answer,
        choices=choices,
        answer_index=index,
        extra_json=json.dumps(extra) if extra else None,
    )


def _tar_frames(members, tar):
    return [
        dict(frame_id=f, tar=tar, offset=o, size=s, time_s=float(i), path=None, image=None)
        for i, (f, o, s) in enumerate(members)
    ]


def _row(row_id, kind, frames, qas, timing=None):
    return dict(
        row_id=row_id,
        input_kind=kind,
        frame_count=len(frames),
        frames=frames,
        timing=timing,
        n_qas=len(qas),
        qas=qas,
    )


def _write_component(root: Path, component: str, shards):
    folder = root / "corpus_v3" / component
    folder.mkdir(parents=True, exist_ok=True)
    entries = []
    for i, (group, rows) in enumerate(shards):
        name = f"train-{i:05d}.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), folder / name, row_group_size=2)
        entry = dict(file=name, n_rows=len(rows), n_qas=sum(r["n_qas"] for r in rows))
        if group is not None:
            entry["group"] = group
        entries.append(entry)
    manifest = dict(component=component, n_rows=sum(e["n_rows"] for e in entries), shards=entries)
    (folder / "manifest.json").write_text(json.dumps(manifest))


EXCLUDED = MSMU_SCANNETPP_SCENES[0]


@pytest.fixture(scope="module")
def corpus(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("spatial")
    scene = root / "scene_v1"
    kept_tar = _write_tar(scene / "scannetpp" / "abcdef0123.tar", 16)
    excluded_tar = _write_tar(scene / "scannetpp" / f"{EXCLUDED}.tar", 2)
    nav_tar = _write_tar(scene / "navigation" / "train_00001.tar", 32)
    main = [
        _row(
            "multi16",
            "multi",
            _tar_frames(kept_tar, "scannetpp/abcdef0123.tar"),
            [
                _qa(
                    "q1",
                    "Stand at the camera of image 12. Where is the door, seen from frame 14?",
                    "left",
                    ["left", "right"],
                    0,
                ),
                _qa("q2", "How many chairs are in the scene?", "3", cap="counting_existence"),
            ],
        ),
        _row(
            "excluded",
            "multi",
            _tar_frames(excluded_tar, f"scannetpp/{EXCLUDED}.tar"),
            [_qa("q3", "Which is closer?", "the bed", ["the bed", "the sofa"], 0)],
        ),
        _row(
            "single",
            "single",
            [
                dict(
                    frame_id="0",
                    tar=None,
                    offset=None,
                    size=None,
                    time_s=None,
                    path=None,
                    image=_jpeg(3),
                )
            ],
            [_qa("q4", "Which object is lowest?", "the rug", ["the lamp", "the rug"], 1)],
        ),
    ]
    marker_refs = [
        dict(frame_id=f"frame_{i:03d}.jpg", kind="point", marker_id=1 + i % 3, xy=[0.5, 0.5])
        for i in range(0, 20, 2)
    ]
    navigation = [
        _row(
            "nav32",
            "video",
            _tar_frames(nav_tar, "navigation/train_00001.tar"),
            [
                _qa(
                    "q5",
                    "Does the route from the sofa (marked 1) reach the bed (marked 2)?",
                    "Yes",
                    ["No", "Yes"],
                    1,
                    extra=dict(visual_references=marker_refs),
                    cap="navigation_path_planning",
                )
            ],
            timing="playback",
        )
    ]
    _write_component(root, "core", [("main", main), ("navigation", navigation)])
    spar_tar = _write_tar(root / "corpus_v3" / "spar" / "media" / "scannet__scene0001_00.tar", 2)
    spar = [
        _row(
            "spar_obs",
            "multi",
            _tar_frames(spar_tar, "media/scannet__scene0001_00.tar"),
            [
                _qa(
                    "q6",
                    "Where does the observer of the second image appear in the first image? "
                    "Give image-plane coordinates and a depth, like this: (200, 500),1.2",
                    "(800,624),1.1",
                    extra=dict(style="user_qa"),
                    cap="perspective_view_transformation",
                )
            ],
        ),
        _row(
            "spar_marker",
            "multi",
            _tar_frames(spar_tar, "media/scannet__scene0001_00.tar"),
            [
                _qa(
                    "q7",
                    "What is the bounding box of chair in the second image?",
                    "<box>[911, 19, 1000, 995]</box>",
                    extra=dict(
                        style="user_qa",
                        markers=dict(qa_type="position_matching", red_bbox=[[100, 100, 400, 500]]),
                    ),
                )
            ],
        ),
    ]
    _write_component(root, "spar", [(None, spar)])
    msmu = [
        _row(
            "msmu0",
            "single",
            [
                dict(
                    frame_id="0",
                    tar=None,
                    offset=None,
                    size=None,
                    time_s=None,
                    path=None,
                    image=_jpeg(7),
                )
            ],
            [
                _qa(
                    "q8",
                    "What is the coordinate of the binder ?",
                    "It is located at (0.35,0.47) in the image.",
                    extra=dict(style="spatial_da"),
                ),
                _qa(
                    "q9",
                    "How tall is the lamp?",
                    "0.5 m.",
                    extra=dict(style="spatial_da"),
                    cap="numerical_measurement",
                ),
            ],
        )
    ]
    _write_component(root, "msmu", [(None, msmu)])
    return root


def _dataset(corpus, **kw):
    return SpatialCorpusV3DatasetConfig(data_root=str(corpus), **kw).build(tokenizer=None)


def _formatted(ds, member, row_id, epoch=0):
    for i in range(len(ds)):
        name, row = ds.locate(i, epoch)
        m = ds._member(name)
        r = ds._read_row(m, row)
        if name == member and r["row_id"] == row_id:
            return ds.format_row(r, m, ds.epoch_rng(i, epoch))
    raise AssertionError(f"{member}/{row_id} not found")


@pytest.fixture(scope="module")
def corpus_members():
    # The synthetic corpus has no maptrace/hm3d/realscan groups.
    return {k: RELEASE_PASSES[k] for k in ("core_main", "core_navigation", "spar", "msmu")}


def test_members_passes_and_scene_exclusion(corpus, corpus_members):
    ds = _dataset(corpus, passes=corpus_members)
    # core main loses the row in the excluded scene; spar 2 rows x 1.5; msmu 1 x 2.
    assert ds.member_lengths == {"core_main": 2, "core_navigation": 1, "spar": 3, "msmu": 2}
    ids = set()
    for i in range(len(ds)):
        name, row = ds.locate(i)
        ids.add(ds._read_row(ds._member(name), row)["row_id"])
    assert "excluded" not in ids and {"multi16", "single", "nav32", "msmu0"} <= ids
    kept = _dataset(corpus, passes=corpus_members, exclude_scenes=())
    assert kept.member_lengths["core_main"] == 3


def test_default_members_need_every_group(corpus):
    with pytest.raises(ValueError, match="Unknown groups"):
        _dataset(corpus)


def test_locate_is_a_bijection_per_pass_and_rotates_with_epoch(corpus, corpus_members):
    ds = _dataset(corpus, passes=corpus_members)
    spar = [i for i in range(len(ds)) if ds.locate(i)[0] == "spar"]
    rows0 = [ds.locate(i, 0)[1] for i in spar]
    assert sorted(rows0[:2]) == [0, 1]  # the first pass covers every row once
    assert [ds.locate(i, 0)[1] for i in spar] == rows0  # deterministic
    repeated = {tuple(ds.locate(i, e)[1] for i in spar) for e in range(6)}
    assert len(repeated) > 1  # the half pass repeats a different row across epochs


def test_unknown_member_and_bad_values_raise(corpus):
    with pytest.raises(OLMoConfigurationError):
        SpatialCorpusV3DatasetConfig(passes={"nope": 1.0}).validate()
    with pytest.raises(OLMoConfigurationError):
        SpatialCorpusV3DatasetConfig(max_images=0).validate()
    with pytest.raises(OLMoConfigurationError):
        SpatialCorpusV3DatasetConfig(message_format="document").validate()


def test_subsampled_row_renumbers_frame_references(corpus, corpus_members):
    ds = _dataset(corpus, passes=corpus_members)
    out = _formatted(ds, "core_main", "multi16")
    kept = out["metadata"]["kept_frames"]
    assert len(out["image"]) == 8 and len(kept) == 8 and kept == sorted(kept)
    assert {11, 13} <= set(kept)  # image 12 and frame 14, 0-based
    new = {old + 1: new + 1 for new, old in enumerate(kept)}
    mc = out["message_list"][0]
    assert mc["style"] == "mantis_instruct_mc"
    assert mc["question"] == (
        f"Stand at the camera of image {new[12]}. Where is the door, seen from frame {new[14]}?"
    )
    assert mc["options"] == ["left", "right"] and mc["answer_idx"] == 0
    assert out["message_list"][1] == dict(
        question="How many chairs are in the scene?", answer="3", style="user_qa"
    )


def test_marked_frames_are_covered_when_too_many(corpus, corpus_members):
    ds = _dataset(corpus, passes=corpus_members)
    out = _formatted(ds, "core_navigation", "nav32")
    assert len(out["image"]) == 8
    # Ten frames carry markers 1-3: a cover keeps frames showing every marker id.
    kept = set(out["metadata"]["kept_frames"])
    marked = {i: 1 + i % 3 for i in range(0, 20, 2)}
    assert {marked[f] for f in kept if f in marked} == {1, 2, 3}
    # The markers are drawn: a marked frame differs from its stored pixels.
    first = min(f for f in kept if f in marked)
    pos = out["metadata"]["kept_frames"].index(first)
    raw = Image.open(io.BytesIO(_jpeg(first * 9))).convert("RGB")
    assert np.abs(np.asarray(out["image"][pos], int) - np.asarray(raw, int)).max() > 50


def test_single_image_mc_and_spar_and_msmu_answers(corpus, corpus_members):
    ds = _dataset(corpus, passes=corpus_members)
    single = _formatted(ds, "core_main", "single")
    assert len(single["image"]) == 1
    assert single["message_list"] == [
        dict(
            question="Which object is lowest?",
            options=["the lamp", "the rug"],
            answer_idx=1,
            style="a_okvqa_mc",
        )
    ]
    obs = _formatted(ds, "spar", "spar_obs")["message_list"][0]
    assert obs["answer"] == '<points coords="1 1 800 624">observer</points>,1.1'
    assert "(200, 500)" not in obs["question"]
    marker = _formatted(ds, "spar", "spar_marker")
    assert marker["message_list"][0]["answer"] == "<box>[911, 19, 1000, 995]</box>"
    msmu = _formatted(ds, "msmu", "msmu0")
    assert msmu["metadata"]["point_answers"] == 1
    assert msmu["message_list"][0]["answer"] == (
        'It is located at <points coords="1 1 350 470">binder</points> in the image.'
    )
    plain = _dataset(corpus, passes=corpus_members, text_points=False)
    assert _formatted(plain, "msmu", "msmu0")["message_list"][0]["answer"] == (
        "It is located at (0.35,0.47) in the image."
    )


def test_format_row_is_deterministic_per_seed_index_epoch(corpus, corpus_members):
    ds = _dataset(corpus, passes=corpus_members)
    a = _formatted(ds, "core_main", "multi16", epoch=0)["metadata"]
    b = _formatted(ds, "core_main", "multi16", epoch=0)["metadata"]
    assert a == b


# ---------------------------------------------------------------------------
# Encoded examples (needs the Olmo 3.5 tokenizer)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def olmo35_tokenizer():
    pytest.importorskip("transformers")
    from olmo_core.data.multimodal.olmo35_layout import load_olmo35_sft_tokenizer

    path = OLMO35_TOKENIZER_DIR if os.path.isdir(OLMO35_TOKENIZER_DIR) else None
    try:
        tok, _ = load_olmo35_sft_tokenizer(path) if path else load_olmo35_sft_tokenizer()
    except OSError as e:  # pragma: no cover - offline without the weka copy
        pytest.skip(f"olmo35 tokenizer unavailable: {e}")
    return tok


def test_encoded_examples(corpus, corpus_members, olmo35_tokenizer):
    from olmo_core.data.multimodal.olmo35_layout import OLMO35_TOKEN_IDS

    ds = SpatialCorpusV3DatasetConfig(
        data_root=str(corpus), passes=corpus_members, token_ids=OLMO35_TOKEN_IDS
    ).build(olmo35_tokenizer)
    image_ids = set(OLMO35_TOKEN_IDS.image_token_ids)
    for i in range(len(ds)):
        ex = ds.get(i, epoch=0)
        again = ds.get(i, epoch=0)
        assert np.array_equal(ex["input_ids"], again["input_ids"])
        assert (ex["loss_masks"] > 0).any()
        text = olmo35_tokenizer.decode([t for t in ex["input_ids"].tolist() if t not in image_ids])
        name, _ = ds.locate(i)
        if name == "msmu":
            assert '<points coords="1 1 350 470">binder</points>' in text
        if name == "core_navigation":
            assert "Image 8" in text and "Image 9" not in text


# ---------------------------------------------------------------------------
# Real data
# ---------------------------------------------------------------------------

REAL = os.path.isdir(os.path.join(SPATIAL_CORPUS_V3_DATA, "corpus_v3", "core"))


@pytest.mark.skipif(not REAL, reason="Spatial Corpus V3 not mounted")
def test_real_corpus_rows_match_the_release():
    ds = SpatialCorpusV3DatasetConfig().build(tokenizer=None)
    assert ds.member_lengths == {
        "core_main": 2_632_266,
        "core_navigation": 21_329,
        "core_navigation_hm3d": 120,
        "core_navigation_realscan": 12_824,
        "core_maptrace": 4_818,
        "spar": 519_261,
        "msmu": 45_252,
    }
    rng = np.random.RandomState(0)
    for name in ds.member_lengths:
        m = ds._member(name)
        out = ds.format_row(ds._read_row(m, int(rng.randint(m.n_rows))), m, rng)
        assert 1 <= len(out["image"]) <= 8 and out["message_list"]
