"""CPU tests for the embodied-reasoning sources of multimodal SFT stage-2 v4
(:mod:`olmo_core.data.multimodal.er_datasets`): prompt rewriting and labels, Molmo2 text points
(sorted, ordered and in-text), the release's row subsets and yes/no redraws, leg weighting,
multiple choice, DoPoints held-out handling and per-(seed, index, epoch) determinism, on small
synthetic trees laid out like the release's. Real-data checks run only where the Weka data is."""

import io
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from olmo_core.data.multimodal.er_datasets import (
    DOPOINTS_MCQ_ROOT,
    ER_DATA_ROOT,
    ER_V8_DRAWS,
    DoPointsMcqDatasetConfig,
    ErFitYesNoDatasetConfig,
    ErRefSpatialDatasetConfig,
    ErRoboPointDatasetConfig,
    ErSpatialQaDatasetConfig,
    ErTracesDatasetConfig,
    _slot_table,
    balanced_positions,
    format_ordered_points_tag,
    point_to_request,
    random_subset_indices,
    refspatial_label,
    refspatial_turn_message,
    robopoint_label,
    text_points_to_tags,
)
from olmo_core.exceptions import OLMoConfigurationError

_TAG_RE = re.compile(r'<points coords="([0-9 ]+)">(.*?)</points>')


def _save(path: Path, rows):
    from datasets import Dataset, DatasetDict

    DatasetDict(
        {"train": Dataset.from_list(rows), "validation": Dataset.from_list(rows[:1])}
    ).save_to_disk(str(path))


def _png_bytes(color=(10, 20, 30)):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (32, 24), color=color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def er_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("er")
    torch = root / "torch_datasets"
    _save(
        torch / "robopoint" / "dataset",
        [
            dict(
                image="object_ref/a.png",
                question="The image features an item encircled by a red rectangular border. "
                "Locate several spots on another item next to the one that is highlighted.",
                points=[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
            ),
            dict(
                image="region_ref/b.png",
                question="Find some spots within the vacant area in front of the mug.",
                points=[[0.25, 0.75]],
            ),
        ],
    )
    sft = torch / "spatial_sft"
    reasoning = dict(
        images=["x.jpg"],
        questions=[
            "What is the 2D location of transparent glass at upper center? Your answer should be "
            "formatted as a tuple, i.e. [(x, y)], where the tuple contains the x and y "
            "coordinates of a point.",
            "<image>Tell me the distance between point (0.569, 0.439) and camera.",
            "Is the glass to the right of the hair?",
        ],
        answers=["[(0.751, 0.272)]", "Point (0.569, 0.439) is 3.21 meters away.", "Yes, it is."],
    )
    for subset in ("2d_reasoning", "3d_vacant", "simulator"):
        _save(sft / f"refspatial_{subset}", [dict(example_id=f"{subset}0", **reasoning)])
    # 3d_reasoning: 1 all-yes row, 3 all-no rows, 1 row without yes/no -> redrawn to half yes.
    yes_row = dict(images=["y.jpg"], questions=["Is A left of B?"], answers=["Yes."])
    no_row = dict(images=["n.jpg"], questions=["Is A left of B?"], answers=["No."])
    other = dict(images=["o.jpg"], questions=["Which is closer?"], answers=["The cup."])
    _save(
        sft / "refspatial_3d_reasoning",
        [
            dict(example_id=f"r{i}", **r)
            for i, r in enumerate([yes_row, no_row, no_row, no_row, other])
        ],
    )
    _save(
        sft / "sat_train",
        [
            dict(
                image_bytes=[_png_bytes()],
                question="Is the chair left of the table?",
                answers=["yes", "no"],
                question_type="other",
                correct_answer=answer,
            )
            for answer in ("no", "no", "no", "yes")
        ]
        + [
            dict(
                image_bytes=[_png_bytes(), _png_bytes((1, 2, 3))],
                question="Did the camera move left or right?",
                answers=["moved left", "moved right"],
                question_type="other",
                correct_answer="moved right",
            )
        ],
    )
    _save(
        sft / "sensenova_si",
        [
            dict(
                example_id="s0",
                images=["images/0.png"],
                question="Is it red?",
                answer="No, it is blue.",
            ),
            dict(example_id="s1", images=["images/1.png"], question="What shape?", answer="sphere"),
            dict(
                example_id="s2",
                images=["images/2.png", "images/3.png"],
                question="Did any object move? Please choose the correct answer from the following "
                "options:\n'no objects moved'\n'the cup moved'.",
                answer="no objects moved.",
            ),
        ],
    )
    _save(
        sft / "embspatial_sft",
        [
            dict(
                example_id="e0",
                image="images/e0.jpg",
                questions=["Which object is closest? Options: lamp; bag; desk; printer."],
                answer="desk",
                relation="close",
                objects=["lamp", "bag", "desk", "printer"],
                data_source="mp3d",
            ),
            dict(
                example_id="e1",
                image="images/e1.jpg",
                questions=["How is the cup placed relative to the plate?"],
                answer="The cup is left of the plate.",
                relation="left",
                objects=["cup", "plate"],
                data_source="scannet",
            ),
        ],
    )
    fit = [
        dict(
            image="f.png",
            question=f"Can a box fit on the shelf at left? Answer yes or no. {i}",
            polarity=p,
            geometry=g,
        )
        for i, (p, g) in enumerate(
            [
                ("yes", "agree"),
                ("no", "n/a"),
                ("no", "agree"),
                ("no", "n/a"),
                ("unclear", "n/a"),
                ("yes", "disagree"),
            ]
        )
    ]
    _save(sft / "refspatial_fit_yesno", fit)
    trace = torch / "trace_sft"
    arm = (
        "You are currently a robot performing robotic manipulation tasks. The task instruction "
        "is: reach the bowl.. Use 2D points to trace the movement trajectory of the robot arm as "
        "it moves to complete the task. You must provide the points in the order of the "
        "trajectory, and the number of points must be 3."
    )
    traj = dict(label="reach the bowl", points=[[900.0, 100.0], [100.0, 900.0], [500.0, 500.0]])
    _save(
        trace / "dataset_droid", [dict(example_id="d0", image="droid/d0.jpg", question=arm, **traj)]
    )
    _save(trace / "dataset_oxe", [dict(example_id="o0", image="oxe/o0.jpg", question=arm, **traj)])
    _save(
        trace / "dataset_hoi4d", [dict(example_id="h0", image="hoi4d/h0.jpg", question=arm, **traj)]
    )
    return root


@pytest.fixture()
def dopoints_root(tmp_path) -> Path:
    root = tmp_path / "dopoint-mcq"
    for split in ("train", "eval"):
        (root / "v013" / split / "images").mkdir(parents=True)
    train = [
        dict(
            id="t0",
            image="images/a.png",
            question="Which marker is on the grip?",
            options=["marker 3", "marker 1", "marker 4", "marker 2."],
            answer_index=1,
        ),
        dict(
            id="t1",
            image=["images/b.png", "images/c.png"],
            question="Which labeled edge in the second image matches?",
            options=["C", "B", "A", "D"],
            answer_index=0,
        ),
        dict(
            id="t2",
            image=["images/d.png", "images/e.png", "images/f.png"],
            question="Which image is closest to the goal?",
            options=["1", "2", "3", "4"],
            answer_index=2,
        ),
    ]
    (root / "v013" / "train" / "questions.json").write_text(json.dumps(train))
    eval_rows = [
        dict(id="e0", image="images/z.png", question="?", options=list("wxyz"), answer_index=0)
    ]
    (root / "v013" / "eval" / "questions.json").write_text(json.dumps(eval_rows))
    return root


def _branches(ds, i, epoch=0):
    return [turn for branch in ds.format_branches(i, epoch) for turn in branch]


# --- text helpers -----------------------------------------------------------


@pytest.mark.parametrize(
    "question, expected",
    [
        (
            "Locate some spots within the free space in front of the mug.",
            "Point to the free space in front of the mug.",
        ),
        ("What is the 2D location of glass at upper center?", "Point to glass at upper center."),
        (
            "From a real-world perspective, please find the lamp above the table.",
            "From a real-world perspective, point to the lamp above the table.",
        ),
        (
            "Can you find the white screen? Please provide its 2D coordinates.",
            "Point to the white screen.",
        ),
    ],
)
def test_point_to_request(question, expected):
    assert point_to_request(question) == expected


def test_labels():
    q = (
        "The image features an item encircled by a red rectangular border. "
        "Locate several spots on another item next to the one that is highlighted."
    )
    assert robopoint_label(q) == "another item next to the one that is highlighted"
    assert refspatial_label("What is the 2D location of transparent glass at upper center?") == (
        "transparent glass at upper center"
    )
    assert refspatial_label(
        "In the image, there is a wooden horn at center. Pinpoint a point to the wooden horn at "
        "center."
    ) == ("wooden horn at center")


def test_text_points_to_tags():
    out = text_points_to_tags("Is point (0.710, 0.059) less distant than (0.605, 0.436)? (2, 3)")
    assert out == (
        'Is point <points coords="1 1 710 059"></points> less distant than '
        '<points coords="1 1 605 436"></points>? (2, 3)'
    )
    assert all(_TAG_RE.fullmatch(t) for t in re.findall(r"<points[^>]*></points>", out))


def test_ordered_tag_keeps_trajectory_order():
    tag = format_ordered_points_tag([(0.9, 0.1), (0.1, 0.9), (0.5, 0.5)], "reach")
    assert tag == '<points coords="1 1 900 100 2 100 900 3 500 500">reach</points>'
    with pytest.raises(ValueError):
        format_ordered_points_tag([], "x")


def test_refspatial_turn_message():
    msg = refspatial_turn_message(
        "What is the 2D location of glass at left? Your answer should be formatted as a tuple.",
        "[(0.751, -0.002)]",
    )
    assert msg["style"] == "pointing" and msg["question"] == "Point to glass at left."
    assert msg["label_cased"] == "glass at left"
    np.testing.assert_allclose(msg["points"], [[0.751, 0.0]], atol=1e-6)
    qa = refspatial_turn_message("Is (0.5, 0.5) left of (0.2, 0.3)?", "No, (0.5, 0.5) is right.")
    assert qa["style"] == "user_qa"
    assert qa["answer"] == 'No, <points coords="1 1 500 500"></points> is right.'


# --- row selection ----------------------------------------------------------


def test_random_subset_indices_matches_mm_olmo():
    idx = random_subset_indices(100, 30, 20260923)
    expected = np.sort(np.random.RandomState(20260923).permutation(100)[:30])
    np.testing.assert_array_equal(idx, expected)
    assert np.array_equal(
        random_subset_indices(100, 20, 20260923),
        np.sort(np.random.RandomState(20260923).permutation(100)[:20]),
    )
    with pytest.raises(OLMoConfigurationError):
        random_subset_indices(10, 11, 0)


@pytest.mark.parametrize("target", [0.5, 0.8])
def test_balanced_positions_hits_target(target):
    rng = np.random.RandomState(0)
    is_yes = rng.random_sample(1000) < 0.3
    n_yes, n_no = is_yes.astype(int), (~is_yes).astype(int)
    pos = balanced_positions(n_yes, n_no, target, 1)
    assert len(pos) == 1000
    assert abs(n_yes[pos].mean() - target) < 0.01
    np.testing.assert_array_equal(pos, balanced_positions(n_yes, n_no, target, 1))


def test_slot_table_draws():
    leg_ids, rows = _slot_table([3, 4], [7, 2], seed=5)
    assert (leg_ids == 0).sum() == 7 and (leg_ids == 1).sum() == 2
    first = rows[leg_ids == 0]
    assert sorted(np.bincount(first, minlength=3)) == [2, 2, 3]
    assert len(set(rows[leg_ids == 1])) == 2


# --- sources ----------------------------------------------------------------


def test_robopoint(er_root):
    ds = ErRoboPointDatasetConfig(er_data_root=str(er_root), expect_er_v8_rows=False).build(None)
    assert len(ds) == 2
    ((q, a),) = _branches(ds, 0)
    assert q == (
        "The image features an item encircled by a red rectangular border. Point to another item "
        "next to the one that is highlighted."
    )
    coords, label = _TAG_RE.fullmatch(a).groups()
    assert label == "another item next to the one that is highlighted"
    assert coords in {"1 1 100 200", "1 1 300 400", "1 1 500 600"}  # max_points=1
    ((q, a),) = _branches(ds, 1)
    assert q == "Point to the vacant area in front of the mug."
    assert a == '<points coords="1 1 250 750">vacant area in front of the mug</points>'
    assert ds.format_example(1)["image"] == str(
        er_root / "torch_datasets/robopoint/images/region_ref/b.png"
    )


def test_refspatial_turns_and_weighting(er_root):
    cfg = ErRefSpatialDatasetConfig(er_data_root=str(er_root), expect_er_v8_rows=False)
    ds = cfg.build(None)
    legs = [ds.leg_of(i) for i in range(len(ds))]
    for leg in ("refspatial_2d_reasoning", "refspatial_3d_vacant", "refspatial_simulator"):
        assert legs.count(leg) == ER_V8_DRAWS[leg]
    i = legs.index("refspatial_2d_reasoning")
    turns = dict(_branches(ds, i))
    assert turns["Point to transparent glass at upper center."] == (
        '<points coords="1 1 751 272">transparent glass at upper center</points>'
    )
    assert turns[
        'Tell me the distance between point <points coords="1 1 569 439"></points> and camera.'
    ] == ('Point <points coords="1 1 569 439"></points> is 3.21 meters away.')
    assert turns["Is the glass to the right of the hair?"] == "Yes, it is."
    assert ds.format_example(i)["image"].endswith("spatial_data/RefSpatial/2D/image/x.jpg")


def test_refspatial_3d_reasoning_redrawn_to_half_yes(er_root):
    cfg = ErRefSpatialDatasetConfig(
        er_data_root=str(er_root), expect_er_v8_rows=False, subsets=("3d_reasoning",)
    )
    ds = cfg.build(None)
    answers = [_branches(ds, i)[0][1] for i in range(len(ds))]
    assert len(answers) == 5 and answers.count("The cup.") == 1
    assert answers.count("Yes.") == answers.count("No.") == 2


def test_refspatial_rejects_unknown_subset(er_root):
    with pytest.raises(OLMoConfigurationError):
        ErRefSpatialDatasetConfig(er_data_root=str(er_root), subsets=("2d_choice",)).build(None)


def test_spatial_qa(er_root):
    ds = ErSpatialQaDatasetConfig(er_data_root=str(er_root), expect_er_v8_rows=False).build(None)
    legs = [ds.leg_of(i) for i in range(len(ds))]
    for leg in ("sat_train", "sensenova_si_yesno_mc", "embspatial_sft"):
        assert legs.count(leg) == ER_V8_DRAWS[leg]
    # SAT: 1 yes / 3 no / 1 non-yes/no row -> redrawn to 2 yes / 2 no
    sat_rows = sorted({int(ds._rows[i]) for i in range(len(ds)) if legs[i] == "sat_train"})
    sat_leg = ds.legs[0]
    answers = [sat_leg.data[int(p)]["correct_answer"] for p in sat_leg.positions]
    assert sorted(answers) == ["moved right", "no", "no", "yes", "yes"] and len(sat_rows) == 5
    for leg_name in ("sat_train", "sensenova_si_yesno_mc", "embspatial_sft"):
        for i in [j for j, n in enumerate(legs) if n == leg_name][:20]:
            fx = ds.format_example(i)
            assert fx["style"] == (
                "mantis_instruct_mc" if isinstance(fx["image"], list) else "a_okvqa_mc"
            )
            assert 0 <= fx["answer_idx"] < len(fx["options"])
            ((q, a),) = _branches(ds, i)
            assert fx["question"].split()[0] in q and a
    sense = ds.legs[1]
    assert len(sense) == 2  # "sphere" is not in the yes/no slice
    assert sense.as_options("Is it red?", "No, it is blue.") == ("Is it red?", ["yes", "no"], "no")
    stem, options, answer = sense.as_options(
        "Did any object move? Please choose the correct answer from the following options:\n"
        "'no objects moved'\n'the cup moved'.",
        "no objects moved.",
    )
    assert stem == "Did any object move?" and options == ["no objects moved", "the cup moved"]
    emb = ds.legs[2]
    fx = emb.format(0, np.random.RandomState(0))
    assert sorted(fx["options"]) == ["bag", "desk", "lamp", "printer"]
    assert fx["options"][fx["answer_idx"]] == "desk" and "Options:" not in fx["question"]
    fx = emb.format(1, np.random.RandomState(0))
    assert (
        len(fx["options"]) == 4
        and fx["options"][fx["answer_idx"]] == "The cup is left of the plate."
    )


def test_traces(er_root):
    ds = ErTracesDatasetConfig(er_data_root=str(er_root), expect_er_v8_rows=False).build(None)
    legs = [ds.leg_of(i) for i in range(len(ds))]
    assert {leg: legs.count(leg) for leg in set(legs)} == {
        "droid_trace": ER_V8_DRAWS["droid_trace"],
        "oxe_trace": ER_V8_DRAWS["oxe_trace"],
        "hoi4d_trace": ER_V8_DRAWS["hoi4d_trace"],
    }
    for leg in ("droid_trace", "hoi4d_trace"):
        ((q, a),) = _branches(ds, legs.index(leg))
        assert a == '<points coords="1 1 900 100 2 100 900 3 500 500">reach the bowl</points>'
        if leg == "droid_trace":
            assert (
                "reach the bowl. Use 2D points to trace the movement trajectory of the robotic arm (not the manipulated object)"
                in q
            )
        else:
            assert (
                "reach the bowl.. Use 2D points to trace the movement trajectory of the robot arm as"
                in q
            )
    for bad in (("fsd",), ("bridge",), ("droid", "droid")):
        with pytest.raises(OLMoConfigurationError):
            ErTracesDatasetConfig(er_data_root=str(er_root), subsets=bad).build(None)


def test_fit_yesno(er_root):
    ds = ErFitYesNoDatasetConfig(er_data_root=str(er_root), expect_er_v8_rows=False).build(None)
    # unclear and geometry-disagree rows dropped: 1 yes / 3 no -> 80% yes over 4 rows
    assert len(ds) == 4
    answers = []
    for i in range(len(ds)):
        fx = ds.format_example(i)
        assert sorted(fx["options"]) == ["No", "Yes"] and fx["style"] == "a_okvqa_mc"
        answers.append(fx["options"][fx["answer_idx"]])
    assert answers.count("Yes") == 3


def test_dopoints(dopoints_root):
    cfg = DoPointsMcqDatasetConfig(dopoints_root=str(dopoints_root), expect_er_v8_rows=False)
    ds = cfg.build(None)
    assert len(ds) == 2  # the three-image row is dropped
    for epoch in range(5):
        ((q, a),) = _branches(ds, 0, epoch)
        letters = dict(re.findall(r"([A-D])\. (marker \d)\.", q))
        assert letters[a] == "marker 1" and q.endswith(
            "Please answer directly with only the letter of the correct option and nothing else."
        )
        assert "marker 2.." not in q
    ((q, a),) = _branches(ds, 1)
    assert "Choices: A. A. B. B. C. C. D. D." in q and a == "C"
    assert ds.format_example(1)["style"] == "mantis_instruct_mc"


def test_dopoints_refuses_eval_overlap(dopoints_root):
    path = dopoints_root / "v013" / "eval" / "questions.json"
    rows = json.loads(path.read_text()) + [
        dict(id="e1", image="images/a.png", question="?", options=list("wxyz"), answer_index=0)
    ]
    path.write_text(json.dumps(rows))
    with pytest.raises(OLMoConfigurationError, match="overlaps the eval split"):
        DoPointsMcqDatasetConfig(dopoints_root=str(dopoints_root), expect_er_v8_rows=False).build(
            None
        )
    os.remove(path)
    with pytest.raises(OLMoConfigurationError, match="eval split"):
        DoPointsMcqDatasetConfig(dopoints_root=str(dopoints_root), expect_er_v8_rows=False).build(
            None
        )


def test_expect_er_v8_rows_pins_source_size(er_root):
    with pytest.raises(OLMoConfigurationError, match="er_v8 was solved against"):
        ErRoboPointDatasetConfig(er_data_root=str(er_root)).build(None)


def test_determinism_per_seed_index_epoch(er_root):
    cfg = ErSpatialQaDatasetConfig(er_data_root=str(er_root), expect_er_v8_rows=False, seed=3)
    a, b = cfg.build(None), cfg.build(None)
    for i in range(0, len(a), 9973):
        assert a.format_branches(i, 2) == b.format_branches(i, 2)
    by_epoch = {str(a.format_branches(i, e)) for e in range(8) for i in [len(a) - 1]}
    assert len(by_epoch) > 1  # the MC templating moves with the epoch


# --- real data (only where the Weka trees are mounted) -----------------------

_REAL = os.path.isdir(os.path.join(ER_DATA_ROOT, "torch_datasets")) and os.path.isdir(
    DOPOINTS_MCQ_ROOT
)


@pytest.mark.skipif(not _REAL, reason="release ER data not mounted")
@pytest.mark.parametrize(
    "config, length",
    [
        (
            ErTracesDatasetConfig(),
            sum(ER_V8_DRAWS[k] for k in ("droid_trace", "oxe_trace", "hoi4d_trace")),
        ),
        (ErFitYesNoDatasetConfig(), 77_253),
        (DoPointsMcqDatasetConfig(), 2_880),
    ],
)
def test_real_sources_build(config, length):
    ds = config.build(None)
    assert len(ds) == length
    for i in range(0, len(ds), max(1, len(ds) // 5)):
        assert ds.format_branches(i)
