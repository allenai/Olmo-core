"""CPU tests for the Molmo3 release MVP 2-D port (:mod:`olmo_core.data.multimodal.multi_view_point`):
answer and prompt rendering in Molmo2 text points, the leg filters (source, P6, expression
sidecar), same-view grouping and its loss weight, ``nv_dup``, CrossPoint's reference-as-input
point, the leg-weighted mixture index, path rewriting, and determinism per (seed, index, epoch)."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from olmo_core.data.multimodal.multi_view_point import (
    CHRISK_ROOT,
    MVP_2D_LEGS,
    MVP_HOME,
    MVP_RELEASE_LEG_EXAMPLES,
    MVP_RELEASE_MESSAGE_WEIGHT,
    MultiViewPoint2DMixtureDatasetConfig,
    MultiViewPointLegDataset,
    MultiViewPointLegDatasetConfig,
    _allocate_slots,
    mvp_copied_tree_paths,
    mvp_point_tag,
    parse_mvp_response,
    rewrite_path,
)
from olmo_core.exceptions import OLMoConfigurationError

OLD = "/fake/chrisk/"
TAG_RE = re.compile(r'<points coords="(\d+) 1 (\d{3}) (\d{3})"></points>')


def _resp(points):
    """A baked answer: ``points`` holds (x, y) or None (not visible) per view."""
    return "\n".join(
        f'Image {k}: <point x="{p[0]:.2f}" y="{p[1]:.2f}">' if p else f"Image {k}: not_visible"
        for k, p in enumerate(points, start=1)
    )


def _sha(urls, response):
    return hashlib.sha256((json.dumps(list(urls)) + response).encode()).hexdigest()[:16]


def _row(tid, source, urls, points, ref=True):
    row = dict(
        tuple_id=tid,
        origin="correspondence",
        source=source,
        n_images=len(urls),
        image_urls=urls,
        prompt="Image 3: not_visible (frozen prompt text, never used)",
        response=_resp(points),
        n_not_visible=sum(p is None for p in points),
    )
    if ref:
        row["reference_dot_xy"] = list(points[0])
    return row


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _img(path: Path, size=(40, 20)):
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(20, 40, 60)).save(path)


@pytest.fixture
def tree(tmp_path):
    """A small MVP data tree; image paths are stored under :data:`OLD` and rewritten."""
    root = tmp_path / "chrisk" / "data" / "multi_view_point"
    views = {k: [f"{OLD}data/views/{k}_{v}.png" for v in range(n)] for k, n in (("A", 3), ("B", 2))}
    for urls in views.values():
        for u in urls:
            _img(tmp_path / "chrisk" / u[len(OLD) :])
    a, b = views["A"], views["B"]
    v4 = [
        # adt (grouped): 10 rows on views A -> groups of 8 + 2; one row on B.
        *[
            _row(f"adt{i}", "adt", a, [(10 + i, 20), (30, 40), None if i == 0 else (50, 60)])
            for i in range(10)
        ],
        _row("adtB", "adt", b, [(5, 5), (95, 95)], ref=False),
        # kubric (ungrouped)
        _row("kub0", "kubric", b, [(10, 10), None]),
        _row("kub1", "kubric", b, [(20, 20), (30, 30)]),
        # rh20t: one regular row and one P6 row
        _row("rh0", "rh20t", a, [(1, 1), (2, 2), (3, 3)]),
        _row("rh1__p6w1p2", "rh20t", a, [(4, 4), None, (6, 6)]),
    ]
    _write_jsonl(root / "verified4/2d/train.sft.jsonl", v4)
    _write_jsonl(
        root / "allgp_v3/2d/train.sft.jsonl",
        [
            _row("x0", "adt", a, [(70, 70), (71, 71), (72, 72)]),
            _row("x1", "rh20t", a, [(80, 80), (81, 81), None]),
        ],
    )
    # Expressions for two verified4 rows (one stale sha, which must not match).
    side = [
        dict(
            tuple_id="kub1",
            response_sha=_sha(b, _resp([(20, 20), (30, 30)])),
            expression="the red cube",
            paraphrases=["a red block"],
        ),
        dict(tuple_id="kub0", response_sha="0" * 16, expression="stale"),
    ]
    _write_jsonl(root / "refexp/refexp_v4.jsonl", side)
    multi = dict(
        id="m0",
        leg="2d",
        members=[
            dict(image_urls=b, response=_resp([(10, 10), None]), expressions=["the cube"]),
            dict(image_urls=b, response=_resp([(20, 20), (30, 30)]), expressions=["the ball"]),
        ],
    )
    _write_jsonl(root / "refexp/multi_v1.jsonl", [multi, dict(multi, id="m1", leg="3d")])
    _write_jsonl(
        root / "wrist_v1/2d/train.sft.jsonl", [_row("w0", "rh20t_wrist", a, [(1, 2), (3, 4), None])]
    )
    # CrossPoint: red-dot correspondence, bracket correspondence, grounding, MC.
    cp = root / "multi_view_point_eval/eval/crosspoint/data"
    for rel, size in (
        ("CrossPoint-378K/visual_image/s/0_dot.jpg", (200, 100)),
        ("CrossPoint-378K/image/s/0.jpg", (200, 100)),
        ("CrossPoint-378K/image/s/1.jpg", (400, 200)),
    ):
        _img(cp / rel, size)
    js = " Output the coordinates in JSON format."

    def cp_row(kind, images, user, answer, **kw):
        return dict(
            type=kind,
            images=images,
            messages=[dict(role="user", content=user), dict(role="assistant", content=answer)],
            **kw,
        )

    two = ["CrossPoint-378K/visual_image/s/0_dot.jpg", "CrossPoint-378K/image/s/1.jpg"]
    cp_rows = [
        cp_row(
            "cross_correspondence",
            two,
            "<image>\n<image>\nTwo views. A red point is marked on the first image. Point out in "
            "image 2 the location of the red dot in image 1." + js,
            '{\n"point_2d": [100, 50]\n}',
            point1=[20, 10],
        ),
        cp_row(
            "cross_correspondence",
            ["CrossPoint-378K/image/s/0.jpg", "CrossPoint-378K/image/s/1.jpg"],
            "<image>\n<image>\nLocate in image2 the spot that matches [50, 25] in image1." + js,
            '{\n"point_2d": [400, 200]\n}',
            point1=[50, 25],
        ),
        cp_row(
            "single_fine_grounding",
            ["CrossPoint-378K/image/s/1.jpg"],
            "<image>\nWhere is the lid?" + js,
            '{\n"point_2d": [200, 50]\n}',
        ),
        cp_row("cross_depth_variation", two, "<image>\n<image>\nCloser?\nA. Yes\nB. No", "B"),
        # A correspondence row whose reference cannot be stated is dropped at build time.
        cp_row(
            "cross_correspondence",
            ["CrossPoint-378K/image/s/0.jpg", "CrossPoint-378K/image/s/1.jpg"],
            "<image>\n<image>\nNo coordinate here." + js,
            '{"point_2d": [1, 2]}',
            point1=[3, 4],
        ),
        cp_row("cross_spatial_transformation", [], "no images", "dropped"),
    ]
    _write_jsonl(root / "verified2/crosspoint/train.sft.jsonl", cp_rows)
    (root / "crosspoint_refpt_v1").mkdir(parents=True)
    (root / "crosspoint_refpt_v1/train_clean_map.json").write_text(
        json.dumps({two[0]: "CrossPoint-378K/image/s/0.jpg"})
    )
    return dict(
        data_root=str(root),
        path_prefix_map=((OLD, str(tmp_path / "chrisk") + "/"),),
    )


def _leg(tree, name, **kw):
    return MultiViewPointLegDataset(MultiViewPointLegDatasetConfig(leg=name, **tree, **kw), None)


def test_point_tag_and_parse():
    assert mvp_point_tag(2, (17.57, 59.76)) == '<points coords="2 1 176 598"></points>'
    # Clamped to the image like every Molmo2 point.
    assert mvp_point_tag(1, (-3.0, 101.0)) == '<points coords="1 1 000 1000"></points>'
    parsed = parse_mvp_response(_resp([(1, 2), None]) + "\nImage 3: out_of_frame", 3)
    assert parsed == [("point", (1.0, 2.0)), ("not_visible", None), ("out_of_frame", None)]
    with pytest.raises(ValueError):
        parse_mvp_response(_resp([(1, 2)]), 2)
    with pytest.raises(ValueError):
        parse_mvp_response("Image 1: somewhere", 1)


def test_leg_table_is_release_2d_only():
    assert set(MVP_2D_LEGS) == set(MVP_RELEASE_LEG_EXAMPLES)
    assert not any(k.startswith("mvp_3d") or "molmospaces_3d" in k for k in MVP_2D_LEGS)
    grouped = {k for k, v in MVP_2D_LEGS.items() if v.group_points}
    assert grouped == {
        f"mvp_2d_{s}"
        for s in ("adt", "aea", "dl3dv", "hocap", "maniskill3", "nymeria_dense", "oakink2")
    } | {"mvp_2d_rh20t", "mvp_2d_uco3d_occ", "mvp_molmospaces"}
    assert MVP_RELEASE_MESSAGE_WEIGHT == pytest.approx(0.4568)


def test_grouped_leg_groups_same_views_in_file_order(tree):
    d = _leg(tree, "mvp_2d_adt")
    members = [[d._member_row(m)["tuple_id"] for m in ex] for ex in d._examples]
    base = [
        [f"adt{i}" for i in range(8)],
        ["adt8", "adt9", "x0"],  # the extra point joins its view tuple's last chunk
        ["adtB"],
    ]
    # nv_dup=1.0: the one example with a not-visible answer (adt0's) appears twice.
    assert members == base + [base[0]]
    _, turns, weight = d.format_example(0, np.random.RandomState(0))
    assert len(turns) == 8 and weight == pytest.approx(1.5 / 8)
    _, turns, weight = d.format_example(2, np.random.RandomState(0))
    assert len(turns) == 1 and weight == 1.0


def test_source_and_p6_filters(tree):
    rh = _leg(tree, "mvp_2d_rh20t")
    assert [[rh._member_row(m)["tuple_id"] for m in ex] for ex in rh._examples] == [
        ["rh0", "x1"],
        ["rh0", "x1"],
    ]
    p6 = _leg(tree, "mvp_2d_rh20t_p6")
    assert [[p6._member_row(m)["tuple_id"] for m in ex] for ex in p6._examples] == [
        ["rh1__p6w1p2"],
        ["rh1__p6w1p2"],
    ]
    kub = _leg(tree, "mvp_2d_kubric")  # ungrouped: no extra rows, one query each
    assert [kub._member_row(ex[0])["tuple_id"] for ex in kub._examples] == ["kub0", "kub1", "kub0"]


def test_coords_rendering_follows_the_view_order(tree):
    d = _leg(tree, "mvp_2d_adt")
    for seed in range(6):
        paths, turns, _ = d.format_example(0, np.random.RandomState(seed))
        assert all(p.startswith(tree["path_prefix_map"][0][1]) and os.path.exists(p) for p in paths)
        order = [int(Path(p).stem.split("_")[1]) for p in paths]  # original view per position
        ref = order.index(0) + 1
        for q, (prompt, answer) in enumerate(turns):
            assert prompt.startswith(f"Track this point from Image {ref} through all 3 images: ")
            ((view, x, y),) = TAG_RE.findall(prompt)
            assert int(view) == ref and (int(x), int(y)) == (round(10 * (10 + q)), 200)
            lines = answer.split("\n")
            assert len(lines) == 3
            for k, line in enumerate(lines, start=1):
                original = order[k - 1]
                if q == 0 and original == 2:
                    assert line == f"Image {k}: not visible."
                    continue
                ((view, x, y),) = TAG_RE.findall(line)
                assert line.startswith(f"Image {k}: ") and int(view) == k
                want = [(10 + q, 20), (30, 40), (50, 60)][original]
                assert (int(x), int(y)) == (round(want[0] * 10), round(want[1] * 10))


def test_reference_point_falls_back_to_image_1(tree):
    d = _leg(tree, "mvp_2d_adt")
    _, turns, _ = d.format_example(2, np.random.RandomState(0))  # adtB has no reference_dot_xy
    ((view, x, y),) = TAG_RE.findall(turns[0][0])
    assert (x, y) == ("050", "050")


def test_refexp_leg(tree):
    d = _leg(tree, "mvp_2d_refexp")
    assert len(d) == 1  # only kub1's expression matches its row's sha
    prompts = set()
    for seed in range(40):
        paths, [(prompt, answer)], w = d.format_example(0, np.random.RandomState(seed))
        assert w == 1.0 and ("the red cube" in prompt or "a red block" in prompt)
        assert "<points" not in prompt and len(TAG_RE.findall(answer)) == 2
        prompts.add(prompt)
    assert len(prompts) > 5


def test_multi_leg(tree):
    d = _leg(tree, "mvp_2d_multi")
    assert len(d) == 1
    paths, [(prompt, answer)], _ = d.format_example(0, np.random.RandomState(3))
    assert ("the cube and the ball" in prompt) or ("the ball and the cube" in prompt)
    blocks = answer.split("Object ")
    assert answer.startswith("Object 1:\nImage 1: ") and len(blocks) == 3
    assert answer.count("not visible.") == 1 and len(TAG_RE.findall(answer)) == 3


def test_wrist_leg_is_ungrouped_coords(tree):
    d = _leg(tree, "mvp_2d_rh20t_wrist")
    assert len(d) == 1
    _, turns, w = d.format_example(0, np.random.RandomState(0))
    assert len(turns) == 1 and w == 1.0


def test_crosspoint(tree):
    d = _leg(tree, "mvp_crosspoint")
    assert len(d) == 4  # the unanswerable reference row and the image-less row are dropped
    cp = Path(tree["data_root"]) / "multi_view_point_eval/eval/crosspoint/data"
    paths, [(prompt, answer)], _ = d.format_example(0, np.random.RandomState(0))
    # Red dot -> unmarked frame, reference as an input point (20/200, 10/100 of image 1).
    assert paths == [
        str(cp / "CrossPoint-378K/image/s/0.jpg"),
        str(cp / "CrossPoint-378K/image/s/1.jpg"),
    ]
    assert prompt == (
        "Two views. Point out in image 2 the location of the point "
        '<points coords="1 1 100 100"></points> in image 1.'
    )
    assert answer == '<points coords="2 1 250 250"></points>'  # 100/400, 50/200 of image 2
    _, [(prompt, answer)], _ = d.format_example(1, np.random.RandomState(0))
    assert prompt == (
        'Locate in image2 the spot that matches <points coords="1 1 250 250"></points> in image1.'
    )
    assert answer == '<points coords="2 1 1000 1000"></points>'
    _, [(prompt, answer)], _ = d.format_example(2, np.random.RandomState(0))
    assert prompt == "Where is the lid?" and answer == '<points coords="1 1 500 250"></points>'
    paths, [(prompt, answer)], _ = d.format_example(3, np.random.RandomState(0))
    assert answer == "B" and "visual_image" in paths[0]  # MC rows keep their marked frame


def test_too_many_views_is_refused(tree):
    d = _leg(tree, "mvp_2d_adt", max_images=2)
    with pytest.raises(ValueError, match="max_images"):
        d.format_example(0, np.random.RandomState(0))


def test_allocate_slots():
    counts = _allocate_slots([3.0, 1.0, 0.001], 1000)
    assert counts.sum() == 1000 and counts[2] == 1
    assert counts[0] / counts[1] == pytest.approx(3.0, rel=0.01)


LEGS = ("mvp_2d_adt", "mvp_2d_kubric", "mvp_crosspoint", "mvp_2d_multi")


def test_mixture_index(tree):
    weights = {"mvp_2d_adt": 4.0, "mvp_2d_kubric": 2.0, "mvp_crosspoint": 1.0, "mvp_2d_multi": 1.0}
    cfg = MultiViewPoint2DMixtureDatasetConfig(
        legs=LEGS, leg_weights=weights, virtual_length=80, **tree
    )
    ds = cfg.build(None)
    assert len(ds) == 80 and list(ds.slots) == [40, 20, 10, 10]
    legs = [ds.locate(i)[0] for i in range(80)]
    assert legs[:40] != sorted(legs[:40])  # interleaved, not contiguous
    # Each epoch walks a leg's slots over a permutation of its examples; over epochs every
    # example of a leg is reached.
    for k, d in enumerate(ds.legs):
        seen = {ds.locate(i, e)[1] for e in range(3) for i in range(80) if legs[i] == k}
        assert seen == set(range(len(d)))
    # Deterministic per (seed, index, epoch).
    a = ds.format_example(5, ds.epoch_rng(5, 1), 1)
    b = cfg.build(None).format_example(5, ds.epoch_rng(5, 1), 1)
    assert a == b


def test_mixture_defaults_and_validation(tree):
    cfg = MultiViewPoint2DMixtureDatasetConfig(**tree)
    assert cfg.resolved_leg_weights() == {k: float(v) for k, v in MVP_RELEASE_LEG_EXAMPLES.items()}
    with pytest.raises(OLMoConfigurationError):
        MultiViewPoint2DMixtureDatasetConfig(legs=("mvp_3d_adt",)).validate()
    with pytest.raises(OLMoConfigurationError):
        MultiViewPoint2DMixtureDatasetConfig(legs=LEGS, leg_weights={"mvp_2d_adt": 1.0}).validate()
    with pytest.raises(OLMoConfigurationError):
        MultiViewPointLegDatasetConfig(leg="mvp_molmospaces_3d").validate()
    with pytest.raises(OLMoConfigurationError):
        MultiViewPointLegDatasetConfig(path_prefix_map=(("/a",),)).validate()  # type: ignore


def test_paths():
    assert rewrite_path("/a/b/c.png", (("/x/", "/y/"), ("/a/", "/z/"))) == "/z/b/c.png"
    assert rewrite_path("/q/c.png", (("/a/", "/z/"),)) == "/q/c.png"
    kw = mvp_copied_tree_paths("/dest/mvp")
    assert kw["data_root"] == "/dest/mvp/chrisk/data/multi_view_point"
    assert rewrite_path(f"{CHRISK_ROOT}data/rh20t/x.jpg", kw["path_prefix_map"]) == (
        "/dest/mvp/chrisk/data/rh20t/x.jpg"
    )


TOKENIZER = "/weka/oe-training-default/jasonr/mmsft-eval/tokenizers/dolma2-tokenizer-olmo35-8b97170"


@pytest.mark.skipif(not os.path.isdir(TOKENIZER), reason="olmo35 tokenizer not available")
def test_encode_olmo35(tree):
    from olmo_core.data.multimodal.olmo35_layout import (
        OLMO35_TOKEN_IDS,
        load_olmo35_sft_tokenizer,
    )

    tok, _ = load_olmo35_sft_tokenizer(TOKENIZER)
    cfg = MultiViewPointLegDatasetConfig(
        leg="mvp_2d_adt", token_ids=OLMO35_TOKEN_IDS, max_crops=1, **tree
    )
    d = cfg.build(tok)
    ex = d.get(0, 0)
    text = tok.decode(
        [t for t in ex["input_ids"].tolist() if t not in OLMO35_TOKEN_IDS.image_token_ids]
    )
    # Eight queries become one multi-turn conversation over the three views.
    assert text.count("Track this point from Image") == 8
    assert text.count("Image 1") >= 9 and len(TAG_RE.findall(text)) >= 8 * 3
    weights = ex["loss_masks"][ex["loss_masks"] > 0]
    assert np.allclose(weights, MVP_RELEASE_MESSAGE_WEIGHT * 1.5 / 8)
    again = cfg.build(tok).get(0, 0)
    assert np.array_equal(ex["input_ids"], again["input_ids"])


@pytest.mark.skipif(not os.path.isdir(MVP_HOME), reason="MVP data not available")
def test_real_leg_sizes_match_the_release():
    # mm_olmo's leg lengths (built from the same files by `build_mvp_mixture`, main 56751718).
    for leg, n in (("mvp_2d_aea", 94), ("mvp_2d_multi", 1808), ("mvp_2d_rh20t_wrist", 5829)):
        assert len(MultiViewPointLegDataset(MultiViewPointLegDatasetConfig(leg=leg), None)) == n
