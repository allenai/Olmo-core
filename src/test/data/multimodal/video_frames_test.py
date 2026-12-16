"""CPU tests for the video-as-frames sources (:mod:`olmo_core.data.multimodal.video_frames`):
frame selection, the ER1.5 pack reading (hold-out, media-path fix, yes/no redraw, EgoPlan MC),
the extracted-frame index for EVUD and STAR, rendering and determinism per (seed, index, epoch).
Real-data checks run only where the Weka paths exist."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from olmo_core.data.multimodal import video_frames as vf
from olmo_core.data.multimodal.video_frames import (
    Er15QaFramesDatasetConfig,
    EvudFramesDatasetConfig,
    StarFramesDatasetConfig,
    balanced_positions,
    evud_clip_key,
    frames_preamble,
    parse_inline_multiple_choice,
    star_clip_key,
    uniform_frame_indices,
    uniform_timestamps,
)
from olmo_core.exceptions import OLMoConfigurationError


class _PromptTok:
    """Minimal tokenizer for the ``qwen3`` layout that records the user turns it templates."""

    eos_token_id = 1
    bos_token_id = 0

    def __init__(self):
        self.prompts = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        self.prompts.append(messages[0]["content"])
        text = f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        return text

    def encode(self, text, add_special_tokens=False):
        return [(ord(c) % 90) + 10 for c in text]


def _jpg(path: Path, color=(10, 20, 30), size=(32, 24)):
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path)


# --------------------------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n,k,expected",
    [
        (8, 8, list(range(8))),
        (3, 8, [0, 1, 2]),
        (32, 8, [2, 6, 10, 14, 18, 22, 26, 30]),
        (16, 7, [1, 3, 5, 8, 10, 12, 14]),
        (1, 7, [0]),
    ],
)
def test_uniform_frame_indices(n, k, expected):
    assert uniform_frame_indices(n, k) == expected


def test_uniform_timestamps_are_segment_midpoints():
    assert uniform_timestamps(7.7, 15.7, 8) == pytest.approx(
        [8.2, 9.2, 10.2, 11.2, 12.2, 13.2, 14.2, 15.2]
    )
    with pytest.raises(ValueError):
        uniform_timestamps(2.0, 1.0, 8)


def test_frames_preamble_says_frames_in_order():
    rng = np.random.RandomState(0)
    for _ in range(20):
        text = frames_preamble(8, rng)
        assert "8" in text and "video" in text
        assert any(w in text for w in ("order", "earliest"))
    obs = frames_preamble(7, rng, with_observation=True)
    assert "7" in obs and "8" in obs and "current" in obs


def test_balanced_positions_hits_the_target_rate_and_keeps_length():
    n_yes = np.array([1] * 30 + [0] * 70 + [0] * 50)
    n_no = np.array([0] * 30 + [1] * 70 + [0] * 50)
    pos = balanced_positions(n_yes, n_no, 0.5, seed=3)
    assert len(pos) == len(n_yes)
    assert n_yes[pos].sum() == n_no[pos].sum() == 50
    # rows with no yes/no answer are kept exactly once
    assert sorted(set(pos[pos >= 100].tolist())) == list(range(100, 150))
    np.testing.assert_array_equal(pos, balanced_positions(n_yes, n_no, 0.5, seed=3))


def test_parse_inline_multiple_choice():
    q = (
        "<video> <image> What should I do next in order to wrap omelette? A. put foil down. "
        "B. wrap omelette with foil. C. pick up plate. D. open drawer.Please answer directly "
        "with the correct option."
    )
    parsed = parse_inline_multiple_choice(q, "B")
    assert parsed is not None
    stem, options, idx = parsed
    assert stem == "What should I do next in order to wrap omelette?"
    assert options == ["put foil down", "wrap omelette with foil", "pick up plate", "open drawer"]
    assert idx == 1
    assert parse_inline_multiple_choice("no options here", "A") is None
    assert parse_inline_multiple_choice(q, "E") is None


def test_clip_keys():
    assert evud_clip_key("ego4d_vqa_videos/a/b/c/0.mp4") == "ego4d_vqa_videos/a/b/c/0"
    assert star_clip_key("TJZ0P", "7.7", 15.70) == "TJZ0P_7.7_15.7"


# --------------------------------------------------------------------------------------------
# ER1.5 pack (RoboVQA-STAR, EgoPlan)
# --------------------------------------------------------------------------------------------


def _er15_pack(tmp_path: Path):
    """A two-component pack laid out like ER15_QA_HOME, with the robovqa media-path bug."""
    from datasets import Dataset

    root = tmp_path / "er15"
    report = {"status": "complete", "schema_version": 2}
    # robovqa_star: 6 rows over 2 clips; answers 1 yes, 3 no, 2 other; row 5 is held out.
    rv = root / "robovqa_star"
    for clip in range(2):
        for f in range(1, 9):
            _jpg(rv / "media" / f"robovqa_{clip:06d}" / f"{f:02d}.jpg", color=(f * 20, clip, 0))
    answers = ["yes", "no", "no", "no", "pick up the cup", "release it"]
    rows = []
    for i, a in enumerate(answers):
        clip = i % 2
        refs = [f"media/robovqa_train/robovqa_{clip:06d}/{f:02d}.jpg" for f in range(1, 9)]
        q = "<image> " * 8 + f"\nquestion {i}?"
        rows.append(
            dict(
                chat=json.dumps([{"from": "human", "value": q}, {"from": "gpt", "value": a}]),
                media=refs,
                image_media=refs,
                video_media=[],
                media_kind="multi_image",
                source_index=i,
                example_id=f"robovqa_star:{i}",
                media_shard=-1,
            )
        )
    (rv).mkdir(parents=True, exist_ok=True)
    (rv / "report.json").write_text(json.dumps(report))
    Dataset.from_list(rows).save_to_disk(str(rv / "samples"))
    # egoplan: 2 rows, 12 and 3 frames + an observation png
    ep = root / "egoplan"
    erows = []
    for i, n in enumerate([12, 3]):
        d = f"media/Egoplan2/processed_videos_frames/clip{i}"
        frames = [f"{d}/{j:05d}.jpg" for j in range(1, n + 1)]
        for fr in frames:
            _jpg(ep / fr)
        obs = f"{d}/original.png"
        _jpg(ep / obs, color=(200, 0, 0))
        q = (
            "<video> <image> What next in order to cook? A. open oven. B. pick up tray. "
            "C. close oven. D. wash hands.Please answer directly with the correct option."
        )
        erows.append(
            dict(
                chat=json.dumps([{"from": "human", "value": q}, {"from": "gpt", "value": "C"}]),
                media=[obs] + frames,
                image_media=[obs],
                video_media=[frames],
                media_kind="video_frames+image",
                source_index=i,
                example_id=f"egoplan:{i}",
                media_shard=-1,
            )
        )
    (ep / "report.json").write_text(json.dumps(report))
    Dataset.from_list(erows).save_to_disk(str(ep / "samples"))
    holdouts = tmp_path / "holdouts"
    holdouts.mkdir()
    (holdouts / "robovqa.json").write_text(json.dumps(["robovqa_star:5", "not_in_pack"]))
    return str(root), str(holdouts)


def test_robovqa_holdout_media_fix_and_rendering(tmp_path):
    root, holdouts = _er15_pack(tmp_path)
    tok = _PromptTok()
    ds = Er15QaFramesDatasetConfig(
        subset="robovqa_star", root=root, holdout_dir=holdouts, yes_fraction=None
    ).build(tok)
    assert ds.n_holdout == 1 and len(ds) == 5
    assert all(ds.raw_row(i)["example_id"] != "robovqa_star:5" for i in range(len(ds)))
    paths, turns = ds.format_row(0, ds.epoch_rng(0))
    assert len(paths) == 8 and all(os.path.isfile(p) for p in paths)
    assert "robovqa_train" not in paths[0]
    assert paths == sorted(paths)  # temporal order
    ((user, answer),) = turns
    assert user.split("\n", 1)[1] == "question 0?" and "video" in user.split("\n", 1)[0]
    assert "<image>" not in user and answer == "yes"
    ex = ds[0]
    assert ex["loss_masks"].sum() > 0 and ex["images"].shape[0] == 16  # 8 frames x 2 crops


def test_robovqa_yes_no_redraw(tmp_path):
    root, holdouts = _er15_pack(tmp_path)
    ds = Er15QaFramesDatasetConfig(
        subset="robovqa_star", root=root, holdout_dir=holdouts, yes_fraction=0.5
    ).build(_PromptTok())
    answers = [json.loads(ds.raw_row(i)["chat"])[1]["value"] for i in range(len(ds))]
    assert len(answers) == 5  # same length as after the hold-out
    assert answers.count("yes") == answers.count("no") == 2
    assert {"pick up the cup"} <= set(answers)  # non-yes/no rows kept once


def test_robovqa_requires_its_holdout(tmp_path):
    root, _ = _er15_pack(tmp_path)
    with pytest.raises(OLMoConfigurationError, match="holdout_dir"):
        Er15QaFramesDatasetConfig(subset="robovqa_star", root=root, holdout_dir=None).build(
            _PromptTok()
        )
    with pytest.raises(OLMoConfigurationError, match="not found"):
        Er15QaFramesDatasetConfig(
            subset="robovqa_star", root=root, holdout_dir=str(tmp_path / "nope")
        ).build(_PromptTok())


def test_egoplan_frames_plus_observation_and_mc(tmp_path):
    root, _ = _er15_pack(tmp_path)
    ds = Er15QaFramesDatasetConfig(subset="egoplan", root=root).build(_PromptTok())
    assert len(ds) == 2
    paths, turns = ds.format_row(0, ds.epoch_rng(0))
    assert len(paths) == 8 and paths[-1].endswith("original.png")
    assert [int(Path(p).stem) for p in paths[:-1]] == [1, 3, 5, 7, 8, 10, 12]  # 7 of 12 frames
    paths, _ = ds.format_row(1, ds.epoch_rng(1))
    assert len(paths) == 4  # all 3 frames + observation
    seen_answers = set()
    for epoch in range(30):
        ds.set_epoch(epoch)
        ((user, answer),) = ds.format_row(0, ds.epoch_rng(0))[1]
        assert "Image 8" in user.split("\n", 1)[0] or "last image" in user.split("\n", 1)[0]
        assert "close oven" in answer or answer.strip(" .()[]{}<>:;=\t") in ("C", "c", "3", "iii")
        assert "Please answer directly" not in user
        seen_answers.add(answer)
    assert len(seen_answers) > 1  # the MC templating varies with the epoch


def test_unknown_subset_is_refused():
    with pytest.raises(OLMoConfigurationError):
        Er15QaFramesDatasetConfig(subset="cosmos").validate()


# --------------------------------------------------------------------------------------------
# EVUD and STAR (extracted frames)
# --------------------------------------------------------------------------------------------


def _write_index(frames_root: Path, source: str, keys, *, broken=()):
    src = frames_root / source
    (src / "index").mkdir(parents=True, exist_ok=True)
    with open(src / "index" / "part-00000-of-00001.jsonl", "w") as f:
        for key in keys:
            if key in broken:
                f.write(json.dumps(dict(key=key, video="x", error="cannot open")) + "\n")
                continue
            rel = [f"frames/{key}/{j:02d}.jpg" for j in range(8)]
            for j, r in enumerate(rel):
                _jpg(src / r, color=(j * 30, 0, 0))
            f.write(json.dumps(dict(key=key, video="x", frames=rel)) + "\n")


def _evud(tmp_path: Path):
    home = tmp_path / "EVUD" / "ft_json"
    home.mkdir(parents=True)

    def conv(*qa):
        out = []
        for i, (q, a) in enumerate(qa):
            out += [
                {"from": "human", "value": ("<video>\n" if i == 0 else "") + q},
                {"from": "gpt", "value": a},
            ]
        return out

    (home / "ego4d_vqa.json").write_text(
        json.dumps(
            [
                dict(
                    id=0, video="ego4d_vqa_videos/a/0.mp4", conversations=conv(("Where?", "Here"))
                ),
                dict(id=1, video="ego4d_vqa_videos/a/1.mp4", conversations=conv(("Empty?", ""))),
            ]
        )
    )
    (home / "ego4d_vqa_gemini.json").write_text(
        json.dumps(
            [
                dict(
                    id=0,
                    video="ego4d_vqa_gen_videos/b/1.mp4",
                    conversations=conv(("Q1?", "A1."), ("Q2?", "A2."), ("Q3?", "A3.")),
                )
            ]
        )
    )
    (home / "hm3d_captioning.json").write_text(
        json.dumps(
            [
                dict(
                    id=0,
                    video="hm3d_gen_videos/s/door.mp4",
                    conversations=conv(("What is happening in the video?", "Walking to a door.")),
                )
            ]
        )
    )
    return str(tmp_path / "EVUD")


def test_evud_rows_render_and_cover(tmp_path):
    home = _evud(tmp_path)
    frames = tmp_path / "frames"
    keys = [c["key"] for c in vf.evud_clips(home)]
    assert keys == ["ego4d_vqa_videos/a/0", "ego4d_vqa_gen_videos/b/1", "hm3d_gen_videos/s/door"]
    _write_index(frames, "evud", keys)
    tok = _PromptTok()
    ds = EvudFramesDatasetConfig(evud_home=home, frames_root=str(frames)).build(tok)
    assert len(ds) == 3  # the row with an empty answer is dropped, as in mm_olmo
    _, (turn,) = ds.format_row(0, ds.epoch_rng(0))
    assert turn[0].startswith("video_short_answer: ") and "Where?" in turn[0] and turn[1] == "Here"
    _, turns = ds.format_row(1, ds.epoch_rng(1))
    assert sorted(a for _, a in turns) == ["A1.", "A2.", "A3."]
    assert "frames" in turns[0][0] and all("frames" not in u for u, _ in turns[1:])
    _, (cap,) = ds.format_row(2, ds.epoch_rng(2))
    assert cap[1] == "Walking to a door." and "What is happening" not in cap[0]
    assert cap[0].split("\n", 1)[1] in vf.VIDEO_SHORT_CAPTION_PROMPTS
    ex = ds[1]
    assert ex["loss_masks"].sum() > 0


def test_evud_coverage_is_enforced(tmp_path):
    home = _evud(tmp_path)
    frames = tmp_path / "frames"
    keys = [c["key"] for c in vf.evud_clips(home)]
    _write_index(frames, "evud", keys, broken={keys[0]})
    with pytest.raises(OLMoConfigurationError, match="cover 2 of 3"):
        EvudFramesDatasetConfig(evud_home=home, frames_root=str(frames)).build(_PromptTok())
    ds = EvudFramesDatasetConfig(
        evud_home=home, frames_root=str(frames), min_frame_coverage=0.5
    ).build(_PromptTok())
    assert len(ds) == 2
    with pytest.raises(OLMoConfigurationError, match="No frame index"):
        EvudFramesDatasetConfig(evud_home=home, frames_root=str(tmp_path / "none")).build(
            _PromptTok()
        )
    with pytest.raises(OLMoConfigurationError):
        EvudFramesDatasetConfig(subsets=("vsr",)).validate()


def _star(tmp_path: Path, n_questions=7):
    home = tmp_path / "STAR"
    home.mkdir()
    rows = []
    for i in range(n_questions):
        opts = [f"The thing {j}." for j in range(4)]
        rows.append(
            dict(
                video_id="ABCDE",
                start=1.0,
                end=7.5,
                question=f"Which object {i}?",
                answer=opts[i % 4],
                choices=[{"choice_id": j, "choice": o} for j, o in enumerate(opts)],
            )
        )
    rows.append(
        dict(
            video_id="FGHIJ",
            start="0.5",
            end="3",
            question="Unanswerable MC?",
            answer="Nothing.",
            choices=[{"choice_id": 0, "choice": "Else."}],
        )
    )
    (home / "STAR_train_compressed.json").write_text(json.dumps(rows))
    return str(home)


def test_star_groups_one_form_per_question_and_varies_by_epoch(tmp_path):
    home = _star(tmp_path)
    frames = tmp_path / "frames"
    keys = [c["key"] for c in vf.star_clips(home, charades_dir="/c")]
    assert keys == ["ABCDE_1.0_7.5", "FGHIJ_0.5_3.0"]
    _write_index(frames, "star", keys)
    ds = StarFramesDatasetConfig(star_home=home, frames_root=str(frames)).build(_PromptTok())
    # 7 questions -> groups of 4 and 3 (split_into_groups, max 5); the second clip: 1 question
    assert len(ds) == 3 and ds.n_no_answer == 1
    assert [len(g) for _, g in ds._rows] == [4, 3, 1]
    kinds_seen: set = set()
    for epoch in range(10):
        ds.set_epoch(epoch)
        _, turns = ds.format_row(0, ds.epoch_rng(0))
        questions = [u for u, _ in turns]
        assert len(turns) == 4
        # every question once, in exactly one form
        for i in range(4):
            assert sum(f"Which object {i}?" in q for q in questions) == 1
        kinds_seen.update(q.startswith("video_short_answer: ") for q in questions)
    assert kinds_seen == {True, False}


def test_determinism_per_seed_index_epoch(tmp_path):
    home = _star(tmp_path)
    frames = tmp_path / "frames"
    _write_index(frames, "star", [c["key"] for c in vf.star_clips(home, charades_dir="/c")])
    cfg = StarFramesDatasetConfig(star_home=home, frames_root=str(frames))
    a, b = cfg.build(_PromptTok()), cfg.build(_PromptTok())
    for epoch in (0, 3):
        ea, eb = a.get(0, epoch), b.get(0, epoch)
        np.testing.assert_array_equal(ea["input_ids"], eb["input_ids"])
    # frames are fixed; only the prompt changes with the epoch
    assert a.format_row(0, a.epoch_rng(0, 0))[0] == a.format_row(0, a.epoch_rng(0, 5))[0]
    assert a.get(0, 0)["input_ids"].tolist() != a.get(0, 1)["input_ids"].tolist()


# --------------------------------------------------------------------------------------------
# Real data (Weka), gated on the paths
# --------------------------------------------------------------------------------------------


@pytest.mark.skipif(
    not os.path.isdir(os.path.join(vf.ER15_QA_HOME, "robovqa_star"))
    or not os.path.isdir(vf.ER15_HOLDOUT_DIR),
    reason="ER1.5 pack not mounted",
)
def test_real_robovqa_counts_and_yes_rate():
    ds = Er15QaFramesDatasetConfig(subset="robovqa_star", yes_fraction=0.5).build(_PromptTok())
    assert ds.n_holdout == 2000 and len(ds) == 798_787
    paths, turns = ds.format_row(0, ds.epoch_rng(0))
    assert len(paths) == 8 and all(os.path.isfile(p) for p in paths)


@pytest.mark.skipif(
    not os.path.isdir(os.path.join(vf.ER15_QA_HOME, "egoplan")), reason="ER1.5 pack not mounted"
)
def test_real_egoplan_rows():
    ds = Er15QaFramesDatasetConfig(subset="egoplan").build(_PromptTok())
    assert len(ds) == 42_268
    paths, turns = ds.format_row(5, ds.epoch_rng(5))
    assert len(paths) <= 8 and "original_" in paths[-1] and len(turns) == 1


@pytest.mark.skipif(not os.path.isdir(vf.EVUD_HOME), reason="EVUD not mounted")
def test_real_evud_clip_enumeration():
    assert len(vf.evud_clips()) == 1_045 + 13_789 + 1_298


@pytest.mark.skipif(not os.path.isdir(vf.STAR_HOME), reason="STAR not mounted")
def test_real_star_clip_enumeration():
    assert len(vf.star_clips()) == 16_206
