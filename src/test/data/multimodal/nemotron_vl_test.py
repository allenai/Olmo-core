import json

import numpy as np
import pytest

from olmo_core.data.multimodal.nemotron_vl import (
    NemotronVlDatasetConfig,
    parse_nemotron_row,
    split_think,
)


@pytest.mark.parametrize(
    "text,trace,answer",
    [
        ("<think></think>3", "", "3"),
        ("<think>count them\none two</think>\n2", "count them\none two", "2"),
        ("plain answer", "", "plain answer"),
    ],
)
def test_split_think(text, trace, answer):
    assert split_think(text) == (trace, answer)


def _row(images, q="\nHow many?", a="<think>look</think>4"):
    return {
        "id": "x",
        "messages": [
            {"role": "user", "content": [*({"type": "image", "image": p} for p in images), q]},
            {"role": "assistant", "content": [a]},
        ],
    }


def test_parse_strip_and_keep():
    images, turns = parse_nemotron_row(_row(["a.jpg", "b.jpg"]))
    assert images == ["a.jpg", "b.jpg"]
    assert turns == [("How many?", "4")]
    _, kept = parse_nemotron_row(_row(["a.jpg"]), think="keep")
    assert kept == [("How many?", "<think>look\n</think>\n\n4")]


def test_parse_rejects_malformed_or_nested_think():
    with pytest.raises(ValueError, match="malformed or unclosed"):
        parse_nemotron_row(_row(["a.jpg"], a="<think></think>\n<think>nested</think>4"), think="keep")
    with pytest.raises(ValueError, match="malformed or unclosed"):
        parse_nemotron_row(_row(["a.jpg"], a="<think>unclosed trace"), think="keep")
    # <answer> tags are stripped cleanly
    _, kept = parse_nemotron_row(_row(["a.jpg"], a="<think>step</think><answer>7</answer>"), think="keep")
    assert kept == [("How many?", "<think>step\n</think>\n\n7")]


def test_parse_multi_turn():
    row = _row(["a.jpg"])
    row["messages"] += [
        {"role": "user", "content": ["and dogs?"]},
        {"role": "assistant", "content": ["<think></think>1"]},
    ]
    assert parse_nemotron_row(row)[1] == [("How many?", "4"), ("and dogs?", "1")]


def test_parse_without_pair_raises():
    with pytest.raises(ValueError):
        parse_nemotron_row({"id": "y", "messages": [{"role": "user", "content": ["hi"]}]})


@pytest.mark.parametrize("n_images", [1, 3])
def test_builds_examples(tmp_path, n_images):
    from PIL import Image

    from olmo_core.data.multimodal.olmo35_layout import (
        OLMO35_TOKEN_IDS,
        load_olmo35_sft_tokenizer,
    )

    import os

    local = "/weka/oe-training-default/jasonr/mmsft-eval/tokenizers/dolma2-tokenizer-olmo35-8b97170"
    try:
        tokenizer, _ = (
            load_olmo35_sft_tokenizer(local)
            if os.path.isdir(local)
            else load_olmo35_sft_tokenizer()
        )
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"olmo35 tokenizer not available: {exc}")
    paths = []
    for i in range(n_images):
        Image.fromarray(np.full((64, 96, 3), 40 * i, dtype=np.uint8)).save(tmp_path / f"{i}.jpg")
        paths.append(f"{i}.jpg")
    jsonl = tmp_path / "rows.jsonl"
    jsonl.write_text("\n".join(json.dumps(_row(paths)) for _ in range(3)) + "\n")
    ds = NemotronVlDatasetConfig(
        name="t", jsonl_path=str(jsonl), image_root=str(tmp_path), token_ids=OLMO35_TOKEN_IDS
    ).build(tokenizer)
    assert len(ds) == 3
    ex = ds.get(1, 0)
    assert ex["images"].shape[0] >= n_images
    assert ex["loss_masks"].sum() > 0
    assert int(np.asarray(ex["token_type_ids"]).sum()) > 0


def test_multithreaded_pread_is_race_free(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    jsonl = tmp_path / "mt.jsonl"
    n_rows = 200
    jsonl.write_text(
        "\n".join(json.dumps(_row(["a.jpg"], q=f"Q{i} " + ("x" * (i % 73)), a=str(i))) for i in range(n_rows))
        + "\n"
    )
    ds = NemotronVlDatasetConfig(name="mt", jsonl_path=str(jsonl), image_root=str(tmp_path)).build(None)

    def worker(seed: int) -> None:
        rng = np.random.RandomState(seed)
        for _ in range(400):
            idx = int(rng.randint(0, n_rows))
            r = ds.row(idx)
            assert r["messages"][1]["content"][0] == str(idx)

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(worker, range(16)))


def test_rgba_white_bg_and_high_res_max_crops(tmp_path):
    import os
    from PIL import Image

    from olmo_core.data.multimodal.olmo35_layout import (
        OLMO35_TOKEN_IDS,
        load_olmo35_sft_tokenizer,
    )

    local = "/weka/oe-training-default/jasonr/mmsft-eval/tokenizers/dolma2-tokenizer-olmo35-8b97170"
    if not os.path.isdir(local):
        pytest.skip("olmo35 tokenizer not available")
    tokenizer, _ = load_olmo35_sft_tokenizer(local)

    # 1. Fully transparent black-RGB RGBA image must composite onto WHITE (not black!)
    rgba = np.zeros((128, 128, 4), dtype=np.uint8)  # R=0,G=0,B=0,A=0 -> white after compositing
    Image.fromarray(rgba, mode="RGBA").save(tmp_path / "alpha.png")
    # 2. Large image to exercise high_res_max_crops
    Image.fromarray(np.full((2400, 2400, 3), 120, dtype=np.uint8)).save(tmp_path / "big.jpg")
    jsonl = tmp_path / "rows.jsonl"
    jsonl.write_text(
        json.dumps(_row(["alpha.png"], a="white")) + "\n" + json.dumps(_row(["big.jpg"], a="big")) + "\n"
    )

    ds_lo = NemotronVlDatasetConfig(
        name="t",
        jsonl_path=str(jsonl),
        image_root=str(tmp_path),
        p_high_res=1.0,
        high_res_max_crops=12,
        token_ids=OLMO35_TOKEN_IDS,
    ).build(tokenizer)
    ds_hi = NemotronVlDatasetConfig(
        name="t",
        jsonl_path=str(jsonl),
        image_root=str(tmp_path),
        p_high_res=1.0,
        high_res_max_crops=24,
        token_ids=OLMO35_TOKEN_IDS,
    ).build(tokenizer)

    ex_alpha = ds_lo.get(0, 0)
    # Normalized white pixels in SigLIP/CLIP are positive (> +0.5), whereas black pixels are negative (< -0.5)
    assert float(ex_alpha["images"].mean()) > 0.5, f"RGBA composited onto dark bg: mean={ex_alpha['images'].mean()}"

    ex_lo = ds_lo.get(1, 0)
    ex_hi = ds_hi.get(1, 0)
    assert ex_lo["images"].shape[0] <= 13  # global + <=12 crops
    assert ex_hi["images"].shape[0] > ex_lo["images"].shape[0]

