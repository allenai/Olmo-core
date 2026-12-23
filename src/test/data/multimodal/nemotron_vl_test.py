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
    assert kept == [("How many?", "<think>\nlook\n</think>\n\n4")]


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
