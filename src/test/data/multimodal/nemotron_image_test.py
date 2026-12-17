"""CPU tests for the Nemotron-Image-Training sources: response cleaning, conversation parsing, the
prepare step (image join, dropped rows, downscaling) and the task tags."""

import io
import json
import tarfile

import pytest

from olmo_core.data.multimodal import NemotronImageDatasetConfig
from olmo_core.data.multimodal import nemotron_image as nv
from olmo_core.exceptions import OLMoConfigurationError


class _PromptTok:
    """Minimal tokenizer that records the user turns it templates."""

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


def _png(size=(64, 48)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, color=(30, 80, 140)).save(buf, format="PNG")
    return buf.getvalue()


def _row(row_id, image, turns):
    messages = []
    for k, (question, answer) in enumerate(turns):
        content = (
            [question] if k or image is None else [{"type": "image", "image": image}, question]
        )
        messages.append({"role": "user", "content": content})
        messages.append({"role": "assistant", "content": [answer]})
    return {"id": row_id, "messages": messages}


# ---------------------------------------------------------------------------
# Cleaning and parsing
# ---------------------------------------------------------------------------


def test_clean_caption_drops_filler_opening_only():
    text = "This is a detailed description of the provided image.\n\nA dog on a beach."
    assert nv.clean_caption(text) == "A dog on a beach."
    assert nv.clean_caption("Of course! Here it is:\nA cat.") == "A cat."
    assert nv.clean_caption("A cat. Of course, it sleeps.") == "A cat. Of course, it sleeps."
    assert nv.clean_caption("Of course.\n") is None


def test_clean_reasoning_keeps_trace_and_answer():
    assert nv.clean_reasoning("<think>\nCount: 6.\n</think>\n\\boxed{6}") == (
        "<think>\nCount: 6.\n</think>\n\\boxed{6}"
    )
    assert nv.clean_reasoning("<think>a</think>'Al Jazeera', 65%.") == (
        "<think>\na\n</think>\n'Al Jazeera', 65%."
    )


@pytest.mark.parametrize(
    "text",
    [
        "<think>never closed",
        "<think>trace</think>",
        "<think></think>answer",
        "answer without a trace",
        "<think>a</think>b<think>c</think>d",
    ],
)
def test_clean_reasoning_rejects_malformed(text):
    assert nv.clean_reasoning(text) is None


def test_parse_conversation_multi_turn():
    row = _row("r", "a.png", [("Q1?", "A1"), ("Q2?", "A2")])
    assert nv.parse_conversation(row, nv.clean_caption) == ("a.png", ["Q1?", "Q2?"], ["A1", "A2"])


def test_parse_conversation_rejects_no_image_and_bad_responses():
    assert nv.parse_conversation(_row("r", None, [("Q?", "A")]), nv.clean_caption) is None
    bad = _row("r", "a.png", [("Q?", "<think>open")])
    assert nv.parse_conversation(bad, nv.clean_reasoning) is None
    two = _row("r", "a.png", [("Q?", "A")])
    two["messages"][0]["content"].append({"type": "image", "image": "b.png"})
    assert nv.parse_conversation(two, nv.clean_caption) is None


# ---------------------------------------------------------------------------
# Prepare and build
# ---------------------------------------------------------------------------


def _prepare(tmp_path, monkeypatch, rows, images, name="nemotron_ecd"):
    """Prepare ``rows`` with ``images`` ({ref: bytes}) served from one tar."""
    jsonl = tmp_path / "in.jsonl"
    jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tar_path = tmp_path / "images.tar"
    with tarfile.open(tar_path, "w") as tar:
        for ref, data in images.items():
            info = tarfile.TarInfo(f"images/{ref}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    subset = nv.NEMOTRON_SUBSETS[name]
    monkeypatch.setitem(
        nv.NEMOTRON_IMAGE_SOURCES,
        subset.images,
        lambda root: nv._TarSource(str(tar_path), nv._image_ref),
    )
    root = tmp_path / "prepared"
    stats = nv.prepare_nemotron_subset(name, str(root), jsonl_path=str(jsonl), num_workers=2)
    return root, stats


def test_prepare_joins_images_and_drops_unusable_rows(tmp_path, monkeypatch):
    from olmo_core.data.multimodal.dataset_compat import load_from_disk_compat

    rows = [
        _row("b", "1.png", [("Q?", "<think>t</think>A")]),
        _row("a", "1.png", [("Other Q?", "<think>t</think>B")]),
        _row("c", "missing.png", [("Q?", "<think>t</think>A")]),
        _row("d", "2.png", [("Q?", "<think>never closed")]),
        _row("e", "1.png", [("Q?", "<think>t</think>A")]),  # duplicate of "b"
    ]
    root, stats = _prepare(tmp_path, monkeypatch, rows, {"1.png": _png(), "2.png": _png()})
    assert stats["jsonl_rows"] == 5
    assert stats["parsed_rows"] == 3
    assert stats["duplicate_rows"] == 1
    assert stats["rows"] == 2
    data = load_from_disk_compat(str(root / "nemotron_ecd"))
    assert data["id"] == ["b", "a"]  # an image's rows in JSONL order
    assert data[0]["responses"] == ["<think>\nt\n</think>\nA"]
    assert json.loads((root / "nemotron_ecd" / "prepare_stats.json").read_text())["rows"] == 2


def test_prepare_downscales_large_images(tmp_path, monkeypatch):
    from PIL import Image

    from olmo_core.data.multimodal.dataset_compat import load_from_disk_compat

    rows = [_row("a", "big.png", [("Q?", "<think>t</think>A")])]
    root, _ = _prepare(tmp_path, monkeypatch, rows, {"big.png": _png((4000, 1000))})
    image = Image.open(io.BytesIO(load_from_disk_compat(str(root / "nemotron_ecd"))[0]["image"]))
    assert image.format == "JPEG"
    assert max(image.size) == nv.MAX_IMAGE_SIDE


def test_example_is_tagged_with_the_subset_style(tmp_path, monkeypatch):
    rows = [
        _row(
            "a",
            "1.png",
            [("Which bar is highest?", "<think>t</think>B"), ("Why?", "<think>u</think>C")],
        )
    ]
    root, _ = _prepare(tmp_path, monkeypatch, rows, {"1.png": _png()})
    tok = _PromptTok()
    ds = NemotronImageDatasetConfig(
        subset="nemotron_ecd", dataset_path=str(root), max_crops=1
    ).build(tok)
    assert len(ds) == 1
    assert ds[0]["loss_masks"].sum() > 0
    assert "chart_reasoning: Which bar is highest?" in [p for p in tok.prompts if p]
    assert "chart_reasoning: Why?" not in tok.prompts


def test_unprepared_subset_is_a_clear_error(tmp_path):
    with pytest.raises(OLMoConfigurationError, match="nemotron_image nemotron_ecd"):
        NemotronImageDatasetConfig(subset="nemotron_ecd", dataset_path=str(tmp_path)).build(
            _PromptTok()
        )
    with pytest.raises(OLMoConfigurationError, match="unknown Nemotron subset"):
        NemotronImageDatasetConfig(subset="ecd").build(_PromptTok())


def test_every_subset_has_a_distinct_task_tag_per_kind():
    styles = {s.style for s in nv.NEMOTRON_SUBSETS.values()}
    assert {"detailed_caption", "text_caption", "chart_reasoning"} <= styles
    for subset in nv.NEMOTRON_SUBSETS.values():
        assert subset.style.endswith("_reasoning") == subset.reasoning
        assert subset.images in nv.NEMOTRON_IMAGE_SOURCES
        assert subset.release in nv.NEMOTRON_RELEASES


def test_prepare_keeps_one_copy_of_a_repeated_image(tmp_path, monkeypatch):
    """A parquet source holding the same image bytes twice emits its rows once."""
    import hashlib

    import pyarrow as pa
    import pyarrow.parquet as pq

    from olmo_core.data.multimodal.dataset_compat import load_from_disk_compat

    data = _png()
    ref = f"deepvision_reasoning/images/{hashlib.sha256(data).hexdigest()}.png"
    parquet = tmp_path / "source.parquet"
    pq.write_table(
        pa.table({"images": [[{"bytes": data, "path": None}]] * 4}), parquet, row_group_size=1
    )
    monkeypatch.setitem(
        nv.NEMOTRON_IMAGE_SOURCES,
        "deepvision",
        lambda root: nv._Sha256ParquetSource(
            str(parquet), "images", "deepvision_reasoning/images/"
        ),
    )
    jsonl = tmp_path / "in.jsonl"
    rows = [
        _row("a", ref, [("Q?", "<think>t</think>A")]),
        _row("b", ref, [("R?", "<think>t</think>B")]),
    ]
    jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows))
    root = tmp_path / "prepared"
    stats = nv.prepare_nemotron_subset(
        "nemotron_deepvision", str(root), jsonl_path=str(jsonl), num_workers=2
    )
    assert stats["images"] == 1
    assert load_from_disk_compat(str(root / "nemotron_deepvision"))["id"] == ["a", "b"]


def test_prepare_skips_shards_with_no_referenced_image(tmp_path, monkeypatch):
    """A tar holding none of the referenced images (most cc3m tars hold some) writes no shard."""
    from olmo_core.data.multimodal.dataset_compat import load_from_disk_compat

    for tar_name, refs in (("a.tar", ["1.png"]), ("b.tar", ["unused.png"])):
        with tarfile.open(tmp_path / tar_name, "w") as tar:
            for ref in refs:
                data = _png()
                info = tarfile.TarInfo(ref)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    monkeypatch.setitem(
        nv.NEMOTRON_IMAGE_SOURCES,
        "ecd",
        lambda root: nv._TarSource(str(tmp_path / "*.tar"), nv._image_ref),
    )
    jsonl = tmp_path / "in.jsonl"
    jsonl.write_text(json.dumps(_row("a", "1.png", [("Q?", "<think>t</think>A")])) + "\n")
    root = tmp_path / "prepared"
    stats = nv.prepare_nemotron_subset(
        "nemotron_ecd", str(root), jsonl_path=str(jsonl), num_workers=2
    )
    assert stats["rows"] == 1
    assert load_from_disk_compat(str(root / "nemotron_ecd"))["id"] == ["a"]


def test_compose_raven_lays_out_matrix_and_labelled_choices():
    from PIL import Image

    panel = _png((160, 160))
    image = Image.open(io.BytesIO(nv.compose_raven([panel] * 8, [panel] * 8)))
    assert image.format == "PNG"
    assert image.size[0] >= 4 * 160  # four choices a row
    assert image.size[1] >= 5 * 160  # three matrix rows and two choice rows
    with pytest.raises(ValueError, match="8 context panels"):
        nv.compose_raven([panel] * 7, [panel] * 8)


def test_combined_source_routes_references_by_predicate():
    class _Fixed:
        def __init__(self, tag):
            self.tag = tag

        def shards(self, needed):
            return [list(needed)] if needed else []

        def fetch(self, shard, needed):
            for ref in shard:
                yield ref, self.tag

    source = nv._CombinedSource(((nv._is_url, _Fixed(b"web")), (nv._is_not_url, _Fixed(b"tar"))))
    needed = {"https://example.com/a.png", "media/b.png"}
    fetched = dict(
        ref_data
        for shard in source.shards(sorted(needed))
        for ref_data in source.fetch(shard, needed)
    )
    assert fetched == {"https://example.com/a.png": b"web", "media/b.png": b"tar"}


def test_batch_index_reads_the_rows_the_hf_loader_reads(tmp_path, monkeypatch):
    import pickle

    from olmo_core.data.multimodal.dataset_compat import load_from_disk_compat

    rows = [
        _row(f"r{k:02d}", f"{k % 3}.png", [(f"Q{k}?", f"<think>t{k}</think>A{k}")])
        for k in range(25)
    ]
    root, stats = _prepare(tmp_path, monkeypatch, rows, {f"{k}.png": _png() for k in range(3)})
    prepared = str(root / "nemotron_ecd")
    assert (root / "nemotron_ecd" / nv.BATCH_INDEX).exists()  # written by prepare
    reference = load_from_disk_compat(prepared)
    indexed = nv._IndexedArrow(prepared)
    assert len(indexed) == len(reference) == stats["rows"]
    for i in (0, 7, len(reference) - 1):
        assert indexed[i] == reference[i]
    clone = pickle.loads(pickle.dumps(indexed))
    assert clone[3] == reference[3]
    with pytest.raises(IndexError):
        indexed[len(reference)]
    ds = NemotronImageDatasetConfig(
        subset="nemotron_ecd", dataset_path=str(root), max_crops=1
    ).build(_PromptTok())
    assert isinstance(ds._data, nv._IndexedArrow)


def test_batch_index_spans_shards_and_batches(tmp_path):
    """Several ``data-*.arrow`` stream files of several record batches each, as ``save_to_disk``
    writes them."""
    import pyarrow as pa

    out = tmp_path / "subset"
    out.mkdir()
    schema = pa.schema([("id", pa.string()), ("image", pa.binary())])
    k = 0
    for shard in range(3):
        with pa.ipc.new_stream(str(out / f"data-{shard:05d}-of-00003.arrow"), schema) as writer:
            for _ in range(4):
                ids = [f"{k + j:04d}" for j in range(250)]
                writer.write_batch(pa.record_batch([ids, [b"x"] * 250], schema=schema))
                k += 250
    assert nv.write_batch_index(str(out)) == 3000
    bidx = json.loads((out / nv.BATCH_INDEX).read_text())
    assert isinstance(bidx["id_sha256"], str) and len(bidx["id_sha256"]) == 64
    indexed = nv._IndexedArrow(str(out))
    assert indexed.id_sha256 == bidx["id_sha256"]
    assert indexed.ordered_id_sha256() == bidx["id_sha256"]
    assert [indexed[i]["id"] for i in (0, 249, 250, 999, 1000, 2999)] == [
        "0000",
        "0249",
        "0250",
        "0999",
        "1000",
        "2999",
    ]
    # Legacy batch_index.json without id_sha256 computes the exact same digest across shards.
    bidx.pop("id_sha256")
    (out / nv.BATCH_INDEX).write_text(json.dumps(bidx))
    legacy = nv._IndexedArrow(str(out))
    assert legacy.id_sha256 is None
    assert legacy.ordered_id_sha256() == indexed.id_sha256

    # Shards without an id column omit id_sha256 from batch_index.json.
    no_id = tmp_path / "no_id"
    no_id.mkdir()
    no_id_schema = pa.schema([("image", pa.binary())])
    with pa.ipc.new_stream(str(no_id / "data-00000-of-00001.arrow"), no_id_schema) as writer:
        writer.write_batch(pa.record_batch([[b"x", b"y"]], schema=no_id_schema))
    assert nv.write_batch_index(str(no_id)) == 2
    assert "id_sha256" not in json.loads((no_id / nv.BATCH_INDEX).read_text())


def test_keep_rows_trains_on_the_listed_rows_only(tmp_path, monkeypatch):
    rows = [
        _row(name, "1.png", [(f"Question {name}?", f"<think>t</think>{name}")]) for name in "abc"
    ]
    root, _ = _prepare(tmp_path, monkeypatch, rows, {"1.png": _png()})
    keep = tmp_path / "keep.json"
    keep.write_text(json.dumps({"prepared_rows": 3, "rows": [2, 0]}))
    tok = _PromptTok()
    ds = NemotronImageDatasetConfig(
        subset="nemotron_ecd", dataset_path=str(root), max_crops=1, keep_rows_path=str(keep)
    ).build(tok)
    assert len(ds) == 2
    ds[0], ds[1]
    asked = [p for p in tok.prompts if p]
    assert asked == ["chart_reasoning: Question c?", "chart_reasoning: Question a?"]


@pytest.mark.parametrize(
    "keep",
    [
        {"prepared_rows": 4, "rows": [0]},
        {"prepared_rows": 3, "rows": [3]},
        {"prepared_rows": 3, "rows": []},
        {"prepared_rows": 3, "rows": [0], "id_sha256": ""},
        {"prepared_rows": 3, "rows": [0], "id_sha256": 123},
        {"prepared_rows": 3, "rows": [0], "id_sha256": "0" * 64},
    ],
)
def test_keep_rows_made_for_another_preparation_is_refused(tmp_path, monkeypatch, keep):
    rows = [_row(name, "1.png", [("Q?", "<think>t</think>A")]) for name in "abc"]
    root, _ = _prepare(tmp_path, monkeypatch, rows, {"1.png": _png()})
    path = tmp_path / "keep.json"
    path.write_text(json.dumps(keep))
    with pytest.raises(OLMoConfigurationError):
        NemotronImageDatasetConfig(
            subset="nemotron_ecd", dataset_path=str(root), keep_rows_path=str(path)
        ).build(_PromptTok())


def test_keep_rows_id_sha256_catches_same_count_reordering(tmp_path, monkeypatch, caplog):
    from olmo_core.data.multimodal.dataset_compat import IndexedArrow
    from olmo_core.data.multimodal.sft_common import load_keep_rows, write_keep_rows

    rows = [
        _row(name, "1.png", [(f"Question {name}?", f"<think>t</think>{name}")]) for name in "abc"
    ]
    prep1, prep2 = tmp_path / "prep1", tmp_path / "prep2"
    prep1.mkdir()
    prep2.mkdir()
    root1, _ = _prepare(prep1, monkeypatch, rows, {"1.png": _png()})
    digest1 = IndexedArrow(str(root1 / "nemotron_ecd")).ordered_id_sha256()
    keep = tmp_path / "keep_bound.json"
    write_keep_rows(str(keep), [2, 0], prepared_rows=3, id_sha256=digest1)

    tok = _PromptTok()
    with caplog.at_level("WARNING"):
        ds = NemotronImageDatasetConfig(
            subset="nemotron_ecd", dataset_path=str(root1), max_crops=1, keep_rows_path=str(keep)
        ).build(tok)
    assert len(ds) == 2
    assert "has no 'id_sha256'" not in caplog.text

    # Rebuilt preparation with the exact same row count but reversed row order is refused.
    root2, _ = _prepare(prep2, monkeypatch, list(reversed(rows)), {"1.png": _png()})
    with pytest.raises(OLMoConfigurationError, match="row IDs do not match"):
        NemotronImageDatasetConfig(
            subset="nemotron_ecd", dataset_path=str(root2), max_crops=1, keep_rows_path=str(keep)
        ).build(_PromptTok())

    # A caller that cannot verify 'id_sha256' refuses a digest-bound keep file rather than ignoring it.
    with pytest.raises(OLMoConfigurationError, match="cannot be verified"):
        load_keep_rows(str(keep), 3, "no_id_source")

    # Legacy file without 'id_sha256' loads with a warning by default, or fails if required.
    legacy = tmp_path / "keep_legacy.json"
    write_keep_rows(str(legacy), [0, 2], prepared_rows=3)
    with caplog.at_level("WARNING"):
        assert load_keep_rows(str(legacy), 3, "prep1", expected_id_sha256=digest1).tolist() == [
            0,
            2,
        ]
    assert "has no 'id_sha256'" in caplog.text
    with pytest.raises(OLMoConfigurationError, match="missing 'id_sha256'"):
        load_keep_rows(str(legacy), 3, "prep1", expected_id_sha256=digest1, require_id_sha256=True)


# ---------------------------------------------------------------------------
# Caption overrides
# ---------------------------------------------------------------------------


def _caption_rows(captions):
    return [
        _row(f"row{k}", f"{k}.png", [("Describe this image.", caption)])
        for k, caption in enumerate(captions)
    ]


def _prepare_captions(tmp_path, monkeypatch, captions, name="nemotron_openimages_1"):
    tmp_path.mkdir(exist_ok=True)
    images = {f"{k}.png": _png((64 + 8 * k, 48)) for k in range(len(captions))}
    root, stats = _prepare(tmp_path, monkeypatch, _caption_rows(captions), images, name=name)
    assert stats["rows"] == len(captions)
    return root


def _captions_dataset(root, overrides=None, name="nemotron_openimages_1", **kwargs):
    return NemotronImageDatasetConfig(
        subset=name,
        dataset_path=str(root),
        max_crops=1,
        caption_overrides=None if overrides is None else str(overrides),
        **kwargs,
    ).build(_PromptTok())


def _assert_same_example(a, b):
    import numpy as np

    assert set(a) == set(b)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


OLD_CAPTIONS = ["An old caption of a dog.", "An old caption of a cat.", "An old one of a bird."]
NEW_CAPTIONS = ["A photograph of a brown dog on grass.", "A drawing of a cat.", "A chart of birds."]


def _expected_override_example(ds, index: int, caption: str, epoch: int = 0, *, row_index=None):
    from PIL import Image

    from olmo_core.data.multimodal.message_sequence import encode_sft_example
    from olmo_core.data.multimodal.sft_common import truncate_for_format

    k = index if row_index is None else row_index
    row = ds._data[k]
    cfg = ds.config
    seq = encode_sft_example(
        ds.tokenizer,
        Image.open(io.BytesIO(row["image"])).convert("RGB"),
        [(f"{ds.style}:", caption)],
        max_crops=cfg.max_crops,
        loss_token_weighting=cfg.loss_token_weighting,
        message_weight=cfg.message_weight,
        token_ids=cfg.token_ids,
        message_format=cfg.message_format,
        shuffle_rng=ds.epoch_rng(index, epoch),
    )
    return truncate_for_format(seq, cfg.max_sequence_length, cfg.token_ids, cfg.message_format)


def test_caption_overrides_replace_the_prepared_captions(tmp_path, monkeypatch):
    """With the option, each row uses the override caption behind the bare style tag (dropping
    the stale prepared question)."""
    import pickle

    old = _prepare_captions(tmp_path / "old", monkeypatch, OLD_CAPTIONS)
    store = tmp_path / "captions.arrow"
    written = nv.write_caption_overrides(
        str(store),
        "nemotron_openimages_1",
        [(f"row{k}", caption) for k, caption in enumerate(NEW_CAPTIONS)],
        batch_rows=2,  # two record batches
    )
    assert written == {"rows": 3, "captions": 3}
    overridden = _captions_dataset(old, store)
    plain = _captions_dataset(old)
    assert len(overridden) == 3
    for k in range(3):
        expected = _expected_override_example(overridden, k, NEW_CAPTIONS[k])
        overridden.tokenizer.prompts.clear()
        got = overridden[k]
        _assert_same_example(got, expected)
        assert [p for p in overridden.tokenizer.prompts if p] == ["detailed_caption:"]
        assert len(got["input_ids"]) != len(plain[k]["input_ids"])
    # As the mixture loader reads it, and from a data worker's copy.
    _assert_same_example(
        overridden.get(2, 1), _expected_override_example(overridden, 2, NEW_CAPTIONS[2], epoch=1)
    )
    clone = pickle.loads(pickle.dumps(overridden))
    assert clone._captions._reader is None
    _assert_same_example(clone[1], _expected_override_example(overridden, 1, NEW_CAPTIONS[1]))


def test_without_caption_overrides_examples_are_the_prepared_rows(tmp_path, monkeypatch):
    """The option unset: each example is the prepared row's own turns, built as before."""
    from PIL import Image

    from olmo_core.data.multimodal.message_sequence import encode_sft_example
    from olmo_core.data.multimodal.sft_common import truncate_for_format

    root = _prepare_captions(tmp_path / "old", monkeypatch, OLD_CAPTIONS)
    ds = _captions_dataset(root)
    assert ds.config.caption_overrides is None and ds._captions is None
    cfg = ds.config
    for k in range(3):
        row = ds._data[k]
        assert row["responses"] == [OLD_CAPTIONS[k]]
        seq = encode_sft_example(
            ds.tokenizer,
            Image.open(io.BytesIO(row["image"])).convert("RGB"),
            [(f"detailed_caption: {row['prompts'][0]}", row["responses"][0])],
            max_crops=cfg.max_crops,
            loss_token_weighting=cfg.loss_token_weighting,
            message_weight=cfg.message_weight,
            token_ids=cfg.token_ids,
            message_format=cfg.message_format,
            shuffle_rng=ds.epoch_rng(k),
        )
        expected = truncate_for_format(
            seq, cfg.max_sequence_length, cfg.token_ids, cfg.message_format
        )
        _assert_same_example(ds[k], expected)


@pytest.mark.parametrize("missing", [None, "", "  \n"])
def test_caption_overrides_skip_rows_without_a_caption(tmp_path, monkeypatch, missing):
    """A row the file has no caption for is never trained on its prepared caption: the next
    usable row is built in its place, as for any unusable row."""
    old = _prepare_captions(tmp_path / "old", monkeypatch, OLD_CAPTIONS)
    store = tmp_path / "captions.arrow"
    captions = [NEW_CAPTIONS[0], missing, NEW_CAPTIONS[2]]
    written = nv.write_caption_overrides(
        str(store), "nemotron_openimages_1", [(f"row{k}", c) for k, c in enumerate(captions)]
    )
    assert written == {"rows": 3, "captions": 2}
    overridden = _captions_dataset(old, store)
    assert len(overridden) == 3
    _assert_same_example(overridden[0], _expected_override_example(overridden, 0, NEW_CAPTIONS[0]))
    with pytest.raises(ValueError, match="no caption for row 1"):
        overridden._build(1)
    # Row 1 is built as row 2 (using row 2's image, override caption, and RNG stream).
    row2 = _expected_override_example(overridden, 2, NEW_CAPTIONS[2])
    _assert_same_example(overridden[1], row2)
    _assert_same_example(overridden.get(1, 0), row2)


def test_caption_overrides_follow_keep_rows(tmp_path, monkeypatch):
    """The captions are looked up by prepared row, also when a keep-rows file reorders them."""
    old = _prepare_captions(tmp_path / "old", monkeypatch, OLD_CAPTIONS)
    store = tmp_path / "captions.arrow"
    nv.write_caption_overrides(
        str(store), "nemotron_openimages_1", [(f"row{k}", c) for k, c in enumerate(NEW_CAPTIONS)]
    )
    keep = tmp_path / "keep.json"
    keep.write_text(json.dumps({"prepared_rows": 3, "rows": [2, 0]}))
    overridden = _captions_dataset(old, store, keep_rows_path=str(keep))
    assert len(overridden) == 2
    for pos, row_idx in enumerate((2, 0)):
        _assert_same_example(
            overridden[pos],
            _expected_override_example(overridden, pos, NEW_CAPTIONS[row_idx], row_index=row_idx),
        )


@pytest.mark.parametrize(
    "case, message",
    [
        ("missing", "does not exist"),
        ("not_a_store", "not a caption overrides file"),
        ("other_subset", "not of 'nemotron_openimages_1'"),
        ("fewer_rows", "was made for 2 rows"),
        ("other_order", "row IDs do not match"),
    ],
)
def test_caption_overrides_made_for_another_preparation_are_refused(
    tmp_path, monkeypatch, case, message
):
    import pyarrow as pa

    root = _prepare_captions(tmp_path / "old", monkeypatch, OLD_CAPTIONS)
    store = tmp_path / "captions.arrow"
    rows = [(f"row{k}", caption) for k, caption in enumerate(NEW_CAPTIONS)]
    if case == "not_a_store":
        table = pa.table({"id": ["row0"], "text": ["x"]})
        with pa.OSFile(str(store), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)
    elif case == "other_subset":
        nv.write_caption_overrides(str(store), "nemotron_openimages_2", rows)
    elif case == "fewer_rows":
        nv.write_caption_overrides(str(store), "nemotron_openimages_1", rows[:2])
    elif case == "other_order":
        nv.write_caption_overrides(str(store), "nemotron_openimages_1", rows[::-1])
    with pytest.raises(OLMoConfigurationError, match=message):
        _captions_dataset(root, store)


def _write_legacy_caption_overrides(path, subset: str, rows, *, batch_rows: int = 2) -> None:
    """Write a pre-digest caption overrides Arrow IPC file (no batch custom_metadata)."""
    import pyarrow as pa

    schema = pa.schema(
        [("id", pa.string()), ("caption", pa.string())],
        metadata={"subset": subset, "batch_rows": str(batch_rows)},
    )
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, schema) as writer:
        for start in range(0, len(rows), batch_rows):
            chunk = rows[start : start + batch_rows]
            writer.write_batch(
                pa.record_batch(
                    [[str(r[0]) for r in chunk], [r[1] for r in chunk]],
                    schema=schema,
                )
            )


@pytest.mark.parametrize(
    "mode",
    ["indexed_with_digest", "legacy_batch_index", "legacy_overrides", "unindexed_hf_dataset"],
)
@pytest.mark.parametrize("batch_rows", [2, 5])
def test_caption_overrides_validate_every_interior_row_id(tmp_path, monkeypatch, mode, batch_rows):
    """Interior row-ID mismatches (even when rows 0, N//2, and N-1 match) are rejected at init."""
    captions = [f"Caption {k}." for k in range(5)]
    root = _prepare_captions(tmp_path / "prep", monkeypatch, captions)
    prepared_dir = root / "nemotron_openimages_1"
    if mode == "legacy_batch_index":
        bidx = json.loads((prepared_dir / nv.BATCH_INDEX).read_text())
        bidx.pop("id_sha256", None)
        (prepared_dir / nv.BATCH_INDEX).write_text(json.dumps(bidx))
    elif mode == "unindexed_hf_dataset":
        (prepared_dir / nv.BATCH_INDEX).unlink()

    good_rows = [(f"row{k}", f"New {k}.") for k in range(5)]
    # Rows 0, 2 (5 // 2), and 4 (5 - 1) still match; only interior rows 1 and 3 are swapped.
    bad_rows = [good_rows[0], good_rows[3], good_rows[2], good_rows[1], good_rows[4]]

    good_store = tmp_path / "good.arrow"
    bad_store = tmp_path / "bad.arrow"
    if mode == "legacy_overrides":
        _write_legacy_caption_overrides(
            good_store, "nemotron_openimages_1", good_rows, batch_rows=batch_rows
        )
        _write_legacy_caption_overrides(
            bad_store, "nemotron_openimages_1", bad_rows, batch_rows=batch_rows
        )
    else:
        nv.write_caption_overrides(
            str(good_store), "nemotron_openimages_1", good_rows, batch_rows=batch_rows
        )
        nv.write_caption_overrides(
            str(bad_store), "nemotron_openimages_1", bad_rows, batch_rows=batch_rows
        )

    ds = _captions_dataset(root, good_store)
    assert len(ds) == 5
    if mode == "indexed_with_digest":
        # O(1) validation using stored digests opens zero prepared Arrow shards at init.
        assert ds._data._buffers == {}

    with pytest.raises(OLMoConfigurationError, match="row IDs do not match"):
        _captions_dataset(root, bad_store)


def test_caption_overrides_runtime_id_mismatch_is_not_skipped(tmp_path, monkeypatch):
    """A runtime override ID mismatch raises OLMoConfigurationError instead of silently skipping."""
    root = _prepare_captions(tmp_path / "old", monkeypatch, OLD_CAPTIONS)
    good_store = tmp_path / "good.arrow"
    bad_store = tmp_path / "bad.arrow"
    nv.write_caption_overrides(
        str(good_store),
        "nemotron_openimages_1",
        [(f"row{k}", c) for k, c in enumerate(NEW_CAPTIONS)],
    )
    nv.write_caption_overrides(
        str(bad_store),
        "nemotron_openimages_1",
        [("row0", NEW_CAPTIONS[0]), ("wrong_id", NEW_CAPTIONS[1]), ("row2", NEW_CAPTIONS[2])],
    )
    ds = _captions_dataset(root, good_store)
    # Swap the backing overrides post-init to simulate stale/forged metadata.
    ds._captions = nv._CaptionOverrides(str(bad_store), "nemotron_openimages_1", len(ds._data))
    with pytest.raises(OLMoConfigurationError, match="caption overrides row 1 is 'wrong_id'"):
        _ = ds[1]
    assert getattr(ds, "_row_skip_count", 0) == 0


def test_caption_overrides_are_for_caption_subsets(tmp_path, monkeypatch):
    rows = [_row("row0", "1.png", [("Q?", "<think>t</think>A")])]
    root, _ = _prepare(tmp_path, monkeypatch, rows, {"1.png": _png()})
    store = tmp_path / "captions.arrow"
    nv.write_caption_overrides(str(store), "nemotron_ecd", [("row0", "A caption.")])
    with pytest.raises(OLMoConfigurationError, match="not a caption subset"):
        _captions_dataset(root, store, name="nemotron_ecd")
    with pytest.raises(OLMoConfigurationError, match="unknown Nemotron subset"):
        nv.write_caption_overrides(str(store), "no_such_subset", [("row0", "A caption.")])


def test_strip_think_tags_defaults_on_for_reasoning(tmp_path, monkeypatch):
    from ._helpers import FakeTokenizer

    assert (
        nv.strip_think_tags("<think>\nStep 1.\n</think>\n\\boxed{42}") == "Step 1.\n\n\\boxed{42}"
    )
    assert nv.strip_think_tags("Plain caption text.") == "Plain caption text."

    rows = [_row("a", "1.png", [("How many?", "<think>Count 1, 2.</think>2")])]
    root, _ = _prepare(tmp_path, monkeypatch, rows, {"1.png": _png()})

    tok_default = FakeTokenizer()
    ds_default = NemotronImageDatasetConfig(
        subset="nemotron_ecd", dataset_path=str(root), max_crops=1
    ).build(tok_default)
    assert ds_default.config.strip_think_tags is True
    _ = ds_default[0]
    joined_default = "".join(tok_default.encoded)
    assert "<think>" not in joined_default and "</think>" not in joined_default
    assert "Count 1, 2.\n\n2" in joined_default

    tok_keep = FakeTokenizer()
    ds_keep = NemotronImageDatasetConfig(
        subset="nemotron_ecd", dataset_path=str(root), max_crops=1, strip_think_tags=False
    ).build(tok_keep)
    _ = ds_keep[0]
    assert "<think>" in "".join(tok_keep.encoded)


def test_style_override_and_high_res_validation(tmp_path, monkeypatch):
    root = _prepare_captions(tmp_path / "old", monkeypatch, OLD_CAPTIONS)
    store = tmp_path / "ln.arrow"
    nv.write_caption_overrides(
        str(store),
        "nemotron_openimages_1",
        [(f"row{k}", c) for k, c in enumerate(NEW_CAPTIONS)],
    )
    tok = _PromptTok()
    ds = NemotronImageDatasetConfig(
        subset="nemotron_openimages_1",
        dataset_path=str(root),
        caption_overrides=str(store),
        style="localized_narrative",
        max_crops=1,
        p_high_res=0.5,
        high_res_max_crops=4,
    ).build(tok)
    assert ds.style == "localized_narrative"
    assert ds[0]["loss_masks"].sum() > 0
    assert "localized_narrative:" in tok.prompts

    for bad in (
        dict(style=""),
        dict(style="  "),
        dict(p_high_res=-0.1),
        dict(p_high_res=1.5),
        dict(high_res_max_crops=0),
    ):
        with pytest.raises(OLMoConfigurationError):
            NemotronImageDatasetConfig(subset="nemotron_openimages_1", **bad).validate()


def test_drop_user_meta_reasoning_filters_both_hf_and_indexed_arrow(tmp_path):
    from datasets import Dataset

    assert nv.has_user_meta_reasoning(["<think>\nThe user wants to count the squares.\n</think>\n4"])
    assert not nv.has_user_meta_reasoning(["<think>\nThere are four red squares.\n</think>\n4"])

    rows = [
        {
            "id": "long0",
            "image": _png(),
            "prompts": ["How many dots?"],
            "responses": ["<think>\nThe user is asking to count dots.\n</think>\n3"],
        },
        {
            "id": "short1",
            "image": _png(),
            "prompts": ["How many dots?"],
            "responses": ["<think>\nCounting left to right gives three.\n</think>\n3"],
        },
        {
            "id": "short2",
            "image": _png(),
            "prompts": ["Which shape matches?"],
            "responses": ["<think>\nOption B matches the rotation.\n</think>\nB"],
        },
    ]
    sub_dir = tmp_path / "nemotron_babyvision"
    Dataset.from_list(rows).save_to_disk(str(sub_dir))

    # HF Dataset path (no batch_index.json)
    ds_hf = NemotronImageDatasetConfig(
        subset="nemotron_babyvision",
        dataset_path=str(tmp_path),
        drop_user_meta_reasoning=True,
        max_crops=1,
    ).build(_PromptTok())
    assert len(ds_hf) == 2
    assert [ds_hf._data[int(k)]["id"] for k in ds_hf._keep] == ["short1", "short2"]

    # IndexedArrow path (with batch_index.json) + keep_rows_path intersection
    assert nv.write_batch_index(str(sub_dir)) == 3
    keep_path = tmp_path / "keep.json"
    keep_path.write_text(json.dumps({"prepared_rows": 3, "rows": [0, 1]}))
    ds_idx = NemotronImageDatasetConfig(
        subset="nemotron_babyvision",
        dataset_path=str(tmp_path),
        keep_rows_path=str(keep_path),
        drop_user_meta_reasoning=True,
        max_crops=1,
    ).build(_PromptTok())
    assert len(ds_idx) == 1
    assert [ds_idx._data[int(k)]["id"] for k in ds_idx._keep] == ["short1"]
    assert ds_idx[0]["loss_masks"].sum() > 0
