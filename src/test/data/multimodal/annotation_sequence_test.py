"""``annotation_sampling="sequence"``: every annotation of a drawn image after one copy of the
image, in one document, each annotation closed by an EOS token."""

import numpy as np
import pytest
from PIL import Image

from olmo_core.data.multimodal import message_sequence
from olmo_core.data.multimodal.packing import pack_examples
from olmo_core.data.multimodal.qwen3_layout import (
    followup_turn_context_ids,
    user_header_ids,
    user_turn_ids,
)

from ._helpers import FakeTokenizer
from .annotation_documents_test import _TOKEN_KEYS, _TURNS, _documents, _encode
from .stage1_document_mode_test import DOLMA2_IDS, _points_v2, _text_rich, _Tok

_EOS = _Tok().eos_token_id


def _image_tokens(example):
    return int(np.isin(example["input_ids"], list(DOLMA2_IDS.image_token_ids)).sum())


def test_sequence_holds_one_image_then_every_document_body_in_order():
    seq = _encode(_TURNS, branches_as_sequence=True)
    docs = _encode(_TURNS, branches_as_documents=True)
    selections = _documents(docs)
    assert "document_ids" not in seq and "subsegment_ids" not in seq
    # The same shuffled order; the first document is prefix + its body.
    first = docs["input_ids"][selections[0]]
    image_and_boundary = int(np.flatnonzero(first == DOLMA2_IDS.im_end_id)[-1]) + 1
    expected = [first]
    for sel in selections[1:]:
        expected += [np.array([_EOS]), docs["input_ids"][sel][image_and_boundary:]]
    np.testing.assert_array_equal(seq["input_ids"], np.concatenate(expected))
    # One image block, pooled once.
    assert _image_tokens(seq) == _image_tokens(_encode(_TURNS[:1]))
    np.testing.assert_array_equal(seq["images"], docs["images"])
    np.testing.assert_array_equal(
        seq["pooled_patches_idx"], docs["pooled_patches_idx"][: len(seq["pooled_patches_idx"])]
    )
    assert len(seq["pooled_patches_idx"]) * len(_TURNS) == len(docs["pooled_patches_idx"])
    np.testing.assert_array_equal(seq["position_ids"], np.arange(len(seq["input_ids"])))


def test_sequence_keeps_every_documents_loss():
    seq = _encode(_TURNS, branches_as_sequence=True)
    docs = _encode(_TURNS, branches_as_documents=True)
    assert seq["loss_masks"].sum() == pytest.approx(docs["loss_masks"].sum())
    np.testing.assert_array_equal(
        np.sort(seq["labels"][seq["loss_masks"] > 0]),
        np.sort(docs["labels"][docs["loss_masks"] > 0]),
    )
    # Every inserted EOS is an input token whose prediction carries loss, and the context after
    # it carries none.
    eos_inputs = np.flatnonzero(seq["input_ids"] == _EOS)[1:]  # [0] is the document boundary
    assert len(eos_inputs) == len(_TURNS) - 1
    for i in eos_inputs:
        assert seq["labels"][i - 1] == _EOS and seq["loss_masks"][i - 1] > 0
        assert seq["loss_masks"][i] == 0
    assert seq["labels"][-1] == _EOS and seq["loss_masks"][-1] > 0


def test_sequence_scales_with_message_weight_like_documents():
    seq = _encode(_TURNS, branches_as_sequence=True, message_weight=0.5)
    docs = _encode(_TURNS, branches_as_documents=True, message_weight=0.5)
    assert seq["loss_masks"].sum() == pytest.approx(docs["loss_masks"].sum())


def test_sequence_token_budget_drops_whole_trailing_annotations():
    full = _encode(_TURNS, branches_as_sequence=True)
    eos_inputs = np.flatnonzero(full["input_ids"] == _EOS)[1:]
    # Exact serialized length of all annotations fits all of them; exact length of the first two
    # keeps both, and one token less drops the second.
    exact_full = _encode(
        _TURNS, branches_as_sequence=True, document_token_budget=len(full["input_ids"])
    )
    np.testing.assert_array_equal(exact_full["input_ids"], full["input_ids"])
    trimmed = _encode(_TURNS, branches_as_sequence=True, document_token_budget=int(eos_inputs[1]))
    np.testing.assert_array_equal(trimmed["input_ids"], full["input_ids"][: eos_inputs[1]])
    one_short = _encode(
        _TURNS, branches_as_sequence=True, document_token_budget=int(eos_inputs[1]) - 1
    )
    np.testing.assert_array_equal(one_short["input_ids"], full["input_ids"][: eos_inputs[0]])
    first = _encode(_TURNS, branches_as_sequence=True, document_token_budget=1)
    np.testing.assert_array_equal(first["input_ids"], full["input_ids"][: eos_inputs[0]])


def test_one_annotation_stays_a_plain_example():
    plain = _encode(_TURNS[:1])
    seq = _encode(_TURNS[:1], branches_as_sequence=True)
    assert set(seq) == set(plain)
    for key, value in plain.items():
        np.testing.assert_array_equal(seq[key], value)


def test_sequence_refuses_branch_scaled_weighting_and_documents():
    with pytest.raises(ValueError, match="loss_token_weighting='none'"):
        _encode(_TURNS, branches_as_sequence=True, loss_token_weighting="root_subsegments")
    with pytest.raises(ValueError, match="exclusive"):
        _encode(_TURNS, branches_as_sequence=True, branches_as_documents=True)


@pytest.mark.parametrize("build, n_annotations", [(_text_rich, 3), (_points_v2, 4)])
def test_sources_build_one_sequence_per_image(tmp_path, build, n_annotations):
    kwargs = dict(
        token_ids=DOLMA2_IDS,
        message_format="document",
        loss_token_weighting="none",
        max_sequence_length=65536,
    )
    seq_ds = build(tmp_path, annotation_sampling="sequence", **kwargs)
    doc_ds = build(tmp_path, annotation_sampling="documents", **kwargs)
    for index in range(len(seq_ds)):
        seq, docs = seq_ds.get(index, 0), doc_ds.get(index, 0)
        assert "document_ids" not in seq
        assert len(_documents(docs)) == n_annotations
        assert (np.flatnonzero(seq["input_ids"] == _EOS)[1:]).size == n_annotations - 1
        assert seq["loss_masks"].sum() == pytest.approx(docs["loss_masks"].sum())
        assert len(seq["images"]) == len(docs["images"])
        assert _image_tokens(seq) * n_annotations == _image_tokens(docs)
        for key in _TOKEN_KEYS:
            assert len(seq[key]) == len(seq["input_ids"])


def test_packed_sequences_are_isolated_by_example():
    seq = _encode(_TURNS, branches_as_sequence=True)
    plain = _encode(_TURNS[:1])
    packed = pack_examples([plain, seq, plain])
    assert "document_ids" not in packed
    n = len(plain["input_ids"])
    np.testing.assert_array_equal(
        packed["example_ids"],
        np.concatenate([np.zeros(n), np.ones(len(seq["input_ids"])), np.full(n, 2)]),
    )


def test_chunked_sequence_layout_resets_documents_and_shares_crops():
    turns = [(f"Q{i}: what is item {i}?", f"Answer number {i} here.") for i in range(7)]
    docs = _encode(turns, branches_as_documents=True)
    seq = _encode(turns, branches_as_sequence=True)
    chunk1 = _encode(turns, branches_as_sequence=True, max_branches_per_doc=1)
    chunk10 = _encode(turns, branches_as_sequence=True, max_branches_per_doc=10)
    chunk3 = _encode(turns, branches_as_sequence=True, max_branches_per_doc=3)

    for key in (*_TOKEN_KEYS, "document_ids", "pooled_patches_idx"):
        np.testing.assert_array_equal(chunk1[key], docs[key])
    assert "document_ids" not in chunk10
    for key in (*_TOKEN_KEYS, "pooled_patches_idx"):
        np.testing.assert_array_equal(chunk10[key], seq[key])

    # 7 turns with max_branches_per_doc=3 -> 3 documents ([3, 3, 1]) sharing one copy of the crops.
    assert np.unique(chunk3["document_ids"]).tolist() == [0, 1, 2]
    np.testing.assert_array_equal(chunk3["images"], seq["images"])
    assert chunk3["pooled_patches_idx"].shape[0] == 3 * seq["pooled_patches_idx"].shape[0]
    assert int(np.count_nonzero(chunk3["input_ids"] == DOLMA2_IDS.im_patch_id)) == (
        chunk3["pooled_patches_idx"].shape[0]
    )
    assert chunk3["loss_masks"].sum() == pytest.approx(docs["loss_masks"].sum())
    assert chunk3["loss_masks"].sum() == pytest.approx(seq["loss_masks"].sum())
    assert len(seq["input_ids"]) < len(chunk3["input_ids"]) < len(docs["input_ids"])
    for sel in _documents(chunk3):
        np.testing.assert_array_equal(chunk3["position_ids"][sel], np.arange(int(sel.sum())))

    # Exact budget of doc 0 stops cleanly at chunk boundary without dropping branch 3 of doc 0.
    doc0_len = int(np.count_nonzero(chunk3["document_ids"] == 0))
    budgeted = _encode(
        turns,
        branches_as_sequence=True,
        max_branches_per_doc=3,
        document_token_budget=doc0_len,
    )
    assert len(budgeted["input_ids"]) == doc0_len and "document_ids" not in budgeted
    assert budgeted["pooled_patches_idx"].shape[0] == seq["pooled_patches_idx"].shape[0]

    with pytest.raises(ValueError, match="max_branches_per_doc"):
        _encode(turns, branches_as_sequence=True, max_branches_per_doc=0)
    with pytest.raises(ValueError, match="max_branches_per_doc"):
        _encode(turns, branches_as_documents=True, max_branches_per_doc=3)


def test_qwen3_sequence_starts_later_branches_with_user_header():
    tok = FakeTokenizer()
    img = Image.new("RGB", (64, 48), color=(200, 30, 30))

    def _encode_qwen(turns, **kwargs):
        return message_sequence.encode_sft_example(
            tok,
            img,
            turns,
            max_crops=1,
            token_ids=DOLMA2_IDS,
            message_format="qwen3",
            loss_token_weighting="none",
            shuffle_rng=np.random.RandomState(7),
            **kwargs,
        )

    seq = _encode_qwen(_TURNS, branches_as_sequence=True)
    docs = _encode_qwen(_TURNS, branches_as_documents=True)
    selections = _documents(docs)
    header = np.asarray(user_header_ids(tok), dtype=np.int64)

    first = docs["input_ids"][selections[0]]
    image_end = int(np.flatnonzero(first == DOLMA2_IDS.im_end_id)[-1]) + 1
    expected = [first]
    for sel in selections[1:]:
        body = docs["input_ids"][sel][image_end:]
        expected += [np.array([tok.eos_token_id], dtype=np.int64), header, body]
    np.testing.assert_array_equal(seq["input_ids"], np.concatenate(expected))

    # Loss parity with separate documents: every branch keeps answer + EOS loss, while the
    # inserted user header stays non-loss context.
    assert seq["loss_masks"].sum() == pytest.approx(docs["loss_masks"].sum())
    np.testing.assert_array_equal(
        np.sort(seq["labels"][seq["loss_masks"] > 0]),
        np.sort(docs["labels"][docs["loss_masks"] > 0]),
    )
    eos_inputs = np.flatnonzero(seq["input_ids"] == tok.eos_token_id)
    assert len(eos_inputs) == len(_TURNS) - 1
    for pos in eos_inputs:
        assert seq["labels"][pos - 1] == tok.eos_token_id and seq["loss_masks"][pos - 1] > 0
        assert (seq["loss_masks"][pos : pos + 1 + len(header)] == 0).all()

    # Budget accounts for the inserted user header on later branches with exact serialized length.
    exact_full = _encode_qwen(
        _TURNS, branches_as_sequence=True, document_token_budget=len(seq["input_ids"])
    )
    np.testing.assert_array_equal(exact_full["input_ids"], seq["input_ids"])
    trimmed = _encode_qwen(
        _TURNS, branches_as_sequence=True, document_token_budget=int(eos_inputs[1])
    )
    np.testing.assert_array_equal(trimmed["input_ids"], seq["input_ids"][: eos_inputs[1]])
    one_short = _encode_qwen(
        _TURNS, branches_as_sequence=True, document_token_budget=int(eos_inputs[1]) - 1
    )
    np.testing.assert_array_equal(one_short["input_ids"], seq["input_ids"][: eos_inputs[0]])

    # Chunked max_branches_per_doc=2 starts each document's first branch suffix-only (after its
    # own prefix) and opens only subsequent branches inside that document with a new user header.
    chunk2 = _encode_qwen(_TURNS, branches_as_sequence=True, max_branches_per_doc=2)
    chunk_sels = _documents(chunk2)
    assert len(chunk_sels) == 2
    np.testing.assert_array_equal(
        chunk2["input_ids"][chunk_sels[0]], seq["input_ids"][: eos_inputs[1]]
    )
    np.testing.assert_array_equal(
        chunk2["input_ids"][chunk_sels[1]], docs["input_ids"][selections[2]]
    )
    assert chunk2["loss_masks"].sum() == pytest.approx(docs["loss_masks"].sum())


def test_qwen3_sequence_matches_molmo2_chat_template():
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("allenai/Molmo2-4B", trust_remote_code=True)
    img = Image.new("RGB", (64, 48), color=(30, 120, 200))
    # Include a multi-turn branch alongside single-turn branches.
    turns = [
        [("What color is this?", "Blue."), ("Are you sure?", "Yes.")],
        [("Point to the center.", "center 50 50")],
        [("Count the objects.", "Zero.")],
    ]

    def _encode_qwen(**kwargs):
        return message_sequence.encode_sft_example(
            tok,
            img,
            turns,
            max_crops=1,
            message_format="qwen3",
            loss_token_weighting="none",
            shuffle_rng=np.random.RandomState(5),
            **kwargs,
        )

    seq = _encode_qwen(branches_as_sequence=True)
    docs = _encode_qwen(branches_as_documents=True)
    assert seq["loss_masks"].sum() == pytest.approx(docs["loss_masks"].sum())
    np.testing.assert_array_equal(
        np.sort(seq["labels"][seq["loss_masks"] > 0]),
        np.sort(docs["labels"][docs["loss_masks"] > 0]),
    )

    # Reconstruct exact expected token IDs using followup_turn_context_ids for branches 2+.
    order = np.arange(len(turns))
    np.random.RandomState(5).shuffle(order)
    ordered = [turns[i] for i in order]
    selections = _documents(docs)
    first_doc = docs["input_ids"][selections[0]]
    expected = [first_doc]
    for branch in ordered[1:]:
        for q, a in branch:
            expected.append(np.asarray(followup_turn_context_ids(tok, q), dtype=np.int64))
            expected.append(np.asarray(tok.encode(a, add_special_tokens=False), dtype=np.int64))
    np.testing.assert_array_equal(seq["input_ids"], np.concatenate(expected))

    # Every later branch's first question appears inside a complete user turn after <|im_end|>\n.
    decoded = tok.decode(seq["input_ids"].tolist())
    for branch in ordered[1:]:
        q0 = branch[0][0]
        assert f"<|im_end|>\n{tok.decode(user_turn_ids(tok, q0))}" in decoded

    # Chunked max_branches_per_doc=2 produces 2 valid documents with exact loss parity.
    chunk2 = _encode_qwen(branches_as_sequence=True, max_branches_per_doc=2)
    chunk_sels = _documents(chunk2)
    assert len(chunk_sels) == 2
    np.testing.assert_array_equal(
        chunk2["input_ids"][chunk_sels[1]], docs["input_ids"][selections[2]]
    )
    assert chunk2["loss_masks"].sum() == pytest.approx(docs["loss_masks"].sum())


@pytest.mark.parametrize("sampling", ["sequence", "documents"])
def test_sequence_and_documents_reject_incompatible_weighting_at_config_time(sampling):
    from olmo_core.data.multimodal.academic.registry import STAGE2_EVAL_TRAIN_SETS
    from olmo_core.data.multimodal.academic_dataset import (
        ACADEMIC_DATASET_NAMES,
        Stage1AcademicDatasetConfig,
    )
    from olmo_core.data.multimodal.gui_syn import GuiSynDatasetConfig
    from olmo_core.data.multimodal.pixmo_points import (
        CoSynPointDatasetConfig,
        PixMoPointsDatasetConfig,
    )
    from olmo_core.data.multimodal.pixmo_points_v2 import (
        PixMoCountV2DatasetConfig,
        PixMoPointsV2DatasetConfig,
    )
    from olmo_core.data.multimodal.text_rich_caption import TextRichCaptionDatasetConfig

    tok = _Tok()
    # PixMoPoints and CoSynPoint default to loss_token_weighting="root_subsegments":
    # building with "sequence" or "documents" must fail immediately before reading data.
    for cfg in (
        PixMoPointsDatasetConfig(annotation_sampling=sampling),
        CoSynPointDatasetConfig(annotation_sampling=sampling),
    ):
        with pytest.raises(ValueError, match="requires loss_token_weighting='none'"):
            cfg.build(tok)

    academic_name = next(n for n in ACADEMIC_DATASET_NAMES if n not in STAGE2_EVAL_TRAIN_SETS)
    with pytest.raises(ValueError, match="requires loss_token_weighting='none'"):
        Stage1AcademicDatasetConfig(
            name=academic_name,
            annotation_sampling=sampling,
            loss_token_weighting="root_subsegments",
        ).build(tok)

    for cfg in (
        PixMoPointsV2DatasetConfig(
            annotation_sampling=sampling, loss_token_weighting="root_subsegments"
        ),
        PixMoCountV2DatasetConfig(
            annotation_sampling=sampling, loss_token_weighting="root_subsegments"
        ),
        GuiSynDatasetConfig(
            annotation_sampling=sampling, loss_token_weighting="root_subsegments_root_tokens"
        ),
        TextRichCaptionDatasetConfig(
            annotation_sampling=sampling, loss_token_weighting="root_subsegments"
        ),
    ):
        with pytest.raises(ValueError, match="requires loss_token_weighting='none'"):
            cfg.validate()
