import numpy as np
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from olmo_core.data.collator import DataCollator, PaddingDirection
from olmo_core.data.utils import get_cumulative_document_lengths, get_document_lengths


@pytest.mark.parametrize(
    "pad_direction",
    [
        pytest.param(PaddingDirection.right, id="pad-right"),
        pytest.param(PaddingDirection.left, id="pad-left"),
    ],
)
def test_collate_with_input_ids_tensor(pad_direction):
    collator = DataCollator(pad_direction=pad_direction, pad_token_id=100)

    inputs = [torch.tensor([0, 1, 2, 3]), torch.tensor([4, 5, 6])]
    batch = collator(inputs)
    assert batch["input_ids"].shape == (2, 4)
    if pad_direction == "right":
        assert batch["input_ids"][1][-1] == 100
    else:
        assert batch["input_ids"][1][0] == 100


@pytest.mark.parametrize(
    "pad_direction",
    [
        pytest.param(PaddingDirection.right, id="pad-right"),
        pytest.param(PaddingDirection.left, id="pad-left"),
    ],
)
def test_collate_with_batch_dict(pad_direction):
    collator = DataCollator(pad_direction=pad_direction, pad_token_id=100)

    inputs = [
        {"input_ids": torch.tensor([0, 1, 2, 3]), "attention_mask": torch.tensor([1, 1, 1, 1])},
        {"input_ids": torch.tensor([4, 5, 6]), "attention_mask": torch.tensor([1, 1, 1])},
    ]
    batch = collator(inputs)  # type: ignore
    assert batch["input_ids"].shape == (2, 4)
    assert batch["attention_mask"] is not None
    assert batch["attention_mask"].shape == (2, 4)
    if pad_direction == "right":
        assert batch["input_ids"][1][-1] == 100
        assert batch["attention_mask"][1][-1] == 0
    else:
        assert batch["input_ids"][1][0] == 100
        assert batch["attention_mask"][1][0] == 0


@pytest.mark.parametrize(
    "pad_direction",
    [
        pytest.param(PaddingDirection.right, id="pad-right"),
        pytest.param(PaddingDirection.left, id="pad-left"),
    ],
)
def test_collate_with_attention_bias(pad_direction):
    collator = DataCollator(pad_direction=pad_direction, pad_token_id=100)

    inputs = [
        {
            "input_ids": torch.tensor([0, 1, 2, 3]),
            "attention_mask": torch.tensor([1, 1, 1, 1]),
            "attention_bias": ~torch.triu(torch.ones(4, 4, dtype=torch.bool)),
        },
        {
            "input_ids": torch.tensor([4, 5, 6]),
            "attention_mask": torch.tensor([1, 1, 1]),
            "attention_bias": ~torch.triu(torch.ones(3, 3, dtype=torch.bool)),
        },
    ]
    batch = collator(inputs)  # type: ignore
    assert batch["attention_bias"] is not None
    assert batch["attention_bias"].shape == (2, 1, 4, 4)
    if pad_direction == "right":
        assert (
            batch["attention_bias"][1][0]
            == torch.tensor(
                [
                    [False, False, False, False],
                    [True, False, False, False],
                    [True, True, False, False],
                    [False, False, False, False],
                ]
            )
        ).all()
    else:
        assert (
            batch["attention_bias"][1][0]
            == torch.tensor(
                [
                    [False, False, False, False],
                    [False, False, False, False],
                    [False, True, False, False],
                    [False, True, True, False],
                ]
            )
        ).all()


@pytest.mark.parametrize(
    "pad_direction",
    [
        pytest.param(PaddingDirection.right, id="pad-right"),
        pytest.param(PaddingDirection.left, id="pad-left"),
    ],
)
def test_collate_with_label_mask(pad_direction):
    collator = DataCollator(pad_direction=pad_direction, pad_token_id=100)

    inputs = [
        {
            "input_ids": torch.tensor([0, 1, 2, 3]),
            "label_mask": torch.tensor([True, False, True, True]),
        },
        {
            "input_ids": torch.tensor([4, 5, 6]),
            "label_mask": torch.tensor([True, True, False]),
        },
    ]
    batch = collator(inputs)  # type: ignore
    assert batch["label_mask"] is not None
    assert batch["label_mask"].shape == (2, 4)
    if pad_direction == "right":
        assert (
            batch["label_mask"]
            == torch.tensor(
                [[True, False, True, True], [True, True, False, False]],
            )
        ).all()
    else:
        assert (
            batch["label_mask"]
            == torch.tensor(
                [[True, False, True, True], [False, True, True, False]],
            )
        ).all()


def test_collate_vocab_size_valid():
    collator = DataCollator(pad_token_id=0, vocab_size=10)
    inputs = [torch.tensor([0, 1, 2, 9]), torch.tensor([3, 4, 5])]
    batch = collator(inputs)
    assert batch["input_ids"].shape == (2, 4)


def test_collate_vocab_size_equal_raises():
    collator = DataCollator(pad_token_id=0, vocab_size=10)
    inputs = [torch.tensor([0, 1, 10])]
    with pytest.raises(ValueError, match="Token IDs \\[10\\] outside valid range \\[0, 10\\)"):
        collator(inputs)


def test_collate_vocab_size_negative_raises():
    collator = DataCollator(pad_token_id=0, vocab_size=10)
    inputs = [torch.tensor([-1, 0, 1])]
    with pytest.raises(ValueError, match="Token IDs \\[-1\\] outside valid range \\[0, 10\\)"):
        collator(inputs)


def test_collate_vocab_size_none_skips_validation():
    collator = DataCollator(pad_token_id=0)
    # Out-of-range IDs should not raise when vocab_size is None.
    inputs = [torch.tensor([999999, -1, 0])]
    batch = collator(inputs)
    assert batch["input_ids"].shape == (1, 3)


def test_collate_vocab_size_error_includes_positions():
    collator = DataCollator(pad_token_id=0, vocab_size=10)
    inputs = [torch.tensor([0, 50, 1]), torch.tensor([100, 0, 0])]
    with pytest.raises(ValueError, match=r"\(batch_idx, pos\).*\[0, 1\].*\[1, 0\]"):
        collator(inputs)


def test_collate_with_document_lengths():
    collator = DataCollator(pad_token_id=100)
    eos_token_id = 50279

    input_ids = [
        torch.tensor([eos_token_id, 3, 4, 5, 5, eos_token_id, 6, 5, eos_token_id, 3, 5]),
        torch.tensor([3, 4, 5, 5, eos_token_id, 6, 5, eos_token_id, 3, 5, eos_token_id]),
    ]
    inputs = [
        {"input_ids": x, "doc_lens": get_document_lengths(x, eos_token_id)} for x in input_ids
    ]
    batch = collator(inputs)  # type: ignore
    assert "doc_lens" in batch
    assert "max_doc_lens" in batch
    assert batch["doc_lens"].tolist() == [
        [1, 5, 3, 2],
        [5, 3, 3, 0],
    ]
    assert batch["max_doc_lens"] == [5, 5]


@pytest.mark.parametrize(
    "pad_direction",
    [
        pytest.param(PaddingDirection.right, id="pad-right"),
        pytest.param(PaddingDirection.left, id="pad-left"),
    ],
)
def test_collate_with_document_lengths_padding(pad_direction):
    pad_token_id = 100
    eos_token_id = 50279
    collator = DataCollator(
        pad_token_id=pad_token_id,
        pad_direction=pad_direction,
        vocab_size=60000,
    )

    seq0 = torch.tensor([10, 11, eos_token_id, 12, 13], dtype=torch.long)
    seq1 = torch.tensor([20, 21, eos_token_id], dtype=torch.long)
    seq2 = torch.tensor([30, eos_token_id, 31, 32], dtype=torch.long)
    inputs = [
        {"input_ids": seq0, "doc_lens": get_document_lengths(seq0, eos_token_id=eos_token_id)},
        {"input_ids": seq1, "doc_lens": get_document_lengths(seq1, eos_token_id=eos_token_id)},
        {"input_ids": seq2, "doc_lens": get_document_lengths(seq2, eos_token_id=eos_token_id)},
    ]

    batch = collator(inputs)  # type: ignore
    assert batch["input_ids"].shape == (3, 5)
    assert batch["doc_lens"].dtype == inputs[0]["doc_lens"].dtype
    assert batch["doc_lens"].sum(dim=-1).tolist() == [5, 5, 5]
    cu_doc_lens = get_cumulative_document_lengths(batch["doc_lens"])
    assert cu_doc_lens[-1].item() == 3 * 5

    if pad_direction == PaddingDirection.right:
        assert batch["doc_lens"].tolist() == [
            [3, 2, 0],
            [3, 2, 0],
            [2, 2, 1],
        ]
        flat_ids = batch["input_ids"].view(-1)
        assert flat_ids[cu_doc_lens[4] : cu_doc_lens[5]].tolist() == [30, eos_token_id]
        assert flat_ids[cu_doc_lens[5] : cu_doc_lens[6]].tolist() == [31, 32]
        assert flat_ids[cu_doc_lens[6] : cu_doc_lens[7]].tolist() == [pad_token_id]
    else:
        assert batch["doc_lens"].tolist() == [
            [3, 2, 0],
            [2, 3, 0],
            [1, 2, 2],
        ]
        flat_ids = batch["input_ids"].view(-1)
        assert flat_ids[cu_doc_lens[4] : cu_doc_lens[5]].tolist() == [pad_token_id]
        assert flat_ids[cu_doc_lens[5] : cu_doc_lens[6]].tolist() == [30, eos_token_id]
        assert flat_ids[cu_doc_lens[6] : cu_doc_lens[7]].tolist() == [31, 32]
    assert batch["max_doc_lens"] == [3, 3, 2]

    # Padding longer than any real document is merged into one segment and reflected in max_doc_lens.
    short_batch = collator(
        [
            {"input_ids": seq0, "doc_lens": torch.tensor([3, 2], dtype=torch.int32)},
            {
                "input_ids": torch.tensor([40], dtype=torch.long),
                "doc_lens": torch.tensor([1], dtype=torch.int32),
            },
        ]
    )  # type: ignore
    assert short_batch["doc_lens"].shape == (2, 2)
    assert short_batch["doc_lens"].tolist() == (
        [[3, 2], [1, 4]] if pad_direction == PaddingDirection.right else [[3, 2], [4, 1]]
    )
    assert short_batch["max_doc_lens"] == [3, 4]


def test_collate_with_document_lengths_list_and_none():
    eos_token_id = 0
    collator = DataCollator(pad_token_id=eos_token_id, vocab_size=100)

    # Python list doc_lens and explicit None doc_lens default to int64 (matching torch.tensor).
    inputs = [
        {"input_ids": [10, 11, eos_token_id, 12, 13], "doc_lens": [3, 2]},
        {"input_ids": [20, 21], "doc_lens": None},
    ]
    batch = collator(inputs)  # type: ignore
    assert batch["doc_lens"].dtype == torch.int64
    assert batch["doc_lens"].tolist() == [
        [3, 2],
        [2, 3],
    ]
    assert batch["doc_lens"].sum(dim=-1).tolist() == [5, 5]
    assert batch["max_doc_lens"] == [3, 3]


@pytest.mark.parametrize(
    "pad_direction",
    [
        pytest.param(PaddingDirection.right, id="pad-right"),
        pytest.param(PaddingDirection.left, id="pad-left"),
    ],
)
def test_collate_with_document_lengths_mixed_empty_and_dtypes(pad_direction):
    eos_token_id = 0
    collator = DataCollator(pad_token_id=eos_token_id, pad_direction=pad_direction, vocab_size=100)

    # Empty Python list before/after int32 tensors must not promote doc_lens to float32.
    inputs = [
        {"input_ids": [], "doc_lens": []},
        {
            "input_ids": [10, 11, eos_token_id, 12, 13],
            "doc_lens": torch.tensor([3, 2], dtype=torch.int32),
        },
        {"input_ids": [20, 21]},
        {"input_ids": [], "doc_lens": torch.empty(0, dtype=torch.int32)},
    ]
    batch = collator(inputs)  # type: ignore
    assert batch["input_ids"].shape == (4, 5)
    assert batch["doc_lens"].dtype == torch.int32
    assert batch["doc_lens"].shape == (4, 2)
    assert batch["doc_lens"].tolist() == (
        [[5, 0], [3, 2], [2, 3], [5, 0]]
        if pad_direction == PaddingDirection.right
        else [[5, 0], [3, 2], [3, 2], [5, 0]]
    )
    assert batch["doc_lens"].sum(dim=-1).tolist() == [5, 5, 5, 5]
    assert batch["max_doc_lens"] == [5, 3, 3, 5]
    assert get_cumulative_document_lengths(batch["doc_lens"])[-1].item() == 4 * 5

    # Empty Python list alone stays integer (default int64 when no explicit integer dtype exists).
    empty_batch = collator([{"input_ids": [], "doc_lens": []}, {"input_ids": [1, 2]}])  # type: ignore
    assert empty_batch["doc_lens"].dtype == torch.int64
    assert empty_batch["doc_lens"].tolist() == [[2], [2]]

    all_empty = collator([{"input_ids": [], "doc_lens": []}, {"input_ids": []}])  # type: ignore
    assert all_empty["doc_lens"].dtype == torch.int64
    assert all_empty["doc_lens"].shape == (2, 0)
    assert all_empty["max_doc_lens"] == [0, 0]

    # Mixed integer dtypes promote cleanly via PyTorch result_type semantics.
    mixed_dtype_batch = collator(
        [
            {"input_ids": [1, 2, 3], "doc_lens": torch.tensor([2, 1], dtype=torch.int32)},
            {"input_ids": [4, 5], "doc_lens": torch.tensor([2], dtype=torch.int64)},
        ]
    )  # type: ignore
    assert mixed_dtype_batch["doc_lens"].dtype == torch.int64
    assert mixed_dtype_batch["doc_lens"].tolist() == (
        [[2, 1], [2, 1]] if pad_direction == PaddingDirection.right else [[2, 1], [1, 2]]
    )


@pytest.mark.parametrize(
    "pad_direction",
    [
        pytest.param(PaddingDirection.right, id="pad-right"),
        pytest.param(PaddingDirection.left, id="pad-left"),
    ],
)
def test_collate_with_document_lengths_validation_errors(pad_direction):
    collator = DataCollator(pad_token_id=0, pad_direction=pad_direction, vocab_size=100)

    invalid_cases = [
        # Empty doc_lens on non-empty rows (would otherwise cross row boundaries in cu_doc_lens).
        [
            {"input_ids": [1, 2], "doc_lens": torch.empty(0, dtype=torch.int32)},
            {"input_ids": [3, 4, 5, 6], "doc_lens": torch.tensor([4], dtype=torch.int32)},
        ],
        [
            {"input_ids": [1, 2], "doc_lens": []},
            {"input_ids": [3, 4, 5, 6], "doc_lens": [4]},
        ],
        # Sum smaller than len(input_ids).
        [
            {"input_ids": [1, 2], "doc_lens": torch.tensor([1], dtype=torch.int32)},
            {"input_ids": [3, 4, 5, 6], "doc_lens": torch.tensor([4], dtype=torch.int32)},
        ],
        # Sum larger than len(input_ids).
        [
            {"input_ids": [1, 2], "doc_lens": torch.tensor([3], dtype=torch.int32)},
            {"input_ids": [3, 4, 5, 6], "doc_lens": torch.tensor([4], dtype=torch.int32)},
        ],
        # Negative entry in doc_lens (second row matches its own length=2 so failure is due to sign).
        [
            {"input_ids": [1, 2], "doc_lens": torch.tensor([-1, 3], dtype=torch.int32)},
            {"input_ids": [3, 4], "doc_lens": torch.tensor([2], dtype=torch.int32)},
        ],
        [
            {"input_ids": [1, 2], "doc_lens": [-1, 3]},
            {"input_ids": [3, 4], "doc_lens": [2]},
        ],
        # Scalar / non-sequence doc_lens.
        [
            {"input_ids": [1, 2], "doc_lens": 2},
        ],
        [
            {"input_ids": [1, 2], "doc_lens": 1.5},
        ],
        [
            {"input_ids": [1, 2], "doc_lens": True},
        ],
        [
            {"input_ids": [1, 2], "doc_lens": np.array(2, dtype=np.int32)},
        ],
        [
            {"input_ids": [1, 2], "doc_lens": "2"},
        ],
        [
            {"input_ids": [], "doc_lens": ""},
        ],
        [
            {"input_ids": [1, 2], "doc_lens": b"2"},
        ],
        # Non-integer dtypes (including empty float / bool arrays).
        [
            {"input_ids": [1, 2], "doc_lens": torch.tensor([1.0, 1.0], dtype=torch.float32)},
        ],
        [
            {"input_ids": [], "doc_lens": torch.empty((0,), dtype=torch.float32)},
        ],
        [
            {"input_ids": [], "doc_lens": np.empty((0,), dtype=np.float32)},
        ],
        [
            {"input_ids": [1, 2], "doc_lens": torch.tensor([True, True], dtype=torch.bool)},
        ],
        [
            {"input_ids": [], "doc_lens": torch.empty((0,), dtype=torch.bool)},
        ],
        [
            {"input_ids": [1, 2], "doc_lens": [1.5, 0.5]},
        ],
        # Non-1D doc_lens (including multi-dimensional empty arrays).
        [
            {"input_ids": [1, 2], "doc_lens": torch.tensor([[2, 0]], dtype=torch.int32)},
        ],
        [
            {"input_ids": [], "doc_lens": np.empty((0, 2), dtype=np.int32)},
        ],
        [
            {"input_ids": [], "doc_lens": [[], []]},
        ],
        # Mismatched devices across explicit doc_lens tensors.
        [
            {"input_ids": [1, 2], "doc_lens": torch.tensor([2], dtype=torch.int32, device="cpu")},
            {"input_ids": [3, 4], "doc_lens": torch.empty((1,), dtype=torch.int32, device="meta")},
        ],
    ]

    for bad_inputs in invalid_cases:
        with pytest.raises(ValueError):
            collator(bad_inputs)  # type: ignore

    # Valid matching lengths preserve exact per-row cumulative boundaries without crossing rows.
    valid = collator(
        [
            {"input_ids": [1, 2], "doc_lens": torch.tensor([2], dtype=torch.int32)},
            {"input_ids": [3, 4, 5, 6], "doc_lens": torch.tensor([1, 3], dtype=torch.int32)},
        ]
    )  # type: ignore
    cu_doc_lens = get_cumulative_document_lengths(valid["doc_lens"])
    assert cu_doc_lens.tolist() == [0, 2, 4, 5, 8]
    assert cu_doc_lens[0].item() == 0
    assert cu_doc_lens[2].item() == 4
    assert cu_doc_lens[-1].item() == 8


@pytest.mark.parametrize(
    "pad_direction",
    [
        pytest.param(PaddingDirection.right, id="pad-right"),
        pytest.param(PaddingDirection.left, id="pad-left"),
    ],
)
@pytest.mark.parametrize("other_device", ["meta", "cuda:0"])
def test_collate_with_document_lengths_cross_device_fake_tensor(pad_direction, other_device):
    collator = DataCollator(pad_token_id=0, pad_direction=pad_direction)
    cpu_doc_lens = torch.tensor([3, 2], dtype=torch.int32, device="cpu")
    cpu_doc_lens_i64 = torch.tensor([3, 2], dtype=torch.int64, device="cpu")

    with FakeTensorMode(allow_non_fake_inputs=True):
        ids_long = torch.empty((5,), dtype=torch.long, device=other_device)
        ids_short = torch.empty((2,), dtype=torch.long, device=other_device)
        ids_empty = torch.empty((0,), dtype=torch.long, device=other_device)

        # Missing doc_lens after explicit CPU doc_lens (inherits CPU device and int32 dtype).
        batch_after = collator(
            [
                {"input_ids": ids_long, "doc_lens": cpu_doc_lens},
                {"input_ids": ids_short},
            ]
        )  # type: ignore
        assert batch_after["input_ids"].device == torch.device(other_device)
        assert batch_after["doc_lens"].device.type == "cpu"
        assert batch_after["doc_lens"].dtype == torch.int32
        assert batch_after["doc_lens"].shape == (2, 2)
        assert batch_after["max_doc_lens"] == [3, 3]

        # Missing doc_lens before explicit CPU doc_lens (inherits CPU device and int64 dtype).
        batch_before = collator(
            [
                {"input_ids": ids_short},
                {"input_ids": ids_long, "doc_lens": cpu_doc_lens_i64},
            ]
        )  # type: ignore
        assert batch_before["doc_lens"].device.type == "cpu"
        assert batch_before["doc_lens"].dtype == torch.int64
        assert batch_before["doc_lens"].shape == (2, 2)
        assert batch_before["max_doc_lens"] == [3, 3]

        # Empty row with empty list doc_lens alongside CPU int32 doc_lens.
        batch_with_empty = collator(
            [
                {"input_ids": ids_long, "doc_lens": cpu_doc_lens},
                {"input_ids": ids_empty, "doc_lens": []},
            ]
        )  # type: ignore
        assert batch_with_empty["doc_lens"].device.type == "cpu"
        assert batch_with_empty["doc_lens"].dtype == torch.int32
        assert batch_with_empty["doc_lens"].shape == (2, 2)
        assert batch_with_empty["max_doc_lens"] == [3, 5]


@pytest.mark.parametrize(
    "pad_direction",
    [
        pytest.param(PaddingDirection.right, id="pad-right"),
        pytest.param(PaddingDirection.left, id="pad-left"),
    ],
)
def test_collate_with_document_lengths_narrow_int_overflow_promotion(pad_direction):
    collator = DataCollator(pad_token_id=0, pad_direction=pad_direction)

    # int8 tensor + Python list with value 128 (> int8 max 127) promotes via list's int64 dtype without wrap.
    mixed_list = collator(
        [
            {"input_ids": [1] * 128, "doc_lens": torch.tensor([64, 64], dtype=torch.int8)},
            {"input_ids": [1] * 128, "doc_lens": [128]},
        ]
    )  # type: ignore
    assert mixed_list["doc_lens"].dtype == torch.int64
    assert mixed_list["doc_lens"].tolist() == [[64, 64], [128, 0]]
    assert get_cumulative_document_lengths(mixed_list["doc_lens"]).tolist() == [0, 64, 128, 256]

    # Order-independent promotion when the overflowing Python list precedes the int8 tensor.
    mixed_list_reversed = collator(
        [
            {"input_ids": [1] * 128, "doc_lens": [128]},
            {"input_ids": [1] * 128, "doc_lens": torch.tensor([64, 64], dtype=torch.int8)},
        ]
    )  # type: ignore
    assert mixed_list_reversed["doc_lens"].dtype == torch.int64
    assert mixed_list_reversed["doc_lens"].tolist() == [[128, 0], [64, 64]]

    # int8 tensor + empty row padded by 128 (> int8 max 127) promotes to int32 without overflow.
    mixed_empty_pad = collator(
        [
            {"input_ids": [1] * 128, "doc_lens": torch.tensor([64, 64], dtype=torch.int8)},
            {"input_ids": [], "doc_lens": []},
        ]
    )  # type: ignore
    assert mixed_empty_pad["doc_lens"].dtype == torch.int32
    assert mixed_empty_pad["doc_lens"].tolist() == [[64, 64], [128, 0]]
    assert mixed_empty_pad["max_doc_lens"] == [64, 128]

    # int8 tensor + missing doc_lens row of length 128 must promote to int32 without overflow.
    mixed_missing = collator(
        [
            {"input_ids": [1] * 128, "doc_lens": torch.tensor([64, 64], dtype=torch.int8)},
            {"input_ids": [1] * 128},
        ]
    )  # type: ignore
    assert mixed_missing["doc_lens"].dtype == torch.int32
    assert mixed_missing["doc_lens"].tolist() == [[64, 64], [128, 0]]
    assert get_cumulative_document_lengths(mixed_missing["doc_lens"]).tolist() == [0, 64, 128, 256]

    # int8 tensor + long padding (pad_len=128 > 127) must promote to int32 without overflow.
    long_pad = collator(
        [
            {"input_ids": [1] * 255, "doc_lens": torch.tensor([127, 127, 1], dtype=torch.int8)},
            {"input_ids": [1] * 127, "doc_lens": torch.tensor([127], dtype=torch.int8)},
        ]
    )  # type: ignore
    assert long_pad["doc_lens"].dtype == torch.int32
    assert long_pad["doc_lens"].tolist() == (
        [[127, 127, 1], [127, 128, 0]]
        if pad_direction == PaddingDirection.right
        else [[127, 127, 1], [128, 127, 0]]
    )
    assert long_pad["max_doc_lens"] == [127, 128]
    assert get_cumulative_document_lengths(long_pad["doc_lens"])[-1].item() == 2 * 255

    # uint8 tensor + Python list with value 260 (> uint8 max 255) promotes via list's int64 dtype.
    uint8_batch = collator(
        [
            {"input_ids": [1] * 260, "doc_lens": torch.tensor([130, 130], dtype=torch.uint8)},
            {"input_ids": [1] * 260, "doc_lens": [260]},
        ]
    )  # type: ignore
    assert uint8_batch["doc_lens"].dtype == torch.int64
    assert uint8_batch["doc_lens"].tolist() == [[130, 130], [260, 0]]

    # When every written length fits in int8, preserve int8 without unnecessary promotion.
    fits_int8 = collator(
        [
            {"input_ids": [1] * 128, "doc_lens": torch.tensor([64, 64], dtype=torch.int8)},
            {"input_ids": [1] * 127, "doc_lens": torch.tensor([127], dtype=torch.int8)},
        ]
    )  # type: ignore
    assert fits_int8["doc_lens"].dtype == torch.int8
    assert fits_int8["doc_lens"].tolist() == (
        [[64, 64], [127, 1]] if pad_direction == PaddingDirection.right else [[64, 64], [1, 127]]
    )
    assert fits_int8["max_doc_lens"] == [64, 127]

    # int16 tensor + Python list > 32767 promotes via list's int64 dtype; fitting lengths preserve int16.
    int16_batch = collator(
        [
            {
                "input_ids": [1] * 33000,
                "doc_lens": torch.tensor([20000, 13000], dtype=torch.int16),
            },
            {"input_ids": [1] * 33000, "doc_lens": [33000]},
        ]
    )  # type: ignore
    assert int16_batch["doc_lens"].dtype == torch.int64
    assert int16_batch["doc_lens"].tolist() == [[20000, 13000], [33000, 0]]

    fits_int16 = collator(
        [
            {
                "input_ids": [1] * 32768,
                "doc_lens": torch.tensor([16384, 16384], dtype=torch.int16),
            },
            {"input_ids": [1] * 32767, "doc_lens": torch.tensor([32767], dtype=torch.int16)},
        ]
    )  # type: ignore
    assert fits_int16["doc_lens"].dtype == torch.int16
    assert fits_int16["doc_lens"].tolist() == (
        [[16384, 16384], [32767, 1]]
        if pad_direction == PaddingDirection.right
        else [[16384, 16384], [1, 32767]]
    )


@pytest.mark.parametrize(
    "pad_direction",
    [
        pytest.param(PaddingDirection.right, id="pad-right"),
        pytest.param(PaddingDirection.left, id="pad-left"),
    ],
)
def test_collate_with_document_lengths_wide_unsigned_numpy_and_tensors(pad_direction):
    collator = DataCollator(pad_token_id=0, pad_direction=pad_direction)

    # Single-row NumPy uint16/uint32/uint64 must not raise RuntimeError or NotImplementedError.
    for np_dt in (np.uint16, np.uint32, np.uint64):
        single = collator(
            [{"input_ids": [7, 8], "doc_lens": np.array([2], dtype=np_dt)}]
        )  # type: ignore
        assert single["doc_lens"].dtype == torch.int32
        assert single["doc_lens"].tolist() == [[2]]
        assert get_cumulative_document_lengths(single["doc_lens"]).tolist() == [0, 2]

    # Explicit PyTorch uint16/uint32/uint64 tensors also normalize cleanly for masked_select/cumsum.
    for torch_dt in (torch.uint16, torch.uint32, torch.uint64):
        single_t = collator(
            [{"input_ids": [7, 8], "doc_lens": torch.tensor([2], dtype=torch_dt)}]
        )  # type: ignore
        assert single_t["doc_lens"].dtype == torch.int32
        assert single_t["doc_lens"].tolist() == [[2]]
        assert get_cumulative_document_lengths(single_t["doc_lens"]).tolist() == [0, 2]

    # Mixed PyTorch uint16/uint32/uint64 tensors in one batch normalize before result_type.
    mixed_wide_tensors = collator(
        [
            {"input_ids": [1, 2, 3], "doc_lens": torch.tensor([1, 2], dtype=torch.uint16)},
            {"input_ids": [4, 5], "doc_lens": torch.tensor([2], dtype=torch.uint32)},
            {"input_ids": [6], "doc_lens": torch.tensor([1], dtype=torch.uint64)},
        ]
    )  # type: ignore
    assert mixed_wide_tensors["doc_lens"].dtype == torch.int32
    assert mixed_wide_tensors["doc_lens"].tolist() == (
        [[1, 2], [2, 1], [1, 2]]
        if pad_direction == PaddingDirection.right
        else [[1, 2], [1, 2], [2, 1]]
    )
    assert get_cumulative_document_lengths(mixed_wide_tensors["doc_lens"]).tolist() == (
        [0, 1, 3, 5, 6, 7, 9] if pad_direction == PaddingDirection.right else [0, 1, 3, 4, 6, 8, 9]
    )

    # Multi-row mixed NumPy unsigned + PyTorch tensors + missing/empty rows with left & right padding.
    mixed = collator(
        [
            {"input_ids": [1, 2, 3, 4], "doc_lens": np.array([1, 3], dtype=np.uint16)},
            {"input_ids": [5, 6], "doc_lens": torch.tensor([2], dtype=torch.int32)},
            {"input_ids": [7, 8, 9], "doc_lens": np.array([3], dtype=np.uint32)},
            {"input_ids": [10], "doc_lens": torch.tensor([1], dtype=torch.int64)},
            {"input_ids": [11, 12, 13], "doc_lens": np.array([1, 2], dtype=np.uint64)},
            {"input_ids": [14, 15, 16, 17]},
            {"input_ids": [], "doc_lens": np.empty((0,), dtype=np.uint16)},
        ]
    )  # type: ignore
    assert mixed["doc_lens"].dtype == torch.int64
    assert mixed["doc_lens"].sum(dim=-1).tolist() == [4, 4, 4, 4, 4, 4, 4]
    cu = get_cumulative_document_lengths(mixed["doc_lens"])
    assert cu[0].item() == 0
    assert cu[-1].item() == 7 * 4

    # Array + tensor without int64 keeps minimal normalized dtype (int32).
    mixed_no_i64 = collator(
        [
            {"input_ids": [1, 2, 3, 4], "doc_lens": np.array([1, 3], dtype=np.uint16)},
            {"input_ids": [5, 6], "doc_lens": torch.tensor([2], dtype=torch.int8)},
            {"input_ids": [7], "doc_lens": np.array([1], dtype=np.uint32)},
            {"input_ids": [8, 9], "doc_lens": torch.tensor([2], dtype=torch.uint8)},
            {"input_ids": [10, 11, 12, 13], "doc_lens": np.array([4], dtype=np.uint64)},
            {"input_ids": [14, 15]},
        ]
    )  # type: ignore
    assert mixed_no_i64["doc_lens"].dtype == torch.int32
    assert mixed_no_i64["doc_lens"].tolist() == (
        [[1, 3], [2, 2], [1, 3], [2, 2], [4, 0], [2, 2]]
        if pad_direction == PaddingDirection.right
        else [[1, 3], [2, 2], [3, 1], [2, 2], [4, 0], [2, 2]]
    )
    assert get_cumulative_document_lengths(mixed_no_i64["doc_lens"]).tolist()[-1] == 6 * 4


@pytest.mark.parametrize(
    "pad_direction",
    [
        pytest.param(PaddingDirection.right, id="pad-right"),
        pytest.param(PaddingDirection.left, id="pad-left"),
    ],
)
def test_collate_with_document_lengths_pure_numpy_narrow_int_preservation(pad_direction):
    collator = DataCollator(pad_token_id=0, pad_direction=pad_direction)

    # Pure NumPy int8 without explicit torch.Tensor preserves int8 when all written lengths fit.
    np_int8 = collator(
        [
            {"input_ids": [1] * 127, "doc_lens": np.array([64, 63], dtype=np.int8)},
            {"input_ids": [1] * 126, "doc_lens": np.array([126], dtype=np.int8)},
            {"input_ids": [], "doc_lens": []},
        ]
    )  # type: ignore
    assert np_int8["doc_lens"].dtype == torch.int8
    assert np_int8["doc_lens"].tolist() == (
        [[64, 63], [126, 1], [127, 0]]
        if pad_direction == PaddingDirection.right
        else [[64, 63], [1, 126], [127, 0]]
    )
    assert get_cumulative_document_lengths(np_int8["doc_lens"]).tolist()[-1] == 3 * 127

    # Pure NumPy uint8 preserves uint8 when all written lengths fit.
    np_uint8 = collator(
        [
            {"input_ids": [1] * 250, "doc_lens": np.array([200, 50], dtype=np.uint8)},
            {"input_ids": [1] * 240, "doc_lens": np.array([240], dtype=np.uint8)},
        ]
    )  # type: ignore
    assert np_uint8["doc_lens"].dtype == torch.uint8
    assert np_uint8["doc_lens"].tolist() == (
        [[200, 50], [240, 10]]
        if pad_direction == PaddingDirection.right
        else [[200, 50], [10, 240]]
    )
    assert get_cumulative_document_lengths(np_uint8["doc_lens"]).tolist()[-1] == 2 * 250

    # Pure NumPy int16 preserves int16 when all written lengths fit.
    np_int16 = collator(
        [
            {"input_ids": [1] * 32768, "doc_lens": np.array([20000, 12768], dtype=np.int16)},
            {"input_ids": [1] * 32767, "doc_lens": np.array([32767], dtype=np.int16)},
        ]
    )  # type: ignore
    assert np_int16["doc_lens"].dtype == torch.int16
    assert get_cumulative_document_lengths(np_int16["doc_lens"]).tolist()[-1] == 2 * 32768

    # Pure NumPy int8 / uint8 + missing row / long padding exceeding dtype max promotes minimally to int32.
    np_int8_overflow = collator(
        [
            {"input_ids": [1] * 128, "doc_lens": np.array([64, 64], dtype=np.int8)},
            {"input_ids": [], "doc_lens": []},
        ]
    )  # type: ignore
    assert np_int8_overflow["doc_lens"].dtype == torch.int32
    assert np_int8_overflow["doc_lens"].tolist() == [[64, 64], [128, 0]]
    assert get_cumulative_document_lengths(np_int8_overflow["doc_lens"]).tolist() == [
        0,
        64,
        128,
        256,
    ]

    np_uint8_overflow = collator(
        [
            {"input_ids": [1] * 260, "doc_lens": np.array([200, 60], dtype=np.uint8)},
            {"input_ids": [1] * 260},
        ]
    )  # type: ignore
    assert np_uint8_overflow["doc_lens"].dtype == torch.int32
    assert np_uint8_overflow["doc_lens"].tolist() == [[200, 60], [260, 0]]
    assert get_cumulative_document_lengths(np_uint8_overflow["doc_lens"]).tolist() == [
        0,
        200,
        260,
        520,
    ]

    # Pure NumPy int8 + uint8 promotes to int16 via torch.result_type.
    np_mixed = collator(
        [
            {"input_ids": [1] * 200, "doc_lens": np.array([200], dtype=np.uint8)},
            {"input_ids": [1] * 100, "doc_lens": np.array([60, 40], dtype=np.int8)},
        ]
    )  # type: ignore
    assert np_mixed["doc_lens"].dtype == torch.int16
    assert get_cumulative_document_lengths(np_mixed["doc_lens"]).tolist()[-1] == 2 * 200

    # Pure NumPy int8 + matching torch.int8 stays int8; with torch.int16 promotes to int16.
    np_and_tensor_same = collator(
        [
            {"input_ids": [1, 2, 3], "doc_lens": np.array([2, 1], dtype=np.int8)},
            {"input_ids": [4, 5], "doc_lens": torch.tensor([2], dtype=torch.int8)},
        ]
    )  # type: ignore
    assert np_and_tensor_same["doc_lens"].dtype == torch.int8

    np_and_tensor_wider = collator(
        [
            {"input_ids": [1, 2, 3], "doc_lens": np.array([2, 1], dtype=np.int8)},
            {"input_ids": [4, 5], "doc_lens": torch.tensor([2], dtype=torch.int16)},
        ]
    )  # type: ignore
    assert np_and_tensor_wider["doc_lens"].dtype == torch.int16
