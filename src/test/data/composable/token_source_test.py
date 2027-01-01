from pathlib import Path

from olmo_core.data import TokenizerConfig
from olmo_core.data.composable import *


def test_in_memory_token_source(tmp_path: Path):
    source = InMemoryTokenSource(list(range(10)), work_dir=tmp_path)
    assert len(source) == 10
    assert isinstance(source.fingerprint, str)
    assert list(source[:]["input_ids"]) == list(range(10))

    source2 = source * 2
    assert len(source2) == 20

    source2 = source * 1.5
    assert len(source2) == 15

    source3, source4 = source.split(0.6)
    assert len(source3) == 6
    assert len(source4) == 4
    assert list(source3[:]["input_ids"]) == list(range(0, 6))
    assert list(source4[:]["input_ids"]) == list(range(6, 10))


def test_in_memory_document_source(tmp_path: Path):
    source = InMemoryDocumentSource(
        [1, 1, 0, 2, 2, 0, 3, 3, 0, 4, 4],
        tokenizer=TokenizerConfig(vocab_size=32_000, eos_token_id=0, pad_token_id=-1),
        work_dir=tmp_path,
    )
    assert len(source) == 11
    assert isinstance(source.fingerprint, str)
    assert list(source.get_document_offsets()) == [(0, 3), (3, 6), (6, 9), (9, 11)]

    source2 = source * 2
    assert len(source2) == 22


def test_concatenated_document_source(tmp_path: Path):
    source1 = ConcatenatedDocumentSource(
        InMemoryDocumentSource(
            [1, 1, 0, 2, 2, 0, 3, 3, 0, 4, 4],
            tokenizer=TokenizerConfig(vocab_size=32_000, eos_token_id=0, pad_token_id=-1),
            work_dir=tmp_path,
        ),
        InMemoryDocumentSource(
            [5, 5, 5, 0, 6, 6, 0],
            tokenizer=TokenizerConfig(vocab_size=32_000, eos_token_id=0, pad_token_id=-1),
            work_dir=tmp_path,
        ),
        work_dir=tmp_path,
    )

    source2 = source1.sources[0] + source1.sources[1]
    assert source1.fingerprint == source2.fingerprint
    assert isinstance(source2, ConcatenatedDocumentSource)

    for source in (source1, source2):
        assert source.work_dir == tmp_path / "ConcatenatedDocumentSource"
        assert list(source.get_document_offsets()) == [
            (0, 3),
            (3, 6),
            (6, 9),
            (9, 11),
            (11, 15),
            (15, 18),
        ]
        assert list(source[15:18]["input_ids"]) == [6, 6, 0]
        assert list(source[13:18]["input_ids"]) == [5, 0, 6, 6, 0]
        assert list(source[13:17]["input_ids"]) == [5, 0, 6, 6]

    source3 = source1 + source2
    assert isinstance(source3, ConcatenatedDocumentSource)
    assert len(source3.sources) == 4


def test_concatenated_source_fingerprint_uses_child_fingerprints(tmp_path: Path):
    import numpy as np

    from olmo_core.data.composable.numpy_document_source import NumpyDocumentSource
    from olmo_core.data.types import LongDocStrategy

    dtype = np.uint16
    path = tmp_path / "tokens.npy"
    data = [1, 2, 3, 0, 4, 5, 6, 7, 8, 9, 0]
    mmap = np.memmap(path, mode="w+", dtype=dtype, shape=(len(data),))
    mmap[:] = data
    mmap.flush()

    base = NumpyDocumentSource(
        source_paths=[path],
        dtype=dtype,
        tokenizer=TokenizerConfig(vocab_size=32_000, eos_token_id=0, pad_token_id=-1),
        work_dir=tmp_path,
    )
    with_max_len = NumpyDocumentSource(
        source_paths=[path],
        dtype=dtype,
        tokenizer=TokenizerConfig(vocab_size=32_000, eos_token_id=0, pad_token_id=-1),
        max_document_length=4,
        long_doc_strategy=LongDocStrategy.truncate,
        work_dir=tmp_path,
    )
    with_fragment = NumpyDocumentSource(
        source_paths=[path],
        dtype=dtype,
        tokenizer=TokenizerConfig(vocab_size=32_000, eos_token_id=0, pad_token_id=-1),
        max_document_length=4,
        long_doc_strategy=LongDocStrategy.fragment,
        work_dir=tmp_path,
    )
    with_diff_eos = NumpyDocumentSource(
        source_paths=[path],
        dtype=dtype,
        tokenizer=TokenizerConfig(vocab_size=32_000, eos_token_id=2, pad_token_id=-1),
        work_dir=tmp_path,
    )

    assert base.fingerprint != with_max_len.fingerprint
    assert with_max_len.fingerprint != with_fragment.fingerprint
    assert base.fingerprint != with_diff_eos.fingerprint

    # All of these share the same NumpyDocumentSource repr (same source_paths),
    # so ConcatenatedDocumentSource must hash child fingerprints rather than repr().
    for left, right in ((base, with_max_len), (with_max_len, with_fragment), (base, with_diff_eos)):
        assert (
            ConcatenatedDocumentSource(left, work_dir=tmp_path).fingerprint
            != ConcatenatedDocumentSource(right, work_dir=tmp_path).fingerprint
        )

    assert (
        ConcatenatedDocumentSource(base, work_dir=tmp_path).fingerprint
        == ConcatenatedDocumentSource(base, work_dir=tmp_path).fingerprint
    )
