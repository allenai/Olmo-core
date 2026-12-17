from pathlib import Path
from typing import List, Tuple

import pytest

from olmo_core.data import TokenizerConfig
from olmo_core.data.composable import *
from olmo_core.data.composable.utils import SEED_NOT_SET


def test_split(tmp_path: Path):
    tokenizer = TokenizerConfig.dolma2()

    source1 = RandomInstanceSource(
        tokenizer=tokenizer,
        sequence_length=16,
        seed=0,
        max_sequence_length=32,
        avg_document_length=8,
        num_tokens=512,
        work_dir=tmp_path,
    )
    assert len(source1) == 32

    source1a, source1b = source1.split(0.75)
    assert len(source1a) == 24
    assert len(source1b) == 8

    source2 = RandomInstanceSource(
        tokenizer=tokenizer,
        sequence_length=32,
        seed=0,
        max_sequence_length=32,
        avg_document_length=8,
        num_tokens=512,
        work_dir=tmp_path,
    )
    assert len(source2) == 16

    source2a, source2b = source2.split(0.75)
    assert len(source2a) == 12
    assert len(source2b) == 4

    assert source2a.fingerprint == source1a.fingerprint
    assert source2b.fingerprint == source1b.fingerprint


def test_config():
    tokenizer = TokenizerConfig.dolma2()

    config = RandomInstanceSourceConfig(
        tokenizer=tokenizer,
        sequence_length=16,
        max_sequence_length=32,
        avg_document_length=8,
        num_tokens=512,
    )

    # Upon creating the config, the seed should be concrete.
    assert config.seed is not SEED_NOT_SET
    assert config.seed == 0


@pytest.mark.parametrize("ratio", [0.6, 0.72, 0.75])
def test_split_config_with_max_sequence_length(tmp_path: Path, ratio: float):
    tokenizer = TokenizerConfig.dolma2()

    def make_config(sequence_length: int) -> RandomInstanceSourceConfig:
        return RandomInstanceSourceConfig(
            tokenizer=tokenizer,
            sequence_length=sequence_length,
            max_sequence_length=32,
            avg_document_length=8,
            num_tokens=512,
            seed=0,
        )

    def get_tokens(source: InstanceSource) -> List[int]:
        return [int(t) for i in range(len(source)) for t in source[i]["input_ids"]]

    def get_chunks(source: InstanceSource) -> List[Tuple[int, ...]]:
        tokens = get_tokens(source)
        return sorted(tuple(tokens[i : i + 32]) for i in range(0, len(tokens), 32))

    original_chunks = set(get_chunks(make_config(32).build(tmp_path)))

    splits_by_seq_len = {}
    for sequence_length in (16, 32):
        source = make_config(sequence_length).build(tmp_path)
        split_configs = make_config(sequence_length).split(ratio)
        splits = [config.build(tmp_path) for config in split_configs]

        # Splits built from the config should match the splits of the built source.
        assert [len(split) for split in splits] == [len(split) for split in source.split(ratio)]

        # Together the splits cover the whole source.
        assert sum(len(split) for split in splits) == len(source)

        # Each 'max_sequence_length' span in a split is an original chunk of the source.
        for split in splits:
            assert set(get_chunks(split)) <= original_chunks

        splits_by_seq_len[sequence_length] = splits

    # The splits contain the same tokens regardless of the sequence length.
    for split_16, split_32 in zip(splits_by_seq_len[16], splits_by_seq_len[32]):
        assert split_16.fingerprint == split_32.fingerprint
        assert get_chunks(split_16) == get_chunks(split_32)


@pytest.mark.parametrize("ratio, legacy_split_idx", [(0.6, 19), (0.75, 24)])
def test_split_config_fingerprint_changes_only_with_split(
    tmp_path: Path, ratio: float, legacy_split_idx: int
):
    # 32 instances in chunks of 2.
    config = RandomInstanceSourceConfig(
        tokenizer=TokenizerConfig.dolma2(),
        sequence_length=16,
        max_sequence_length=32,
        avg_document_length=8,
        num_tokens=512,
        seed=0,
    )
    source = config.build(tmp_path)
    assert len(source) == 32
    first, second = [split.build(tmp_path) for split in config.split(ratio, seed=0)]

    # Splits as they were built before they were aligned to chunks.
    legacy_first = SlicedInstanceSource(
        source, slice(0, legacy_split_idx), seed=0, work_dir=tmp_path
    )
    legacy_second = SlicedInstanceSource(
        source, slice(legacy_split_idx, None), seed=0, work_dir=tmp_path
    )

    # The first split holds the same instances as before, so its fingerprint is unchanged.
    assert [first[i]["input_ids"].tolist() for i in range(len(first))] == [
        legacy_first[i]["input_ids"].tolist() for i in range(len(legacy_first))
    ]
    assert first.fingerprint == legacy_first.fingerprint

    if legacy_split_idx % 2 == 0:
        # Aligned split: nothing changed, so the fingerprint is unchanged.
        assert len(second) == len(legacy_second)
        assert second.fingerprint == legacy_second.fingerprint
    else:
        # Unaligned split: the second split now starts one instance earlier and holds more
        # instances, so its fingerprint must differ from the old one.
        assert len(second) == 14 and len(legacy_second) == 12
        assert second.fingerprint != legacy_second.fingerprint
