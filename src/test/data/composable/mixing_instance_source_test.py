from pathlib import Path

import pytest

from olmo_core.data.composable import *
from olmo_core.exceptions import OLMoConfigurationError


def test_mixing_instance_source(tmp_path: Path):
    sequence_length = 8
    source = MixingInstanceSource(
        MixingInstanceSource.Spec(
            source=ConcatAndChunkInstanceSource(
                InMemoryTokenSource(list(range(64)), work_dir=tmp_path),
                sequence_length=sequence_length,
                work_dir=tmp_path,
            ),
            ratio=0.50,
        ),
        MixingInstanceSource.Spec(
            source=ConcatAndChunkInstanceSource(
                InMemoryTokenSource(list(range(64, 256)), work_dir=tmp_path),
                sequence_length=sequence_length,
                work_dir=tmp_path,
            ),
            ratio=0.50,
        ),
        work_dir=tmp_path,
        seed=None,
    )
    assert len(source) == 16
    assert list(source[0]["input_ids"]) == list(range(0, 8))
    assert list(source[8]["input_ids"]) == list(range(64, 64 + 8))


def test_mixing_instance_source_with_bad_constraints(tmp_path: Path):
    sequence_length = 8

    with pytest.raises(OLMoConfigurationError, match="Unable to meet target size"):
        MixingInstanceSource(
            MixingInstanceSource.Spec(
                source=ConcatAndChunkInstanceSource(
                    InMemoryTokenSource(list(range(64)), work_dir=tmp_path),
                    sequence_length=sequence_length,
                    work_dir=tmp_path,
                ),
                ratio=0.50,
            ),
            MixingInstanceSource.Spec(
                source=ConcatAndChunkInstanceSource(
                    InMemoryTokenSource(list(range(64, 128)), work_dir=tmp_path),
                    sequence_length=sequence_length,
                    work_dir=tmp_path,
                ),
                ratio=0.50,
            ),
            work_dir=tmp_path,
            num_tokens=150,
        )


def test_mixing_instance_source_fingerprint_uses_source_fingerprint(tmp_path: Path, monkeypatch):
    sequence_length = 8
    src_a = ConcatAndChunkInstanceSource(
        InMemoryTokenSource(list(range(64)), work_dir=tmp_path),
        sequence_length=sequence_length,
        work_dir=tmp_path,
    )
    src_b = ConcatAndChunkInstanceSource(
        InMemoryTokenSource(list(range(64, 128)), work_dir=tmp_path),
        sequence_length=sequence_length,
        work_dir=tmp_path,
    )

    # Two distinct full ConcatenatedInstanceSource fingerprints sharing the 7-char prefix shown in repr().
    fp_a = "abcdef0" + "0" * 57
    fp_b = "abcdef0" + "1" * 57
    monkeypatch.setattr(
        ConcatenatedInstanceSource,
        "fingerprint",
        property(lambda self: fp_a if self.sources[0]._og_sources[0] is src_a else fp_b),
    )

    mix_a1 = MixingInstanceSource(
        MixingInstanceSource.Spec(source=src_a, ratio=1.0),
        work_dir=tmp_path,
        seed=123,
    )
    mix_a2 = MixingInstanceSource(
        MixingInstanceSource.Spec(source=src_a, ratio=1.0),
        work_dir=tmp_path,
        seed=123,
    )
    mix_b = MixingInstanceSource(
        MixingInstanceSource.Spec(source=src_b, ratio=1.0),
        work_dir=tmp_path,
        seed=123,
    )

    assert repr(mix_a1._source) == repr(mix_b._source)
    assert mix_a1.fingerprint == mix_a2.fingerprint
    assert mix_a1.fingerprint != mix_b.fingerprint
