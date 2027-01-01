from pathlib import Path

from olmo_core.data.composable import InMemoryTokenSource
from olmo_core.data.composable.mixing_token_source import MixingTokenSource


def test_mixing_token_source(tmp_path: Path):
    source = MixingTokenSource(
        MixingTokenSource.Spec(
            source=InMemoryTokenSource(list(range(8)), work_dir=tmp_path),
            ratio=0.50,
        ),
        MixingTokenSource.Spec(
            source=InMemoryTokenSource(list(range(8, 24)), work_dir=tmp_path),
            ratio=0.50,
        ),
        work_dir=tmp_path,
        seed=None,
    )
    assert len(source) == 16
    assert list(source[:]["input_ids"]) == list(range(0, 8)) + list(range(8, 16))


def test_mixing_token_source_with_repetition(tmp_path: Path):
    source = MixingTokenSource(
        MixingTokenSource.Spec(
            source=InMemoryTokenSource(list(range(8)), work_dir=tmp_path),
            ratio=0.50,
            max_repetition_factor=2.0,
        ),
        MixingTokenSource.Spec(
            source=InMemoryTokenSource(list(range(8, 24)), work_dir=tmp_path),
            ratio=0.50,
        ),
        work_dir=tmp_path,
        seed=None,
    )
    assert len(source) == 24
    assert list(source[:]["input_ids"]) == list(range(0, 8)) + list(range(0, 4)) + list(
        range(8, 20)
    )


def test_mixing_token_source_fingerprint_uses_source_fingerprint(tmp_path: Path, monkeypatch):
    from olmo_core.data.composable.sampling_token_source import SamplingTokenSource

    child_a = InMemoryTokenSource(list(range(8)), work_dir=tmp_path)
    child_b = InMemoryTokenSource(list(range(8, 16)), work_dir=tmp_path)

    # Two distinct full fingerprints that share the same 7-char prefix shown in SourceABC.__repr__.
    fp_a = "abcdef0" + "0" * 57
    fp_b = "abcdef0" + "1" * 57
    monkeypatch.setattr(
        SamplingTokenSource,
        "fingerprint",
        property(lambda self: fp_a if self.sources[0] is child_a else fp_b),
    )

    mix_a1 = MixingTokenSource(
        MixingTokenSource.Spec(source=child_a, ratio=1.0),
        work_dir=tmp_path,
        seed=123,
    )
    mix_a2 = MixingTokenSource(
        MixingTokenSource.Spec(source=child_a, ratio=1.0),
        work_dir=tmp_path,
        seed=123,
    )
    mix_b = MixingTokenSource(
        MixingTokenSource.Spec(source=child_b, ratio=1.0),
        work_dir=tmp_path,
        seed=123,
    )

    assert repr(mix_a1._source) == repr(mix_b._source)
    assert mix_a1.fingerprint == mix_a2.fingerprint
    assert mix_a1.fingerprint != mix_b.fingerprint
