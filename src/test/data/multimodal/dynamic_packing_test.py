"""Tests for the 2D-knapsack dynamic packer (mm_olmo ``dynamic_packer.py`` port)."""

from __future__ import annotations

import itertools
import threading

import numpy as np
import pytest

from olmo_core.data.multimodal.packing import (
    DynamicPacker,
    PackingConstraint,
    iter_dynamic_packs,
    iter_packs,
    select_subset_2d_knapsack,
)

_PATCH_DIM = 8
_N_PATCHES = 4


def _example(n_text: int, n_crops: int, tag: int):
    L = n_text
    ex = dict(
        input_ids=np.full(L, tag, dtype=np.int64),
        labels=np.full(L, tag, dtype=np.int64),
        loss_masks=np.ones(L, dtype=np.float32),
        position_ids=np.arange(L, dtype=np.int64),
        token_type_ids=np.zeros(L, dtype=np.int64),
        images=np.full((n_crops, _N_PATCHES, _PATCH_DIM), float(tag), dtype=np.float32),
        pooled_patches_idx=(
            np.arange(n_crops * _N_PATCHES, dtype=np.int64).reshape(n_crops, _N_PATCHES)
            if n_crops
            else np.full((0, _N_PATCHES), -1, dtype=np.int64)
        ),
    )
    return ex


def _brute_force_2d(t_values, i_values, max_t, max_i, obj_vals):
    best_val, best = -1.0, set()
    n = len(t_values)
    for r in range(n + 1):
        for combo in itertools.combinations(range(n), r):
            if sum(t_values[i] for i in combo) > max_t:
                continue
            if sum(i_values[i] for i in combo) > max_i:
                continue
            v = sum(obj_vals[i] for i in combo)
            if v > best_val:
                best_val, best = v, set(combo)
    return best_val, best


def test_knapsack_matches_brute_force():
    rng = np.random.RandomState(0)
    for _ in range(25):
        n = int(rng.randint(1, 9))
        t = rng.randint(1, 8, size=n).tolist()
        i = rng.randint(0, 4, size=n).tolist()
        v = (rng.randint(1, 50, size=n).astype(np.float64)).tolist()
        max_t, max_i = int(rng.randint(4, 16)), int(rng.randint(1, 8))
        picked = select_subset_2d_knapsack(t, i, max_t, max_i, v)
        assert sum(t[j] for j in picked) <= max_t
        assert sum(i[j] for j in picked) <= max_i
        best_val, _ = _brute_force_2d(t, i, max_t, max_i, v)
        got_val = sum(v[j] for j in picked)
        assert abs(got_val - best_val) < 1e-4, (got_val, best_val)


def test_knapsack_selections_do_not_depend_on_the_reused_table():
    """Each packing thread keeps one DP table; calls of every size after other calls, and calls
    on other threads at the same time, select what a fresh table selects."""
    rng = np.random.RandomState(1)
    cases = []
    for n in (6, 40, 6, 40, 13):
        t = rng.randint(1, 20, size=n).tolist()
        i = rng.randint(0, 9, size=n).tolist()
        v = rng.randint(1, 50, size=n).astype(np.float64).tolist()
        cases.append((t, i, 64, 16, v))

    def in_fresh_thread(case):
        out: list = []
        thread = threading.Thread(target=lambda: out.append(select_subset_2d_knapsack(*case)))
        thread.start()
        thread.join()
        return out[0]

    expected = [in_fresh_thread(case) for case in cases]
    assert [select_subset_2d_knapsack(*case) for case in cases] == expected
    results: dict = {}
    threads = [
        threading.Thread(
            target=lambda k=k: results.update(
                {k: [select_subset_2d_knapsack(*case) for case in cases * 3]}
            )
        )
        for k in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert all(results[k] == expected * 3 for k in range(4))


def _packer(seq_len=32, max_crops=4, buffer_size=4):
    return DynamicPacker(
        buffer_size,
        [
            PackingConstraint("input_ids", seq_len, True, 1.0, max(1, seq_len // 512)),
            PackingConstraint("images", max_crops, False, 30.0, 1),
        ],
    )


def test_packer_buffers_until_full_then_respects_capacities():
    packer = _packer(seq_len=16, max_crops=4, buffer_size=4)
    outs = []
    for k in range(8):
        out = packer(_example(n_text=6, n_crops=1, tag=k))
        if out is not None:
            outs.append(out)
    # First 4 offers only fill the buffer.
    assert len(outs) >= 1
    for pack in outs:
        assert len(pack["input_ids"]) <= 16
        assert pack["images"].shape[0] <= 4


def test_packer_mixes_text_only_and_image_examples():
    packer = _packer(seq_len=32, max_crops=8, buffer_size=2)
    packer(_example(n_text=4, n_crops=2, tag=1))
    packer(_example(n_text=4, n_crops=0, tag=2))  # text-only NLP
    out = packer(_example(n_text=4, n_crops=1, tag=3))
    assert out is not None
    # Both buffered examples fit both budgets -> packed together (mm_olmo mixes
    # text-only and image examples; text-only rows contribute an empty crop array).
    assert len(out["input_ids"]) == 8
    assert out["images"].shape[0] == 2
    # Cross-example isolation ids present.
    assert "example_ids" in out and len(np.unique(out["example_ids"])) == 2


def test_packer_emits_oversized_example_alone():
    packer = _packer(seq_len=64, max_crops=2, buffer_size=4)
    out = packer(_example(n_text=4, n_crops=5, tag=9))  # 5 crops > capacity 2
    assert out is not None
    assert out["images"].shape[0] == 5  # emitted alone, not buffered forever


def test_packer_shortcuts_token_full_example():
    packer = _packer(seq_len=16, max_crops=8, buffer_size=4)
    out = packer(_example(n_text=16, n_crops=1, tag=7))
    assert out is not None and len(out["input_ids"]) == 16


def test_iter_dynamic_packs_flush_and_determinism():
    def stream():
        rng = np.random.RandomState(3)
        for k in range(40):
            yield _example(int(rng.randint(2, 10)), int(rng.randint(0, 3)), tag=k)

    packs1 = list(iter_dynamic_packs(stream(), 24, max_crops_per_pack=4, buffer_size=6))
    packs2 = list(iter_dynamic_packs(stream(), 24, max_crops_per_pack=4, buffer_size=6))
    # Everything is emitted (flush drains the buffer) and the result is deterministic.
    total = sum(len(p["input_ids"]) for p in packs1)
    assert total == sum(len(p["input_ids"]) for p in packs2)
    assert [p["input_ids"].tolist() for p in packs1] == [p["input_ids"].tolist() for p in packs2]
    n_examples = sum(len(np.unique(p["example_ids"])) for p in packs1)
    assert n_examples == 40
    for p in packs1:
        assert len(p["input_ids"]) <= 24
        assert p["images"].shape[0] <= 4 or len(np.unique(p["example_ids"])) == 1


def _stream_example(index: int, length: int, crops: int):
    return {
        "input_ids": np.full(length, index, dtype=np.int64),
        "labels": np.full(length, index, dtype=np.int64),
        "loss_masks": np.ones(length, dtype=np.float32),
        "position_ids": np.arange(length, dtype=np.int64),
        "token_type_ids": np.zeros(length, dtype=np.int64),
        "images": np.zeros((crops, 1, 1), dtype=np.float32),
        "pooled_patches_idx": np.zeros((crops, 1), dtype=np.int64),
    }


def _example_runs(pack):
    runs = []
    for value in pack["input_ids"].tolist():
        if not runs or runs[-1] != value:
            runs.append(value)
    return runs


@pytest.mark.parametrize("image_weight", [1.0, 30.0])
def test_buffered_packer_matches_dynamic_packer_examples_and_order(image_weight):
    # The resumable buffered packer used by MixtureDataLoader(continuous_stream=True) must
    # select the same examples as vision's DynamicPacker (mm_olmo DynamicSolver) and emit
    # them in buffer order.
    rng = np.random.default_rng(0)
    specs = [
        (int(rng.choice([0, 0, 1, 2, 3, 5, 9])), int(rng.integers(100, 2400))) for _ in range(400)
    ]
    stream = [_stream_example(i, length, crops) for i, (crops, length) in enumerate(specs)]
    expected = list(
        itertools.islice(
            iter_dynamic_packs(
                iter(stream),
                2560,
                max_crops_per_pack=27,
                buffer_size=48,
                image_weight=image_weight,
                flush=False,
            ),
            100,
        )
    )
    actual = list(
        itertools.islice(
            iter_packs(
                iter(stream),
                2560,
                max_crops_per_pack=27,
                buffer_size=48,
                image_weight=image_weight,
            ),
            100,
        )
    )
    assert [_example_runs(p) for p in actual] == [_example_runs(p) for p in expected]


def test_mixture_loader_defaults_match_the_molmo2_scripts(tmp_path):
    from olmo_core.data.multimodal import MixtureDataLoader, MultimodalCollator
    from olmo_core.data.multimodal.mixture_data_loader import MixtureDataLoaderConfig

    loader = MixtureDataLoader(
        [[_stream_example(0, 4, 0)]],
        [1.0],
        MultimodalCollator(pad_token_id=0, pad_sequence_length=8),
        work_dir=tmp_path,
        global_batch_size=8,
    )
    assert (loader.pack_buffer_size, loader.pack_image_weight) == (48, 30.0)
    assert loader.continuous_stream is False
    config = MixtureDataLoaderConfig(global_batch_size=8, sequence_length=8, work_dir="x")
    assert (config.pack_buffer_size, config.pack_image_weight) == (48, 30.0)
    assert config.continuous_stream is False and config.batch_metadata is False


@pytest.mark.parametrize("pack_fn", [iter_packs, iter_dynamic_packs], ids=["iter_packs", "dynamic"])
def test_256k_quantized_packer_tops_off_unquantized_slack(pack_fn):
    """Exact greedy top-off recovers token slack lost to ceil(n / (seq_len // 512)) rounding."""
    seq_len = 262_144
    max_crops = 2_048
    stream = [_stream_example(i, length=600, crops=1) for i in range(400)]
    packs = list(
        pack_fn(
            iter(stream), seq_len, max_crops_per_pack=max_crops, buffer_size=400, image_weight=1.0
        )
    )
    assert len(packs) == 1
    assert len(packs[0]["input_ids"]) == 400 * 600
    assert packs[0]["images"].shape[0] == 400
