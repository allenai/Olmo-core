import hashlib
from pathlib import Path

import pytest

from olmo_core.data.multimodal.pixmo_cap import PixMoCapDatasetConfig
from olmo_core.internal import vision_alignment_data
from olmo_core.internal.vision_alignment_data import (
    ALIGNMENT_ARTIFACT_MANIFESTS,
    ALIGNMENT_LOSS_TARGETS,
    ALIGNMENT_MEAN_LOSS_WEIGHTS,
    ALIGNMENT_ONE_ANNOTATION_MEAN_LOSS_WEIGHTS,
    DEFAULT_ALIGNMENT_ARTIFACT_ROOT,
    build_visual_sources,
    has_calibrated_artifacts,
)


def test_bridge_visual_recipe_configs_and_calibration_names(tmp_path):
    sources = build_visual_sources("bridge", 2560, str(tmp_path))
    assert set(sources) == set(ALIGNMENT_LOSS_TARGETS["bridge"])
    assert set(sources) == set(ALIGNMENT_MEAN_LOSS_WEIGHTS["bridge"])
    for name, source in sources.items():
        assert isinstance(source, PixMoCapDatasetConfig), name
        assert source.max_sequence_length == 2560
        assert source.message_format == "document"
        assert source.require_split is True
    assert sources["pixmo_caption"].mode == "caption"
    assert sources["pixmo_transcript"].mode == "transcript"
    assert sources["pixmo_transcript"].require_transcript is True


def test_bridge_requires_no_perception_metadata(tmp_path):
    sources = build_visual_sources("bridge", 2560, str(tmp_path), split="validation")
    assert sources["pixmo_caption"].split == "validation"
    assert sources["pixmo_caption"].dataset_path.startswith(str(tmp_path))


def test_one_annotation_calibration_covers_only_known_sources():
    for phase, means in ALIGNMENT_ONE_ANNOTATION_MEAN_LOSS_WEIGHTS.items():
        assert set(means) <= set(ALIGNMENT_MEAN_LOSS_WEIGHTS[phase])
        # One annotation carries less supervised weight than all of an image's annotations.
        assert all(
            0 < mean < ALIGNMENT_MEAN_LOSS_WEIGHTS[phase][name] for name, mean in means.items()
        )


def test_a_byte_identical_artifact_copy_keeps_the_calibration(tmp_path, monkeypatch):
    contents = {
        "pixmo-cap-content-disjoint-v1/build-state.json": b"captions",
        "perception-provenance-v2/build-state.json": b"perception",
    }
    for name, content in contents.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(content)
    monkeypatch.setattr(
        vision_alignment_data,
        "ALIGNMENT_ARTIFACT_MANIFESTS",
        {name: hashlib.sha256(content).hexdigest() for name, content in contents.items()},
    )
    assert has_calibrated_artifacts(str(tmp_path), "perception")
    assert has_calibrated_artifacts(DEFAULT_ALIGNMENT_ARTIFACT_ROOT, "joint")
    (tmp_path / "perception-provenance-v2/build-state.json").write_bytes(b"rebuilt")
    assert not has_calibrated_artifacts(str(tmp_path), "perception")
    assert has_calibrated_artifacts(str(tmp_path), "bridge")  # reads only the caption artifacts
    assert not has_calibrated_artifacts(str(tmp_path / "elsewhere"), "bridge")


@pytest.mark.skipif(
    not Path(DEFAULT_ALIGNMENT_ARTIFACT_ROOT).is_dir(), reason="default artifacts not mounted"
)
def test_pinned_manifests_are_the_default_artifacts():
    for name, digest in ALIGNMENT_ARTIFACT_MANIFESTS.items():
        path = Path(DEFAULT_ALIGNMENT_ARTIFACT_ROOT) / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name


def test_stage1_pdfa_builder_and_loss_shares():
    from olmo_core.internal.vision_alignment_data import (
        STAGE1_PDFA_SOURCES,
        build_stage1_pdfa_sources,
        with_pdfa_loss_shares,
    )

    sources = build_stage1_pdfa_sources(262144, dataset_path="/nowhere")
    assert list(sources) == list(STAGE1_PDFA_SOURCES)
    for name, config in sources.items():
        config.validate()
        assert config.message_format == "document" and config.max_sequence_length == 262144
        assert config.min_doc_pages == (20 if name.endswith("_long") else 1)

    shares = with_pdfa_loss_shares(
        {"a": 0.75, "b": 0.25}, {"pdfa_page_ocr": 0.1, "pdfa_find_page": 0.1}
    )
    assert shares == pytest.approx(
        {"a": 0.6, "b": 0.2, "pdfa_page_ocr": 0.1, "pdfa_find_page": 0.1}
    )
    assert sum(shares.values()) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="Unknown PDFA"):
        with_pdfa_loss_shares({"a": 1.0}, {"pdfa_nope": 0.1})
    with pytest.raises(ValueError, match="less than one"):
        with_pdfa_loss_shares({"a": 1.0}, {"pdfa_page_ocr": 1.0})


def test_stage1_sa1b_and_added_loss_shares():
    from olmo_core.internal.vision_alignment_data import (
        build_stage1_sa1b_points_source,
        with_added_loss_shares,
    )

    cfg = build_stage1_sa1b_points_source(262144, dataset_path="/nowhere")
    cfg.validate()
    assert (
        cfg.heldout_paths == ()
        and cfg.n_easy_samples == 0
        and cfg.p_paired_negatives == 0.0
        and cfg.audit_style is None
    )
    assert cfg.annotation_sampling == "documents" and cfg.message_format == "document"
    with pytest.raises(ValueError, match="positive"):
        build_stage1_sa1b_points_source(0)

    shares = with_added_loss_shares({"a": 0.75, "b": 0.25}, {"sa1b_points": 0.2})
    assert shares == pytest.approx({"a": 0.6, "b": 0.2, "sa1b_points": 0.2})
    with pytest.raises(ValueError, match="already in the recipe"):
        with_added_loss_shares({"a": 1.0}, {"a": 0.1})
    with pytest.raises(ValueError, match="less than one"):
        with_added_loss_shares({"a": 1.0}, {"sa1b_points": 1.0})


def test_stage1_shard_builder_settings_and_validation(tmp_path):
    from olmo_core.data.multimodal.image_text_shards import default_shard_style
    from olmo_core.internal.vision_alignment_data import build_stage1_shard_source

    root = str(tmp_path)
    cfg = build_stage1_shard_source(
        262144, root, keep_column="keep", kinds=["equation", "page"], max_crops=4
    )
    cfg.validate()
    assert cfg.split == "train" and cfg.kinds == ("equation", "page") and cfg.keep_column == "keep"
    assert cfg.max_crops == 4 and cfg.max_sequence_length == 262144 and cfg.style == "olmocr"
    assert cfg.message_format == "document" and cfg.loss_token_weighting == "none"
    assert cfg.p_high_res == 0.0 and cfg.high_res_max_crops == 24
    plain = build_stage1_shard_source(65536, root)
    assert (
        plain.kinds is None
        and plain.keep_column is None
        and plain.max_crops == 8
        and plain.style == "olmocr"
    )
    assert default_shard_style(("equation",)) == "olmocr_eq"
    assert default_shard_style(("table",)) == "olmocr_table"
    assert default_shard_style(("page",)) == "olmocr"
    assert build_stage1_shard_source(65536, root, kinds=["equation"]).style == "olmocr_eq"
    assert build_stage1_shard_source(65536, root, kinds=["table"]).style == "olmocr_table"
    assert build_stage1_shard_source(65536, root, kinds=["page"]).style == "olmocr"
    assert (
        build_stage1_shard_source(65536, root, kinds=["equation"], style="custom_eq").style
        == "custom_eq"
    )
    for args, kw in (
        ((0, root), {}),
        ((8, ""), {}),
        ((8, root), {"kinds": ()}),
        ((8, root), {"max_crops": 0}),
        ((8, root), {"style": ""}),
    ):
        with pytest.raises(ValueError):
            build_stage1_shard_source(*args, **kw)


def test_stage1_extra_sources_and_loss_shares(tmp_path):
    from olmo_core.internal.vision_alignment_data import (
        STAGE1_EXTRA_SOURCES,
        build_stage1_extra_sources,
        with_extra_loss_shares,
    )

    root = str(tmp_path / "extra")
    sources = build_stage1_extra_sources(65536, extra_data_root=root)
    assert tuple(sources) == STAGE1_EXTRA_SOURCES
    for name, cfg in sources.items():
        cfg.validate()
        assert cfg.message_format == "document", name
        assert cfg.loss_token_weighting == "none", name
        assert cfg.max_sequence_length == 65536, name
    assert sources["docci"].dataset_path == f"{root}/docci_train"
    assert sources["omniscience_captions"].dataset_path == (
        f"{root}/science_captions/captions/omniscience"
    )
    assert sources["omniscience_captions"].keep_rows_path == (
        f"{root}/science_captions/omniscience_keep_rows.json"
    )
    assert sources["arxivcap_clean"].dataset_path == (f"{root}/science_captions/captions/arxivcap")
    assert sources["arxivcap_clean"].keep_rows_path == (
        f"{root}/science_captions/arxivcap_keep_rows.json"
    )
    assert sources["cosyn_derender"].annotation_sampling == "documents"
    assert sources["pixmo_multi_points_v2"].filter_audit is True
    assert sources["localized_narratives"].style == "localized_narrative"

    from olmo_core.data.multimodal.paths import SCIENCE_CAPTIONS

    default_sources = build_stage1_extra_sources(65536)
    assert default_sources["omniscience_captions"].dataset_path == (
        f"{SCIENCE_CAPTIONS}/omniscience"
    )
    assert default_sources["arxivcap_clean"].dataset_path == f"{SCIENCE_CAPTIONS}/arxivcap"

    with pytest.raises(ValueError, match="positive"):
        build_stage1_extra_sources(0)

    shares = with_extra_loss_shares({"a": 0.5, "b": 0.5}, {"docci": 0.2})
    assert shares == pytest.approx({"a": 0.4, "b": 0.4, "docci": 0.2})
    with pytest.raises(ValueError, match="Unknown Extra visual"):
        with_extra_loss_shares({"a": 1.0}, {"not_an_extra": 0.1})
    with pytest.raises(ValueError, match="less than one"):
        with_extra_loss_shares({"a": 1.0}, {"docci": 1.0})


def test_scale_visual_loss_shares_drops_and_renormalizes():
    from olmo_core.internal.vision_alignment_data import scale_visual_loss_shares

    shares = scale_visual_loss_shares({"a": 0.5, "b": 0.3, "c": 0.2}, {"b": 0.0, "c": 0.5})
    assert shares == pytest.approx({"a": 0.5 / 0.6, "c": 0.1 / 0.6})
    with pytest.raises(ValueError, match="not in the recipe"):
        scale_visual_loss_shares({"a": 1.0}, {"z": 0.5})
    with pytest.raises(ValueError, match="every visual source"):
        scale_visual_loss_shares({"a": 1.0}, {"a": 0.0})


def test_build_stage1_v3_sources_pointing_audit_toggle(tmp_path):
    import json

    from olmo_core.internal.vision_alignment_data import build_stage1_v3_sources

    folder = tmp_path / "perception-provenance-v2"
    folder.mkdir()
    entry = {"physical_split": "train", "selection": {"path": "train.indices"}}
    (folder / "vision-alignment-perception-provenance.json").write_text(
        json.dumps(
            {"sources": {"pixmo_caption": {"train": entry}, "pixmo_transcript": {"train": entry}}}
        )
    )

    v6 = build_stage1_v3_sources("joint", 65536, str(tmp_path))
    assert (
        v6["pixmo_points_v2"].filter_audit,
        v6["pixmo_points_v2"].n_easy_samples,
        v6["pixmo_points_v2"].p_paired_negatives,
        v6["pixmo_points_v2"].audit_style,
    ) == (False, 2, 0.25, ("aux_point_count", "aux_pointing"))
    assert (v6["pixmo_count_v2"].filter_audit, v6["pixmo_count_v2"].audit_style) == (
        False,
        ("aux_point_count", "aux_pointing"),
    )
    assert (v6["cosyn_point_v2"].filter_audit, v6["cosyn_point_v2"].audit_style) == (
        False,
        "aux_cosyn_point",
    )

    filtered = build_stage1_v3_sources("joint", 65536, str(tmp_path), filter_pointing_audit=True)
    assert (
        filtered["pixmo_points_v2"].filter_audit,
        filtered["pixmo_points_v2"].n_easy_samples,
        filtered["pixmo_points_v2"].p_paired_negatives,
        filtered["pixmo_points_v2"].audit_style,
    ) == (True, 1, 0.125, None)
    assert (filtered["pixmo_count_v2"].filter_audit, filtered["pixmo_count_v2"].audit_style) == (
        True,
        None,
    )
    assert (filtered["cosyn_point_v2"].filter_audit, filtered["cosyn_point_v2"].audit_style) == (
        True,
        None,
    )
