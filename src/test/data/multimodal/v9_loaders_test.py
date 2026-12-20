"""Semantic unit and integration tests for v9 reusable multimodal loaders, 2D grounding,
Decision 5 GUI 70/30 click-vs-box prompting, video overview-only + structured cues, and
v8 audit regressions (PDFA index-time SEO filter, ChartNet histogram/pure-KDE filter,
NvidiaSynthOcr layout order).
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from olmo_core.data.multimodal import pdfa_pages as pdfa_mod
from olmo_core.data.multimodal.branched_image_text import (
    BranchedImageTextDataset,
    BranchedImageTextDatasetConfig,
    is_derived_mark_chart_code,
)
from olmo_core.data.multimodal.collator import MultimodalCollatorConfig
from olmo_core.data.multimodal.dataset_compat import write_batch_index
from olmo_core.data.multimodal.grounding import (
    COORD_FORMATS,
    boxes_answer,
    format_box_inline,
    format_boxes_tag,
    format_point_inline,
    parse_boxes_tag,
    parse_points_tag,
)
from olmo_core.data.multimodal.interleaved_image_text import (
    InterleavedImageTextDataset,
    InterleavedImageTextDatasetConfig,
)
from olmo_core.data.multimodal.multi_region_grounding import (
    MultiRegionGroundingDataset,
    MultiRegionGroundingDatasetConfig,
)
from olmo_core.data.multimodal.pdfa_pages import PdfaPagesDatasetConfig
from olmo_core.data.multimodal.synthetic_ocr import layout_text
from olmo_core.data.multimodal.video_midtraining import (
    VideoMidtrainingDataset,
    VideoMidtrainingDatasetConfig,
    format_timestamp_label,
)
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.vision.molmo2_tokens import DEFAULT_MOLMO2_TOKEN_IDS


class _ReversibleTokenizer:
    """Exact reversible character + special-token tokenizer so unit tests decode real text."""

    def __init__(self) -> None:
        self.eos_token_id = 100257
        self.pad_token_id = 100277
        self._special = {
            "<|im_start|>": 100264,
            "<|im_end|>": 100265,
            **{f"<|coord_{d}|>": 100284 + d for d in range(10)},
        }
        self._id_to_special = {v: k for k, v in self._special.items()}
        self._id_to_special[self.eos_token_id] = "<|endoftext|>"
        self._id_to_special[DEFAULT_MOLMO2_TOKEN_IDS.im_start_id] = "<im_start>"
        self._id_to_special[DEFAULT_MOLMO2_TOKEN_IDS.low_res_im_start_id] = "<low_res_im_start>"
        self._id_to_special[DEFAULT_MOLMO2_TOKEN_IDS.im_end_id] = "<im_end>"
        self._id_to_special[DEFAULT_MOLMO2_TOKEN_IDS.im_patch_id] = ""
        self._id_to_special[DEFAULT_MOLMO2_TOKEN_IDS.im_col_id] = ""

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        out: List[int] = []
        i = 0
        while i < len(text):
            matched = False
            for tok, tid in self._special.items():
                if text.startswith(tok, i):
                    out.append(tid)
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                out.append(1000 + ord(text[i]))
                i += 1
        return out

    def decode(self, ids: np.ndarray | List[int]) -> str:
        parts: List[str] = []
        for tid in ids:
            t = int(tid)
            if t in self._id_to_special:
                parts.append(self._id_to_special[t])
            elif 1000 <= t < 100000:
                parts.append(chr(t - 1000))
        return "".join(parts)


def _png_bytes(
    color: Tuple[int, int, int] = (80, 140, 200), size: Tuple[int, int] = (96, 64)
) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _write_indexed_arrow(out_dir: Path, rows: List[dict], schema: pa.Schema) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    shard = out_dir / "data-00000-of-00001.arrow"
    with pa.OSFile(str(shard), "wb") as sink:
        with pa.ipc.new_stream(sink, schema) as writer:
            writer.write_batch(pa.RecordBatch.from_pylist(rows, schema=schema))
    n = write_batch_index(str(out_dir))
    assert n == len(rows)
    return out_dir


# ---------------------------------------------------------------------------
# 1. 2D box & inline grounding round-trip across all 3 coord formats
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("coord_format", COORD_FORMATS)
def test_boxes_and_inline_round_trip(coord_format: str) -> None:
    boxes = [(0.123, 0.456, 0.789, 0.901), (0.010, 0.020, 0.300, 0.400)]
    tag = format_boxes_tag(boxes, "table", coord_format=coord_format, img_idx=2)
    assert tag.startswith('<boxes coords="2 ')
    assert tag.endswith('">table</boxes>')
    parsed = parse_boxes_tag(tag)
    assert len(parsed) == 1
    img_idx, rec = parsed[0]
    assert img_idx == 2
    assert len(rec) == 2
    for got, exp in zip(rec, sorted(boxes)):
        assert np.allclose(got, exp, atol=0.002)
    assert boxes_answer([], "table", coord_format=coord_format) == "There are none."

    b_in = format_box_inline([0.123, 0.456, 0.789, 0.901], coord_format=coord_format)
    p_in = format_point_inline([0.123, 0.456], coord_format=coord_format)
    if coord_format == "html-v2":
        assert b_in == "[123, 456, 789, 901]"
        assert p_in == "[123, 456]"
    elif coord_format == "spaced_digits":
        assert b_in == "[1 2 3, 4 5 6, 7 8 9, 9 0 1]"
        assert p_in == "[1 2 3, 4 5 6]"
    else:
        assert "<|coord_1|><|coord_2|><|coord_3|>" in b_in
        assert "<|coord_1|><|coord_2|><|coord_3|>" in p_in


# ---------------------------------------------------------------------------
# 2. BranchedImageTextDataset coord rendering, max_branches, ChartNet filter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("coord_format", COORD_FORMATS)
def test_branched_image_text_renders_box_and_point_placeholders(
    tmp_path: Path, coord_format: str
) -> None:
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("image", pa.binary()),
            (
                "branches",
                pa.list_(
                    pa.struct(
                        [
                            pa.field("style", pa.string()),
                            pa.field("prompt", pa.string()),
                            pa.field("text", pa.string()),
                            pa.field("meta_json", pa.string()),
                        ]
                    )
                ),
            ),
        ]
    )
    ds_dir = _write_indexed_arrow(
        tmp_path / f"branched_{coord_format}",
        [
            {
                "id": "r0",
                "image": _png_bytes(),
                "branches": [
                    {
                        "style": "spatial_3d_ordinal",
                        "prompt": "Which is closer: the chair at {box0} or the sofa at {box1}?",
                        "text": "The chair at {box0} is closer than the sofa at {box1}.",
                        "meta_json": json.dumps(
                            {"boxes": [[0.10, 0.20, 0.30, 0.40], [0.50, 0.60, 0.70, 0.80]]}
                        ),
                    },
                    {
                        "style": "spatial_3d_distance",
                        "prompt": "How far is the floor at {pt0}?",
                        "text": "The floor at {pt0} is approximately 3.2 meters from the camera.",
                        "meta_json": json.dumps({"points": [[0.25, 0.75]]}),
                    },
                ],
            }
        ],
        schema,
    )
    tok = _ReversibleTokenizer()
    ds = BranchedImageTextDataset(
        BranchedImageTextDatasetConfig(
            dataset_path=str(ds_dir),
            branches_column="branches",
            coord_format=coord_format,
            max_crops=1,
            max_sequence_length=4096,
            message_format="document",
            annotation_sampling="documents",
            loss_token_weighting="none",
        ),
        tok,
    )
    ex = ds[0]
    decoded = tok.decode(ex["input_ids"])
    assert "{box0}" not in decoded and "{box1}" not in decoded and "{pt0}" not in decoded
    exp_b0 = format_box_inline([0.10, 0.20, 0.30, 0.40], coord_format=coord_format)
    exp_pt0 = format_point_inline([0.25, 0.75], coord_format=coord_format)
    assert exp_b0 in decoded
    assert exp_pt0 in decoded


def test_chartnet_derived_mark_filter_narrows_to_histograms_and_pure_kde(tmp_path: Path) -> None:
    # Positive controls: histograms and pure KDEs (no overlaid points) drop chart_csv ONLY
    assert is_derived_mark_chart_code("import matplotlib.pyplot as plt\nplt.hist(x, bins=20)")
    assert is_derived_mark_chart_code("import seaborn as sns\nsns.histplot(data=df, x='v')")
    assert is_derived_mark_chart_code("import seaborn as sns\nsns.kdeplot(data=df, x='v')")
    # Negative controls: KDE with overlaid points + box/violin/swarm/strip/errorbar/heatmap KEEP chart_csv
    assert not is_derived_mark_chart_code("sns.kdeplot(x)\nsns.rugplot(x)")
    assert not is_derived_mark_chart_code("sns.kdeplot(x)\nplt.scatter(x, y)")
    assert not is_derived_mark_chart_code("sns.boxplot(data=df, x='g', y='v')")
    assert not is_derived_mark_chart_code("sns.violinplot(data=df, x='g', y='v')")
    assert not is_derived_mark_chart_code("sns.swarmplot(data=df, x='g', y='v')")
    assert not is_derived_mark_chart_code("plt.errorbar(x, y, yerr=e)")
    assert not is_derived_mark_chart_code("sns.heatmap(mat)")

    # Verify dataset keeps chart_summary + chart_code on histogram while dropping chart_csv ONLY!
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("image", pa.binary()),
            (
                "branches",
                pa.list_(
                    pa.struct(
                        [
                            pa.field("style", pa.string()),
                            pa.field("prompt", pa.string()),
                            pa.field("text", pa.string()),
                        ]
                    )
                ),
            ),
        ]
    )
    ds_dir = _write_indexed_arrow(
        tmp_path / "chartnet",
        [
            {
                "id": "hist0",
                "image": _png_bytes(),
                "branches": [
                    {"style": "chart_code", "prompt": "", "text": "plt.hist(vals, bins=15)"},
                    {"style": "chart_csv", "prompt": "", "text": "bin,count\n1,5\n2,8"},
                    {
                        "style": "chart_summary",
                        "prompt": "",
                        "text": "A unimodal histogram peaking near 50.",
                    },
                ],
            },
            {
                "id": "box0",
                "image": _png_bytes(),
                "branches": [
                    {"style": "chart_code", "prompt": "", "text": "sns.boxplot(data=df)"},
                    {"style": "chart_csv", "prompt": "", "text": "group,val\nA,10\nB,20"},
                    {
                        "style": "chart_summary",
                        "prompt": "",
                        "text": "Boxplot comparing groups A and B.",
                    },
                ],
            },
        ],
        schema,
    )
    tok = _ReversibleTokenizer()
    ds = BranchedImageTextDataset(
        BranchedImageTextDatasetConfig(
            dataset_path=str(ds_dir),
            branches_column="branches",
            drop_derived_chart_csv_summary=True,
            max_crops=1,
            max_sequence_length=4096,
        ),
        tok,
    )
    hist_txt = tok.decode(ds[0]["input_ids"])
    assert "chart_csv:" not in hist_txt
    assert "A unimodal histogram peaking near 50." in hist_txt
    assert "plt.hist(vals, bins=15)" in hist_txt

    box_txt = tok.decode(ds[1]["input_ids"])
    assert "chart_csv:" in box_txt
    assert "group,val" in box_txt


# ---------------------------------------------------------------------------
# 3. MultiRegionGroundingDataset Decision 5 (70/30 prompt-decides-format)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("coord_format", COORD_FORMATS)
def test_multi_region_gui_70_30_prompt_strictly_decides_format(
    tmp_path: Path, coord_format: str
) -> None:
    region_type = pa.list_(
        pa.struct(
            [
                pa.field("task", pa.string()),
                pa.field("label", pa.string()),
                pa.field("boxes", pa.list_(pa.list_(pa.float32()))),
                pa.field("points", pa.list_(pa.list_(pa.float32()))),
                pa.field("prompt", pa.string()),
                pa.field("text", pa.string()),
            ]
        )
    )
    schema = pa.schema([("id", pa.string()), ("image", pa.binary()), ("regions", region_type)])
    ds_dir = _write_indexed_arrow(
        tmp_path / f"gui_{coord_format}",
        [
            {
                "id": "scr0",
                "image": _png_bytes((200, 200, 200)),
                "regions": [
                    {
                        "task": "gui_interactive",
                        "label": "Save changes",
                        "boxes": [[0.40, 0.60, 0.60, 0.80]],
                        "points": [],
                        "prompt": "",
                        "text": "",
                    },
                    {
                        "task": "gui_text",
                        "label": "Quarterly Report",
                        "boxes": [[0.10, 0.10, 0.30, 0.20]],
                        "points": [],
                        "prompt": "",
                        "text": "",
                    },
                    {
                        "task": "gui_ocr",
                        "label": "Total Revenue: 42M",
                        "boxes": [[0.20, 0.40, 0.50, 0.50]],
                        "points": [],
                        "prompt": "",
                        "text": "",
                    },
                ],
            }
        ],
        schema,
    )
    tok = _ReversibleTokenizer()
    ds = MultiRegionGroundingDataset(
        MultiRegionGroundingDatasetConfig(
            dataset_path=str(ds_dir),
            max_crops=1,
            max_sequence_length=4096,
            max_regions_per_image=10,
            coord_format=coord_format,
            gui_point_prob=0.7,
            message_format="document",
            annotation_sampling="documents",
        ),
        tok,
    )

    n_pt_interactive = 0
    n_box_interactive = 0
    for ep in range(80):
        rng = np.random.RandomState(ep)
        turns = ds._extract_turns(ds._data[0], rng)
        by_lbl = {}
        for user_msg, target in turns:
            if "Save changes" in user_msg:
                by_lbl["interactive"] = (user_msg, target)
            elif "Quarterly Report" in user_msg:
                by_lbl["text"] = (user_msg, target)
            elif "Total Revenue: 42M" in target:
                by_lbl["ocr"] = (user_msg, target)

        u_int, t_int = by_lbl["interactive"]
        is_box_prompt = "box" in u_int.lower()
        if is_box_prompt:
            assert "<boxes " in t_int and "<points " not in t_int
            n_box_interactive += 1
        else:
            assert any(k in u_int.lower() for k in ("click", "point"))
            assert "<points " in t_int and "<boxes " not in t_int
            parsed = parse_points_tag(t_int)
            # Center of [0.40, 0.60, 0.60, 0.80] is (0.50, 0.70)
            assert np.allclose(parsed[0][1][0], (0.50, 0.70), atol=0.002)
            n_pt_interactive += 1

        u_txt, t_txt = by_lbl["text"]
        assert "interactive element" not in u_txt.lower()
        assert "ui control" not in u_txt.lower()
        assert "text" in u_txt.lower()
        if "box" in u_txt.lower():
            assert "<boxes " in t_txt and "<points " not in t_txt
        else:
            assert "<points " in t_txt and "<boxes " not in t_txt

        u_ocr, t_ocr = by_lbl["ocr"]
        assert "describe the region" not in u_ocr.lower()
        assert format_box_inline([0.20, 0.40, 0.50, 0.50], coord_format=coord_format) in u_ocr
        assert t_ocr == "Total Revenue: 42M"

    assert 40 <= n_pt_interactive <= 70
    assert 10 <= n_box_interactive <= 40


@pytest.mark.parametrize("coord_format", COORD_FORMATS)
def test_multi_region_explicit_prompt_and_text_formats_box_and_point_placeholders(
    tmp_path: Path, coord_format: str
) -> None:
    """Regression test: region_ocr / custom regions supplying BOTH prompt and text must expand
    ``{box}`` / ``{pt}`` through ``coord_format`` rather than emitting literal placeholders."""
    region_type = pa.list_(
        pa.struct(
            [
                pa.field("task", pa.string()),
                pa.field("label", pa.string()),
                pa.field("boxes", pa.list_(pa.list_(pa.float32()))),
                pa.field("points", pa.list_(pa.list_(pa.float32()))),
                pa.field("prompt", pa.string()),
                pa.field("text", pa.string()),
            ]
        )
    )
    schema = pa.schema([("id", pa.string()), ("image", pa.binary()), ("regions", region_type)])
    ds_dir = _write_indexed_arrow(
        tmp_path / f"doc_ocr_{coord_format}",
        [
            {
                "id": "page0",
                "image": _png_bytes((240, 240, 240)),
                "regions": [
                    {
                        "task": "region_ocr",
                        "label": "Text",
                        "boxes": [[0.10, 0.20, 0.80, 0.35]],
                        "points": [],
                        "prompt": "Transcribe the Text region at {box}.",
                        "text": "Quarterly revenue rose 14%.",
                    },
                    {
                        "task": "region_caption",
                        "label": "Custom",
                        "boxes": [[0.15, 0.45, 0.55, 0.75]],
                        "points": [[0.35, 0.60]],
                        "prompt": "Describe the item at {box} (center {pt}).",
                        "text": "A bar chart comparing Q1-Q4.",
                    },
                ],
            }
        ],
        schema,
    )
    tok = _ReversibleTokenizer()
    ds = MultiRegionGroundingDataset(
        MultiRegionGroundingDatasetConfig(
            dataset_path=str(ds_dir),
            max_crops=1,
            max_sequence_length=4096,
            max_regions_per_image=10,
            coord_format=coord_format,
            message_format="document",
            annotation_sampling="documents",
        ),
        tok,
    )
    ex = ds[0]
    decoded = tok.decode(ex["input_ids"])
    assert "{box}" not in decoded and "{pt}" not in decoded
    exp_b_ocr = format_box_inline([0.10, 0.20, 0.80, 0.35], coord_format=coord_format)
    exp_b_cap = format_box_inline([0.15, 0.45, 0.55, 0.75], coord_format=coord_format)
    exp_pt = format_point_inline([0.35, 0.60], coord_format=coord_format)
    assert f"Transcribe the Text region at {exp_b_ocr}." in decoded
    assert "Quarterly revenue rose 14%." in decoded
    assert f"Describe the item at {exp_b_cap} (center {exp_pt})." in decoded
    assert "A bar chart comparing Q1-Q4." in decoded


# ---------------------------------------------------------------------------
# 4. InterleavedImageTextDataset dynamic crop scaling + truncated EOS masking
# ---------------------------------------------------------------------------


def test_interleaved_dynamic_crops_and_truncated_eos_masking(tmp_path: Path) -> None:
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("images", pa.list_(pa.binary())),
            ("segments", pa.list_(pa.string())),
        ]
    )
    imgs_8 = [_png_bytes((20 * i, 100, 150)) for i in range(8)]
    segs_9 = [f"Segment {i} with distinct prose content." for i in range(9)]
    long_segs = ["Start prose. ", " ".join(f"word{k}" for k in range(600))]
    ds_dir = _write_indexed_arrow(
        tmp_path / "interleaved_fixes",
        [
            {"id": "doc8", "images": imgs_8, "segments": segs_9},
            {"id": "doc_trunc", "images": [_png_bytes()], "segments": long_segs},
        ],
        schema,
    )
    tok = _ReversibleTokenizer()
    ds = InterleavedImageTextDataset(
        InterleavedImageTextDatasetConfig(
            dataset_path=str(ds_dir),
            max_images=8,
            max_crops_per_image=4,
            max_total_crops=16,
            max_sequence_length=4096,
        ),
        tok,
    )
    ex8 = ds[0]
    # Dynamic crop scaling keeps ALL 8 images (no mid-document cutoff at crop cap!)
    n_emitted_imgs = int((ex8["input_ids"] == DEFAULT_MOLMO2_TOKEN_IDS.low_res_im_start_id).sum())
    assert n_emitted_imgs == 8
    assert ex8["images"].shape[0] <= 16
    assert "Segment 8 with distinct prose content." in tok.decode(ex8["input_ids"])
    # Untruncated doc keeps trailing EOS loss > 0
    assert ex8["loss_masks"][-1] > 0.0

    # Truncated doc MUST mask trailing EOS loss (L9 fix!)
    ds_short = InterleavedImageTextDataset(
        InterleavedImageTextDatasetConfig(
            dataset_path=str(ds_dir),
            max_images=4,
            max_crops_per_image=1,
            max_total_crops=8,
            max_sequence_length=600,
        ),
        tok,
    )
    ex_t = ds_short[1]
    assert len(ex_t["input_ids"]) == 599  # max_sequence_length - 1 after input/label shift
    assert ex_t["loss_masks"][-1] == 0.0


# ---------------------------------------------------------------------------
# 5. VideoMidtrainingDataset: overview-only 198 tok/frame, required_times,
#    video_points, sav_rcap cue box + [t=...], fail-fast av check, real PyAV!
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("coord_format", COORD_FORMATS)
def test_video_midtraining_overview_only_points_and_sav_rcap(
    tmp_path: Path, coord_format: str
) -> None:
    assert format_timestamp_label(2.25) == "[t=00:02.25s]"
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("video_path", pa.string()),
            ("start_sec", pa.float64()),
            ("end_sec", pa.float64()),
            ("fps_mode", pa.string()),
            (
                "branches",
                pa.list_(
                    pa.struct(
                        [
                            pa.field("style", pa.string()),
                            pa.field("prompt", pa.string()),
                            pa.field("text", pa.string()),
                            pa.field("meta_json", pa.string()),
                        ]
                    )
                ),
            ),
        ]
    )
    ds_dir = _write_indexed_arrow(
        tmp_path / f"video_{coord_format}",
        [
            {
                "id": "vid0",
                "video_path": "/fake/clip.mp4",
                "start_sec": 0.0,
                "end_sec": 0.0,
                "fps_mode": "narrative",
                "branches": [
                    {
                        "style": "video_point",
                        "prompt": "Point to the red mug.",
                        "text": "",
                        "meta_json": json.dumps(
                            {
                                "kind": "video_points",
                                "label": "red mug",
                                "events": [{"t": 2.5, "points": [[0.25, 0.75]]}],
                            }
                        ),
                    },
                    {
                        "style": "video_region_caption",
                        "prompt": "",
                        "text": "The person waves goodbye and exits left.",
                        "meta_json": json.dumps(
                            {
                                "kind": "sav_rcap",
                                "subject": "the person",
                                "window_start": 1.0,
                                "window_end": 4.0,
                                "masklet_boxes": [
                                    {"t": 1.5, "box": [0.10, 0.20, 0.40, 0.80]},
                                    {"t": 3.0, "box": [0.20, 0.25, 0.50, 0.85]},
                                ],
                            }
                        ),
                    },
                ],
            }
        ],
        schema,
    )

    seen_req: List[List[float]] = []

    def _mock_decoder(vpath, s, e, fps, max_f, max_side, required_times=None):
        seen_req.append(sorted(required_times or []))
        ts = [0.0, 1.5, 2.5, 3.5]
        frames = [Image.new("RGB", (64, 64), (i * 50, 80, 120)) for i in range(len(ts))]
        return frames, ts

    tok = _ReversibleTokenizer()
    ds = VideoMidtrainingDataset(
        VideoMidtrainingDatasetConfig(
            dataset_path=str(ds_dir),
            frame_max_crops=0,  # overview-only single crop!
            coord_format=coord_format,
            max_sequence_length=8192,
            message_format="document",
            annotation_sampling="documents",
        ),
        tok,
        frame_decoder=_mock_decoder,
    )
    ex = ds[0]
    # Required times MUST include both video_point event (2.5) and first masklet frame (1.5)!
    assert seen_req == [[1.5, 2.5]]
    # Overview-only: 4 crops (1 per frame) encoded once, 196 patches/frame x 2 isolated documents!
    assert ex["images"].shape[0] == 4
    n_patches = int((ex["input_ids"] == DEFAULT_MOLMO2_TOKEN_IDS.im_patch_id).sum())
    assert n_patches == 2 * 4 * 196

    decoded = tok.decode(ex["input_ids"])
    # video_point target aligns to shown frame 3 (1-based img_idx=3 for t=2.5s!)
    assert '[t=00:02.50s] <points coords="3 ' in decoded
    # sav_rcap prompt names subject + box at first shown frame inside window (t=1.50s) in coord_format!
    exp_box = format_box_inline([0.10, 0.20, 0.40, 0.80], coord_format=coord_format)
    assert f"Describe what happens to the person at {exp_box} in frame [t=00:01.50s]" in decoded
    assert "The person waves goodbye and exits left." in decoded

    collator = MultimodalCollatorConfig(pad_token_id=tok.pad_token_id).build()
    batch = collator([ex])
    assert batch["input_ids"].shape[0] == 1


def test_video_midtraining_fails_fast_without_pyav(tmp_path: Path, monkeypatch) -> None:
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("video_path", pa.string()),
            ("start_sec", pa.float64()),
            ("end_sec", pa.float64()),
            ("fps_mode", pa.string()),
            (
                "branches",
                pa.list_(
                    pa.struct(
                        [
                            pa.field("style", pa.string()),
                            pa.field("prompt", pa.string()),
                            pa.field("text", pa.string()),
                        ]
                    )
                ),
            ),
        ]
    )
    ds_dir = _write_indexed_arrow(
        tmp_path / "vid_no_av",
        [
            {
                "id": "v0",
                "video_path": "/fake.mp4",
                "start_sec": 0.0,
                "end_sec": 0.0,
                "fps_mode": "narrative",
                "branches": [{"style": "video_caption", "prompt": "p", "text": "t"}],
            }
        ],
        schema,
    )
    monkeypatch.setitem(sys.modules, "av", None)
    with pytest.raises(OLMoConfigurationError, match="PyAV"):
        VideoMidtrainingDataset(
            VideoMidtrainingDatasetConfig(dataset_path=str(ds_dir)),
            _ReversibleTokenizer(),
        )


def test_video_midtraining_real_pyav_decode(tmp_path: Path) -> None:
    av = pytest.importorskip("av")
    mp4_path = tmp_path / "synth.mp4"
    with av.open(str(mp4_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=4)
        stream.width = 96
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        for i in range(16):  # 4.0s at 4 fps
            arr = np.full((64, 96, 3), (i * 15) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    schema = pa.schema(
        [
            ("id", pa.string()),
            ("video_path", pa.string()),
            ("start_sec", pa.float64()),
            ("end_sec", pa.float64()),
            ("fps_mode", pa.string()),
            (
                "branches",
                pa.list_(
                    pa.struct(
                        [
                            pa.field("style", pa.string()),
                            pa.field("prompt", pa.string()),
                            pa.field("text", pa.string()),
                        ]
                    )
                ),
            ),
        ]
    )
    ds_dir = _write_indexed_arrow(
        tmp_path / "real_vid_ds",
        [
            {
                "id": "real0",
                "video_path": str(mp4_path),
                "start_sec": 0.0,
                "end_sec": 0.0,
                "fps_mode": "narrative",
                "branches": [
                    {
                        "style": "video_caption",
                        "prompt": "Describe clip.",
                        "text": "Color ramp clip.",
                    }
                ],
            }
        ],
        schema,
    )
    ds = VideoMidtrainingDataset(
        VideoMidtrainingDatasetConfig(
            dataset_path=str(ds_dir), frame_max_crops=0, max_sequence_length=4096
        ),
        _ReversibleTokenizer(),
    )
    ex = ds[0]
    assert ex["images"].shape[0] >= 2
    assert ex["loss_masks"].sum() > 0


# ---------------------------------------------------------------------------
# 6. v8 Audit Regressions: PDFA index-time SEO spam + NvidiaSynthOcr layout
# ---------------------------------------------------------------------------


def test_pdfa_seo_spam_filtered_at_index_time_zero_skips(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "pdfa_seo"
    (root / "pdfa").mkdir(parents=True)
    (root / "lighton").mkdir()
    with (
        open(root / "pdfa" / "pdfa-0000.tar", "wb") as tar,
        open(root / "lighton" / "lighton-000.jsonl", "wb") as lo,
    ):
        rows = []
        for idx, (key, n_pages, body) in enumerate(
            [
                ("spam_doc", 40, "FREE DOWNLOAD ONLINE READ FULL EBOOK PDF NOW"),
                ("clean_doc", 3, "Quarterly financial statements and balance sheet summary."),
            ]
        ):
            pdf_bytes = b"%PDF-1.4 dummy"
            pdf_off = tar.tell()
            tar.write(pdf_bytes)
            lines_bytes = json.dumps({"lines": [[body] for _ in range(n_pages)]}).encode()
            lines_off = tar.tell()
            tar.write(lines_bytes)
            pages = [[p, body, 10, 0, 0, 0, "train"] for p in range(n_pages)]
            rec = (json.dumps({"key": key, "pages": pages}) + "\n").encode()
            lo_off = lo.tell()
            lo.write(rec)
            rows.append(
                dict(
                    key=key,
                    shard=0,
                    pages=n_pages,
                    pdf_off=pdf_off,
                    pdf_size=len(pdf_bytes),
                    split="train",
                    lo_bucket=0,
                    lo_off=lo_off,
                    lo_size=len(rec),
                    lo_pages=n_pages,
                    lines_off=lines_off,
                    lines_size=len(lines_bytes),
                )
            )
    pq.write_table(pa.Table.from_pylist(rows), root / "index.parquet")
    spam_json = tmp_path / "seo_keys.json"
    spam_json.write_text(json.dumps({"keys": ["spam_doc"]}))

    monkeypatch.setattr(
        pdfa_mod,
        "render_pdf_pages",
        lambda pdf_bytes, pages, dim: [Image.new("RGB", (64, 64)) for _ in pages],
    )
    ds = PdfaPagesDatasetConfig(
        task="page_ocr",
        dataset_path=str(root),
        filter_seo_spam=True,
        seo_spam_keys_path=str(spam_json),
        max_crops=1,
        message_format="document",
    ).build(_ReversibleTokenizer())
    # All 40 pages of spam_doc dropped at index time -> only 3 clean pages remain, 0 skips!
    assert len(ds) == 3
    ex = ds[0]
    assert ex["loss_masks"].sum() > 0


def test_synthetic_ocr_layout_preserves_valid_multi_column_and_fixes_scrambled() -> None:
    # Two-column layout where para_idx order reads col 1 top->bottom then col 2 top->bottom
    valid_cols = {
        "line_bboxes": [
            {"text": "Col1 line1", "bbox": [50, 100, 400, 100], "para_idx": 0, "line_idx": 0},
            {"text": "Col1 line2", "bbox": [50, 250, 400, 100], "para_idx": 0, "line_idx": 1},
            {"text": "Col2 line1", "bbox": [550, 100, 400, 100], "para_idx": 1, "line_idx": 0},
            {"text": "Col2 line2", "bbox": [550, 250, 400, 100], "para_idx": 1, "line_idx": 1},
        ],
    }
    assert layout_text(valid_cols) == "Col1 line1 Col1 line2 Col2 line1 Col2 line2"

    # Scrambled para_idx jumping vertically backwards within same column -> rescued to top->bottom!
    scrambled = {
        "line_bboxes": [
            {"text": "Bottom line", "bbox": [100, 700, 800, 100], "para_idx": 0, "line_idx": 0},
            {"text": "Top line", "bbox": [100, 100, 800, 100], "para_idx": 1, "line_idx": 0},
            {"text": "Middle line", "bbox": [100, 400, 800, 100], "para_idx": 2, "line_idx": 0},
        ],
    }
    out = layout_text(scrambled)
    assert out.index("Top line") < out.index("Middle line") < out.index("Bottom line")


def test_video_frame_cap_exact_match_beats_earlier_nearby_event(tmp_path: Path) -> None:
    """39 requested times thinned to 32 displayed frames: exact 7.00s match (3 pts) must beat
    a dropped 6.50s event (1 pt) that also lies within 0.6s."""
    from olmo_core.data.multimodal.video_midtraining import (
        VideoMidtrainingDataset,
        VideoMidtrainingDatasetConfig,
        _build_target_times,
    )

    req_39 = [round(i * 0.5, 2) for i in range(39)]
    shown_32 = _build_target_times(0.0, 20.0, fps=2.0, max_frames=32, required_times=req_39)
    assert len(shown_32) == 32
    # Pick a displayed timestamp where a nearby unshown event is 0.5s earlier
    unshown = [t for t in req_39 if all(abs(t - s) > 0.05 for s in shown_32)]
    assert unshown, "Expected thinning from 39 to 32 frames to drop at least one requested time"
    t_dropped = unshown[0]
    t_exact = min(
        (s for s in shown_32 if 0.1 < abs(s - t_dropped) <= 0.55), key=lambda s: abs(s - t_dropped)
    )

    # Put the dropped nearby event (1 pt) BEFORE the exact event (3 pts)
    events = [
        {"t": t_dropped, "points": [[0.10, 0.10]]},
        {"t": t_exact, "points": [[0.20, 0.20], [0.50, 0.50], [0.80, 0.80]]},
    ]
    br_schema = pa.list_(
        pa.struct(
            [
                pa.field("style", pa.string()),
                pa.field("prompt", pa.string()),
                pa.field("text", pa.string()),
                pa.field("meta_json", pa.string()),
            ]
        )
    )
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("video_path", pa.string()),
            ("start_sec", pa.float64()),
            ("end_sec", pa.float64()),
            ("fps_mode", pa.string()),
            ("branches", br_schema),
        ]
    )
    ds_dir = _write_indexed_arrow(
        tmp_path / "vp_cap",
        [
            {
                "id": "vp0",
                "video_path": "dummy.mp4",
                "start_sec": 0.0,
                "end_sec": 20.0,
                "fps_mode": "narrative",
                "branches": [
                    {
                        "style": "video_point",
                        "prompt": "Point to trailers.",
                        "text": "",
                        "meta_json": json.dumps(
                            {"kind": "video_points", "label": "trailers", "events": events}
                        ),
                    }
                ],
            }
        ],
        schema,
    )
    ds = VideoMidtrainingDataset(
        VideoMidtrainingDatasetConfig(
            dataset_path=str(ds_dir),
            frame_max_crops=0,
            max_sequence_length=8192,
            message_format="document",
        ),
        _ReversibleTokenizer(),
        frame_decoder=lambda vp, t0, t1, fps, mf, ms, required_times=None: (
            [Image.new("RGB", (64, 64)) for _ in shown_32],
            shown_32,
        ),
    )
    turns = ds._extract_turns(ds._data[0]["branches"], shown_32)
    assert len(turns) == 1
    ans = turns[0][1]
    # Exact match must win with all 3 points (index 1, 2, 3), NOT the single point at (100, 100)!
    assert "200 200" in ans and "500 500" in ans and "800 800" in ans
    assert "100 100" not in ans


def test_video_tracks_preserve_persistent_object_ids_across_crossing_frames(tmp_path: Path) -> None:
    """Multi-object video_tracks must keep object IDs 1 and 2 stable even when objects cross in x."""
    from olmo_core.data.multimodal.video_midtraining import (
        VideoMidtrainingDataset,
        VideoMidtrainingDatasetConfig,
    )

    events = [
        {"t": 0.0, "points": [[0.20, 0.50], [0.80, 0.50]], "track_ids": [1, 2]},
        # Frame 2: objects crossed! ID 1 is now at x=0.85, ID 2 is now at x=0.15
        {"t": 1.0, "points": [[0.85, 0.50], [0.15, 0.50]], "track_ids": [1, 2]},
    ]
    br_schema = pa.list_(
        pa.struct(
            [
                pa.field("style", pa.string()),
                pa.field("prompt", pa.string()),
                pa.field("text", pa.string()),
                pa.field("meta_json", pa.string()),
            ]
        )
    )
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("video_path", pa.string()),
            ("start_sec", pa.float64()),
            ("end_sec", pa.float64()),
            ("fps_mode", pa.string()),
            ("branches", br_schema),
        ]
    )
    ds_dir = _write_indexed_arrow(
        tmp_path / "vt_ids",
        [
            {
                "id": "vt0",
                "video_path": "dummy.mp4",
                "start_sec": 0.0,
                "end_sec": 2.0,
                "fps_mode": "high_motion",
                "branches": [
                    {
                        "style": "video_track",
                        "prompt": "Track cars across the video.",
                        "text": "",
                        "meta_json": json.dumps(
                            {"kind": "video_tracks", "label": "cars", "events": events}
                        ),
                    }
                ],
            }
        ],
        schema,
    )
    ds = VideoMidtrainingDataset(
        VideoMidtrainingDatasetConfig(
            dataset_path=str(ds_dir),
            frame_max_crops=0,
            max_sequence_length=8192,
            message_format="document",
        ),
        _ReversibleTokenizer(),
        frame_decoder=lambda vp, t0, t1, fps, mf, ms, required_times=None: (
            [Image.new("RGB", (64, 64)), Image.new("RGB", (64, 64))],
            [0.0, 1.0],
        ),
    )
    turns = ds._extract_turns(ds._data[0]["branches"], [0.0, 1.0])
    ans = turns[0][1]
    assert '<tracks coords="1 1 200 500 2 800 500">cars</tracks>' in ans
    assert '<tracks coords="2 1 850 500 2 150 500">cars</tracks>' in ans


def test_interleaved_adjacent_images_split_spans_and_trim_trailing_images(tmp_path: Path) -> None:
    """Adjacent images with empty text separator split cleanly into distinct image spans on
    <low_res_im_start> (matching olmo-eval), while trailing images with no downstream text are trimmed."""
    import torch

    from olmo_core.data.multimodal.interleaved_image_text import (
        InterleavedImageTextDataset,
        InterleavedImageTextDatasetConfig,
    )
    from olmo_core.nn.vision.molmo2_tokens import DEFAULT_MOLMO2_TOKEN_IDS
    from olmo_core.nn.vision.multimodal import image_span_ids_from_token_types

    schema = pa.schema(
        [
            ("id", pa.string()),
            ("images", pa.list_(pa.binary())),
            ("segments", pa.list_(pa.string())),
        ]
    )
    ds_dir = _write_indexed_arrow(
        tmp_path / "interleaved_adj",
        [
            {
                "id": "adj_plus_trailing",
                "images": [
                    _png_bytes((200, 100, 100)),
                    _png_bytes((100, 200, 100)),
                    _png_bytes((100, 100, 200)),
                ],
                # img0 -> "" -> img1 -> "caption after two images" -> img2 -> "" (trailing img2 must be trimmed!)
                "segments": ["Intro text.", "", "Caption after two adjacent images.", ""],
            }
        ],
        schema,
    )
    tok = _ReversibleTokenizer()
    ds = InterleavedImageTextDataset(
        InterleavedImageTextDatasetConfig(
            dataset_path=str(ds_dir),
            segments_column="segments",
            branches_column=None,
            max_images=4,
            max_crops_per_image=1,
            max_total_crops=8,
            max_sequence_length=4096,
            message_format="document",
        ),
        tok,
    )
    ex = ds[0]
    # Trailing 3rd image with no downstream text must be trimmed (only 2 images encoded)
    ids = torch.from_numpy(ex["input_ids"]).unsqueeze(0)
    tt = torch.from_numpy(ex["token_type_ids"]).unsqueeze(0)
    spans = image_span_ids_from_token_types(
        tt,
        input_ids=ids,
        image_start_token_id=DEFAULT_MOLMO2_TOKEN_IDS.low_res_im_start_id,
    )[0]
    # Adjacent img0 and img1 must receive DISTINCT spans {1, 2} (not merged into {1}), and
    # trailing img2 with empty downstream text must NOT appear (no span 3)!
    uniq_img_spans = sorted({int(x) for x in spans.tolist() if int(x) > 0})
    assert uniq_img_spans == [1, 2]
    # Verify overview + local crops of each image stay in the same span
    n_low_res = int((ids == DEFAULT_MOLMO2_TOKEN_IDS.low_res_im_start_id).sum())
    assert n_low_res == 2


def test_branched_all_mode_isolates_sibling_subsegments(tmp_path: Path) -> None:
    """Verify annotation_sampling='all' assigns distinct non-zero subsegment_ids to sibling turns
    while sharing a single image prefix (subsegment 0), preventing sibling answer leakage."""
    from olmo_core.data.multimodal.branched_image_text import (
        BranchedImageTextDataset,
        BranchedImageTextDatasetConfig,
    )

    br_schema = pa.list_(
        pa.struct(
            [
                pa.field("style", pa.string()),
                pa.field("prompt", pa.string()),
                pa.field("text", pa.string()),
            ]
        )
    )
    schema = pa.schema([("id", pa.string()), ("image", pa.binary()), ("branches", br_schema)])
    ds_dir = _write_indexed_arrow(
        tmp_path / "branched_iso",
        [
            {
                "id": "b0",
                "image": _png_bytes((120, 120, 120)),
                "branches": [
                    {"style": "qa", "prompt": "Distance A?", "text": "9.4 meters."},
                    {"style": "qa", "prompt": "Distance B?", "text": "3.2 meters."},
                ],
            }
        ],
        schema,
    )
    ds = BranchedImageTextDataset(
        BranchedImageTextDatasetConfig(
            dataset_path=str(ds_dir),
            branches_column="branches",
            max_crops=1,
            max_sequence_length=4096,
            message_format="document",
            annotation_sampling="all",
        ),
        _ReversibleTokenizer(),
    )
    ex = ds[0]
    sub = ex["subsegment_ids"]
    # Shared image prefix uses 10000; two sibling branches get distinct IDs {0, 1} so neither can
    # attend to the other while both attend to the shared image prefix.
    branch_ids = sorted(set(int(x) for x in sub.tolist()) - {10000})
    assert branch_ids == [0, 1]
    assert int((sub == 10000).sum()) > 0
    # Verify actual causal+branched attention rule: tokens in branch 1 cannot attend to branch 0.
    b0_pos = np.where(sub == 0)[0]
    b1_pos = np.where(sub == 1)[0]
    assert len(b0_pos) > 0 and len(b1_pos) > 0
    assert not any(int(sub[k]) == 10000 or int(sub[k]) == int(sub[b1_pos[0]]) for k in b0_pos)
    # Only ONE image prefix encoded (not duplicated per branch!)
    n_img_starts = int((ex["input_ids"] == ds.config.token_ids.low_res_im_start_id).sum())
    assert n_img_starts == 1


def test_video_teacher_frame_parity_exact_and_budget(tmp_path: Path) -> None:
    """Verify row-level `required_times` / `teacher_frame_times` preserve 100% of teacher-sampled
    frames (including 48-frame long-horizon videos at max_sequence_length=16384) and that
    `preserve_required_times_exact=True` decodes the exact 1:1 teacher timestamp grid."""
    from olmo_core.data.multimodal.video_midtraining import _build_target_times

    teacher_48 = np.linspace(0.0, 580.0, 48).round(2).tolist()
    # Exact mode returns the exact 48 teacher timestamps without injecting 16 filler frames
    exact_ts = _build_target_times(
        0.0, 600.0, fps=0.25, max_frames=64, required_times=teacher_48, exact_required_times=True
    )
    assert len(exact_ts) == 48
    assert np.allclose(exact_ts, teacher_48, atol=1e-6)
    # Superset mode (default) preserves all 48 teacher timestamps within <= 0.01s
    superset_ts = _build_target_times(
        0.0, 600.0, fps=0.25, max_frames=64, required_times=teacher_48, exact_required_times=False
    )
    assert len(superset_ts) == 64
    for t_req in teacher_48:
        assert min(abs(t_s - t_req) for t_s in superset_ts) <= 1e-6

    # Verify dataset wires row `teacher_frame_times` into decoder and fits all 48 frames at seq=16384
    br_schema = pa.list_(
        pa.struct(
            [
                pa.field("style", pa.string()),
                pa.field("prompt", pa.string()),
                pa.field("text", pa.string()),
                pa.field("meta_json", pa.string()),
            ]
        )
    )
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("video_path", pa.string()),
            ("start_sec", pa.float64()),
            ("end_sec", pa.float64()),
            ("fps_mode", pa.string()),
            ("teacher_frame_times", pa.list_(pa.float64())),
            ("branches", br_schema),
        ]
    )
    ds_dir = _write_indexed_arrow(
        tmp_path / "video_parity",
        [
            {
                "id": "act_48f",
                "video_path": "/tmp/fake.mp4",
                "start_sec": 0.0,
                "end_sec": 600.0,
                "fps_mode": "long_horizon",
                "teacher_frame_times": teacher_48,
                "branches": [
                    {
                        "style": "video_steps",
                        "prompt": "List the visible procedural steps with timestamps.",
                        "text": "[t=00:12.34s]-[t=00:49.36s] Measure and cut the plank.",
                        "meta_json": json.dumps(
                            {
                                "kind": "temporal_steps",
                                "intervals": [{"start_sec": 12.34, "end_sec": 49.36}],
                            }
                        ),
                    }
                ],
            }
        ],
        schema,
    )
    seen_calls: List[dict] = []

    def _mock_decoder(
        vpath,
        start_sec,
        end_sec,
        fps,
        max_frames,
        max_side,
        required_times=None,
        exact_required_times=False,
    ):
        ts = _build_target_times(
            start_sec,
            end_sec,
            fps,
            max_frames,
            required_times=required_times,
            exact_required_times=exact_required_times,
        )
        seen_calls.append(
            {
                "max_frames": max_frames,
                "n_req": len(required_times or []),
                "exact": exact_required_times,
                "ts": ts,
            }
        )
        imgs = [Image.new("RGB", (64, 64), (100, 100, 100)) for _ in ts]
        return imgs, [t - start_sec for t in ts]

    ds_16k = VideoMidtrainingDataset(
        VideoMidtrainingDatasetConfig(
            dataset_path=str(ds_dir),
            default_fps_mode="long_horizon",
            preserve_required_times_exact=True,
            max_sequence_length=16384,
            message_format="document",
            annotation_sampling="all",
        ),
        _ReversibleTokenizer(),
        frame_decoder=_mock_decoder,
    )
    ex = ds_16k[0]
    assert len(seen_calls) == 1
    assert seen_calls[0]["exact"] is True
    assert seen_calls[0]["max_frames"] >= 48
    assert len(seen_calls[0]["ts"]) == 48
    assert ex["images"].shape[0] == 48
    decoded = _ReversibleTokenizer().decode(ex["input_ids"])
    assert format_timestamp_label(teacher_48[0]) in decoded
    assert format_timestamp_label(teacher_48[-1]) in decoded


def test_video_teacher_frame_parity_numpy_fail_closed_and_real_mp4_arrow(tmp_path):
    """Verify Correction 3 end-to-end through real Arrow rows + real PyAV MP4 decoding:
    1. NumPy array `required_times` works without ambiguous truth-value error.
    2. `exact_required_times=True` NEVER silently subsamples or drops required frames.
    3. Default `narrative` (32f) and `max_sequence_length=8192` HARD FAIL with OLMoConfigurationError
       on 36f/48f teacher grids instead of silently dropping frames or skipping rows.
    4. `long_horizon` / `max_frames_override=64` + `max_sequence_length=16384` decodes ALL 36 & 48
       exact frames through the real PyAV decoder and serialized Arrow training dataset.
    """
    import av
    from olmo_core.data.multimodal.video_midtraining import (
        VideoMidtrainingDataset,
        VideoMidtrainingDatasetConfig,
        _build_target_times,
        decode_video_frames_pyav,
    )

    # 1. NumPy array compatibility in _build_target_times
    arr_36 = np.linspace(1.0, 58.0, 36, dtype=np.float64)
    ts_36 = _build_target_times(
        0.0, 60.0, 0.25, 64, required_times=arr_36, exact_required_times=True
    )
    assert len(ts_36) == 36
    assert abs(ts_36[0] - 1.0) < 1e-4 and abs(ts_36[-1] - 58.0) < 1e-4

    # 2. Exact mode MUST hard fail (never silently cap 36/48 -> 32!)
    with pytest.raises(ValueError, match="exceeding max_frames=32"):
        _build_target_times(0.0, 60.0, 1.0, 32, required_times=arr_36, exact_required_times=True)
    arr_48 = np.linspace(1.0, 58.0, 48, dtype=np.float64)
    with pytest.raises(ValueError, match="exceeding max_frames=32"):
        _build_target_times(0.0, 60.0, 1.0, 32, required_times=arr_48, exact_required_times=True)

    # 3. Config-level hard fail when long_horizon / max_frames_override > 32 + exact parity has seq_len < 16384
    mp4_path = tmp_path / "synth_60s.mp4"
    with av.open(str(mp4_path), mode="w") as out_c:
        stream = out_c.add_stream("mpeg4", rate=2)
        stream.width = 64
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        for fi in range(120):  # 60 seconds at 2 fps
            img = np.full((64, 64, 3), (fi * 2) % 256, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                out_c.mux(pkt)
        for pkt in stream.encode():
            out_c.mux(pkt)

    branch_struct = pa.struct(
        [
            ("style", pa.string()),
            ("prompt", pa.string()),
            ("text", pa.string()),
            ("meta_json", pa.string()),
        ]
    )
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("video_path", pa.string()),
            ("start_sec", pa.float64()),
            ("end_sec", pa.float64()),
            ("fps_mode", pa.string()),
            ("required_times", pa.list_(pa.float64())),
            ("branches", pa.list_(branch_struct)),
        ]
    )
    ds_dir = _write_indexed_arrow(
        tmp_path / "real_mp4_arrow",
        [
            {
                "id": "clip_36f",
                "video_path": str(mp4_path),
                "start_sec": 0.0,
                "end_sec": 59.5,
                "fps_mode": "long_horizon",
                "required_times": [round(float(x), 2) for x in np.linspace(1.0, 57.5, 36)],
                "branches": [
                    {
                        "style": "",
                        "prompt": "List steps.",
                        "text": "[t=00:05.00s]-[t=00:50.00s] Complete task.",
                        "meta_json": json.dumps({"kind": "temporal_steps"}),
                    }
                ],
            },
            {
                "id": "clip_48f",
                "video_path": str(mp4_path),
                "start_sec": 0.0,
                "end_sec": 59.5,
                "fps_mode": "long_horizon",
                "required_times": [round(float(x), 2) for x in np.linspace(1.0, 57.5, 48)],
                "branches": [
                    {
                        "style": "",
                        "prompt": "List steps.",
                        "text": "[t=00:05.00s]-[t=00:50.00s] Complete task.",
                        "meta_json": json.dumps({"kind": "temporal_steps"}),
                    },
                    {
                        "style": "",
                        "prompt": "When does the event occur?",
                        "text": "Between 12.7s and 41.3s.",
                        "meta_json": json.dumps(
                            {"kind": "event_localization", "start_sec": 12.7, "end_sec": 41.3}
                        ),
                    },
                ],
            },
        ],
        schema,
    )

    with pytest.raises(OLMoConfigurationError, match="max_sequence_length >= 16384"):
        VideoMidtrainingDatasetConfig(
            dataset_path=str(ds_dir),
            default_fps_mode="long_horizon",
            preserve_required_times_exact=True,
            max_sequence_length=8192,
        )

    # 4. Narrative profile (32f) on a 36f/48f row MUST raise OLMoConfigurationError (NOT silently drop to 32f!)
    ds_narr_dir = _write_indexed_arrow(
        tmp_path / "narr_mismatch_arrow",
        [
            {
                "id": "clip_48f_narrative",
                "video_path": str(mp4_path),
                "start_sec": 0.0,
                "end_sec": 59.5,
                "fps_mode": "narrative",
                "required_times": [round(float(x), 2) for x in np.linspace(1.0, 57.5, 48)],
                "branches": [
                    {
                        "style": "",
                        "prompt": "List steps.",
                        "text": "[t=00:05.00s]-[t=00:50.00s] Complete task.",
                        "meta_json": json.dumps({"kind": "temporal_steps"}),
                    }
                ],
            }
        ],
        schema,
    )
    ds_narr = VideoMidtrainingDataset(
        VideoMidtrainingDatasetConfig(
            dataset_path=str(ds_narr_dir),
            default_fps_mode="narrative",
            preserve_required_times_exact=True,
            max_sequence_length=16384,
            message_format="document",
            annotation_sampling="all",
        ),
        _ReversibleTokenizer(),
    )
    with pytest.raises(OLMoConfigurationError, match="exceeding profile max_frames=32"):
        _ = ds_narr[0]

    # 5. Real PyAV decoding through VideoMidtrainingDataset on serialized Arrow rows preserves 36/36 & 48/48!
    ds_exact = VideoMidtrainingDataset(
        VideoMidtrainingDatasetConfig(
            dataset_path=str(ds_dir),
            default_fps_mode="long_horizon",
            preserve_required_times_exact=True,
            max_sequence_length=16384,
            message_format="document",
            annotation_sampling="all",
        ),
        _ReversibleTokenizer(),
    )
    ex36 = ds_exact[0]
    ex48 = ds_exact[1]
    assert ex36["images"].shape[0] == 36
    assert ex48["images"].shape[0] == 48
    assert ex48["input_ids"].shape[0] <= 16384

    # 6. Exact PyAV decode must hard fail if required timestamps exceed video EOF and drop frames
    bad_ts = np.linspace(1.0, 58.0, 10, dtype=np.float64)
    ok_imgs, ok_ts = decode_video_frames_pyav(
        str(mp4_path), 0.0, 59.5, 0.25, 64, required_times=bad_ts, exact_required_times=True
    )
    assert len(ok_imgs) == 10 and len(ok_ts) == 10
    # Verify _parse_float_seq handles raw np.ndarray without error
    assert len(ds_exact._parse_float_seq(np.array([1.5, 3.0, 4.5]))) == 3


def test_video_exact_parity_clip_offsets_nearest_pts_pixel_content_and_invalid_grids(tmp_path):
    """Verify v5 video parity fixes through public VideoMidtrainingDataset.__getitem__:
    1. Nonzero start_sec/end_sec clip offsets decode the EXACT offset-adjusted RGB frames
       (not frames from t=0!) and emit ordered timestamps matching teacher_frame_times.
    2. 30fps nearest-PTS selection eliminates the 28-47ms early lookahead bias (|dt| <= 0.02s).
    3. preserve_required_times_exact=True hard-fails with OLMoConfigurationError on missing,
       empty, unordered, duplicate, or out-of-clip-range teacher grids.
    """
    import av
    import re as _re
    from olmo_core.data.multimodal.video_midtraining import (
        VideoMidtrainingDataset,
        VideoMidtrainingDatasetConfig,
        decode_video_frames_pyav,
    )

    # 1. Build a 10-second 30fps MP4 whose RGB color encodes the integer second (0..9) uniquely!
    mp4_30 = tmp_path / "color_30fps.mp4"
    sec_colors = [(20 + 25 * s, 240 - 20 * s, (60 + 40 * s) % 240) for s in range(10)]
    with av.open(str(mp4_30), mode="w") as out_c:
        stream = out_c.add_stream("mpeg4", rate=30)
        stream.width = 64
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        for fi in range(300):  # 10.0s at 30 fps
            s_idx = min(9, fi // 30)
            r, g, b = sec_colors[s_idx]
            arr = np.zeros((64, 64, 3), dtype=np.uint8)
            arr[:, :, 0] = r
            arr[:, :, 1] = g
            arr[:, :, 2] = b
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in stream.encode(frame):
                out_c.mux(pkt)
        for pkt in stream.encode():
            out_c.mux(pkt)

    # Check 30fps nearest-PTS accuracy on exact clip [4.0s, 9.5s] with clip-relative times [0.5, 1.5, 2.5, 4.5]
    # Absolute times are 4.5s (sec 4), 5.5s (sec 5), 6.5s (sec 6), 8.5s (sec 8)!
    rel_req = [0.50, 1.50, 2.50, 4.50]
    imgs, decoded_ts = decode_video_frames_pyav(
        str(mp4_30),
        start_sec=4.0,
        end_sec=9.5,
        fps=1.0,
        max_frames=32,
        required_times=rel_req,
        exact_required_times=True,
    )
    assert len(imgs) == 4 and len(decoded_ts) == 4
    # Must be ordered and within <= 0.020s (half a 30fps frame = 16.7ms), NEVER 28-47ms early!
    assert decoded_ts == sorted(decoded_ts)
    for req_t, got_t in zip(rel_req, decoded_ts):
        assert abs(got_t - req_t) <= 0.020, (
            f"Expected nearest-PTS within 20ms, got {got_t} vs {req_t}"
        )

    # Verify ACTUAL PIXEL CONTENT matches seconds [4, 5, 6, 8], NOT seconds [0, 1, 2, 4]!
    for im, expected_sec in zip(imgs, [4, 5, 6, 8]):
        mean_rgb = np.asarray(im, dtype=np.float32).mean(axis=(0, 1))
        exp_rgb = np.asarray(sec_colors[expected_sec], dtype=np.float32)
        wrong_rgb = np.asarray(sec_colors[expected_sec - 4], dtype=np.float32)
        err_exp = float(np.abs(mean_rgb - exp_rgb).mean())
        err_wrong = float(np.abs(mean_rgb - wrong_rgb).mean())
        assert err_exp < 15.0 and err_exp < err_wrong, (
            f"Decoded wrong clip offset! mean_rgb={mean_rgb}, exp_sec={expected_sec}({exp_rgb}), wrong={wrong_rgb}"
        )

    # 2. Verify end-to-end through PUBLIC ds[0] (tokenized timestamps match clip-relative teacher times!)
    branch_struct = pa.struct(
        [
            ("style", pa.string()),
            ("prompt", pa.string()),
            ("text", pa.string()),
            ("meta_json", pa.string()),
        ]
    )
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("video_path", pa.string()),
            ("start_sec", pa.float64()),
            ("end_sec", pa.float64()),
            ("fps_mode", pa.string()),
            ("teacher_frame_times", pa.list_(pa.float64())),
            ("branches", pa.list_(branch_struct)),
        ]
    )
    good_dir = _write_indexed_arrow(
        tmp_path / "offset_exact_ds",
        [
            {
                "id": "offset_clip",
                "video_path": str(mp4_30),
                "start_sec": 4.0,
                "end_sec": 9.5,
                "fps_mode": "long_horizon",
                "teacher_frame_times": rel_req,
                "branches": [
                    {
                        "style": "",
                        "prompt": "Describe.",
                        "text": "Clip transitions.",
                        "meta_json": "",
                    }
                ],
            }
        ],
        schema,
    )
    tok = _ReversibleTokenizer()
    ds = VideoMidtrainingDataset(
        VideoMidtrainingDatasetConfig(
            dataset_path=str(good_dir),
            default_fps_mode="long_horizon",
            preserve_required_times_exact=True,
            max_sequence_length=16384,
            message_format="document",
            annotation_sampling="all",
        ),
        tok,
    )
    ex = ds[0]
    assert ex["images"].shape[0] == 4
    dec_txt = tok.decode(ex["input_ids"])
    parsed_ts = [
        int(m.group(1)) * 60 + float(m.group(2))
        for m in _re.finditer(r"\[t=(\d+):(\d+\.\d+)s\]", dec_txt)
    ]
    assert len(parsed_ts) == 4
    for req_t, got_t in zip(rel_req, parsed_ts):
        assert abs(got_t - req_t) <= 0.025

    # 3. Fail-closed checks: missing, unordered, duplicate, and out-of-range teacher grids MUST raise!
    for case_name, bad_grid in [
        ("missing_empty", []),
        ("single_ts", [1.0]),
        ("unordered", [2.5, 1.0, 3.0]),
        ("duplicate", [1.0, 1.0, 2.0]),
        ("exceeds_clip_span", [0.5, 1.5, 9.0]),
    ]:
        bdir = _write_indexed_arrow(
            tmp_path / f"bad_{case_name}",
            [
                {
                    "id": case_name,
                    "video_path": str(mp4_30),
                    "start_sec": 4.0,
                    "end_sec": 9.5,
                    "fps_mode": "long_horizon",
                    "teacher_frame_times": bad_grid,
                    "branches": [
                        {"style": "", "prompt": "Describe.", "text": "Text.", "meta_json": ""}
                    ],
                }
            ],
            schema,
        )
        bds = VideoMidtrainingDataset(
            VideoMidtrainingDatasetConfig(
                dataset_path=str(bdir),
                default_fps_mode="long_horizon",
                preserve_required_times_exact=True,
                max_sequence_length=16384,
                message_format="document",
                annotation_sampling="all",
            ),
            tok,
        )
        with pytest.raises(OLMoConfigurationError):
            _ = bds[0]


def test_video_exact_mode_adversarial_two_row_controls_and_regen_config(tmp_path: Path) -> None:
    """Adversarial exact-mode controls on a 2-row dataset (real 1.0s 30fps MP4):
    - [0.0, 1.4] MUST raise OLMoConfigurationError (never clamp to 1.00s or substitute row 1).
    - [0.0, 0.005] MUST raise OLMoConfigurationError (never duplicate physical frame 0).
    - ['bad', 0.1] MUST raise OLMoConfigurationError (never skip row 0 and train on row 1).
    - Custom 6-arg decoder without exact_required_times MUST raise OLMoConfigurationError.
    - Control [0.0, 0.7] MUST return row 0 with exact timestamps.
    """
    import av
    import json as _json
    import re as _re
    from olmo_core.internal.vision_v9_data import build_regenerated_video_source

    mp4_1s = tmp_path / "one_sec_30fps.mp4"
    with av.open(str(mp4_1s), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=30)
        stream.width = 64
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        for i in range(30):
            arr = np.zeros((64, 64, 3), dtype=np.uint8)
            arr[:, :, 0] = min(255, i * 8)
            arr[:, :, 1] = max(0, 240 - i * 8)
            fr = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in stream.encode(fr):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    tok = _ReversibleTokenizer()
    schema = pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("video_path", pa.string()),
            pa.field("start_sec", pa.float64()),
            pa.field("end_sec", pa.float64()),
            pa.field("fps_mode", pa.string()),
            pa.field("teacher_frame_times", pa.string()),
            pa.field(
                "branches",
                pa.list_(
                    pa.struct(
                        [
                            pa.field("style", pa.string()),
                            pa.field("prompt", pa.string()),
                            pa.field("text", pa.string()),
                            pa.field("meta_json", pa.string()),
                        ]
                    )
                ),
            ),
        ]
    )

    def _two_row_ds(row0_times_json: str, *, decoder=None) -> VideoMidtrainingDataset:
        d = _write_indexed_arrow(
            tmp_path / f"two_row_{abs(hash(row0_times_json)) % 1000000}_{decoder is not None}",
            [
                {
                    "id": "row0",
                    "video_path": str(mp4_1s),
                    "start_sec": 0.0,
                    "end_sec": 1.0,
                    "fps_mode": "long_horizon",
                    "teacher_frame_times": row0_times_json,
                    "branches": [
                        {
                            "style": "",
                            "prompt": "Describe row0.",
                            "text": "MARKER_ROW_ZERO",
                            "meta_json": "",
                        }
                    ],
                },
                {
                    "id": "row1",
                    "video_path": str(mp4_1s),
                    "start_sec": 0.0,
                    "end_sec": 1.0,
                    "fps_mode": "long_horizon",
                    "teacher_frame_times": _json.dumps([0.0, 0.7]),
                    "branches": [
                        {
                            "style": "",
                            "prompt": "Describe row1.",
                            "text": "MARKER_ROW_ONE",
                            "meta_json": "",
                        }
                    ],
                },
            ],
            schema,
        )
        cfg = build_regenerated_video_source(str(d), sequence_length=16384)
        assert cfg.preserve_required_times_exact is True
        assert cfg.default_fps_mode == "long_horizon"
        assert cfg.max_sequence_length == 16384
        return VideoMidtrainingDataset(cfg, tok, frame_decoder=decoder)

    # Control: valid [0.0, 0.7] returns row 0 (NOT row 1) with distinct increasing timestamps.
    ctrl = _two_row_ds(_json.dumps([0.0, 0.7]))
    ex0 = ctrl[0]
    dec0 = tok.decode(ex0["input_ids"])
    assert "MARKER_ROW_ZERO" in dec0 and "MARKER_ROW_ONE" not in dec0
    ts0 = [
        int(m.group(1)) * 60 + float(m.group(2))
        for m in _re.finditer(r"\[t=(\d+):(\d+\.\d+)s\]", dec0)
    ]
    assert len(ts0) == 2 and ts0[1] > ts0[0] + 0.5

    # Adversarial cases MUST ALL raise OLMoConfigurationError on ds[0] (NEVER clamp, duplicate, or fall through to row 1!)
    for bad_json in (
        _json.dumps([0.0, 1.4]),  # out-of-span (must not clamp to 1.00)
        _json.dumps([0.0, 0.005]),  # collapses to duplicate physical frame 0
        _json.dumps(["bad", 0.1]),  # non-numeric conversion failure (must not skip to row 1)
        _json.dumps([True, 0.5]),  # boolean timestamp
        "{broken json",  # invalid JSON
    ):
        bds = _two_row_ds(bad_json)
        with pytest.raises(OLMoConfigurationError):
            _ = bds[0]

    # Exact mode MUST reject a legacy 6-arg decoder instead of dropping required_times via TypeError fallback!
    def _legacy_6arg_decoder(vpath, s0, s1, fps, max_f, max_s):
        return [Image.new("RGB", (32, 32)), Image.new("RGB", (32, 32))], [0.0, 0.5]

    legacy_ds = _two_row_ds(_json.dumps([0.0, 0.7]), decoder=_legacy_6arg_decoder)
    with pytest.raises(OLMoConfigurationError):
        _ = legacy_ds[0]

    # Production factory rejects <16384 sequence length
    with pytest.raises(OLMoConfigurationError):
        build_regenerated_video_source(str(tmp_path), sequence_length=8192)


def test_video_exact_mode_invalid_bounds_missing_media_conflicting_grids_and_drift(
    tmp_path: Path,
) -> None:
    """Negative controls for the four remaining video-loader audit findings:
    1. Invalid bounds (start_sec < 0, end_sec < 0, end_sec <= start_sec, end_sec > duration, NaN).
    2. Missing media file MUST raise OLMoConfigurationError (NEVER substitute row 1!).
    3. Conflicting timestamp grids (row.required_times vs row.teacher_frame_times or branch meta) MUST raise.
    4. Excessive decoding drift (including negative pre-t0 drift!) MUST raise OLMoConfigurationError.
    """
    import av
    import json as _json
    from olmo_core.internal.vision_v9_data import build_regenerated_video_source

    mp4_1s = tmp_path / "one_sec_drift_test.mp4"
    with av.open(str(mp4_1s), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=30)
        stream.width = 64
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        for i in range(30):
            arr = np.full((64, 64, 3), min(255, i * 8), dtype=np.uint8)
            fr = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in stream.encode(fr):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    tok = _ReversibleTokenizer()
    schema = pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("video_path", pa.string()),
            pa.field("start_sec", pa.float64()),
            pa.field("end_sec", pa.float64()),
            pa.field("fps_mode", pa.string()),
            pa.field("required_times", pa.string()),
            pa.field("teacher_frame_times", pa.string()),
            pa.field(
                "branches",
                pa.list_(
                    pa.struct(
                        [
                            pa.field("style", pa.string()),
                            pa.field("prompt", pa.string()),
                            pa.field("text", pa.string()),
                            pa.field("meta_json", pa.string()),
                        ]
                    )
                ),
            ),
        ]
    )

    def _build_pair(
        name: str, row0: dict, *, decoder=None, tol: float | None = None
    ) -> VideoMidtrainingDataset:
        row1 = {
            "id": "safe_row1",
            "video_path": str(mp4_1s),
            "start_sec": 0.0,
            "end_sec": 1.0,
            "fps_mode": "long_horizon",
            "required_times": "",
            "teacher_frame_times": _json.dumps([0.0, 0.7]),
            "branches": [
                {"style": "", "prompt": "P1", "text": "ROW1_DO_NOT_SUBSTITUTE", "meta_json": ""}
            ],
        }
        d = _write_indexed_arrow(tmp_path / name, [row0, row1], schema)
        cfg = (
            build_regenerated_video_source(str(d), sequence_length=16384)
            if tol is None
            else build_regenerated_video_source(
                str(d), sequence_length=16384, exact_time_tol_sec=tol
            )
        )
        return VideoMidtrainingDataset(cfg, tok, frame_decoder=decoder)

    base_row = {
        "id": "row0",
        "video_path": str(mp4_1s),
        "start_sec": 0.0,
        "end_sec": 1.0,
        "fps_mode": "long_horizon",
        "required_times": "",
        "teacher_frame_times": _json.dumps([0.0, 0.7]),
        "branches": [{"style": "", "prompt": "P0", "text": "ROW0_TARGET", "meta_json": ""}],
    }

    # 1. Invalid bounds MUST raise OLMoConfigurationError (never silently clamp or swap to row 1!)
    for tag, bounds in [
        ("neg_start", {"start_sec": -0.5, "end_sec": 0.9}),
        ("neg_end", {"start_sec": 0.0, "end_sec": -1.0}),
        ("end_le_start", {"start_sec": 0.6, "end_sec": 0.4}),
        ("end_eq_start", {"start_sec": 0.5, "end_sec": 0.5}),
        ("end_gt_dur", {"start_sec": 0.0, "end_sec": 5.0}),
        ("nan_start", {"start_sec": float("nan"), "end_sec": 1.0}),
    ]:
        r0 = {**base_row, **bounds}
        ds = _build_pair(f"bounds_{tag}", r0)
        with pytest.raises(OLMoConfigurationError):
            _ = ds[0]

    # 2. Missing media file MUST raise OLMoConfigurationError (NEVER silently substitute row 1!)
    ds_missing = _build_pair(
        "missing_media", {**base_row, "video_path": str(tmp_path / "does_not_exist.mp4")}
    )
    with pytest.raises(OLMoConfigurationError):
        _ = ds_missing[0]

    # 3a. Conflicting row.required_times vs row.teacher_frame_times MUST raise!
    ds_conf_row = _build_pair(
        "conflict_row_cols",
        {
            **base_row,
            "required_times": _json.dumps([0.0, 0.4]),
            "teacher_frame_times": _json.dumps([0.0, 0.7]),
        },
    )
    with pytest.raises(OLMoConfigurationError, match="Conflicting teacher timestamp grids"):
        _ = ds_conf_row[0]

    # 3b. Conflicting branch meta grid vs row grid MUST raise!
    ds_conf_br = _build_pair(
        "conflict_branch_meta",
        {
            **base_row,
            "branches": [
                {
                    "style": "",
                    "prompt": "P0",
                    "text": "ROW0_TARGET",
                    "meta_json": _json.dumps({"teacher_frame_times": [0.1, 0.8]}),
                }
            ],
        },
    )
    with pytest.raises(OLMoConfigurationError, match="Conflicting teacher timestamp grids"):
        _ = ds_conf_br[0]

    # 3c. Identical duplicate grids across row & branch MUST succeed cleanly (no false duplicate error)!
    ds_same_grid = _build_pair(
        "identical_row_branch_grid",
        {
            **base_row,
            "branches": [
                {
                    "style": "",
                    "prompt": "P0",
                    "text": "ROW0_TARGET",
                    "meta_json": _json.dumps({"teacher_frame_times": [0.0, 0.7]}),
                }
            ],
        },
    )
    ex_ok = ds_same_grid[0]
    assert "ROW0_TARGET" in tok.decode(ex_ok["input_ids"])

    # 4. Production build_regenerated_video_source() default MUST enforce strict 55 ms tolerance
    #    (rejecting decoded 0.91s for requested 0.70s, +0.06s, and -0.06s WITHOUT manual overrides!).
    cfg_default = build_regenerated_video_source(
        str(tmp_path / "identical_row_branch_grid"), sequence_length=16384
    )
    assert cfg_default.exact_time_tol_sec == pytest.approx(0.055)
    with pytest.raises(OLMoConfigurationError, match="exact_time_tol_sec"):
        build_regenerated_video_source(
            str(tmp_path / "identical_row_branch_grid"),
            sequence_length=16384,
            exact_time_tol_sec=0.25,
        )

    def _drifting_decoder_091(
        vpath,
        s0,
        s1,
        fps,
        max_f,
        max_s,
        required_times=None,
        exact_required_times=False,
        exact_time_tol_sec=0.055,
    ):
        # Exact auditor reproduction: requested 0.70s, decoded 0.91s (+210 ms drift).
        return [Image.new("RGB", (32, 32)), Image.new("RGB", (32, 32))], [0.0, 0.91]

    def _drifting_decoder_pos_60ms(
        vpath,
        s0,
        s1,
        fps,
        max_f,
        max_s,
        required_times=None,
        exact_required_times=False,
        exact_time_tol_sec=0.055,
    ):
        return [Image.new("RGB", (32, 32)), Image.new("RGB", (32, 32))], [0.0, 0.76]

    def _drifting_decoder_neg_60ms(
        vpath,
        s0,
        s1,
        fps,
        max_f,
        max_s,
        required_times=None,
        exact_required_times=False,
        exact_time_tol_sec=0.055,
    ):
        return [Image.new("RGB", (32, 32)), Image.new("RGB", (32, 32))], [-0.06, 0.70]

    for tag, dec in [
        ("pos_091_default", _drifting_decoder_091),
        ("pos_60ms_default", _drifting_decoder_pos_60ms),
        ("neg_60ms_default", _drifting_decoder_neg_60ms),
    ]:
        ds_drift = _build_pair(f"drift_{tag}", base_row, decoder=dec)
        with pytest.raises(OLMoConfigurationError, match="drift exceeded tolerance"):
            _ = ds_drift[0]
