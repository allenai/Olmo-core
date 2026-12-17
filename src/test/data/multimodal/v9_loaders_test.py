"""Unit tests for v9 reusable multimodal loaders and 2D box grounding helpers."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pyarrow as pa
import pytest
from PIL import Image

from olmo_core.data.multimodal.branched_image_text import (
    BranchedImageTextDataset,
    BranchedImageTextDatasetConfig,
)
from olmo_core.data.multimodal.collator import MultimodalCollator, MultimodalCollatorConfig
from olmo_core.data.multimodal.dataset_compat import write_batch_index
from olmo_core.data.multimodal.grounding import (
    COORD_FORMATS,
    boxes_answer,
    format_boxes_tag,
    parse_boxes_tag,
)
from olmo_core.data.multimodal.interleaved_image_text import (
    InterleavedImageTextDataset,
    InterleavedImageTextDatasetConfig,
)
from olmo_core.data.multimodal.multi_region_grounding import (
    MultiRegionGroundingDataset,
    MultiRegionGroundingDatasetConfig,
)
from olmo_core.data.multimodal.video_midtraining import (
    VideoMidtrainingDataset,
    VideoMidtrainingDatasetConfig,
    format_timestamp_label,
)


class _DummyTokenizer:
    """Minimal byte-level tokenizer supporting special Molmo2 / coord tokens for CPU unit tests."""

    def __init__(self) -> None:
        self.eos_token_id = 100257
        self.pad_token_id = 100277
        self._special = {
            "<|im_start|>": 100264,
            "<|im_end|>": 100265,
            **{f"<|coord_{d}|>": 100284 + d for d in range(10)},
        }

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
                out.append(32 + (ord(text[i]) % 900))
                i += 1
        return out


def _png_bytes(color: Tuple[int, int, int] = (80, 140, 200), size: Tuple[int, int] = (96, 64)) -> bytes:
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
# 1. 2D box grounding round-trip across all 3 coord formats
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("coord_format", COORD_FORMATS)
def test_boxes_tag_round_trip(coord_format: str) -> None:
    boxes = [(0.123, 0.456, 0.789, 0.901), (0.010, 0.020, 0.300, 0.400)]
    tag = format_boxes_tag(boxes, "table", coord_format=coord_format)
    assert tag.startswith('<boxes coords="1 ')
    assert tag.endswith('">table</boxes>')
    parsed = parse_boxes_tag(tag)
    assert len(parsed) == 1
    img_idx, rec = parsed[0]
    assert img_idx == 1
    assert len(rec) == 2
    expected_sorted = sorted(boxes)
    for got, exp in zip(rec, expected_sorted):
        assert np.allclose(got, exp, atol=0.002)
    assert boxes_answer([], "table", coord_format=coord_format) == "There are none."


# ---------------------------------------------------------------------------
# 2. BranchedImageTextDataset optional per-branch prompt support
# ---------------------------------------------------------------------------


def test_branched_image_text_optional_prompt(tmp_path: Path) -> None:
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
        tmp_path / "prompted_branches",
        [
            {
                "id": "r0",
                "image": _png_bytes(),
                "branches": [
                    {
                        "style": "doc_layout",
                        "prompt": "Locate all Table regions on this document page.",
                        "text": "[100, 200, 900, 600]",
                    },
                    {
                        "style": "doc_region_ocr",
                        "prompt": "",
                        "text": "Quarterly revenue summary",
                    },
                ],
            }
        ],
        schema,
    )
    tok = _DummyTokenizer()
    cfg = BranchedImageTextDatasetConfig(
        dataset_path=str(ds_dir),
        branches_column="branches",
        max_crops=2,
        max_sequence_length=2048,
        message_format="document",
        annotation_sampling="sequence",
        loss_token_weighting="none",
    )
    ds = BranchedImageTextDataset(cfg, tok)
    ex = ds[0]
    assert ex["loss_masks"].sum() > 0
    assert ex["images"].shape[0] >= 1


# ---------------------------------------------------------------------------
# 3. MultiRegionGroundingDataset (boxes, GUI, points, region captions, epoch cap)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("coord_format", COORD_FORMATS)
def test_multi_region_grounding_dataset(tmp_path: Path, coord_format: str) -> None:
    img_file = tmp_path / "sample.png"
    img_file.write_bytes(_png_bytes((120, 40, 180)))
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
    schema = pa.schema([("id", pa.string()), ("image", pa.string()), ("regions", region_type)])
    regions = [
        {
            "task": "box",
            "label": f"object_{k}",
            "boxes": [[0.1 * (k % 5), 0.1, 0.1 * (k % 5) + 0.2, 0.5]],
            "points": [],
            "prompt": "",
            "text": "",
        }
        for k in range(12)
    ] + [
        {
            "task": "gui_box",
            "label": "Submit button",
            "boxes": [[0.4, 0.8, 0.6, 0.9]],
            "points": [],
            "prompt": "",
            "text": "",
        },
        {
            "task": "region_caption",
            "label": "a red mug on the wooden desk",
            "boxes": [[0.2, 0.3, 0.4, 0.6]],
            "points": [],
            "prompt": "",
            "text": "",
        },
        {
            "task": "point",
            "label": "empty space on table",
            "boxes": [],
            "points": [[0.55, 0.42]],
            "prompt": "",
            "text": "",
        },
    ]
    ds_dir = _write_indexed_arrow(
        tmp_path / f"regions_{coord_format}",
        [{"id": "img0", "image": str(img_file), "regions": regions}],
        schema,
    )
    tok = _DummyTokenizer()
    cfg = MultiRegionGroundingDatasetConfig(
        dataset_path=str(ds_dir),
        max_crops=2,
        max_sequence_length=4096,
        max_regions_per_image=4,
        coord_format=coord_format,
        gui_emit_center_point=True,
        reverse_region_caption_prob=0.3,
        message_format="document",
        annotation_sampling="sequence",
        loss_token_weighting="none",
    )
    ds = MultiRegionGroundingDataset(cfg, tok)
    ds.set_epoch(0)
    ex_ep0 = ds[0]
    ds.set_epoch(1)
    ex_ep1 = ds[0]
    assert ex_ep0["loss_masks"].sum() > 0
    assert ex_ep1["loss_masks"].sum() > 0
    # Epoch-seeded subsampling of 4 out of 15 regions should produce different sequences across epochs
    assert not np.array_equal(ex_ep0["input_ids"], ex_ep1["input_ids"])

    # Verify MultimodalCollator batches cleanly
    collator = MultimodalCollatorConfig(pad_token_id=tok.pad_token_id).build()
    batch = collator([ex_ep0, ex_ep1])
    assert batch["input_ids"].shape[0] == 2


# ---------------------------------------------------------------------------
# 4. InterleavedImageTextDataset (interleaved docs + multi-image branched)
# ---------------------------------------------------------------------------


def test_interleaved_image_text_document_mode(tmp_path: Path) -> None:
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("images", pa.list_(pa.binary())),
            ("segments", pa.list_(pa.string())),
        ]
    )
    ds_dir = _write_indexed_arrow(
        tmp_path / "interleaved",
        [
            {
                "id": "doc0",
                "images": [_png_bytes((200, 50, 50)), _png_bytes((50, 200, 50))],
                "segments": [
                    "Introduction paragraph describing the experiment.",
                    "Here we compare the two plots shown above.",
                    "Concluding remarks summarizing all findings.",
                ],
            }
        ],
        schema,
    )
    tok = _DummyTokenizer()
    cfg = InterleavedImageTextDatasetConfig(
        dataset_path=str(ds_dir),
        max_images=4,
        max_crops_per_image=2,
        max_total_crops=8,
        max_sequence_length=4096,
    )
    ds = InterleavedImageTextDataset(cfg, tok)
    ex = ds[0]
    assert ex["images"].shape[0] >= 2
    assert ex["loss_masks"].sum() > 0
    # Verify image patch positions never receive text loss
    img_positions = ex["token_type_ids"] == 1
    assert img_positions.sum() > 0
    # Shifted loss_masks[i] applies to predicting labels[i] = input_ids[i+1]; check targets that are image tokens have 0 loss
    img_target_mask = np.isin(ex["labels"], np.unique(ex["input_ids"][img_positions]))
    assert np.all(ex["loss_masks"][img_target_mask] == 0.0)


def test_interleaved_multi_image_branches_mode(tmp_path: Path) -> None:
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("images", pa.list_(pa.binary())),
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
        tmp_path / "mi_branches",
        [
            {
                "id": "vst0",
                "images": [_png_bytes((10, 20, 30)), _png_bytes((30, 20, 10))],
                "branches": [
                    {
                        "style": "spatial_correspondence",
                        "prompt": "Which point in Image 2 corresponds to the chair corner in Image 1?",
                        "text": "The highlighted corner on the left side of the desk.",
                    }
                ],
            }
        ],
        schema,
    )
    tok = _DummyTokenizer()
    cfg = InterleavedImageTextDatasetConfig(
        dataset_path=str(ds_dir),
        segments_column=None,
        branches_column="branches",
        max_images=4,
        max_crops_per_image=2,
        max_total_crops=8,
        max_sequence_length=4096,
    )
    ds = InterleavedImageTextDataset(cfg, tok)
    ex = ds[0]
    assert ex["images"].shape[0] >= 2
    assert ex["loss_masks"].sum() > 0


# ---------------------------------------------------------------------------
# 5. VideoMidtrainingDataset (adaptive FPS, timestamps, shared video prefix)
# ---------------------------------------------------------------------------


def test_video_midtraining_dataset(tmp_path: Path) -> None:
    assert format_timestamp_label(2.25) == "[t=00:02.25s]"
    assert format_timestamp_label(125.5) == "[t=02:05.50s]"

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
        tmp_path / "video_manifest",
        [
            {
                "id": "vid0",
                "video_path": "/fake/video0.mp4",
                "start_sec": 1.0,
                "end_sec": 5.0,
                "fps_mode": "high_motion",
                "branches": [
                    {
                        "style": "video_caption",
                        "prompt": "Describe the action in this video clip.",
                        "text": "A person picks up a ceramic cup and places it on the shelf.",
                    },
                    {
                        "style": "video_point",
                        "prompt": "When does the cup touch the shelf?",
                        "text": "At [t=00:03.50s] on the upper shelf.",
                    },
                ],
            }
        ],
        schema,
    )

    seen_calls = []

    def _mock_decoder(vpath: str, s: float, e: float, fps: float, max_f: int, max_side: int):
        seen_calls.append((vpath, s, e, fps, max_f))
        frames = [Image.new("RGB", (64, 64), (i * 40, 100, 150)) for i in range(4)]
        ts = [0.0, 1.0, 2.0, 3.0]
        return frames, ts

    tok = _DummyTokenizer()
    cfg = VideoMidtrainingDatasetConfig(
        dataset_path=str(ds_dir),
        frame_max_crops=1,
        max_sequence_length=4096,
        message_format="document",
        annotation_sampling="sequence",
        loss_token_weighting="none",
    )
    ds = VideoMidtrainingDataset(cfg, tok, frame_decoder=_mock_decoder)
    ex = ds[0]
    assert seen_calls == [("/fake/video0.mp4", 1.0, 5.0, 2.0, 32)]
    assert ex["images"].shape[0] >= 4  # 4 frames (global + tile crops)
    assert ex["loss_masks"].sum() > 0

    collator = MultimodalCollatorConfig(pad_token_id=tok.pad_token_id).build()
    batch = collator([ex])
    assert batch["input_ids"].shape[0] == 1
