import re
import struct
import sys
import threading
from collections import defaultdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from olmo_core.data import NumpyFSLDataset
from olmo_core.data._tokpack import (
    _CACHE_LOCK,
    _LOCAL_CACHE,
    _REMOTE_CACHE,
    is_tpk_path,
)
from olmo_core.data.utils import get_array_byte_size

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def _clear_tpk_caches() -> None:
    with _CACHE_LOCK:
        _REMOTE_CACHE.clear()
        _LOCAL_CACHE.clear()


def _make_compressible_tokens(num_tokens: int, dtype: np.dtype, vocab_size: int) -> np.ndarray:
    rng = np.random.default_rng(12345)
    # Mix repeated phrases with light variation so tokpack compresses substantially.
    base = rng.integers(1, min(vocab_size, 512), size=128, dtype=dtype)
    reps = (num_tokens + len(base) - 1) // len(base)
    arr = np.tile(base, reps)[:num_tokens].copy()
    return arr


def _write_npy(path: Path, arr: np.ndarray) -> None:
    mm = np.memmap(path, mode="w+", dtype=arr.dtype, shape=arr.shape)
    mm[:] = arr
    mm.flush()


def _find_first_block_byte_offset(tpk_path: Path) -> int:
    data = tpk_path.read_bytes()
    footer_offset = struct.unpack_from("<Q", data, len(data) - 8)[0]
    footer_index_bytes = data[footer_offset : len(data) - 8]
    num_blocks = (len(footer_index_bytes) - 12) // 12
    payload_len = struct.unpack_from("<Q", footer_index_bytes, num_blocks * 8)[0]
    return int(footer_offset - payload_len)


class _RangeServerState:
    def __init__(self, files: dict[str, Path]) -> None:
        self.files = files
        self.sizes = {k: v.stat().st_size for k, v in files.items()}
        self.lock = threading.Lock()
        self.stats: dict[str, dict[str, int]] = defaultdict(
            lambda: {"requests": 0, "head": 0, "get": 0, "bytes": 0}
        )

    def reset(self) -> None:
        with self.lock:
            self.stats.clear()

    def snapshot(self, path: str) -> dict[str, int]:
        with self.lock:
            return dict(self.stats[path])

    def record(self, path: str, method: str, body_bytes: int) -> None:
        with self.lock:
            s = self.stats[path]
            s["requests"] += 1
            if method == "HEAD":
                s["head"] += 1
            else:
                s["get"] += 1
            s["bytes"] += body_bytes


def _make_range_server(files: dict[str, Path]) -> tuple[ThreadingHTTPServer, _RangeServerState, str]:
    state = _RangeServerState(files)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _handle(self, send_body: bool) -> None:
            path = self.path.split("?", 1)[0]
            if path not in state.files:
                self.send_response(HTTPStatus.NOT_FOUND)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            file_path = state.files[path]
            total = state.sizes[path]
            range_hdr = self.headers.get("Range")

            if range_hdr:
                m = _RANGE_RE.match(range_hdr.strip())
                if not m or (m.group(1) == "" and m.group(2) == ""):
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                start_s, end_s = m.group(1), m.group(2)
                if start_s == "":
                    start = max(0, total - int(end_s))
                    end = total - 1
                else:
                    start = int(start_s)
                    end = int(end_s) if end_s != "" else total - 1
                if start >= total or end < start:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                end = min(end, total - 1)
                length = end - start + 1

                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(length))
                self.send_header("Content-Type", "application/octet-stream")
                self.end_headers()

                sent = 0
                if send_body:
                    with open(file_path, "rb") as f:
                        f.seek(start)
                        data = f.read(length)
                    self.wfile.write(data)
                    sent = len(data)
                state.record(path, "GET" if send_body else "HEAD", sent)
            else:
                self.send_response(HTTPStatus.OK)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(total))
                self.send_header("Content-Type", "application/octet-stream")
                self.end_headers()

                sent = 0
                if send_body:
                    data = file_path.read_bytes()
                    self.wfile.write(data)
                    sent = len(data)
                state.record(path, "GET" if send_body else "HEAD", sent)

        def do_HEAD(self) -> None:
            self._handle(send_body=False)

        def do_GET(self) -> None:
            self._handle(send_body=True)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    host, port = server.server_address
    base_url = f"http://{host}:{port}"
    return server, state, base_url


@pytest.mark.parametrize(
    "path, expected",
    [
        ("shard.tpk", True),
        ("/tmp/data/shard.tpk", True),
        (Path("/tmp/data/shard.tpk"), True),
        ("http://example.com/data/shard.tpk", True),
        ("https://example.com/data/shard.tpk", True),
        ("s3://my-bucket/data/shard.tpk", True),
        ("https://example.com/data/shard.tpk?download=true", True),
        ("https://example.com/data/shard.tpk?sig=abc&expires=123", True),
        ("shard.npy", False),
        (Path("/tmp/data/shard.npy"), False),
        ("https://example.com/data/shard.npy?download=true", False),
        ("https://example.com/data/shard.tpk.bak", False),
        ("https://example.com/data/shard.npy?next=shard.tpk", False),
    ],
)
def test_is_tpk_path(path: Any, expected: bool):
    assert is_tpk_path(path) is expected


@pytest.mark.parametrize(
    "dtype, vocab_size",
    [
        (np.uint16, 32_000),
        (np.uint32, 100_278),
    ],
)
def test_local_tpk_vs_npy_fsl_parity(tmp_path: Path, dtype: type[np.unsignedinteger], vocab_size: int):
    tokpack = pytest.importorskip("tokpack")
    _clear_tpk_caches()

    np_dtype = np.dtype(dtype)
    seq_len = 256
    block_tokens = 256
    arr = _make_compressible_tokens(block_tokens * 8, np_dtype, vocab_size)

    npy_path = tmp_path / f"shard_{np_dtype.name}.npy"
    tpk_path = tmp_path / f"shard_{np_dtype.name}.tpk"
    _write_npy(npy_path, arr)
    tokpack.encode_array(arr, tpk_path, vocab_size=vocab_size, block_tokens=block_tokens)

    assert get_array_byte_size(tpk_path) == get_array_byte_size(npy_path) == arr.nbytes

    ds_npy = NumpyFSLDataset(
        npy_path,
        sequence_length=seq_len,
        pad_token_id=0,
        eos_token_id=1,
        vocab_size=vocab_size,
        dtype=dtype,
    )
    ds_tpk = NumpyFSLDataset(
        tpk_path,
        sequence_length=seq_len,
        pad_token_id=0,
        eos_token_id=1,
        vocab_size=vocab_size,
        dtype=dtype,
    )

    assert len(ds_tpk) == len(ds_npy) == 8
    for i in range(len(ds_npy)):
        assert torch.equal(ds_tpk[i]["input_ids"], ds_npy[i]["input_ids"])


def test_remote_http_tpk_vs_npy_fsl_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tokpack = pytest.importorskip("tokpack")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    _clear_tpk_caches()

    vocab_size = 100_278
    seq_len = 1024
    block_tokens = 1024
    num_blocks = 8
    arr = _make_compressible_tokens(block_tokens * num_blocks, np.dtype(np.uint32), vocab_size)

    npy_path = tmp_path / "remote.npy"
    tpk_path = tmp_path / "remote.tpk"
    _write_npy(npy_path, arr)
    tokpack.encode_array(arr, tpk_path, vocab_size=vocab_size, block_tokens=block_tokens)

    server, state, base_url = _make_range_server(
        {"/remote.npy": npy_path, "/remote.tpk": tpk_path}
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        work_dir = tmp_path / "work"
        work_dir.mkdir()

        state.reset()
        ds_npy = NumpyFSLDataset(
            f"{base_url}/remote.npy",
            sequence_length=seq_len,
            pad_token_id=0,
            eos_token_id=1,
            vocab_size=vocab_size,
            dtype=np.uint32,
        )
        ds_npy.work_dir = work_dir
        assert len(ds_npy) == num_blocks
        before_npy = state.snapshot("/remote.npy")
        npy_items = [ds_npy[i]["input_ids"].clone() for i in range(num_blocks)]
        after_npy = state.snapshot("/remote.npy")
        npy_ss_req = after_npy["requests"] - before_npy.get("requests", 0)
        npy_ss_bytes = after_npy["bytes"] - before_npy.get("bytes", 0)

        state.reset()
        _clear_tpk_caches()
        ds_tpk = NumpyFSLDataset(
            f"{base_url}/remote.tpk",
            sequence_length=seq_len,
            pad_token_id=0,
            eos_token_id=1,
            vocab_size=vocab_size,
            dtype=np.uint32,
        )
        ds_tpk.work_dir = work_dir
        assert len(ds_tpk) == num_blocks
        before_tpk = state.snapshot("/remote.tpk")
        tpk_items = [ds_tpk[i]["input_ids"].clone() for i in range(num_blocks)]
        after_tpk = state.snapshot("/remote.tpk")
        tpk_ss_req = after_tpk["requests"] - before_tpk.get("requests", 0)
        tpk_ss_bytes = after_tpk["bytes"] - before_tpk.get("bytes", 0)

        for a, b in zip(npy_items, tpk_items):
            assert torch.equal(a, b)

        assert tpk_ss_req == npy_ss_req == num_blocks
        assert tpk_ss_bytes < npy_ss_bytes
    finally:
        server.shutdown()
        server.server_close()


def test_missing_tokpack_dependency_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _clear_tpk_caches()

    npy_path = tmp_path / "plain.npy"
    _write_npy(npy_path, np.arange(32, dtype=np.uint16))
    tpk_path = tmp_path / "missing.tpk"
    tpk_path.write_bytes(b"placeholder")

    monkeypatch.setitem(sys.modules, "tokpack", None)

    ds_npy = NumpyFSLDataset(
        npy_path,
        sequence_length=8,
        pad_token_id=0,
        eos_token_id=1,
        vocab_size=32_000,
    )
    assert len(ds_npy) == 4
    assert ds_npy[0]["input_ids"].tolist() == list(range(8))

    with pytest.raises(ImportError, match="pip install tokpack"):
        get_array_byte_size(tpk_path)


def test_tpk_crc32_corruption_detected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    tokpack = pytest.importorskip("tokpack")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    _clear_tpk_caches()

    vocab_size = 32_000
    seq_len = 256
    block_tokens = 256
    arr = _make_compressible_tokens(block_tokens * 2, np.dtype(np.uint16), vocab_size)

    tpk_path = tmp_path / "corrupt.tpk"
    tokpack.encode_array(arr, tpk_path, vocab_size=vocab_size, block_tokens=block_tokens)

    # Flip 1 bit in the first block's payload bytes.
    first_block_offset = _find_first_block_byte_offset(tpk_path)
    raw = bytearray(tpk_path.read_bytes())
    raw[first_block_offset] ^= 0x01
    tpk_path.write_bytes(raw)

    server, _state, base_url = _make_range_server({"/corrupt.tpk": tpk_path})
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        ds = NumpyFSLDataset(
            f"{base_url}/corrupt.tpk",
            sequence_length=seq_len,
            pad_token_id=0,
            eos_token_id=1,
            vocab_size=vocab_size,
            dtype=np.uint16,
        )
        ds.work_dir = tmp_path / "work"
        assert len(ds) == 2
        with pytest.raises((ValueError, OSError)):
            _ = ds[0]
    finally:
        server.shutdown()
        server.server_close()
