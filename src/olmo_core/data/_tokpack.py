"""Optional ``tokpack`` (``.tpk``) shard reader built on top of ``olmo_core.io``."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from typing import Any, Type, Union
from urllib.parse import urlparse

import numpy as np

from olmo_core.aliases import PathOrStr
from olmo_core.io import get_bytes_range, get_file_size, is_url

_INITIAL_TAIL_WINDOW = 262_144
_INITIAL_MODEL_WINDOW = 65_536
_DEFAULT_CACHE_BLOCKS = 64
_MAX_CACHED_SHARDS = 32


def is_tpk_path(path: PathOrStr) -> bool:
    s = str(path)
    if is_url(s):
        return urlparse(s).path.endswith(".tpk")
    return s.endswith(".tpk")


def _import_tokpack() -> Any:
    try:
        import tokpack  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Reading '.tpk' shards requires the optional 'tokpack' package. "
            "Install it with: pip install tokpack"
        ) from exc
    return tokpack


def _contiguous_runs(indices: list[int]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start = end = indices[0]
    for idx in indices[1:]:
        if idx == end + 1:
            end = idx
        else:
            runs.append((start, end))
            start = end = idx
    runs.append((start, end))
    return runs


class _RemoteOlmoTpkReader:
    """Coalesced block-range ``.tpk`` reader backed by ``olmo_core.io.get_bytes_range``."""

    def __init__(self, path: str, cache_blocks: int = _DEFAULT_CACHE_BLOCKS) -> None:
        tokpack = _import_tokpack()
        decoder_cls = tokpack._tokpack._TpkBlockDecoder

        self._path = path
        self._cache_blocks = cache_blocks
        self._lock = threading.Lock()
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

        file_size = get_file_size(path)
        if file_size < 8:
            raise ValueError(f"truncated .tpk shard at {path!r}: {file_size} bytes")

        tail_len = min(file_size, _INITIAL_TAIL_WINDOW)
        tail_start = file_size - tail_len
        tail = get_bytes_range(path, tail_start, tail_len)
        footer_offset = decoder_cls.parse_footer_offset(tail[-8:], file_size)
        if footer_offset >= tail_start:
            rel = footer_offset - tail_start
            footer_index_bytes = tail[rel : len(tail) - 8]
        else:
            footer_index_bytes = get_bytes_range(
                path, footer_offset, (file_size - 8) - footer_offset
            )

        payload_start = 0
        if len(footer_index_bytes) >= 24 and (len(footer_index_bytes) - 12) % 12 == 0:
            num_blocks_hint = (len(footer_index_bytes) - 12) // 12
            off = num_blocks_hint * 8
            payload_len = int.from_bytes(footer_index_bytes[off : off + 8], "little")
            candidate = footer_offset - payload_len
            if 0 < candidate <= footer_offset:
                payload_start = candidate
        if footer_offset == 0:
            header_and_model = b""
        elif payload_start > 0:
            if tail_start == 0:
                header_and_model = tail[:payload_start]
            else:
                header_and_model = get_bytes_range(path, 0, payload_start)
        elif tail_start == 0:
            header_and_model = tail[:footer_offset]
        else:
            win = min(footer_offset, _INITIAL_MODEL_WINDOW)
            header_and_model = get_bytes_range(path, 0, win)

        while True:
            try:
                decoder = decoder_cls(
                    header_and_model, footer_index_bytes, footer_offset, file_size
                )
                break
            except (ValueError, OSError):
                fetched = len(header_and_model)
                if fetched >= footer_offset or fetched == 0:
                    raise
                next_win = min(footer_offset, fetched * 2)
                header_and_model += get_bytes_range(path, fetched, next_win - fetched)

        self._decoder = decoder
        self._np_dtype = np.dtype("<u2") if decoder.dtype == "uint16" else np.dtype("<u4")
        self.total_tokens: int = decoder.total_tokens
        self.block_tokens: int = decoder.block_tokens
        self.num_blocks: int = decoder.num_blocks
        self.uncompressed_bytes: int = self.total_tokens * self._np_dtype.itemsize

    def read_slice(self, start_idx: int, end_idx: int) -> np.ndarray:
        if start_idx < 0 or end_idx < start_idx or end_idx > self.total_tokens:
            raise IndexError(
                f"slice [{start_idx}, {end_idx}) out of bounds for .tpk shard "
                f"with {self.total_tokens} tokens"
            )
        length = end_idx - start_idx
        if length == 0:
            return np.empty(0, dtype=self._np_dtype)

        first_block = start_idx // self.block_tokens
        last_block = (end_idx - 1) // self.block_tokens
        needed = list(range(first_block, last_block + 1))

        blocks: dict[int, np.ndarray] = {}
        missing: list[int] = []
        with self._lock:
            for b in needed:
                cached = self._cache.get(b)
                if cached is not None:
                    self._cache.move_to_end(b)
                    blocks[b] = cached
                else:
                    missing.append(b)

        if missing:
            for run_start, run_end in _contiguous_runs(missing):
                b0_start, _ = self._decoder.block_byte_range(run_start)
                _, b1_end = self._decoder.block_byte_range(run_end)
                raw_span = get_bytes_range(self._path, b0_start, b1_end - b0_start)
                mv = memoryview(raw_span)
                for b in range(run_start, run_end + 1):
                    bs, be = self._decoder.block_byte_range(b)
                    decoded = np.frombuffer(
                        self._decoder.decode_block_bytes(
                            b, mv[bs - b0_start : be - b0_start]
                        ),
                        dtype=self._np_dtype,
                    )
                    blocks[b] = decoded
                    if self._cache_blocks > 0:
                        with self._lock:
                            self._cache[b] = decoded
                            self._cache.move_to_end(b)
                            while len(self._cache) > self._cache_blocks:
                                self._cache.popitem(last=False)

        if first_block == last_block:
            offset = start_idx - first_block * self.block_tokens
            return blocks[first_block][offset : offset + length]

        parts: list[np.ndarray] = []
        for b in needed:
            blk = blocks[b]
            b_start = b * self.block_tokens
            lo = max(0, start_idx - b_start)
            hi = min(len(blk), end_idx - b_start)
            parts.append(blk[lo:hi])
        return np.concatenate(parts)


_CACHE_LOCK = threading.Lock()
_CACHE_PID = os.getpid()
_REMOTE_CACHE: OrderedDict[str, _RemoteOlmoTpkReader] = OrderedDict()
_LOCAL_CACHE: OrderedDict[str, Any] = OrderedDict()


def _get_remote_reader(path: str) -> _RemoteOlmoTpkReader:
    global _CACHE_PID
    pid = os.getpid()
    with _CACHE_LOCK:
        if pid != _CACHE_PID:
            _REMOTE_CACHE.clear()
            _LOCAL_CACHE.clear()
            _CACHE_PID = pid
        reader = _REMOTE_CACHE.get(path)
        if reader is not None:
            _REMOTE_CACHE.move_to_end(path)
            return reader

    reader = _RemoteOlmoTpkReader(path)
    with _CACHE_LOCK:
        if pid != _CACHE_PID:
            _REMOTE_CACHE.clear()
            _LOCAL_CACHE.clear()
            _CACHE_PID = pid
        _REMOTE_CACHE[path] = reader
        _REMOTE_CACHE.move_to_end(path)
        while len(_REMOTE_CACHE) > _MAX_CACHED_SHARDS:
            _REMOTE_CACHE.popitem(last=False)
    return reader


def _get_local_memmap(path: str) -> Any:
    global _CACHE_PID
    pid = os.getpid()
    with _CACHE_LOCK:
        if pid != _CACHE_PID:
            _REMOTE_CACHE.clear()
            _LOCAL_CACHE.clear()
            _CACHE_PID = pid
        mm = _LOCAL_CACHE.get(path)
        if mm is not None:
            _LOCAL_CACHE.move_to_end(path)
            return mm

    tokpack = _import_tokpack()
    mm = tokpack.open_memmap(path)
    with _CACHE_LOCK:
        if pid != _CACHE_PID:
            _REMOTE_CACHE.clear()
            _LOCAL_CACHE.clear()
            _CACHE_PID = pid
        _LOCAL_CACHE[path] = mm
        _LOCAL_CACHE.move_to_end(path)
        while len(_LOCAL_CACHE) > _MAX_CACHED_SHARDS:
            _LOCAL_CACHE.popitem(last=False)
    return mm


def get_tpk_uncompressed_byte_size(path: PathOrStr) -> int:
    s = str(path)
    if is_url(s):
        return _get_remote_reader(s).uncompressed_bytes
    return int(_get_local_memmap(s).nbytes)


def load_tpk_slice(
    path: PathOrStr,
    start_idx: int,
    end_idx: int,
    dtype: Union[Type[np.uint8], Type[np.uint16], Type[np.uint32], Type[np.uint64], Type[np.bool_]],
) -> np.ndarray:
    s = str(path)
    if is_url(s):
        arr = _get_remote_reader(s).read_slice(start_idx, end_idx)
    else:
        arr = _get_local_memmap(s)[start_idx:end_idx]
    target = np.dtype(dtype)
    if arr.dtype != target:
        return arr.astype(target, copy=False)
    return arr
