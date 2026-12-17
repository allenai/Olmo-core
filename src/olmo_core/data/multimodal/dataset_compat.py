"""Compatibility loader for HuggingFace datasets saved with deprecated ``List`` features.

PixMo and Tulu datasets on weka were materialized with ``datasets`` 5.x, which uses a
legacy ``List`` feature type that ``datasets`` 3.6 (olmo-core env) cannot parse from
``dataset_info.json``.  Loading the Arrow streams directly avoids the schema mismatch.
"""

from __future__ import annotations

import bisect
import glob
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from olmo_core.exceptions import OLMoConfigurationError

_LIST_PATCHED = False


def _patch_list_feature_type() -> None:
    global _LIST_PATCHED
    if _LIST_PATCHED:
        return
    from datasets.features.features import _FEATURE_TYPES, Sequence

    if "List" in _FEATURE_TYPES:
        # datasets >= 5 has a native ``List`` feature — aliasing it to ``Sequence``
        # would be actively harmful: ``Sequence`` re-orders a list-of-structs into a
        # struct-of-lists, silently corrupting every later schema in the process that
        # contains a list of dicts (the patch is process-global).
        _LIST_PATCHED = True
        return
    _FEATURE_TYPES["List"] = Sequence
    _LIST_PATCHED = True


def _has_list_feature(path: Path) -> bool:
    info = path / "dataset_info.json"
    if not info.exists():
        return False
    text = info.read_text()
    return '"_type": "List"' in text or '"_type":"List"' in text


def _load_arrow_split(split_dir: Path):
    from datasets import Dataset, concatenate_datasets

    _patch_list_feature_type()
    arrow_files = sorted(glob.glob(str(split_dir / "*.arrow")))
    # Ignore HF filter/map cache shards; load the materialized data shards only.
    arrow_files = [
        f
        for f in arrow_files
        if os.path.basename(f).startswith("data-") and not os.path.basename(f).startswith("cache-")
    ]
    if not arrow_files:
        raise FileNotFoundError(f"No data-*.arrow files in {split_dir}")
    if len(arrow_files) == 1:
        return Dataset.from_file(arrow_files[0])
    # Memory-map each shard and concatenate virtually. ``pa.concat_tables`` on large
    # list-typed columns (e.g. Tulu4 messages) overflows Arrow int32 offsets.
    return concatenate_datasets([Dataset.from_file(f) for f in arrow_files])


def load_from_disk_compat(path: Union[str, os.PathLike], **kwargs: Any):
    """Load a HuggingFace dataset from disk, handling legacy ``List`` feature schemas."""
    path = Path(path)
    dict_json = path / "dataset_dict.json"
    if dict_json.exists():
        from datasets import DatasetDict

        meta = json.loads(dict_json.read_text())
        splits = meta.get("splits", [])
        legacy_splits = {split for split in splits if _has_list_feature(path / split)}
        if not legacy_splits:
            from datasets import load_from_disk

            return load_from_disk(str(path), **kwargs)

        # A DatasetDict may mix old List-authored and ordinary splits. Loading the root
        # eagerly parses every split, including the incompatible one, so load each split
        # independently whenever any split needs the Arrow fallback.
        out = {}
        for split in splits:
            split_dir = path / split
            if split in legacy_splits:
                out[split] = _load_arrow_split(split_dir)
            else:
                from datasets import load_from_disk

                out[split] = load_from_disk(str(split_dir), **kwargs)
        return DatasetDict(out)

    if _has_list_feature(path):
        return _load_arrow_split(path)

    _patch_list_feature_type()
    from datasets import load_from_disk

    return load_from_disk(str(path), **kwargs)


BATCH_INDEX = "batch_index.json"
"""Sidecar indexing the byte offset and row count of every Arrow record batch in a prepared
``data-*.arrow`` directory (plus an optional ``id_sha256`` ordered-ID digest when every shard has
an ``id`` column) so random row reads and alignment checks avoid scanning full stream files."""


def _append_ordered_ids(buf: bytearray, ids: Iterable[Any]) -> None:
    """Append type-tagged, length-prefixed row IDs into ``buf`` for canonical hashing."""
    for row_id in ids:
        if row_id is None:
            buf.append(0)
        elif isinstance(row_id, str):
            encoded = row_id.encode("utf-8")
            buf.append(1)
            buf.extend(len(encoded).to_bytes(8, "little"))
            buf.extend(encoded)
        else:
            encoded = f"{type(row_id).__qualname__}:{row_id}".encode("utf-8")
            buf.append(2)
            buf.extend(len(encoded).to_bytes(8, "little"))
            buf.extend(encoded)


def update_ordered_id_digest(hasher: Any, ids: Iterable[Any]) -> None:
    """Fold an ordered sequence of row IDs into a running SHA-256 ``hasher``."""
    buf = bytearray()
    _append_ordered_ids(buf, ids)
    if buf:
        hasher.update(buf)


def _read_shard_ordered_id_bytes(args: Tuple[str, List[int]]) -> bytes:
    import pyarrow as pa

    path, offsets = args
    with pa.memory_map(path, "r") as mm:
        buf = mm.read_buffer()
        schema = pa.ipc.read_schema(pa.ipc.read_message(pa.BufferReader(buf)))
        if "id" not in schema.names:
            raise OLMoConfigurationError(f"{path!r} has no 'id' column")
        out = bytearray()
        for offset in offsets:
            message = pa.ipc.read_message(pa.BufferReader(buf.slice(offset)))
            batch = pa.ipc.read_record_batch(message, schema)
            _append_ordered_ids(out, batch.column("id").to_pylist())
        return bytes(out)


def write_batch_index(prepared: str) -> int:
    """Write :data:`BATCH_INDEX` for the Arrow stream shards in ``prepared``.

    When every shard has an ``id`` column, also records ``"id_sha256"``, the SHA-256 digest of all
    row IDs in prepared order, so consumers can verify row alignment in O(1).

    :returns: Total indexed rows.
    """
    import pyarrow as pa

    files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(prepared, "data-*.arrow")))
    if not files:
        raise OLMoConfigurationError(f"no data-*.arrow files in {prepared!r}")
    entries = []
    rows = 0
    id_hasher: Optional[Any] = None
    has_id_column: Optional[bool] = None
    for name in files:
        batches = []
        with pa.OSFile(os.path.join(prepared, name)) as stream:
            schema = pa.ipc.read_schema(pa.ipc.read_message(stream))
            file_has_id = "id" in schema.names
            if has_id_column is None:
                has_id_column = file_has_id
                if has_id_column:
                    id_hasher = hashlib.sha256()
            elif file_has_id != has_id_column:
                id_hasher = None
            while True:
                offset = stream.tell()
                try:
                    message = pa.ipc.read_message(stream)
                except (EOFError, pa.ArrowInvalid):
                    break
                if message is None or message.type != "record batch":
                    break
                batch = pa.ipc.read_record_batch(message, schema)
                n = batch.num_rows
                if id_hasher is not None:
                    update_ordered_id_digest(id_hasher, batch.column("id").to_pylist())
                batches.append([offset, n])
                rows += n
        entries.append({"file": name, "batches": batches})
    payload: Dict[str, Any] = {"rows": rows, "files": entries}
    if id_hasher is not None:
        payload["id_sha256"] = id_hasher.hexdigest()
    with open(os.path.join(prepared, BATCH_INDEX), "w") as f:
        json.dump(payload, f)
    return rows


class IndexedArrow:
    """Random-access reader over Arrow stream shards via :data:`BATCH_INDEX`.

    Files are memory-mapped lazily per process (never serialized across pickle) and each row read
    decodes only its containing record batch.
    """

    def __init__(self, prepared: str):
        with open(os.path.join(prepared, BATCH_INDEX)) as f:
            index = json.load(f)
        self._bisect = bisect.bisect_right
        self._paths = [os.path.join(prepared, entry["file"]) for entry in index["files"]]
        self._batches: List[tuple[int, int]] = []
        self._starts: List[int] = []
        start = 0
        for k, entry in enumerate(index["files"]):
            for offset, n in entry["batches"]:
                self._batches.append((k, offset))
                self._starts.append(start)
                start += n
        self._rows = start
        if self._rows != index["rows"]:
            raise OLMoConfigurationError(f"{prepared!r}: {BATCH_INDEX} rows do not add up")
        id_sha256 = index.get("id_sha256")
        if id_sha256 is not None and (not isinstance(id_sha256, str) or not id_sha256):
            raise OLMoConfigurationError(
                f"{prepared!r}: {BATCH_INDEX} has invalid 'id_sha256': {id_sha256!r}"
            )
        self._id_sha256: Optional[str] = id_sha256
        self._buffers: Dict[int, Any] = {}
        self._schema: Any = None

    def __len__(self) -> int:
        return self._rows

    @property
    def id_sha256(self) -> Optional[str]:
        """Cached ordered-ID SHA-256 digest from :data:`BATCH_INDEX`, if present."""
        return self._id_sha256

    def ordered_id_sha256(self, *, num_workers: int = 16) -> str:
        """Return the ordered-ID SHA-256 digest of every row across all shards.

        O(1) when :data:`BATCH_INDEX` already records ``"id_sha256"``; for legacy indexes without
        it, reads only the ``id`` column of each record batch across shards and caches the result.
        """
        if self._id_sha256 is not None:
            return self._id_sha256
        if not self._paths:
            self._id_sha256 = hashlib.sha256().hexdigest()
            return self._id_sha256
        offsets_by_file: List[List[int]] = [[] for _ in self._paths]
        for k, offset in self._batches:
            offsets_by_file[k].append(offset)
        tasks = list(zip(self._paths, offsets_by_file))
        hasher = hashlib.sha256()
        if len(tasks) == 1 or num_workers <= 1:
            for task in tasks:
                hasher.update(_read_shard_ordered_id_bytes(task))
        else:
            with ThreadPoolExecutor(max_workers=min(num_workers, len(tasks))) as executor:
                for chunk in executor.map(_read_shard_ordered_id_bytes, tasks):
                    hasher.update(chunk)
        self._id_sha256 = hasher.hexdigest()
        return self._id_sha256

    @property
    def column_names(self) -> List[str]:
        import pyarrow as pa

        if not self._paths:
            return []
        if self._schema is None:
            with pa.OSFile(self._paths[0]) as stream:
                self._schema = pa.ipc.read_schema(pa.ipc.read_message(stream))
        return list(self._schema.names)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_buffers"] = {}
        state["_schema"] = None
        state.pop("_bisect")
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._bisect = bisect.bisect_right

    def _buffer(self, k: int):
        import pyarrow as pa

        buffer = self._buffers.get(k)
        if buffer is None:
            buffer = pa.memory_map(self._paths[k]).read_buffer()
            self._buffers[k] = buffer
            if self._schema is None:
                self._schema = pa.ipc.read_schema(pa.ipc.read_message(pa.BufferReader(buffer)))
        return buffer

    def iter_column(self, column: str):
        """Yield ``(row_index, value)`` for one column across all shards without decoding other
        columns (such as embedded ``image`` bytes)."""
        import pyarrow as pa

        if not self._paths:
            return
        offsets_by_file: List[List[Tuple[int, int]]] = [[] for _ in self._paths]
        for b, (k, offset) in enumerate(self._batches):
            offsets_by_file[k].append((self._starts[b], offset))
        for k, path in enumerate(self._paths):
            if not offsets_by_file[k]:
                continue
            with pa.memory_map(path, "r") as mm:
                buf = mm.read_buffer()
                schema = pa.ipc.read_schema(pa.ipc.read_message(pa.BufferReader(buf)))
                if column not in schema.names:
                    raise OLMoConfigurationError(f"{path!r} has no {column!r} column")
                for start_row, offset in offsets_by_file[k]:
                    message = pa.ipc.read_message(pa.BufferReader(buf.slice(offset)))
                    batch = pa.ipc.read_record_batch(message, schema)
                    for j, value in enumerate(batch.column(column).to_pylist()):
                        yield start_row + j, value

    def __getitem__(self, i: int) -> Dict[str, Any]:
        import pyarrow as pa

        if not 0 <= i < self._rows:
            raise IndexError(i)
        b = self._bisect(self._starts, i) - 1
        k, offset = self._batches[b]
        buffer = self._buffer(k)
        message = pa.ipc.read_message(pa.BufferReader(buffer.slice(offset)))
        batch = pa.ipc.read_record_batch(message, self._schema)
        j = i - self._starts[b]
        return {name: batch.column(name)[j].as_py() for name in batch.schema.names}
