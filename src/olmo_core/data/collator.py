from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from ..config import StrEnum

__all__ = ["DataCollator"]


_SUPPORTED_INT_DTYPES = frozenset(
    {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint16,
        torch.uint32,
        torch.uint64,
    }
)
_UNSIGNED_WIDE_INT_DTYPES = frozenset({torch.uint16, torch.uint32, torch.uint64})


def _is_empty_python_sequence(obj: Any) -> bool:
    return (
        isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)) and len(obj) == 0
    )


def _normalize_int_dtype(dtype: torch.dtype, max_value: int) -> torch.dtype:
    if dtype in _UNSIGNED_WIDE_INT_DTYPES:
        if max_value <= torch.iinfo(torch.int32).max:
            return torch.int32
        if max_value <= torch.iinfo(torch.int64).max:
            return torch.int64
        raise ValueError(f"Document length {max_value} exceeds int64 upper bound.")
    return dtype


def _merge_int_dtypes(a: Optional[torch.dtype], b: torch.dtype) -> torch.dtype:
    if a is None:
        return b
    if a == b:
        return a
    return torch.result_type(torch.empty(0, dtype=a), torch.empty(0, dtype=b))


def _promote_int_dtype(dtype: torch.dtype, max_value: int) -> torch.dtype:
    if max_value <= torch.iinfo(dtype).max:
        return dtype
    if max_value <= torch.iinfo(torch.int32).max:
        return torch.int32
    if max_value <= torch.iinfo(torch.int64).max:
        return torch.int64
    raise ValueError(f"Document length {max_value} exceeds int64 upper bound.")


class PaddingDirection(StrEnum):
    """
    Specifies the direction to pad instances when needed.
    """

    left = "left"
    right = "right"


@dataclass
class DataCollator:
    """
    The default data collator used by :class:`~olmo_core.data.data_loader.TextDataLoaderBase` subclasses.

    :param pad_token_id: The token ID to use for padding.
    :param pad_direction: The direction to pad instances.
    :param label_ignore_index: The index to use for ignored labels.
    :param vocab_size: If set, validate that all token IDs in the collated batch are
        in ``[0, vocab_size)``. This catches out-of-range IDs early with a clear error
        message, which is especially useful when using ``torch.compile`` where the
        resulting CUDA error would otherwise be opaque.
    """

    pad_token_id: int
    pad_direction: PaddingDirection = PaddingDirection.right
    label_ignore_index: int = -100
    vocab_size: Optional[int] = None

    def __call__(
        self, items: Union[Sequence[Dict[str, Any]], Sequence[torch.Tensor]]
    ) -> Dict[str, Any]:
        """
        Create a batch from a sequence of instances.
        """
        assert items
        max_len = max((len(x["input_ids"] if isinstance(x, dict) else x) for x in items))
        all_input_ids = []
        all_attention_mask = []
        all_attention_bias = []
        all_label_mask = []
        all_indices = []
        all_metadata = []
        all_instance_mask = []
        all_doc_lens = []
        all_max_doc_lens = []
        has_doc_lens = any(isinstance(x, dict) and x.get("doc_lens") is not None for x in items)
        doc_lens_device: Optional[torch.device] = None
        doc_lens_target_dtype: Optional[torch.dtype] = None
        prepared_doc_lens: List[Optional[torch.Tensor]] = []
        prepared_max_doc_lens: List[int] = []
        if has_doc_lens:
            tensor_entries: List[Tuple[int, torch.Tensor]] = []
            tensor_dtypes: List[torch.dtype] = []
            non_tensor_dtypes: List[torch.dtype] = []
            seq_lens: List[int] = []
            for x in items:
                raw_input_ids = x["input_ids"] if isinstance(x, dict) else x
                seq_len = len(raw_input_ids)
                seq_lens.append(seq_len)
                raw_dl = x.get("doc_lens") if isinstance(x, dict) else None
                if raw_dl is None:
                    prepared_doc_lens.append(None)
                    prepared_max_doc_lens.append(seq_len)
                elif isinstance(raw_dl, torch.Tensor):
                    if raw_dl.dtype not in _SUPPORTED_INT_DTYPES:
                        raise ValueError(f"Expected integer 'doc_lens', got dtype {raw_dl.dtype}.")
                    if doc_lens_device is None:
                        doc_lens_device = raw_dl.device
                    elif raw_dl.device != doc_lens_device:
                        raise ValueError(
                            "All 'doc_lens' tensors in a batch must be on the same device, "
                            f"got {doc_lens_device} and {raw_dl.device}."
                        )
                    tensor_dtypes.append(raw_dl.dtype)
                    tensor_entries.append((len(prepared_doc_lens), raw_dl))
                    prepared_doc_lens.append(raw_dl)
                    prepared_max_doc_lens.append(0)
                elif _is_empty_python_sequence(raw_dl):
                    if seq_len != 0:
                        raise ValueError(
                            f"Sum of 'doc_lens' (0) does not match input_ids length ({seq_len})."
                        )
                    prepared_doc_lens.append(torch.empty(0, dtype=torch.int64))
                    prepared_max_doc_lens.append(0)
                else:
                    try:
                        converted = torch.as_tensor(raw_dl)
                    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
                        raise ValueError(f"Invalid 'doc_lens': {raw_dl!r}.") from exc
                    if converted.ndim != 1:
                        raise ValueError(
                            f"Expected 1D 'doc_lens', got shape {tuple(converted.shape)}."
                        )
                    if converted.dtype not in _SUPPORTED_INT_DTYPES:
                        raise ValueError(
                            f"Expected integer 'doc_lens', got dtype {converted.dtype}."
                        )
                    vals = converted.tolist()
                    if vals:
                        if min(vals) < 0:
                            raise ValueError(f"'doc_lens' must be non-negative, got {vals}.")
                        if sum(vals) != seq_len:
                            raise ValueError(
                                f"Sum of 'doc_lens' ({sum(vals)}) does not match "
                                f"input_ids length ({seq_len})."
                            )
                        max_doc_len = max(vals)
                    else:
                        if seq_len != 0:
                            raise ValueError(
                                f"Sum of 'doc_lens' (0) does not match "
                                f"input_ids length ({seq_len})."
                            )
                        max_doc_len = 0
                    non_tensor_dtypes.append(converted.dtype)
                    prepared_doc_lens.append(converted)
                    prepared_max_doc_lens.append(max_doc_len)

            for idx, raw_dl in tensor_entries:
                if raw_dl.ndim != 1:
                    raise ValueError(f"Expected 1D 'doc_lens', got shape {tuple(raw_dl.shape)}.")
                vals = raw_dl.tolist()
                seq_len = seq_lens[idx]
                if vals:
                    if min(vals) < 0:
                        raise ValueError(f"'doc_lens' must be non-negative, got {vals}.")
                    if sum(vals) != seq_len:
                        raise ValueError(
                            f"Sum of 'doc_lens' ({sum(vals)}) does not match "
                            f"input_ids length ({seq_len})."
                        )
                    prepared_max_doc_lens[idx] = max(vals)
                else:
                    if seq_len != 0:
                        raise ValueError(
                            f"Sum of 'doc_lens' (0) does not match "
                            f"input_ids length ({seq_len})."
                        )
                    prepared_max_doc_lens[idx] = 0

            max_written_len = max([max_len, *prepared_max_doc_lens])
            doc_lens_target_dtype = None
            for dt in tensor_dtypes:
                doc_lens_target_dtype = _merge_int_dtypes(
                    doc_lens_target_dtype, _normalize_int_dtype(dt, max_written_len)
                )
            for dt in non_tensor_dtypes:
                doc_lens_target_dtype = _merge_int_dtypes(
                    doc_lens_target_dtype, _normalize_int_dtype(dt, max_written_len)
                )
            if doc_lens_target_dtype is None:
                doc_lens_target_dtype = torch.int64

            for seq_len, dl, max_doc_len in zip(seq_lens, prepared_doc_lens, prepared_max_doc_lens):
                if dl is None and seq_len > 0:
                    doc_lens_target_dtype = _promote_int_dtype(doc_lens_target_dtype, seq_len)
                elif max_doc_len > 0:
                    doc_lens_target_dtype = _promote_int_dtype(doc_lens_target_dtype, max_doc_len)
                pad_len = max_len - seq_len
                if pad_len > 0:
                    doc_lens_target_dtype = _promote_int_dtype(doc_lens_target_dtype, pad_len)

        input_ids_device: Optional[torch.device] = None
        for item_idx, x in enumerate(items):
            input_ids = x["input_ids"] if isinstance(x, dict) else x
            if not isinstance(input_ids, torch.Tensor):
                input_ids = torch.tensor(input_ids)
            if input_ids_device is None:
                input_ids_device = input_ids.device

            pad_shape = (
                (max_len - len(input_ids), 0)
                if self.pad_direction == PaddingDirection.left
                else (0, max_len - len(input_ids))
            )

            # Pad input IDs.
            all_input_ids.append(
                F.pad(
                    input_ids.to(dtype=torch.long),
                    pad_shape,
                    value=self.pad_token_id,
                )
            )

            # Pad attention mask.
            attention_mask = x.get("attention_mask") if isinstance(x, dict) else None
            if attention_mask is not None:
                if not isinstance(attention_mask, torch.Tensor):
                    attention_mask = torch.tensor(attention_mask)
                all_attention_mask.append(
                    F.pad(
                        attention_mask.to(dtype=torch.float),
                        pad_shape,
                        value=0.0,
                    )
                )

            # Pad attention bias.
            attention_bias = x.get("attention_bias") if isinstance(x, dict) else None
            if attention_bias is not None:
                if not isinstance(attention_bias, torch.Tensor):
                    attention_bias = torch.tensor(attention_bias)
                # Reshape to `(1, seq_len, seq_len)`
                while len(attention_bias.shape) < 3:
                    attention_bias = attention_bias.unsqueeze(0)
                pad_value = False if attention_bias.dtype == torch.bool else float("-inf")
                all_attention_bias.append(
                    F.pad(
                        attention_bias,
                        pad_shape + pad_shape,
                        value=pad_value,
                    )
                )

            # Pad label mask.
            label_mask = x.get("label_mask") if isinstance(x, dict) else None
            if label_mask is not None:
                if not isinstance(label_mask, torch.Tensor):
                    label_mask = torch.tensor(label_mask)
                all_label_mask.append(
                    F.pad(
                        label_mask.to(dtype=torch.bool),
                        pad_shape,
                        value=False,
                    )
                )

            # Indices.
            index = x.get("index") if isinstance(x, dict) else None
            if index is not None:
                all_indices.append(torch.tensor(index))

            # Instance mask.
            instance_mask = x.get("instance_mask") if isinstance(x, dict) else None
            if instance_mask is not None:
                all_instance_mask.append(torch.tensor(instance_mask))

            # Document lengths.
            if has_doc_lens:
                assert input_ids_device is not None
                assert doc_lens_target_dtype is not None
                target_device = doc_lens_device if doc_lens_device is not None else input_ids_device
                doc_lens = prepared_doc_lens[item_idx]
                if doc_lens is None:
                    doc_lens = (
                        torch.tensor(
                            [len(input_ids)],
                            dtype=doc_lens_target_dtype,
                            device=target_device,
                        )
                        if len(input_ids) > 0
                        else torch.empty(0, dtype=doc_lens_target_dtype, device=target_device)
                    )
                elif doc_lens.dtype != doc_lens_target_dtype or doc_lens.device != target_device:
                    doc_lens = doc_lens.to(dtype=doc_lens_target_dtype, device=target_device)

                max_doc_len = prepared_max_doc_lens[item_idx]
                pad_len = max_len - len(input_ids)
                if pad_len > 0:
                    max_doc_len = max(max_doc_len, pad_len)
                    pad_doc_len = torch.tensor(
                        [pad_len], dtype=doc_lens_target_dtype, device=target_device
                    )
                    if self.pad_direction == PaddingDirection.left:
                        doc_lens = torch.cat([pad_doc_len, doc_lens])
                    else:
                        doc_lens = torch.cat([doc_lens, pad_doc_len])

                all_doc_lens.append(doc_lens)
                all_max_doc_lens.append(max_doc_len)

            # Metadata.
            metadata = x.get("metadata") if isinstance(x, dict) else None
            if metadata is not None:
                all_metadata.append(metadata)

        out: Dict[str, Any] = {"input_ids": torch.stack(all_input_ids)}

        if self.vocab_size is not None:
            input_ids_batch = out["input_ids"]
            invalid = (input_ids_batch < 0) | (input_ids_batch >= self.vocab_size)
            if invalid.any():
                bad_ids = input_ids_batch[invalid].unique().tolist()
                positions = invalid.nonzero(as_tuple=False).tolist()
                raise ValueError(
                    f"Token IDs {bad_ids} outside valid range [0, {self.vocab_size}). "
                    f"Found at (batch_idx, pos): {positions[:10]}"
                )

        if all_attention_mask:
            out["attention_mask"] = torch.stack(all_attention_mask)
        if all_attention_bias:
            out["attention_bias"] = torch.stack(all_attention_bias)
        if all_label_mask:
            out["label_mask"] = torch.stack(all_label_mask)
        if all_indices:
            out["index"] = torch.stack(all_indices)
        if all_instance_mask:
            out["instance_mask"] = torch.stack(all_instance_mask)
        if all_doc_lens:
            max_docs = max(len(d) for d in all_doc_lens)
            out["doc_lens"] = torch.stack(
                [F.pad(d, (0, max_docs - len(d)), value=0) for d in all_doc_lens]
            )
        if all_max_doc_lens:
            out["max_doc_lens"] = all_max_doc_lens
        if all_metadata:
            out["metadata"] = all_metadata

        return out
