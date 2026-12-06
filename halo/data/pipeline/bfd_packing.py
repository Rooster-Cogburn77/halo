"""Best-fit-decreasing sequence packing directly over Arrow list arrays."""

from collections import deque
from collections.abc import Callable

import numpy as np
import pyarrow as pa
from trl.data_utils import _pack_bfd

from halo.data.pipeline.native_text_ops import pack_bfd_table_c11


def _is_packable_list_column(column: pa.ChunkedArray) -> bool:
    kind = column.type
    if not (pa.types.is_list(kind) or pa.types.is_large_list(kind)):
        return False
    value_type = kind.value_type
    if not (pa.types.is_integer(value_type) or pa.types.is_floating(value_type)):
        return False
    if column.null_count:
        return False
    return all(chunk.values.null_count == 0 for chunk in column.chunks)


def _build_segments(
    raw_lengths: np.ndarray, seq_length: int, split_overflow: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row index, in-row start offset and segment length for every non-empty document slice."""
    keep = np.flatnonzero(raw_lengths > 0)
    if len(keep) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty
    if not split_overflow or int(raw_lengths[keep].max()) <= seq_length:
        return keep, np.zeros(len(keep), dtype=np.int64), np.minimum(raw_lengths[keep], seq_length)
    row_indices: list[int] = []
    local_offsets: list[int] = []
    seg_lengths: list[int] = []
    for row_idx in keep.tolist():
        length = int(raw_lengths[row_idx])
        for offset in range(0, length, seq_length):
            row_indices.append(row_idx)
            local_offsets.append(offset)
            seg_lengths.append(min(seq_length, length - offset))
    return (
        np.asarray(row_indices, dtype=np.int64),
        np.asarray(local_offsets, dtype=np.int64),
        np.asarray(seg_lengths, dtype=np.int64),
    )


def _pack_bfd_bins(seg_lengths: np.ndarray, seq_length: int) -> list[list[int]]:
    """Assign segments into bins via best-fit-decreasing with TRL's exact FIFO tie-breaking."""
    if len(seg_lengths) == 0:
        return []
    order = np.argsort(-seg_lengths, kind="stable")
    size = 1
    while size < seq_length:
        size <<= 1
    tree = [0] * (2 * size)
    pos = seq_length - 1 + size
    tree[pos] = seq_length
    pos >>= 1
    while pos:
        left, right = tree[pos << 1], tree[(pos << 1) | 1]
        tree[pos] = left if left >= right else right
        pos >>= 1

    buckets: list[deque[list[int]] | None] = [None] * (seq_length + 1)
    bins: list[list[int]] = []
    for length, seg_idx in zip(seg_lengths[order].tolist(), order.tolist(), strict=True):
        node = 1
        while node < size:
            left_child = node << 1
            node = left_child if tree[left_child] >= length else (left_child | 1)
        space = tree[node]
        if space < seq_length:
            bucket = buckets[space]
            assert bucket is not None
            current_bin = bucket.popleft()
            if not bucket:
                leaf = space - 1 + size
                tree[leaf] = 0
                leaf >>= 1
                while leaf:
                    left, right = tree[leaf << 1], tree[(leaf << 1) | 1]
                    updated = left if left >= right else right
                    if tree[leaf] == updated:
                        break
                    tree[leaf] = updated
                    leaf >>= 1
        else:
            current_bin = []
            bins.append(current_bin)
        current_bin.append(seg_idx)
        remaining = space - length
        bucket = buckets[remaining]
        if bucket is None:
            buckets[remaining] = deque((current_bin,))
        else:
            bucket.append(current_bin)
        if remaining > 0 and tree[remaining - 1 + size] == 0:
            leaf = remaining - 1 + size
            tree[leaf] = remaining
            leaf >>= 1
            while leaf:
                if tree[leaf] >= remaining:
                    break
                tree[leaf] = remaining
                leaf >>= 1
    return bins


def _rebuild_list_column(
    array: pa.ListArray | pa.LargeListArray,
    bins: list[list[int]],
    row_indices: np.ndarray,
    local_offsets: np.ndarray,
    seg_lengths: np.ndarray,
    total_tokens: int,
) -> pa.ListArray | pa.LargeListArray:
    offsets = array.offsets.to_numpy()
    values = array.values.to_numpy()
    seg_starts = (offsets[row_indices] + local_offsets).tolist()
    seg_lens = seg_lengths.tolist()
    is_large = pa.types.is_large_list(array.type)
    offset_dtype = np.int64 if is_large else np.int32
    out_values = np.empty(total_tokens, dtype=values.dtype)
    out_offsets = np.empty(len(bins) + 1, dtype=offset_dtype)
    out_offsets[0] = 0
    pos = 0
    for bin_idx, members in enumerate(bins):
        for seg_idx in members:
            start = seg_starts[seg_idx]
            length = seg_lens[seg_idx]
            out_values[pos : pos + length] = values[start : start + length]
            pos += length
        out_offsets[bin_idx + 1] = pos
    list_cls = pa.LargeListArray if is_large else pa.ListArray
    return list_cls.from_arrays(
        pa.array(out_offsets, type=pa.int64() if is_large else pa.int32()),
        pa.array(out_values, type=array.type.value_type),
    )


def pack_bfd_table(examples: pa.Table, seq_length: int, on_seq_length_overflow: str = "truncate") -> pa.Table:
    """Pack a batch of sequence rows with best-fit-decreasing, matching TRL's ``_pack_bfd`` bit for bit."""
    if (
        seq_length < 1
        or on_seq_length_overflow not in ("truncate", "split")
        or examples.num_rows == 0
        or "input_ids" not in examples.column_names
        or not all(_is_packable_list_column(examples.column(name)) for name in examples.column_names)
    ):
        return _pack_bfd(examples, seq_length, on_seq_length_overflow=on_seq_length_overflow)

    columns = {name: examples.column(name).combine_chunks() for name in examples.column_names}
    raw_lengths = np.diff(columns["input_ids"].offsets.to_numpy())
    for name, array in columns.items():
        if name != "input_ids" and not np.array_equal(np.diff(array.offsets.to_numpy()), raw_lengths):
            return _pack_bfd(examples, seq_length, on_seq_length_overflow=on_seq_length_overflow)

    row_indices, local_offsets, seg_lengths = _build_segments(
        raw_lengths, seq_length, split_overflow=on_seq_length_overflow == "split"
    )
    bins = _pack_bfd_bins(seg_lengths, seq_length)
    total_tokens = int(seg_lengths.sum())
    packed: dict[str, pa.Array] = {
        name: _rebuild_list_column(array, bins, row_indices, local_offsets, seg_lengths, total_tokens)
        for name, array in columns.items()
    }
    sl_values = np.empty(len(seg_lengths), dtype=np.int32)
    sl_offsets = np.empty(len(bins) + 1, dtype=np.int32)
    sl_offsets[0] = 0
    sl_pos = 0
    seg_lens = seg_lengths.tolist()
    for bin_idx, members in enumerate(bins):
        for seg_idx in members:
            sl_values[sl_pos] = seg_lens[seg_idx]
            sl_pos += 1
        sl_offsets[bin_idx + 1] = sl_pos
    packed["seq_lengths"] = pa.ListArray.from_arrays(
        pa.array(sl_offsets, type=pa.int32()),
        pa.array(sl_values, type=pa.int32()),
    )
    return pa.table(packed)


def pack_table_in_batches(
    table: pa.Table, seq_length: int, packer: Callable[[pa.Table, int], pa.Table], batch_rows: int
) -> pa.Table:
    """Pack ``table`` in contiguous ``batch_rows`` slices in memory, matching TRL's per-batch boundaries."""
    if table.num_rows == 0:
        return packer(table, seq_length)
    parts = [packer(table.slice(start, batch_rows), seq_length) for start in range(0, table.num_rows, batch_rows)]
    return pa.concat_tables(parts)


def pack_bfd_batches(
    table: pa.Table,
    seq_length: int,
    *,
    on_seq_length_overflow: str = "truncate",
    batch_rows: int = 1000,
    num_proc: int = 1,
) -> pa.Table:
    """Pack ``table`` in contiguous ``batch_rows`` slices using parallel C11 BFD when supported, else Python BFD."""
    if on_seq_length_overflow in ("truncate", "split"):
        native = pack_bfd_table_c11(
            table,
            seq_length,
            split_overflow=on_seq_length_overflow == "split",
            batch_rows=batch_rows,
            workers=num_proc,
        )
        if native is not None:
            return native
    return pack_table_in_batches(
        table,
        seq_length,
        lambda batch, length: pack_bfd_table(batch, length, on_seq_length_overflow=on_seq_length_overflow),
        batch_rows,
    )
