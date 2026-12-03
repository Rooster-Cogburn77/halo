"""The rows a row map emits for a dropped row, the predicate dropping them, and the report of what a filter dropped."""

import logging
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict

from halo.runtime.ranks import is_local_main_process

logger = logging.getLogger(__name__)

# The dropped share of a corpus past which the drop is a likely config bug, reported as a WARNING.
_HIGH_REJECTION_WARN_FRACTION = 0.5


def build_rejection_row(tokenizer=None, **tokenizer_kwargs) -> dict[str, list]:
    """The typed row a tokenizing map emits for a dropped row, each column a one-element list of the real type. Never
    ``None`` or ``[]``: a worker whose first batch is all rejected would infer a ``null`` column and fail casting the
    real batches. :func:`is_valid_example` drops it on the ``[0]`` attention mask."""
    if tokenizer is None:
        return {"input_ids": [0], "attention_mask": [0]}
    sample = tokenizer("sample", **tokenizer_kwargs)
    return {key: [0] if key == "attention_mask" else (list(values[:1]) or [0]) for key, values in sample.items()}


def _blank_text(content: Any) -> Any:
    """``content`` with its text emptied, in its own shape; a non-text part stays content-bearing, so is refused."""
    if not isinstance(content, list):
        return ""
    if any(part.get("type") != "text" for part in content):
        raise ValueError(f"Only text content can be blanked, got parts of type {[p.get('type') for p in content]}.")
    return [{**part, "text": ""} for part in content]


def blank_conversation(messages: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """``messages`` with all text blanked, or one blank user turn. Keys and shapes stay, matching the Arrow struct."""
    if not messages:
        return [{"role": "user", "content": ""}]
    return [{**message, "content": _blank_text(message.get("content"))} for message in messages]


def is_content_bearing(value: Any) -> bool:
    """Not ``None``, a blank string or an empty list; a message or text-part list only when some text is non-blank."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        if not value:
            return False
        if all(isinstance(item, dict) and ("role" in item or "content" in item) for item in value):
            return any(is_content_bearing(item.get("content")) for item in value)
        if all(isinstance(item, dict) and item.get("type") == "text" for item in value):
            return any(is_content_bearing(item.get("text")) for item in value)
    return True


def is_valid_example(row: dict[str, Any], filter_field: str = "input_ids") -> bool:
    """A content-bearing ``filter_field`` and an ``attention_mask``, where present, that is not all zero."""
    if not is_content_bearing(row.get(filter_field)):
        return False
    mask = row.get("attention_mask")
    return mask is None or any(mask)


def _integer_lists(column: pa.ChunkedArray) -> bool:
    """A list or large list of integers: how the tokenizing maps store ``input_ids`` and ``attention_mask``."""
    kind = column.type
    return (pa.types.is_list(kind) or pa.types.is_large_list(kind)) and pa.types.is_integer(kind.value_type)


def _shortest_list(column: pa.ChunkedArray) -> int | None:
    """Length of the shortest present list; None when every list is null."""
    return pc.min(pc.list_value_length(column)).as_py()


def has_rejected_rows(dataset: Dataset, filter_field: str = "input_ids") -> bool:
    """Whether a row of ``dataset`` can fail :func:`is_valid_example`, read off its Arrow columns instead of one row at
    a time. False only when no row can; True whenever one might, so the caller then runs the filter that decides. A
    column that is not an integer list, a null entry or a zero answers True for the same reason."""
    if len(dataset) == 0:
        return False
    names = dataset.data.column_names
    if filter_field not in names:
        return True
    content = dataset.data.column(filter_field)
    if not _integer_lists(content):
        return True
    if content.null_count or not _shortest_list(content):
        return True
    if "attention_mask" not in names:
        return False
    mask = dataset.data.column("attention_mask")
    if not _integer_lists(mask):
        return True
    # A null mask reads as None, which the predicate accepts.
    shortest = _shortest_list(mask)
    if shortest is None:
        return False
    if shortest == 0:
        return True
    values = pc.list_flatten(mask)
    if values.null_count:
        return True
    return pc.min(values).as_py() == 0


def dataset_total_size(dataset: Dataset | DatasetDict) -> int:
    if isinstance(dataset, Dataset):
        return len(dataset)
    return sum(len(ds) for ds in dataset.values())


def report_rejected_rows(original_size: int, kept_size: int, context: str) -> None:
    """A WARNING past :data:`_HIGH_REJECTION_WARN_FRACTION`, as a vanishing corpus is a config bug; INFO below."""
    if not is_local_main_process():
        return
    rejected = original_size - kept_size
    fraction = rejected / original_size if original_size > 0 else 0.0
    message = f"Filtered out {rejected}/{original_size} examples ({100 * fraction:.1f}%) rejected during {context}"
    if fraction >= _HIGH_REJECTION_WARN_FRACTION:
        logger.warning(
            f"{message}. A rejection rate this high usually means a config bug — an "
            f"assistant_message_template that never matches the rendered turns, a wrong "
            f"conversation/text field, or a max_length below the typical sequence length."
        )
    else:
        logger.info(message)
