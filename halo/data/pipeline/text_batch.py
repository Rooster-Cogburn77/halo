"""Multi-threaded raw-text tokenization over Arrow string columns using HF fast backends."""

import hashlib
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, NoReturn

import numpy as np
import pyarrow as pa
from datasets import Dataset

from halo.data.pipeline.coordinated_map import is_scratch_dataset_maps_active, resolve_map_num_proc
from halo.data.pipeline.native_text_ops import tokenize_arrow_bpe_c11
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy
from halo.runtime.ranks import get_global_rank

logger = logging.getLogger(__name__)

# Rows encoded per worker call: keeps peak Python string memory small while overlapping GIL work behind Rust BPE.
_TEXT_BATCH_CHUNK_ROWS = 500


def _raise_all_rejected(split_name: str, original_len: int, max_length: int) -> NoReturn:
    raise ValueError(
        f"Every example in the '{split_name}' split was dropped during tokenization "
        f"({original_len} → 0). The usual cause is a wrong field name (check conversation_field / text_field) "
        f"or an assistant_message_template that does not match the rendered assistant turn, "
        f"not max_length={max_length}. Inspect one raw example against the config."
    )


def _extract_text_column(dataset: Dataset, field: str) -> pa.ChunkedArray:
    """Zero-copy Arrow column when unindexed; applies ``_indices`` when sliced, shuffled or split."""
    if dataset._indices is None:
        return dataset.data.column(field)
    return dataset.select_columns([field]).with_format("arrow")[:].column(field)


def _restore_backend_state(backend: Any, truncation: dict[str, Any] | None, padding: dict[str, Any] | None) -> None:
    if truncation is None:
        backend.no_truncation()
    else:
        backend.enable_truncation(**truncation)
    if padding is None:
        backend.no_padding()
    else:
        backend.enable_padding(**padding)


def _encode_text_chunk(
    text_column: pa.ChunkedArray,
    start: int,
    chunk_rows: int,
    backend: Any,
    eos_id: int | None,
    append_eos: bool,
    truncate: bool,
    max_length: int,
) -> pa.ListArray | None:
    raw_batch = text_column.slice(start, chunk_rows).to_pylist()
    valid_texts = [text for text in raw_batch if isinstance(text, str) and text]
    if not valid_texts:
        return None
    encodings = backend.encode_batch_fast(valid_texts, add_special_tokens=False)
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else None
    chunk_ids: list[list[int]] = []
    append_row = chunk_ids.append
    for encoding in encodings:
        ids = encoding.ids
        if cap is not None and len(ids) > cap:
            del ids[cap:]
        if add_eos:
            ids.append(eos_id)
        if ids:
            append_row(ids)
    if not chunk_ids:
        return None
    return pa.array(chunk_ids, type=pa.list_(pa.int32()))


def _build_attention_mask_chunks(id_chunks: list[pa.ListArray]) -> pa.ChunkedArray:
    mask_chunks = [
        pa.ListArray.from_arrays(chunk.offsets, pa.array(np.ones(int(chunk.offsets[-1].as_py()), dtype=np.int8)))
        for chunk in id_chunks
    ]
    return pa.chunked_array(mask_chunks, type=pa.list_(pa.int8()))


def supports_batched_text_tokenization(tokenizer: Any, config: PreprocessingConfig) -> bool:
    """Whether a raw-text split can run through the shared fast Rust tokenizer in memory."""
    return (
        config.mode == "text"
        and not config.train_on_completions_only
        and is_scratch_dataset_maps_active()
        and type(tokenizer) is not GigatokenTokenizerProxy
        and bool(getattr(tokenizer, "is_fast", False))
        and (
            getattr(tokenizer, "_c11_tokenizer_json_path", None) is not None
            or getattr(tokenizer, "backend_tokenizer", None) is not None
        )
        and not getattr(tokenizer, "split_special_tokens", False)
    )


def tokenize_text_dataset_batched(
    dataset: Dataset,
    tokenizer: Any,
    config: PreprocessingConfig,
    split_name: str = "train",
) -> Dataset:
    """Tokenize a raw-text split directly into Arrow ``int32`` ``input_ids`` (and ``int8`` ``attention_mask`` when
    unpacked), dropping empty/non-str rows inline and raising on an all-rejected non-empty split."""
    operation_name = f"map operation (tokenizing {split_name})"
    rank = get_global_rank()
    logger.info(f"[{operation_name}] Main (rank {rank})...")
    original_len = len(dataset)
    if original_len == 0:
        columns: dict[str, pa.Array] = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
        if not config.pack_sequences:
            columns["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
        logger.info(f"[{operation_name}] Main (rank {rank}) completed")
        efp = (
            hashlib.md5(f"{dataset._fingerprint}|empty|{split_name}|{config.pack_sequences}".encode()).hexdigest()
            if dataset._fingerprint
            else None
        )
        return Dataset(pa.table(columns), fingerprint=efp) if efp else Dataset(pa.table(columns))

    if config.text_field not in dataset.column_names:
        _raise_all_rejected(split_name, original_len, config.max_length)

    text_column = _extract_text_column(dataset, config.text_field)
    tok_json = getattr(tokenizer, "_c11_tokenizer_json_path", None)
    eos_id = tokenizer.eos_token_id
    truncate = not config.pack_sequences
    starts = list(range(0, original_len, _TEXT_BATCH_CHUNK_ROWS))
    workers = resolve_map_num_proc(config.num_proc)
    previous_parallelism = os.environ.get("TOKENIZERS_PARALLELISM")
    # Disable inner Rayon so one shared backend runs lock-free across Python threads with GIL overlapped.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    backend = None
    saved_truncation = None
    saved_padding = None
    native_result = None
    try:
        if tok_json is not None:
            native_result = tokenize_arrow_bpe_c11(
                text_column,
                None,
                eos_id=eos_id,
                append_eos=config.append_eos,
                truncate=truncate,
                max_length=config.max_length,
                workers=workers,
                tokenizer_json_path=tok_json,
                tokenizer_owner=tokenizer,
            )
        if native_result is None:
            backend = tokenizer.backend_tokenizer
            saved_truncation = backend.truncation
            saved_padding = backend.padding
            backend.no_truncation()
            backend.no_padding()
            native_result = tokenize_arrow_bpe_c11(
                text_column,
                backend,
                eos_id=eos_id,
                append_eos=config.append_eos,
                truncate=truncate,
                max_length=config.max_length,
                workers=workers,
                tokenizer_json_path=tok_json,
                tokenizer_owner=tokenizer,
            )
        if native_result is not None:
            raw_chunks = [native_result[0]] if native_result[1] > 0 else []
        elif workers <= 1 or len(starts) <= 1:
            raw_chunks = [
                _encode_text_chunk(
                    text_column,
                    start,
                    _TEXT_BATCH_CHUNK_ROWS,
                    backend,
                    eos_id,
                    config.append_eos,
                    truncate,
                    config.max_length,
                )
                for start in starts
            ]
        else:
            with ThreadPoolExecutor(max_workers=min(workers, len(starts))) as pool:
                raw_chunks = list(
                    pool.map(
                        lambda start: _encode_text_chunk(
                            text_column,
                            start,
                            _TEXT_BATCH_CHUNK_ROWS,
                            backend,
                            eos_id,
                            config.append_eos,
                            truncate,
                            config.max_length,
                        ),
                        starts,
                    )
                )
    finally:
        if backend is not None:
            _restore_backend_state(backend, saved_truncation, saved_padding)
        if previous_parallelism is None:
            os.environ.pop("TOKENIZERS_PARALLELISM", None)
        else:
            os.environ["TOKENIZERS_PARALLELISM"] = previous_parallelism

    id_chunks = [chunk for chunk in raw_chunks if chunk is not None]
    kept_len = sum(len(chunk) for chunk in id_chunks)
    if kept_len == 0:
        _raise_all_rejected(split_name, original_len, config.max_length)

    report_rejected_rows(
        original_len,
        kept_len,
        f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
    )
    table_columns: dict[str, pa.ChunkedArray] = {"input_ids": pa.chunked_array(id_chunks, type=pa.list_(pa.int32()))}
    if not config.pack_sequences:
        table_columns["attention_mask"] = _build_attention_mask_chunks(id_chunks)
    logger.info(f"[{operation_name}] Main (rank {rank}) completed")
    total_toks = sum(int(chunk.offsets[-1].as_py()) for chunk in id_chunks)
    fp_src = (
        f"{dataset._fingerprint}|tok|{split_name}|{config.text_field}|{config.model_name_or_path}|"
        f"{config.max_length}|{config.pack_sequences}|{config.append_eos}|{eos_id}|{kept_len}|{total_toks}"
    )
    fp = hashlib.md5(fp_src.encode()).hexdigest() if dataset._fingerprint else None
    return Dataset(pa.table(table_columns), fingerprint=fp) if fp else Dataset(pa.table(table_columns))
