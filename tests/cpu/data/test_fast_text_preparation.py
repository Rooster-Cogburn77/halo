#!/usr/bin/env python
"""Bit-exact parity and edge-case tests for fast raw-text tokenization, BFD packing and local parquet loading."""

import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from trl.data_utils import _pack_bfd

from halo.data.pipeline.bfd_packing import pack_bfd_table, pack_table_in_batches
from halo.data.pipeline.coordinated_map import coordinated_pack, scratch_dataset_maps
from halo.data.pipeline.text_batch import supports_batched_text_tokenization, tokenize_text_dataset_batched
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources.loading import load_dataset_from_source, split_train_test
from tests.common.tiny_models import word_level_tokenizer

_WORDS = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", *(f"w{i}" for i in range(40)))


@pytest.mark.parametrize("pack_sequences", [False, True])
@pytest.mark.parametrize("append_eos", [True, False])
@pytest.mark.parametrize("num_proc", [1, 4])
def test_batched_text_tokenization_matches_row_processor_bit_for_bit(tmp_path, pack_sequences, append_eos, num_proc):
    """Token IDs, truncation, EOS appending, empty-row drops and attention_mask match the stock row processor."""
    tokenizer = word_level_tokenizer(_WORDS)
    docs = [
        "",
        "alpha beta gamma",
        None,
        " ".join(_WORDS[:20]),
        "delta",
        "",
        "epsilon zeta eta theta alpha beta gamma delta",
        "w0 w1 w2 w3 w4 w5 w6 w7 w8 w9",
    ] * 80
    dataset = Dataset.from_dict({"text": docs, "extra_col": list(range(len(docs)))})
    config = PreprocessingConfig(
        model_name_or_path="local-word-tok",
        mode="text",
        text_field="text",
        max_length=8,
        append_eos=append_eos,
        pack_sequences=pack_sequences,
        num_proc=num_proc,
    )
    row_fn = build_text_row_processor(
        tokenizer=tokenizer,
        max_length=config.max_length,
        text_field="text",
        append_eos=append_eos,
        truncate=not pack_sequences,
    )
    expected = [row for raw in docs if (row := row_fn({"text": raw}))["attention_mask"] != [0]]

    saved_trunc = tokenizer.backend_tokenizer.truncation
    saved_pad = tokenizer.backend_tokenizer.padding
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        assert supports_batched_text_tokenization(tokenizer, config)
        actual = tokenize_dataset(dataset, tokenizer, config, "train")

    assert tokenizer.backend_tokenizer.truncation == saved_trunc
    assert tokenizer.backend_tokenizer.padding == saved_pad
    assert actual["input_ids"] == [row["input_ids"] for row in expected]
    if pack_sequences:
        assert actual.column_names == ["input_ids"]
    else:
        assert set(actual.column_names) == {"input_ids", "attention_mask"}
        assert actual["attention_mask"] == [row["attention_mask"] for row in expected]


def test_indexed_datasets_preserve_order_and_disjoint_train_test_splits(tmp_path, monkeypatch):
    """Indexed splits (.select(), train_test_split / --test_size) must respect _indices with zero train/test leak."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tokenizer = word_level_tokenizer(_WORDS)
    docs = [f"alpha w{i}" for i in range(32)]
    full = Dataset.from_dict({"text": docs})

    # 1. Explicit reordered .select() through batched tokenization and scratch coordinated_pack.
    selected = full.select([7, 2, 15, 0, 11])
    assert selected._indices is not None
    config = PreprocessingConfig(
        model_name_or_path="local-word-tok",
        mode="text",
        max_length=12,
        pack_sequences=False,
        num_proc=2,
    )
    row_fn = build_text_row_processor(tokenizer, max_length=12, text_field="text", append_eos=True, truncate=True)
    expected_selected = [row_fn({"text": docs[i]})["input_ids"] for i in (7, 2, 15, 0, 11)]
    with scratch_dataset_maps(str(tmp_path / "scratch-sel")):
        tok_sel = tokenize_dataset(selected, tokenizer, config, "train")
    assert tok_sel["input_ids"] == expected_selected

    # Indexed dataset passed directly to coordinated_pack inside scratch_dataset_maps.
    sub_tok = tok_sel.select([3, 1])
    assert sub_tok._indices is not None
    with scratch_dataset_maps(str(tmp_path / "scratch-pack-sel")):
        packed_sel = coordinated_pack(sub_tok, seq_length=12, strategy="bfd", split="train", num_proc=2)
    flat_packed = [tok for row in packed_sel["input_ids"] for tok in row]
    expected_flat = expected_selected[3] + expected_selected[1]
    assert sorted(flat_packed) == sorted(expected_flat)
    assert len(flat_packed) == len(expected_flat)

    # 2. train_test_split (--test_size): train and test share ._data with disjoint ._indices -> zero leakage.
    split = split_train_test(full, test_size=0.25)
    assert split["train"]._indices is not None and split["test"]._indices is not None
    with scratch_dataset_maps(str(tmp_path / "scratch-split")):
        baked = preprocess_dataset(split, tokenizer, config)
    train_rows = [tuple(ids) for ids in baked["train"]["input_ids"]]
    test_rows = [tuple(ids) for ids in baked["test"]["input_ids"]]
    assert len(train_rows) == 24 and len(test_rows) == 8
    assert not (set(train_rows) & set(test_rows)), "train and test splits leaked across shared ._data"


def test_batched_text_tokenization_handles_empty_missing_field_and_all_rejected(tmp_path):
    """Empty splits return typed zero-row datasets; missing text_field and all-rejected splits raise ValueError."""
    tokenizer = word_level_tokenizer(_WORDS)
    config = PreprocessingConfig(model_name_or_path="local-word-tok", mode="text", max_length=16, num_proc=2)

    with scratch_dataset_maps(str(tmp_path / "scratch-empty")):
        empty = Dataset.from_dict({"text": ["seed"]}).select([])
        out = tokenize_text_dataset_batched(empty, tokenizer, config, "train")
        assert len(out) == 0
        assert set(out.column_names) == {"input_ids", "attention_mask"}

    with scratch_dataset_maps(str(tmp_path / "scratch-rejected")):
        rejected = Dataset.from_dict({"text": ["", None, ""]})
        with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
            tokenize_dataset(rejected, tokenizer, config, "train")

    missing_cfg = PreprocessingConfig(
        model_name_or_path="local-word-tok", mode="text", text_field="missing_col", max_length=16, num_proc=2
    )
    with scratch_dataset_maps(str(tmp_path / "scratch-missing")):
        present = Dataset.from_dict({"text": ["alpha beta"]})
        with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
            tokenize_dataset(present, tokenizer, missing_cfg, "train")


@pytest.mark.parametrize("overflow", ["truncate", "split"])
@pytest.mark.parametrize("value_type", [pa.int32(), pa.int64()])
@pytest.mark.parametrize("with_labels", [False, True])
def test_pack_bfd_table_matches_trl_exactly(overflow, value_type, with_labels):
    """Fast Arrow BFD matches TRL's ``_pack_bfd`` across empty rows, overflows, dtypes and multi-column tables."""
    rng = np.random.default_rng(7)
    lengths = np.where(rng.random(1_250) < 0.12, rng.integers(32, 110, 1_250), rng.integers(0, 28, 1_250))
    ids = [rng.integers(1, 500, int(n)).tolist() for n in lengths]
    cols = {"input_ids": pa.array(ids, type=pa.list_(value_type))}
    if with_labels:
        labels = [[-100 if i % 2 == 0 else tok for i, tok in enumerate(row)] for row in ids]
        cols["labels"] = pa.array(labels, type=pa.list_(value_type))
    table = pa.table(cols)

    expected = pack_table_in_batches(
        table, 32, lambda batch, seq: _pack_bfd(batch, seq, on_seq_length_overflow=overflow), batch_rows=500
    )
    actual = pack_table_in_batches(
        table, 32, lambda batch, seq: pack_bfd_table(batch, seq, on_seq_length_overflow=overflow), batch_rows=500
    )

    assert actual.schema == expected.schema
    assert actual.to_pydict() == expected.to_pydict()


def test_scratch_preprocess_and_local_parquet_round_trip(tmp_path, monkeypatch):
    """Plain local parquet loads without writing HF_DATASETS_CACHE, stamps a changing _fingerprint, and bakes cleanly."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache_dir))

    parquet_path = tmp_path / "docs.parquet"
    rows = [{"text": f"alpha beta w{i % 30} w{(i * 7) % 30}"} for i in range(250)]
    pq.write_table(pa.Table.from_pylist(rows), str(parquet_path))

    loaded = load_dataset_from_source(str(parquet_path))
    assert "train" in loaded and len(loaded["train"]) == 250
    assert loaded["train"]["text"][:3] == [row["text"] for row in rows[:3]]
    assert os.listdir(cache_dir) == []
    fp1 = loaded["train"]._fingerprint
    assert isinstance(fp1, str) and len(fp1) == 32

    # Replacing the file in place must change _fingerprint so downstream caches invalidate.
    rows2 = [{"text": f"gamma delta w{i % 30}"} for i in range(251)]
    pq.write_table(pa.Table.from_pylist(rows2), str(parquet_path))
    fp2 = load_dataset_from_source(str(parquet_path))["train"]._fingerprint
    assert fp2 != fp1

    # Parquet carrying HF custom metadata falls back cleanly to HF load_dataset.
    hf_parquet = tmp_path / "hf_meta.parquet"
    Dataset.from_list(rows[:10]).to_parquet(str(hf_parquet))
    loaded_hf = load_dataset_from_source(str(hf_parquet))
    assert len(loaded_hf["train"]) == 10

    tokenizer = word_level_tokenizer(_WORDS)
    config = PreprocessingConfig(
        model_name_or_path="local-word-tok",
        mode="text",
        max_length=16,
        pack_sequences=True,
        packing_strategy="bfd",
        num_proc=4,
    )
    with scratch_dataset_maps(str(tmp_path / "bake-scratch")):
        baked = preprocess_dataset(loaded, tokenizer, config)["train"]
    assert set(baked.column_names) == {"input_ids", "seq_lengths"}
    assert len(baked) > 0 and all(sum(row["seq_lengths"]) == len(row["input_ids"]) for row in baked)

    # Empty split refusal holds inside scratch_dataset_maps too.
    empty = Dataset.from_dict({"input_ids": [[1, 2]]}).select([])
    with (
        scratch_dataset_maps(str(tmp_path / "empty-pack-scratch")),
        pytest.raises(ValueError, match="Cannot pack the eval split"),
    ):
        coordinated_pack(empty, 16, "bfd", split="eval", num_proc=2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
