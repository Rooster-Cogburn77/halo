#!/usr/bin/env python
"""Bit-exact parity and edge-case tests for fast raw-text tokenization, BFD packing and local parquet loading."""

import os
import shutil
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset
from tokenizers import AddedToken, Regex, Tokenizer, models, normalizers, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from trl.data_utils import _pack_bfd

from halo.data.pipeline import native_text_ops
from halo.data.pipeline.bfd_packing import pack_bfd_batches, pack_bfd_table, pack_table_in_batches
from halo.data.pipeline.coordinated_map import coordinated_pack, scratch_dataset_maps
from halo.data.pipeline.native_text_ops import _QWEN3_REGEX, _TEKKEN_REGEX, _byte_level_u2b_trans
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


def _tekken_bpe_tokenizer(*, ignore_merges: bool = True):
    """Synthetic Tekken ByteLevel BPE tokenizer matching Mistral Small 4's exact pre-tokenizer contract."""
    b2u = {ord(v): chr(k) for k, v in _byte_level_u2b_trans().items()}
    vocab: dict[str, int] = {b2u[byte_val]: byte_val for byte_val in range(256)}
    merges: list[tuple[str, str]] = []
    next_id = 256
    for left, right in (
        ("h", "e"),
        ("he", "l"),
        ("hel", "l"),
        ("hell", "o"),
        (b2u[0x20], "w"),
        (b2u[0x20] + "w", "o"),
        (b2u[0x20] + "wo", "r"),
        (b2u[0x20] + "wor", "l"),
        (b2u[0x20] + "worl", "d"),
    ):
        vocab[left + right] = next_id
        merges.append((left, right))
        next_id += 1
    backend = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=ignore_merges))
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_TEKKEN_REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False),
        ]
    )
    backend.add_special_tokens(
        [
            AddedToken("<eos>", special=True),
            AddedToken("[INST]", special=True),
            AddedToken("<SPECIAL_1>", special=True),
        ]
    )
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>")


@pytest.mark.parametrize("ignore_merges", [True, False])
@pytest.mark.parametrize("pack_sequences", [True, False])
@pytest.mark.parametrize("append_eos", [True, False])
def test_native_c11_tekken_matches_hf_row_processor(tmp_path, ignore_merges, pack_sequences, append_eos):
    """C11 Tekken BPE matches ``build_text_row_processor`` across ASCII, BMP Unicode, fallbacks, nulls and truncation."""
    tokenizer = _tekken_bpe_tokenizer(ignore_merges=ignore_merges)
    texts = [
        "hello world 12345!!",
        "  leading   spaces\r\n\ttrailing   ",
        "Café naïve — “quoted” text… a\u00a0b",
        "A\u4e00B A\u4e00b AB ab/cd /ef //\n/z",
        "\u0301A \u0301a \u0301\u0302A \u0301",
        " !!\r\n/x",
        " //\r\n",
        " \u0301A !\u0301A A\u0301B",
        "  !  \r\n  x",
        "\u2003\u2003x \u00a0a \t!",
        "bracket [1] and x < y",
        "contains [INST] token",
        "contains <SPECIAL_1> tag",
        "emoji 🚀 fallback",
        "",
        None,
        "hello world " * 8,
    ]
    dataset = Dataset.from_dict({"text": texts})
    config = PreprocessingConfig(
        model_name_or_path="synthetic-tekken",
        mode="text",
        text_field="text",
        max_length=10,
        pack_sequences=pack_sequences,
        append_eos=append_eos,
        num_proc=4,
    )
    row_processor = build_text_row_processor(
        tokenizer=tokenizer,
        max_length=config.max_length,
        text_field=config.text_field,
        append_eos=config.append_eos,
        truncate=not config.pack_sequences,
    )
    expected = [row for row in (row_processor({"text": t}) for t in texts) if row["attention_mask"] != [0]]
    if sys.platform.startswith("linux") and shutil.which("gcc"):
        assert native_text_ops.load_native_lib() is not None
    with scratch_dataset_maps(str(tmp_path / "maps")):
        actual = tokenize_text_dataset_batched(dataset, tokenizer, config, "train")
    assert actual["input_ids"] == [row["input_ids"] for row in expected]
    if pack_sequences:
        assert "attention_mask" not in actual.column_names
    else:
        assert actual["attention_mask"] == [row["attention_mask"] for row in expected]


@pytest.mark.parametrize("overflow", ["truncate", "split"])
@pytest.mark.parametrize("value_type", [pa.int32(), pa.int64()])
@pytest.mark.parametrize("with_labels", [False, True])
def test_native_c11_bfd_batches_match_trl_exactly(overflow, value_type, with_labels):
    """Parallel C11 BFD matches TRL's ``_pack_bfd`` schema and values bit for bit across dtypes and overflows."""
    rng = np.random.default_rng(19)
    lengths = np.where(rng.random(2_300) < 0.14, rng.integers(32, 105, 2_300), rng.integers(0, 29, 2_300))
    ids = [rng.integers(1, 500, int(n)).tolist() for n in lengths]
    cols = {"input_ids": pa.array(ids, type=pa.list_(value_type))}
    if with_labels:
        cols["labels"] = pa.array(
            [[-100 if i % 2 == 0 else tok for i, tok in enumerate(row)] for row in ids], type=pa.list_(value_type)
        )
    table = pa.table(cols)
    expected = pack_table_in_batches(
        table, 32, lambda batch, seq: _pack_bfd(batch, seq, on_seq_length_overflow=overflow), batch_rows=500
    )
    actual = pack_bfd_batches(table, 32, on_seq_length_overflow=overflow, batch_rows=500, num_proc=4)
    assert actual.schema == expected.schema
    assert actual.equals(expected)
    if sys.platform.startswith("linux") and shutil.which("gcc"):
        direct = native_text_ops.pack_bfd_table_c11(
            table, 32, split_overflow=overflow == "split", batch_rows=500, workers=4
        )
        assert direct is not None
        assert direct.equals(expected)


def test_native_c11_gracefully_falls_back_when_gcc_unavailable(tmp_path, monkeypatch):
    """Missing ``gcc`` falls back seamlessly to the Wave-1 threaded HF tokenizer and Python BFD."""
    monkeypatch.setattr(native_text_ops, "load_native_lib", lambda: None)
    tokenizer = _tekken_bpe_tokenizer(ignore_merges=True)
    dataset = Dataset.from_dict({"text": ["hello world", "foo bar 123"]})
    config = PreprocessingConfig(
        model_name_or_path="synthetic-tekken",
        mode="text",
        text_field="text",
        max_length=32,
        pack_sequences=True,
        append_eos=True,
        num_proc=2,
    )
    with scratch_dataset_maps(str(tmp_path / "maps")):
        tok_ds = tokenize_text_dataset_batched(dataset, tokenizer, config, "train")
    packed = pack_bfd_batches(tok_ds.data.table, 32, on_seq_length_overflow="truncate", batch_rows=10, num_proc=2)
    assert packed.num_rows == 1
    assert packed.column("seq_lengths").type == pa.list_(pa.int32())


def test_native_c11_tekken_executes_without_hf_fallback(monkeypatch):
    """Pure-BMP rows with no added tokens execute 100% inside C11 without invoking HF fallback."""
    if not (sys.platform.startswith("linux") and shutil.which("gcc")):
        pytest.skip("C11 native kernel requires Linux + gcc")

    def _forbid_fallback(*_args, **_kwargs):
        raise AssertionError("pure-BMP Tekken batch unexpectedly fell back to HF")

    monkeypatch.setattr(native_text_ops, "_encode_fallback_rows", _forbid_fallback)
    tokenizer = _tekken_bpe_tokenizer(ignore_merges=True)
    texts = [
        "hello world 12345!!",
        "  leading   spaces\r\n\ttrailing   ",
        "Café naïve — “quoted” text… a\u00a0b",
        "A\u4e00B A\u4e00b AB ab/cd /ef //\n/z",
        "\u0301A \u0301a \u0301\u0302A \u0301",
        " !!\r\n/x",
        " //\r\n",
        " \u0301A !\u0301A A\u0301B",
        "  !  \r\n  x",
        "\u2003\u2003x \u00a0a \t!",
    ]
    row_processor = build_text_row_processor(
        tokenizer=tokenizer, max_length=64, text_field="text", append_eos=True, truncate=False
    )
    expected = [row_processor({"text": t})["input_ids"] for t in texts]
    result = native_text_ops.tokenize_arrow_bpe_c11(
        pa.chunked_array([pa.array(texts, type=pa.string())]),
        tokenizer.backend_tokenizer,
        eos_id=tokenizer.eos_token_id,
        append_eos=True,
        truncate=False,
        max_length=64,
        workers=4,
    )
    assert result is not None
    arr, kept = result
    assert kept == len(texts)
    assert arr.to_pylist() == expected


def _qwen3_bpe_tokenizer(*, ignore_merges: bool = False):
    b2u = {ord(v): chr(k) for k, v in _byte_level_u2b_trans().items()}
    vocab = {b2u[b]: b for b in range(256)}
    merges, nid = [], 256
    for left, right in (
        ("d", "o"),
        ("do", "n"),
        ("'", "t"),
        ("'", "r"),
        ("'r", "e"),
        ("h", "e"),
        ("he", "l"),
        ("hel", "l"),
        ("hell", "o"),
        (b2u[0x20], "w"),
        (b2u[0x20] + "w", "o"),
        (b2u[0x20] + "wo", "r"),
        (b2u[0x20] + "wor", "l"),
        (b2u[0x20] + "worl", "d"),
    ):
        vocab[left + right] = nid
        merges.append((left, right))
        nid += 1
    vocab["unmergeable"] = nid
    be = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=ignore_merges))
    be.normalizer = normalizers.NFC()
    be.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(_QWEN3_REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )
    be.add_special_tokens(
        [
            AddedToken("<|endoftext|>", special=True),
            AddedToken("<|im_start|>", special=True),
            AddedToken("</think>", special=False),
        ]
    )
    return PreTrainedTokenizerFast(tokenizer_object=be, eos_token="<|endoftext|>")


@pytest.mark.parametrize("pack_sequences", [True, False])
@pytest.mark.parametrize("append_eos", [True, False])
def test_native_c11_qwen3_matches_hf_row_processor(tmp_path, pack_sequences, append_eos):
    tok = _qwen3_bpe_tokenizer(ignore_merges=False)
    texts = [
        "don't Don'T WE'RE we'Ve I'M they'LL she'D 'something 'rx 's 'S '\u017f",
        "hello world unmergeable 1234567890!!",
        "  leading   spaces\r\n\ttrailing   ",
        "Caf\u00e9 na\u00efve \u2014 \u201cquoted\u201d text\u2026 a\u00a0b",
        "decomposed Cafe\u0301 and \u212b and \u09c7\u09be and \u1100\u1161",
        "ab/cd /ef //\n/z !!\r\n/x //\r\n",
        " 's 't 're 've 'm 'll 'd   x\n\n   y",
        "contains <|im_start|> tag and </think> end",
        "emoji \U0001f680 fallback",
        "",
        None,
        "don't hello world " * 6,
    ]
    ds = Dataset.from_dict({"text": texts})
    cfg = PreprocessingConfig(
        model_name_or_path="synthetic-qwen3",
        mode="text",
        text_field="text",
        max_length=12,
        pack_sequences=pack_sequences,
        append_eos=append_eos,
        num_proc=4,
    )
    rp = build_text_row_processor(
        tokenizer=tok, max_length=cfg.max_length, text_field="text", append_eos=append_eos, truncate=not pack_sequences
    )
    exp = [row for row in (rp({"text": t}) for t in texts) if row["attention_mask"] != [0]]
    with scratch_dataset_maps(str(tmp_path / "maps-q3")):
        act = tokenize_text_dataset_batched(ds, tok, cfg, "train")
    assert act["input_ids"] == [r["input_ids"] for r in exp]
    if pack_sequences:
        assert "attention_mask" not in act.column_names
    else:
        assert act["attention_mask"] == [r["attention_mask"] for r in exp]


def test_native_c11_qwen3_executes_without_hf_fallback(monkeypatch):
    if not (sys.platform.startswith("linux") and shutil.which("gcc")):
        pytest.skip("Linux + gcc required")
    monkeypatch.setattr(
        native_text_ops,
        "_encode_fallback_rows",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("unexpected HF fallback")),
    )
    tok = _qwen3_bpe_tokenizer(ignore_merges=False)
    texts = [
        "don't Don'T WE'RE we'Ve I'M they'LL she'D 'something 'rx '\u017f",
        "hello world unmergeable 0123456789!!",
        "  leading   spaces\r\n\ttrailing   ",
        "Caf\u00e9 na\u00efve \u2014 \u201cquoted\u201d a\u00a0b \u4e00\u4e01",
        "ab/cd /ef //\n/z !!\r\n/x //\r\n",
        " 's 't 're 've 'm 'll 'd   x\n\n   y",
        "\u2003\u2003x \u00a0a \t!",
    ]
    rp = build_text_row_processor(tokenizer=tok, max_length=64, text_field="text", append_eos=True, truncate=False)
    exp = [rp({"text": t})["input_ids"] for t in texts]
    res = native_text_ops.tokenize_arrow_bpe_c11(
        pa.chunked_array([pa.array(texts, type=pa.string())]),
        tok.backend_tokenizer,
        eos_id=tok.eos_token_id,
        append_eos=True,
        truncate=False,
        max_length=64,
        workers=4,
    )
    assert res is not None and res[1] == len(texts) and res[0].to_pylist() == exp


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
