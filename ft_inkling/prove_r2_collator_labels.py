"""Prove the R2 rows' thinking channel is a real training target under Halo 1.3.0's own SFT path — the image's code.

This script reconstructs the run the way `scripts/training/sft.py` builds it inside
`public.ecr.aws/whitecircle/halo:hopper-1.3.0`, for a text dataset on Inkling-2-Mini:

    processor = AutoProcessor.from_pretrained(...)   -> processor.tokenizer
    mark_processor_rendered_rows(tokenizer)
    tokenizer = configure_run_tokenizer(args, tokenizer, max_length)     (pad token, chat template, eos)
    install_resolved_tokenizer(processor, tokenizer)
    apply_text_path_padding_side(tokenizer, vlm_run=False)
    build_chat_row_processor(tokenizer, ...)                              (the chat template render + tokenize)
    select_data_collator(tokenizer, packing, train_on_completions_only)   (the run's own collator)

It must run with the lane folder at /lane and `PYTHONPATH=/workspace` (NOT with a checkout mounted over /workspace), so
`halo` is the image's code the live job runs. It measures each row's labels, requires the assistant's
`<|content_thinking|>` and `<|content_text|>` markers unmasked, at least 120 unmasked target tokens a row, and the
`<answer>` block inside the target. Exits 1 with `R2_COLLATOR_LABELS_FAILED` on any failure — which is what this
prints under the current config, because this image's span code reads no segment closer and masks the thinking segment
(see `R2_MASKING_FORENSICS.md`; `eos_token: "<|end_message|>"` is the kit-clean fix).
"""

# A command-line tool: its printed output is the product.
# ruff: noqa: T201

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import yaml  # noqa: E402
from transformers import AutoConfig, AutoProcessor, GenerationConfig  # noqa: E402

from halo.data.collators.factory import select_data_collator  # noqa: E402
from halo.data.pipeline.text_rows import build_chat_row_processor, text_render_kwargs  # noqa: E402
from halo.data.turn_markers import resolve_eos_token_ids  # noqa: E402
from halo.entrypoints.model_setup import apply_text_path_padding_side, install_resolved_tokenizer  # noqa: E402
from halo.model_loading.tokenizer_setup import configure_run_tokenizer, mark_processor_rendered_rows  # noqa: E402

THINKING_MARKER = "<|content_thinking|>"
TEXT_MARKER = "<|content_text|>"
MIN_UNMASKED_TOKENS = 120


def token_id(tokenizer, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{text!r} is not one token: {ids}")
    return ids[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prove the R2 rows' thinking channel is unmasked by Halo's SFT path.")
    parser.add_argument("--rows", type=Path, default=HERE / "data" / "sft_train_r2.jsonl")
    parser.add_argument("--config", type=Path, default=HERE / "configs" / "sft_lora_r2_thinking.yaml")
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model, revision = config["model_name_or_path"], config.get("model_revision")
    template = config["assistant_message_template"]
    processor = AutoProcessor.from_pretrained(model, revision=revision)
    tokenizer = processor.tokenizer
    mark_processor_rendered_rows(tokenizer)
    tokenizer = configure_run_tokenizer(
        SimpleNamespace(
            added_special_tokens=None,
            eos_token=config.get("eos_token"),
            bos_token=None,
            pad_token=config.get("pad_token") or "<|endoftext|>",
            chat_template=config.get("chat_template"),
            force_chat_template=bool(config.get("force_chat_template", False)),
            reasoning_effort_field=config.get("reasoning_effort_field"),
            tokenizer_backend="hf",
        ),
        None,
        tokenizer,
        config["max_length"],
        embeddings_sharded=lambda m: False,
    )
    install_resolved_tokenizer(processor, tokenizer)
    apply_text_path_padding_side(tokenizer, False)
    try:
        model_config = AutoConfig.from_pretrained(model, revision=revision)
    except Exception as exc:  # the collator does not need it; the eos set falls back to the tokenizer's own
        print(f"[note] AutoConfig not read ({type(exc).__name__}); the collator runs with the tokenizer's eos")
        model_config = None
    try:
        generation_config = GenerationConfig.from_pretrained(model, revision=revision)
    except Exception:  # noqa: BLE001
        generation_config = None
    eos_token_ids = resolve_eos_token_ids(tokenizer, model_config, generation_config)

    render_args = SimpleNamespace(
        conversation_field=config.get("conversation_field", "messages"),
        system_prompt=config.get("system_prompt"),
        model_supports_system_role=config.get("model_supports_system_role", True),
        interleaved_thinking=config.get("interleaved_thinking", False),
        tools_field=config.get("tools_field"),
        reasoning_effort_field=config.get("reasoning_effort_field"),
    )
    process_row = build_chat_row_processor(
        tokenizer=tokenizer,
        max_length=config["max_length"],
        add_generation_prompt=False,
        eos_token_ids=eos_token_ids,
        **text_render_kwargs(render_args),
    )
    collator = select_data_collator(
        tokenizer=tokenizer,
        train_on_completions_only=config.get("train_on_completions_only", True),
        packing=config.get("packing", False),
        assistant_message_template=template,
        model_config=model_config,
        generation_config=generation_config,
    )
    thinking_id, text_id = token_id(tokenizer, THINKING_MARKER), token_id(tokenizer, TEXT_MARKER)
    bounds = getattr(collator, "span_bounds", None)
    bounds = bounds._asdict() if hasattr(bounds, "_asdict") else (dict(bounds) if bounds is not None else None)

    rows = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines() if line.strip()]
    picked = rows[: args.n]
    results, failures = [], []
    for row_ in picked:
        encoded = process_row(row_)
        if "input_ids" not in encoded:
            failures.append(f"{row_['id']}: the trainer's row processor rejected the row")
            continue
        # The packing step (`coordinated_pack`) emits each document's length; one short row is one document.
        example = {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"],
                   "seq_lengths": [len(encoded["input_ids"])]}
        batch = collator([example])
        ids = batch["input_ids"][0].tolist()
        labels = batch["labels"][0].tolist()
        unmasked = [k for k, label in enumerate(labels) if label != -100]
        decoded = tokenizer.decode([labels[k] for k in unmasked], skip_special_tokens=False)
        thinking_positions = [k for k, token in enumerate(ids) if token == thinking_id]
        text_positions = [k for k, token in enumerate(ids) if token == text_id]
        assistant_thinking_unmasked = bool(thinking_positions) and labels[thinking_positions[-1]] != -100
        assistant_text_unmasked = bool(text_positions) and labels[text_positions[-1]] != -100
        record = {
            "id": row_["id"],
            "total_tokens": len(ids),
            "unmasked_target_tokens": len(unmasked),
            "thinking_markers": len(thinking_positions),
            "text_markers": len(text_positions),
            "assistant_thinking_unmasked": assistant_thinking_unmasked,
            "assistant_text_unmasked": assistant_text_unmasked,
            "answer_in_target": "<answer>" in decoded,
            "target_snippet": decoded[:160],
        }
        results.append(record)
        if not thinking_positions:
            failures.append(f"{row_['id']}: no {THINKING_MARKER} token reached the collator")
        elif not assistant_thinking_unmasked:
            failures.append(f"{row_['id']}: the assistant's {THINKING_MARKER} is masked")
        elif not text_positions:
            failures.append(f"{row_['id']}: no {TEXT_MARKER} token reached the collator")
        elif not assistant_text_unmasked:
            failures.append(f"{row_['id']}: the assistant's {TEXT_MARKER} is masked")
        elif len(unmasked) < MIN_UNMASKED_TOKENS:
            failures.append(f"{row_['id']}: {len(unmasked)} unmasked target tokens, below {MIN_UNMASKED_TOKENS}")
        elif "<answer>" not in decoded:
            failures.append(f"{row_['id']}: the unmasked target holds no <answer> block")

    stats = {
        "schema": "ft-inkling/r2-collator-labels-v2",
        "model": model,
        "revision": revision,
        "config": str(args.config),
        "collator": type(collator).__name__,
        "span_bounds": bounds,
        "eos_token_ids": sorted(eos_token_ids),
        "rows_checked": len(picked),
        "rows_passing": len(picked) - len(failures),
        "min_unmasked_tokens": MIN_UNMASKED_TOKENS,
        "thinking_unmasked_on_every_row": all(r["assistant_thinking_unmasked"] for r in results),
        "text_unmasked_on_every_row": all(r["assistant_text_unmasked"] for r in results),
        "failures": failures,
        "per_row": results,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(stats, indent=2, sort_keys=True))
    ok = len(picked) >= 4 and not failures
    print("R2_COLLATOR_LABELS_OK" if ok else "R2_COLLATOR_LABELS_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
