"""Forensic: why live `sft.py` trained 54 tokens/row, and which kit-clean YAML restores the thinking targets.

Run INSIDE `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with the lane folder mounted at /lane (NOT over /workspace)
and `PYTHONPATH=/workspace`, so every `halo` import is the image's own code — the code the live job ran — not the
checkout's. The live job logged `DataCollatorForCompletionOnlyLMWithPacking`, and its `SpanBounds` (this image's)
carries `turn_opener` and `injected_block` only: no segment closer. A turn's thinking segment ends at
`<|end_message|>`, which the checkpoint does not declare as eos, so with the current YAML that span ends `-1` (masked)
and only the text segment trains — exactly the measured 54.0 tokens/row.

This diagnostic reconstructs the live construction (`AutoProcessor` -> `processor.tokenizer` -> `configure_run_tokenizer`
-> `install_resolved_tokenizer` -> `build_chat_row_processor` -> `select_data_collator`) on the first 8 rows under the
current YAML, then tests kit-clean YAML candidates:

  E. `eos_token: "<|end_message|>"` — the closer joins the eos set, so each segment trains;
  D. `train_on_completions_only: false` — the whole row trains;
  A. `chat_template: <checkpoint chat_template.jinja>` + `force_chat_template: true` (expected ineffective here: this
     image's span code reads no segment closer);
  B. `text_only_model: true` (expected ineffective: the same span code, same eos set);
  C. `reasoning_effort_field: reasoning_effort` (+ a row carrying `reasoning_effort: low`), checked for the reject and
     the rendered level, not for masking.

Prints `R2_FORENSIC_FIX_VERIFIED` when a kit-clean YAML gives 8/8 rows with the assistant's `<|content_thinking|>` and
`<|content_text|>` unmasked (>= 120 target tokens a row) and `sft.py`'s parser accepts every key; else
`R2_FORENSIC_KIT_BLOCKED`. Never edits `halo/`, the lane config or the rows.
"""

# A command-line tool: its printed output is the product.
# ruff: noqa: T201

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import yaml  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from transformers import AutoConfig, AutoProcessor, AutoTokenizer, GenerationConfig  # noqa: E402
from trl import SFTConfig  # noqa: E402

from halo.configs.parallelism_arguments import ParallelismArguments  # noqa: E402
from halo.configs.script_arguments import ModelArguments  # noqa: E402
from halo.configs.sft import SFTScriptArguments  # noqa: E402
from halo.data.collators.factory import select_data_collator  # noqa: E402
from halo.data.pipeline.text_rows import build_chat_row_processor, text_render_kwargs  # noqa: E402
from halo.data.turn_markers import resolve_eos_token_ids  # noqa: E402
from halo.entrypoints.model_setup import apply_text_path_padding_side, install_resolved_tokenizer  # noqa: E402
from halo.model_loading.tokenizer_setup import (  # noqa: E402
    configure_run_tokenizer,
    mark_processor_rendered_rows,
    reject_unrendered_reasoning_effort,
)

THINKING = "<|content_thinking|>"
TEXT = "<|content_text|>"
MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"


def args_for(cfg, *, chat_template=None, force=False, reasoning_effort_field=None, eos_token=None) -> SimpleNamespace:
    """The `CommonScriptArguments` fields `configure_run_tokenizer` reads, at the lane config's values."""
    return SimpleNamespace(
        added_special_tokens=None,
        eos_token=eos_token,
        bos_token=None,
        pad_token=cfg.get("pad_token") or "<|endoftext|>",
        chat_template=chat_template,
        force_chat_template=force,
        reasoning_effort_field=reasoning_effort_field,
        tokenizer_backend="hf",
    )


def marker_id(tok, text: str) -> int:
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{text!r} is not one token: {ids}")
    return ids[0]


def render_args_for(cfg, reasoning_effort_field=None) -> SimpleNamespace:
    return SimpleNamespace(
        conversation_field=cfg.get("conversation_field", "messages"),
        system_prompt=cfg.get("system_prompt"),
        model_supports_system_role=cfg.get("model_supports_system_role", True),
        interleaved_thinking=cfg.get("interleaved_thinking", False),
        tools_field=cfg.get("tools_field"),
        reasoning_effort_field=reasoning_effort_field,
    )


def measure(cfg, rows, *, processor_backed=True, chat_template=None, force=False, eos_token=None,
            completions=True, reasoning_effort_field=None) -> dict:
    """The live construction on 8 rows, measured through the run's own text collator."""
    if processor_backed:
        processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
        tok = processor.tokenizer
        mark_processor_rendered_rows(tok)
    else:
        processor = None
        tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tok = configure_run_tokenizer(args_for(cfg, chat_template=chat_template, force=force,
                                           reasoning_effort_field=reasoning_effort_field, eos_token=eos_token),
                                  None, tok, cfg["max_length"], embeddings_sharded=lambda m: False)
    if processor is not None:
        install_resolved_tokenizer(processor, tok)
    apply_text_path_padding_side(tok, False)
    model_config = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    try:
        generation_config = GenerationConfig.from_pretrained(MODEL, revision=REVISION)
    except Exception:  # noqa: BLE001
        generation_config = None
    eos = resolve_eos_token_ids(tok, model_config, generation_config)
    thinking_id, text_id = marker_id(tok, THINKING), marker_id(tok, TEXT)
    render = render_args_for(cfg, reasoning_effort_field)
    row_map = build_chat_row_processor(tokenizer=tok, max_length=cfg["max_length"], add_generation_prompt=False,
                                       eos_token_ids=eos, **text_render_kwargs(render))
    encoded = [row_map(row) for row in rows]
    collator = select_data_collator(tokenizer=tok, train_on_completions_only=completions, packing=True,
                                    assistant_message_template=cfg["assistant_message_template"],
                                    model_config=model_config, generation_config=generation_config)
    measured = []
    for enc in encoded:
        example = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                   "seq_lengths": [len(enc["input_ids"])]}
        batch = collator([example])
        ids = batch["input_ids"][0].tolist()
        labels = batch["labels"][0].tolist()
        thinking_at = [k for k, t in enumerate(ids) if t == thinking_id]
        text_at = [k for k, t in enumerate(ids) if t == text_id]
        unmasked = [k for k, v in enumerate(labels) if v != -100]
        measured.append({
            "tokens": len(ids),
            "unmasked": len(unmasked),
            "assistant_thinking_unmasked": bool(thinking_at) and labels[thinking_at[-1]] != -100,
            "assistant_text_unmasked": bool(text_at) and labels[text_at[-1]] != -100,
            "answer_in_target": "<answer>" in tok.decode([labels[k] for k in unmasked]),
        })
    bounds = getattr(collator, "span_bounds", None)
    bounds = bounds._asdict() if hasattr(bounds, "_asdict") else (dict(bounds) if bounds is not None else None)
    return {
        "tokenizer": type(tok).__name__,
        "chat_template_none": getattr(tok, "chat_template", None) is None,
        "collator": type(collator).__name__,
        "span_bounds": bounds,
        "eos_token_ids": sorted(eos),
        "rows": measured,
        "unmasked_median": sorted(r["unmasked"] for r in measured)[len(measured) // 2],
        "thinking_unmasked_rows": sum(1 for r in measured if r["assistant_thinking_unmasked"]),
        "passes": all(r["assistant_thinking_unmasked"] and r["assistant_text_unmasked"] and r["unmasked"] >= 120
                      for r in measured),
    }


def check_parser(cfg_path: Path) -> str:
    """No key outside the four dataclasses `sft.py` parses; the `Some keys are not used` refusal is by name."""
    allowed = {field.name for cls in (SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments)
               for field in fields(cls)}
    extra = sorted(set(yaml.safe_load(cfg_path.read_text(encoding="utf-8"))) - allowed)
    return "ok" if not extra else f"refused: unused keys {extra}"


def candidate_yaml(scratch: Path, cfg_text: str, name: str, extra: str) -> tuple[Path, str]:
    path = scratch / f"{name}.yaml"
    path.write_text(cfg_text.rstrip() + "\n" + extra, encoding="utf-8", newline="\n")
    return path, check_parser(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Forensic: the image's SFT masking, and the kit-clean fix.")
    ap.add_argument("--rows", type=Path, default=HERE / "data" / "sft_train_r2.jsonl")
    ap.add_argument("--config", type=Path, default=HERE / "configs" / "sft_lora_r2_thinking.yaml")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg_text = args.config.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines() if line.strip()][: args.n]
    scratch = Path(tempfile.mkdtemp(prefix="r2_forensic_"))
    snap = snapshot_download(MODEL, revision=REVISION)

    current = measure(cfg, rows)
    print(json.dumps({"phase": "current-yaml", **current}, indent=2, sort_keys=True))

    a_path, a_parser = candidate_yaml(scratch, cfg_text, "candidate_a",
                                      f'chat_template: "{(Path(snap) / "chat_template.jinja").as_posix()}"\nforce_chat_template: true\n')
    cand_a = measure(cfg, rows, chat_template=(Path(snap) / "chat_template.jinja").as_posix(), force=True)
    print(json.dumps({"phase": "candidate-a", "parser": a_parser, **cand_a}, indent=2, sort_keys=True))

    b_path, b_parser = candidate_yaml(scratch, cfg_text, "candidate_b", "text_only_model: true\n")
    cand_b = measure(cfg, rows, processor_backed=False)
    print(json.dumps({"phase": "candidate-b", "parser": b_parser, **cand_b}, indent=2, sort_keys=True))

    e_path, e_parser = candidate_yaml(scratch, cfg_text, "candidate_e", 'eos_token: "<|end_message|>"\n')
    cand_e = measure(cfg, rows, eos_token="<|end_message|>")
    print(json.dumps({"phase": "candidate-e", "parser": e_parser, **cand_e}, indent=2, sort_keys=True))

    d_path, d_parser = candidate_yaml(scratch, cfg_text, "candidate_d", "train_on_completions_only: false\n")
    cand_d = measure(cfg, rows, completions=False)
    print(json.dumps({"phase": "candidate-d", "parser": d_parser, **cand_d}, indent=2, sort_keys=True))

    # Candidate C: the level. The processor (or tokenizer) must render 0.2 and the reject must pass.
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    tok = processor.tokenizer
    mark_processor_rendered_rows(tok)
    tok = configure_run_tokenizer(args_for(cfg), None, tok, cfg["max_length"], embeddings_sharded=lambda m: False)
    install_resolved_tokenizer(processor, tok)
    effort_ok, effort_error = True, ""
    try:
        reject_unrendered_reasoning_effort(processor, "reasoning_effort")
    except ValueError as exc:
        effort_ok, effort_error = False, str(exc)[:200]
    render_low = processor.apply_chat_template([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
                                               tokenize=False, reasoning_effort="low")
    c_path, c_parser = candidate_yaml(scratch, cfg_text, "candidate_c", "reasoning_effort_field: reasoning_effort\n")
    row_c = dict(rows[0])
    row_c["reasoning_effort"] = "low"
    e_cfg = dict(cfg)
    cand_c = measure(e_cfg, [row_c], eos_token="<|end_message|>", reasoning_effort_field="reasoning_effort")
    rendered_row = build_chat_row_processor(tokenizer=tok, max_length=cfg["max_length"], add_generation_prompt=False,
                                             eos_token_ids=resolve_eos_token_ids(tok),
                                             **text_render_kwargs(render_args_for(cfg, "reasoning_effort")))(row_c)
    row_text = tok.decode(rendered_row["input_ids"])
    print(json.dumps({
        "phase": "candidate-c",
        "parser": c_parser,
        "reject_passes": effort_ok,
        "reject_error": effort_error,
        "render_low_0_2": "0.2" in render_low,
        "row_render_low_0_2": "0.2" in row_text,
        "masking_with_e": cand_c,
    }, indent=2, sort_keys=True))

    winner = None
    if cand_e["passes"] and e_parser == "ok":
        winner = {"name": "E", "yaml": 'eos_token: "<|end_message|>"', "unmasked_median": cand_e["unmasked_median"],
                  "exact_lines": 'eos_token: "<|end_message|>"'}
    elif cand_d["passes"] and d_parser == "ok":
        winner = {"name": "D", "yaml": "train_on_completions_only: false", "unmasked_median": cand_d["unmasked_median"],
                  "exact_lines": "train_on_completions_only: false"}
    verdict = {
        "schema": "ft-inkling/r2-masking-forensics-v2",
        "model": MODEL, "revision": REVISION,
        "current": current,
        "candidate_a": {"parser": a_parser, **cand_a},
        "candidate_b": {"parser": b_parser, **cand_b},
        "candidate_c": {"parser": c_parser, "reject_passes": effort_ok, "render_low_0_2": "0.2" in render_low,
                        "row_render_low_0_2": "0.2" in row_text},
        "candidate_e": {"parser": e_parser, **cand_e},
        "candidate_d": {"parser": d_parser, **cand_d},
        "winner": winner,
    }
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(verdict, indent=2, sort_keys=True))
    print("R2_FORENSIC_FIX_VERIFIED" if winner else "R2_FORENSIC_KIT_BLOCKED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
