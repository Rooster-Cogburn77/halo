"""CPU rehearsal of the Stage-1 SFT config INSIDE the train image (local docker, the byte-identical image; $0).

Everything below the GPU: the config is parsed through the TRUE entry-point path with the clone's kit
live (``parse_script_args(SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments)`` —
every dataclass built, every ``__post_init__`` guard run), the pinned template is loaded the way the run
loads it, and the REAL tokenizer tokenizes every row through the kit's own functions:

  trainer path   ``tokenize_training_row`` = render + ``tokenize_rendered`` + turn closer, untruncated
                 -> the exact length the trainer sees (a row over max_length is DROPPED, never cut)
  preflight path ``len(apply_chat_template(..., tokenize=True))`` -> what pipeline/sft_length_preflight.py
                 counts in-job

plus the true loader + ``prepare_chat_text_split`` at the configured max_length, for the real split
sizes and the number of rows the run would drop, and the step/checkpoint arithmetic.

From the parse onward the kit tees the console into ``<output_dir>/log/run.log`` (container-local), so
the report is written to ``--out`` (a host-mounted dir) as JSON.

Nothing here loads model weights. NOT proven here, by construction: GPU training, memory, throughput.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path


def _pct(vals: list[int], q: float) -> int:
    return vals[min(int(len(vals) * q), len(vals) - 1)] if vals else 0


def _summary(vals: list[int]) -> dict:
    s = sorted(vals)
    return {"n": len(s), "p50": _pct(s, 0.5), "p90": _pct(s, 0.9), "p95": _pct(s, 0.95), "p99": _pct(s, 0.99), "max": s[-1] if s else 0, "total": sum(s)}


def _pick(obj, names: list[str]) -> dict:
    return {n: getattr(obj, n, "<absent>") for n in names}


def main() -> int:
    ap = argparse.ArgumentParser(description="CPU rehearsal of the Stage-1 SFT config inside the train image.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--kit", required=True, help="kit source root that must be live (e.g. /tmp/kit)")
    ap.add_argument("--out", type=Path, required=True, help="report JSON (host-mounted dir)")
    ap.add_argument("--limit", type=int, default=0, help="tokenize only the first N rows per split (0 = all)")
    ap.add_argument("--skip-split", action="store_true", help="skip the true loader/split prep (row lengths only)")
    args = ap.parse_args()

    t0 = time.time()
    os.environ.setdefault("HF_HOME", "/tmp/hf")
    kit = Path(args.kit).resolve()
    os.chdir(kit)
    sys.path.insert(0, str(kit))
    report: dict = {"kit_dir": str(kit), "config": args.config, "cwd": os.getcwd()}

    import halo

    live = Path(halo.__file__).resolve()
    report["halo_live"] = str(live)
    if kit not in live.parents:
        print(f"REHEARSAL ABORT: halo resolves outside the kit dir: {live}", file=sys.stderr)
        return 2
    import peft
    import transformers
    import trl

    report["versions"] = {"transformers": transformers.__version__, "trl": trl.__version__, "peft": peft.__version__}

    # --- 1. true-path parse: exactly what scripts/training/sft.py main() runs first ---
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.script_arguments import ModelArguments
    from halo.configs.sft import SFTScriptArguments
    from halo.entrypoints.script import parse_script_args
    from trl import SFTConfig

    # --use_cpu=true is a REHEARSAL-ONLY override: TrainingArguments refuses a bf16 run off the GPU
    # ("Your setup doesn't support bf16/gpu"). It moves nothing but device placement; every other
    # value is the yaml's own. output_dir is redirected so nothing touches /tmp/runs/sft1.
    sys.argv = [
        "scripts/training/sft.py",
        args.config,
        "--output_dir=/tmp/rehearse_runs/sft1",
        "--use_cpu=true",
    ]
    script_args, sft_config, model_args, dist_args = parse_script_args(
        SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments
    )
    report["parse"] = {
        "SFTScriptArguments": _pick(
            script_args,
            ["dataset", "conversation_field", "test_size", "dataset_ratio", "chat_template", "force_chat_template",
             "assistant_message_template", "generate_eval_examples", "gradient_checkpointing_plan", "dataset_num_proc",
             "enable_efficiency_metrics", "log_decoded_samples", "train_on_completions_only", "system_prompt",
             "reasoning_effort_field", "tools_field"],
        ),
        "SFTConfig": _pick(
            sft_config,
            ["output_dir", "max_length", "packing", "padding_free", "per_device_train_batch_size", "per_device_eval_batch_size",
             "gradient_accumulation_steps", "num_train_epochs", "gradient_checkpointing", "activation_checkpointing",
             "gradient_checkpointing_kwargs", "activation_checkpointing_kwargs", "learning_rate", "lr_scheduler_type",
             "warmup_steps", "save_strategy", "save_steps", "save_total_limit", "save_only_model", "eval_strategy", "eval_steps",
             "logging_steps", "logging_first_step", "report_to", "seed", "data_seed", "bf16", "dataloader_num_workers",
             "dataloader_drop_last", "dataset_kwargs"],
        ),
        "ModelArguments": _pick(
            model_args,
            ["model_name_or_path", "model_revision", "use_peft", "lora_r", "lora_alpha", "lora_target_modules", "use_liger_kernel",
             "text_only_model"],
        ),
        "ParallelismArguments": _pick(
            dist_args,
            ["context_parallel_size", "tensor_parallel_size", "pipeline_parallel_size", "expert_parallel_size", "init_from_scratch"],
        ),
    }

    # --- 2. the pinned template, loaded the way the run loads it (CWD-relative) ---
    from halo.model_loading.tokenizer_setup import load_chat_template

    template_text = load_chat_template(script_args.chat_template)
    report["template"] = {
        "arg": script_args.chat_template,
        "resolved_from_cwd": os.getcwd(),
        "sha256": hashlib.sha256(template_text.encode("utf-8")).hexdigest(),
        "bytes": len(template_text.encode("utf-8")),
    }

    # --- 3. the real tokenizer + configs (no weights) ---
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    model_id, revision = model_args.model_name_or_path, model_args.model_revision
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tok.chat_template = template_text
    hf_config = AutoConfig.from_pretrained(model_id, revision=revision)
    gen_config = GenerationConfig.from_pretrained(model_id, revision=revision)
    report["tokenizer"] = {
        "class": type(tok).__name__,
        "bos_token": tok.bos_token,
        "bos_token_id": tok.bos_token_id,
        "eos_token": tok.eos_token,
        "eos_token_id": tok.eos_token_id,
        "pad_token": tok.pad_token,
        "pad_token_id": tok.pad_token_id,
        "vocab_len": len(tok),
        "model_max_length": tok.model_max_length,
        "specials_added_on_empty_string": tok("", add_special_tokens=True)["input_ids"],
    }
    report["terminators"] = {
        "config_eos_token_id": getattr(hf_config, "eos_token_id", None),
        "text_config_eos_token_id": getattr(getattr(hf_config, "text_config", None), "eos_token_id", None),
        "generation_config_eos_token_id": getattr(gen_config, "eos_token_id", None),
    }

    # --- 4. the true loader + per-row exact lengths through the kit's own tokenizer path ---
    from halo.data.conversation import resolve_json_value, template_column_kwargs
    from halo.data.pipeline.coordinated_map import resolve_map_num_proc
    from halo.data.pipeline.text_rows import text_render_kwargs, tokenize_training_row
    from halo.data.sources.loading import load_datasets_auto
    from halo.data.turn_markers import lacks_terminator, resolve_eos_token_ids

    ds, is_preprocessed = load_datasets_auto(
        script_args.dataset,
        script_args.test_size,
        script_args.dataset_ratio,
        conversation_field=script_args.conversation_field,
        data_parallel_rank=0,
        data_parallel_size=1,
        template_columns=template_column_kwargs(script_args),
    )
    report["load"] = {
        "splits": {k: len(v) for k, v in ds.items()},
        "is_preprocessed": is_preprocessed,
        "columns": {k: v.column_names for k, v in ds.items()},
    }

    eos_ids = resolve_eos_token_ids(tok, hf_config, gen_config)
    render_kwargs = text_render_kwargs(script_args)
    field = script_args.conversation_field
    budget = sft_config.max_length
    lengths: dict = {}
    for split in ("train", "test"):
        raw = ds[split]
        n = len(raw) if not args.limit else min(args.limit, len(raw))
        trainer_lens, preflight_lens, deltas, open_turns, sample = [], [], Counter(), 0, None
        for i in range(n):
            row = raw[i]
            encoded = tokenize_training_row(row, tok, eos_ids, **render_kwargs)
            ids = encoded["input_ids"]
            trainer_len = len(ids)
            preflight_len = len(
                tok.apply_chat_template(
                    resolve_json_value(row[field]), tokenize=True, add_generation_prompt=False, return_dict=False
                )
            )
            trainer_lens.append(trainer_len)
            preflight_lens.append(preflight_len)
            deltas[trainer_len - preflight_len] += 1
            if lacks_terminator(ids, tok, eos_ids):
                open_turns += 1
            if sample is None:
                sample = {
                    "row_index": i,
                    "trainer_len": trainer_len,
                    "preflight_len": preflight_len,
                    "first_3_tokens": [tok.decode([t]) for t in ids[:3]],
                    "last_6_tokens": [tok.decode([t]) for t in ids[-6:]],
                }
        lengths[split] = {
            "rows_tokenized": n,
            "trainer_path": _summary(trainer_lens),
            "preflight_path": _summary(preflight_lens),
            "rows_over_budget_trainer_path": sum(1 for v in trainer_lens if v > budget),
            "rows_over_budget_preflight_path": sum(1 for v in preflight_lens if v > budget),
            "trainer_minus_preflight_histogram": {str(k): v for k, v in sorted(deltas.items())},
            "rows_lacking_a_terminator": open_turns,
            "first_row": sample,
        }
    report["row_lengths"] = lengths
    report["eos_token_ids"] = sorted(eos_ids)

    # --- 5. the true split prep at the configured max_length (map + rejection filter) ---
    if not args.skip_split:
        from halo.entrypoints.data_setup import prepare_chat_text_split

        t1 = time.time()
        train_ds, eval_ds = prepare_chat_text_split(ds, tok, script_args, sft_config, hf_config, gen_config, desc="REHEARSAL dataset")
        batch = sft_config.per_device_train_batch_size
        accum = sft_config.gradient_accumulation_steps
        # The Trainer's own expression (transformers 5.24.1, trainer.py:2522-2526): the CEILING. 6,388 / 32 -> 200
        # (the live job printed "Total optimization steps = 200"; an earlier harness draft floored it to 199).
        max_steps = max(len(train_ds) // batch // accum + int((len(train_ds) // batch) % accum > 0), 1)
        checkpoints = sorted({s for s in range(sft_config.save_steps, max_steps + 1, sft_config.save_steps)} | ({max_steps} if str(sft_config.save_strategy) in ("steps", "SaveStrategy.STEPS") else set()))
        evals = sorted({s for s in range(sft_config.eval_steps, max_steps + 1, sft_config.eval_steps)} | {max_steps})
        report["split_prep"] = {
            "train_in": len(ds["train"]),
            "train_kept": len(train_ds),
            "train_dropped": len(ds["train"]) - len(train_ds),
            "eval_in": len(ds["test"]),
            "eval_kept": len(eval_ds),
            "eval_dropped": len(ds["test"]) - len(eval_ds),
            "train_columns": train_ds.column_names,
            "num_proc": resolve_map_num_proc(sft_config.dataset_num_proc),
            "first_kept_row_len": len(train_ds[0]["input_ids"]),
            "wall_secs": round(time.time() - t1, 1),
            "max_length": budget,
        }
        report["plan"] = {
            "micro_batches_per_epoch": len(train_ds) // batch,
            "effective_batch": batch * accum,
            "trainer_max_steps": max_steps,
            "checkpoints_at": checkpoints,
            "evals_at": evals,
            "warmup_steps": sft_config.warmup_steps,
            "kept_train_tokens": int(sum(len(r["input_ids"]) for r in train_ds)),
        }
    report["wall_secs_total"] = round(time.time() - t0, 1)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=1, sort_keys=True, default=str)
    args.out.write_text(text + "\n", encoding="utf-8", newline="\n")
    print("REHEARSAL_REPORT:", json.dumps({k: report[k] for k in ("halo_live", "versions", "template", "load", "row_lengths")}, default=str)[:6000], flush=True)
    print(f"REHEARSAL_DONE report={args.out} wall={report['wall_secs_total']}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
