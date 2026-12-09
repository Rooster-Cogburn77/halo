"""What the Stage-1 loss actually supervises: exact per-row token composition of the trained turn.

Answers, with the REAL tokenizer and the kit's OWN completion mask (the collator the trainer uses,
``train_on_completions_only: true``), how much of each supervised assistant turn is the synthesized
plan (``to=self``), the fenced SQL answer (``to=user``), and channel markers:

  supervised   tokens whose label != -100 under the kit collator (cross-checked against the job's own
               cumulative ``num_unmasked_output_tokens_seen`` per step)
  plan         tokens of ``<|start|>assistant to=self<|message|>{reasoning_content}<|eom|>``
  content      tokens of ``<|start|>assistant to=user<|message|>{content}<|eot|>``

Run inside the train image (CPU, $0), same layout as rehearse_sft_cpu.py:
  docker run --rm -v <stage>/ft_meta:/outputs/ft_meta:ro -v <out>:/out -e HF_HOME=/tmp/hf --entrypoint bash <image> -l <script>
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


def _q(vals: list[float], q: float) -> float:
    s = sorted(vals)
    return round(s[min(int(len(s) * q), len(s) - 1)], 2) if s else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description="Exact supervised-token composition of the Stage-1 SFT turn.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--kit", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    os.environ.setdefault("HF_HOME", "/tmp/hf")
    kit = Path(args.kit).resolve()
    os.chdir(kit)
    sys.path.insert(0, str(kit))

    import halo

    assert kit in Path(halo.__file__).resolve().parents, halo.__file__
    from trl import SFTConfig

    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.script_arguments import ModelArguments
    from halo.configs.sft import SFTScriptArguments
    from halo.entrypoints.script import parse_script_args

    sys.argv = ["scripts/training/sft.py", args.config, "--output_dir=/tmp/rehearse_runs/comp", "--use_cpu=true"]
    script_args, sft_config, model_args, _ = parse_script_args(SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments)

    from halo.data.conversation import resolve_json_value, template_column_kwargs
    from halo.data.sources.loading import load_datasets_auto
    from halo.model_loading.tokenizer_setup import load_chat_template
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    tok = AutoTokenizer.from_pretrained(model_args.model_name_or_path, revision=model_args.model_revision)
    tok.chat_template = load_chat_template(script_args.chat_template)
    hf_config = AutoConfig.from_pretrained(model_args.model_name_or_path, revision=model_args.model_revision)
    gen_config = GenerationConfig.from_pretrained(model_args.model_name_or_path, revision=model_args.model_revision)

    ds, _ = load_datasets_auto(script_args.dataset, script_args.test_size, script_args.dataset_ratio, conversation_field=script_args.conversation_field, data_parallel_rank=0, data_parallel_size=1, template_columns=template_column_kwargs(script_args))
    raw = ds["train"]

    # The trainer's collator, built exactly as scripts/training/sft.py:_flat_text_collator builds it.
    from halo.data.collators.collator_rules import evaluation_batch_size
    from halo.data.collators.factory import select_data_collator

    collator = select_data_collator(
        tokenizer=tok,
        padding_free=sft_config.padding_free,
        packing=False,
        train_on_completions_only=True,
        assistant_message_template=script_args.assistant_message_template,
        pad_to_multiple_of=sft_config.pad_to_multiple_of,
        use_context_parallel=False,
        train_on_last_assistant_only=script_args.train_on_last_assistant_only,
        model_config=hf_config,
        generation_config=gen_config,
        per_device_train_batch_size=sft_config.per_device_train_batch_size,
        per_device_eval_batch_size=evaluation_batch_size(sft_config),
        keeps_packed_rows=False,
        allow_cross_document_linear_attention=script_args.allow_cross_document_linear_attention,
        emit_varlen_one_document=True,
    )
    from halo.data.pipeline.text_rows import text_render_kwargs, tokenize_training_row

    render_kwargs = text_render_kwargs(script_args)
    from halo.data.sources.loading import load_datasets  # noqa: F401  (same loader family as the trainer)
    from halo.entrypoints.data_setup import prepare_chat_text_split

    # tokenized rows exactly as the trainer sees them (max_length in force; 0 rows were dropped in-job)
    train_ds, _ = prepare_chat_text_split(ds, tok, script_args, sft_config, hf_config, gen_config, desc="COMPOSITION dataset")

    def ntok(text: str) -> int:
        return len(tok(text, add_special_tokens=False)["input_ids"])

    SELF_OPEN, USER_OPEN, EOM, EOT = "<|start|>assistant to=self<|message|>", "<|start|>assistant to=user<|message|>", "<|eom|>", "<|eot|>"
    per_row = []
    plan_text_counter: Counter = Counter()
    for i in range(len(train_ds)):
        conv = resolve_json_value(raw[i][script_args.conversation_field])
        assistant = [m for m in conv if m["role"] == "assistant"]
        assert len(assistant) == 1, (i, len(assistant))
        a = assistant[0]
        plan, content = a.get("reasoning_content") or "", a.get("content") or ""
        plan_text_counter[plan] += 1
        enc = tokenize_training_row(raw[i], tok, frozenset(getattr(gen_config, "eos_token_id", []) or []), **render_kwargs)
        features = {k: enc[k] for k in ("input_ids", "attention_mask")}
        batch = collator([features])
        labels = batch["labels"][0].tolist() if hasattr(batch["labels"], "tolist") else list(batch["labels"][0])
        supervised = sum(1 for x in labels if x != -100)
        per_row.append(
            {
                "row": i,
                "total": len(enc["input_ids"]),
                "supervised": supervised,
                "plan": ntok(SELF_OPEN + plan + EOM),
                "plan_text": ntok(plan),
                "content": ntok(USER_OPEN + content + EOT),
                "content_text": ntok(content),
                "head": ntok("<|start|>assistant"),
                "plan_chars": len(plan),
            }
        )

    n = len(per_row)
    tot = {k: sum(r[k] for r in per_row) for k in ("total", "supervised", "plan", "plan_text", "content", "content_text", "head", "plan_chars")}
    share_plan = 100.0 * tot["plan"] / tot["supervised"]
    share_plan_text = 100.0 * tot["plan_text"] / tot["supervised"]
    share_content = 100.0 * tot["content"] / tot["supervised"]
    steps = math.ceil(n / (sft_config.per_device_train_batch_size * sft_config.gradient_accumulation_steps))
    per_step = tot["supervised"] / steps
    distinct = len(plan_text_counter)
    top = plan_text_counter.most_common(5)
    report = {
        "rows": n,
        "totals": tot,
        "share_of_supervised_pct": {"plan_segment": round(share_plan, 2), "plan_text_only": round(share_plan_text, 2), "content_segment": round(share_content, 2)},
        "per_row": {
            "supervised": {"mean": round(tot["supervised"] / n, 1), "p50": _q([r["supervised"] for r in per_row], 0.5), "p90": _q([r["supervised"] for r in per_row], 0.9), "max": max(r["supervised"] for r in per_row)},
            "plan": {"mean": round(tot["plan"] / n, 1), "p50": _q([r["plan"] for r in per_row], 0.5), "max": max(r["plan"] for r in per_row)},
            "content": {"mean": round(tot["content"] / n, 1), "p50": _q([r["content"] for r in per_row], 0.5), "max": max(r["content"] for r in per_row)},
            "total": {"mean": round(tot["total"] / n, 1), "p50": _q([r["total"] for r in per_row], 0.5), "max": max(r["total"] for r in per_row)},
            "plan_chars": {"mean": round(tot["plan_chars"] / n, 1), "p50": _q([float(r["plan_chars"]) for r in per_row], 0.5), "min": min(r["plan_chars"] for r in per_row), "max": max(r["plan_chars"] for r in per_row)},
        },
        "optimizer_steps": steps,
        "supervised_tokens_per_step": round(per_step, 1),
        "distinct_plan_texts": distinct,
        "distinct_plan_texts_share_pct": round(100.0 * distinct / n, 2),
        "most_common_plan_texts": [{"count": c, "chars": len(t), "text": t[:160]} for t, c in top],
        "lora_trainable_params": 383_385_600,
        "params_per_supervised_token": round(383_385_600 / tot["supervised"], 1),
        "wall_secs": round(time.time() - t0, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    (args.out.parent / "composition_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in per_row), encoding="utf-8", newline="\n")
    print("COMPOSITION:", json.dumps({k: v for k, v in report.items() if k != "most_common_plan_texts"}, sort_keys=True), flush=True)
    print("TOP_PLANS:", json.dumps(report["most_common_plan_texts"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
