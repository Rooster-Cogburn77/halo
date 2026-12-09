"""Rehearse the Stage-2 BoN dataset through the kit's offline-GRPO data path at `$0` (no model, CPU).

Why (peer review, Dec 6): the sampler's first version wrote plain-string prompts and content-only
completions; scripts/training/grpo/offline.py would have crashed Stage-3 at data load — and had it
loaded, it would have trained on an assistant turn the policy never produced. This runs the SAME
functions that script runs, in order, on a dataset built by the sampler's own ``build_grpo_row``:

  build      (host, stdlib)  synthetic mixed groups from real pool items -> offline_grpo_mixed.jsonl
                             + the OLD string schema as a negative control
  rehearse   (train image)   true-path parse of configs/offline_grpo_lora_1gpu.yaml -> the loader
                             offline.py uses -> render_offline_grpo_row -> tokenize_offline_splits
                             (the trainer's own row expansion) -> readback of what a step would see

Nothing here touches a GPU: the trainer itself, memory and throughput stay unproven until Stage-3.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from functools import partial
from pathlib import Path

FENCED_OK = "```sql\nSELECT COUNT(*) FROM t;\n```"
FENCED_BAD = "```sql\nSELECT 1;\n```"
LONG_REASONING = (
    "We need to answer against the schema. " * 4
    + "Start from the right table, follow the foreign keys the question names, filter the rows it describes, "
) * 30  # ~1.5k tokens: a base-style long to=self turn, to exercise the completion budget


def cmd_build(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bon_sample import build_grpo_row

    pool = [json.loads(line) for line in Path(args.items).open(encoding="utf-8") if line.strip()]
    pool.sort(key=lambda r: r["prompt_chars"])  # a short and a long prompt both land in the set
    chosen = pool[:3] + pool[len(pool) // 2 : len(pool) // 2 + 2] + pool[-2:]
    rows, old_rows = [], []
    for k, item in enumerate(chosen):
        passing = 1 + (k % 7)  # 1..7 of 8: always mixed
        samples = []
        for i in range(8):
            ok = i < passing
            reasoning = LONG_REASONING if (k % 2 and i % 3 == 0) else "Plan: read the schema, then answer against t. Return one query with the output columns and ordering the question states."
            samples.append({"content": FENCED_OK if ok else FENCED_BAD, "reasoning_content": reasoning, "finish_reason": "stop", "usage": {"completion_tokens": 100}})
        rewards = [1.0 if i < passing else 0.0 for i in range(8)]
        rows.append(build_grpo_row(item, samples, rewards))
        old_rows.append({"prompt": item["prompt"], "completions": [s["content"] for s in samples], "rewards": rewards})  # the retired schema
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    old = args.out.with_name(args.out.stem + "_oldschema.jsonl")
    with old.open("w", encoding="utf-8", newline="\n") as fh:
        for row in old_rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    print(json.dumps({"groups": len(rows), "out": str(args.out), "old_schema_control": str(old), "passes": [r["passes"] for r in rows]}))
    return 0


def cmd_rehearse(args: argparse.Namespace) -> int:
    import os

    os.environ.setdefault("HF_HOME", "/tmp/hf")
    kit = Path(args.kit).resolve()
    os.chdir(kit)
    sys.path.insert(0, str(kit))

    import halo

    assert kit in Path(halo.__file__).resolve().parents, halo.__file__
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.script_arguments import ModelArguments
    from halo.data.conversation import template_column_kwargs
    from halo.data.pipeline.coordinated_map import coordinated_map
    from halo.data.sources.loading import load_datasets
    from halo.entrypoints.script import parse_script_args
    from halo.model_loading.tokenizer_setup import load_chat_template
    from halo.trainers.grpo.offline.group_rows import tokenize_offline_splits
    from scripts.training.grpo.offline import render_offline_grpo_row  # the script's own row renderer

    report: dict = {"halo_live": str(Path(halo.__file__).resolve())}
    # --- 1. the true-path parse of the Stage-3 yaml. The kit refuses a --dataset CLI override
    # ("str | list[str] cannot be cast from a string. Set 'dataset' in the YAML config instead"), so the
    # rehearsal dataset goes in through a temporary copy of the yaml — the same route stage3.sh uses to
    # point model_name_or_path at the merged model. Rehearsal-only: output_dir, CPU, one map worker.
    import re

    yaml_text = Path(args.config).read_text(encoding="utf-8")
    patched, n_sub = re.subn(r"(?m)^dataset:\n(?:[ \t]*-.*\n)+", f"dataset: {args.dataset}\n", yaml_text, count=1)
    assert n_sub == 1, "yaml has no `dataset:` list block to point at the rehearsal data"
    tmp_yaml = Path("/tmp/rehearse_stage3.yaml")
    tmp_yaml.write_text(patched, encoding="utf-8", newline="\n")
    sys.argv = [
        "scripts/training/grpo/offline.py",
        str(tmp_yaml),
        "--output_dir=/tmp/rehearse_runs/stage3",
        "--use_cpu=true",
        "--dataset_num_proc=1",
    ]
    script_args, cfg, model_args, _ = parse_script_args(OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments)
    report["parse"] = {k: getattr(cfg, k, None) for k in ("kl_beta", "min_log_prob", "initial_min_log_prob", "loss_type", "advantage_method", "policy_gradient_formulation", "max_prompt_length", "max_completion_length", "report_to")}
    report["parse"].update({f"script.{k}": getattr(script_args, k, None) for k in ("test_size", "dataset_ratio", "generate_eval_examples", "chat_template", "force_chat_template")})
    report["parse"].update({f"model.{k}": getattr(model_args, k, None) for k in ("use_peft", "lora_r", "lora_alpha", "model_name_or_path", "model_revision")})
    report["parse"]["dataset"] = script_args.dataset

    tok = AutoTokenizer.from_pretrained(model_args.model_name_or_path, revision=model_args.model_revision)
    tok.chat_template = load_chat_template(script_args.chat_template)
    hf_config = AutoConfig.from_pretrained(model_args.model_name_or_path, revision=model_args.model_revision)
    gen_config = GenerationConfig.from_pretrained(model_args.model_name_or_path, revision=model_args.model_revision)

    def through(data_path: str, label: str, manifest: dict | None = None) -> dict:
        out: dict = {"dataset": data_path}
        try:
            # --- 2. the loader offline.py's load_script_datasets calls (conversation_field="prompt")
            ds = load_datasets(path=data_path, test_size=script_args.test_size, dataset_ratio=script_args.dataset_ratio, conversation_field="prompt", data_parallel_rank=0, data_parallel_size=1, template_columns=template_column_kwargs(script_args))
            out["splits"] = {k: len(v) for k, v in ds.items()}
            out["columns"] = {k: v.column_names for k, v in ds.items()}
            # --- 2b. the split the KIT cut, against the merged MANIFEST's prediction (merge_bon_sets.py
            # replicates datasets 5.0.1's rule: ceil(test_size * n) rows at default_rng(42).permutation(n)).
            # One disagreement fails the rehearsal: a manifest that mis-predicts the held-out groups is
            # not something anyone should sign.
            if "test" in ds and "item_id" in ds["test"].column_names:
                held = sorted(ds["test"]["item_id"])
                out["held_out"] = {"n": len(held), "sha256": hashlib.sha256("\n".join(held).encode("utf-8")).hexdigest()}
                if manifest is not None:
                    plan = manifest["split_plan"]
                    compared = {
                        "test_size": (float(script_args.test_size), float(plan["test_size"])),
                        "num_train_epochs": (float(cfg.num_train_epochs), float(plan["epochs"])),
                        "save_steps": (float(cfg.save_steps), float(plan["save_steps"])),
                        "eval_steps": (float(cfg.eval_steps), float(plan["eval_steps"])),
                        "held_out_ids": (held, plan["held_out_item_ids"]),
                        "train_groups": (len(ds["train"]), plan["train_groups"]),
                        "rows_loaded": (len(ds["train"]) + len(ds["test"]), manifest["output"]["rows"]),
                    }
                    out["manifest"] = {k: ([len(a), len(b)] if k == "held_out_ids" else [a, b]) for k, (a, b) in compared.items()}
                    out["manifest"]["all_identical"] = all(a == b for a, b in compared.values())
            # --- 3. render_offline_grpo_row, mapped exactly as offline.py maps it
            render = partial(render_offline_grpo_row, tokenizer=tok, **template_column_kwargs(script_args))
            rendered = coordinated_map(ds, render, num_proc=1, desc=f"REHEARSAL {label}")
            # --- 4. the trainer's own tokenization + group expansion
            train_ds, _ = tokenize_offline_splits(rendered["train"], None, cfg, tok, hf_config, gen_config)
        except Exception as exc:
            out["failed"] = f"{type(exc).__name__}: {str(exc)[:400]}"
            return out
        r0 = rendered["train"][0]
        prompt_text, completion_texts = r0["prompt"], r0["completions"]
        n_groups = len(set(train_ds["group_id"]))
        plens = [len(x) for x in train_ds["prompt_input_ids"]]
        clens = [len(x) for x in train_ds["completion_input_ids"]]
        adv = {}
        for g, a in zip(train_ds["group_id"], train_ds["advantage"]):
            adv.setdefault(g, []).append(round(float(a), 4))
        decoded = tok.decode(train_ds["completion_input_ids"][0])
        out.update(
            {
                "rows_expanded": len(train_ds),
                "groups": n_groups,
                "columns_out": train_ds.column_names,
                "prompt_tokens": {"min": min(plens), "max": max(plens)},
                "completion_tokens": {"min": min(clens), "max": max(clens), "total": sum(clens)},
                "rendered_prompt_head": prompt_text[:90],
                "rendered_completion_head": completion_texts[0][:110],
                "rendered_completion_tail": completion_texts[0][-70:],
                "token0_completion_head": decoded[:110],
                "token0_completion_tail": decoded[-60:],
                "advantages_by_group": {str(g): v for g, v in sorted(adv.items())},
                "budget_ok": max(plens) <= cfg.max_prompt_length and max(clens) <= cfg.max_completion_length,
            }
        )
        return out

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8")) if args.manifest else None
    report["new_schema"] = through(args.dataset, "new", manifest)
    report["old_schema_control"] = through(args.old_schema, "old")
    ok = (
        "failed" not in report["new_schema"]
        and "failed" in report["old_schema_control"]
        and report["new_schema"]["budget_ok"]
        and (manifest is None or report["new_schema"].get("manifest", {}).get("all_identical") is True)
    )
    report["verdict"] = "PASS" if ok else "FAIL"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8", newline="\n")
    print("STAGE3_ROW_REHEARSAL:", json.dumps(report, sort_keys=True, default=str)[:5000], flush=True)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Rehearse BoN rows through the kit's offline-GRPO data path ($0).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--items", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.set_defaults(func=cmd_build)
    r = sub.add_parser("rehearse")
    r.add_argument("--config", required=True)
    r.add_argument("--kit", required=True)
    r.add_argument("--dataset", required=True)
    r.add_argument("--old-schema", required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--manifest", default=None, help="the dataset's MANIFEST.json: the kit's held-out split and the config's plan must match it")
    r.set_defaults(func=cmd_rehearse)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
