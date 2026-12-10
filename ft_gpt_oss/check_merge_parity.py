#!/usr/bin/env python3
"""Sequential 1x-H100-safe bf16 adapter-vs-merged parity checker for ft-gpt-oss LoRA merges."""
from __future__ import annotations

import argparse
import gc
import json
import math
import pathlib
import sys
from typing import Any, Sequence


def _log_softmax_top1(vec: Sequence[float]) -> tuple[list[float], int]:
    m = max(vec)
    best_i = max(range(len(vec)), key=lambda i: vec[i])
    denom = math.log(sum(math.exp(v - m) for v in vec)) + m
    return [v - denom for v in vec], best_i


def compute_parity_metrics(
    adapter_rows: Sequence[Sequence[Sequence[float]]],
    merged_rows: Sequence[Sequence[Sequence[float]]],
    target_rows: Sequence[Sequence[int]],
    *,
    max_dlogprob_threshold: float = 0.25,
    min_top1_threshold: float = 0.995,
) -> dict[str, Any]:
    assert len(adapter_rows) == len(merged_rows) == len(target_rows) and len(adapter_rows) > 0
    total_tokens = same_top1 = 0
    max_dl = max_dlp = sum_dlp = 0.0
    per_row = []
    for idx, (a_seq, m_seq, targets) in enumerate(zip(adapter_rows, merged_rows, target_rows, strict=True)):
        r_dl = r_dlp = 0.0
        r_same = 0
        for a_v, m_v, tid in zip(a_seq, m_seq, targets, strict=True):
            af, mf = [float(x) for x in a_v], [float(x) for x in m_v]
            dl = max(abs(x - y) for x, y in zip(af, mf, strict=True))
            a_lp, a_t = _log_softmax_top1(af)
            m_lp, m_t = _log_softmax_top1(mf)
            dlp = abs(a_lp[tid] - m_lp[tid])
            r_dl, r_dlp = max(r_dl, dl), max(r_dlp, dlp)
            sum_dlp += dlp
            if a_t == m_t:
                r_same += 1
        n = len(targets)
        total_tokens += n
        same_top1 += r_same
        max_dl, max_dlp = max(max_dl, r_dl), max(max_dlp, r_dlp)
        per_row.append(
            {
                "row": idx,
                "tokens": n,
                "max_abs_dlogit": round(r_dl, 6),
                "max_abs_dlogprob": round(r_dlp, 6),
                "top1_agreement": round(r_same / n, 6),
            }
        )
    top1 = same_top1 / total_tokens
    return {
        "rows_checked": len(per_row),
        "tokens_checked": total_tokens,
        "max_abs_dlogit": round(max_dl, 6),
        "max_abs_dlogprob": round(max_dlp, 6),
        "mean_abs_dlogprob": round(sum_dlp / total_tokens, 6),
        "top1_agreement": round(top1, 6),
        "thresholds": {"max_dlogprob": max_dlogprob_threshold, "min_top1": min_top1_threshold},
        "passed": (max_dlp <= max_dlogprob_threshold) and (top1 >= min_top1_threshold),
        "per_row": per_row,
    }


def _load_convs(dataset_path: pathlib.Path, num_rows: int) -> list[list[dict[str, Any]]]:
    convs = []
    for ln in dataset_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        if "messages" in row:
            convs.append(row["messages"])
        elif "prompt" in row and row.get("completions"):
            convs.append(list(row["prompt"]) + list(row["completions"][0]))
        if len(convs) >= num_rows:
            break
    if not convs:
        raise RuntimeError(f"No conversations found in {dataset_path}")
    return convs


def run_gpu_parity_check(args) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    convs = _load_convs(pathlib.Path(args.dataset), args.num_rows)
    tok = AutoTokenizer.from_pretrained(args.merged_dir)
    if args.chat_template:
        tok.chat_template = pathlib.Path(args.chat_template).read_text(encoding="utf-8")
    encoded = []
    for conv in convs:
        text = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
        ids = tok(text, add_special_tokens=False, truncation=True, max_length=args.max_length)["input_ids"]
        if len(ids) >= 2:
            encoded.append(torch.tensor([ids], dtype=torch.long))
    if not encoded:
        raise RuntimeError("No rows >= 2 tokens for parity check")

    def _collect(model):
        model.eval()
        out = []
        with torch.no_grad():
            for inp in encoded:
                dev = inp.to(model.device)
                logits = model(input_ids=dev).logits[0, :-1].float()
                targets = dev[0, 1:]
                own_lp = F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1).cpu()
                out.append({"logits_f16": logits.to(torch.float16).cpu(), "own_lp": own_lp, "top1": logits.argmax(dim=-1).cpu()})
        return out

    kw: dict[str, Any] = {"dtype": torch.bfloat16, "device_map": "cuda", "attn_implementation": args.attn_implementation}
    if args.base_revision:
        kw["revision"] = args.base_revision
    base = AutoModelForCausalLM.from_pretrained(args.base_model, **kw)
    peft_m = PeftModel.from_pretrained(base, args.adapter_dir)
    a_stats = _collect(peft_m)
    del peft_m, base
    gc.collect()
    torch.cuda.empty_cache()

    merged = AutoModelForCausalLM.from_pretrained(
        args.merged_dir, dtype=torch.bfloat16, device_map="cuda", attn_implementation=args.attn_implementation
    )
    m_stats = _collect(merged)
    del merged
    gc.collect()
    torch.cuda.empty_cache()

    total_tokens = same_top1 = 0
    max_dl = max_dlp = sum_dlp = 0.0
    per_row = []
    for idx, (a, m) in enumerate(zip(a_stats, m_stats, strict=True)):
        dl = float((a["logits_f16"].float() - m["logits_f16"].float()).abs().max().item())
        dlp = (a["own_lp"] - m["own_lp"]).abs()
        r_dlp, r_same, n = float(dlp.max().item()), int((a["top1"] == m["top1"]).sum().item()), int(a["top1"].numel())
        total_tokens += n
        same_top1 += r_same
        max_dl, max_dlp = max(max_dl, dl), max(max_dlp, r_dlp)
        sum_dlp += float(dlp.sum().item())
        per_row.append(
            {
                "row": idx,
                "tokens": n,
                "max_abs_dlogit": round(dl, 6),
                "max_abs_dlogprob": round(r_dlp, 6),
                "top1_agreement": round(r_same / n, 6),
            }
        )
    top1 = same_top1 / total_tokens
    return {
        "base_model": args.base_model,
        "base_revision": args.base_revision or "",
        "adapter_dir": args.adapter_dir,
        "merged_dir": args.merged_dir,
        "rows_checked": len(per_row),
        "tokens_checked": total_tokens,
        "max_abs_dlogit": round(max_dl, 6),
        "max_abs_dlogprob": round(max_dlp, 6),
        "mean_abs_dlogprob": round(sum_dlp / total_tokens, 6),
        "top1_agreement": round(top1, 6),
        "thresholds": {"max_dlogprob": args.max_dlogprob, "min_top1": args.min_top1},
        "passed": (max_dlp <= args.max_dlogprob) and (top1 >= args.min_top1),
        "per_row": per_row,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--base-revision", default=None)
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--merged-dir", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--chat-template", default=None)
    ap.add_argument("--attn-implementation", default="flex_attention")
    ap.add_argument("--num-rows", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--max-dlogprob", type=float, default=0.25)
    ap.add_argument("--min-top1", type=float, default=0.995)
    ap.add_argument("--out", required=True)
    ap.add_argument("--warn-only", action="store_true")
    args = ap.parse_args(argv)
    rep = run_gpu_parity_check(args)
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(rep, indent=2))
    return 0 if (rep["passed"] or args.warn_only) else 4


if __name__ == "__main__":
    sys.exit(main())
