"""Stage-1 SFT template-contract validator ([OP] packet item 2c, design §21).

RUN WITH THE SYSTEM PYTHON (jinja2 lives there, not in the halo venv):

    py ft_meta/pipeline/validate_sft_template.py --sft <sft_train.jsonl> --template <pinned.jinja> ...

Checks, per [OP]'s list, on a strided sample (or all rows):

  (a)  reasoning renders in the reasoning channel: the assistant turn carries
       '<|start|>assistant to=self<|message|>{plan}<|eom|>' with the plan text
       EXACTLY, followed by '<|start|>assistant to=user<|message|>{content}<|eot|>'
       with the fenced sql EXACTLY (assistant_message_template '<|start|>assistant').
  (a2) zero inline thinking in content: the content segment contains no
       '<|start|>'/'to=self' markers and the plan appears ONLY in the reasoning
       segment (once).
  (b)  attended-token training share: the kit trains the whole assistant turn
       (halo/data/completion_spans.py:59-62 — "a turn the template writes in
       segments trains whole (Muse Glimmer closes the reasoning ...)"); this
       validator reports the payload-vs-marker share inside the turn (char-level
       exact + token-estimate; token-level exactness pending the tokenizer
       authorization, enforced in-container by the sft.sh preflight).
  (c)  p50/p95/max estimated full-sequence token lengths (chars/3.0
       conservative) vs the SFT max_length budget.

Also sanity-checks the system block (exactly one, 'Reasoning strength: high.'
per the pinned template's default). Writes validate_report.json; exit 0 = all
checks pass, 1 = violations.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

MARK_START_ASSISTANT_SELF = "<|start|>assistant to=self<|message|>"
MARK_START_ASSISTANT_USER = "<|start|>assistant to=user<|message|>"
MARK_EOM = "<|eom|>"
MARK_EOT = "<|eot|>"
MARKER_TOKENS_PER_TURN = 8  # <|start|> x2, <|message|> x2, <|eom|>, <|eot|>, "assistant" x2, to= x2 — token-estimate floor


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(int(len(s) * p), len(s) - 1)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sft", type=Path, required=True)
    ap.add_argument("--template", type=Path, required=True, help="pinned muse-glimmer-reasoning-effort.jinja")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=2000, help="validate at most N rows (even stride; 0 = all)")
    ap.add_argument("--max-length-budget", type=int, default=8192)
    args = ap.parse_args(argv)

    rows = [json.loads(l) for l in args.sft.open(encoding="utf-8") if l.strip()]
    if args.max_rows and len(rows) > args.max_rows:
        stride = len(rows) / args.max_rows
        rows = [rows[int(i * stride)] for i in range(args.max_rows)]

    env = Environment(loader=FileSystemLoader(str(args.template.parent)), autoescape=False)
    template = env.get_template(args.template.name)

    violations: list[str] = []
    shares_payload_chars: list[float] = []
    shares_payload_tokens: list[float] = []
    total_tokens_est: list[float] = []
    sys_block_counts: Counter = Counter()

    for row in rows:
        msgs = row["messages"]
        rendered = template.render(bos_token="", messages=msgs, add_generation_prompt=False)
        # system block sanity
        n_strength = rendered.count("Reasoning strength: high.")
        sys_block_counts[n_strength] += 1
        if n_strength != 1:
            violations.append(f"system block 'Reasoning strength: high.' count={n_strength}")
        assistant = [m for m in msgs if m["role"] == "assistant"]
        if len(assistant) != 1:
            violations.append("expected exactly one assistant message")
            continue
        a = assistant[0]
        plan = a.get("reasoning_content") or ""
        content = a.get("content") or ""
        # (a) reasoning channel structure
        i_self = rendered.find(MARK_START_ASSISTANT_SELF)
        i_user = rendered.find(MARK_START_ASSISTANT_USER)
        if i_self < 0 or i_user < 0 or i_self > i_user:
            violations.append("reasoning/content assistant segments missing or misordered")
            continue
        reasoning_seg = rendered[i_self + len(MARK_START_ASSISTANT_SELF): rendered.find(MARK_EOM, i_self)]
        content_start = i_user + len(MARK_START_ASSISTANT_USER)
        content_seg = rendered[content_start: rendered.rfind(MARK_EOT)]
        if plan and reasoning_seg != plan:
            violations.append("reasoning segment != plan text")
        if content_seg != content:
            violations.append("content segment != fenced sql text")
        # (a2) zero inline thinking in content
        if "<|start|>" in content_seg or "to=self" in content_seg:
            violations.append("inline marker leaked into content segment")
        if plan and rendered.count(plan) != 1:
            violations.append("plan text appears != 1 time (inline leakage?)")
        # (b) attended share within the assistant turn
        turn_start = rendered.find("<|start|>assistant")
        turn_end = rendered.rfind(MARK_EOT) + len(MARK_EOT)
        turn_chars = turn_end - turn_start
        payload_chars = len(plan) + len(content)
        if turn_chars > 0:
            shares_payload_chars.append(100.0 * payload_chars / turn_chars)
            payload_tokens = payload_chars / 3.2
            shares_payload_tokens.append(100.0 * payload_tokens / (payload_tokens + MARKER_TOKENS_PER_TURN))
        # (c) length estimate
        total_tokens_est.append(len(rendered) / 3.0)

    over_budget = sum(1 for t in total_tokens_est if t > args.max_length_budget)
    report = {
        "rows_validated": len(rows),
        "violations": {"count": len(violations), "sample": violations[:10]},
        "system_block_strength_counts": dict(sys_block_counts),
        "attended_share_payload_chars_pct": {
            "p5": round(percentile(shares_payload_chars, 0.05), 2),
            "p50": round(percentile(shares_payload_chars, 0.5), 2),
            "min": round(min(shares_payload_chars), 2) if shares_payload_chars else None,
        },
        "attended_share_payload_tokens_est_pct": {
            "p5": round(percentile(shares_payload_tokens, 0.05), 2),
            "p50": round(percentile(shares_payload_tokens, 0.5), 2),
            "min": round(min(shares_payload_tokens), 2) if shares_payload_tokens else None,
        },
        "total_tokens_est_chars_over_3": {
            "p50": round(percentile(total_tokens_est, 0.5)),
            "p95": round(percentile(total_tokens_est, 0.95)),
            "max": round(max(total_tokens_est)) if total_tokens_est else None,
            "budget": args.max_length_budget,
            "rows_over_budget": over_budget,
        },
        "note": "token figures are chars/3.0-3.2 CONSERVATIVE ESTIMATES (overestimate tokens); exact tokenization pending [OP]'s tokenizer-fetch authorization and enforced in-container by the sft.sh preflight",
    }
    args.out.write_text(json.dumps(report, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, sort_keys=True)[:1500])
    print(f"report: {args.out}")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
