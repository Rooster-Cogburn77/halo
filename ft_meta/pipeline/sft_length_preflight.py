"""Stage-1 SFT in-container length preflight: EXACT tokenization with the real tokenizer.

Lifted from the sft.sh heredoc of the reviewed wrapper into a file, unchanged in behavior, so the
SAME code is (a) rehearsed locally inside the byte-identical train image and (b) run in the job.

Definition: per row ``len(tokenizer.apply_chat_template(row["messages"], tokenize=True,
add_generation_prompt=False, return_dict=False))`` with the pinned template installed on the tokenizer —
the rendered conversation with no tokenizer-added specials. ``return_dict=False`` is load-bearing: the
default call returns a ``BatchEncoding`` in transformers 5.24.1 (found in the in-image rehearsal). The trainer's own row length differs from this by at
most a leading BOS the post-processor re-adds, a duplicated trailing terminator it strips, or one
closing terminator it appends (halo/data/chat_render.py:255-273, :353-387); measured exactly by
pipeline/rehearse_sft_cpu.py. A row over ``max_length`` is DROPPED by the trainer, never truncated
(halo/data/pipeline/text_rows.py:148-149) — which is why this fails first, before the model loads.

Exit 0 = every row within budget; 3 = at least one row over (fail-fast); 2 = usage / IO / shape error.
Prints and optionally writes (``--report``) a JSON readback. Sanity: a max of 2 over thousands of rows
is the BatchEncoding bug, not a dataset — the shape check above turns it into an error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Exact-tokenizer length preflight for the Stage-1 SFT mixture.")
    ap.add_argument("--data", type=Path, required=True, help="sft_train.jsonl (messages schema)")
    ap.add_argument("--template", type=Path, required=True, help="pinned muse-glimmer-reasoning-effort.jinja")
    ap.add_argument("--model", required=True, help="tokenizer source, e.g. meta-models/Muse-Glimmer-30B")
    ap.add_argument("--revision", required=True)
    ap.add_argument("--max-length", type=int, required=True)
    ap.add_argument("--report", type=Path, default=None, help="optional JSON report path")
    args = ap.parse_args(argv)

    try:
        from transformers import AutoTokenizer
    except Exception as exc:  # the image carries transformers; a missing import is a wrong image
        print(f"PREFLIGHT_IMPORT_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2

    template_text = args.template.read_text(encoding="utf-8")
    try:
        tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    except Exception as exc:
        print(f"PREFLIGHT_TOKENIZER_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2
    tok.chat_template = template_text

    lengths: list[int] = []
    violations = 0
    argmax_i = -1
    argmax_n = -1
    with args.data.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            row = json.loads(line)
            # return_dict=False is load-bearing: in transformers 5.24.1 the default call returns a
            # BatchEncoding, whose len() is its 2 keys — the value 2 for every row (caught in the local
            # in-image rehearsal; the original heredoc would have passed any dataset).
            ids = tok.apply_chat_template(
                row["messages"], tokenize=True, add_generation_prompt=False, return_dict=False
            )
            if not isinstance(ids, list) or not ids or not all(isinstance(t, int) for t in ids):
                print(f"PREFLIGHT_SHAPE_FAILED: row {i}: expected a list of token ids, got {type(ids).__name__}", file=sys.stderr, flush=True)
                return 2
            n = len(ids)
            lengths.append(n)
            if n > argmax_n:
                argmax_n, argmax_i = n, i
            if n > args.max_length:
                violations += 1
    lengths.sort()

    def p(q: float) -> int:
        return lengths[min(int(len(lengths) * q), len(lengths) - 1)] if lengths else 0

    report = {
        "rows": len(lengths),
        "p50": p(0.5),
        "p90": p(0.90),
        "p95": p(0.95),
        "p99": p(0.99),
        "max": lengths[-1] if lengths else 0,
        "max_row_index": argmax_i,
        "total_tokens": sum(lengths),
        "over_budget": violations,
        "max_length": args.max_length,
        "tokenizer_class": type(tok).__name__,
        "bos_token": tok.bos_token,
        "eos_token": tok.eos_token,
        "template_sha256": hashlib.sha256(template_text.encode("utf-8")).hexdigest(),
    }
    print("LENGTH_PREFLIGHT:", json.dumps(report, sort_keys=True), flush=True)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 3 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
