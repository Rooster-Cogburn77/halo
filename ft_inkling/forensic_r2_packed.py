"""Analyse the live job's own packed sample row: markers, span resolution, and unmasked target count.

Reads the input_ids the live run logged (run.log line 1467, 3,911 ids, 6 documents) and runs Halo's own span code on
it with the tokenizer at the pin, the marker the config names, and the eos the checkpoint declares. Prints every span,
the thinking markers' labels, and the unmasked count, so the live label behaviour can be compared with the measured
54.0 tokens/row.
"""

# A command-line tool: its printed output is the product.
# ruff: noqa: T201

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from halo.data.completion_spans import (  # noqa: E402
    PACKED_SPAN_POLICY,
    PADDED_SPAN_POLICY,
    build_span_labels,
    resolve_completion_spans,
    resolve_span_bounds,
    resolve_spans_or_warn,
)
from halo.data.turn_markers import resolve_eos_token_ids, tokenize_response_template  # noqa: E402

MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyse the live packed sample row's labels.")
    ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--template", default="<|message_model|>")
    args = ap.parse_args(argv)
    ids = json.loads(args.ids.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tok.pad_token = "<|endoftext|>"
    eos = resolve_eos_token_ids(tok)
    response = tokenize_response_template(args.template, tok)
    bounds = resolve_span_bounds(tok, response, eos)
    print(json.dumps({"eos": sorted(eos), "response_ids": response,
                      "bounds": bounds._asdict(), "ids": len(ids)}, indent=2))

    names = {200001: "M", 200004: "T", 200008: "K", 200010: "C", 200006: "E", 200002: "B"}
    positions = [(k, names.get(t, "")) for k, t in enumerate(ids) if t in names]
    print("markers:", positions[:80])

    for label, policy in (("packed", PACKED_SPAN_POLICY), ("padded", PADDED_SPAN_POLICY)):
        spans = resolve_completion_spans(ids, response, eos, span_bounds=bounds, **policy)
        starts, ends = spans
        unmasked = 0
        for start, end in zip(starts, ends, strict=True):
            unmasked += (end - start + 1) if end >= start else 0
        thinking = [k for k, t in enumerate(ids) if t == 200008]
        printed = [(s, e, e - s + 1 if e >= s else 0) for s, e in zip(starts, ends, strict=True)]
        print(json.dumps({"policy": label, "spans": printed, "unmasked_span_tokens": unmasked,
                          "thinking_positions": thinking}, indent=2))

    # The labels exactly as the collator builds them: parent masks pad, then spans copy from input_ids.
    labels = torch.tensor(ids, dtype=torch.long).clone()
    labels[labels == tok.pad_token_id] = -100
    spans = resolve_spans_or_warn(ids, response, eos, train_on_last_assistant_only=False,
                                  span_policy=PACKED_SPAN_POLICY, response_prompt_template=args.template,
                                  tokenizer=tok, row_label="sample", span_bounds=bounds)
    out = build_span_labels(labels, torch.tensor(ids), spans, restore_end=True).tolist()
    thinking = [k for k, t in enumerate(ids) if t == 200008]
    print(json.dumps({
        "unmasked_tokens": sum(1 for v in out if v != -100),
        "thinking_markers": len(thinking),
        "thinking_markers_unmasked": sum(1 for k in thinking if out[k] != -100),
        "docs": sum(1 for t in ids if t == 200006),
        "unmasked_per_doc": round(sum(1 for v in out if v != -100) / max(1, sum(1 for t in ids if t == 200006)), 2),
    }, indent=2))
    ok = sum(1 for k in thinking if out[k] != -100) == len(thinking) and len(thinking) > 0
    print("R2_PACKED_SAMPLE_THINKING_TRAINS" if ok else "R2_PACKED_SAMPLE_THINKING_MASKED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
