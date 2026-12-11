"""Prove the R2 rows against the real release chat template, inside the pinned image: 600/600 rows carry a non-empty
`<|content_thinking|>` channel (median > 100 characters), a `<|content_text|>` channel holding the `<answer>` block, a
whole-row token count at or below the trainer's 4,096, and zero prompt overlap with every evaluation split.

Runs with the Halo image's tokenizer at the pinned revision, fetched anonymously (no token, read-only). Writes the
stats JSON and prints them; exits 1 on any failed check.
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

from transformers import AutoTokenizer  # noqa: E402

from ft_inkling import adjudicate_v1 as task  # noqa: E402
from ft_inkling import reply_channels  # noqa: E402

EVAL_SPLITS = ("eval_seen", "eval_ood", "counterfactual", "canary")


def quantile(values: list[int], share: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, int(share * len(ordered)) - 1))]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prove the R2 thinking rows against the release chat template.")
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9")
    args = parser.parse_args(argv)
    model, _, revision = args.model.partition("@")
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision or None)

    rows = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines() if line.strip()]
    eval_prompts = set()
    for name in EVAL_SPLITS:
        for case in task.generate_split(name, 42):
            eval_prompts.add(" ".join(message["content"] for message in case["messages"]))
            if not case.get("canary"):
                eval_prompts.add(task.render(case))

    tokens, thinking_chars, failures = [], [], []
    for row_ in rows:
        assistant = row_["messages"][-1]
        thinking, content = assistant["reasoning_content"], assistant["content"]
        text = tokenizer.apply_chat_template(row_["messages"], tokenize=False, add_generation_prompt=False)
        # The conversation's own system and user turns carry text channels too: the assistant's turn starts at the
        # <|message_model|> just before its thinking channel, and that turn is what is read and scored.
        thinking_at = text.find("<|content_thinking|>")
        turn = text[text.rfind("<|message_model|>", 0, thinking_at) :] if thinking_at >= 0 else text
        parts = reply_channels.split_reply(turn)
        ids = tokenizer(text)["input_ids"]
        tokens.append(len(ids))
        thinking_chars.append(len(thinking))
        user = next(message["content"] for message in reversed(row_["messages"]) if message["role"] != "assistant")
        if "<|content_thinking|>" not in text or not parts["thinking"]:
            failures.append(f"{row_['id']}: the rendered turn has no thinking channel")
        elif parts["thinking"] != thinking:
            failures.append(f"{row_['id']}: the rendered thinking channel is not the row's trace")
        elif "<|content_text|>" not in text or not parts["content"] or "<answer>" not in parts["content"]:
            failures.append(f"{row_['id']}: the rendered content channel does not hold the answer")
        elif parts["content"] != content:
            failures.append(f"{row_['id']}: the rendered content channel is not the row's canonical reply")
        elif len(ids) > 4096:
            failures.append(f"{row_['id']}: {len(ids)} tokens, above the trainer's 4,096")
        elif user in eval_prompts:
            failures.append(f"{row_['id']}: its prompt is in an evaluation split")

    stats = {
        "schema": "ft-inkling/r2-template-proof-v1",
        "model": model,
        "revision": revision,
        "rows": len(rows),
        "rows_passing": len(rows) - len(failures),
        "thinking_chars_median": quantile(thinking_chars, 0.5),
        "thinking_chars_min": min(thinking_chars) if thinking_chars else 0,
        "tokens_p50": quantile(tokens, 0.5),
        "tokens_p90": quantile(tokens, 0.9),
        "tokens_max": max(tokens) if tokens else 0,
        "overlap": sum(1 for row_ in rows if next(message["content"] for message in reversed(row_["messages"]) if message["role"] != "assistant") in eval_prompts),
        "failures": failures[:10],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(stats, indent=2, sort_keys=True))
    ok = (
        len(rows) == 600
        and not failures
        and stats["thinking_chars_median"] > 100
        and stats["tokens_max"] <= 4096
        and stats["overlap"] == 0
    )
    print("R2_TEMPLATE_PROOF_OK" if ok else "R2_TEMPLATE_PROOF_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
