"""Build Round 2's thinking-preserving SFT rows: the same 600 training cases as Run 1, each assistant turn carrying a
concise, deterministic rule-check trace in `reasoning_content` and the exact canonical reply in `content`.

Why this exists: Run 1 (`ft_inkling/RESULTS.md`) showed SFT fixed the missing (7 -> 0), format (1 -> 0) and facts
(4 -> 1) classes and failed only because its empty-thought targets collapsed the thinking (`thinking_chars_median`
1,468 -> 0) and the wrong decisions rose (1 -> 12). The trace below puts `adjudicate_v1`'s own rule checks into
`reasoning_content`, derived from each case's policy and facts: no GPU sampling, no model, `$0` on CPU.

The eval splits are not touched. Every row passes `adjudicate_v1.verify()` on its canonical reply, the
`reply_channels.read_generation()` round-trip on its rendered turn, and the prompt overlap with every evaluation split
is zero.
"""

# A command-line tool: its printed output is the product.
# ruff: noqa: T201

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from ft_inkling import adjudicate_v1 as task  # noqa: E402
from ft_inkling import reply_channels  # noqa: E402

EVAL_SPLITS = ("eval_seen", "eval_ood", "counterfactual", "canary")


def trace(case: dict) -> str:
    """A deterministic rule-check trace for one case, faithful to the solver that made its answer."""
    facts = case["facts"]
    lines = ["Check the policy's rules in order against the facts, then take the most severe rule that fires."]
    fired, unchecked = [], []
    for rule in case["policy"]["rules"]:
        head = f"{rule['id']}: if {task.phrase(rule['if'])}, then {rule['then']}."
        unknown = sorted(name for name in task.reads(rule["if"]) if facts.get(name) is None)
        if unknown:
            lines.append(f"{head} It cannot be checked: {', '.join(unknown)} is not among the facts.")
            unchecked.append((rule, unknown))
        elif task.holds(rule["if"], facts):
            lines.append(f"{head} It fires.")
            fired.append(rule)
        else:
            lines.append(f"{head} It does not fire.")
    answer = case["answer"]
    if fired:
        decider = min(fired, key=lambda rule: (task.SEVERITY[rule["then"]], rule["order"]))
        lines.append(f"Of the fired rules, {decider['id']} is the most severe ({decider['then']}): it decides.")
        if answer["decision"] != decider["then"]:
            lines.append(
                f"An approve cannot stand while {', '.join(answer['missing'])} leaves {answer['rule']} unchecked: "
                f"escalate."
            )
    else:
        lines.append(f"No rule fires: the policy's default, {case['policy']['default']}, decides.")
        if answer["decision"] != case["policy"]["default"]:
            lines.append(
                f"An approve cannot stand while {', '.join(answer['missing'])} leaves {answer['rule']} unchecked: "
                f"escalate."
            )
    lines.append(
        f"Deciding answer: {answer['decision']} by {answer['rule']}; facts read: "
        f"{', '.join(answer['facts']) or 'none'}; missing: {', '.join(answer['missing']) or 'none'}."
    )
    return "\n".join(lines)


def row(case: dict) -> dict:
    """One training row: the case's prompt, then the assistant turn with its trace and its canonical reply."""
    messages = [dict(message) for message in task.messages(case)]
    messages.append(
        {"role": "assistant", "content": task.canonical_reply(case), "reasoning_content": trace(case)}
    )
    return {"id": case["id"], "messages": messages, "reasoning_effort": "low"}


def rendered_turn(row_: dict) -> str:
    """The assistant turn as the release's chat template renders it, so the round-trip is checked without a model."""
    assistant = row_["messages"][-1]
    return (
        f"<|message_model|><|content_thinking|>{assistant['reasoning_content']}<|end_message|>"
        f"<|message_model|><|content_text|>{assistant['content']}<|end_message|>"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the Round-2 thinking-preserving SFT rows, deterministically.")
    parser.add_argument("--out-dir", type=Path, default=HERE / "data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    train = task.generate_split("train", args.seed)
    if len(train) != 600:
        print(f"[FAIL] the train split holds {len(train)} cases, not 600")
        return 1
    eval_prompts = set()
    for name in EVAL_SPLITS:
        for case in task.generate_split(name, args.seed):
            eval_prompts.add(" ".join(message["content"] for message in case["messages"]))
            if not case.get("canary"):
                eval_prompts.add(task.render(case))

    rows, failures = [], []
    for case in train:
        row_ = row(case)
        answer = row_["messages"][-1]["content"]
        verdict = task.verify(case, answer)
        parts = reply_channels.split_reply(rendered_turn(row_))
        round_trip = reply_channels.read_generation([1, 2, 3], rendered_turn(row_), max_new_tokens=8, eos_id=None)
        user = next(message["content"] for message in reversed(row_["messages"]) if message["role"] != "assistant")
        if not verdict["pass"]:
            failures.append(f"{case['id']}: verify {verdict}")
        elif parts["content"] != answer or round_trip["reply"] != answer or parts["thinking"] != row_["messages"][-1]["reasoning_content"]:
            failures.append(f"{case['id']}: the channel round-trip does not return the thinking and the answer")
        elif user in eval_prompts or task.render(case) in eval_prompts:
            failures.append(f"{case['id']}: its prompt is in an evaluation split")
        elif len(row_["messages"][-1]["reasoning_content"]) <= 100:
            failures.append(f"{case['id']}: its trace is {len(row_['messages'][-1]['reasoning_content'])} characters")
        rows.append(row_)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = args.out_dir / "sft_train_r2.jsonl"
    write_lf(rows_path, "".join(json.dumps(row_, sort_keys=True) + "\n" for row_ in rows))
    manifest = {
        "schema": "ft-inkling/r2-thinking-sft-v1",
        "seed": args.seed,
        "rows": len(rows),
        "files": {
            rows_path.name: {
                "bytes": rows_path.stat().st_size,
                "sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest(),
            }
        },
        "notes": "the eval splits are generated by adjudicate_v1 and untouched; 0 prompt overlap; every row's canonical reply passes the exact verifier",
    }
    write_lf(args.out_dir / "MANIFEST.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"rows {len(rows)} | failures {len(failures)} | overlap {sum(1 for row_ in rows if next(message['content'] for message in reversed(row_['messages']) if message['role'] != 'assistant') in eval_prompts)}")
    if failures:
        print("\n".join(f"[FAIL] {line}" for line in failures[:10]))
        return 1
    print(f"wrote {rows_path} ({rows_path.stat().st_size:,} bytes)")
    return 0


def write_lf(path: Path, text: str) -> None:
    assert "\r" not in text, f"{path.name} carries CR bytes"
    path.write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())
