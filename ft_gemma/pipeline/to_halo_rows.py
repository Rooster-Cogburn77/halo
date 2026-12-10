#!/usr/bin/env python3
"""Convert ``calendar_exact_v1`` item rows into Halo SFT rows.

    python3 to_halo_rows.py --items <items.jsonl> --out <rows.jsonl>

One output row per input item, in input order, LF-terminated:

    {"messages": [{"role": "user", "content": <question>},
                  {"role": "assistant", "content": "ANSWER: <gold>", "reasoning_content": <reasoning>}],
     "reasoning_effort": "medium"}

No system turn is written. The pinned template,
``jinja-templates/gemma4/gemma4-reasoning-effort.jinja`` (lines 187-218), opens its
system block itself whenever a ``reasoning_effort`` level is set, with or without a
system message, and writes ``Reasoning effort: <level>.`` followed by the level's
meaning line. The kit passes each row's field to ``apply_chat_template`` as
``reasoning_effort`` through ``reasoning_effort_field``
(``halo/configs/script_arguments.py``, lines 259-266), read per row by
``resolve_row_reasoning_effort`` (``halo/data/conversation.py``, lines 161-174),
which takes a non-blank string such as ``medium``. So an SFT config names the column:

    reasoning_effort_field: reasoning_effort

Standard library only, no network, deterministic: the same input gives the same bytes.

It refuses (exit code 2, a ``REFUSED:`` line on stderr, nothing written) when an item's
gold is not the canonical form of its answer type, when its answer line does not score 1
against the item through ``calendar_exact.verify``, when the output would hold a
different number of rows than the input holds items, when the output would overwrite the
input, or when the input is not a file of item objects.
"""

import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from calendar_exact import canonical, verify  # noqa: E402

REASONING_EFFORT = "medium"
EXIT_OK = 0
EXIT_REFUSED = 2


class Refused(Exception):
    """The input is not what this tool converts, or the output would not match it."""


def read_items(path):
    """``(line number, item)`` for every non-blank line; refuses a missing, empty or malformed file."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
    except OSError as exc:
        raise Refused("cannot read %s: %s" % (path, exc))
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError as exc:
            raise Refused("%s line %d: not JSON (%s)" % (path, number, exc))
        if not isinstance(item, dict):
            raise Refused("%s line %d: not a JSON object" % (path, number))
        rows.append((number, item))
    if not rows:
        raise Refused("%s holds no item" % path)
    return rows


def row_of(item):
    """The SFT row of one item, or ``None`` when the item lacks a question, a reasoning or a gold."""
    question, reasoning, gold = item.get("question"), item.get("reasoning"), item.get("gold")
    if not (isinstance(question, str) and question.strip()):
        return None
    if not (isinstance(reasoning, str) and reasoning.strip()):
        return None
    if not isinstance(gold, str):
        return None
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": "ANSWER: %s" % gold, "reasoning_content": reasoning},
        ],
        "reasoning_effort": REASONING_EFFORT,
    }


def check_gold(number, item):
    """Refuse an item whose gold is not canonical or whose answer line does not verify on it."""
    answer_type, gold = item.get("answer_type"), item.get("gold")
    if not isinstance(gold, str) or canonical(answer_type, gold, item.get("enum")) != gold:
        raise Refused("line %d: the gold %r is not the canonical form of answer_type %r" % (number, gold, answer_type))
    if verify("ANSWER: %s" % gold, item) != 1:
        raise Refused("line %d: the answer line does not score 1 against the item" % number)


def build_rows(rows):
    """The SFT row of every item (``None`` for an item that yields none), after checking every gold."""
    built = []
    for number, item in rows:
        check_gold(number, item)
        built.append(row_of(item))
    return built


def convert(items_path, out_path):
    """Write the SFT rows of ``items_path`` to ``out_path``; returns a small summary of what was written."""
    if os.path.abspath(items_path) == os.path.abspath(out_path):
        raise Refused("the output would overwrite the input: %s" % items_path)
    rows = read_items(items_path)
    built = build_rows(rows)
    kept = [row for row in built if row is not None]
    missing = [number for (number, _item), row in zip(rows, built) if row is None]
    if missing or len(kept) != len(rows):
        raise Refused("the output would hold %d rows for %d items (line %s yields none: no question, reasoning or gold)"
                      % (len(kept), len(rows), ", ".join(str(n) for n in missing[:5]) or "none"))
    data = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in kept).encode("utf-8")
    folder = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(folder, exist_ok=True)
    temporary = "%s.tmp" % out_path
    with open(temporary, "wb") as handle:
        handle.write(data)
    os.replace(temporary, out_path)
    return {"item_rows": len(rows), "sft_rows": len(kept), "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "reasoning_effort": REASONING_EFFORT}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Convert calendar_exact_v1 items into Halo SFT rows.")
    parser.add_argument("--items", required=True, help="an item JSONL file written by generate_data.py")
    parser.add_argument("--out", required=True, help="the SFT rows JSONL to write (one row per item)")
    args = parser.parse_args(argv)
    try:
        summary = convert(args.items, args.out)
    except Refused as exc:
        print("REFUSED: %s" % exc, file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps({"items": args.items, "out": args.out, **summary}))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
