#!/usr/bin/env python3
"""Build the G0 rows: the SFT slice and the small offline-GRPO file of the ft-gemma feasibility check.

    python ft_gemma/jobs/make_g0_rows.py --sft-in <sft_train.jsonl> --sft-out <slice.jsonl> --grpo-out <rows.jsonl>
        [--rows 4] [--sft-rows 384] [--fill-chars 0]

stdlib only, no network, deterministic: the same input and the same arguments give the same bytes.

Input: the lane's SFT rows, one JSON object per line, the conversation under ``messages``::

    {"messages": [{"role": "user", "content": "<question>"},
                  {"role": "assistant", "content": "ANSWER: <gold>", "reasoning_content": "Step 1: ...\\nStep 2: ..."}]}

A row whose assistant ``content`` does not end with an ``ANSWER:`` line is refused by line number and nothing is
written: a file the trainer reads is complete or absent.

Outputs:

- ``--sft-out``: the first ``--sft-rows`` input rows, their lines as written, as the dataset of the two SFT runs.
- ``--grpo-out``: ``--rows`` groups in the kit's offline-GRPO row contract. A group is one row holding ``prompt`` (a
  message list), ``completions`` (one message list per completion) and ``rewards`` (one float per completion): 8
  completions, 3 the gold derivation at reward 1.0 and 5 perturbed wrong answers at reward 0.0. Example::

    {"prompt": [{"role": "user", "content": "<question>"}],
     "completions": [[{"role": "assistant", "content": "ANSWER: <gold>", "reasoning_content": "Step 1: ..."}], ...],
     "rewards": [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0]}

The row contract, from the kit at the base commit (2e91de0e3aab1387d608845ecc3ec119c7924775):

- agent-docs/data/dataset-formats.md:79 names the three columns and their types: ``prompt`` List[Dict],
  ``completions`` List[List[Dict]], ``rewards`` List[float], the config field "hardcoded". Line 83: every text
  message is ``{"role": "system"|"user"|"assistant", "content": str}``. Lines 223-229: the example row, "Variable
  group sizes allowed", "Provide one reward per completion. A length mismatch raises ValueError naming the
  offending row."
- agent-docs/training-methods/grpo/offline.md:14: "A group is one row: put every completion of a prompt in one row".
  Lines 16-20: the column table, ``completions`` being "One message list per completion". Line 28: "the script
  renders prompt + completion and strips the prompt".
- halo/trainers/grpo/offline/group_rows.py:33-42 zips the three columns of a row together (``strict=True``) and
  raises on a completions/rewards length mismatch. Line 47: one ``compute_group_advantages(rewards_list, ...)``
  per group, so a reward is positional, the i-th for the i-th completion. Lines 66-71: one tokenized training row
  per completion, carrying ``group_id`` and ``group_size``.
- scripts/training/grpo/offline.py:41-53 (``render_offline_grpo_row``): ``prompt`` and each completion are message
  lists the chat template renders, so there is no string ``prompt`` field, and a completion is NOT a bare message:
  halo/data/pipeline/prompt_completion.py:23-24 concatenates the prompt with each completion's message list, and a
  flat list of messages there raises "can only concatenate list (not "dict") to list" (seen in the CPU rehearsal).
  An assistant message's ``reasoning_content`` renders as its thought channel
  (jinja-templates/gemma4/gemma4-reasoning-effort.jinja:243-246).
- halo/data/pipeline/prompt_completion.py:13-32: a completion is ``render(prompt + completion)`` minus the prompt.

``--fill-chars N`` (N greater than 0) pads the user turn, before its question, and every completion's reasoning with
numbered filler lines until each holds at least N characters, so the trainer's caps sit on full-length rows: a prompt
is left-truncated to ``max_prompt_length`` and a completion is cut from the end at ``max_completion_length``
(halo/data/pipeline/prompt_completion.py:91-94). The 2048-token GRPO run needs it, because the lane's own rows are a
few hundred tokens; without it the caps bound rows that never reach them.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
from pathlib import Path

GROUP_SIZE = 8
GOLD = 3
WRONG = GROUP_SIZE - GOLD
MIN_ROWS = 4
# Where the gold (G) and wrong (W) completions sit in a group: interleaved, so consecutive rows carry both signs.
GROUP_PATTERN = "GWWGWGWW"
# Days added to a date answer for the k-th wrong completion (k from 1); an int answer gets k added.
DATE_SHIFTS = (1, -1, 2, -3, 7)
ANSWER_LINE = re.compile(r"ANSWER:[ \t]*(\S.*?)[ \t]*$")
DATE_HEAD = re.compile(r"(\d{4}-\d{2}-\d{2})(.*)")
FILLER_WORDS = (
    "calendar",
    "schedule",
    "meeting",
    "timezone",
    "deadline",
    "weekday",
    "holiday",
    "minutes",
    "offset",
    "boundary",
    "listing",
    "record",
)


class Refused(Exception):
    """The input is not what the job reads; the message names the line."""


def filler(label: str, chars: int) -> str:
    """Numbered filler lines of plain words, at least ``chars`` characters in all (plain English runs near 4 to 5
    characters a token, so the caps are reached with margin)."""
    lines: list[str] = []
    size, count = 0, 0
    while size < chars:
        count += 1
        words = " ".join(FILLER_WORDS[(count + index) % len(FILLER_WORDS)] for index in range(8))
        line = f"{label} {count:05d}: {words}."
        lines.append(line)
        size += len(line) + 1
    return "\n".join(lines)


def wrong_answer(answer: str, k: int) -> str:
    """A wrong answer for ``answer``: a date moved by whole days, an integer moved, else the answer marked as
    perturbed (the strict parser of the design's verifier rejects it)."""
    date = DATE_HEAD.fullmatch(answer)
    if date:
        try:
            day = datetime.date.fromisoformat(date.group(1)) + datetime.timedelta(days=DATE_SHIFTS[k - 1])
        except ValueError:  # the gold is not a real date: not this tool's to fix, and still not equal to it
            pass
        else:
            return day.isoformat() + date.group(2)
    if answer.isdigit():
        return str(int(answer) + k)
    return f"{answer} (perturbed {k})"


def gold_of(row: object, where: str) -> tuple[str, str, str]:
    """``(question, gold answer, derivation)`` of one SFT row; refuses a row that is not the lane's shape."""
    if not isinstance(row, dict) or not isinstance(row.get("messages"), list) or len(row["messages"]) < 2:
        raise Refused(f"{where}: not an SFT row with a message list of at least two turns")
    user, last = row["messages"][0], row["messages"][-1]
    if not isinstance(user, dict) or user.get("role") != "user" or not isinstance(user.get("content"), str):
        raise Refused(f"{where}: the first turn is not a user message with string content")
    if not isinstance(last, dict) or last.get("role") != "assistant" or not isinstance(last.get("content"), str):
        raise Refused(f"{where}: the last turn is not an assistant message with string content")
    lines = [line.strip() for line in last["content"].splitlines() if line.strip()]
    found = ANSWER_LINE.fullmatch(lines[-1]) if lines else None
    if found is None:
        shown = lines[-1][:80] if lines else "<empty>"
        raise Refused(f"{where}: the assistant content does not end with an ANSWER: line (its last line is {shown!r})")
    derivation = last.get("reasoning_content") or ""
    if not isinstance(derivation, str):
        raise Refused(f"{where}: reasoning_content is not a string")
    return user["content"], found.group(1), derivation


def read_rows(path: Path) -> list[tuple[int, str, object]]:
    """``(line number, the line as written, the parsed row)`` for every row of a JSONL file, refusing a blank file
    and a line that is not a JSON object. The line number is the file's, so a refusal names a line a person can open."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise Refused(f"cannot read {path}: {exc}") from exc
    rows = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise Refused(f"{path} line {number}: not JSON ({exc.msg})") from exc
        if not isinstance(row, dict):
            raise Refused(f"{path} line {number}: not a JSON object")
        rows.append((number, line, row))
    if not rows:
        raise Refused(f"{path} holds no row")
    return rows


def build(
    rows: list[tuple[int, str, object]], source: str, *, groups: int, slice_rows: int, fill_chars: int
) -> tuple[list[str], list[str]]:
    """``(SFT slice lines, offline-GRPO lines)``, everything validated before either is returned."""
    if groups < MIN_ROWS:
        raise Refused(f"--rows {groups} is fewer than {MIN_ROWS}: G0 reads at least {MIN_ROWS} groups")
    if len(rows) < groups:
        raise Refused(f"{source} holds {len(rows)} rows, fewer than the {groups} groups asked for")
    sft = rows[:slice_rows]
    golds = [gold_of(row, f"{source} line {number}") for number, _line, row in sft]
    grpo = []
    for index in range(groups):
        question, answer, derivation = golds[index]
        number = sft[index][0]
        if fill_chars > 0:
            question = f"{filler('Reference note', fill_chars)}\n\n{question}"
        completions, rewards = [], []
        wrongs = 0
        for kind in GROUP_PATTERN:
            # One completion is a message list of its own (List[List[Dict]]): here one assistant message.
            if kind == "G":
                completions.append([{"role": "assistant", "content": f"ANSWER: {answer}", "reasoning_content": derivation}])
                rewards.append(1.0)
            else:
                wrongs += 1
                wrong = wrong_answer(answer, wrongs)
                if wrong == answer:
                    raise Refused(f"{source} line {number}: the perturbation of {answer!r} equals it")
                reasoning = f"{derivation}\nPerturbation {wrongs}: the answer above is replaced by a wrong one.".strip()
                completions.append([{"role": "assistant", "content": f"ANSWER: {wrong}", "reasoning_content": reasoning}])
                rewards.append(0.0)
        if fill_chars > 0:
            for completion in completions:
                completion[-1]["reasoning_content"] += "\n" + filler("Filler step", fill_chars)
        group = {"prompt": [{"role": "user", "content": question}], "completions": completions, "rewards": rewards}
        grpo.append(json.dumps(group, ensure_ascii=False))
    return [line for _number, line, _row in sft], grpo


def write_atomic(path: Path, lines: list[str]) -> None:
    """Write LF-terminated lines through a temporary file in the same folder, then rename it over the target, so a
    failed write leaves the target as it was and no partial file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write("".join(line + "\n" for line in lines))
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sft-in", type=Path, required=True, help="the lane's SFT rows (JSONL, conversation under messages)")
    parser.add_argument("--sft-out", type=Path, required=True, help="the SFT slice the two SFT runs read")
    parser.add_argument("--grpo-out", type=Path, required=True, help="the offline-GRPO rows (JSONL, one group per row)")
    parser.add_argument("--rows", type=int, default=MIN_ROWS, help=f"groups to build (at least {MIN_ROWS})")
    parser.add_argument("--sft-rows", type=int, default=384, help="rows of the SFT slice (capped at what the input holds)")
    parser.add_argument("--fill-chars", type=int, default=0, help="pad prompts and reasoning to this many characters (0: off)")
    args = parser.parse_args(argv)
    try:
        if args.sft_rows < MIN_ROWS:
            raise Refused(f"--sft-rows {args.sft_rows} is fewer than {MIN_ROWS}")
        if args.fill_chars < 0:
            raise Refused(f"--fill-chars {args.fill_chars} is negative")
        rows = read_rows(args.sft_in)
        sft, grpo = build(rows, str(args.sft_in), groups=args.rows, slice_rows=args.sft_rows, fill_chars=args.fill_chars)
        for target in (args.sft_out, args.grpo_out):
            if target.resolve() == args.sft_in.resolve():
                raise Refused(f"{target} would overwrite the input {args.sft_in}")
        write_atomic(args.sft_out, sft)
        write_atomic(args.grpo_out, grpo)
    except Refused as exc:
        print(f"REFUSED: {exc}")
        return 2
    written = [(args.sft_out, len(sft)), (args.grpo_out, len(grpo))]
    print(
        json.dumps(
            {
                "sft_in": str(args.sft_in),
                "sft_rows": len(sft),
                "grpo_groups": len(grpo),
                "group_size": GROUP_SIZE,
                "gold_per_group": GOLD,
                "wrong_per_group": WRONG,
                "rewards": "1.0 for a gold completion, 0.0 for a wrong one, positional with its completion",
                "fill_chars": args.fill_chars,
                "outputs": {str(path): {"rows": count, "sha256": sha256(path)} for path, count in written},
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
