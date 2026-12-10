"""Exact verifier for the ``calendar_exact_v1`` task (Track 14, ft-gemma lane).

Pure standard library. Deterministic. No network. No execution of model output.

A completion is scored against an item that carries ``answer_type`` and ``gold``
(plus ``enum`` for the ``enum`` type):

0. The visible answer is everything after the LAST ``<channel|>`` marker. A
   completion without that marker is the answer in full (the thinking-off form).
1. The answer line is the LAST line matching ``^\\s*ANSWER:\\s*(.*?)\\s*$``. The
   keyword is case-sensitive. No such line: reward 0.
2. The value is parsed with a strict parser for its answer type and rendered to a
   canonical form. Anything the parser rejects: reward 0.
3. Reward 1 iff the canonical rendering equals the canonical gold. No partial credit.

Canonical forms:

  date      YYYY-MM-DD             a real calendar date
  datetime  YYYY-MM-DDTHH:MM       wall clock, hour 00-23, minute 00-59
  instant   YYYY-MM-DDTHH:MM:SSZ   also accepted: +00:00 instead of Z
  int       digits only            optional leading +; no commas, decimals or words
  enum      one word from the closed list, compared case-folded
"""

import re
from datetime import date, datetime

ANSWER_TYPES = ("date", "datetime", "instant", "int", "enum")

CHANNEL_MARKER = "<channel|>"
ANSWER_LINE = re.compile(r"^\s*ANSWER:\s*(.*?)\s*$")

_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_DATETIME_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})$")
_INSTANT_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:Z|\+00:00)$")
_INT_RE = re.compile(r"^\+?\d+$")
_WORD_RE = re.compile(r"^\S+$")


def visible_answer(completion: str) -> str:
    """The part of ``completion`` after the LAST ``<channel|>`` marker (or all of it)."""
    if CHANNEL_MARKER in completion:
        return completion.rsplit(CHANNEL_MARKER, 1)[1]
    return completion


def last_answer_line(text: str):
    """The captured value of the LAST line matching the answer-line rule, or None."""
    value = None
    for line in text.splitlines():
        match = ANSWER_LINE.match(line)
        if match:
            value = match.group(1)
    return value


def canonical(answer_type, text, enum=None):
    """Strict parse of ``text`` as ``answer_type``; the canonical string or None."""
    if not isinstance(text, str):
        return None
    value = text.strip()
    if answer_type == "date":
        match = _DATE_RE.match(value)
        if not match:
            return None
        year, month, day = (int(group) for group in match.groups())
        try:
            parsed = date(year, month, day)
        except ValueError:
            return None
        return "%04d-%02d-%02d" % (parsed.year, parsed.month, parsed.day)
    if answer_type == "datetime":
        match = _DATETIME_RE.match(value)
        if not match:
            return None
        year, month, day, hour, minute = (int(group) for group in match.groups())
        try:
            parsed = datetime(year, month, day, hour, minute)
        except ValueError:
            return None
        return "%04d-%02d-%02dT%02d:%02d" % (
            parsed.year, parsed.month, parsed.day, parsed.hour, parsed.minute)
    if answer_type == "instant":
        match = _INSTANT_RE.match(value)
        if not match:
            return None
        year, month, day, hour, minute, second = (int(group) for group in match.groups())
        try:
            parsed = datetime(year, month, day, hour, minute, second)
        except ValueError:
            return None
        return "%04d-%02d-%02dT%02d:%02d:%02dZ" % (
            parsed.year, parsed.month, parsed.day, parsed.hour, parsed.minute, parsed.second)
    if answer_type == "int":
        if not _INT_RE.match(value):
            return None
        return str(int(value))
    if answer_type == "enum":
        if not _WORD_RE.match(value) or not enum:
            return None
        folded = value.casefold()
        for option in enum:
            if isinstance(option, str) and option.casefold() == folded:
                return option
        return None
    return None


def verify(completion: str, item: dict) -> int:
    """1 iff the visible answer line of ``completion`` parses to the item's gold, else 0."""
    value = last_answer_line(visible_answer(completion))
    if value is None:
        return 0
    rendered = canonical(item.get("answer_type"), value, item.get("enum"))
    if rendered is None:
        return 0
    return 1 if rendered == str(item.get("gold")) else 0
