"""Read one decoded turn of the Inkling 2 release: its thinking, its answer, and whether the cap cut it.

The release's chat template renders an assistant turn as

    <|message_model|><|content_thinking|>{reasoning}<|end_message|><|message_model|><|content_text|>{answer}<|end_message|><|content_model_end_sampling|>

(`chat_template.jinja` and `tokenizer_config.json` at the revision the config trains on). Every marker in that line is a
special token. A decode that skips special tokens returns `{reasoning}{answer}` with nothing between them, and a verifier
that reads the reply's first line reads the reasoning. That is how the smoke of Dec 8, 18:03 CT scored a model that had
answered right on 114 of 120 canaries at zero: the engine decoded with `skip_special_tokens=True`.

What is scored is the `<|content_text|>` channel. The thinking is kept beside it and never scored. The same template
emits a thinking-effort level before the first message and defaults to 0.9 when the caller names none, so the thinking
comes first and is long, and the thinking is what a 160-token cap is spent on.

This module needs no torch: the rule is tested on the workstation, and the engine only feeds it.
"""

from __future__ import annotations

import math
import re

THINKING = "<|content_thinking|>"
TEXT = "<|content_text|>"
END = "<|end_message|>"
MARKERS = (THINKING, TEXT, END)
# The template's own `effort_map`; it raises on any other name.
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
TEMPLATE_DEFAULT_EFFORT = "template default (0.9)"

_CHANNEL = re.compile(r"<\|content_(thinking|text)\|>(.*?)(?:<\|end_message\|>|$)", re.S)
_SPECIAL = re.compile(r"<\|[a-z_0-9]+\|>")
# Any channel of the release; the end-of-turn token is named `content_…` too and is not one.
_ANY_CHANNEL = re.compile(r"<\|content_(?!model_end_sampling\|)[a-z_]+\|>")


def split_reply(raw: str) -> dict:
    """`{"channels", "thinking", "content"}` for one decoded turn, its special tokens kept.

    A turn with no channel of this release at all is a model that writes plain text: its whole text is the content, as it
    was before. A turn that uses only another channel (a tool call, a tool error) has channels and no answer. A turn cut
    inside its thinking has channels and no content: it has answered nothing.
    """
    spans = _CHANNEL.findall(raw)
    if not spans and not _ANY_CHANNEL.search(raw):
        return {"channels": False, "thinking": "", "content": _SPECIAL.sub("", raw).strip()}
    return {
        "channels": True,
        "thinking": "".join(body for kind, body in spans if kind == "thinking").strip(),
        "content": "".join(body for kind, body in spans if kind == "text").strip(),
    }


def read_generation(ids: list[int], raw: str, *, max_new_tokens: int, eos_id: int | None) -> dict:
    """One decode's record: the reply that is scored, the thinking that is not, and how far the cap reached.

    `generate` pads a finished sequence after its end-of-turn token, so a sequence's length is counted up to and
    including that token; one without it ran to the cap, which is the one fact a cap has to be sized from.
    """
    stop = ids.index(eos_id) if eos_id is not None and eos_id in ids else None
    parts = split_reply(raw)
    return {
        "reply": parts["content"],
        "thinking": parts["thinking"],
        "channels": parts["channels"],
        "new_tokens": len(ids) if stop is None else stop + 1,
        "capped": stop is None and len(ids) >= max_new_tokens,
    }


def check_tokenizer(tokenizer) -> None:
    """Fail before any generation if the release no longer names the markers this module reads."""
    added = tokenizer.get_added_vocab()
    missing = [marker for marker in MARKERS if marker not in added]
    if missing:
        raise RuntimeError(f"the tokenizer does not name these channel markers: {missing}")


def quantile(values: list[float], share: float) -> float:
    """The value `share` of the way up a sorted list, read as its own member: no value is invented between two."""
    if not values:
        raise ValueError("quantile of nothing")
    return sorted(values)[min(len(values) - 1, max(0, math.ceil(share * len(values)) - 1))]
