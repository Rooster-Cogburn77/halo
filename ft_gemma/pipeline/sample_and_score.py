#!/usr/bin/env python3
"""Sample a served OpenAI-compatible endpoint and score every reply with the lane verifier.

    python3 sample_and_score.py --items <items.jsonl> --base-url http://127.0.0.1:8000/v1 --model <served name> --out-dir <dir> --arm <label> [options]

One request per (item, seed). Sampled mode is the default: ``--temperature`` above 0
and three seeds. Greedy mode is ``--temperature 0 --seeds 42``. Every request is
``POST {base_url}/chat/completions`` with exactly this JSON body, in this key order:

    {"model": <model>, "messages": [{"role": "user", "content": <question>}],
     "temperature": <temperature>, "top_p": <top_p>, "top_k": <top_k>,
     "max_tokens": <max_tokens>, "seed": <seed>,
     "chat_template_kwargs": {"reasoning_effort": <reasoning effort>}}

The arm label never enters the request, so the same item and seed get the same request
under every arm. The served template reads the effort level from
``chat_template_kwargs``, and a reasoning parser splits the reply into
``message.reasoning`` (the thought channel) and ``message.content`` (the visible
answer).

Requests run on a thread pool of ``--workers`` threads. A timeout, a transport error, a
malformed reply or an HTTP 408, 429 or 5xx status is tried again, up to three attempts
per request, waiting 1 s after the first failure and 2 s after the second. Any other
HTTP status is recorded at once. A row that still fails carries ``http_error`` and
scores 0.

Scoring: the completion text is ``"<|channel>thought\\n" + reasoning + "\\n<channel|>"
+ content`` when the reply carries a reasoning string, else ``content``;
``calendar_exact.verify(completion, item)`` scores it, so the visible answer is the
part after the LAST ``<channel|>`` marker.

Outputs, written only under ``--out-dir`` (existing files of these names are replaced):

``verdicts.jsonl``  one JSON row per (item, seed), sorted by ``item_id`` then seed,
with the keys ``item_id``, ``split``, ``family``, ``level``, ``answer_type``, ``seed``,
``pass`` (0 or 1), ``finish_reason``, ``content``, ``reasoning``, ``completion_tokens``
and ``prompt_tokens`` (each from ``usage`` when present, else null), ``latency_s``
(wall time of the row, backoff included), ``http_error`` (null or a short string) and
``attempts``. A null or missing ``content`` or ``reasoning`` is stored as an empty
string; a reply that only has ``reasoning_content`` lends it to ``reasoning``.

``results.json``  ``arm``, ``arguments`` (every argument), ``n_items``, ``n_rows``,
``pass`` (passes over rows), ``pass_by_family``, ``pass_by_level``,
``per_seed_pass_rate``, ``pass_ci95``, ``truncated`` (rows with
``finish_reason == "length"``), ``empty_answer_rows`` (rows without an HTTP error
whose visible answer holds no ``ANSWER:`` line), ``http_errors``, ``verifier_sha256``,
``sample_and_score_sha256`` and, with ``--baseline-verdicts``, ``paired``.

``pass_ci95`` is an item-level bootstrap: items are resampled with replacement 1,000
times with ``random.Random(42)``, each draw takes its pass rate over the rows of the
drawn items, and the 2.5 and 97.5 percentiles are interpolated linearly between the
ordered draw values.

``paired`` compares this arm with the verdicts file of another arm over the same items
and seeds: ``n_pairs`` (pairs present in both), ``gained`` (baseline 0, this arm 1),
``lost`` (baseline 1, this arm 0), ``delta_mean`` (mean difference over pairs),
``delta_ci95`` (the same bootstrap over per-item mean differences) and
``mcnemar_exact_p`` (two-sided exact binomial of gained against lost; 1.0 when no
pair differs). The baseline is checked against the planned (item, seed) set before any
request is sent.

stdout holds one line, ``SAMPLE_SCORE {...}`` with ``arm``, ``n_items``, ``n_rows``,
``pass``, ``pass_ci95``, ``http_errors`` and ``truncated``.

Exit codes: 0 when every row was scored and none has an HTTP error (also with
``--allow-http-errors``); 1 when any row has an HTTP error; 2 refused (bad arguments,
unreadable input, a baseline that does not match, an output path that would overwrite
the input or cannot be written); 130 when interrupted. Nothing is written on a
refusal.

Standard library only. The item file is opened read-only. No bytecode is written next
to this file. Proxies are taken from the environment (``HTTP_PROXY``, ``HTTPS_PROXY``,
``NO_PROXY``), never from system settings.
"""

import argparse
import hashlib
import http.client
import json
import math
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from calendar_exact import ANSWER_TYPES, last_answer_line, verify, visible_answer  # noqa: E402

EXIT_OK = 0
EXIT_HTTP_ERROR = 1
EXIT_REFUSED = 2
EXIT_INTERRUPTED = 130

ATTEMPTS = 3
BACKOFF_S = 1.0
DEFAULT_TIMEOUT_S = 900.0
BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_SEED = 42
CI_QUANTILES = (0.025, 0.975)
RETRIABLE_STATUSES = frozenset((408, 429))
ERROR_TEXT_LIMIT = 200
SEED_PATTERN = re.compile(r"^[+-]?\d+$")
THOUGHT_OPEN = "<|channel>thought\n"
THOUGHT_CLOSE = "\n<channel|>"

ROW_KEYS = ("item_id", "split", "family", "level", "answer_type", "seed", "pass",
            "finish_reason", "content", "reasoning", "completion_tokens",
            "prompt_tokens", "latency_s", "http_error", "attempts")
ITEM_STRINGS = ("item_id", "split", "family", "level", "answer_type", "gold")
VERDICTS_NAME = "verdicts.jsonl"
RESULTS_NAME = "results.json"


class Refused(Exception):
    """The arguments or the input are not what this tool samples; nothing is written."""


class FetchError(Exception):
    """One attempt failed: ``description`` is the short text, ``retriable`` says whether to try again."""

    def __init__(self, description, retriable):
        Exception.__init__(self, description)
        self.description = description
        self.retriable = retriable


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

def seed_list(text):
    """``"42,137,2026"`` to ``[42, 137, 2026]``."""
    seeds = []
    for part in text.split(","):
        part = part.strip()
        if not SEED_PATTERN.match(part):
            raise argparse.ArgumentTypeError("seeds are comma-separated integers, not %r" % text)
        seeds.append(int(part))
    if len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("seeds repeat in %r" % text)
    return seeds


def bounded_int(lowest, what):
    """An argparse type: an integer of at least ``lowest``."""
    def convert(text):
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError("%s must be an integer, not %r" % (what, text))
        if value < lowest:
            raise argparse.ArgumentTypeError("%s must be at least %d, not %r" % (what, lowest, text))
        return value
    return convert


def bounded_float(lowest, strict, what):
    """An argparse type: a finite number at least ``lowest``, or above it when ``strict``."""
    def convert(text):
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError("%s must be a number, not %r" % (what, text))
        too_small = value <= lowest if strict else value < lowest
        if not math.isfinite(value) or too_small:
            raise argparse.ArgumentTypeError("%s must be %s %g, not %r"
                                             % (what, "above" if strict else "at least", lowest, text))
        return value
    return convert


def non_empty(text):
    """An argparse type: a string with at least one non-blank character, stripped."""
    value = text.strip()
    if not value:
        raise argparse.ArgumentTypeError("must not be blank")
    return value


def build_parser():
    parser = argparse.ArgumentParser(
        description="Sample a served OpenAI-compatible endpoint and score every reply with calendar_exact.verify.")
    parser.add_argument("--items", required=True,
                        help="an item JSONL file (one calendar_exact_v1 item per line); opened read-only")
    parser.add_argument("--base-url", required=True,
                        help="the served base URL, for example http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True, type=non_empty, help="the served model name, sent as-is")
    parser.add_argument("--out-dir", required=True, help="folder for verdicts.jsonl and results.json")
    parser.add_argument("--arm", required=True, type=non_empty, help="a label for this arm, such as base or grpo_ep1")
    parser.add_argument("--seeds", type=seed_list, default=[42, 137, 2026],
                        help="comma-separated request seeds; one request per item and seed")
    parser.add_argument("--temperature", type=bounded_float(0.0, False, "temperature"), default=0.7,
                        help="sampling temperature; 0 with one seed is greedy mode")
    parser.add_argument("--top-p", type=bounded_float(0.0, True, "top_p"), default=0.95, help="nucleus parameter")
    parser.add_argument("--top-k", type=bounded_int(-1, "top_k"), default=20, help="top-k parameter")
    parser.add_argument("--max-tokens", type=bounded_int(1, "max_tokens"), default=4096,
                        help="most completion tokens per request")
    parser.add_argument("--workers", type=bounded_int(1, "workers"), default=32, help="requests in flight at once")
    parser.add_argument("--reasoning-effort", type=non_empty, default="medium",
                        help="the effort level passed to the served chat template")
    parser.add_argument("--baseline-verdicts", default=None,
                        help="the verdicts.jsonl of another arm over the same items and seeds")
    parser.add_argument("--allow-http-errors", action="store_true",
                        help="exit 0 even when rows carry an HTTP error")
    parser.add_argument("--timeout", type=bounded_float(0.0, True, "timeout"), default=DEFAULT_TIMEOUT_S,
                        help="seconds one attempt waits for the reply")
    return parser


def arguments_of(args):
    """Every argument, as written into ``results.json``."""
    return {
        "items": args.items,
        "base_url": args.base_url,
        "model": args.model,
        "out_dir": args.out_dir,
        "arm": args.arm,
        "seeds": list(args.seeds),
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_tokens": args.max_tokens,
        "workers": args.workers,
        "reasoning_effort": args.reasoning_effort,
        "baseline_verdicts": args.baseline_verdicts,
        "allow_http_errors": args.allow_http_errors,
        "timeout_s": args.timeout,
    }


def check_arguments(args):
    """Refuse a base URL this tool cannot post to or an output path that would overwrite an input."""
    parts = urllib.parse.urlsplit(args.base_url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise Refused("--base-url must be an http or https URL, not %r" % args.base_url)
    if parts.query or parts.fragment:
        raise Refused("--base-url must not hold a query or a fragment: %r" % args.base_url)
    if os.path.exists(args.out_dir) and not os.path.isdir(args.out_dir):
        raise Refused("--out-dir is not a folder: %s" % args.out_dir)
    outputs = [os.path.abspath(os.path.join(args.out_dir, name)) for name in (VERDICTS_NAME, RESULTS_NAME)]
    for source in (args.items, args.baseline_verdicts):
        if source and os.path.abspath(source) in outputs:
            raise Refused("the output would overwrite the input: %s" % source)


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------

def read_jsonl(path):
    """``(line number, object)`` for every non-blank line; refuses a missing, empty or malformed file."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
    except OSError as exc:
        raise Refused("cannot read %s: %s" % (path, exc))
    except ValueError as exc:
        raise Refused("%s is not UTF-8: %s" % (path, exc))
    rows = []
    for number, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise Refused("%s line %d: not JSON (%s)" % (path, number, exc))
        if not isinstance(row, dict):
            raise Refused("%s line %d: not a JSON object" % (path, number))
        rows.append((number, row))
    if not rows:
        raise Refused("%s holds no row" % path)
    return rows


def load_items(path):
    """The items of ``path`` in file order; each one is a lane item whose own gold verifies."""
    items = []
    seen = set()
    for number, row in read_jsonl(path):
        for key in ITEM_STRINGS:
            if not isinstance(row.get(key), str):
                raise Refused("%s line %d: %r is missing or not a string" % (path, number, key))
        if not row["item_id"]:
            raise Refused("%s line %d: the item_id is blank" % (path, number))
        if not isinstance(row.get("question"), str):
            raise Refused("%s line %d: the question is missing or not a string" % (path, number))
        if row["answer_type"] not in ANSWER_TYPES:
            raise Refused("%s line %d: unknown answer_type %r" % (path, number, row["answer_type"]))
        if row["item_id"] in seen:
            raise Refused("%s line %d: the item_id %s repeats" % (path, number, row["item_id"]))
        if verify("ANSWER: %s" % row["gold"], row) != 1:
            raise Refused("%s line %d: the gold %r does not score 1 against the item through the verifier"
                          % (path, number, row["gold"]))
        seen.add(row["item_id"])
        items.append(row)
    return items


def is_plain_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def load_verdicts(path):
    """``{(item_id, seed): pass}`` of a verdicts file of another arm."""
    verdicts = {}
    for number, row in read_jsonl(path):
        item_id, seed, passed = row.get("item_id"), row.get("seed"), row.get("pass")
        well_formed = isinstance(item_id, str) and bool(item_id)
        well_formed = well_formed and is_plain_int(seed) and is_plain_int(passed) and passed in (0, 1)
        if not well_formed:
            raise Refused("%s line %d: not a verdict row (item_id string, integer seed, pass 0 or 1)"
                          % (path, number))
        if (item_id, seed) in verdicts:
            raise Refused("%s line %d: the pair (%s, seed %d) repeats" % (path, number, item_id, seed))
        verdicts[(item_id, seed)] = passed
    return verdicts


def show_pairs(pairs):
    """Up to five ``(item_id, seed)`` pairs as text."""
    if not pairs:
        return "(none)"
    shown = ", ".join("%s seed %d" % pair for pair in pairs[:5])
    return "(%s%s)" % (shown, ", ..." if len(pairs) > 5 else "")


def check_baseline(items, seeds, baseline):
    """Refuse a baseline that does not cover exactly the (item, seed) pairs this run will produce."""
    planned = {(item["item_id"], seed) for item in items for seed in seeds}
    missing = sorted(planned - set(baseline))
    extra = sorted(set(baseline) - planned)
    if missing or extra:
        raise Refused("the baseline does not cover the same (item, seed) set as this run: "
                      "%d pair(s) of this run are missing from the baseline %s; "
                      "%d pair(s) of the baseline are not in this run %s"
                      % (len(missing), show_pairs(missing), len(extra), show_pairs(extra)))


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------

def is_retriable_status(code):
    """HTTP 408, 429 and every 5xx status are tried again; any other status is recorded at once."""
    return code in RETRIABLE_STATUSES or 500 <= code < 600


def is_timeout(exc):
    return isinstance(exc, TimeoutError) or type(exc).__name__ == "timeout"


def short(text):
    return text if len(text) <= ERROR_TEXT_LIMIT else text[:ERROR_TEXT_LIMIT]


def describe(exc):
    """The short text recorded for a failed attempt that is not an HTTP status."""
    if isinstance(exc, urllib.error.URLError):
        if is_timeout(exc.reason):
            return "timeout"
        return short("URLError: %s" % exc.reason)
    if is_timeout(exc):
        return "timeout"
    return short("%s: %s" % (type(exc).__name__, exc))


_OPENER = None


def opener():
    """A urllib opener that takes proxies from the environment only, never from system settings."""
    global _OPENER
    if _OPENER is None:
        _OPENER = urllib.request.build_opener(
            urllib.request.ProxyHandler(urllib.request.getproxies_environment()))
    return _OPENER


def token_count(value):
    """``value`` when it is a non-negative integer, else None."""
    if is_plain_int(value) and value >= 0:
        return value
    return None


def parse_reply(raw):
    """The reply fields of one chat-completion body; a malformed body raises ``FetchError``."""
    try:
        data = json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        raise FetchError("bad reply: not JSON", True) from None
    if not isinstance(data, dict):
        raise FetchError("bad reply: not a JSON object", True)
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise FetchError("bad reply: no choices", True)
    first = choices[0]
    message = first.get("message")
    if not isinstance(message, dict):
        raise FetchError("bad reply: no message", True)
    content = message.get("content")
    reasoning = message.get("reasoning")
    if not isinstance(reasoning, str):
        reasoning = message.get("reasoning_content")
    usage = data.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    finish_reason = first.get("finish_reason")
    return {
        "content": content if isinstance(content, str) else "",
        "reasoning": reasoning if isinstance(reasoning, str) else "",
        "finish_reason": finish_reason if isinstance(finish_reason, str) else None,
        "completion_tokens": token_count(usage.get("completion_tokens")),
        "prompt_tokens": token_count(usage.get("prompt_tokens")),
    }


def chat_once(url, body_bytes, timeout_s):
    """One POST of ``body_bytes``: the parsed reply, or ``FetchError``."""
    request = urllib.request.Request(
        url, data=body_bytes, method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"})
    try:
        with opener().open(request, timeout=timeout_s) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        try:
            exc.read()
        except Exception:  # noqa: BLE001
            pass
        finally:
            exc.close()
        raise FetchError("HTTP %d" % exc.code, is_retriable_status(exc.code)) from None
    except urllib.error.URLError as exc:
        raise FetchError(describe(exc), True) from None
    except (http.client.HTTPException, OSError, ValueError) as exc:
        raise FetchError(describe(exc), True) from None
    return parse_reply(raw)


def fetch(url, body_bytes, timeout_s, attempts=ATTEMPTS, backoff_s=BACKOFF_S, sleep=time.sleep):
    """``(reply, attempts, error)``: the parsed reply with ``error`` None, or None with the last error text."""
    error = "no attempt made"
    used = 0
    for used in range(1, attempts + 1):
        try:
            return chat_once(url, body_bytes, timeout_s), used, None
        except FetchError as exc:
            error = exc.description
            if not exc.retriable or used == attempts:
                break
            sleep(backoff_s * (2 ** (used - 1)))
    return None, used, error


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def build_completion(reasoning, content):
    """The completion text the verifier sees: the thought channel wrapped around the visible answer."""
    if reasoning:
        return THOUGHT_OPEN + reasoning + THOUGHT_CLOSE + content
    return content


def request_body(model, question, settings, seed):
    """The exact JSON body of one request."""
    return {
        "model": model,
        "messages": [{"role": "user", "content": question}],
        "temperature": settings["temperature"],
        "top_p": settings["top_p"],
        "top_k": settings["top_k"],
        "max_tokens": settings["max_tokens"],
        "seed": seed,
        "chat_template_kwargs": {"reasoning_effort": settings["reasoning_effort"]},
    }


def encode_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8", "backslashreplace")


def sample_one(item, seed, url, body_bytes, timeout_s):
    """One verdict row: the sampled and scored reply, or the HTTP error."""
    started = time.perf_counter()
    reply, attempts, error = fetch(url, body_bytes, timeout_s)
    latency = time.perf_counter() - started
    row = {
        "item_id": item["item_id"],
        "split": item["split"],
        "family": item["family"],
        "level": item["level"],
        "answer_type": item["answer_type"],
        "seed": seed,
        "pass": 0,
        "finish_reason": None,
        "content": "",
        "reasoning": "",
        "completion_tokens": None,
        "prompt_tokens": None,
        "latency_s": round(latency, 3),
        "http_error": error,
        "attempts": attempts,
    }
    if reply is not None:
        row["finish_reason"] = reply["finish_reason"]
        row["content"] = reply["content"]
        row["reasoning"] = reply["reasoning"]
        row["completion_tokens"] = reply["completion_tokens"]
        row["prompt_tokens"] = reply["prompt_tokens"]
        row["pass"] = verify(build_completion(reply["reasoning"], reply["content"]), item)
    return row


def sample_all(items, args):
    """Every (item, seed) request on a thread pool; the rows sorted by ``item_id`` then seed."""
    url = args.base_url.rstrip("/") + "/chat/completions"
    settings = {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
                "max_tokens": args.max_tokens, "reasoning_effort": args.reasoning_effort}
    pool = ThreadPoolExecutor(max_workers=args.workers)
    try:
        futures = [pool.submit(sample_one, item, seed, url,
                               encode_json(request_body(args.model, item["question"], settings, seed)),
                               args.timeout)
                   for item in items for seed in args.seeds]
        rows = [future.result() for future in as_completed(futures)]
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    rows.sort(key=lambda row: (row["item_id"], row["seed"]))
    return rows


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def percentile(ordered, quantile):
    """The ``quantile`` of the ascending ``ordered`` values, interpolated linearly between neighbours."""
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower = int(math.floor(position))
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def bootstrap_ci95(numerators, denominators, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Item-level bootstrap: the 95 percent interval of ``sum(numerators) / sum(denominators)``.

    ``numerators[i]`` and ``denominators[i]`` belong to one item. Every draw picks
    ``len(numerators)`` items with replacement and takes the ratio of the sums.
    """
    count = len(numerators)
    rng = random.Random(seed)
    values = []
    for _ in range(draws):
        top = 0
        bottom = 0
        for _ in range(count):
            index = rng.randrange(count)
            top += numerators[index]
            bottom += denominators[index]
        values.append(top / bottom)
    values.sort()
    return [percentile(values, CI_QUANTILES[0]), percentile(values, CI_QUANTILES[1])]


def mcnemar_exact_p(gained, lost):
    """Two-sided exact binomial test of ``gained`` against ``lost``; 1.0 when no pair differs."""
    total = gained + lost
    if total == 0:
        return 1.0
    fewer = min(gained, lost)
    tails = sum(math.comb(total, i) for i in range(fewer + 1))
    return min(1.0, (2 * tails) / (2 ** total))


def rate_by(rows, key):
    """``{value: passes over rows}`` for every value of ``row[key]``, in sorted order."""
    passes, counts = {}, {}
    for row in rows:
        value = row[key]
        passes[value] = passes.get(value, 0) + row["pass"]
        counts[value] = counts.get(value, 0) + 1
    return {value: passes[value] / counts[value] for value in sorted(passes)}


def per_item(rows):
    """``([item ids], [passes], [rows])``: one entry per item, in the sorted order of ``rows``."""
    ids, passes, counts = [], [], []
    for row in rows:
        if not ids or ids[-1] != row["item_id"]:
            ids.append(row["item_id"])
            passes.append(0)
            counts.append(0)
        passes[-1] += row["pass"]
        counts[-1] += 1
    return ids, passes, counts


def row_has_answer(row):
    """Whether the visible answer of a scored row holds an ``ANSWER:`` line."""
    completion = build_completion(row["reasoning"], row["content"])
    return last_answer_line(visible_answer(completion)) is not None


def paired_stats(rows, baseline):
    """``paired``: this arm against ``baseline`` (``{(item_id, seed): pass}`` of another arm)."""
    ids, _, _ = per_item(rows)
    differences = [[] for _ in ids]
    position = {item_id: index for index, item_id in enumerate(ids)}
    for row in rows:
        differences[position[row["item_id"]]].append(row["pass"] - baseline[(row["item_id"], row["seed"])])
    gained = sum(1 for item in differences for value in item if value == 1)
    lost = sum(1 for item in differences for value in item if value == -1)
    n_pairs = len(rows)
    means = [sum(item) / len(item) for item in differences]
    return {
        "n_pairs": n_pairs,
        "gained": gained,
        "lost": lost,
        "delta_mean": (gained - lost) / n_pairs,
        "delta_ci95": bootstrap_ci95(means, [1] * len(means)),
        "mcnemar_exact_p": mcnemar_exact_p(gained, lost),
    }


def file_sha256(path):
    try:
        with open(path, "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    except OSError as exc:
        raise Refused("cannot read %s: %s" % (path, exc))


def build_results(args, items, rows, baseline):
    """``results.json``: the summary of every row, with ``paired`` when a baseline was given."""
    _, passes_per_item, rows_per_item = per_item(rows)
    n_rows = len(rows)
    per_seed = {}
    for seed in args.seeds:
        of_seed = [row for row in rows if row["seed"] == seed]
        per_seed[str(seed)] = sum(row["pass"] for row in of_seed) / len(of_seed)
    results = {
        "arm": args.arm,
        "arguments": arguments_of(args),
        "n_items": len(items),
        "n_rows": n_rows,
        "pass": sum(row["pass"] for row in rows) / n_rows,
        "pass_by_family": rate_by(rows, "family"),
        "pass_by_level": rate_by(rows, "level"),
        "per_seed_pass_rate": per_seed,
        "pass_ci95": bootstrap_ci95(passes_per_item, rows_per_item),
        "truncated": sum(1 for row in rows if row["finish_reason"] == "length"),
        "empty_answer_rows": sum(1 for row in rows if row["http_error"] is None and not row_has_answer(row)),
        "http_errors": sum(1 for row in rows if row["http_error"] is not None),
        "verifier_sha256": file_sha256(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                    "calendar_exact.py")),
        "sample_and_score_sha256": file_sha256(os.path.abspath(__file__)),
    }
    if baseline is not None:
        results["paired"] = paired_stats(rows, baseline)
    return results


def score_line(results):
    """The one stdout line."""
    summary = {key: results[key] for key in ("arm", "n_items", "n_rows", "pass", "pass_ci95",
                                            "http_errors", "truncated")}
    return "SAMPLE_SCORE " + json.dumps(summary)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_outputs(out_dir, rows, results):
    """``verdicts.jsonl`` and ``results.json`` under ``out_dir``.

    Both files are written whole as temporary copies first and swapped into place
    only once both exist, so a failed write leaves the folder as it was.
    """
    verdicts = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
    payloads = ((VERDICTS_NAME, verdicts.encode("utf-8", "backslashreplace")),
                (RESULTS_NAME, (json.dumps(results, ensure_ascii=False, indent=2) + "\n")
                 .encode("utf-8", "backslashreplace")))
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError as exc:
        raise Refused("cannot create --out-dir %s: %s" % (out_dir, exc))
    temporary = []
    try:
        for name, data in payloads:
            path = os.path.join(out_dir, name + ".tmp")
            with open(path, "wb") as handle:
                handle.write(data)
            temporary.append((path, os.path.join(out_dir, name)))
        for source, target in temporary:
            os.replace(source, target)
    except OSError as exc:
        for source, _target in temporary:
            try:
                os.remove(source)
            except OSError:
                pass
        raise Refused("cannot write under %s: %s" % (out_dir, exc))


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        check_arguments(args)
        items = load_items(args.items)
        baseline = None
        if args.baseline_verdicts is not None:
            baseline = load_verdicts(args.baseline_verdicts)
            check_baseline(items, args.seeds, baseline)
        rows = sample_all(items, args)
        results = build_results(args, items, rows, baseline)
    except Refused as exc:
        print("REFUSED: %s" % exc, file=sys.stderr)
        return EXIT_REFUSED
    except KeyboardInterrupt:
        print("INTERRUPTED: nothing written", file=sys.stderr)
        return EXIT_INTERRUPTED
    try:
        write_outputs(args.out_dir, rows, results)
    except Refused as exc:
        print("REFUSED: %s" % exc, file=sys.stderr)
        return EXIT_REFUSED
    print(score_line(results))
    if results["http_errors"] and not args.allow_http_errors:
        return EXIT_HTTP_ERROR
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
