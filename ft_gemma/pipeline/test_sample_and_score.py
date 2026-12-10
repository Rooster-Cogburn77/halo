#!/usr/bin/env python3
"""Standalone tests for ``sample_and_score.py`` (no pytest).

Run from any writable directory; the lane folder may be read-only:

    python3 -B test_sample_and_score.py

A stand-in for the served endpoint (``http.server.ThreadingHTTPServer`` on
127.0.0.1) records every request body and answers from a table: for three items
the gold answer, for another a wrong one; one reply carries its ``ANSWER:`` line
only inside the reasoning; one ends with ``finish_reason: "length"``; one request
path answers HTTP 500 twice and then succeeds; one always answers HTTP 500. Further
replies wait before answering or close the connection, to exercise the timeout, the
retries and the thread pool. The tool runs as a subprocess over eight crafted
items. It writes only under the current working directory (a temporary folder it
removes at the end) and never touches the lane folder or the item file.

Output: one ``test <name> PASS|FAIL ...`` line per check and a final
``SUMMARY failures=N``. Exit code 0 when nothing failed, else 1.
"""

import hashlib
import http.server
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "sample_and_score.py")
VERIFIER = os.path.join(HERE, "calendar_exact.py")

sys.dont_write_bytecode = True
sys.path.insert(0, HERE)

import calendar_exact as ce  # noqa: E402
import sample_and_score as sas  # noqa: E402

MODEL = "standin-model"
SEEDS = [42, 137, 2026]
ROW_KEYS = ["item_id", "split", "family", "level", "answer_type", "seed", "pass",
            "finish_reason", "content", "reasoning", "completion_tokens", "prompt_tokens",
            "latency_s", "http_error", "attempts"]
BODY_ORDER = ["model", "messages", "temperature", "top_p", "top_k", "max_tokens", "seed",
              "chat_template_kwargs"]
RESULT_KEYS = ["arm", "arguments", "n_items", "n_rows", "pass", "pass_by_family", "pass_by_level",
               "per_seed_pass_rate", "pass_ci95", "truncated", "empty_answer_rows", "http_errors",
               "verifier_sha256", "sample_and_score_sha256"]
PAIRED_KEYS = ["n_pairs", "gained", "lost", "delta_mean", "delta_ci95", "mcnemar_exact_p"]
ARGUMENT_KEYS = ["items", "base_url", "model", "out_dir", "arm", "seeds", "temperature", "top_p",
                 "top_k", "max_tokens", "workers", "reasoning_effort", "baseline_verdicts",
                 "allow_http_errors"]
SCORE_KEYS = ["arm", "n_items", "n_rows", "pass", "pass_ci95", "http_errors", "truncated"]

PASSED = []
FAILED = []
SERVERS = []
SCENARIOS = {}
CREATED = set()
WORK = None
HERE_BEFORE = []
ITEMS_SHA = ""
SETUP_ERROR = "the scenarios were not prepared"


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------

def check(name, function):
    try:
        detail = function()
    except Exception as exc:  # noqa: BLE001
        print("test %s FAIL %s: %s" % (name, type(exc).__name__, exc))
        FAILED.append(name)
        return
    print("test %s PASS%s" % (name, (" " + detail) if detail else ""))
    PASSED.append(name)


def expect(condition, message):
    if not condition:
        raise AssertionError(message)


def same(actual, expected, message):
    if actual != expected:
        raise AssertionError("%s: got %r, expected %r" % (message, actual, expected))


def sha256_of(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


# ---------------------------------------------------------------------------
# Fixtures: eight crafted items in the lane's item shape
# ---------------------------------------------------------------------------

def item(index, family, level, answer_type, gold, question, enum=None):
    row = {"item_id": "eval_seen-%s-%s-%04d" % (family, level, index), "split": "eval_seen",
           "family": family, "level": level, "answer_type": answer_type, "gold": gold}
    if enum is not None:
        row["enum"] = enum
    row["params"] = {}
    row["question"] = question
    row["reasoning"] = "Step 1: Solve it.\nStep 2: The answer is %s." % gold
    return row


DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DATE_QUESTION = "Business days are Monday to Friday, with no holidays. What date is %d business days " \
                "after %s? End your reply with exactly one line of the form `ANSWER: YYYY-MM-DD`."
ITEMS = [
    item(1, "business_days", "simple", "date", "2013-04-30", DATE_QUESTION % (37, "2013-03-08")),
    item(2, "business_days", "moderate", "date", "2019-11-25", DATE_QUESTION % (23, "2019-10-23")),
    item(3, "tz_convert", "moderate", "datetime", "2026-03-29T09:30",
         "A meeting starts at 2026-03-29T15:30 in Europe/Berlin. Give the same moment in America/New_York. "
         "End your reply with exactly one line of the form `ANSWER: YYYY-MM-DDTHH:MM`."),
    item(4, "tz_convert", "challenging", "datetime", "2026-11-01T04:00",
         "A release is scheduled at 2026-11-01T13:00 in Europe/Paris. Give the same moment in "
         "America/Los_Angeles. End your reply with exactly one line of the form `ANSWER: YYYY-MM-DDTHH:MM`."),
    item(5, "epoch_conv", "simple", "int", "135379",
         "How many seconds pass between 1970-01-01T00:00:00Z and 1970-01-02T13:36:19Z? End your reply with "
         "exactly one line of the form `ANSWER: <integer>`."),
    item(6, "epoch_conv", "challenging", "instant", "2026-01-02T03:04:05Z",
         "Give the UTC instant of unix second 1767323045. End your reply with exactly one line of the form "
         "`ANSWER: YYYY-MM-DDTHH:MM:SSZ`."),
    item(7, "weekday_nth", "simple", "enum", "Tuesday",
         "Which weekday is 2026-03-31? End your reply with exactly one line of the form `ANSWER: <weekday>`.",
         DAYS),
    item(8, "age_exact", "moderate", "int", "41",
         "How many whole months pass from 2020-03-24 to 2023-09-09? End your reply with exactly one line of "
         "the form `ANSWER: <integer>`."),
]
IDS = [row["item_id"] for row in ITEMS]
ITEM_BY_ID = {row["item_id"]: row for row in ITEMS}
QUESTIONS = {row["question"]: row["item_id"] for row in ITEMS}
PLANNED = sorted((row["item_id"], seed) for row in ITEMS for seed in SEEDS)

# What the sampled scenario's table guarantees for every seed of each item.
EXPECTED_PASS = [1, 0, 0, 0, 1, 0, 1, 0]
# The baseline wins on these pairs and nowhere else, which makes exactly three pairs
# gained (baseline 0, this arm 1) and one pair lost (baseline 1, this arm 0).
BASELINE_ONE = {(IDS[0], 137), (IDS[0], 2026), (IDS[4], 137), (IDS[4], 2026), (IDS[6], 42),
                (IDS[6], 137), (IDS[1], 137)}


def gold_reply(row):
    return {"reasoning": "Step 1: Solve it.\nStep 2: The answer is %s." % row["gold"],
            "content": "ANSWER: %s" % row["gold"]}


def full_table():
    """Gold for three items and a different kind of failure for every other one."""
    table = {
        IDS[0]: gold_reply(ITEMS[0]),
        IDS[1]: {"reasoning": "Step 1: Count one day too many.\nStep 2: The answer is 2019-11-26.",
                 "content": "ANSWER: 2019-11-26", "usage": None},
        IDS[2]: {"reasoning": "Step 1: Apply the offsets.\nANSWER: %s" % ITEMS[2]["gold"],
                 "content": "The converted wall clock follows from the two offsets."},
        IDS[3]: {"reasoning": "Step 1: List the offsets.",
                 "content": "Let me work through the time zones step by step. First,",
                 "finish_reason": "length"},
        IDS[4]: dict(gold_reply(ITEMS[4]), fail_times=2),
        IDS[5]: {"status": 500},
        IDS[6]: {"reasoning": "ANSWER: Monday",
                 "content": "<|channel>thought\nANSWER: Monday\n<channel|>ANSWER: Tuesday"},
        IDS[7]: {"content": None, "reasoning": "Step 1: Count the months.\nStep 2: The answer is 41."},
    }
    for index, item_id in enumerate(table):
        if index != 1:
            table[item_id]["usage"] = {"prompt_tokens": 100 + index, "completion_tokens": 200 + index,
                                       "total_tokens": 300 + 2 * index}
    return table


def clean_table():
    return {row["item_id"]: gold_reply(row) for row in ITEMS}


def expected_body(question, seed, temperature=0.7, top_p=0.95, top_k=20, max_tokens=4096, effort="medium"):
    """The request body the brief specifies, written out here."""
    return {"model": MODEL, "messages": [{"role": "user", "content": question}],
            "temperature": temperature, "top_p": top_p, "top_k": top_k, "max_tokens": max_tokens,
            "seed": seed, "chat_template_kwargs": {"reasoning_effort": effort}}


def expected_rates(seeds):
    """The pass rates of the sampled scenario's table, computed here and not with the tool."""
    rows = [(row["family"], row["level"], seed, EXPECTED_PASS[index])
            for index, row in enumerate(ITEMS) for seed in seeds]

    def rate(picked):
        return sum(passed for _, _, _, passed in picked) / len(picked)

    return {
        "pass": rate(rows),
        "pass_by_family": {family: rate([r for r in rows if r[0] == family])
                           for family in sorted({r[0] for r in rows})},
        "pass_by_level": {level: rate([r for r in rows if r[1] == level])
                          for level in sorted({r[1] for r in rows})},
        "per_seed_pass_rate": {str(seed): rate([r for r in rows if r[2] == seed]) for seed in seeds},
    }


# ---------------------------------------------------------------------------
# The stand-in endpoint
# ---------------------------------------------------------------------------

class StandIn:
    """The stand-in endpoint on 127.0.0.1: it records every request and answers from a table.

    ``questions`` maps a question text to an item id. ``table`` maps an item id, or an
    ``(item id, seed)`` pair, to a reply spec: ``content`` (default ""), ``reasoning``,
    ``finish_reason`` (default "stop"), ``usage`` (left out when absent or None),
    ``status`` (that HTTP error code instead of a reply), ``fail_times`` (how many of
    the first requests for that key answer ``fail_status``, default 500, before the
    reply), ``raw`` (bytes sent with status 200 instead of a chat completion),
    ``sleep`` (seconds to wait before answering) and ``drop`` (close the connection
    without a reply). A request whose question is unknown or has no spec gets HTTP 400.
    """

    def __init__(self, questions, table):
        self.by_question = dict(questions)
        self.table = dict(table)
        self.requests = []
        self.hits = {}
        self.in_flight = 0
        self.peak = 0
        self.lock = threading.Lock()
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                owner.handle(self)

            def log_message(self, *args):
                pass

        class Server(http.server.ThreadingHTTPServer):
            daemon_threads = True
            request_queue_size = 128

            def handle_error(self, request, client_address):
                pass

        self.httpd = Server(("127.0.0.1", 0), Handler)
        self.base_url = "http://127.0.0.1:%d/v1" % self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever,
                                       kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def spec_for(self, body):
        """The reply spec of one request body and the ``(item id, seed)`` it belongs to."""
        if not isinstance(body, dict):
            return {"status": 400}, None
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages or not isinstance(messages[0], dict):
            return {"status": 400}, None
        item_id = self.by_question.get(messages[0].get("content"))
        if item_id is None:
            return {"status": 400}, None
        key = (item_id, body.get("seed"))
        spec = self.table.get(key)
        if spec is None:
            spec = self.table.get(item_id)
        count = self.hits.get(key, 0) + 1
        self.hits[key] = count
        spec = dict(spec) if spec is not None else {"status": 400}
        if count <= spec.get("fail_times", 0):
            spec = {"status": spec.get("fail_status", 500)}
        return spec, key

    def handle(self, handler):
        length = int(handler.headers.get("Content-Length") or 0)
        raw = handler.rfile.read(length) if length > 0 else b""
        try:
            body = json.loads(raw.decode("utf-8"))
        except ValueError:
            body = None
        with self.lock:
            spec, key = self.spec_for(body)
            self.requests.append({"path": handler.path, "raw": raw, "key": key,
                                  "content_type": handler.headers.get("Content-Type")})
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
        try:
            self.respond(handler, spec, body)
        finally:
            with self.lock:
                self.in_flight -= 1

    def respond(self, handler, spec, body):
        if spec.get("drop"):
            handler.close_connection = True
            return
        if spec.get("sleep"):
            time.sleep(spec["sleep"])
        status = spec.get("status", 200)
        if "raw" in spec:
            payload = spec["raw"]
            if not isinstance(payload, bytes):
                payload = json.dumps(payload).encode("utf-8")
        elif "status" in spec:
            payload = json.dumps({"error": {"message": "stand-in failure", "type": "server_error",
                                            "code": status}}).encode("utf-8")
        else:
            message = {"role": "assistant", "content": spec.get("content", "")}
            if "reasoning" in spec:
                message["reasoning"] = spec["reasoning"]
            if "reasoning_content" in spec:
                message["reasoning_content"] = spec["reasoning_content"]
            reply = {"id": "chatcmpl-standin", "object": "chat.completion", "created": 0,
                     "model": body.get("model"),
                     "choices": [{"index": 0, "message": message,
                                  "finish_reason": spec.get("finish_reason", "stop")}]}
            if spec.get("usage") is not None:
                reply["usage"] = spec["usage"]
            payload = json.dumps(reply).encode("utf-8")
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(payload)))
        handler.end_headers()
        handler.wfile.write(payload)

    def bodies(self):
        """``{(item id, seed): [raw request bodies]}`` in arrival order."""
        grouped = {}
        for record in list(self.requests):
            grouped.setdefault(record["key"], []).append(record["raw"])
        return grouped


# ---------------------------------------------------------------------------
# Running the tool
# ---------------------------------------------------------------------------

def start(table):
    server = StandIn(QUESTIONS, table)
    SERVERS.append(server)
    return server


def launch(items_path, base_url, out_dir, arm, extra):
    """Run the tool once; returns the process and the seconds it took."""
    command = [sys.executable, "-B", TOOL, "--items", items_path, "--base-url", base_url,
               "--model", MODEL, "--out-dir", out_dir, "--arm", arm] + list(extra)
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    started = time.perf_counter()
    process = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace",
                             env=environment, cwd=WORK, timeout=300)
    return process, time.perf_counter() - started


def read_verdicts(path):
    with open(path, "rb") as handle:
        data = handle.read()
    expect(data.endswith(b"\n") and b"\r" not in data, "verdicts.jsonl must be LF-terminated text")
    return [json.loads(line) for line in data.decode("utf-8").split("\n") if line]


def read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    CREATED.add(os.path.basename(path))


def scenario(name, table, extra=(), arm="base", items_path=None, slash=False):
    """Start a stand-in with ``table``, run the tool once against it and keep what it did."""
    server = start(table)
    out_dir = os.path.join(WORK, "out_" + name)
    record = {"server": server, "out_dir": out_dir, "rows": None, "results": None, "listing": None}
    SCENARIOS[name] = record
    base_url = server.base_url + "/" if slash else server.base_url
    record["process"], record["seconds"] = launch(items_path or ITEMS_PATH, base_url, out_dir, arm, extra)
    if os.path.isdir(out_dir):
        CREATED.add("out_" + name)
        record["listing"] = sorted(os.listdir(out_dir))
        if "verdicts.jsonl" in record["listing"]:
            record["rows"] = read_verdicts(os.path.join(out_dir, "verdicts.jsonl"))
        if "results.json" in record["listing"]:
            record["results"] = read_json(os.path.join(out_dir, "results.json"))
    return record


def get(name):
    """The record of a scenario; an AssertionError when the scenario did not run."""
    record = SCENARIOS.get(name)
    if record is None or "process" not in record:
        raise AssertionError("scenario %s did not run: %s" % (name, SETUP_ERROR))
    return record


def scored(name):
    """The record of a scenario that must have scored every row."""
    record = get(name)
    expect(record["process"].returncode in (0, 1) and record["rows"] is not None
           and record["results"] is not None,
           "scenario %s did not score (exit %s, stderr %r)" % (name, record["process"].returncode,
                                                               record["process"].stderr[-400:]))
    return record


def rows_by_key(name):
    return {(row["item_id"], row["seed"]): row for row in scored(name)["rows"]}


def refused(name, needle=None):
    """A refused scenario: exit code 2, the reason on stderr, no output folder, no request."""
    record = get(name)
    process = record["process"]
    same(process.returncode, 2, "%s exit code (stderr: %s)" % (name, process.stderr.strip()[-300:]))
    expect("REFUSED:" in process.stderr or "error:" in process.stderr,
           "%s does not say why on stderr: %r" % (name, process.stderr[-300:]))
    if needle is not None:
        expect(needle in process.stderr, "%s stderr lacks %r: %r" % (name, needle, process.stderr[-300:]))
    same(process.stdout, "", "%s stdout" % name)
    same(record["listing"], None, "%s wrote its output folder" % name)
    same(record["server"].requests, [], "%s sent a request" % name)
    return record


# ---------------------------------------------------------------------------
# Checks on the sampled scenario
# ---------------------------------------------------------------------------

def request_body_exact():
    requests = scored("main")["server"].requests
    same(len(requests), 36, "requests recorded: 24 rows plus 2 retries on each of two items")
    for request in requests:
        same(request["path"], "/v1/chat/completions", "request path")
        same(request["content_type"], "application/json", "Content-Type")
        ordered = json.loads(request["raw"].decode("utf-8"), object_pairs_hook=list)
        same([key for key, _ in ordered], BODY_ORDER, "body key order")
        same([key for key, _ in ordered[1][1][0]], ["role", "content"], "message key order")
        same([key for key, _ in ordered[7][1]], ["reasoning_effort"], "chat_template_kwargs keys")
        body = json.loads(request["raw"].decode("utf-8"))
        same(len(body["messages"]), 1, "one message")
        same(body["messages"][0]["role"], "user", "the message role")
        same(body, expected_body(body["messages"][0]["content"], body["seed"]), "body")
    return "36 requests, exact body and key order"


def seeds_and_arms():
    first = scored("main")["server"].bodies()
    second = scored("allow")["server"].bodies()
    same(sorted(first), PLANNED, "(item, seed) keys of arm base")
    same(sorted(second), PLANNED, "(item, seed) keys of arm grpo_ep1")
    for key in PLANNED:
        same(len(set(first[key])), 1, "retries repeat the same body for %s" % (key,))
        same(first[key][0], second[key][0], "the same body under both arms for %s" % (key,))
    for row in ITEMS:
        others = [json.loads(first[(row["item_id"], seed)][0]) for seed in SEEDS[1:]]
        low = json.loads(first[(row["item_id"], SEEDS[0])][0])
        same([low["seed"]] + [other["seed"] for other in others], SEEDS, "the seeds sent for %s" % row["item_id"])
        for other in others:
            expect(low != other, "two seeds send the same body")
            del other["seed"]
        del low["seed"]
        for other in others:
            same(low, other, "only the seed differs between seeds")
    return "24 pairs byte-identical across arms base and grpo_ep1"


def rows_shape():
    record = scored("main")
    rows = record["rows"]
    same(len(rows), 24, "rows")
    same([list(row) for row in rows], [ROW_KEYS] * 24, "row keys in order")
    keys = [(row["item_id"], row["seed"]) for row in rows]
    same(keys, PLANNED, "one row per (item, seed), sorted by item_id then seed")
    for position, row in enumerate(rows):
        source = ITEM_BY_ID[row["item_id"]]
        same([row["split"], row["family"], row["level"], row["answer_type"]],
             [source["split"], source["family"], source["level"], source["answer_type"]], "item fields")
        same(row["pass"], EXPECTED_PASS[IDS.index(row["item_id"])], "pass of %s" % (keys[position],))
        expect(isinstance(row["latency_s"], float) and row["latency_s"] >= 0.0, "latency_s")
    same(record["listing"], ["results.json", "verdicts.jsonl"], "files in the output folder")
    return "24 rows, 15 keys each, sorted"


def greedy_mode():
    record = scored("greedy")
    same(record["process"].returncode, 0, "exit code (stderr: %s)" % record["process"].stderr[-300:])
    same(sorted((row["item_id"], row["seed"]) for row in record["rows"]),
         sorted((row["item_id"], 42) for row in ITEMS), "one row per item at seed 42")
    bodies = record["server"].bodies()
    same(len(bodies), 8, "requests")
    for key, raws in bodies.items():
        same(len(raws), 1, "requests for %s" % (key,))
        body = json.loads(raws[0])
        same(body["seed"], 42, "seed")
        expect(isinstance(body["temperature"], float) and body["temperature"] == 0,
               "temperature 0 in the body, got %r" % (body["temperature"],))
    same([record["results"]["arguments"][key] for key in ("seeds", "temperature")],
         [[42], 0.0], "arguments")
    same(list(record["results"]["per_seed_pass_rate"]), ["42"], "per_seed_pass_rate keys")
    same(record["results"]["pass"], 1.0, "pass on the clean table")
    return "8 rows at temperature 0, seed 42 only"


def custom_parameters():
    record = scored("custom")
    same(record["process"].returncode, 0, "exit code (stderr: %s)" % record["process"].stderr[-300:])
    bodies = record["server"].bodies()
    same(sorted(bodies), sorted((row["item_id"], seed) for row in ITEMS for seed in (7, 9)), "(item, seed) keys")
    for key, raws in bodies.items():
        question = json.loads(raws[0])["messages"][0]["content"]
        same(json.loads(raws[0]), expected_body(question, key[1], temperature=0.3, top_p=0.8, top_k=5,
                                                max_tokens=77, effort="high"), "body of %s" % (key,))
    for request in record["server"].requests:
        same(request["path"], "/v1/chat/completions", "path: a trailing slash in --base-url adds none")
    arguments = record["results"]["arguments"]
    same([arguments[key] for key in ("seeds", "temperature", "top_p", "top_k", "max_tokens", "workers",
                                     "reasoning_effort", "baseline_verdicts", "allow_http_errors")],
         [[7, 9], 0.3, 0.8, 5, 77, 3, "high", None, False], "arguments")
    return "every sampling argument reaches the body"


def pass_counts_and_breakdowns():
    results = scored("main")["results"]
    for key, value in expected_rates(SEEDS).items():
        same(results[key], value, key)
    same((results["n_items"], results["n_rows"]), (8, 24), "counts")
    same(results["pass_by_family"], {"age_exact": 0.0, "business_days": 0.5, "epoch_conv": 0.5,
                                     "tz_convert": 0.0, "weekday_nth": 1.0}, "pass_by_family spelled out")
    same(results["pass_by_level"], {"challenging": 0.0, "moderate": 0.0, "simple": 1.0},
         "pass_by_level spelled out")
    same(results["per_seed_pass_rate"], {"42": 0.375, "137": 0.375, "2026": 0.375},
         "per_seed_pass_rate spelled out")
    return "pass 0.375, by family, by level and by seed"


def answer_only_in_thought_scores_zero():
    rows = rows_by_key("main")
    for seed in SEEDS:
        row = rows[(IDS[2], seed)]
        expect("ANSWER: %s" % ITEMS[2]["gold"] in row["reasoning"], "the reasoning holds the answer line")
        expect("ANSWER:" not in row["content"], "the content holds no answer line")
        same([row["pass"], row["http_error"], row["finish_reason"], row["attempts"]],
             [0, None, "stop", 1], "row at seed %d" % seed)
    return "a right answer in the thought channel alone scores 0"


def http_error_row_scores_zero_and_counted():
    for name in ("main", "allow"):
        record = scored(name)
        rows = rows_by_key(name)
        for seed in SEEDS:
            row = rows[(IDS[5], seed)]
            same([row["pass"], row["http_error"], row["attempts"], row["finish_reason"], row["content"],
                  row["reasoning"], row["completion_tokens"], row["prompt_tokens"]],
                 [0, "HTTP 500", 3, None, "", "", None, None], "row of the failing item at seed %d" % seed)
            expect(row["latency_s"] >= 2.9, "latency covers the two backoffs, got %r" % row["latency_s"])
        same(len(record["server"].bodies()[(IDS[5], SEEDS[0])]), 3, "requests for the failing item")
        same(record["results"]["http_errors"], 3, "http_errors")
    return "3 rows with HTTP 500 score 0 and are counted"


def retry_then_success():
    record = scored("main")
    rows = rows_by_key("main")
    for seed in SEEDS:
        row = rows[(IDS[4], seed)]
        same([row["pass"], row["attempts"], row["http_error"], row["finish_reason"]],
             [1, 3, None, "stop"], "row at seed %d" % seed)
        same([row["content"], row["reasoning"]],
             ["ANSWER: 135379", "Step 1: Solve it.\nStep 2: The answer is 135379."], "reply kept as served")
        same([row["completion_tokens"], row["prompt_tokens"]], [204, 104], "usage tokens")
        same(len(record["server"].bodies()[(IDS[4], seed)]), 3, "requests for the key")
    return "HTTP 500 twice, then the reply: attempts 3, pass 1"


def truncated_and_empty_rows():
    record = scored("main")
    rows = rows_by_key("main")
    for seed in SEEDS:
        same(rows[(IDS[3], seed)]["finish_reason"], "length", "finish_reason of the cut reply")
        same(rows[(IDS[3], seed)]["pass"], 0, "pass of the cut reply")
    same(record["results"]["truncated"], 3, "truncated")
    empty = sorted((row["item_id"], row["seed"]) for row in record["rows"]
                   if row["http_error"] is None and "ANSWER:" not in row["content"])
    same(empty, sorted((IDS[index], seed) for index in (2, 3, 7) for seed in SEEDS),
         "rows whose visible answer holds no ANSWER line")
    same(record["results"]["empty_answer_rows"], 9, "empty_answer_rows, HTTP error rows aside")
    return "truncated 3, empty_answer_rows 9"


def channel_marker_in_content():
    rows = rows_by_key("main")
    for seed in SEEDS:
        row = rows[(IDS[6], seed)]
        same(row["pass"], 1, "the part after the last marker is scored")
        same([row["reasoning"], row["content"]],
             ["ANSWER: Monday", "<|channel>thought\nANSWER: Monday\n<channel|>ANSWER: Tuesday"],
             "reply kept as served")
    return "an ANSWER line before the last marker is ignored"


def null_content_and_missing_usage():
    rows = rows_by_key("main")
    for seed in SEEDS:
        row = rows[(IDS[7], seed)]
        same([row["content"], row["pass"], row["completion_tokens"]], ["", 0, 207], "a null content")
        row = rows[(IDS[1], seed)]
        same([row["completion_tokens"], row["prompt_tokens"], row["pass"]], [None, None, 0], "no usage")
        row = rows[(IDS[0], seed)]
        same([row["completion_tokens"], row["prompt_tokens"]], [200, 100], "usage tokens")
    return "null content stored as an empty string, missing usage as null"


# ---------------------------------------------------------------------------
# Checks on results.json, the exit codes and the pairing
# ---------------------------------------------------------------------------

def score_line():
    for name in ("main", "allow"):
        record = scored(name)
        stdout = record["process"].stdout
        same(stdout.count("\n"), 1, "%s prints one line" % name)
        expect(stdout.startswith("SAMPLE_SCORE {"), "%s stdout does not start with SAMPLE_SCORE {" % name)
        line = json.loads(stdout[len("SAMPLE_SCORE "):])
        same(line, {key: record["results"][key] for key in SCORE_KEYS}, "%s line mirrors results.json" % name)
        same(stdout, "SAMPLE_SCORE " + json.dumps(line) + "\n", "%s line format" % name)
    return "one SAMPLE_SCORE line, equal to results.json"


def results_file_shape():
    results = scored("main")["results"]
    same(list(results), RESULT_KEYS, "results.json keys in order")
    same(results["arm"], "base", "arm")
    arguments = results["arguments"]
    for key in ARGUMENT_KEYS:
        expect(key in arguments, "arguments lacks %s" % key)
    same([arguments[key] for key in ("seeds", "temperature", "top_p", "top_k", "max_tokens", "workers",
                                     "reasoning_effort", "baseline_verdicts", "allow_http_errors")],
         [[42, 137, 2026], 0.7, 0.95, 20, 4096, 32, "medium", None, False], "default arguments")
    same([arguments["model"], arguments["arm"], arguments["out_dir"]],
         [MODEL, "base", scored("main")["out_dir"]], "model, arm and out_dir as given")
    same(list(scored("paired")["results"]), RESULT_KEYS + ["paired"], "paired comes last")
    return "14 keys, 15 with paired"


def pass_ci95_mixed():
    results = scored("main")["results"]
    low, high = results["pass_ci95"]
    expect(isinstance(low, float) and isinstance(high, float), "two numbers")
    expect(0.0 <= low <= results["pass"] <= high <= 1.0,
           "ordered around the pass rate: %r" % (results["pass_ci95"],))
    same(results["pass_ci95"],
         reference_ci95([(EXPECTED_PASS[index] * len(SEEDS), len(SEEDS)) for index in range(len(ITEMS))]),
         "the documented bootstrap")
    return "pass_ci95 %r" % (results["pass_ci95"],)


def exit_codes():
    same(scored("main")["process"].returncode, 1, "exit code with an HTTP error")
    same(scored("allow")["process"].returncode, 0, "exit code with --allow-http-errors")
    strict, allowed = scored("main")["results"], scored("allow")["results"]
    for key in RESULT_KEYS:
        if key not in ("arguments", "arm"):
            same(allowed[key], strict[key], "%s is the same in both runs" % key)
    same([allowed["arguments"]["allow_http_errors"], strict["arguments"]["allow_http_errors"]],
         [True, False], "the flag is recorded")
    return "1 with an HTTP error, 0 with --allow-http-errors, the same files either way"


def concurrency():
    parallel = scored("parallel")
    same(parallel["process"].returncode, 0, "exit code (stderr: %s)" % parallel["process"].stderr[-300:])
    same(parallel["server"].peak, 8, "requests in flight with --workers 8")
    expect(parallel["seconds"] < 8 * 0.5 - 0.5,
           "eight replies of 0.5 s took %r s: not in parallel" % parallel["seconds"])
    same(parallel["results"]["pass"], 1.0, "pass")
    serial = scored("serial")
    same(serial["process"].returncode, 0, "exit code (stderr: %s)" % serial["process"].stderr[-300:])
    same(serial["server"].peak, 1, "requests in flight with --workers 1")
    expect(serial["seconds"] >= 8 * 0.15 - 0.1,
           "eight replies of 0.15 s took %r s: not one at a time" % serial["seconds"])
    return "peak 8 in flight with --workers 8 (%.2f s), 1 with --workers 1 (%.2f s)" % (
        parallel["seconds"], serial["seconds"])


def paired_gained_lost():
    record = scored("paired")
    same(record["process"].returncode, 0, "exit code (stderr: %s)" % record["process"].stderr[-300:])
    paired = record["results"]["paired"]
    same(list(paired), PAIRED_KEYS, "paired keys in order")
    baseline = {(row["item_id"], row["seed"]): row["pass"] for row in read_verdicts(BASELINE_PATH)}
    rows = rows_by_key("paired")
    gained = sorted(key for key in rows if baseline[key] == 0 and rows[key]["pass"] == 1)
    lost = sorted(key for key in rows if baseline[key] == 1 and rows[key]["pass"] == 0)
    same((len(gained), len(lost)), (3, 1), "pairs the two files make on their own")
    same([paired["n_pairs"], paired["gained"], paired["lost"]], [24, 3, 1], "paired counts")
    same(paired["delta_mean"], (3 - 1) / 24, "delta_mean over pairs")
    expected_p = min(1.0, 2 * sum(math.comb(4, i) for i in range(2)) / 2 ** 4)
    same(expected_p, 0.625, "the two-sided exact binomial of 3 of 4")
    same(paired["mcnemar_exact_p"], expected_p, "mcnemar_exact_p")
    expect(paired["delta_ci95"][0] <= paired["delta_mean"] <= paired["delta_ci95"][1],
           "delta_ci95 %r around delta_mean %r" % (paired["delta_ci95"], paired["delta_mean"]))
    return "gained 3, lost 1, delta_mean %r, mcnemar_exact_p 0.625" % paired["delta_mean"]


def paired_baseline_mismatch_refused():
    for name, needle in (("mismatch_missing", "missing from the baseline"),
                         ("mismatch_extra", "not in this run"),
                         ("mismatch_seeds", "not in this run")):
        refused(name, needle)
    return "three mismatching baselines refused with exit 2, nothing written, no request sent"


def baseline_missing_file_refused():
    refused("baseline_missing", "cannot read")
    return "a missing baseline file is refused"


def refusals_write_nothing():
    for name in ("items_missing", "items_empty", "items_not_json", "items_no_question",
                 "items_bad_gold", "items_repeat"):
        refused(name)
    return "6 unreadable item files refused with exit 2, nothing written, no request sent"


def bad_arguments_refused():
    for name, _extra, needle in BAD_ARGUMENTS:
        refused(name, needle)
    return "%d bad arguments refused with exit 2, nothing written, no request sent" % len(BAD_ARGUMENTS)


def source_hashes():
    results = scored("main")["results"]
    same(results["verifier_sha256"], sha256_of(VERIFIER), "verifier_sha256")
    same(results["sample_and_score_sha256"], sha256_of(TOOL), "sample_and_score_sha256")
    return "both hashes match the files"


def inputs_and_lane_untouched():
    same(sha256_of(ITEMS_PATH), ITEMS_SHA, "the item file changed")
    same(sorted(os.listdir(HERE)), HERE_BEFORE, "the lane folder changed")
    same(sorted(os.listdir(WORK)), sorted(CREATED), "files outside the expected places")
    for name in SCENARIOS:
        listing = get(name)["listing"]
        if listing is not None:
            same(listing, ["results.json", "verdicts.jsonl"], "stray file in the output of %s" % name)
    return "item file, lane folder and work folder as they were"


# ---------------------------------------------------------------------------
# Checks of the tool's functions against one more stand-in
# ---------------------------------------------------------------------------

SPECIAL_QUESTIONS = {"q-sleep": "special-sleep", "q-drop": "special-drop", "q-html": "special-html",
                     "q-empty": "special-empty", "q-bad": "special-bad", "q-flaky": "special-flaky",
                     "q-alias": "special-alias"}
SPECIAL_TABLE = {
    "special-sleep": {"sleep": 1.0},
    "special-drop": {"drop": True},
    "special-html": {"raw": b"<html>gateway timeout</html>"},
    "special-empty": {"raw": {"object": "chat.completion", "choices": []}},
    "special-bad": {"status": 400},
    "special-flaky": dict(gold_reply(ITEMS[0]), fail_times=2),
    "special-alias": {"content": "ANSWER: 2013-04-30", "reasoning_content": "thought only here"},
}


def special_server():
    server = StandIn(SPECIAL_QUESTIONS, SPECIAL_TABLE)
    SERVERS.append(server)
    return server


def fetch_from(server, question, timeout_s=5.0):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": question}],
                       "seed": 1}).encode("utf-8")
    return sas.fetch(server.base_url + "/chat/completions", body, timeout_s, attempts=3, backoff_s=0.01)


def fetch_timeout():
    server = special_server()
    reply, attempts, error = fetch_from(server, "q-sleep", timeout_s=0.2)
    same([reply, attempts, error], [None, 3, "timeout"], "outcome")
    same(len(server.requests), 3, "requests")
    return "3 attempts, then a timeout row"


def fetch_dropped_connection():
    server = special_server()
    reply, attempts, error = fetch_from(server, "q-drop")
    same([reply, attempts], [None, 3], "outcome")
    expect("RemoteDisconnected" in error, "error text %r" % error)
    same(len(server.requests), 3, "requests")
    return "3 attempts, then %s" % error


def fetch_malformed_reply():
    server = special_server()
    same(fetch_from(server, "q-html"), (None, 3, "bad reply: not JSON"), "HTML with status 200")
    same(fetch_from(server, "q-empty"), (None, 3, "bad reply: no choices"), "no choices")
    return "a malformed reply is retried, then recorded"


def fetch_client_error_not_retried():
    server = special_server()
    same(fetch_from(server, "q-bad"), (None, 1, "HTTP 400"), "outcome")
    same(len(server.requests), 1, "requests")
    return "HTTP 400 is recorded at once, attempts 1"


def fetch_server_error_then_success():
    server = special_server()
    reply, attempts, error = fetch_from(server, "q-flaky")
    same([attempts, error], [3, None], "outcome")
    same([reply["content"], reply["finish_reason"]], ["ANSWER: 2013-04-30", "stop"], "reply")
    return "HTTP 500 twice, then the reply: attempts 3"


def fetch_reasoning_alias():
    server = special_server()
    reply, attempts, error = fetch_from(server, "q-alias")
    same([reply["reasoning"], reply["content"], error], ["thought only here", "ANSWER: 2013-04-30", None], "outcome")
    return "a reply with only reasoning_content fills reasoning"


def retriable_statuses():
    for code in (408, 429, 500, 502, 503, 599):
        expect(sas.is_retriable_status(code), "%d must be retried" % code)
    for code in (200, 400, 401, 403, 404, 409, 413, 422):
        expect(not sas.is_retriable_status(code), "%d must not be retried" % code)
    return "408, 429 and 5xx are retried, other statuses are not"


def completion_scoring_matrix():
    gold = ITEMS[0]
    same(sas.build_completion("thought", "ANSWER: 2013-04-30"),
         "<|channel>thought\nthought\n<channel|>ANSWER: 2013-04-30", "with a reasoning string")
    same(sas.build_completion("", "ANSWER: 2013-04-30"), "ANSWER: 2013-04-30", "without one")
    same(ce.verify(sas.build_completion("ANSWER: 2013-04-30", "no answer here"), gold), 0, "thought only")
    same(ce.verify(sas.build_completion("ANSWER: 2019-11-26", "ANSWER: 2013-04-30"), gold), 1, "content wins")
    same(ce.verify(sas.build_completion("ANSWER: 2013-04-30", "ANSWER: 2019-11-26"), gold), 0, "content scored")
    same(ce.verify(sas.build_completion("t", "<channel|>ANSWER: 2019-11-26\n<channel|>ANSWER: 2013-04-30"),
                   gold), 1, "after the last marker")
    same(ce.verify(sas.build_completion("t", "ANSWER: 2019-11-26\nANSWER: 2013-04-30"), gold), 1, "last line")
    return "7 scoring cases"


def two_sided_binomial():
    def reference(gained, lost):
        """The same test with math.comb only: twice the smaller tail of the fair binomial."""
        total = gained + lost
        if total == 0:
            return 1.0
        return min(1.0, 2 * sum(math.comb(total, i) for i in range(min(gained, lost) + 1)) / 2 ** total)

    same(sas.mcnemar_exact_p(3, 1), reference(3, 1), "3 of 4")
    same(sas.mcnemar_exact_p(3, 1), 0.625, "3 of 4 spelled out")
    same(sas.mcnemar_exact_p(0, 0), 1.0, "no differing pair")
    same(sas.mcnemar_exact_p(5, 5), 1.0, "capped at 1")
    same(sas.mcnemar_exact_p(0, 10), 2 / 1024, "0 of 10")
    same(sas.mcnemar_exact_p(9, 1), reference(9, 1), "9 of 10")
    same(sas.mcnemar_exact_p(1, 0), 1.0, "one differing pair")
    same(sas.mcnemar_exact_p(0, 2000), 0.0, "no overflow at 2000 pairs")
    return "matches math.comb, capped at 1, 1.0 when nothing differs"


def reference_ci95(groups):
    """The documented bootstrap, written out again: 1,000 draws, random.Random(42), linear percentiles."""
    rng = random.Random(42)
    values = []
    for _ in range(1000):
        picked = [groups[rng.randrange(len(groups))] for _ in groups]
        values.append(sum(p for p, _ in picked) / sum(n for _, n in picked))
    values.sort()

    def quantile(q):
        position = (len(values) - 1) * q
        lower = int(math.floor(position))
        upper = min(lower + 1, len(values) - 1)
        return values[lower] + (values[upper] - values[lower]) * (position - lower)

    return [quantile(0.025), quantile(0.975)]


def pass_ci95_function():
    same(sas.bootstrap_ci95([3, 3, 3], [3, 3, 3]), [1.0, 1.0], "every row passes")
    same(sas.bootstrap_ci95([0, 0, 0], [3, 3, 3]), [0.0, 0.0], "no row passes")
    same(sas.bootstrap_ci95([1], [2]), [0.5, 0.5], "one item")
    groups = [(2, 2), (0, 2), (2, 2), (0, 2), (1, 2), (1, 2), (0, 2), (2, 2)]
    same(sas.bootstrap_ci95([2, 0, 2, 0, 1, 1, 0, 2], [2] * 8), reference_ci95(groups), "the documented bootstrap")
    low, high = sas.bootstrap_ci95([2] * 10 + [0] * 10, [2] * 20)
    expect(0.0 < low < 0.5 < high < 1.0, "half the items pass: %r" % ([low, high],))
    uneven = [(1, 1), (0, 3), (2, 2), (1, 4)]
    same(sas.bootstrap_ci95([1, 0, 2, 1], [1, 3, 2, 4]), reference_ci95(uneven), "rows weighted per item")
    return "all pass [1.0, 1.0], none [0.0, 0.0], mixed inside (0, 1)"


def seed_parsing():
    same(sas.seed_list("42,137,2026"), [42, 137, 2026], "the default")
    same(sas.seed_list(" 7 "), [7], "one seed")
    for text in ("", "42,42", "4 2", "four", "1,,2"):
        try:
            sas.seed_list(text)
        except sas.argparse.ArgumentTypeError:
            continue
        raise AssertionError("seeds %r were accepted" % text)
    return "seeds parse or refuse"


# ---------------------------------------------------------------------------
# The scenarios and the entry point
# ---------------------------------------------------------------------------

ITEMS_PATH = None
BASELINE_PATH = None

# (scenario name, extra arguments, the text stderr must hold)
BAD_ARGUMENTS = [
    ("arg_temperature", ["--temperature", "-1"], "--temperature"),
    ("arg_top_p", ["--top-p", "0"], "--top-p"),
    ("arg_top_k", ["--top-k", "-5"], "--top-k"),
    ("arg_max_tokens", ["--max-tokens", "0"], "--max-tokens"),
    ("arg_workers", ["--workers", "0"], "--workers"),
    ("arg_seeds_repeat", ["--seeds", "42,42"], "--seeds"),
    ("arg_seeds_text", ["--seeds", "four"], "--seeds"),
    ("arg_seeds_blank", ["--seeds", ""], "--seeds"),
    ("arg_base_url", ["--base-url", "ftp://127.0.0.1:8000/v1"], "--base-url"),
    ("arg_arm_blank", ["--arm", ""], "--arm"),
    ("arg_timeout", ["--timeout", "0"], "--timeout"),
]


def baseline_rows(arm_rows):
    """Another arm's verdicts over the same pairs: it passes on ``BASELINE_ONE`` only."""
    rows = []
    for row in arm_rows:
        passed = 1 if (row["item_id"], row["seed"]) in BASELINE_ONE else 0
        rows.append(dict(row, **{"pass": passed}))
    return rows


def prepare():
    """Write the item files, then run every scenario once and keep what the tool did."""
    global ITEMS_PATH, BASELINE_PATH, ITEMS_SHA
    ITEMS_PATH = os.path.join(WORK, "items.jsonl")
    write_jsonl(ITEMS_PATH, ITEMS)
    ITEMS_SHA = sha256_of(ITEMS_PATH)
    broken = {
        "items_empty": "",
        "items_not_json": "{not json\n",
        "items_no_question": json.dumps({key: value for key, value in ITEMS[0].items()
                                         if key != "question"}) + "\n",
        "items_bad_gold": json.dumps(dict(ITEMS[0], gold="2013-5-1")) + "\n",
        "items_repeat": "".join(json.dumps(row) + "\n" for row in (ITEMS[0], ITEMS[1], ITEMS[0])),
    }
    for name, text in broken.items():
        with open(os.path.join(WORK, name + ".jsonl"), "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        CREATED.add(name + ".jsonl")

    scenario("main", full_table())
    scenario("allow", full_table(), extra=["--allow-http-errors"], arm="grpo_ep1")
    scenario("greedy", clean_table(), extra=["--temperature", "0", "--seeds", "42"])
    scenario("custom", clean_table(), slash=True,
             extra=["--seeds", "7,9", "--temperature", "0.3", "--top-p", "0.8", "--top-k", "5",
                    "--max-tokens", "77", "--workers", "3", "--reasoning-effort", "high"])
    scenario("parallel", {row["item_id"]: dict(gold_reply(row), sleep=0.5) for row in ITEMS},
             extra=["--seeds", "42", "--workers", "8"])
    scenario("serial", {row["item_id"]: dict(gold_reply(row), sleep=0.15) for row in ITEMS},
             extra=["--seeds", "42", "--workers", "1"])

    arm_rows = get("main")["rows"]
    BASELINE_PATH = os.path.join(WORK, "baseline.jsonl")
    write_jsonl(BASELINE_PATH, baseline_rows(arm_rows))
    missing_path = os.path.join(WORK, "baseline_missing_pair.jsonl")
    write_jsonl(missing_path, [row for row in baseline_rows(arm_rows)
                               if (row["item_id"], row["seed"]) != (IDS[2], 137)])
    extra_path = os.path.join(WORK, "baseline_extra_pair.jsonl")
    write_jsonl(extra_path, baseline_rows(arm_rows) + [dict(arm_rows[0], seed=999)])
    scenario("paired", full_table(), arm="grpo_ep1",
             extra=["--baseline-verdicts", BASELINE_PATH, "--allow-http-errors"])
    scenario("mismatch_missing", full_table(),
             extra=["--baseline-verdicts", missing_path, "--allow-http-errors"])
    scenario("mismatch_extra", full_table(),
             extra=["--baseline-verdicts", extra_path, "--allow-http-errors"])
    scenario("mismatch_seeds", full_table(),
             extra=["--baseline-verdicts", BASELINE_PATH, "--seeds", "42", "--allow-http-errors"])
    scenario("baseline_missing", full_table(),
             extra=["--baseline-verdicts", os.path.join(WORK, "no_such_baseline.jsonl"),
                    "--allow-http-errors"])
    for name in broken:
        scenario(name, clean_table(), items_path=os.path.join(WORK, name + ".jsonl"))
    scenario("items_missing", clean_table(), items_path=os.path.join(WORK, "items_missing.jsonl"))
    for name, extra, _needle in BAD_ARGUMENTS:
        scenario(name, clean_table(), extra=extra)


CHECKS = [
    ("request_body_exact", request_body_exact),
    ("seeds_and_arms", seeds_and_arms),
    ("rows_one_per_item_seed_sorted", rows_shape),
    ("greedy_mode", greedy_mode),
    ("custom_parameters_forwarded", custom_parameters),
    ("concurrency", concurrency),
    ("pass_counts_and_breakdowns", pass_counts_and_breakdowns),
    ("answer_only_in_thought_scores_zero", answer_only_in_thought_scores_zero),
    ("http_error_row_scores_zero_and_counted", http_error_row_scores_zero_and_counted),
    ("retry_then_success", retry_then_success),
    ("truncated_and_empty_rows", truncated_and_empty_rows),
    ("channel_marker_in_content", channel_marker_in_content),
    ("null_content_and_missing_usage", null_content_and_missing_usage),
    ("score_line", score_line),
    ("results_file_shape", results_file_shape),
    ("pass_ci95_mixed", pass_ci95_mixed),
    ("exit_codes", exit_codes),
    ("paired_gained_lost", paired_gained_lost),
    ("paired_baseline_mismatch_refused", paired_baseline_mismatch_refused),
    ("baseline_missing_file_refused", baseline_missing_file_refused),
    ("refusals_write_nothing", refusals_write_nothing),
    ("bad_arguments_refused", bad_arguments_refused),
    ("source_hashes", source_hashes),
    ("fetch_timeout", fetch_timeout),
    ("fetch_dropped_connection", fetch_dropped_connection),
    ("fetch_malformed_reply", fetch_malformed_reply),
    ("fetch_client_error_not_retried", fetch_client_error_not_retried),
    ("fetch_server_error_then_success", fetch_server_error_then_success),
    ("fetch_reasoning_alias", fetch_reasoning_alias),
    ("retriable_statuses", retriable_statuses),
    ("completion_scoring_matrix", completion_scoring_matrix),
    ("two_sided_binomial", two_sided_binomial),
    ("pass_ci95_function", pass_ci95_function),
    ("seed_parsing", seed_parsing),
    ("inputs_and_lane_untouched", inputs_and_lane_untouched),
]


def main():
    global WORK, SETUP_ERROR
    HERE_BEFORE[:] = sorted(os.listdir(HERE))
    # The work folder goes to the system temp directory, never next to the code: the lane folder may be read-only,
    # and a run from inside it must not write into it (this suite's own guard checks exactly that).
    WORK = tempfile.mkdtemp(prefix="sample_and_score_test_")
    try:
        try:
            prepare()
        except Exception as exc:  # noqa: BLE001
            SETUP_ERROR = "%s: %s" % (type(exc).__name__, exc)
        for name, function in CHECKS:
            check(name, function)
    finally:
        for server in SERVERS:
            server.close()
        shutil.rmtree(WORK, ignore_errors=True)
    print("SUMMARY failures=%d" % len(FAILED))
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
