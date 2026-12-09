"""Unit tests for lora_serve_probe.py (the live check of how vLLM 0.32.0 takes a LoRA adapter). Stdlib only, no network
beyond a fake server on 127.0.0.1. Standalone (lane convention):

    py ft_meta/pipeline/test_lora_serve_probe.py
Exit 0 = all pass, 1 = any failure. Deterministic output.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from lora_serve_probe import MAX_TOKENS, PROMPT, call, error_of, main, probe, text_of

FAILURES: list[str] = []


def report(name: str, ok: bool, detail: str = "") -> None:
    print(f"test {name} {'PASS' if ok else 'FAIL'} {detail}".rstrip())
    if not ok:
        FAILURES.append(name)


class Fake(BaseHTTPRequestHandler):
    """A tiny stand-in for the vLLM server: /v1/models, /v1/chat/completions, /v1/load_lora_adapter."""

    adapter_dir = ""
    calls: list[tuple] = []
    models = ["base", "grpo_ep2"]
    empty = False

    def log_message(self, *_args):  # quiet
        pass

    def _send(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):  # noqa: N802
        self.calls.append(("GET", self.path, None))
        if self.path == "/v1/models":
            self._send(200, {"data": [{"id": m} for m in self.models]})
        else:
            self._send(404, {"error": {"message": "not found", "type": "NotFoundError", "code": 404}})

    def do_POST(self):  # noqa: N802
        body = self._body()
        self.calls.append(("POST", self.path, body))
        if self.path == "/v1/load_lora_adapter":
            path = body["lora_path"]
            if path == type(self).adapter_dir:  # the one directory the stand-in "has"
                self.models.append(body["lora_name"])
                self._send(200, {})
            else:
                self._send(400, {"error": {"message": f"LoRA adapter '{body['lora_name']}' with path '{path}' cannot be found", "type": "LoRAAdapterNotFoundError", "code": 400}})
        elif self.path == "/v1/chat/completions":
            name = body["model"]
            if name not in self.models:
                self._send(404, {"error": {"message": f"The model `{name}` does not exist.", "type": "NotFoundError", "code": 404}})
            elif type(self).empty:  # a cap too small for a reasoning model: both channels come back null
                self._send(200, {"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": None, "reasoning_content": None}}], "usage": {"completion_tokens": 256}})
            else:
                answer = "SELECT first_name, last_name FROM customer WHERE state = 'CA';" if name != "base" else "SELECT * FROM customer;"
                self._send(200, {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "reasoning_content": "to=self: simple filter", "content": answer}}], "usage": {"completion_tokens": 150}})
        else:
            self._send(404, {"error": {"message": "not found", "type": "NotFoundError", "code": 404}})


def with_server(handler, fn):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        return fn(f"http://127.0.0.1:{srv.server_address[1]}")
    finally:
        srv.shutdown()
        srv.server_close()


def test_pure() -> None:
    r = {"choices": [{"message": {"role": "assistant", "reasoning_content": "think", "content": "SELECT 1;"}}]}
    other = {"choices": [{"message": {"role": "assistant", "reasoning_content": "think", "content": "SELECT 2;"}}]}
    report("text_of_reads_reasoning_then_answer", text_of(r) == text_of(r) and text_of(r) != text_of(other) and "SELECT 1" in text_of(r))
    report("text_of_survives_an_empty_message", "null" in text_of({"choices": [{"message": {}}]}) and text_of({"choices": []}) == text_of({"choices": [{}]}))
    report("error_of_openai_style", error_of('{"error": {"message": "no", "type": "T", "code": 400}}') == ("T", "no"))
    report("error_of_plain_text", error_of("<html>oops</html>") == (None, "<html>oops</html>"))


def test_probe_end_to_end(base_url: str) -> None:
    Fake.adapter_dir, Fake.models, Fake.calls = "/tmp/runs/stage3/checkpoint-154", ["base", "grpo_ep2"], []
    out = probe(base_url, "/tmp/runs/stage3/checkpoint-154", "grpo_ep2", "ft_meta", "RoosterCogburn77/ft-meta-adapter-probe-does-not-exist", "/tmp/does-not-exist/adapter")
    s = {x["step"]: x for x in out["steps"]}
    report("models_before_lists_the_served", out["models_before"] == ["base", "grpo_ep2"])
    report("local_dir_loads_under_the_judge_name", out["local_dir_loaded"] is True and s["load_local_dir"]["status"] == 200)
    report("judge_name_answers_the_same_text", out["same_text_as_reference"] is True and "SELECT first_name" in out["judge_name_text"])
    report("hub_id_refused_and_recorded", out["hub_id"]["status"] == 400 and out["hub_id"]["error_type"] == "LoRAAdapterNotFoundError" and "does-not-exist" in out["hub_id"]["error_message"])
    report("missing_abs_path_refused_and_recorded", out["missing_abs_path"]["status"] == 400 and "/tmp/does-not-exist/adapter" in out["missing_abs_path"]["error_message"])
    report("models_after_shows_the_loaded_name", out["models_after"] == ["base", "ft_meta", "grpo_ep2"])
    loads = [c[2] for c in Fake.calls if c[1] == "/v1/load_lora_adapter"]
    report("three_load_calls_with_the_right_fields", [(x["lora_name"], x["lora_path"]) for x in loads] == [("ft_meta", "/tmp/runs/stage3/checkpoint-154"), ("ft_meta_hub", "RoosterCogburn77/ft-meta-adapter-probe-does-not-exist"), ("ft_meta_missing", "/tmp/does-not-exist/adapter")])
    chats = [c[2] for c in Fake.calls if c[1] == "/v1/chat/completions"]
    report("two_greedy_chats_on_one_prompt", [c["model"] for c in chats] == ["grpo_ep2", "ft_meta"] and all(c["temperature"] == 0 and c["messages"][0]["content"] == PROMPT for c in chats))
    report("the_cap_leaves_room_to_finish_and_the_finish_reason_is_recorded", MAX_TOKENS == 2048 and all(c["max_tokens"] == 2048 for c in chats) and s["chat_on_judge_name"]["finish_reason"] == "stop" and s["chat_on_judge_name"]["completion_tokens"] == 150 and out["comparison_usable"] is True)
    report("every_step_records_status_and_seconds", all({"status", "seconds", "method", "path"} <= set(x) for x in out["steps"]) and [x["step"] for x in out["steps"]] == ["models_before", "chat_on_reference", "load_local_dir", "chat_on_judge_name", "load_hub_id", "load_missing_abs_path", "models_after"])


def test_vacuous_comparison(base_url: str) -> None:
    """The first live run's lesson: both answers empty at a 256-token cap — that must never read as 'the same text'."""
    Fake.adapter_dir, Fake.models, Fake.calls, Fake.empty = "/tmp/runs/stage3/checkpoint-154", ["base", "grpo_ep2"], [], True
    out = probe(base_url, "/tmp/runs/stage3/checkpoint-154", "grpo_ep2", "ft_meta", "RoosterCogburn77/ft-meta-adapter-probe-does-not-exist", "/tmp/does-not-exist/adapter")
    report(
        "an_empty_answer_is_never_a_match",
        out["local_dir_loaded"] is True and out["same_text_as_reference"] is None and out["comparison_usable"] is False
        and out["reference_answer"]["empty"] and out["judge_name_answer"]["empty"] and out["judge_name_answer"]["finish_reason"] == "length",
        f"({out['same_text_as_reference']} / {out['comparison_usable']})",
    )
    Fake.empty = False


def test_main_writes_the_report(base_url: str, tmp: Path) -> None:
    Fake.adapter_dir, Fake.models, Fake.calls = "/tmp/runs/stage3/checkpoint-154", ["base", "grpo_ep2"], []
    out = tmp / "probe.json"
    rc = main(["--base-url", base_url, "--adapter-dir", "/tmp/runs/stage3/checkpoint-154", "--reference", "grpo_ep2", "--name", "ft_meta", "--hub-id", "ns/nope", "--missing-path", "/tmp/does-not-exist/adapter", "--out", str(out)])
    got = json.loads(out.read_text(encoding="utf-8"))
    report("main_exits_0_and_writes_json", rc == 0 and got["local_dir_loaded"] is True and got["same_text_as_reference"] is True)
    report("main_survives_a_dead_server", main(["--base-url", "http://127.0.0.1:9", "--adapter-dir", "/x/adapter", "--reference", "r", "--name", "n", "--hub-id", "ns/nope", "--missing-path", "/tmp/does-not-exist/adapter", "--out", str(tmp / "dead.json")]) == 0 and "status" in json.loads((tmp / "dead.json").read_text(encoding="utf-8"))["steps"][0])


def test_call_records_an_http_error(base_url: str) -> None:
    r = call(base_url, "GET", "/nope")
    report("call_records_status_and_error", r["record"]["status"] == 404 and r["record"]["error_type"] == "NotFoundError" and r["text"] == "")
    r = call(base_url, "GET", "/v1/models")
    report("call_keeps_a_2xx_body", r["record"]["status"] == 200 and json.loads(r["text"])["data"][0]["id"] == "base")


def main_tests() -> int:
    test_pure()
    preferred = Path(tempfile.gettempdir()) / "opencode"

    def all_tests(base_url: str) -> None:
        test_probe_end_to_end(base_url)
        test_vacuous_comparison(base_url)
        test_call_records_an_http_error(base_url)
        test_main_writes_the_report(base_url, Path(tempfile.mkdtemp(prefix="ft_meta_lora_probe_", dir=preferred if preferred.is_dir() else None)))

    with_server(Fake, all_tests)
    print(f"SUMMARY failures={len(FAILURES)}" + (f" tests={FAILURES}" if FAILURES else ""))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main_tests())
