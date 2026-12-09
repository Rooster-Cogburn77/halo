"""ft-meta lane: a live check of how vLLM 0.32.0 takes a LoRA adapter — on a WARM server.

IN-CONTAINER (the serve image), run by jobs/eval_seed2026.sh after its eval arms, against the server it started with
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True — that variable alone makes the server expose POST /v1/load_lora_adapter
(vllm/entrypoints/serve/lora/api_router.py:30 in 0.32.0). Informational: a failed step is a result, never an error.

    python3 lora_serve_probe.py --base-url http://127.0.0.1:8000 --adapter-dir <a local adapter directory>
        --reference <the served LoRA name> --name <the name a judge would give the adapter>
        --hub-id <a repo id that is not a local path> --missing-path <an absolute path that does not exist> --out <json>

What it asks, in order:
  1. GET /v1/models — what the server serves now.
  2. A greedy chat completion on the reference LoRA name (one fixed short prompt).
  3. POST /v1/load_lora_adapter with the LOCAL directory, under the judge-style name.
  4. The same completion on that name: identical text means the same adapter answered.
  5. POST /v1/load_lora_adapter with a repo id. vLLM resolves a LoRA path that is neither absolute nor an existing local
     path as a Hugging Face repo id (vllm/lora/utils.py:357-380: snapshot_download; on a Hub error it logs "Error
     downloading the HuggingFace model" and returns the path as it was). The server's own log carries the Hub's line;
     the wrapper prints it. An absolute path is never sent to the Hub.
  6. POST /v1/load_lora_adapter with an absolute path that does not exist.
  7. GET /v1/models again.
Exit 0 always.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

PROMPT = "List the first and last name of every customer who lives in California. Return SQL only."
# A reasoning model spends its first tokens in the reasoning channel: at the first run's 256-token cap both answers came
# back empty (content and reasoning both null), so "the same text" meant nothing. 2048 leaves room to finish; the finish
# reason is recorded beside every answer, and an empty answer never counts as a match.
MAX_TOKENS = 2048


def text_of(response: dict) -> str:
    """One comparable string for a chat completion: the reasoning channel and the answer, in that order."""
    message = ((response.get("choices") or [{}])[0].get("message")) or {}
    return json.dumps({"reasoning_content": message.get("reasoning_content"), "content": message.get("content")}, sort_keys=True, ensure_ascii=False)


def answer_of(response: dict) -> dict:
    """What a completion actually returned: both channels, the finish reason and the tokens spent."""
    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    usage = response.get("usage") or {}
    content, reasoning = message.get("content"), message.get("reasoning_content")
    return {
        "content": content,
        "reasoning_content": reasoning,
        "finish_reason": choice.get("finish_reason"),
        "completion_tokens": usage.get("completion_tokens"),
        "empty": not content and not reasoning,
    }


def chat(base_url: str, model: str) -> dict:
    """One greedy completion on PROMPT: the recorded HTTP call plus the parsed answer (None when it did not return 200)."""
    result = call(base_url, "POST", "/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": PROMPT}], "max_tokens": MAX_TOKENS, "temperature": 0})
    answer = answer_of(json.loads(result["text"])) if result["record"]["status"] == 200 else None
    if answer is not None:
        result["record"].update(finish_reason=answer["finish_reason"], completion_tokens=answer["completion_tokens"])
    return {"call": result, "answer": answer}


def error_of(body: str):
    """(type, message) from an OpenAI-style error body; (None, the body) when it is not one."""
    try:
        err = json.loads(body).get("error")
    except ValueError:
        return None, body[:300]
    if isinstance(err, dict):
        return err.get("type") or err.get("code"), str(err.get("message"))[:300]
    return None, str(err)[:300]


def call(base_url: str, method: str, path: str, body: dict | None = None, timeout: float = 600.0) -> dict:
    """One HTTP call, recorded: status, seconds, and the body's error (type, message) when it is not a 2xx."""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(base_url.rstrip("/") + path, data=data, method=method, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status, text = resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        status, text = exc.code, exc.read().decode("utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001 — a connection that dies is a result too
        status, text = None, f"{type(exc).__name__}: {exc}"[:300]
    record = {"method": method, "path": path, "status": status, "seconds": round(time.time() - t0, 2)}
    if status is None or status >= 300:
        record["error_type"], record["error_message"] = error_of(text)
    return {"record": record, "text": text if status is not None and status < 300 else ""}


def probe(base_url: str, adapter_dir: str, reference: str, name: str, hub_id: str, missing_path: str) -> dict:
    """The whole check as one record. `do` is the HTTP call (injected: the tests pass a recorder)."""
    out: dict = {"base_url": base_url, "adapter_dir": adapter_dir, "reference": reference, "name": name, "hub_id": hub_id, "missing_path": missing_path, "steps": []}

    def step(label: str, result: dict, **extra) -> dict:
        out["steps"].append({"step": label, **result["record"], **extra})
        return result

    models = step("models_before", call(base_url, "GET", "/v1/models"))
    out["models_before"] = sorted(m.get("id") for m in (json.loads(models["text"] or "{}").get("data") or []))
    ref = chat(base_url, reference)
    step("chat_on_reference", ref["call"])
    reference_answer = ref["answer"]
    out["reference_answer"] = reference_answer
    out["reference_text"] = text_of(json.loads(ref["call"]["text"])) if reference_answer is not None else None
    local = step("load_local_dir", call(base_url, "POST", "/v1/load_lora_adapter", {"lora_name": name, "lora_path": adapter_dir}))
    out["local_dir_loaded"] = local["record"]["status"] == 200
    out["same_text_as_reference"] = None
    out["judge_name_answer"] = None
    out["judge_name_text"] = None
    if out["local_dir_loaded"]:
        same = chat(base_url, name)
        step("chat_on_judge_name", same["call"])
        out["judge_name_answer"] = same["answer"]
        out["judge_name_text"] = text_of(json.loads(same["call"]["text"])) if same["answer"] is not None else None
        usable = reference_answer is not None and same["answer"] is not None and not reference_answer["empty"] and not same["answer"]["empty"]
        out["same_text_as_reference"] = (out["judge_name_text"] == out["reference_text"]) if usable else None  # an empty answer proves nothing
        out["comparison_usable"] = usable
    hub = step("load_hub_id", call(base_url, "POST", "/v1/load_lora_adapter", {"lora_name": name + "_hub", "lora_path": hub_id}))
    out["hub_id"] = {"status": hub["record"]["status"], "error_type": hub["record"].get("error_type"), "error_message": hub["record"].get("error_message")}
    miss = step("load_missing_abs_path", call(base_url, "POST", "/v1/load_lora_adapter", {"lora_name": name + "_missing", "lora_path": missing_path}))
    out["missing_abs_path"] = {"status": miss["record"]["status"], "error_type": miss["record"].get("error_type"), "error_message": miss["record"].get("error_message")}
    after = step("models_after", call(base_url, "GET", "/v1/models"))
    out["models_after"] = sorted(m.get("id") for m in (json.loads(after["text"] or "{}").get("data") or []))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--adapter-dir", required=True, help="a LOCAL adapter directory")
    ap.add_argument("--reference", required=True, help="the served LoRA name the adapter is already mounted under")
    ap.add_argument("--name", required=True, help="the name a judge would give the adapter")
    ap.add_argument("--hub-id", required=True, help="a repo id that is not a local path")
    ap.add_argument("--missing-path", required=True, help="an absolute path that does not exist")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    try:
        report = probe(args.base_url, args.adapter_dir, args.reference, args.name, args.hub_id, args.missing_path)
    except Exception as exc:  # noqa: BLE001 — informational only
        report = {"failed": f"{type(exc).__name__}: {exc}"[:300]}
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(report, sort_keys=True, indent=1) + "\n")
    summary = {k: report.get(k) for k in ("local_dir_loaded", "same_text_as_reference", "comparison_usable", "hub_id", "missing_abs_path", "models_before", "models_after", "failed")}
    print("LORA_SERVE_PROBE " + json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
