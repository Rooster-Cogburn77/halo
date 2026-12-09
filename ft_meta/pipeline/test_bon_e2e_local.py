"""End-to-end test of the Base-Arm BoN sampler on this machine at `$0` — no GPU, no network.

A fake OpenAI-compatible server stands in for vLLM: for even seeds it returns the item's OWN gold SQL
(scoring PASS), for odd seeds a wrong query (FAIL), so every complete group is mixed 4/4. Everything
else is real: the staged prompt set and its sha256-verified databases, the locked verifier, the
mixed-group filter, and the money guards —

  (a) a normal run writes mixed groups in the kit's row contract + a 48-line checkpoint
  (b) a rerun on the same checkpoint makes ZERO server calls and reproduces the dataset
  (c) a partial run resumed with more items makes only the missing calls
  (d) a wall budget of ~0 starts nothing: zero calls, zero groups, nothing checkpointed
  (e) a tampered database is refused BEFORE any call (rc 3)

    py ft_meta/pipeline/test_bon_e2e_local.py --prompts <staging dir from select_bon_prompts.py>
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bon_sample  # noqa: E402

REASONING = "Plan: read the schema, then answer against the tables the question names. " * 6


class Fake(BaseHTTPRequestHandler):
    items: dict[str, dict] = {}
    calls: list[dict] = []
    logprobs_declined = False

    def log_message(self, *a):  # quiet
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][0]["content"]
        seed = int(body["seed"])
        Fake.calls.append({"prompt_chars": len(prompt), "seed": seed, "logprobs": bool(body.get("logprobs")), "max_tokens": body.get("max_tokens")})
        if body.get("logprobs") and Fake.logprobs_declined:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error": "logprobs not supported"}')
            return
        item = Fake.items[prompt]
        if seed % 2 == 0:
            content, reasoning = f"```sql\n{item['gold_sql']}\n```", REASONING
        else:
            content, reasoning = "```sql\nSELECT 1;\n```", REASONING
        message = {"role": "assistant", "content": content, "reasoning": reasoning}
        resp = {
            "choices": [{"message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 150, "total_tokens": 1050},
        }
        if body.get("logprobs"):
            resp["choices"][0]["logprobs"] = {"content": [{"token": "a", "logprob": -0.2}, {"token": "b", "logprob": -0.4}]}
        payload = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"test {name} {'PASS' if ok else 'FAIL'} {detail}".rstrip())
    if not ok:
        FAILURES.append(name)


def run(argv: list[str]) -> int:
    from contextlib import redirect_stderr, redirect_stdout
    import io

    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = bon_sample.main(argv)
    return rc, out.getvalue() + err.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, required=True)
    args = ap.parse_args()
    # The items file is the one bon.sh verifies: the MANIFEST's .jsonl entry — so a set may name it anything
    # (set 1: items_bon_base.jsonl, set 2: items_bon_base2.jsonl); a hard-coded name made set 2 invisible here.
    items_name = next(k for k in json.loads((args.prompts / "MANIFEST.json").read_text(encoding="utf-8"))["files"] if k.endswith(".jsonl"))
    items_file = args.prompts / items_name
    dbs = args.prompts / "dbs"
    rows = [json.loads(l) for l in items_file.open(encoding="utf-8") if l.strip()]
    Fake.items = {r["prompt"]: r for r in rows}

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}/v1"
    print(f"fake vLLM on {url} | {len(rows)} real items, real databases")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        base = ["--base-url", url, "--arm", "base", "--items", str(items_file), "--items-dbs", str(dbs), "--workers", "8", "--logprobs", "--request-timeout", "60"]

        # (c-first) partial run: 2 items = 16 calls
        ck = tmp / "ck" / "completions.jsonl"
        Fake.calls = []
        rc, log = run(base + ["--limit", "2", "--checkpoint", str(ck), "--out", str(tmp / "p.jsonl"), "--report", str(tmp / "p.json")])
        check("partial_run_rc0", rc == 0, f"(rc={rc})")
        check("partial_16_calls", len(Fake.calls) == 16, f"(calls={len(Fake.calls)})")
        check("logprobs_was_requested", all(c["logprobs"] for c in Fake.calls))
        check("max_tokens_is_8192_default", all(c["max_tokens"] == 8192 for c in Fake.calls))

        # (a) resumed with 6 items: only the 32 missing calls
        Fake.calls = []
        rc, log = run(base + ["--limit", "6", "--checkpoint", str(ck), "--out", str(tmp / "a.jsonl"), "--report", str(tmp / "a.json")])
        check("resumed_run_rc0", rc == 0, f"(rc={rc})")
        check("resume_makes_only_missing_calls", len(Fake.calls) == 32, f"(calls={len(Fake.calls)}")
        check("resume_reports_checkpoint", "samples already finished (checkpoint): 16 | to sample: 32" in log, log.split("\n")[2] if len(log.split("\n")) > 2 else "")
        rep = json.loads((tmp / "a.json").read_text(encoding="utf-8"))
        check("six_mixed_groups", rep["n_mixed_groups"] == 6 and rep["yield_pct"] == 100.0, f"(report={rep['n_mixed_groups']})")
        check("passes_histogram_4_of_8", rep["passes_histogram"] == {"4": 6}, f"(hist={rep['passes_histogram']})")
        check("checkpoint_has_48_lines", sum(1 for l in ck.read_text(encoding='utf-8').splitlines() if l.strip()) == 48)
        check("mean_nll_parsed", rep["kept_samples_mean_nll"] == {"n": 48, "mean": 0.3, "requested": True, "declined": 0}, f"({rep['kept_samples_mean_nll']})")
        data = [json.loads(l) for l in (tmp / "a.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        check("dataset_rows_are_kit_contract", all(r["prompt"][0]["role"] == "user" and len(r["completions"]) == 8 and r["completions"][0][0]["role"] == "assistant" and "reasoning_content" in r["completions"][0][0] for r in data))
        check("dataset_rewards_strict_binary", all(set(r["rewards"]) <= {0.0, 1.0} and sum(r["rewards"]) == 4.0 for r in data))
        check("no_http_errors_or_truncations", rep["invalid_samples_by_reason"] == {}, f"({rep['invalid_samples_by_reason']})")
        prov = [json.loads(l) for l in (tmp / "a.provenance.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        check("provenance_sidecar_aligned", [p["item_id"] for p in prov] == [r["item_id"] for r in data] and all(len(p["samples"]) == 8 for p in prov))

        # (b) rerun on the complete checkpoint: ZERO calls, same dataset
        Fake.calls = []
        rc, log = run(base + ["--limit", "6", "--checkpoint", str(ck), "--out", str(tmp / "b.jsonl"), "--report", str(tmp / "b.json")])
        check("full_resume_zero_calls", rc == 0 and len(Fake.calls) == 0, f"(rc={rc} calls={len(Fake.calls)})")
        check("full_resume_same_dataset", (tmp / "b.jsonl").read_bytes() == (tmp / "a.jsonl").read_bytes())

        # (d) a wall budget of ~0 starts nothing
        Fake.calls = []
        ck0 = tmp / "ck0" / "completions.jsonl"
        rc, log = run(base + ["--limit", "6", "--checkpoint", str(ck0), "--wall-budget-secs", "1e-9", "--out", str(tmp / "d.jsonl"), "--report", str(tmp / "d.json")])
        rep = json.loads((tmp / "d.json").read_text(encoding="utf-8"))
        check("budget_zero_calls", rc == 0 and len(Fake.calls) == 0, f"(rc={rc} calls={len(Fake.calls)})")
        check("budget_zero_groups", rep["n_mixed_groups"] == 0 and rep["invalid_samples_by_reason"] == {"budget-exhausted": 48}, f"({rep['invalid_samples_by_reason']})")
        check("budget_writes_nothing_to_checkpoint", not ck0.exists() or ck0.read_text(encoding="utf-8") == "")

        # (e) a tampered database is refused before any call. The sampler verifies the databases of the
        # items it will use, so tamper the FIRST selected item's own database (the sampler sorts by item_id).
        bad = tmp / "tampered"
        shutil.copytree(args.prompts, bad)
        first_db = sorted(rows, key=lambda r: r["item_id"])[0]["db_file"]
        victim = bad / "dbs" / Path(first_db).name
        with victim.open("ab") as fh:
            fh.write(b"\x00")
        Fake.calls = []
        rc, log = run(["--base-url", url, "--arm", "base", "--items", str(bad / items_name), "--items-dbs", str(bad / "dbs"), "--limit", "2", "--out", str(tmp / "e.jsonl"), "--report", str(tmp / "e.json")])
        check("tampered_db_refused_rc3", rc == 3 and len(Fake.calls) == 0, f"(rc={rc} calls={len(Fake.calls)})")
        check("tampered_db_named", "DB VERIFICATION FAILED" in log and victim.name in log)

        # (f) the server declining logprobs: the sampler (still asking for them) falls back and keeps every sample
        Fake.logprobs_declined = True
        Fake.calls = []
        rc, log = run(base + ["--limit", "2", "--out", str(tmp / "f.jsonl"), "--report", str(tmp / "f.json")])
        rep = json.loads((tmp / "f.json").read_text(encoding="utf-8"))
        nll = rep["kept_samples_mean_nll"]
        # several requests can be in flight when the first refusal turns the flag off: at least one decline, at most the run's calls
        check("logprobs_declined_falls_back", rc == 0 and rep["n_mixed_groups"] == 2 and nll["requested"] is True and 1 <= nll["declined"] <= 16 and nll["n"] == 0, f"(rc={rc} groups={rep['n_mixed_groups']} nll={nll})")

    srv.shutdown()
    total = len(FAILURES)
    print(f"SUMMARY failures={total}" + (f" tests={FAILURES}" if FAILURES else ""))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
