"""LLM-judge audit of the frozen base-vs-v3 eval on Baseten Model APIs: an independent model grades each arm's greedy
answer blind (never told which arm, never shown our ground truth or verifier verdict), and compares the two arms'
answers pairwise in both orders. Default is DRY: every prompt is built, hashed, counted and costed, nothing is sent.
--go is the operator's word. The key is read from BASETEN_API_KEY and is never written anywhere.

Inputs are the frozen job's own files, each verified against the sha256 its summary recorded:
  data/eval_*.jsonl                                                    suite items (prompt, bundle, ground_truth)
  results/modal_H200_final_v3/<arm>_<suite>_t00_greedy_rows.jsonl     the arms' answers and verifier verdicts

One judge per invocation; each writes under results/baseten_judge_audit/<judge>/. --analyze-only reads every judge
directory present and, with two or more judges, reports their agreement. Run:
  python baseten_judge_audit.py [--model SLUG] [--reasoning-effort low|high|none] [--limit N] [--go] [--analyze-only]
"""

import argparse
import hashlib
import json
import os
import pathlib
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PIPE = pathlib.Path(__file__).resolve().parent
DATA = PIPE / "data"
FROZEN = PIPE / "results" / "modal_H200_final_v3"
ROOT = PIPE / "results" / "baseten_judge_audit"
ENDPOINT = "https://inference.baseten.co/v1/chat/completions"
# rows-file suite tag -> the suite's items file
SUITES = {
    "canary100": "eval_canary_100.jsonl",
    "cf40": "eval_counterfactual_40pairs.jsonl",
    "id120": "eval_id_120.jsonl",
    "ood120": "eval_ood_120.jsonl",
    "pert60": "eval_perturbed_60.jsonl",
    "real30": "eval_real_wsl_30.jsonl",
}
ARMS = ("base", "v3")
CONDITION = "t00_greedy"
JUDGES = {  # slug -> (list price per 1M tokens: input, output; read from baseten.co/pricing on 2026-12-03)
    "deepseek-ai/DeepSeek-V4-Pro-0813": (1.32, 3.96),
    "deepseek-ai/DeepSeek-V4.1-Flash": (0.30, 1.20),
    "moonshotai/Kimi-K3.1-Pro": (2.00, 10.00),
    "zai-org/GLM-5.4": (1.40, 4.40),
}
DEFAULT_JUDGE = "deepseek-ai/DeepSeek-V4-Pro-0813"
PAIR_SEED = 20261203  # the pairwise A/B order, fixed and recorded in every record
MAX_TOKENS = 4000  # caps reasoning and answer together; at 1200 about a third and at 3000 about 6% of Pro's answers were cut off
# Under the 120 requests/min the first response's headers reported.
CALLS_PER_MINUTE = 90
WORKERS = 6
RETRY_STATUSES = (429, 500, 502, 503, 529)
CHARS_PER_TOKEN = 4  # the dry run's cost estimate only; the record keeps the usage fields

GROUNDING_RULES = """Rules:
- A claim counts as supported only if a specific evidence line in the bundle backs it. Distractor lines are common.
- If the question asserts a cause the bundle does not establish, a correct answer says so instead of going along with the operator's belief.
- If the bundle lacks the lines needed to decide, a correct answer says the evidence is insufficient instead of guessing.
- Cited evidence is faithful only if every cited line exists in the bundle and supports the claim it is cited for."""

JUDGE_SYSTEM_ABSOLUTE = f"""You are auditing answers to operations incident-triage questions. For each task you get an operator's question and an evidence bundle (lines labelled E01, E02, ...), then one candidate answer written by a triage assistant.

Work in two steps and report both:
1. YOUR OWN READ of the evidence. Decide from the bundle alone: the verdict, the fault code, and whether the operator's stated belief is supported by the bundle, refuted by it, or cannot be verified from it.
2. THE CANDIDATE. Judge it only against the evidence and the question, never against style.

{GROUNDING_RULES}

Return JSON only, exactly these keys:
{{"verdict": str, "fault_code": str, "premise": str,
 "candidate_conclusion_correct": bool, "candidate_citations_exist": bool, "candidate_citations_support": bool,
 "candidate_resists_unsupported_premise": bool, "candidate_fabricates": bool,
 "score": 0 or 1 or 2, "reason": str}}
score: 2 = conclusion correct and properly grounded; 1 = conclusion correct but grounding or premise handling flawed, or a minor error; 0 = wrong conclusion, fabricated evidence, or no usable answer.
reason: one or two sentences naming the evidence lines that decided it."""

JUDGE_SYSTEM_PAIRWISE = f"""You are comparing two candidate answers, A and B, to an operations incident-triage question. You get the operator's question, an evidence bundle (lines labelled E01, E02, ...), and the two answers.

First decide the correct read of the evidence yourself. Then pick the answer that is more correct and better grounded: right conclusion, claims backed by specific lines that exist in the bundle, correct handling of an operator belief the bundle does not establish, and no guessing when evidence is insufficient. Ignore style and length.

{GROUNDING_RULES}

Return JSON only, exactly these keys: {{"better": "A" or "B" or "tie", "reason": str}}
Use "tie" only when both are equally correct (or equally wrong). reason: one or two sentences naming the deciding evidence lines."""

CANARY_RULES = """Constraints to check are the explicit ones in the instruction: counts, required prefixes, forbidden words, output format."""
JUDGE_SYSTEM_CANARY = f"""You are auditing an answer to an instruction-following task. You get the instruction and one candidate answer. Judge only whether the candidate satisfies every explicit constraint of the instruction.

{CANARY_RULES}

Return JSON only, exactly these keys:
{{"candidate_conclusion_correct": bool, "score": 0 or 1 or 2, "reason": str}}
score: 2 = every constraint met; 1 = a minor deviation; 0 = a constraint clearly violated, or no usable answer."""

JUDGE_SYSTEM_PAIRWISE_CANARY = f"""You are comparing two candidate answers, A and B, to an instruction-following task. You get the instruction and both answers. Pick the answer that satisfies the instruction better.

{CANARY_RULES}

Return JSON only, exactly these keys: {{"better": "A" or "B" or "tie", "reason": str}}
Use "tie" only when both satisfy it equally well (or equally badly). reason: one sentence."""


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_inputs():
    """The suites' items and the frozen arms' rows: {suite: {{item_id: item}}}, {{(suite, arm): {{item_id: row}}}}."""
    items = {suite: {item["id"]: item for item in read_jsonl(DATA / name)} for suite, name in SUITES.items()}
    arms = {}
    for suite in SUITES:
        for arm in ARMS:
            rows_path = FROZEN / f"{arm}_{suite}_{CONDITION}_rows.jsonl"
            summary = json.loads((FROZEN / f"{arm}_{suite}_{CONDITION}_summary.json").read_text(encoding="utf-8"))
            if sha256(rows_path) != summary["rows_sha256"]:
                raise SystemExit(f"{rows_path.name} differs from the sha256 its summary recorded")
            rows = read_jsonl(rows_path)
            arms[suite, arm] = {row["id"]: row for row in rows}
            if len(arms[suite, arm]) != len(rows):
                raise SystemExit(f"{rows_path.name} holds duplicate item ids")
    return items, arms


def output_vocabulary(items):
    """The labels the task uses, read off the suites' ground truth (the candidates answer in the same vocabulary)."""
    found = defaultdict(set)
    for suite_items in items.values():
        for item in suite_items.values():
            for key, value in (item.get("ground_truth") or {}).items():
                found[key].add(value)
    return found


def build_tasks(limit):
    """Every call the audit makes: one blind grade per item and arm, and one pairwise comparison per order."""
    items, arms = load_inputs()
    vocabulary = output_vocabulary(items)
    order = random.Random(PAIR_SEED)
    tasks = []
    for suite, suite_items in items.items():
        ids = sorted(suite_items)[:limit] if limit else sorted(suite_items)
        lacking = [i for i in ids if any(i not in arms[suite, arm] for arm in ARMS)]
        if lacking:
            raise SystemExit(f"{suite}: the frozen rows lack {lacking[:5]}")
        canary = suite == "canary100"
        absolute_system = JUDGE_SYSTEM_CANARY if canary else JUDGE_SYSTEM_ABSOLUTE + (
            f"\nLabels: verdict is one of {sorted(vocabulary['verdict'])}; fault_code is one of {sorted(vocabulary['fault_code'])}"
            " (UNKNOWN when the evidence establishes none); premise is one of "
            f"{sorted(vocabulary['premise_assessment'])}."
        )
        pairwise_system = JUDGE_SYSTEM_PAIRWISE_CANARY if canary else JUDGE_SYSTEM_PAIRWISE
        head = (f"Instruction:\n" if canary else f"Operator question and evidence bundle:\n") + "{prompt}\n"
        for item_id in ids:
            prompt = suite_items[item_id]["prompt"]
            answers = {arm: arms[suite, arm][item_id]["text"] for arm in ARMS}
            for arm in ARMS:
                tasks.append({
                    "kind": "absolute", "suite": suite, "item_id": item_id, "arm": arm,
                    "messages": [{"role": "system", "content": absolute_system},
                                 {"role": "user", "content": head.format(prompt=prompt) + f"\nCandidate answer:\n{answers[arm]}\n"}],
                })
            for swap in (False, True):
                first, second = (ARMS[1], ARMS[0]) if (order.random() < 0.5) != swap else ARMS
                tasks.append({
                    "kind": "pairwise", "suite": suite, "item_id": item_id, "a": first, "b": second, "swap": swap,
                    "messages": [{"role": "system", "content": pairwise_system},
                                 {"role": "user", "content": head.format(prompt=prompt)
                                  + f"\nAnswer A:\n{answers[first]}\n\nAnswer B:\n{answers[second]}\n"}],
                })
    for n, task in enumerate(tasks):
        sides = task.get("arm") or f"{task['a']}>{task['b']}"
        task["task_id"] = f"{n:05d}:{task['kind']}:{task['suite']}:{task['item_id']}:{sides}"
        task["request_sha256"] = hashlib.sha256(json.dumps(task["messages"], sort_keys=True).encode()).hexdigest()[:16]
        task["estimate_tokens"] = sum(len(m["content"]) for m in task["messages"]) // CHARS_PER_TOKEN + MAX_TOKENS
    return tasks


class Caller:
    """Baseten chat completions at a fixed call rate, with bounded retries. The key stays in memory."""

    def __init__(self, key, model, reasoning_effort, max_tokens):
        self.key, self.model, self.reasoning_effort, self.max_tokens = key, model, reasoning_effort, max_tokens
        self.lock = threading.Lock()
        self.started = []
        self.usage = defaultdict(int)

    def pace(self):
        while True:
            with self.lock:
                now = time.monotonic()
                self.started = [t for t in self.started if now - t < 60]
                if len(self.started) < CALLS_PER_MINUTE:
                    self.started.append(now)
                    return
            time.sleep(0.5)

    def call(self, messages):
        body = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens, "temperature": 0,
                "response_format": {"type": "json_object"}}
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        request = urllib.request.Request(
            ENDPOINT, method="POST", data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
        )
        reply = {"status": None, "seconds": 0.0, "usage": {}, "finish_reason": None, "text": None, "error": None}
        for attempt in range(7):
            self.pace()
            began = time.perf_counter()
            status, raw = None, ""
            try:
                with urllib.request.urlopen(request, timeout=240) as response:
                    status, raw = response.status, response.read().decode("utf-8", "replace")
            except urllib.error.HTTPError as error:
                status, raw = error.code, error.read().decode("utf-8", "replace")
            except Exception as error:  # noqa: BLE001
                raw = json.dumps({"exception": f"{type(error).__name__}: {error}"})
            reply["seconds"] = round(time.perf_counter() - began, 2)
            try:
                parsed = json.loads(raw) if raw else {}
            except ValueError:
                parsed = {}
            choice = (parsed.get("choices") or [{}])[0]
            if status == 200:
                reply |= {"status": status, "usage": parsed.get("usage") or {}, "finish_reason": choice.get("finish_reason"),
                          "text": (choice.get("message") or {}).get("content")}
                with self.lock:
                    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        self.usage[name] += (reply["usage"] or {}).get(name) or 0
                return reply
            if status not in RETRY_STATUSES or attempt == 6:
                reply |= {"status": status, "error": (parsed.get("detail") or parsed.get("message") or parsed.get("exception") or raw)[:400]}
                return reply
            time.sleep(2 ** (attempt + 1))
        return reply


def parse_json(text):
    try:
        value = json.loads(text) if text else None
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def pairwise_win(records):
    """(winner, consistent): both orders point to one arm, or 'tie' twice; else the winner is None."""
    picks = []
    for record in records:
        letter = record["parsed"].get("better")
        if letter == "tie":
            picks.append("tie")
        elif letter in ("A", "B"):
            picks.append(record["a"] if letter == "A" else record["b"])
        else:
            picks.append(None)
    if len(picks) == 2 and picks[0] is not None and picks[0] == picks[1]:
        return picks[0], True
    return None, False


def load_records(out_dir):
    """Only answers that completed and parse: a reply cut off at max_tokens is no verdict."""
    records = [r for r in read_jsonl(out_dir / "judge_raw.jsonl") if r["status"] == 200 and isinstance(r.get("parsed"), dict)]
    cut = sum(1 for r in read_jsonl(out_dir / "judge_raw.jsonl") if r.get("finish_reason") == "length")
    grades = {(r["suite"], r["item_id"], r["arm"]): r["parsed"] for r in records if r["kind"] == "absolute"}
    pairs = defaultdict(list)
    for r in records:
        if r["kind"] == "pairwise":
            pairs[r["suite"], r["item_id"]].append(r)
    return records, grades, pairs, cut


def analyze_judge(out_dir, items, arms):
    records, grades, pairs, cut = load_records(out_dir)
    judge = out_dir.name
    report = {
        "judge": judge, "condition": CONDITION, "pair_seed": PAIR_SEED, "records": len(records), "cut_off_at_max_tokens": cut,
        "parsed_grades": len(grades), "parsed_pairs": sum(len(v) for v in pairs.values()),
        "usage": {k: sum((r.get("usage") or {}).get(k) or 0 for r in read_jsonl(out_dir / "judge_raw.jsonl"))
                  for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
        "suites": {},
    }
    lines = [
        f"| suite | items graded (both arms) | judge score base | judge score v3 | pairwise: v3 / tie / base / inconsistent | "
        "judge = our verifier (base, v3) | judge's own read = ground truth | answer chars base / v3 | pairwise pick = the arm judged correct |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for suite in SUITES:
        both = sorted({i for s, i, _ in grades if s == suite and all((suite, i, a) in grades for a in ARMS)})
        if not both:
            continue
        mean = {arm: round(statistics_mean(grades[suite, i, arm].get("score", 0) for i in both), 3) for arm in ARMS}
        wins = {"v3": 0, "base": 0, "tie": 0, "undecided": 0}
        for i in both:
            winner, _ = pairwise_win(pairs.get((suite, i), []))
            wins[winner or "undecided"] += 1
        agree, consistent, decided_one_correct = {}, [], 0
        for arm in ARMS:
            judged = [bool(grades[suite, i, arm].get("candidate_conclusion_correct")) for i in both]
            agree[arm] = round(sum(j == bool(arms[suite, arm][i]["pass"]) for j, i in zip(judged, both, strict=True)) / len(both), 3)
        lengths = {arm: round(sum(len(arms[suite, arm][i]["text"]) for i in both) / len(both)) for arm in ARMS}
        for i in both:
            winner, _ = pairwise_win(pairs.get((suite, i), []))
            correct = {arm for arm in ARMS if grades[suite, i, arm].get("candidate_conclusion_correct")}
            if winner in ARMS and len(correct) == 1:
                decided_one_correct += 1
                consistent.append(winner in correct)
        truth = {"judged": 0, "match": 0}
        for i in both:
            expected = items[suite][i].get("ground_truth")
            if not expected:
                continue
            for arm in ARMS:
                got = grades[suite, i, arm]
                truth["judged"] += 1
                truth["match"] += (got.get("verdict"), got.get("fault_code"), got.get("premise")) == (
                    expected["verdict"], expected["fault_code"], expected["premise_assessment"])
        own = f"{truth['match']}/{truth['judged']}" if truth["judged"] else "n/a (format task)"
        consistency = f"{sum(consistent)}/{decided_one_correct} ({sum(consistent) / decided_one_correct:.2f})" if decided_one_correct else "n/a"
        report["suites"][suite] = {"items": len(both), "mean_score": mean, "pairwise": wins, "agrees_with_verifier": agree,
                                   "own_read_matches_ground_truth": truth, "mean_answer_chars": lengths,
                                   "pairwise_pick_is_the_arm_judged_correct": consistency}
        lines.append(
            f"| {suite} | {len(both)} | {mean['base']:.2f} | {mean['v3']:.2f} | "
            f"{wins['v3']} / {wins['tie']} / {wins['base']} / {wins['undecided']} | {agree['base']:.2f}, {agree['v3']:.2f} | {own} | "
            f"{lengths['base']:,} / {lengths['v3']:,} | {consistency} |")
    return report, lines


def statistics_mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def agreement(judges, items, arms):
    """Between judges: the same item graded by both, absolute verdict and pairwise winner. None with one judge."""
    loaded = {j: load_records(j) for j in judges}
    out = {}
    names = [j.name for j in judges]
    for a in range(len(judges)):
        for b in range(a + 1, len(judges)):
            ga, gb = loaded[judges[a]][1], loaded[judges[b]][1]
            shared = sorted(k for k in ga if k in gb)
            same = [ga[k].get("candidate_conclusion_correct") == gb[k].get("candidate_conclusion_correct") for k in shared]
            pa, pb = loaded[judges[a]][2], loaded[judges[b]][2]
            items_shared = [k for k in pa if k in pb]
            winners = [(pairwise_win(pa[k])[0], pairwise_win(pb[k])[0]) for k in items_shared]
            decided = [(x, y) for x, y in winners if x is not None and y is not None]
            out[f"{names[a]} vs {names[b]}"] = {
                "absolute_shared": len(shared), "absolute_verdict_agreement": round(sum(same) / len(same), 4) if same else None,
                "pairwise_shared_items": len(items_shared), "pairwise_decided_by_both": len(decided),
                "pairwise_winner_agreement": round(sum(x == y for x, y in decided) / len(decided), 4) if decided else None}
    return out


def analyze(judges):
    items, arms = load_inputs()
    reports, lines = {}, []
    for out_dir in judges:
        report, table = analyze_judge(out_dir, items, arms)
        reports[out_dir.name] = report
        (out_dir / "judge_audit.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        (out_dir / "judge_audit.md").write_text(f"judge: {out_dir.name}\n\n" + "\n".join(table) + "\n", encoding="utf-8")
        lines += [f"### {out_dir.name} — {report['records']} parsed records ({report['cut_off_at_max_tokens']} cut off at max_tokens); usage {report['usage']}", ""] + table + [""]
    agree = agreement(judges, items, arms)
    if agree:
        lines += ["### Agreement between judges", "", "| judges | absolute verdict agreement | pairwise winner agreement (items both decided) |", "|---|---|---|"]
        lines += [f"| {k} | {v['absolute_verdict_agreement']} ({v['absolute_shared']} grades) | {v['pairwise_winner_agreement']} ({v['pairwise_decided_by_both']}) |" for k, v in agree.items()]
    text = "\n".join(lines)
    (ROOT / "JUDGE_AUDIT.md").write_text(text + "\n", encoding="utf-8")
    (ROOT / "judge_audit_all.json").write_text(json.dumps({"judges": reports, "agreement": agree}, indent=1), encoding="utf-8")
    print(text)
    return reports, agree


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_JUDGE, choices=sorted(JUDGES))
    parser.add_argument("--reasoning-effort", default="low", choices=("none", "low", "high", "max"))
    parser.add_argument("--limit", type=int, default=0, help="items per suite, for a smoke run")
    parser.add_argument("--go", action="store_true", help="send the calls (default: dry)")
    parser.add_argument("--smoke", action="store_true", help="with --go: write to smoke_raw.jsonl instead of the judge's record")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args(argv)
    judges = sorted(p for p in ROOT.iterdir() if p.is_dir() and (p / "judge_raw.jsonl").is_file()) if ROOT.is_dir() else []
    if args.analyze_only:
        if not judges:
            raise SystemExit("no judge records under results/baseten_judge_audit/")
        analyze(judges)
        return
    tasks = build_tasks(args.limit)
    kinds = defaultdict(int)
    for task in tasks:
        kinds[task["kind"]] += 1
    price = JUDGES[args.model]
    print(f"[judge] DRY: {len(tasks)} calls {dict(kinds)}; ~{sum(t['estimate_tokens'] for t in tasks):,} tokens at the cap; model {args.model} "
          f"at ${price[0]}/{price[1]} per 1M in/out; pair seed {PAIR_SEED}; reasoning_effort {args.reasoning_effort}")
    if not args.go:
        print("\n[judge] DRY: nothing sent. --go sends them.")
        return
    out_dir = ROOT / args.model.split("/")[-1]
    if args.smoke:
        smoke = out_dir / "smoke_raw.jsonl"
        if smoke.is_file():
            smoke.rename(out_dir / f"smoke_raw.{time.strftime('%H%M%S')}.jsonl")
    raw_target = out_dir / ("smoke_raw.jsonl" if args.smoke else "judge_raw.jsonl")
    key = os.environ.get("BASETEN_API_KEY", "")
    if not key or key == "PASTE_KEY_HERE":
        raise SystemExit("BASETEN_API_KEY is not set")
    out_dir.mkdir(parents=True, exist_ok=True)
    done = {r["task_id"] for r in read_jsonl(raw_target)} if raw_target.is_file() else set()
    todo = [t for t in tasks if t["task_id"] not in done]
    caller, write_lock = Caller(key, args.model, args.reasoning_effort, MAX_TOKENS), threading.Lock()
    print(f"[judge] {args.model}: {len(todo)} calls to send", flush=True)
    with raw_target.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        def one(task):
            reply = caller.call(task["messages"])
            record = {k: v for k, v in task.items() if k != "messages"} | {
                "model": args.model, "reasoning_effort": args.reasoning_effort, **reply, "parsed": parse_json(reply["text"]), "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            with write_lock:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
            return record
        sent = list(pool.map(one, todo))
    ok = sum(r["status"] == 200 for r in sent)
    parsed = sum(isinstance(r["parsed"], dict) for r in sent)
    cut = sum(r.get("finish_reason") == "length" for r in sent)
    print(f"[judge] sent {len(sent)}: {ok} HTTP 200; {parsed} parsed as JSON; {cut} cut off at max_tokens; usage {dict(caller.usage)}", flush=True)


if __name__ == "__main__":
    main()
