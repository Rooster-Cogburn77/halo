"""Build Round 3's thinking-preserving SFT rows: 1,800 DISTINCT cases, not duplicated rows.

Round 2B (`ft_inkling/R2_RETRY_RESULTS.md`) left 5 eval_seen misses (membership 1, missing 2, override 2) and 3
counterfactual misses (bracket 2, disjunction 1). Round 3's first build repeated the same 400 failure-family rows four
times; this build instead generates **new cases**: the 600 deterministic training cases plus 1,200 new ones from
`adjudicate_v1.build(family, rng, index, ood=False)` at indices 20000-20299 — 300 each for the measured failure families
membership, missing, override, bracket — drawn from one seeded RNG (`random.Random(20261210)`) in a fixed family order.
All 1,800 rows are distinct (1,800 unique item ids, 1,800 unique user prompts), every canonical reply passes
`adjudicate_v1.verify()`, and zero rows share an item id, a policy signature, a user prompt or a rendered prompt with
any of the four evaluation splits. `adjudicate_v1.py` is untouched.

    python build_r3_thinking_sft.py            # write data/sft_train_r3.jsonl + data/MANIFEST_R3.json
    python build_r3_thinking_sft.py --check    # the same build and checks, no write (the file must match if present)
"""

# A command-line tool: its printed output is the product.
# ruff: noqa: T201

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLONE = Path.home() / "src" / "halo-ft-inkling"
sys.path.insert(0, str(CLONE / "ft_inkling"))

import adjudicate_v1 as task  # noqa: E402

EVAL_SPLITS = ("eval_seen", "eval_ood", "counterfactual", "canary")
TRAIN_FAMILIES = ("threshold", "membership", "bracket", "conjunction", "missing", "override")
NEW_FAMILIES = ("membership", "missing", "override", "bracket")  # the measured misses
NEW_PER_FAMILY = 300
NEW_INDEX_BASE = 20000
RNG_SEED = 20261210


def trace(case: dict) -> str:
    """A deterministic rule-check trace for one case, faithful to the solver that made its answer."""
    facts = case["facts"]
    lines = ["Check the policy's rules in order against the facts, then take the most severe rule that fires."]
    fired, unchecked = [], []
    for rule in case["policy"]["rules"]:
        head = f"{rule['id']}: if {task.phrase(rule['if'])}, then {rule['then']}."
        unknown = sorted(name for name in task.reads(rule["if"]) if facts.get(name) is None)
        if unknown:
            lines.append(f"{head} It cannot be checked: {', '.join(unknown)} is not among the facts.")
            unchecked.append((rule, unknown))
        elif task.holds(rule["if"], facts):
            lines.append(f"{head} It fires.")
            fired.append(rule)
        else:
            lines.append(f"{head} It does not fire.")
    answer = case["answer"]
    if fired:
        decider = min(fired, key=lambda rule: (task.SEVERITY[rule["then"]], rule["order"]))
        lines.append(f"Of the fired rules, {decider['id']} is the most severe ({decider['then']}): it decides.")
        if answer["decision"] != decider["then"]:
            lines.append(
                f"An approve cannot stand while {', '.join(answer['missing'])} leaves {answer['rule']} unchecked: "
                f"escalate."
            )
    else:
        lines.append(f"No rule fires: the policy's default, {case['policy']['default']}, decides.")
        if answer["decision"] != case["policy"]["default"]:
            lines.append(
                f"An approve cannot stand while {', '.join(answer['missing'])} leaves {answer['rule']} unchecked: "
                f"escalate."
            )
    lines.append(
        f"Deciding answer: {answer['decision']} by {answer['rule']}; facts read: "
        f"{', '.join(answer['facts']) or 'none'}; missing: {', '.join(answer['missing']) or 'none'}."
    )
    return "\n".join(lines)


def row(case: dict) -> dict:
    """One training row: the case's prompt, then the assistant turn with its trace and its canonical reply."""
    messages = [dict(message) for message in task.messages(case)]
    messages.append({"role": "assistant", "content": task.canonical_reply(case), "reasoning_content": trace(case)})
    return {"id": case["id"], "messages": messages, "reasoning_effort": "low", "family": case["family"]}


def policy_signature(case: dict) -> str:
    """The case's policy (plus its facts, for a canary with no policy) as one stable sha256."""
    payload = {"policy": case.get("policy"), "facts": case.get("facts")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def user_text(row_: dict) -> str:
    return next(message["content"] for message in reversed(row_["messages"]) if message["role"] != "assistant")


def build(seed: int = 42) -> tuple[list[dict], dict]:
    train = task.generate_split("train", seed)
    if len(train) != 600:
        raise SystemExit(f"the train split holds {len(train)} cases, not 600")
    rng = random.Random(RNG_SEED)
    new_cases = [
        task.build(family, rng, index, ood=False)
        for family in NEW_FAMILIES
        for index in range(NEW_INDEX_BASE, NEW_INDEX_BASE + NEW_PER_FAMILY)
    ]
    cases = list(train) + new_cases

    eval_ids, eval_sigs, eval_prompts = set(), set(), set()
    for name in EVAL_SPLITS:
        for case in task.generate_split(name, seed):
            eval_ids.add(case["id"])
            eval_sigs.add(policy_signature(case))
            eval_prompts.add(" ".join(message["content"] for message in case["messages"]))
            if not case.get("canary"):
                eval_prompts.add(task.render(case))

    rows, failures = [], []
    for case in cases:
        row_ = row(case)
        rows.append(row_)
        verdict = task.verify(case, row_["messages"][-1]["content"])
        if not verdict["pass"]:
            failures.append(f"{case['id']}: verify {verdict}")
        elif case["id"] in eval_ids:
            failures.append(f"{case['id']}: its item id is in an evaluation split")
        elif policy_signature(case) in eval_sigs:
            failures.append(f"{case['id']}: its policy signature is in an evaluation split")
        elif user_text(row_) in eval_prompts or task.render(case) in eval_prompts:
            failures.append(f"{case['id']}: its prompt is in an evaluation split")
        elif len(row_["messages"][-1]["reasoning_content"]) <= 100:
            failures.append(f"{case['id']}: its trace is {len(row_['messages'][-1]['reasoning_content'])} chars")

    ids = Counter(row_["id"] for row_ in rows)
    prompts = Counter(user_text(row_) for row_ in rows)
    families = Counter(row_["family"] for row_ in rows)
    duplicate_ids = [name for name, count in ids.items() if count > 1]
    duplicate_prompts = [text[:60] for text, count in prompts.items() if count > 1]
    if duplicate_ids:
        failures.append(f"duplicate item ids: {duplicate_ids[:5]}")
    if duplicate_prompts:
        failures.append(f"duplicate user prompts: {duplicate_prompts[:5]}")
    missing_families = sorted(set(TRAIN_FAMILIES) - set(families))
    if missing_families:
        failures.append(f"training families missing: {missing_families}")
    stats = {
        "rows": len(rows),
        "unique_ids": len(ids),
        "unique_prompts": len(prompts),
        "verified": len(rows) - sum(1 for line in failures if "verify" in line),
        "overlap": sum(1 for line in failures if "evaluation split" in line),
        "families": dict(sorted(families.items())),
        "distinct_train_cases": len(cases),
        "new_cases": len(new_cases),
        "failures": failures,
    }
    return rows, stats


def write_lf(path: Path, text: str) -> None:
    assert "\r" not in text, f"{path.name} carries CR bytes"
    path.write_text(text, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the Round-3 thinking-preserving SFT rows, deterministically.")
    parser.add_argument("--out-dir", type=Path, default=HERE / "data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check", action="store_true", help="build and verify without writing; the file must match if present")
    args = parser.parse_args(argv)

    rows, stats = build(args.seed)
    payload = "".join(json.dumps(row_, sort_keys=True) + "\n" for row_ in rows)
    sha = hashlib.sha256(payload.encode()).hexdigest()
    print(
        f"rows {stats['rows']} | unique_ids {stats['unique_ids']} | unique_prompts {stats['unique_prompts']} | "
        f"verify {stats['verified']}/{stats['rows']} | overlap {stats['overlap']} | "
        f"families {len(stats['families'])} {stats['families']} | sha256 {sha}"
    )
    if stats["failures"]:
        print("\n".join(f"[FAIL] {line}" for line in stats["failures"][:10]))
        return 1

    rows_path = args.out_dir / "sft_train_r3.jsonl"
    if args.check:
        if rows_path.is_file():
            on_disk = hashlib.sha256(rows_path.read_bytes()).hexdigest()
            if on_disk != sha:
                print(f"[FAIL] the on-disk {rows_path.name} is {on_disk}, not the built {sha}; rebuild it")
                return 1
            print(f"matches {rows_path} ({rows_path.stat().st_size:,} bytes)")
        else:
            print(f"not written (missing {rows_path}); run without --check to write it")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_lf(rows_path, payload)
    manifest = {
        "schema": "ft-inkling/r3-thinking-sft-v2",
        "seed": args.seed,
        "rows": len(rows),
        "unique_ids": stats["unique_ids"],
        "unique_prompts": stats["unique_prompts"],
        "families": stats["families"],
        "distinct_cases": stats["distinct_train_cases"],
        "new_cases": stats["new_cases"],
        "new_families": list(NEW_FAMILIES),
        "new_index_range": [NEW_INDEX_BASE, NEW_INDEX_BASE + NEW_PER_FAMILY - 1],
        "files": {rows_path.name: {"bytes": rows_path.stat().st_size, "sha256": sha}},
        "notes": "1,800 DISTINCT cases: the 600 training cases + 300 new membership/missing/override/bracket each from adjudicate_v1.build at indices 20000-20299 (one Random(20261210)); every canonical reply passes adjudicate_v1.verify(); 0 item-id / policy-signature / prompt / rendered-prompt overlap with eval_seen, eval_ood, counterfactual, canary; the splits are untouched",
    }
    write_lf(args.out_dir / "MANIFEST_R3.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {rows_path} ({rows_path.stat().st_size:,} bytes) + MANIFEST_R3.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
