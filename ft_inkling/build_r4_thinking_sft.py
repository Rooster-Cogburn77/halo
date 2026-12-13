"""Build Round 4's thinking-preserving SFT rows: 2,400 DISTINCT cases targeting Round-3's remaining misses.

Round 3's live Colab eval left eval_seen 74/76 (misses: missing 11/12, override 11/12) and counterfactual 73/80
(by_reason facts 3, rule 2, decision 1, missing 1). Round 4 draws the 600 deterministic training cases plus 1,800
NEW cases from one seeded RNG (random.Random(20261212)) at indices 30000+, distributed missing:450, override:450,
bracket:400, membership:300, threshold:100, conjunction:100, with paired counterfactual-style minimal-flip twin
cases (adjudicate_v1.twin) counted WITHIN the 1,800 so rows stay exactly 2,400. Every canonical reply passes
adjudicate_v1.verify(); zero rows share an item id, policy signature, user prompt or rendered prompt with any of
the four evaluation splits (eval_seen, eval_ood, counterfactual, canary); every trace is > 100 chars and lists the
checked facts, missing facts, fired rules and the deciding rule. adjudicate_v1.py is untouched.

    python build_r4_thinking_sft.py            # write data/sft_train_r4.jsonl + data/MANIFEST_R4.json
    python build_r4_thinking_sft.py --check    # the same build and checks, zero writes
"""

# A command-line tool: its printed output is the product.
# ruff: noqa: T201

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def resolve_task_dir(halo_repo: str | None = None) -> Path:
    """Resolve the ft_inkling dir holding adjudicate_v1.py in portability order: --halo-repo -> HALO_REPO env ->
    /workspace -> /tmp/halo -> ~/src/halo-ft-inkling. Fail-closed with a clear error if none exists, so the builder
    runs inside hopper-1.3.0 (/workspace) and Colab (/tmp/halo) without Path.home()/src."""
    candidates: list[Path] = []
    if halo_repo:
        candidates.append(Path(halo_repo) / "ft_inkling")
    env = os.environ.get("HALO_REPO")
    if env:
        candidates.append(Path(env) / "ft_inkling")
    candidates.append(Path("/workspace/ft_inkling"))
    candidates.append(Path("/tmp/halo/ft_inkling"))
    candidates.append(Path.home() / "src" / "halo-ft-inkling" / "ft_inkling")
    for cand in candidates:
        if (cand / "adjudicate_v1.py").is_file():
            return cand
    raise SystemExit(f"REFUSING: adjudicate_v1.py not found in any candidate: {[str(c) for c in candidates]}")


TASK_DIR = resolve_task_dir()
sys.path.insert(0, str(TASK_DIR))

import adjudicate_v1 as task  # noqa: E402

EVAL_SPLITS = ("eval_seen", "eval_ood", "counterfactual", "canary")
TRAIN_FAMILIES = ("threshold", "membership", "bracket", "conjunction", "missing", "override")
NEW_DIST = {"missing": 450, "override": 450, "bracket": 400, "membership": 300, "threshold": 100, "conjunction": 100}
NEW_INDEX_BASE = 30000
RNG_SEED = 20261212
SEED = 42
ROWS_TOTAL = 2400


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
    overturned_by = None
    if fired:
        decider = min(fired, key=lambda rule: (task.SEVERITY[rule["then"]], rule["order"]))
        lines.append(f"Of the fired rules, {decider['id']} is the most severe ({decider['then']}): it decides.")
        preliminary = decider["then"]
    else:
        decider = None
        preliminary = case["policy"]["default"]
        lines.append(f"No rule fires: the policy's default, {preliminary}, decides.")
    # Fix A (adjudicate_v1.py:121-124): when the preliminary decision is approve and some rule is unchecked, walk the
    # unchecked rules IN POLICY ORDER (never severity): skip each unchecked approve (it cannot overturn an approve),
    # stop at the FIRST unchecked deny/escalate (it overturns approve -> escalate), else approve stands.
    if preliminary == "approve" and unchecked:
        for rule, unknown in sorted(unchecked, key=lambda item: item[0]["order"]):
            if rule["then"] == "approve":
                lines.append(
                    f"{rule['id']} cannot be checked ({', '.join(unknown)} is missing) and would approve: an "
                    f"approve cannot overturn an approve, so {rule['id']} is skipped."
                )
                continue
            lines.append(
                f"{rule['id']} cannot be checked ({', '.join(unknown)} is missing) and is {rule['then']}: in "
                f"policy order it is the first unchecked rule that is not approve, so it overturns the approve "
                f"to escalate."
            )
            # Fix C: an overturning unchecked rule leaves facts read empty and names EVERY fact it could not check.
            lines.append(f"Because {rule['id']} overturns the approve, facts read is empty and every fact it "
                         f"could not check is missing.")
            lines.append(f"facts read: none; missing: {', '.join(sorted(unknown))}.")
            overturned_by = rule
            break
        if overturned_by is None:
            lines.append("Every unchecked rule is approve, so none can overturn the approve: approve stands.")
    # Fix C: when the fired decider stands (not overturned), name ALL sorted facts its full condition reads.
    if fired and overturned_by is None:
        lines.append(f"Rule {decider['id']} reads all condition facts: {', '.join(sorted(task.reads(decider['if'])))}.")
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
    payload = {"policy": case.get("policy"), "facts": case.get("facts")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def user_text(row_: dict) -> str:
    return next(message["content"] for message in reversed(row_["messages"]) if message["role"] != "assistant")


def build(seed: int = SEED) -> tuple[list[dict], dict]:
    train = task.generate_split("train", seed)
    if len(train) != 600:
        raise SystemExit(f"the train split holds {len(train)} cases, not 600")
    rng = random.Random(RNG_SEED)
    new_cases, twin_pairs = [], 0
    index = NEW_INDEX_BASE
    for family, budget in NEW_DIST.items():
        produced = 0
        while produced < budget:
            case = task.build(family, rng, index, ood=False)
            index += 1
            new_cases.append(case)
            produced += 1
            mate = task.twin(case, rng)
            if mate is not None and produced < budget:
                new_cases.append(mate)
                produced += 1
                twin_pairs += 1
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
        "verify_failures": sum(1 for line in failures if "verify" in line),
        "eval_overlaps": sum(1 for line in failures if "evaluation split" in line),
        "twin_pairs": twin_pairs,
        "families": dict(sorted(families.items())),
        "distinct_train_cases": len(cases),
        "new_cases": len(new_cases),
        "failures": failures,
    }
    return rows, stats, cases


def write_lf(path: Path, text: str) -> None:
    assert "\r" not in text, f"{path.name} carries CR bytes"
    path.write_text(text, encoding="utf-8", newline="\n")


def marker(stats: dict) -> str:
    return (f"FT_INKLING_R4_DATA_OK rows={stats['rows']} unique_ids={stats['unique_ids']} "
            f"eval_overlaps={stats['eval_overlaps']} verify_failures={stats['verify_failures']} "
            f"twin_pairs={stats['twin_pairs']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the Round-4 thinking-preserving SFT rows, deterministically.")
    parser.add_argument("--out-dir", type=Path, default=HERE / "data")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--halo-repo", default=None, help="repo root whose ft_inkling/adjudicate_v1.py to import (portability override)")
    parser.add_argument("--check", action="store_true", help="build and verify without writing; the file must match if present")
    args = parser.parse_args(argv)
    if args.halo_repo:
        global task
        td = resolve_task_dir(args.halo_repo)
        sys.path.insert(0, str(td))
        sys.modules.pop("adjudicate_v1", None)
        import adjudicate_v1
        task = adjudicate_v1

    rows, stats, _cases = build(args.seed)
    payload = "".join(json.dumps(row_, sort_keys=True) + "\n" for row_ in rows)
    sha = hashlib.sha256(payload.encode()).hexdigest()
    print(marker(stats))  # noqa: T201
    print(f"  unique_prompts={stats['unique_prompts']} families={stats['families']} sha256={sha}")  # noqa: T201
    if stats["failures"] or stats["rows"] != ROWS_TOTAL:
        for line in stats["failures"][:10]:
            print(f"[FAIL] {line}")  # noqa: T201
        return 1

    rows_path = args.out_dir / "sft_train_r4.jsonl"
    if args.check:
        if rows_path.is_file():
            on_disk = hashlib.sha256(rows_path.read_bytes()).hexdigest()
            if on_disk != sha:
                print(f"[FAIL] the on-disk {rows_path.name} is {on_disk}, not the built {sha}; rebuild it")  # noqa: T201
                return 1
            print(f"matches {rows_path} ({rows_path.stat().st_size:,} bytes)")  # noqa: T201
        else:
            print(f"not written (missing {rows_path}); run without --check to write it")  # noqa: T201
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_lf(rows_path, payload)
    manifest = {
        "schema": "ft-inkling/r4-thinking-sft-v1",
        "seed": args.seed,
        "rows": len(rows),
        "unique_ids": stats["unique_ids"],
        "unique_prompts": stats["unique_prompts"],
        "families": stats["families"],
        "twin_pairs": stats["twin_pairs"],
        "distinct_train_cases": stats["distinct_train_cases"],
        "new_cases": stats["new_cases"],
        "new_distribution": NEW_DIST,
        "new_index_base": NEW_INDEX_BASE,
        "rng_seed": RNG_SEED,
        "eval_overlaps": stats["eval_overlaps"],
        "verify_failures": stats["verify_failures"],
        "files": {rows_path.name: {"bytes": rows_path.stat().st_size, "sha256": sha}},
        "notes": ("2,400 DISTINCT cases: the 600 training cases + 1,800 new missing/override/bracket/membership/"
                  "threshold/conjunction cases from adjudicate_v1.build at indices 30000+ (one Random(20261212)), "
                  "with paired counterfactual-style minimal-flip twin cases (adjudicate_v1.twin) counted within the "
                  "1,800; every canonical reply passes adjudicate_v1.verify(); 0 item-id / policy-signature / prompt / "
                  "rendered-prompt overlap with eval_seen, eval_ood, counterfactual, canary; the splits are untouched"),
    }
    write_lf(args.out_dir / "MANIFEST_R4.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {rows_path} ({rows_path.stat().st_size:,} bytes) + MANIFEST_R4.json")  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())