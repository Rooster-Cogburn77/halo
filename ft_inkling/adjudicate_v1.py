"""Policy adjudication v1: a deterministic post-training task for Inkling-2-Mini, with its solver and strict verifier.

A case is a short policy (numbered rules over typed facts, a stated default) and a list of facts. The answer names the
decision, the rule that decided it, the facts that rule read, and the facts a rule could not check. Every case is
generated from a seed; only the solver decides its answer.

    python ft_inkling/adjudicate_v1.py --out-dir /tmp/ft_inkling/data --check   (every split + MANIFEST.json)

Semantics, as the prompt states them: rules are checked in order; among the rules that fire, deny beats escalate beats
approve and the earlier rule wins a tie; with none fired the policy's default applies. A rule whose fact is unknown
cannot be checked: it overturns an approve to an escalate that names the missing fact, unless a deny or a fired
escalate already decided the case.
"""

# A command-line tool: its printed output is the product.
# ruff: noqa: T201

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from datetime import date, timedelta
from pathlib import Path

SCHEMA = "ft-inkling/policy-adjudication-v1"
SEEN = ("threshold", "membership", "bracket", "conjunction", "missing", "override")
HELD_OUT = ("disjunction", "exception", "window")
SEVERITY = {"deny": 0, "escalate": 1, "approve": 2}
OUTCOMES = ("approve", "deny", "escalate")
ANSWER_END = "</answer>"
CHOICE = {
    "region": ("EU", "UK", "US", "APAC", "LATAM"),
    "account_tier": ("basic", "silver", "gold"),
    "kyc_level": ("none", "basic", "full"),
    "channel": ("web", "app", "partner"),
}
HIDEABLE = ("kyc_level", "channel", "verified")
INSTRUCTION = (
    "Adjudicate the request against the policy. Think briefly, then answer. "
    'End with exactly one line of the form <answer>{"decision": "approve" | "deny" | "escalate", "rule": "<rule id or '
    '"default">", "facts": [<the fact names the deciding rule read>], "missing": [<fact names a rule could not '
    "check>]}</answer>. Rules are checked in order; among the rules that fire, deny beats escalate beats approve and "
    "the earlier rule wins a tie; with none fired the policy's default applies. A fact that is not listed is unknown: "
    "a rule that needs it cannot be checked, and it overturns an approve to an escalate that names the missing fact, "
    'unless a deny or a fired escalate already decided the case. "facts" and "missing" are sorted lists of fact names.'
)
SIZES = {"train": 600, "eval_seen": 76, "eval_ood": 45, "counterfactual": 80, "canary": 60}
SPLITS = {"train": SEEN, "eval_seen": SEEN, "eval_ood": HELD_OUT, "counterfactual": SEEN + HELD_OUT}
BASE_INDEX = {"train": 1000, "eval_seen": 5000, "eval_ood": 6000, "counterfactual": 7000}


# --------------------------------------------------------------------------------------------------
# the solver
# --------------------------------------------------------------------------------------------------
def reads(condition: tuple) -> set[str]:
    if condition[0] in ("and", "or"):
        return reads(condition[1]) | reads(condition[2])
    return {condition[1]}


def holds(condition: tuple, facts: dict) -> bool:
    kind = condition[0]
    if kind == "and":
        return holds(condition[1], facts) and holds(condition[2], facts)
    if kind == "or":
        return holds(condition[1], facts) or holds(condition[2], facts)
    value = facts[condition[1]]
    if kind == "ge":
        return value >= condition[2]
    if kind == "in":
        return value in condition[2]
    if kind == "eq":
        return value == condition[2]
    if kind == "before":
        return value < condition[2]
    raise ValueError(f"unknown condition {kind}")


def phrase(condition: tuple) -> str:
    kind, fact = condition[0], condition[1]
    if kind == "and":
        return f"{phrase(condition[1])} and {phrase(condition[2])}"
    if kind == "or":
        return f"{phrase(condition[1])} or {phrase(condition[2])}"
    if kind == "ge":
        return f"{fact} is at least {condition[2]}"
    if kind == "in":
        return f"{fact} is one of {', '.join(condition[2])}"
    if kind == "eq":
        return f"{fact} is {condition[2]}"
    if kind == "before":
        return f"{fact} is before {condition[2]}"
    raise ValueError(f"unknown condition {kind}")


def solve(case: dict) -> dict:
    """The one canonical answer of a case, by the semantics the prompt states."""
    facts = case["facts"]
    fired, unchecked = [], []
    for rule in case["policy"]["rules"]:
        unknown = sorted(name for name in reads(rule["if"]) if facts.get(name) is None)
        if unknown:
            unchecked.append((rule, unknown))
        elif holds(rule["if"], facts):
            fired.append(rule)
    if fired:
        decider = min(fired, key=lambda rule: (SEVERITY[rule["then"]], rule["order"]))
        answer = {
            "decision": decider["then"],
            "rule": decider["id"],
            "facts": sorted(reads(decider["if"])),
            "missing": [],
        }
    else:
        answer = {"decision": case["policy"]["default"], "rule": "default", "facts": [], "missing": []}
    # An approve, by a rule or by the default, is the one decision an unchecked rule can overturn.
    if answer["decision"] == "approve":
        for rule, unknown in unchecked:
            if SEVERITY[rule["then"]] < SEVERITY["approve"]:
                return {"decision": "escalate", "rule": rule["id"], "facts": [], "missing": unknown}
    return answer


def render(case: dict) -> str:
    lines = [f"Policy {case['policy']['name']}:"]
    lines += [f"{rule['id']}. If {phrase(rule['if'])}, then {rule['then']}." for rule in case["policy"]["rules"]]
    lines.append(f"Default: if no rule fires, {case['policy']['default']}.")
    lines.append("Request facts:")
    lines += [f"- {name}: {value}" for name, value in case["facts"].items() if value is not None]
    return "\n".join(lines)


def messages(case: dict) -> list[dict]:
    return [
        {"role": "system", "content": "You adjudicate requests against a policy. Answer in the exact form asked for."},
        {"role": "user", "content": f"{render(case)}\n\n{INSTRUCTION}"},
    ]


def canonical_reply(case: dict) -> str:
    """A reply the verifier accepts: the reason line is free text, the answer block is the canonical object."""
    if case.get("canary"):
        return case["answer"]
    answer = case["answer"]
    return f"Reason: {answer['decision']} by {answer['rule']}.\n<answer>{json.dumps(answer, sort_keys=True)}</answer>"


# --------------------------------------------------------------------------------------------------
# the verifier
# --------------------------------------------------------------------------------------------------
def verify(case: dict, reply: str) -> dict:
    """Strict: one <answer> block holding exactly the canonical object, every field equal."""
    expected = solve(case)
    found = re.findall(r"<answer>\s*(\{.*?\})\s*</answer>", reply, re.S)
    if len(found) != 1:
        return {"pass": False, "reason": "format", "detail": f"{len(found)} <answer> blocks"}
    try:
        got = json.loads(found[0])
    except json.JSONDecodeError as exc:
        return {"pass": False, "reason": "format", "detail": f"not JSON: {exc.msg}"}
    if not isinstance(got, dict) or sorted(got) != ["decision", "facts", "missing", "rule"]:
        return {
            "pass": False,
            "reason": "keys",
            "detail": str(sorted(got)) if isinstance(got, dict) else type(got).__name__,
        }
    for key in ("facts", "missing"):
        if (
            not isinstance(got[key], list)
            or not all(isinstance(name, str) for name in got[key])
            or len(set(got[key])) != len(got[key])
        ):
            return {"pass": False, "reason": "keys", "detail": f"{key} is not a list of distinct fact names"}
    for key in expected:
        mine = sorted(got[key]) if key in ("facts", "missing") else got[key]
        if mine != expected[key]:
            return {"pass": False, "reason": key, "detail": f"got {got[key]!r}, expected {expected[key]!r}"}
    return {"pass": True, "reason": "", "detail": ""}


def verify_canary(case: dict, reply: str) -> dict:
    first = next(
        (line.strip() for line in reply.splitlines() if line.strip()), ""
    )  # the answer is the reply's first line
    ok = re.sub(r"\s+", "", first) == case["answer"]
    return {"pass": ok, "reason": "" if ok else "answer", "detail": ""}


def score(case: dict, reply: str) -> dict:
    return verify_canary(case, reply) if case.get("canary") else verify(case, reply)


# --------------------------------------------------------------------------------------------------
# generation: thresholds are drawn near a fact, never from the answer
# --------------------------------------------------------------------------------------------------
def fact_pool(rng: random.Random, *, ood: bool) -> dict:
    """The facts of one case. Held-out cases draw from a pool no training number or date comes from."""
    off = 37 if ood else 0
    return {
        "amount": rng.randrange(100 + off * 13, 20_000 + off * 13),
        "tenure_months": rng.randrange(off, 120 + off),
        "age": rng.randrange(16 + off, 79 + off),
        "risk_score": rng.randrange(off, 101 + off),
        "cart_items": rng.randrange(1 + off, 40 + off),
        "region": rng.choice(CHOICE["region"][off % 2 :]),
        "account_tier": rng.choice(CHOICE["account_tier"]),
        "kyc_level": rng.choice(CHOICE["kyc_level"]),
        "channel": rng.choice(CHOICE["channel"]),
        "verified": rng.random() < 0.7,
        "submitted": date(2026, 7 if ood else 1, 1) + timedelta(days=rng.randrange(0, 150)),
    }


def near(value: int, step: int, rng: random.Random) -> int:
    """A round number some way from `value`, above or below."""
    return max(step, int(round((value + rng.choice([-2, -1, 1, 2]) * step * rng.choice([1, 2, 4])) / step)) * step)


class Rules:
    """The rules of one policy, with ids no two of which match."""

    def __init__(self, rng: random.Random):
        self.rng, self.rules, self.used = rng, [], set()

    def add(self, condition, then) -> dict:
        while (identifier := f"R{self.rng.randrange(2, 60)}") in self.used:
            continue
        self.used.add(identifier)
        rule = {"id": identifier, "if": condition, "then": then, "order": len(self.rules)}
        self.rules.append(rule)
        return rule


def build(family: str, rng: random.Random, index: int, *, ood: bool) -> dict:
    """One case of a family: its rules, the facts shown, and the facts a counterfactual twin may flip."""
    facts = fact_pool(rng, ood=ood)
    rules, hide, flip = Rules(rng), [], []
    if family == "threshold":
        rules.add(("ge", "amount", near(facts["amount"], 500, rng)), rng.choice(OUTCOMES))
        rules.add(("ge", "tenure_months", near(facts["tenure_months"], 12, rng)), rng.choice(OUTCOMES))
        flip = ["amount"]
    elif family == "membership":
        rules.add(("in", "region", sorted(rng.sample(list(CHOICE["region"]), 2))), rng.choice(OUTCOMES))
        rules.add(("in", "account_tier", sorted(rng.sample(list(CHOICE["account_tier"]), 2))), rng.choice(OUTCOMES))
        flip = ["region"]
    elif family == "bracket":
        low, high = sorted(rng.sample([1000, 2500, 4000, 6000, 9000], 2))
        rules.add(("ge", "amount", high), "deny")
        rules.add(("ge", "amount", low), "escalate")
        rules.add(("ge", "amount", 0), "approve")
        flip = ["amount"]
    elif family == "conjunction":
        rules.add(
            (
                "and",
                ("ge", "amount", near(facts["amount"], 500, rng)),
                ("eq", "account_tier", rng.choice(CHOICE["account_tier"])),
            ),
            rng.choice(OUTCOMES),
        )
        rules.add(("ge", "age", near(facts["age"], 10, rng)), rng.choice(OUTCOMES))
        flip = ["account_tier"]
    elif family == "missing":
        hidden = rng.choice(HIDEABLE)
        rules.add(("ge", "amount", near(facts["amount"], 500, rng)), "approve")
        rules.add(("eq", hidden, {"kyc_level": "none", "channel": "web", "verified": False}[hidden]), "deny")
        hide, flip = [hidden], [hidden]
    elif family == "override":
        rules.add(("ge", "tenure_months", 0), "approve")
        rules.add(("ge", "risk_score", near(facts["risk_score"], 10, rng)), "deny")
        flip = ["risk_score"]
    elif family == "disjunction":
        rules.add(
            ("or", ("ge", "amount", near(facts["amount"], 500, rng)), ("eq", "region", rng.choice(CHOICE["region"]))),
            rng.choice(OUTCOMES),
        )
        rules.add(("eq", "verified", True), rng.choice(OUTCOMES))
        flip = ["amount"]
    elif family == "exception":
        rules.add(("ge", "tenure_months", 0), "approve")
        rules.add(
            (
                "and",
                ("eq", "channel", rng.choice(CHOICE["channel"])),
                ("ge", "risk_score", near(facts["risk_score"], 10, rng)),
            ),
            "deny",
        )
        flip = ["channel"]
    elif family == "window":
        edge = facts["submitted"] + timedelta(days=rng.choice([-45, -12, 12, 45]))
        rules.add(("before", "submitted", edge.isoformat()), "escalate")
        rules.add(("ge", "cart_items", 0), rng.choice(OUTCOMES))
        flip = ["submitted"]
    else:
        raise ValueError(family)
    # Distractors: rules over other facts that fire or do not by chance, so no position in the policy decides alone.
    for _ in range(rng.choice([1, 2])):
        kind = rng.choice(["ge", "in", "eq"])
        if kind == "ge":
            fact = rng.choice(("amount", "tenure_months", "age", "risk_score", "cart_items"))
            rules.add(("ge", fact, near(facts[fact], 100 if fact == "amount" else 10, rng)), rng.choice(OUTCOMES))
        elif kind == "in":
            fact = rng.choice(("region", "account_tier", "kyc_level", "channel"))
            rules.add(("in", fact, sorted(rng.sample(list(CHOICE[fact]), 2))), rng.choice(OUTCOMES))
        else:
            rules.add(("eq", "verified", rng.choice([True, False])), rng.choice(OUTCOMES))
    # A case of any family may leave one more fact unknown, so an unchecked rule is not a mark of one family.
    if not hide and rng.random() < 0.12:
        hide = [rng.choice(sorted({name for rule in rules.rules for name in reads(rule["if"])}))]
    rng.shuffle(rules.rules)
    for position, rule in enumerate(rules.rules):
        rule["order"] = position
    case = {
        "schema": SCHEMA,
        "id": f"{family}-{index:04d}",
        "family": family,
        "policy": {
            "name": f"P-{index:04d}-{rng.randrange(10, 99)}",
            "rules": rules.rules,
            "default": rng.choice(["approve", "deny"]),
        },
        "facts": {
            name: value.isoformat() if isinstance(value, date) else value
            for name, value in facts.items()
            if name not in hide
        },
        "twin_flip": flip,
    }
    case["answer"] = solve(case)
    case["messages"] = messages(case)
    return case


OFFSETS = {"amount": (-2100, -900, -400, 400, 900, 2100), "risk_score": (-35, -15, -5, 5, 15, 35)}


def twin(case: dict, rng: random.Random) -> dict | None:
    """The same policy with one fact changed or removed so that the answer changes; None when no change does."""
    for name in case["twin_flip"]:
        changes: list = [None] + list(OFFSETS.get(name, ()))
        changes += list(CHOICE[name]) if name in CHOICE else []
        if name == "verified":
            changes += [True, False]
        if name == "submitted":
            changes += [-60, 60]
        rng.shuffle(changes)
        for change in changes:
            facts = dict(case["facts"])
            if change is None:
                facts.pop(name, None)
            elif name not in facts and name in OFFSETS:
                continue  # an offset needs the fact's value; one this case never showed is flipped another way
            elif name == "submitted":
                facts[name] = (date.fromisoformat(facts[name]) + timedelta(days=change)).isoformat()
            elif name in OFFSETS:
                facts[name] = {
                    "amount": max(0, facts[name] + change),
                    "risk_score": min(100, max(0, facts[name] + change)),
                }[name]
            else:
                facts[name] = change
            if facts == case["facts"]:
                continue
            candidate = dict(case, id=case["id"] + "t", facts=facts, twin_of=case["id"], twin_flip=[])
            candidate["answer"] = solve(candidate)
            candidate["messages"] = messages(candidate)
            if candidate["answer"] != case["answer"]:
                return candidate
    return None


CANARIES = (
    ("uppercase_wordcount", "Reply with the number of words in this text, in digits: {}"),
    ("plain_math", "Reply with the result, in digits: {}"),
    ("sorted_csv", "Reply with these numbers sorted ascending, as a comma-separated list: {}"),
)


def canary(rng: random.Random, index: int) -> dict:
    kind = index % len(CANARIES)
    if kind == 0:
        words = [
            rng.choice("alpha beta gamma delta epsilon zeta eta theta iota kappa".split())
            for _ in range(rng.randrange(5, 14))
        ]
        answer, text = str(len(words)), " ".join(words).upper()
    elif kind == 1:
        left, right, extra = rng.randrange(12, 99), rng.randrange(12, 99), rng.randrange(1, 50)
        answer, text = str(left * right + extra), f"{left} * {right} + {extra}"
    else:
        numbers = rng.sample(range(100, 999), 5)
        answer, text = ",".join(str(n) for n in sorted(numbers)), ", ".join(str(n) for n in numbers)
    prompt = CANARIES[kind][1].format(text)
    return {
        "schema": SCHEMA,
        "id": f"canary-{index:04d}",
        "family": CANARIES[kind][0],
        "messages": [{"role": "user", "content": prompt}],
        "answer": answer,
        "canary": True,
    }


def generate_split(name: str, seed: int = 42) -> list[dict]:
    """One split from its seed: the same seed gives the same cases, byte for byte."""
    rng = random.Random(f"{SCHEMA}:{name}:{seed}")
    if name == "canary":
        return [canary(rng, index) for index in range(SIZES[name])]
    families = SPLITS[name]
    if name == "counterfactual":
        pairs, index = [], 0
        while len(pairs) < SIZES[name] and index < 40 * SIZES[name]:
            family = families[index % len(families)]
            case = build(family, rng, BASE_INDEX[name] + index, ood=family in HELD_OUT)
            mate = twin(case, rng)
            if mate is not None:
                pairs += [case, mate]
            index += 1
        return pairs
    return [
        build(families[index % len(families)], rng, BASE_INDEX[name] + index, ood=name == "eval_ood")
        for index in range(SIZES[name])
    ]


def sft_rows(cases: list[dict]) -> list[dict]:
    """Training rows in the chat form the SFT config reads: messages, the assistant turn being the target."""
    return [
        {"messages": case["messages"] + [{"role": "assistant", "content": canonical_reply(case)}]} for case in cases
    ]


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    path.write_text(body, encoding="utf-8", newline="\n")
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def oracle_misses(seed: int = 42) -> list[str]:
    """Cases whose canonical reply the verifier does not accept: the oracle must be exact on every case."""
    return [
        case["id"]
        for name in SIZES
        for case in generate_split(name, seed)
        if not score(case, canonical_reply(case))["pass"]
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the policy-adjudication splits.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--check", action="store_true", help="refuse to write unless the verifier accepts every canonical reply"
    )
    args = parser.parse_args(argv)
    if args.check and (misses := oracle_misses(args.seed)):
        print("ORACLE MISS:", misses[:10])
        return 1
    manifest = {}
    for name in SIZES:
        rows = generate_split(name, args.seed)
        manifest[f"{name}.jsonl"] = {"rows": len(rows), "sha256": write_jsonl(args.out_dir / f"{name}.jsonl", rows)}
        if name == "train":
            manifest["sft_train.jsonl"] = {
                "rows": len(rows),
                "sha256": write_jsonl(args.out_dir / "sft_train.jsonl", sft_rows(rows)),
            }
    (args.out_dir / "MANIFEST.json").write_text(
        json.dumps({"schema": SCHEMA, "seed": args.seed, "files": manifest}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps({"out_dir": str(args.out_dir), "files": manifest}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
