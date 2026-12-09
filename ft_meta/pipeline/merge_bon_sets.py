"""Merge the Base-Arm Best-of-N group sets into ONE Stage-3 offline-GRPO dataset + its manifest.

    py merge_bon_sets.py --set NAME=<dir> [--set NAME=<dir> ...] --out <dir>
                         [--job-id NAME=<hf job id> ...] [--epochs 2] [--test-size X]

<dir> holds one set's outputs as the bon stage pushed them (pull them from the bucket ROOT): its
offline_grpo_mixed*.jsonl, the matching .provenance.jsonl and bon_report.json.

Why ([OP], Dec 7, GO on Option 2): set 1 (400 prompts) yielded 70 mixed groups; the 462-prompt top-up adds
its own. Stage-3 trains on the COMBINED groups for 2 epochs with a checkpoint at each epoch boundary, and
~10-15 groups held out so eval_positive/logps vs eval_negative/logps can be read per epoch. Each set's file
is left untouched: this writes a NEW dataset + provenance + MANIFEST. The manifest is what [OP] signs off
(group count + hashes) before Stage-3 launches.

The held-out split is NOT made here. The kit cuts it itself — halo/data/sources/loading.py:130,
`train_test_split(test_size, seed=42)` over the dataset's GROUP rows (one JSONL line = one group) — and
datasets 5.0.1, the version in the training image, takes `ceil(test_size * n)` rows at
`default_rng(42).permutation(n)[:n_test]` (probed in the image; test_merge_bon_units.py pins the replica to
what it returned). The step plan follows transformers 5.24.1 in that image: one micro-batch per expanded row,
`num_update_steps_per_epoch = ceil(rows / gradient_accumulation_steps)`, `max_steps = ceil(epochs * that)`.

Exit 0 = written; 2 = usage; 3 = a set cannot be read / a row fails validation (nothing written);
4 = an item appears in more than one set (nothing written).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

COMPLETIONS = 8
ACCUM = 16
SPLIT_SEED = 42
EVAL_MIN, EVAL_MAX, EVAL_PREFERRED = 10, 15, 12
OUT_NAME = "offline_grpo_mixed_merged"


class MergeError(Exception):
    """Every problem found, all at once — a half-reported dataset is a half-checked one."""

    def __init__(self, problems: list[dict]) -> None:
        super().__init__(f"{len(problems)} problem(s)")
        self.problems = problems


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def find_set_files(folder: Path) -> dict:
    """The set's dataset, its provenance sidecar and its report inside a pulled folder."""
    name = folder.name
    datasets = sorted(p for p in folder.rglob("offline_grpo_mixed*.jsonl") if not p.name.endswith(".provenance.jsonl"))
    if len(datasets) != 1:
        raise MergeError([{"set": name, "reason": f"expected exactly one offline_grpo_mixed*.jsonl under {folder}, found {[str(p) for p in datasets]}"}])
    dataset = datasets[0]
    provenance = dataset.with_name(dataset.stem + ".provenance.jsonl")
    if not provenance.is_file():
        raise MergeError([{"set": name, "reason": f"no provenance sidecar beside {dataset}"}])
    reports = sorted(folder.rglob("bon_report.json"))
    return {"dataset": dataset, "provenance": provenance, "report": reports[0] if len(reports) == 1 else None}


def load_set(name: str, folder: Path, job_id: str | None) -> dict:
    files = find_set_files(folder)
    rows = load_jsonl(files["dataset"])
    prov = load_jsonl(files["provenance"])
    if len(rows) != len(prov):
        raise MergeError([{"set": name, "reason": f"{len(rows)} dataset rows but {len(prov)} provenance rows"}])
    report = json.loads(files["report"].read_text(encoding="utf-8")) if files["report"] else {}
    return {
        "name": name,
        "folder": folder,
        "job_id": job_id,
        "dataset": files["dataset"],
        "provenance": files["provenance"],
        "report_path": files["report"],  # the file (hashed into the manifest) ...
        "report": report,  # ... and what it says
        "rows": rows,
        "prov": prov,
    }


def row_problem(row: dict, prov: dict | None) -> str | None:
    """Why a row cannot be trained on as the kit's offline-GRPO contract, or None when it can."""
    prompt = row.get("prompt")
    if not (
        isinstance(prompt, list)
        and len(prompt) == 1
        and prompt[0].get("role") == "user"
        and isinstance(prompt[0].get("content"), str)
        and prompt[0]["content"].strip()
    ):
        return "prompt is not a one-message user list"
    comps, rewards = row.get("completions"), row.get("rewards")
    if not (isinstance(comps, list) and isinstance(rewards, list) and len(comps) == len(rewards) == COMPLETIONS):
        return f"completions and rewards are not {COMPLETIONS} each"
    for comp in comps:
        if not (
            isinstance(comp, list)
            and len(comp) == 1
            and comp[0].get("role") == "assistant"
            and isinstance(comp[0].get("content"), str)
            and comp[0]["content"].strip()
        ):
            return "a completion is not a one-message assistant list with content"
    if not all(isinstance(r, (int, float)) and not isinstance(r, bool) and float(r) in (0.0, 1.0) for r in rewards):
        return "rewards are not strict {0.0, 1.0}"
    passes = sum(1 for r in rewards if r > 0)
    if not 0 < passes < COMPLETIONS:
        return "not a mixed group"
    if not isinstance(row.get("item_id"), str) or not row["item_id"]:
        return "no item_id"
    if row.get("passes") != passes:
        return "passes disagrees with rewards"
    if prov is not None:
        if prov.get("item_id") != row["item_id"]:
            return "the provenance row is another item's (sidecar out of order)"
        if [float(x) for x in prov.get("rewards", [])] != [float(r) for r in rewards]:
            return "the provenance rewards disagree with the row"
    return None


def merge(sets: list[dict]) -> tuple[list[dict], list[dict], list[str]]:
    """Every row of every set, sorted by item_id -> (rows, provenance, source set per row).

    Refuses (a) any row that fails the contract and (b) any item that appears in two sets. Nothing is
    dropped silently: one bad row stops the merge.
    """
    seen: dict[str, str] = {}
    problems: list[dict] = []
    triples: list[tuple[dict, dict, str]] = []
    for s in sets:
        for row, prov in zip(s["rows"], s["prov"], strict=True):
            why = row_problem(row, prov)
            if why:
                problems.append({"set": s["name"], "item_id": row.get("item_id"), "reason": why})
            item_id = row.get("item_id")
            if isinstance(item_id, str):
                if item_id in seen:
                    problems.append({"set": s["name"], "item_id": item_id, "reason": f"the item is already in set '{seen[item_id]}'"})
                seen.setdefault(item_id, s["name"])
            triples.append((row, prov, s["name"]))
    if problems:
        raise MergeError(problems)
    triples.sort(key=lambda t: t[0]["item_id"])
    return [t[0] for t in triples], [t[1] for t in triples], [t[2] for t in triples]


def held_out_count(n_groups: int, test_size: float) -> int:
    """`ceil(test_size * n)` exactly, as datasets 5.0.1 sizes the test split."""
    return math.ceil(Fraction(str(test_size)) * n_groups)


def split_plan(n_groups: int, test_size: float, item_ids: list[str], *, epochs: int, completions: int = COMPLETIONS, accum: int = ACCUM) -> dict:
    """Which groups the kit will hold out, and the step plan the rest implies.

    The row order is the merged file's (sorted by item_id), which is the order the kit loads and permutes.
    """
    import numpy as np

    if len(item_ids) != n_groups or len(set(item_ids)) != n_groups:
        raise ValueError("item_ids must be n_groups distinct ids in file order")
    n_eval = held_out_count(n_groups, test_size)
    order = np.random.default_rng(SPLIT_SEED).permutation(n_groups)
    held_out = sorted(item_ids[int(i)] for i in order[:n_eval])
    train_groups = n_groups - n_eval
    train_rows = train_groups * completions
    steps_per_epoch = max(math.ceil(train_rows / accum), 1)
    return {
        "test_size": test_size,
        "eval_groups": n_eval,
        "held_out_item_ids": held_out,
        "train_groups": train_groups,
        "train_rows": train_rows,
        "partial_last_step_rows_per_epoch": train_rows % accum,
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": math.ceil(epochs * steps_per_epoch),
        "save_steps": steps_per_epoch,
        "eval_steps": steps_per_epoch,
        "checkpoints_expected": [steps_per_epoch * (e + 1) for e in range(epochs)],
    }


def choose_test_size(n_groups: int, *, lo: int = EVAL_MIN, hi: int = EVAL_MAX, prefer: int = EVAL_PREFERRED) -> tuple[float, str]:
    """A 3-decimal test_size. Among those holding out lo..hi groups, prefer an EVEN train-group count (each
    epoch then ends exactly on an optimizer step), then the held-out count nearest `prefer`, then the value
    nearest that count's natural proportion (12/150 -> 0.08, never a boundary value like 0.074)."""
    best: tuple[tuple[int, int, float, float], int] | None = None
    for thousandths in range(1, 1000):
        test_size = thousandths / 1000
        n_eval = held_out_count(n_groups, test_size)
        if lo <= n_eval <= hi:
            key = ((n_groups - n_eval) % 2, abs(n_eval - prefer), round(abs(test_size - n_eval / n_groups), 6), test_size)
            if best is None or key < best[0]:
                best = (key, n_eval)
    if best is None:
        return 0.05, f"no 3-decimal test_size holds out {lo}..{hi} of {n_groups} groups: fell back to 5%"
    test_size = round(best[0][3], 3)
    note = f"holds out {best[1]} groups; {n_groups - best[1]} train"
    note += " (even: each epoch ends on an optimizer step)" if (n_groups - best[1]) % 2 == 0 else " (ODD: each epoch ends with a half step)"
    return test_size, note


def token_stats(prov_rows: list[dict]) -> dict:
    toks = sorted(s["completion_tokens"] for p in prov_rows for s in p.get("samples", []) if isinstance(s.get("completion_tokens"), int))
    if not toks:
        return {"n": 0}
    q = lambda f: toks[min(int(len(toks) * f), len(toks) - 1)]  # noqa: E731
    return {"n": len(toks), "median": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": toks[-1], "over_6144": sum(1 for t in toks if t > 6144)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Merge BoN group sets into one Stage-3 offline-GRPO dataset + manifest.")
    ap.add_argument("--set", action="append", required=True, metavar="NAME=DIR", help="a set's pulled folder (repeatable)")
    ap.add_argument("--job-id", action="append", default=[], metavar="NAME=ID", help="the HF job that produced a set (recorded in the manifest)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--test-size", type=float, default=None, help="default: chosen so 10-15 groups are held out (see choose_test_size)")
    args = ap.parse_args(argv)
    if args.epochs < 1:
        print("--epochs must be >= 1", file=sys.stderr)
        return 2
    job_ids = dict(pair.split("=", 1) for pair in args.job_id)

    sets: list[dict] = []
    problems: list[dict] = []
    for spec in args.set:
        if "=" not in spec:
            print(f"--set expects NAME=DIR, got {spec!r}", file=sys.stderr)
            return 2
        name, folder = spec.split("=", 1)
        try:
            sets.append(load_set(name, Path(folder), job_ids.get(name)))
        except (MergeError, OSError, ValueError) as exc:
            problems.extend(exc.problems if isinstance(exc, MergeError) else [{"set": name, "reason": f"{type(exc).__name__}: {exc}"}])
    if problems:
        for p in problems[:20]:
            print(f"SET PROBLEM {json.dumps(p, sort_keys=True)}", file=sys.stderr)
        return 3

    try:
        rows, prov, origins = merge(sets)
    except MergeError as exc:
        for p in exc.problems[:20]:
            print(f"ROW PROBLEM {json.dumps(p, sort_keys=True)}", file=sys.stderr)
        print(f"{len(exc.problems)} problem(s): nothing written", file=sys.stderr)
        return 4 if any("already in set" in p["reason"] for p in exc.problems) else 3
    item_ids = [r["item_id"] for r in rows]
    test_size, choice_note = (args.test_size, "given on the command line") if args.test_size is not None else choose_test_size(len(rows))
    plan = split_plan(len(rows), test_size, item_ids, epochs=args.epochs)

    args.out.mkdir(parents=True, exist_ok=True)
    dataset_out = args.out / f"{OUT_NAME}.jsonl"
    prov_out = args.out / f"{OUT_NAME}.provenance.jsonl"
    with dataset_out.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    with prov_out.open("w", encoding="utf-8", newline="\n") as fh:
        for row in prov:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")

    by_set = Counter(origins)
    manifest = {
        "schema": "ft-meta/stage3-dataset-manifest/v1",
        "purpose": "Stage-3 offline GRPO on the COMBINED Base-Arm BoN groups ([OP] GO on Option 2, Dec 7)",
        "inputs": [
            {
                "set": s["name"],
                "job_id": s["job_id"],
                "dataset_file": s["dataset"].name,
                "sha256": sha256(s["dataset"]),
                "rows": len(s["rows"]),
                "provenance_sha256": sha256(s["provenance"]),
                "report_sha256": sha256(s["report_path"]) if s["report_path"] else None,
                "prompts_sampled": s["report"].get("n_items"),
                "mixed_groups": s["report"].get("n_mixed_groups"),
                "yield_pct": s["report"].get("yield_pct"),
            }
            for s in sets
        ],
        "output": {
            "dataset_file": dataset_out.name,
            "sha256": sha256(dataset_out),
            "provenance_file": prov_out.name,
            "provenance_sha256": sha256(prov_out),
            "rows": len(rows),
            "completions": len(rows) * COMPLETIONS,
            "row_order": "sorted by item_id (the order the kit loads and permutes)",
        },
        "groups_by_set": dict(sorted(by_set.items())),
        "databases": len({r.get("db_id") for r in rows}),
        "passes_histogram": {str(k): v for k, v in sorted(Counter(r["passes"] for r in rows).items())},
        "completions_with_empty_reasoning": sum(1 for r in rows for c in r["completions"] if not (c[0].get("reasoning_content") or "").strip()),
        "distinct_reasonings": len({c[0].get("reasoning_content") for r in rows for c in r["completions"]}),
        "completion_tokens": token_stats(prov),
        "split_plan": plan,
        "test_size_choice": choice_note,
        "split_rule": (
            "the kit's own: halo/data/sources/loading.py:130 train_test_split(test_size, seed=42) over the GROUP rows; "
            "datasets 5.0.1 (training image): n_test = ceil(test_size * n), held-out rows = default_rng(42).permutation(n)[:n_test]"
        ),
        "step_rule": "transformers 5.24.1: one micro-batch per expanded row; steps/epoch = ceil(train rows / gradient_accumulation_steps)",
    }
    manifest_path = args.out / f"{OUT_NAME}.MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n")

    print(f"merged dataset: {dataset_out} | {len(rows)} groups ({len(rows) * COMPLETIONS} completions) | by set {dict(sorted(by_set.items()))}")
    print(f"sha256 {manifest['output']['sha256']}")
    print(f"split plan: test_size {plan['test_size']} ({choice_note}) -> {plan['eval_groups']} held out, {plan['train_groups']} train groups = {plan['train_rows']} rows")
    print(f"steps: {plan['steps_per_epoch']} per epoch x {plan['epochs']} = {plan['total_steps']} | save_steps = eval_steps = {plan['save_steps']} -> checkpoints at {plan['checkpoints_expected']}")
    print(f"completion tokens: {json.dumps(manifest['completion_tokens'], sort_keys=True)}")
    print(f"manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
