"""Resolve the Stage-3 yaml's plan values FROM the merged dataset's manifest — nothing typed by hand.

    py apply_stage3_plan.py <offline_grpo_mixed_merged.MANIFEST.json> <offline_grpo_lora_1gpu.yaml>

Writes ``num_train_epochs``, ``test_size``, ``save_steps`` and ``eval_steps`` from the manifest's
``split_plan`` (each key exactly once) and checks that the yaml's dataset path names the manifest's dataset
file. jobs/stage3.sh repeats that comparison before any GPU time, so a yaml this script did not resolve
from the manifest it ships with cannot train. Exit 0 = written; 3 = refused (nothing written).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def resolve(text: str, manifest: dict) -> tuple[str, list[str]]:
    """The yaml text with the four plan keys rewritten -> (text, a before/after line per key)."""
    plan = manifest["split_plan"]
    values = {
        "num_train_epochs": f"{float(plan['epochs']):.1f}",
        "test_size": str(plan["test_size"]),
        "save_steps": str(int(plan["save_steps"])),
        "eval_steps": str(int(plan["eval_steps"])),
    }
    changes: list[str] = []
    for key, value in values.items():
        pattern = re.compile(rf"(?m)^{key}:[ \t]*([^\s#]+)([^\n]*)$")  # the value ends at ANY whitespace: [^ \t#] would run across lines
        hits = list(pattern.finditer(text))
        if len(hits) != 1:
            raise ValueError(f"{key}: expected exactly one line in the yaml, found {len(hits)}")
        if hits[0].group(1) != value:
            changes.append(f"{key}: {hits[0].group(1)} -> {value}")
            text = text[: hits[0].start()] + f"{key}: {value}" + hits[0].group(2) + text[hits[0].end() :]
    paths = re.findall(r"(?m)^- (/outputs/\S+)$", text)
    if paths != [f"/outputs/ft_meta/data/stage3/{manifest['output']['dataset_file']}"]:
        raise ValueError(f"the yaml's dataset path {paths} does not name the manifest's dataset {manifest['output']['dataset_file']}")
    return text, changes


def main(argv: list[str] | None = None) -> int:
    if not argv or len(argv) != 2:
        print(__doc__.strip().splitlines()[0], file=sys.stderr)
        return 2
    manifest = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    yaml_path = Path(argv[1])
    text = yaml_path.read_bytes().decode("utf-8")
    if "\r" in text:
        print("REFUSED: the yaml has CR bytes", file=sys.stderr)
        return 3
    try:
        new_text, changes = resolve(text, manifest)
    except ValueError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 3
    if new_text != text:
        yaml_path.write_bytes(new_text.encode("utf-8"))
    print(f"plan from {Path(argv[0]).name}: epochs {manifest['split_plan']['epochs']} | test_size {manifest['split_plan']['test_size']} "
          f"({manifest['split_plan']['eval_groups']} groups held out, {manifest['split_plan']['train_groups']} train) | "
          f"steps/epoch {manifest['split_plan']['steps_per_epoch']} -> total {manifest['split_plan']['total_steps']}")
    print("yaml: " + ("; ".join(changes) if changes else "already carries the plan (nothing to change)"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
