"""Resolve the FINAL Stage-1 adapter: which ``checkpoint-<step>/`` under the run dir is the run's last step.

Why a resolver and not a copy (the job of Dec 6 decided it): the kit never writes adapter files at the
output_dir ROOT — every save is ``checkpoint-<step>/`` — and at the end of training TRL writes ITS OWN
model card (``README.md``, "generated_from_trainer") at the root while PEFT writes a different
``README.md`` inside each checkpoint. The first wrapper tried to copy the final checkpoint's payload to
the root and refused that name collision, so an otherwise successful job ended with a non-zero exit and
nothing at the root. The layout is the kit's; downstream wrappers resolve the final checkpoint
directory instead of expecting files at the root.

``resolve()`` picks the highest-step ``checkpoint-<step>/`` that holds ``trainer_state.json`` (the kit
commits that file last, after the model and sidecars, so its presence marks a complete checkpoint) and
requires ``adapter_config.json`` + ``adapter_model.safetensors`` in it. ``stale`` means that checkpoint's
``global_step`` is below the run's ``max_steps`` (a save that never reached the end).

CLI:
    sft_adapter_root.py --run-dir DIR [--write-pointer] [--print-dir | --list]
      --write-pointer  also write DIR/FINAL_ADAPTER.json (a 200-byte record; no tensor is ever copied)
      --print-dir      print only the final adapter directory's path (for wrappers: ADAPTER=$(...))
      --list           print EVERY complete checkpoint-<step>/ as one JSON line, lowest step first
                       (FINAL_ADAPTERS: [...]) — a 2-epoch run yields two, one per epoch boundary
Exit 0 = resolved at the run's final step; 4 = resolved but STALE; 5 = no complete checkpoint / payload
missing / unreadable state. Prints ``FINAL_ADAPTER: <json>`` (or ``FINAL_ADAPTER_FAILED: <json>``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REQUIRED = ("adapter_config.json", "adapter_model.safetensors")
PREFIX = "checkpoint-"
POINTER = "FINAL_ADAPTER.json"


def pick_final_checkpoint(run_dir: Path) -> Path | None:
    """The highest-step ``checkpoint-<step>/`` holding ``trainer_state.json``, or None."""
    best: tuple[int, Path] | None = None
    if not run_dir.is_dir():
        return None
    for path in run_dir.iterdir():
        name = path.name
        if not (path.is_dir() and name.startswith(PREFIX) and name[len(PREFIX) :].isdigit()):
            continue
        if not (path / "trainer_state.json").is_file():
            continue
        step = int(name[len(PREFIX) :])
        if best is None or step > best[0]:
            best = (step, path)
    return None if best is None else best[1]


def read_steps(checkpoint: Path) -> tuple[int, int]:
    """``(global_step, max_steps)`` from the checkpoint's trainer state."""
    with (checkpoint / "trainer_state.json").open(encoding="utf-8") as fh:
        state = json.load(fh)
    return int(state.get("global_step", -1)), int(state.get("max_steps", -1))


def list_checkpoints(run_dir: Path) -> list[dict]:
    """Every COMPLETE ``checkpoint-<step>/`` under the run dir, lowest step first.

    Complete is ``resolve()``'s own rule: ``trainer_state.json`` committed AND the adapter payload present.
    A 2-epoch Stage-3 run yields two — one per epoch boundary — and the paired eval mounts both.
    """
    run_dir = Path(run_dir)
    found: list[dict] = []
    if not run_dir.is_dir():
        return []
    for path in sorted(run_dir.iterdir()):
        name = path.name
        if not (path.is_dir() and name.startswith(PREFIX) and name[len(PREFIX) :].isdigit()):
            continue
        if not (path / "trainer_state.json").is_file():
            continue
        try:
            step, max_steps = read_steps(path)
        except (OSError, ValueError):
            continue
        if any(not (path / req).is_file() for req in REQUIRED):
            continue
        found.append({"adapter_dir": str(path.resolve()), "checkpoint": name, "global_step": step, "max_steps": max_steps})
    return sorted(found, key=lambda c: c["global_step"])


def _fail(reason: str, code: int = 5, **extra) -> dict:
    return {"ok": False, "exit": code, "reason": reason, **extra}


def resolve(run_dir: Path) -> dict:
    """The run's final adapter: its directory, step vs max_steps, and the payload files it holds."""
    run_dir = Path(run_dir)
    checkpoints = sorted(p.name for p in run_dir.glob(f"{PREFIX}*") if p.is_dir()) if run_dir.is_dir() else []
    checkpoint = pick_final_checkpoint(run_dir)
    if checkpoint is None:
        return _fail("no complete checkpoint (no checkpoint-<step>/ holding trainer_state.json)", checkpoints=checkpoints)
    try:
        step, max_steps = read_steps(checkpoint)
    except (OSError, ValueError) as exc:
        return _fail(f"unreadable trainer_state.json in {checkpoint.name}: {type(exc).__name__}: {exc}", checkpoint=checkpoint.name)
    missing = [name for name in REQUIRED if not (checkpoint / name).is_file()]
    if missing:
        return _fail(f"{checkpoint.name} lacks {missing}", checkpoint=checkpoint.name, checkpoints=checkpoints)
    stale = max_steps > 0 and step < max_steps
    return {
        "ok": True,
        "exit": 4 if stale else 0,
        "stale": stale,
        "adapter_dir": str(checkpoint.resolve()),
        "checkpoint": checkpoint.name,
        "global_step": step,
        "max_steps": max_steps,
        "bytes": {name: (checkpoint / name).stat().st_size for name in REQUIRED},
        "checkpoints": checkpoints,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Resolve the final Stage-1 adapter directory under a run dir.")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--write-pointer", action="store_true", help=f"also write {POINTER} at the run root (no tensor is copied)")
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--print-dir", action="store_true", help="print only the final adapter directory's path")
    how.add_argument("--list", action="store_true", help="print every complete checkpoint as one JSON line (FINAL_ADAPTERS: [...]), lowest step first")
    args = ap.parse_args(argv)
    if args.list:
        if args.write_pointer:
            print("--list cannot be combined with --write-pointer", file=sys.stderr)
            return 2
        found = list_checkpoints(args.run_dir)
        if found:
            print("FINAL_ADAPTERS:", json.dumps(found, sort_keys=True), flush=True)
            return 0
        print("FINAL_ADAPTER_FAILED: " + json.dumps(_fail("no complete checkpoint (no checkpoint-<step>/ holding trainer_state.json and the adapter payload)"), sort_keys=True), file=sys.stderr, flush=True)
        return 5
    try:
        result = resolve(args.run_dir)
        if result.get("ok") and args.write_pointer:
            (args.run_dir / POINTER).write_text(json.dumps(result, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n")
            result["pointer"] = str(args.run_dir / POINTER)
    except Exception as exc:
        result = _fail(f"{type(exc).__name__}: {exc}")
    if args.print_dir:
        if result.get("ok"):
            print(result["adapter_dir"])
        else:
            print(f"FINAL_ADAPTER_FAILED: {json.dumps(result, sort_keys=True)}", file=sys.stderr, flush=True)
    else:
        print(("FINAL_ADAPTER:" if result.get("ok") else "FINAL_ADAPTER_FAILED:"), json.dumps(result, sort_keys=True), flush=True)
    return int(result["exit"])


if __name__ == "__main__":
    sys.exit(main())
