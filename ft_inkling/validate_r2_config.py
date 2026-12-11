"""Validate the Round-2 config's every key against Halo 1.3.0's own `sft.py`, inside the pinned image.

The check is Halo's own parser: the config is handed to `scripts/training/sft.py` in `hopper-1.3.0` with `--use_cpu=true
--bf16=false` and no network. Halo's `HfArgumentParser` refuses any key no argument class declares with
`ValueError: Some keys are not used by the HfArgumentParser: [...]`; that text means a key is not declared and the
validation fails. Anything else (the run stopping later, at the dataset path or the model, both absent in a CPU,
network-free container) means the config parsed: exit 0, with the stopping line as the evidence.
"""

# A command-line tool: its printed output is the product.
# ruff: noqa: T201

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
CHECKOUT = Path(__file__).resolve().parent.parent  # this script sits in ft_inkling/, so its parent's parent is the clone root
REFUSAL = "Some keys are not used by the HfArgumentParser"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the R2 config's keys against Halo 1.3.0's sft.py in the image.")
    parser.add_argument("--config", default="ft_inkling/configs/sft_lora_r2_thinking.yaml")
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--checkout", type=Path, default=CHECKOUT)
    args = parser.parse_args(argv)
    done = subprocess.run(
        [
            "docker", "run", "--pull", "never", "--rm", "--network", "none",
            "-v", f"{args.checkout}:/workspace:ro",
            args.image, "bash", "-lc",
            f"cd /workspace && python scripts/training/sft.py {args.config} --use_cpu=true --bf16=false",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    out = done.stdout + done.stderr
    if REFUSAL in out:
        unused = out.split(REFUSAL, 1)[1].splitlines()[0].strip(": ").strip()
        print(f"[FAIL] the config names keys Halo 1.3.0 does not declare: {unused}")
        return 1
    last = [line for line in out.splitlines() if line.strip()][-1] if out.strip() else ""
    print(f"[PASS] every key of {args.config} parsed by Halo 1.3.0's sft.py in {args.image}; the run then stopped at: {last[:200]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
