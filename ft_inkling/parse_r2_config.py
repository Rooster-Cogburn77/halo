"""Parse the R2 config with `scripts/training/sft.py`'s own argument path, unmounted, network off.

    cd /workspace && PYTHONPATH=/workspace python3 /lane/ft_inkling/parse_r2_config.py \
      /lane/ft_inkling/configs/sft_lora_r2_thinking.yaml

Calls `halo.entrypoints.script.parse_script_args` over the four dataclasses `sft.py` parses, exactly as the script
does before the model or dataset load, and prints the two keys Winner E + Candidate C added. Exits 1 on a refusal
(unused key, wrong value) so a config cannot reach a job unparsed.
"""

# A command-line tool: its printed output is the product.
# ruff: noqa: T201

from __future__ import annotations

import json
import sys

from trl import SFTConfig

from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.entrypoints.script import parse_script_args


def main(argv: list[str]) -> int:
    config = argv[1] if len(argv) > 1 else "/lane/ft_inkling/configs/sft_lora_r2_thinking.yaml"
    sys.argv = ["sft.py", config, "--use_cpu=true", "--bf16=false"]
    args, sft_config, _model_config, _dist_args = parse_script_args(
        SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments
    )
    print(json.dumps({
        "eos_token": args.eos_token,
        "reasoning_effort_field": args.reasoning_effort_field,
        "dataset": getattr(args, "dataset", None),
    }, sort_keys=True))
    ok = args.eos_token == "<|end_message|>" and args.reasoning_effort_field == "reasoning_effort"
    print("PARSE_R2_CONFIG_OK" if ok else "PARSE_R2_CONFIG_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
