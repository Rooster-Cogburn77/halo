"""ft-nemotron lane: HF Jobs runner — dry-run by default, `--go` required to launch.

Venue LOCKED by [OP]: 100% HF Jobs (`$150.26` pool; `h200` $5/h, `cpu-basic` ~$0.005 canary) — ZERO Modal spend.
Pinned public competition images:
  training: public.ecr.aws/whitecircle/halo:hopper-1.3.0
  serving:  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0

Storage safety rule (verified by Stage 0B):
  - `/outputs` (hf-mount FUSE) is mounted strictly `read_only=True` for staged lane scripts/datasets.
  - All checkpoints, eval verdicts, and BoN outputs write to local NVMe (`/tmp/...`) and commit
    synchronously via `ft_nemotron/pipeline/bucket_io.py` (`HfApi.sync_bucket` + `list_bucket_tree`
    size/weight_map verification + `batch_bucket_files` delete).
  - `HF_HOME=/tmp/hf` keeps the 63 GB base model cache on local NVMe.

HF_TOKEN is read from the environment and is NEVER printed.
"""

from __future__ import annotations

import argparse
import base64 as _b64
import json
import os
import sys

IMAGE_TRAIN = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
IMAGE_SERVE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
FLAVOR = "h200"
MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
MODEL_REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
PLACEHOLDER_BUCKET = "<lane-bucket:halo-ft-nemotron>"

CANARY_TRAIN_PY = (
    "import hashlib, pathlib, subprocess, sys\n"
    "from functools import partial\n"
    "import importlib.metadata as md\n"
    "import halo\n"
    "from transformers import AutoTokenizer\n"
    "from halo.data.chat_render import render_chat_template\n"
    "from halo.data.pipeline.prompt_completion import render_prompt_completions\n"
    "print('HALO_FILE', halo.__file__)\n"
    "for rel in ('halo/models/families/nemotron_h.py', 'halo/trainers/parallelism/adapter_rules.py'):\n"
    "    p = pathlib.Path('/workspace') / rel\n"
    "    print('FILE_SHA256', rel, hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else 'MISSING')\n"
    "vers = {}\n"
    "for k in ('torch', 'transformers', 'peft', 'trl', 'datasets', 'huggingface_hub'):\n"
    "    try:\n"
    "        vers[k] = md.version(k)\n"
    "    except Exception:\n"
    "        vers[k] = 'MISSING'\n"
    "print('TRAIN_VERSIONS', ' '.join(f'{k}={v}' for k, v in vers.items()))\n"
    f"tok = AutoTokenizer.from_pretrained({MODEL!r}, revision={MODEL_REVISION!r})\n"
    "render = partial(render_chat_template, tok)\n"
    "pr = [{'role': 'system', 'content': 'You are a policy-safe workflow engine.'}, {'role': 'user', 'content': 'Check POL-001 and emit JSON.'}]\n"
    "comp_rc = [{'role': 'assistant', 'reasoning_content': 'step 1: verify POL-001', 'content': '```json\\n{\"decision\":\"refuse\"}\\n```'}]\n"
    "p_txt, c_txts = render_prompt_completions(render, pr, [('with_rc', comp_rc)])\n"
    "assert 'step 1: verify POL-001' in c_txts[0]\n"
    "print('PREFIX_INVARIANT_ALL_OK= True', 'prompt_len=', len(p_txt))\n"
)

CANARY_TRAIN_SCRIPT = (
    "set -euo pipefail; echo CANARY_TRAIN_START; cd /workspace; "
    "PYTHONPATH=/workspace python3 -c 'import base64; exec(base64.b64decode(\""
    + _b64.b64encode(CANARY_TRAIN_PY.encode("utf-8")).decode("ascii")
    + "\").decode())'; echo CANARY_TRAIN_END"
)

CANARY_SERVE_PY = (
    "import importlib.metadata as md\n"
    "vers = {}\n"
    "for k in ('vllm', 'transformers', 'torch', 'huggingface_hub'):\n"
    "    try:\n"
    "        vers[k] = md.version(k)\n"
    "    except Exception:\n"
    "        vers[k] = 'MISSING'\n"
    "print('SERVE_VERSIONS', ' '.join(f'{k}={v}' for k, v in vers.items()))\n"
)

CANARY_SERVE_SCRIPT = (
    "set -euo pipefail; echo CANARY_SERVE_START; pwd; "
    "for b in vllm curl python3 bash; do echo BIN_${b}=$(command -v $b || echo MISSING); done; "
    "python3 -c 'import base64; exec(base64.b64decode(\""
    + _b64.b64encode(CANARY_SERVE_PY.encode("utf-8")).decode("ascii")
    + "\").decode())'; echo CANARY_SERVE_END"
)


def _bucket_canary_script(tag: str) -> str:
    py = (
        "import importlib.metadata as md, json, os, sys, tempfile\n"
        "from pathlib import Path\n"
        "import huggingface_hub\n"
        "from huggingface_hub import HfApi\n"
        "vers = {'huggingface_hub': huggingface_hub.__version__}\n"
        "for pkg in ('hf_xet', 'transformers'):\n"
        "    try:\n"
        "        vers[pkg] = md.version(pkg)\n"
        "    except Exception:\n"
        "        vers[pkg] = 'MISSING'\n"
        "api = HfApi(token=os.environ.get('HF_TOKEN'))\n"
        "caps = {m: hasattr(api, m) for m in ('sync_bucket', 'list_bucket_tree', 'batch_bucket_files', 'bucket_info')}\n"
        f"print('BUCKET_CANARY_ENV[{tag}]', json.dumps({{'vers': vers, 'caps': caps}}, sort_keys=True), flush=True)\n"
        "if not all(caps.values()):\n"
        f"    print('BUCKET_CANARY_NEEDS_UPGRADE[{tag}]=True', flush=True)\n"
        "    sys.exit(0)\n"
        "bucket_id = os.environ['FT_NEMOTRON_BUCKET']\n"
        f"prefix = '_canary_sync_test/{tag}'\n"
        f"payload = b'bucket-sync-canary-{tag}-ok\\n'\n"
        "with tempfile.TemporaryDirectory() as td:\n"
        "    up = Path(td) / 'up'; dn = Path(td) / 'dn'; up.mkdir()\n"
        "    (up / 'ping.txt').write_bytes(payload)\n"
        "    api.sync_bucket(str(up), f'hf://buckets/{bucket_id}/{prefix}', quiet=True)\n"
        "    listed = [getattr(x, 'path', '') for x in api.list_bucket_tree(bucket_id, prefix=prefix, recursive=True) if getattr(x, 'type', '') == 'file']\n"
        "    assert f'{prefix}/ping.txt' in listed, f'missing after upload: {listed}'\n"
        "    api.sync_bucket(f'hf://buckets/{bucket_id}/{prefix}', str(dn), quiet=True)\n"
        "    got = (dn / 'ping.txt').read_bytes()\n"
        "    assert got == payload, f'download mismatch: {got!r}'\n"
        "    api.batch_bucket_files(bucket_id, delete=[f'{prefix}/ping.txt'])\n"
        "    try:\n"
        "        after = [getattr(x, 'path', '') for x in api.list_bucket_tree(bucket_id, prefix=prefix, recursive=True) if getattr(x, 'type', '') == 'file']\n"
        "    except Exception:\n"
        "        after = []\n"
        "    assert not after, f'leftover after delete: {after}'\n"
        f"print('BUCKET_CANARY_ROUNDTRIP_OK[{tag}]=True', flush=True)\n"
    )
    return (
        f"set -euo pipefail; echo BUCKET_CANARY_START_{tag}; "
        "python3 -c 'import base64; exec(base64.b64decode(\""
        + _b64.b64encode(py.encode("utf-8")).decode("ascii")
        + f"\").decode())'; echo BUCKET_CANARY_END_{tag}"
    )


NO_VOLUME_STAGES = frozenset({"canary_train", "canary_serve", "canary_bucket_train", "canary_bucket_serve"})
NO_BUCKET_STAGES = frozenset({"canary_train", "canary_serve"})

STAGES: dict[str, dict] = {
    "canary_train": {
        "image": IMAGE_TRAIN,
        "flavor": "cpu-basic",
        "timeout": "15m",
        "purpose": "Stage 0A train canary (~$0.0025): verify nemotron_h.py sha + render_prompt_completions prefix invariant",
        "command": ["bash", "-lc", CANARY_TRAIN_SCRIPT],
        "env": {},
        "notes": "No bucket volume attached.",
    },
    "canary_serve": {
        "image": IMAGE_SERVE,
        "flavor": "cpu-basic",
        "timeout": "15m",
        "purpose": "Stage 0A serve canary (~$0.0025): verify ENTRYPOINT + vllm/transformers versions",
        "command": ["bash", "-lc", CANARY_SERVE_SCRIPT],
        "env": {},
        "notes": "No bucket volume attached.",
    },
    "canary_bucket_train": {
        "image": IMAGE_TRAIN,
        "flavor": "cpu-basic",
        "timeout": "15m",
        "purpose": "Stage 0B-pre bucket canary (~$0.0025): verify huggingface_hub sync_bucket/list_bucket_tree/batch_bucket_files live roundtrip in hopper-1.3.0",
        "command": ["bash", "-lc", _bucket_canary_script("train")],
        "env": {},
        "notes": "No FUSE mount; verifies native sync_bucket + delete before H200 Stage 0B-retest.",
    },
    "canary_bucket_serve": {
        "image": IMAGE_SERVE,
        "flavor": "cpu-basic",
        "timeout": "15m",
        "purpose": "Stage 0B-pre bucket canary (~$0.0025): verify huggingface_hub sync_bucket/list_bucket_tree/batch_bucket_files live roundtrip in vllm-0.32.0-1.3.0",
        "command": ["bash", "-lc", _bucket_canary_script("serve")],
        "env": {},
        "notes": "No FUSE mount; verifies native sync_bucket + delete before H200 Stage 0B-retest.",
    },
    "dry_probe": {
        "image": IMAGE_TRAIN,
        "flavor": FLAVOR,
        "timeout": "1h",
        "purpose": "Stage 0B-retest SFT-only (~$0.40-$0.60): 2-step SFT to /tmp/runs/dry_sft + synchronous sync_bucket push + weight_map verify",
        "command": ["bash", "/outputs/ft_nemotron/jobs/dry_probe.sh"],
        "env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/tmp/hf"},
        "notes": "/outputs mounted read_only=True. Offline GRPO SDPA already verified at 4.18s/step (3,484 tok/s) in job 6b1485ba.",
    },
    "dry_probe_serve": {
        "image": IMAGE_SERVE,
        "flavor": FLAVOR,
        "timeout": "30m",
        "purpose": "Stage 0B-retest serve (~$0.25-$0.40): sync_bucket pull runs/dry_sft -> /tmp/ckpt -> vLLM 0.32.0 nemotron_v3 live check -> bucket delete",
        "command": ["bash", "/outputs/ft_nemotron/jobs/dry_probe_serve.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "/outputs mounted read_only=True. Deletes runs/dry_sft via HfApi.batch_bucket_files on success.",
    },
    "canary_code_v3_16k": {
        "image": IMAGE_SERVE, "flavor": FLAVOR, "timeout": "35m",
        "purpose": "Final base fairness diagnostic (~$0.38): 18 seen + 6 unseen @ 16384 think-on + 4096 no-think -> canary_out_code_v3_16k",
        "command": ["bash", "/outputs/ft_nemotron/jobs/canary_code_v3_16k.sh"], "env": {"HF_HOME": "/tmp/hf"},
        "notes": "Separates 8192 truncation vs semantic headroom and closes no-think baseline objection in one job (--max-model-len 20480, --timeout 600, --max-workers 8).",
    },
    "canary_code_v3": {
        "image": IMAGE_SERVE, "flavor": FLAVOR, "timeout": "35m",
        "purpose": "Final calibration canary (~$0.35-$0.45): 18 compacted seen + 6 unseen (48 calls @ 8192) -> canary_out_code_v3",
        "command": ["bash", "/outputs/ft_nemotron/jobs/canary_code_v3.sh"], "env": {"HF_HOME": "/tmp/hf"},
        "notes": "Gates: extract<5%, trunc<15%, total_tokens_le_8192_rate>=0.85, seen in [20%,65%], B1>=B2>=B3.",
    },
    "canary_code_v2": {
        "image": IMAGE_SERVE, "flavor": FLAVOR, "timeout": "45m",
        "purpose": "Stage 0C code_patch_v2 canary (~$0.40-$0.60): 18 parametric + 20 humanevalfix (76 calls @ 8192) -> canary_out_code_v2",
        "command": ["bash", "/outputs/ft_nemotron/jobs/canary_code_v2.sh"], "env": {"HF_HOME": "/tmp/hf"},
        "notes": "Canary gate before full probe/SFT: extract fail <5%, trunc <15%, para in [20%, 65%].",
    },
    "probe": {
        "image": IMAGE_SERVE,
        "flavor": FLAVOR,
        "timeout": "2h",
        "purpose": "Stage 0C code_patch_v1 probe (~$0.80-$1.20): 60 multi-file parametric (B1/B2/B3) + 40 humanevalfix ood_real @ 6144 -> /tmp/probe_out_code_v1 -> sync_bucket",
        "command": ["bash", "/outputs/ft_nemotron/jobs/probe.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "Gated strictly AFTER Stage 0B-retest passes.",
    },
    "sft1_v4_code_v3": {
        "image": IMAGE_TRAIN, "flavor": FLAVOR, "timeout": "1h",
        "purpose": "Stage-1 v4 630-row 1-epoch LoRA SFT (~$0.65): 630 disjoint v4 rows (r=16/a=32, drop=0.05, wd=0.02, lr=5.20e-05, 1ep, ~65 steps) -> runs/sft1_v4_code_v3",
        "command": ["bash", "/outputs/ft_nemotron/jobs/sft1_v4.sh"],
        "env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/tmp/hf"},
        "notes": "1x H200 ep1, 630 unique disjoint rows (0 bon/eval overlap), 8 styles x 8 distinct closings, r=16/a=32, drop=0.05, wd=0.02, lr=5.20e-05, warmup=5, ~65 steps, sum(lr)~0.00169, eval_steps=22.",
    },
    "eval_sft1_v4_gate": {
        "image": IMAGE_SERVE, "flavor": FLAVOR, "timeout": "35m",
        "purpose": "Post-sft1_v4 gate (~$0.55): 2-seed canary_seen(36) + 2-seed canary_unseen(12) + ood_humanevalfix(40) @ 8192",
        "command": ["bash", "/outputs/ft_nemotron/jobs/eval_sft1_v4_gate.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "BoN readiness: trunc<30% (target<=15%), ood>=85%, 0 corruption, 0 non-trunc empty, 0 HTTP errors.",
    },
    "sft1_v3_code_v3": {
        "image": IMAGE_TRAIN, "flavor": FLAVOR, "timeout": "1h",
        "purpose": "Stage-1 v3 calibrated LoRA SFT (~$0.53): 360 frozen v2 items (r=16/a=32, drop=0.05, wd=0.02, lr=5e-5, 1ep) -> runs/sft1_v3_code_v3",
        "command": ["bash", "/outputs/ft_nemotron/jobs/sft1_v3.sh"],
        "env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/tmp/hf"},
        "notes": "1x H200 ep1, r=16/a=32, dropout=0.05, weight_decay=0.02, lr=5e-5, 1.0 epoch (38 steps, sum(lr)~9.5e-4), eval_steps=19.",
    },
    "eval_sft1_v3_gate": {
        "image": IMAGE_SERVE, "flavor": FLAVOR, "timeout": "35m",
        "purpose": "Post-sft1_v3 gate (~$0.48): 2-seed canary_seen(36) + 2-seed canary_unseen(12) + ood_humanevalfix(40) @ 8192",
        "command": ["bash", "/outputs/ft_nemotron/jobs/eval_sft1_v3_gate.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "Pre-registered Stage-2 BoN GO gate: seen>=25%, unseen>=16.7%, ood>=85%, trunc<=15%, 0 non-trunc empty.",
    },
    "sft1_v2_code_v3": {
        "image": IMAGE_TRAIN, "flavor": FLAVOR, "timeout": "1h",
        "purpose": "Stage-1 v2 regularized LoRA SFT (~$0.55): 360 frozen items w/ method-order deductive prose (r=8/a=16, wd=0.05, drop=0.1, 1ep) -> runs/sft1_v2_code_v3",
        "command": ["bash", "/outputs/ft_nemotron/jobs/sft1_v2.sh"],
        "env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/tmp/hf"},
        "notes": "1x H200 ep1, r=8/a=16, dropout=0.1, weight_decay=0.05, lr=2e-5, 1.0 epoch (~37 steps), fresh bucket prefix.",
    },
    "eval_sft1_v2_gate": {
        "image": IMAGE_SERVE, "flavor": FLAVOR, "timeout": "35m",
        "purpose": "Post-sft1_v2 gate (~$0.55): 2-seed canary_seen(36) + 2-seed canary_unseen(12) + ood_humanevalfix(40) @ 8192",
        "command": ["bash", "/outputs/ft_nemotron/jobs/eval_sft1_v2_gate.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "Pre-registered Stage-2 BoN GO gate: seen>=25%, unseen>=16.7%, ood>=85%, trunc<=15%, 0 non-trunc empty.",
    },
    "sft1_code_v3": {
        "image": IMAGE_TRAIN, "flavor": FLAVOR, "timeout": "1h",
        "purpose": "Stage-1 LoRA SFT code_v3 (~$1.00-$1.50): 360 disjoint concise-<think> rows -> runs/sft1_code_v3",
        "command": ["bash", "/outputs/ft_nemotron/jobs/sft1.sh"],
        "env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/tmp/hf"},
        "notes": "1x H200 ep1, r=16/a=32, max_length=8192, merge_expert_lora_on_save=true, verified bucket push.",
    },
    "eval_sft1_gate": {
        "image": IMAGE_SERVE, "flavor": FLAVOR, "timeout": "30m",
        "purpose": "Post-sft1 gate (~$0.45): canary_seen(18) + canary_unseen(6) + ood_humanevalfix(40) @ 8192",
        "command": ["bash", "/outputs/ft_nemotron/jobs/eval_sft1_gate.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "Must confirm trunc<10% and ood_humanevalfix>=0.90 before Stage-2 BoN.",
    },
    "bon_stage2": {
        "image": IMAGE_SERVE, "flavor": FLAVOR, "timeout": "2h",
        "purpose": "Stage-2 on-policy BoN (N=8 @ 4096) on 240 disjoint prompts -> ft_nemotron/data/bon_stage2",
        "command": ["bash", "/outputs/ft_nemotron/jobs/bon_stage2.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "Emits sft_bon_winners.jsonl, offline_grpo_arm_a.jsonl, wc_input_raw.jsonl, bon_stats.json.",
    },
    "grpo_stage3_arm_a": {
        "image": IMAGE_TRAIN, "flavor": FLAVOR, "timeout": "2h",
        "purpose": "Stage-3 Offline GRPO Arm A (verifier-only r_exec) -> runs/stage3_arm_a_v3",
        "command": ["bash", "/outputs/ft_nemotron/jobs/grpo_stage3.sh"],
        "env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/tmp/hf", "GRPO_ARM": "arm_a"},
        "notes": "Proven 8192+4096 SDPA 1x H200 ep1 budget.",
    },
    "grpo_stage3_arm_b": {
        "image": IMAGE_TRAIN, "flavor": FLAVOR, "timeout": "2h",
        "purpose": "Stage-3 Offline GRPO Arm B (0.7*r_exec + 0.3*r_wc) -> runs/stage3_arm_b_v3",
        "command": ["bash", "/outputs/ft_nemotron/jobs/grpo_stage3.sh"],
        "env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/tmp/hf", "GRPO_ARM": "arm_b"},
        "notes": "Proven 8192+4096 SDPA 1x H200 ep1 budget.",
    },
    "eval_stage4_official": {
        "image": IMAGE_SERVE, "flavor": FLAVOR, "timeout": "2h",
        "purpose": "Stage-4 paired 3-seed official eval (base + submission SAME job)",
        "command": ["bash", "/outputs/ft_nemotron/jobs/eval_stage4_official.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "fresh_seen(72) + fresh_unseen(36) + ood_humanevalfix(40) with paired 95% CIs.",
    },
    "sft": {
        "image": IMAGE_TRAIN,
        "flavor": FLAVOR,
        "timeout": "4h",
        "purpose": "Stage 1 LoRA SFT (1x H200 ep1, /tmp/runs/sft1 -> sync_bucket + weight_map verify)",
        "command": ["bash", "/outputs/ft_nemotron/jobs/sft.sh"],
        "env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/tmp/hf"},
        "notes": "/outputs mounted read_only=True; synchronous bucket push verifies config.json + index + all shards.",
    },
    "bon": {
        "image": IMAGE_SERVE,
        "flavor": FLAVOR,
        "timeout": "4h",
        "purpose": "Stage 2 Best-of-N (N=8) vLLM sampling on synced sft1 -> /tmp/bon -> sync_bucket",
        "command": ["bash", "/outputs/ft_nemotron/jobs/bon.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "Pulls runs/sft1 to /tmp/ckpt/sft1 with weight_map verify before serving.",
    },
    "stage3_arm_a": {
        "image": IMAGE_TRAIN,
        "flavor": FLAVOR,
        "timeout": "4h",
        "purpose": "Stage 3 Arm A Offline GRPO (verifier-only r_exec) -> /tmp/runs/stage3_arm_a -> sync_bucket",
        "command": ["bash", "/outputs/ft_nemotron/jobs/stage3_arm_a.sh"],
        "env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/tmp/hf"},
        "notes": "Pulls init checkpoint to /tmp/inputs/sft2_merged; pushes verified merged export to runs/stage3_arm_a.",
    },
    "stage3_arm_b": {
        "image": IMAGE_TRAIN,
        "flavor": FLAVOR,
        "timeout": "4h",
        "purpose": "Stage 3 Arm B Offline GRPO (0.7*r_exec + 0.3*r_wc) -> /tmp/runs/stage3_arm_b -> sync_bucket",
        "command": ["bash", "/outputs/ft_nemotron/jobs/stage3_arm_b.sh"],
        "env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/tmp/hf"},
        "notes": "Pulls init checkpoint to /tmp/inputs/sft2_merged; pushes verified merged export to runs/stage3_arm_b.",
    },
    "eval": {
        "image": IMAGE_SERVE,
        "flavor": FLAVOR,
        "timeout": "3h",
        "purpose": "Stage 4 paired 3-seed eval (base + synced winning merged export in SAME job) -> /tmp/eval_out -> sync_bucket",
        "command": ["bash", "/outputs/ft_nemotron/jobs/eval.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "Paired item-bootstrap 95% CIs via --baseline-verdicts; --max-tokens 4096; per-BFCL-subsplit reporting.",
    },
}


def build_job(stage: str, flavor_override: str | None, bucket: str | None) -> dict:
    spec = STAGES[stage]
    token = os.environ.get("HF_TOKEN")
    resolved_bucket = bucket or PLACEHOLDER_BUCKET
    env = dict(spec["env"])
    if stage not in NO_BUCKET_STAGES:
        env["FT_NEMOTRON_BUCKET"] = resolved_bucket
    volumes: list[dict] = (
        []
        if stage in NO_VOLUME_STAGES
        else [
            {
                "type": "bucket",
                "source": resolved_bucket,
                "mount_path": "/outputs",
                "read_only": True,
            }
        ]
    )
    return {
        "image": spec["image"],
        "flavor": flavor_override or spec.get("flavor", FLAVOR),
        "timeout": spec["timeout"],
        "command": spec["command"],
        "env": env,
        "volumes": volumes,
        "secrets": {"HF_TOKEN": "<redacted>" if token else "<MISSING: set HF_TOKEN>"},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="HF Jobs runner for ft-nemotron (dry-run by default).")
    ap.add_argument("stage", choices=sorted(STAGES))
    ap.add_argument("--go", action="store_true", help="Actually submit HF Job (default: dry-run)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--flavor", default=None)
    ap.add_argument("--bucket", default=None, help="Private HF bucket (required on --go except canary_train/canary_serve)")
    args = ap.parse_args(argv)

    if args.go and args.stage not in NO_BUCKET_STAGES and (not args.bucket or args.bucket == PLACEHOLDER_BUCKET):
        print(
            f"--go for stage {args.stage!r} requires --bucket <real private bucket> "
            f"(refusing missing/placeholder {PLACEHOLDER_BUCKET!r})",
            file=sys.stderr,
        )
        return 3

    job = build_job(args.stage, args.flavor, args.bucket)
    print(json.dumps({"stage": args.stage, "purpose": STAGES[args.stage]["purpose"], "job": job}, indent=2, sort_keys=True))
    print("notes:", STAGES[args.stage]["notes"])
    if not args.go:
        print("DRY-RUN: nothing submitted. Re-run with --go after [OP] authorization.")
        return 0

    from huggingface_hub import HfApi, Volume

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN missing; refusing to submit.", file=sys.stderr)
        return 2
    volumes = [
        Volume(
            type=v["type"],
            source=v["source"],
            mount_path=v["mount_path"],
            read_only=v.get("read_only"),
        )
        for v in job["volumes"]
    ] or None
    submitted = HfApi(token=token).run_job(
        image=job["image"],
        command=job["command"],
        flavor=job["flavor"],
        timeout=job["timeout"],
        labels={"job_name": args.name or f"ft-nemotron-{args.stage}"},
        env=job["env"],
        secrets={"HF_TOKEN": token},
        volumes=volumes,
    )
    print("SUBMITTED:", getattr(submitted, "id", submitted))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
