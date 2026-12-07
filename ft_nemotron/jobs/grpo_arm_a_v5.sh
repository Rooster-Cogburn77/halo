#!/usr/bin/env bash
set -euo pipefail
cd /workspace
PIPE="/outputs/ft_nemotron/pipeline"
SFT_PREFIX="${SFT_CKPT_PREFIX:-runs/sft1_v5_code_v3}"
BON_PREFIX="${BON_OUT_PREFIX:-bon_stage2_v5_out}"
TARGET_PREFIX="${GRPO_TARGET_PREFIX:-runs/grpo_arm_a_v5_code_v3}"
CFG="/outputs/ft_nemotron/configs/offline_grpo_arm_a_v5.yaml"

test -f "${CFG}"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
echo "WORKSPACE_GIT_HEAD=$(git -C /workspace rev-parse HEAD 2>/dev/null || echo UNKNOWN)"

rm -rf /tmp/ckpt/sft1_v5 /tmp/bon_stage2_v5 /tmp/runs/grpo_arm_a_v5_code_v3
mkdir -p /tmp/bon_stage2_v5
python3 "${PIPE}/bucket_io.py" pull-dir --prefix "${SFT_PREFIX}" --local /tmp/ckpt/sft1_v5 --verify-checkpoint
python3 "${PIPE}/bucket_io.py" pull-dir --prefix "${BON_PREFIX}" --local /tmp/bon_stage2_v5
test -s /tmp/bon_stage2_v5/offline_grpo_arm_a.jsonl

# Fail-fast preflight: verify /workspace Halo config symbols, EP-aware disable_adapter, and live tokenizer loop-cut invariant
python3 - "${CFG}" <<'PY'
import dataclasses
import inspect
import json
import sys
from functools import partial
from pathlib import Path
import yaml
from transformers import AutoTokenizer

from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.chat_render import render_chat_template
from halo.data.pipeline.prompt_completion import render_prompt_completions, tokenize_prompt_completions
from halo.distributed.expert_parallel.moe_layer.expert_lora import install_ep_aware_disable_adapter
from halo.trainers import distributed_trainer as dt_mod

cfg_path = Path(sys.argv[1])
raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
declared = set()
for cls in (OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments):
    declared |= {f.name for f in dataclasses.fields(cls) if f.init}
unknown = sorted(set(raw_cfg) - declared)
assert not unknown, f"YAML keys unsupported by /workspace Halo: {unknown}"
dt_src = inspect.getsource(dt_mod)
assert "install_ep_aware_disable_adapter" in dt_src, "distributed_trainer missing install_ep_aware_disable_adapter"

tok = AutoTokenizer.from_pretrained("/tmp/ckpt/sft1_v5")
eos_ids = frozenset(x for x in (tok.eos_token_id, 2, 11) if x is not None)
end_think_ids = tok.encode("</think>", add_special_tokens=False)
im_end_ids = tok.encode("<|im_end|>", add_special_tokens=False)
max_p = int(raw_cfg["max_prompt_length"])
max_c = int(raw_cfg["max_completion_length"])

rows = [json.loads(ln) for ln in Path("/tmp/bon_stage2_v5/offline_grpo_arm_a.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
prompt_trunc = 0
max_prompt_tok = 0
loop_count = 0
loop_min_raw_tok = 10**9
loop_with_end_think = 0
loop_with_eos = 0
pass_total = 0
pass_untrunc = 0
pass_trunc = 0

def _contains_subseq(seq, sub):
    if not sub or len(sub) > len(seq):
        return False
    n = len(sub)
    for i in range(len(seq) - n + 1):
        if seq[i : i + n] == sub:
            return True
    return False

for row in rows:
    p_text, c_texts = render_prompt_completions(
        partial(render_chat_template, tok),
        row["prompt"],
        [("completions", c) for c in row["completions"]],
    )
    raw_p_ids = tok(p_text, add_special_tokens=False)["input_ids"]
    max_prompt_tok = max(max_prompt_tok, len(raw_p_ids))
    if len(raw_p_ids) > max_p:
        prompt_trunc += 1
    p_ids, c_ids_list = tokenize_prompt_completions(
        p_text,
        c_texts,
        tok,
        max_prompt_length=max_p,
        max_completion_length=max_c,
        truncation_mode="keep_end",
        joint_boundary=False,
        eos_token_ids=eos_ids,
    )
    for comp_msgs, c_text, c_ids, rew in zip(row["completions"], c_texts, c_ids_list, row["rewards"], strict=True):
        msg = comp_msgs[0]
        if msg.get("content", "") == "":
            loop_count += 1
            raw_c_ids = tok(c_text, add_special_tokens=False)["input_ids"]
            loop_min_raw_tok = min(loop_min_raw_tok, len(raw_c_ids))
            if _contains_subseq(c_ids, end_think_ids):
                loop_with_end_think += 1
            if any(tid in eos_ids for tid in c_ids) or _contains_subseq(c_ids, im_end_ids):
                loop_with_eos += 1
        elif rew >= 1.0:
            pass_total += 1
            if any(tid in eos_ids for tid in c_ids[-3:]):
                pass_untrunc += 1
            else:
                pass_trunc += 1

summary = {
    "groups": len(rows),
    "max_prompt_tok": max_prompt_tok,
    "prompt_trunc": prompt_trunc,
    "loop_count": loop_count,
    "loop_min_raw_tok": loop_min_raw_tok,
    "loop_with_end_think": loop_with_end_think,
    "loop_with_eos": loop_with_eos,
    "pass_total": pass_total,
    "pass_untrunc": pass_untrunc,
    "pass_trunc": pass_trunc,
    "end_think_ids": end_think_ids,
    "im_end_ids": im_end_ids,
    "eos_ids": sorted(eos_ids),
}
print("PREFLIGHT_OK:", json.dumps(summary, sort_keys=True), flush=True)
assert prompt_trunc == 0, f"Prompt truncated: {summary}"
assert loop_with_end_think == 0, f"Synthetic </think> survived in loop negative: {summary}"
assert loop_with_eos == 0, f"Synthetic EOS/<|im_end|> survived in loop negative: {summary}"
PY

torchrun --nproc_per_node=1 /workspace/scripts/training/grpo/offline.py "${CFG}"

CKPT=$(ls -dt /tmp/runs/grpo_arm_a_v5_code_v3/checkpoint-* 2>/dev/null | head -n 1 || true)
if [ -z "${CKPT}" ]; then CKPT="/tmp/runs/grpo_arm_a_v5_code_v3"; fi
ls -la "${CKPT}"
test -f "${CKPT}/config.json" && test -f "${CKPT}/model.safetensors.index.json"
if [ -f "${CKPT}/adapter_config.json" ]; then echo "WARN: adapter_config.json present beside merged model.safetensors.index.json"; fi
echo "PUBLISHING_GRPO_ARM_A_V5_CODE_V3=${CKPT} -> ${TARGET_PREFIX}"
python3 "${PIPE}/bucket_io.py" push-dir --local "${CKPT}" --prefix "${TARGET_PREFIX}" --delete --verify-checkpoint
