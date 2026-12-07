#!/usr/bin/env bash
set -euo pipefail
cd /workspace
PIPE="/outputs/ft_nemotron/pipeline"
SFT_PREFIX="${SFT_CKPT_PREFIX:-runs/sft1_v5_code_v3}"
TARGET_PREFIX="${GRPO_TARGET_PREFIX:-runs/grpo_bin163_v5_code_v3}"
EP1_PREFIX="${GRPO_EP1_PREFIX:-runs/grpo_bin163_v5_ep1}"
CFG="/outputs/ft_nemotron/configs/offline_grpo_bin163_v5.yaml"
DATA_FILE="/outputs/ft_nemotron/data/code_v3_splits/bon_stage3b/offline_grpo_bin163_v5.jsonl"

test -f "${CFG}"
test -s "${DATA_FILE}"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

rm -rf /tmp/ckpt/sft1_v5 /tmp/runs/grpo_bin163_v5_code_v3
python3 "${PIPE}/bucket_io.py" pull-dir --prefix "${SFT_PREFIX}" --local /tmp/ckpt/sft1_v5 --verify-checkpoint

# Fail-fast preflight: verify YAML keys, EP-aware disable_adapter, strict binary rewards, and 0 synthetic </think>/<|im_end|>
python3 - "${CFG}" "${DATA_FILE}" <<'PY'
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
from halo.trainers import distributed_trainer as dt_mod

cfg_path = Path(sys.argv[1])
data_path = Path(sys.argv[2])
raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
declared = set()
for cls in (OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments):
    declared |= {f.name for f in dataclasses.fields(cls) if f.init}
unknown = sorted(set(raw_cfg) - declared)
assert not unknown, f"YAML keys unsupported: {unknown}"
assert "initial_min_log_prob" not in raw_cfg, "initial_min_log_prob must be unset"
assert raw_cfg["min_log_prob"] == -3.0
assert raw_cfg["loss_type"] == "dapo"
assert raw_cfg["generate_eval_examples"] is False
assert "install_ep_aware_disable_adapter" in inspect.getsource(dt_mod)

tok = AutoTokenizer.from_pretrained("/tmp/ckpt/sft1_v5")
eos_ids = frozenset(x for x in (tok.eos_token_id, 2, 11) if x is not None)
end_think_ids = tok.encode("</think>", add_special_tokens=False)
im_end_ids = tok.encode("<|im_end|>", add_special_tokens=False)
max_p = int(raw_cfg["max_prompt_length"])
max_c = int(raw_cfg["max_completion_length"])

rows = [json.loads(ln) for ln in data_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
prompt_trunc = max_prompt_tok = loop_count = loop_with_end_think = loop_with_eos = 0
pass_total = pass_untrunc = pass_trunc = non_binary = 0
loop_min_raw_tok = 10**9

def _contains_subseq(seq, sub):
    if not sub or len(sub) > len(seq):
        return False
    n = len(sub)
    return any(seq[i : i + n] == sub for i in range(len(seq) - n + 1))

for row in rows:
    if not (set(row["rewards"]) == {0.0, 1.0}):
        non_binary += 1
    p_text, c_texts = render_prompt_completions(
        partial(render_chat_template, tok),
        row["prompt"],
        [("completions", c) for c in row["completions"]],
    )
    raw_p_ids = tok(p_text, add_special_tokens=False)["input_ids"]
    max_prompt_tok = max(max_prompt_tok, len(raw_p_ids))
    if len(raw_p_ids) > max_p:
        prompt_trunc += 1
    _, c_ids_list = tokenize_prompt_completions(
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
        elif rew == 1.0:
            pass_total += 1
            if any(tid in eos_ids for tid in c_ids[-3:]):
                pass_untrunc += 1
            else:
                pass_trunc += 1

summary = {
    "groups": len(rows),
    "non_binary_groups": non_binary,
    "max_prompt_tok": max_prompt_tok,
    "prompt_trunc": prompt_trunc,
    "loop_count": loop_count,
    "loop_min_raw_tok": loop_min_raw_tok,
    "loop_with_end_think": loop_with_end_think,
    "loop_with_eos": loop_with_eos,
    "pass_total": pass_total,
    "pass_untrunc": pass_untrunc,
    "pass_trunc": pass_trunc,
}
print("PREFLIGHT_BIN163_OK:", json.dumps(summary, sort_keys=True), flush=True)
assert non_binary == 0
assert prompt_trunc == 0
assert loop_with_end_think == 0
assert loop_with_eos == 0
PY

torchrun --nproc_per_node=1 /workspace/scripts/training/grpo/offline.py "${CFG}"

CKPTS=($(ls -dt /tmp/runs/grpo_bin163_v5_code_v3/checkpoint-* 2>/dev/null || true))
echo "FOUND_CKPTS=${CKPTS[*]:-NONE}"
FINAL_CKPT="${CKPTS[0]:-/tmp/runs/grpo_bin163_v5_code_v3}"
ls -la "${FINAL_CKPT}"
test -f "${FINAL_CKPT}/config.json" && test -f "${FINAL_CKPT}/model.safetensors.index.json"
echo "PUBLISHING_GRPO_BIN163_FINAL=${FINAL_CKPT} -> ${TARGET_PREFIX}"
python3 "${PIPE}/bucket_io.py" push-dir --local "${FINAL_CKPT}" --prefix "${TARGET_PREFIX}" --delete --verify-checkpoint

if [ "${#CKPTS[@]}" -ge 2 ]; then
  EP1_CKPT="${CKPTS[1]}"
  test -f "${EP1_CKPT}/config.json" && test -f "${EP1_CKPT}/model.safetensors.index.json"
  echo "PUBLISHING_GRPO_BIN163_EP1=${EP1_CKPT} -> ${EP1_PREFIX}"
  python3 "${PIPE}/bucket_io.py" push-dir --local "${EP1_CKPT}" --prefix "${EP1_PREFIX}" --delete --verify-checkpoint
fi
