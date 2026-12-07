# ft-nemotron — `nemotron_policy_workflow_v1`

Lane workspace for `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`rev a9904d24bcc1d289a1950fa9d2b978c47cf903b9`) on the `ft-nemotron` post-training track (`kit_modified: false`, 100% HF Jobs, `$0` Modal).

## Critical Nemotron-H & Halo Rules Enforced Here

1. **Never evaluate on stock `transformers`** (`time_step_min=0.001` Mamba clamp adds `+0.11 nats`); always serve via vLLM `0.32.0` (`--mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3`).
2. **Self-contained 4-key JSON-block contract** (`decision`, `calls`, `violated_rule_ids`, `audit_summary`): `--tool-call-parser qwen3_coder` is intentionally omitted.
3. **Always set `merge_expert_lora_on_save: true` + `use_grouped_gemm: true`** (`merge_peft_adapters.py` refuses Nemotron-H expert LoRA).
4. **Offline GRPO config pins:** `max_prompt_length: 8192`, `max_completion_length: 4096`, `kl_beta: 0.0`, `use_chunked_grpo_logprobs: true`, and `generate_eval_examples: false` with `num_eval_examples` omitted (`halo/configs/script_arguments.py:426-437`).
5. **Reasoning alignment:** Stage-1 SFT, Stage-2 BoN, and Stage-3 Offline GRPO all preserve non-empty `reasoning_content` (`render_prompt_completions` prefix invariant verified in `canary_train`).
6. **White Circle safety:** Unified superset policy JSON protecting L1 `halo-ops` + mandatory `--dry-run`, sharded 50-row `score_wc_sharded.py`, and zero-index-drift `blend_rewards.py`.
