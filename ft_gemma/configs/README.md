# ft-gemma configs: the G0 feasibility check

G0 answers, on one H100 80 GB, whether Halo 1.3.0 trains `google/gemma-4-26B-A4B-it` with LoRA at
`expert_parallel_size: 1`, and what memory it takes at 512 and 2048 tokens (design of record, sections 5 and 8).

## Files

| File | What it is |
|---|---|
| `g0_sft_lora.yaml` | Halo SFT config: LoRA (r 64, alpha 128) on the language model's `q_proj, k_proj, v_proj, o_proj`, gradient checkpointing, packed rows. G0 runs it at `max_length` 512, then 2048, three steps each. |
| `g0_grpo_lora.yaml` | Halo offline-GRPO config: the same LoRA, the kit example's objective (`loss_type: dapo`, chunked log-probs), a 512-token prompt and a 1536-token completion. |
| `../jobs/make_g0_rows.py` | Builds the two data files from the lane's SFT rows: the SFT slice, and offline-GRPO groups of 8 completions (3 gold at reward 1, 5 wrong at reward 0). stdlib only. |
| `../jobs/g0.sh` | The job that runs on the instance: three timed trainer runs with memory sampling, then `G0.json`, `LANE_MANIFEST.txt` and one final line `G0_VERDICT PASS|FAIL|PARTIAL <reason>`. |

## Rules the configs follow

- `dataset:` stays in the YAML: the kit refuses `--dataset` on the command line. Both files name the paths
  `make_g0_rows.py` writes under `/tmp/ft_gemma/g0/data/`.
- `output_dir` is overridden per run on the command line, because the trainer refuses a non-empty `output_dir`.
- Offline GRPO has no `max_length` key: "2048 tokens" is `--max_prompt_length=512` plus `--max_completion_length=1536`.
- One process each: torchrun is not needed for one GPU (`human-docs/cli.md`, "The CLI picks the launcher").
- `model_revision` pins every Hub read to `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.
- `enable_efficiency_metrics: true` is what makes Halo log peak memory: the step's log line then ends with
  `'allocated_gb': ..., 'reserved_gb': ..., 'peak_allocated_gb': ..., 'training_peak_allocated_gb': ...`, logged
  at the steps after the first two, so with three steps at step 3 only.

## Commands

Inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, from the checkout root (mounted at `/workspace`), with
`HF_HOME`, `HALO_DATA_ROOT` and `TMPDIR` pointed at a disk with at least 150 GB free:

```bash
# 0. the rows: refuses, by line number, a row whose assistant turn ends in no ANSWER: line
python ft_gemma/jobs/make_g0_rows.py --sft-in ft_gemma/data/sft_train.jsonl \
  --sft-out /tmp/ft_gemma/g0/data/g0_sft_slice.jsonl --grpo-out /tmp/ft_gemma/g0/data/g0_grpo_rows.jsonl

# 1. SFT at 512 tokens
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py ft_gemma/configs/g0_sft_lora.yaml \
  --max_length=512 --max_steps=3 --output_dir=/tmp/ft_gemma/g0/sft_512
# 2. SFT at 2048 tokens
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py ft_gemma/configs/g0_sft_lora.yaml \
  --max_length=2048 --max_steps=3 --output_dir=/tmp/ft_gemma/g0/sft_2048
# 3. offline GRPO, prompt plus completion inside 2048 tokens
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py ft_gemma/configs/g0_grpo_lora.yaml \
  --max_prompt_length=512 --max_completion_length=1536 --max_steps=3 --output_dir=/tmp/ft_gemma/g0/grpo_2048
```

All of it at once, with the download of the pinned snapshot first, a 1500 s wall clock and the verdict, is the job:

```bash
bash ft_gemma/jobs/g0.sh            # its settings are environment variables, listed in its header
```

From the workstation the runner does the whole lifecycle (reserve, launch, verify, stage, minute 1, the job, pull
and verify the artifacts, delete, release): `python run_brev_ft_gemma.py plan`, then
`python run_brev_ft_gemma.py go --stage g0 --confirm-rate-usd 3.76`. The runner lives beside the design of record,
outside this checkout.
