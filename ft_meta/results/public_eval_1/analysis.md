job log: 9713 lines, sha256 287974f6a91aab88 | manifest sha256 3923c69fd293683e

- wrapper: CMD_START 2026-12-08T23:28:54Z: bash /outputs/ft_meta/jobs/eval_public.sh --out-dir /tmp/ft_meta_eval -> JOB_WRAP_END 2026-12-09T00:08:39Z rc=0 wall_s=2385 | pins OK 6 of 6 | tokens all unset: True
- script: server healthy False | PUBLIC_EVAL_RC=0 | twelve arms rc 0: True
- server log: 2039 lines | tracebacks 0 | ERROR lines 0 | INFO:     Application startup complete.
- `SERVER` (APIServer pid=90) INFO 12-08 23:29:48 [api_utils.py:286] non-default args: {'model_tag': 'meta-models/Muse-Glimmer-30B', 'lora_modules': [LoRAModulePath(name='grpo_ep2', path='RoosterCogburn77/ft-meta-adapter', base_model_name=None, is_3d_
- `SERVER` (EngineCore pid=564) INFO 12-08 23:30:05 [core.py:133] Initializing a V1 LLM engine (v0.32.0) with config: model='meta-models/Muse-Glimmer-30B', speculative_config=None, tokenizer='meta-models/Muse-Glimmer-30B', skip_tokenizer_init=False, t
- `SERVER` (EngineCore pid=564) WARNING 12-08 23:31:55 [utils.py:276] Using default LoRA kernel configs
- `SERVER` Reconstruction complete: 100%|██████████|  767MB /  767MB,  335MB/s               [A(APIServer pid=90) INFO 12-08 23:32:56 [serving.py:226] Loaded new LoRA adapter: name 'grpo_ep2', path 'RoosterCogburn77/ft-meta-adapter'
- `SERVER` (APIServer pid=90) WARNING 12-08 23:39:48 [input_processor.py:289] vLLM has deprecated support for supporting different tokenizers for different LoRAs. By default, vLLM uses base model's tokenizer. If you are using a LoRA with its own token

## the twelve arms beside the manifest
| suite, mode | arm | wall s | passes / generations | pass | manifest | lane paired CI95 | tolerance | public delta | per arm | paired |
|---|---|---|---|---|---|---|---|---|---|---|
| bird sampled | base | 284 | 79 / 180 | 0.438889 | 0.444444 | [+0.0056, +0.0722] | 0.0333 | +0.022222 | inside | inside |
| bird sampled | adapter | 349 | 83 / 180 | 0.461111 | 0.477778 | [+0.0056, +0.0722] | 0.0333 | +0.022222 | inside | inside |
| ood sampled | base | 135 | 121 / 150 | 0.806667 | 0.813333 | [+0.0067, +0.1067] | 0.0500 | +0.066666 | inside | inside |
| ood sampled | adapter | 165 | 131 / 150 | 0.873333 | 0.866667 | [+0.0067, +0.1067] | 0.0500 | +0.066666 | inside | inside |
| b4v3 sampled | base | 186 | 216 / 216 | 1.000000 | 0.995370 | [+0.0000, +0.0139] | 0.0069 | -0.004630 | inside | OUTSIDE |
| b4v3 sampled | adapter | 228 | 215 / 216 | 0.995370 | 1.000000 | [+0.0000, +0.0139] | 0.0069 | -0.004630 | inside | OUTSIDE |
| bird greedy | base | 120 | 26 / 60 | 0.433333 | 0.416667 | [+0.0167, +0.1333] | 0.0583 | +0.050000 | inside | inside |
| bird greedy | adapter | 181 | 29 / 60 | 0.483333 | 0.483333 | [+0.0167, +0.1333] | 0.0583 | +0.050000 | inside | inside |
| ood greedy | base | 80 | 42 / 50 | 0.840000 | 0.820000 | [-0.0800, +0.0800] | 0.0800 | +0.040000 | inside | inside |
| ood greedy | adapter | 106 | 44 / 50 | 0.880000 | 0.820000 | [-0.0800, +0.0800] | 0.0800 | +0.040000 | inside | inside |
| b4v3 greedy | base | 143 | 71 / 72 | 0.986111 | 0.986111 | [-0.0417, +0.0417] | 0.0417 | +0.013889 | inside | inside |
| b4v3 greedy | adapter | 151 | 72 / 72 | 1.000000 | 0.986111 | [-0.0417, +0.0417] | 0.0417 | +0.013889 | inside | inside |

VERDICT: STOP_AND_REPORT
- MISS b4v3 sampled: base 1.000000 vs 0.995370, adapter 0.995370 vs 1.000000 (tolerance 0.0069); public delta -0.004630 against the lane's [+0.000000, +0.013889]
