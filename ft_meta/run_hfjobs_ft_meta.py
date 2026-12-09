"""ft-meta lane: HF Jobs runner — dry-run by default, `--go` required to launch (v13).

PHASE1_DESIGN.md v2.1 §2/§8/§9/§11 + [OP] audit blocker-5 fixes (Dec 5).
Venue LOCKED by [OP]: every ft-meta GPU job runs on HF Jobs flavor `h200`
(1x H200 141 GB, $5/h — F18 live readback) with pinned public images:

  training/sft:  public.ecr.aws/whitecircle/halo:hopper-1.3.0        (F16)
  vllm serving:  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0   (F17)

v5 ([AGY-2] cross-seat FUSE incident + [OP] watchpoint 2, Dec 5): the `/outputs`
bucket mount is now `read_only=True` for every stage; jobs write results to
container-local NVMe (`/tmp/...`) and upload synchronously via the HF API
(`hf buckets sync`) with readback — direct FUSE writes were empirically shown to
silently drop files (the ft-nemotron 61 GB checkpoint incident lost 23/28 files
at container exit). Same cross-seat round fixed the vLLM-0.32.0 reasoning key in
eval_model_cli.py (`message["reasoning"]` before `"reasoning_content"`).

v16 (the lead seat's dispatch of Dec 8, the 3-seed closeout): new `eval_seed2026` — seed 2026 sampled, base vs grpo_ep2 on
the three suites under the eval_grpo serve line (so seeds 42, 137 and 2026 make the competition's three seeds), then a
live check of how vLLM 0.32.0 takes a LoRA adapter on the warm server. h200, 60 m, $5.00 worst case. RAN Dec 8: job `6b184b746c8590431152124a` (17 m 42 s, ≈$1.47, rc 0).

v15 (the lead seat's dispatch of Dec 7, while eval_grpo ran): new `stage4_export` — the Stage-4 merged full-weight
export: pull one Stage-3 epoch checkpoint (--checkpoint 77 | 154), merge its LoRA into the base with PEFT, run the
V12 parity gate on the model's own Best-of-N rows (every position, whole vocabulary, <= 0.0014), save in SMALL
shards (4 GB; any shard over 5 GiB refuses the export — the public publisher streams them through a cpu-basic job
with about 50 GB of disk), and push. Gate passed -> runs/merged_export; gate failed -> a quarantine prefix and exit 1.
HELD from Dec 7 until the go; lifted Dec 7, 20:35 CT for checkpoint-154; the job ended ERROR at 284 s (the V12 gate failed on
the real bf16 merge and an export assertion refused the push) ; the stage was held again and is now HELD FOR GOOD — the lead seat decided to ship the adapter (DEFERRED_STAGES quotes it).

v14 ([OP]'s sign-off of the merged manifest + CONDITIONAL GO on Stage-3, Dec 7): the `stage3` timeout is 150m
(worst case $12.50; [OP] puts the run at ~95-125 min — UNKNOWN until step 1), the support-file lists name every
helper the wrappers invoke (bucket_io.py everywhere), and the Stage-3 hold is LIFTED in the same act that
launches it. `eval_grpo` stays held until Stage-3 has pushed both epoch checkpoints and [OP] gives the go.

v13 ([OP] GO on the BoN top-up, Dec 7): (1) THE CLOUD BUDGET GATE — every `--go` runs the team's gate
(TEAM_SCRATCHPAD.md protocol #6: "verify worst-case timeout cost via budget_guard.py before any launch").
The team's halo-competition/budget_guard.py is only ever CALLED, never copied or edited: the worst-case
timeout cost is checked over BUDGET_LEDGER.json BEFORE anything is submitted (a dry-run shows the same
numbers), the submitted job is RESERVED as `ft-meta-<stage>[-setN]`, a reservation that is already in
flight under the same id is never silently replaced, and the new `watch` command polls the job to a
terminal stage and RELEASES the reservation with the Hub's exact `durations.running_secs`. (2) `bon`
takes --bon-set {1,2}: set 1 = the Dec 7 run (400 prompts, COMPLETE), set 2 = the 462-prompt top-up; each
has its own prompt prefix, checkpoint, results prefix and dataset file. The `bon` timeout is 150m (worst
case $12.50; set 1 measured 3,904 running s for 400 prompts). (3) `stage3` and `eval_grpo` are HELD
(DEFERRED_STAGES) until [OP] signs off the merged manifest: jobs/stage3.sh checks the merged dataset against
its MANIFEST before any GPU time (2 epochs, a checkpoint per epoch boundary), and jobs/eval_grpo.sh mounts
BOTH epoch adapters in one serve job.

v12 ([OP] pivot, Dec 6, after the paired eval): the synthetic-plan SFT is DROPPED — it gave no BIRD gain,
regressed the B4 v3 guard and collapsed to=self to a canned plan. `bon` now samples from the BASE model
(no LoRA) at an 8,192-token cap on a difficulty-selected BIRD-train prompt set
(pipeline/select_bon_prompts.py: 400 rows, 48 sha256-verified databases), with three money guards in the
sampler — database bytes verified before the first call, a rolling checkpoint the wrapper pushes every 10
minutes (a dead job resumes and makes only the missing calls), and a wall budget after which no new sample
starts. `stage3` trains offline GRPO directly on the base with [OP]'s recipe (kl_beta 0.015, constant
min_log_prob -3.0, accum 16, lr 1.5e-5) and pushes checkpoints while it trains. --adapter-subdir is gone
with the adapter path it served.

v11 (peer review of Dec 6, relayed by [OP] — every claim verified against source before it was fixed):
eval_sft1's Spider block passed --ood-column-permutation under a suite label the CLI's amendment
branch could never match (the probe rows are labelled "probe" inside a MANIFEST whose suite is
"ood_real") — 450 calls would have scored strict under an "amended" label. The CLI now finds ood_real
rows by corpus identity and REFUSES a request that matches none (rehearsed on the real set); its
paired-delta CI bootstraps per ITEM with the seeds averaged (it bootstrapped raw (item, seed) rows);
eval_sft1.sh serves with --max-loras 2 (vLLM's default is ONE GPU LoRA slot for two mounted modules).
Stage-2: bon_sample.py writes the kit's offline-GRPO row contract (message lists keeping the reasoning
channel), never turns a truncated/failed sample into an empty negative (the group is dropped), retries
transport (3 attempts), and its rows were rehearsed through scripts/training/grpo/offline.py's own data
path in-image. Stage-3 yaml: kl_beta 0.01 and a constant min_log_prob -3.0 (the review's
recommendations). New --adapter-subdir for bon/stage3.

v10 ([OP] GO of Dec 6 + the image-revision finding, design §22): the train stages run the CLONE's
unmodified kit source @ KIT_COMMIT, not the image's own /workspace — hopper-1.3.0 carries v1.3.0 @
14a6ce319 (label org.opencontainers.image.revision, read from the image; built 2026-12-01), which
predates Muse Glimmer support and the pinned chat template. jobs/kit_overlay.lib.sh copies the staged
source to NVMe and proves it live; pipeline/stage_kit.py builds the staging dir; `--go` for a train
stage refuses a clone HEAD that is not KIT_COMMIT. `b4cal_v3` is DEFERRED ([OP] decision 4: its base
measurement rides the paired post-Stage-1 eval job) — `--go` exits 3 until that hold is lifted here.

v9 ([OP] packet item 3, Dec 6): Stage-2/3 wrappers LANDED — `sft` (in-container
real-tokenizer length preflight + NVMe + verified pushes), `bon` (adapter pull +
locked LoRA serve + bon_sample.py N=8 mixed-group filter), `stage3` (stock-PEFT
merge of the SFT adapter — the kit has no adapter-resume hook — + resolved
config + offline GRPO + peak-alloc readback); new `b4cal_v3` stage (ceiling-
guard base measurement, kept out of the BIRD-only Stage-1 budget); configs
updated (§21 budgets: max_length 8192 / prompt cap 14,000 chars / GRPO
8192+4096 / NVMe output_dirs / report_to []).

v8 ([OP] Path D approval, Dec 6): new `bird_probe` stage (BIRD dev-1106 stratified
60-item real-DB probe, design §20; wrapper jobs/bird_probe.sh with the documented
--max-model-len 16384 deviation — BIRD's real schemas are wide; parametric stages
stay at 8192).

v7 ([OP] decisions 1-3, Dec 5): new `b4cal_v2` stage (B4 v2 complexity-upgraded
recalibration, design §17; wrapper jobs/b4cal_v2.sh); eval.sh now passes
--ood-column-permutation (decision 3: ood_real single-consistent-permutation
amendment, pre-registered §17); b4cal stage notes record the v1 verdict.

v6 ([OP] fix #1, Dec 5): jobs never use the shell `hf buckets sync` (the
subcommand's in-image status is UNKNOWN and a `command -v hf` check cannot
detect it) — every upload/pull goes through `pipeline/bucket_io.py` (Python
`HfApi.sync_bucket` + `list_bucket_tree` size verification, proven in-image by
[AGY-2] on hub 1.33.0 / 2.2.0). Wrapper-dependent stages (bon/sft/stage3/b4cal)
are generically BLOCKED until their `jobs/<wrapper>.sh` exists in this clone;
sft/stage3 no longer point `--output_dir` at the read-only `/outputs` mount.
New `b4cal` stage (B4-only calibration probe, design §16).

v4 (probe failure #1 root cause, Dec 5): HF_HOME moved `/outputs/hf` -> `/tmp/hf`
(container-local) for EVERY stage. The bucket's FUSE mount broke the HF cache
mid-download: shard 1 loaded (~103 s), then
`FileNotFoundError: /outputs/hf/hub/models--meta-models--Muse-Glimmer-30B/snapshots/1297fd7d.../model-00002-of-00002.safetensors`
(vLLM also warned FUSE is not a recognized network FS). The bucket is for
/outputs artifacts only; the container-local disk (3 TB on h200) holds the
ephemeral HF cache. Failed attempt cost ~$0.37 (268 s x $0.0833/min); the
wrapper's fail-fast worked as designed.

v3 ([OP] audit blocker, Dec 5): the canary carries NO bucket volume (the
placeholder source would crash `run_job`); `--bucket` is required for
non-canary stages with `--go`; the canary script also probes `transformers`
and the sqlite version inside the serve image (the probe's verifier runs
there). Signatures verified locally against huggingface_hub 2.5.0:
`run_job(*, ..., volumes: list[Volume] | None = None, ...) -> JobInfo`;
`Volume(type, source, mount_path, revision=None, read_only=None, path=None)`.

v2 changes ([OP] audit blocker 5, verified against Dockerfile.vllm):

1. **The serve image has no `/workspace` and no `jinja-templates/`** — the chat
   template must be staged into the bucket first and passed by bucket path
   (`/outputs/ft_meta/muse-glimmer-reasoning-effort.jinja`). Staging is a gated
   HF-side mutation; it is NOT a step of `reproduce.sh` (that script was rewritten
   on Dec 8 and stages nothing).
2. **Server-only job commands never run the client** — a bare `vllm serve`
   command runs until timeout burning credits without invoking the eval CLI.
   probe/eval stages therefore run ONE container wrapper (`ft_meta/jobs/<stage>.sh`)
   that starts vllm serve in the background, waits on /health, runs the client
   writing to /outputs, and kills vllm on exit.
3. **ENTRYPOINT semantics UNKNOWN** — Dockerfile.vllm ends with
   `ENTRYPOINT ["vllm", "serve"]`; whether `run_job(command=...)` REPLACES the
   entrypoint or APPENDS to it is not statically known (if it appends, a
   `["vllm","serve",...]` command becomes `vllm serve vllm serve ...`). The
   `canary` stage resolves this — plus the image layout (template paths, vllm
   and curl presence) — at cpu-basic prices (~$0.0025, 15-min timeout) BEFORE
   the $5 probe. Until the canary is read, no serve stage may run.
4. **bon LoRA syntax** — passing the adapter dir as the main model arg fails,
   and vLLM defaults `--max-lora-rank` to 16 (rejecting `lora_r: 64`). The bon
   stage serve shape is locked to: base MODEL + `--enable-lora
   --max-lora-rank 64 --lora-modules sft1=/outputs/runs/sft1`, client arm
   `sft1`. The bon wrapper + `bon_sample.py` are post-probe build items; the
   stage stays BLOCKED-ON until they exist.

Jobs run the image's Halo at /workspace (train image), NOT this checkout (F16),
so lane configs/datasets/jobs reach the job through a private bucket volume
(V13/V14: bucket creation is a gated Phase-3 first step).

HF_TOKEN is read from the environment and is NEVER printed. Secrets in job
specs are redacted in dry-run output.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

IMAGE_TRAIN = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
IMAGE_SERVE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
FLAVOR = "h200"
MODEL = "meta-models/Muse-Glimmer-30B"
MODEL_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE_BUCKET_PATH = "/outputs/ft_meta/muse-glimmer-reasoning-effort.jinja"
TEMPLATE_REPO_PATH = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"

# The kit commit the lane's configs, recipe and template were verified at. The train image's own
# /workspace is v1.3.0 @ 14a6ce319 (predates Muse Glimmer support), so jobs/kit_overlay.lib.sh runs
# THIS commit's source from the bucket; a train-stage --go refuses any other clone HEAD.
KIT_COMMIT = "2e91de0e3aab1387d608845ecc3ec119c7924775"
KIT_REPO_ROOT = Path(__file__).resolve().parent.parent

# The team's cloud budget gate (TEAM_SCRATCHPAD.md protocol #6: "verify worst-case timeout cost via
# budget_guard.py before any launch"): every --go goes through it and every dry-run shows it. The guard is
# the team's file and is only ever CALLED — never copied, never edited, never bypassed with a ledger write.
# Resolved at RUNTIME (env HALO_BUDGET_GUARD, else the team workspace under the home directory): this file is
# published with the lane, and the release audit counts a personal path in it as PII.
DEFAULT_BUDGET_GUARD = Path(os.environ.get("HALO_BUDGET_GUARD") or (Path.home() / "Local_AI" / "halo-competition" / "budget_guard.py"))
BUDGET_PROVIDER = "hf_jobs"
SEAT = "GLM"
TRACK = "ft-meta"
# Terminal job stages (huggingface_hub._jobs_api.TERMINAL_JOB_STAGES at 2.5.0; test_runner_units.py checks
# that the two agree). Anything else — SCHEDULING, RUNNING, a string this client does not know — is NOT terminal.
TERMINAL_STAGES = ("COMPLETED", "CANCELED", "ERROR", "DELETED")

# Stages [OP] has HELD: --go is refused until the hold is lifted here, in writing.
DEFERRED_STAGES = {
    "b4cal_v3": (
        "DEFERRED by [OP] (Dec 6, decision 4): the v3 ceiling-guard base measurement rides the paired "
        "post-Stage-1 eval job (stage eval_sft1: base + sft100 + sft200 together on bird_probe + Spider "
        "ood_real + b4_v3 in ONE serve job), not a standalone ~$0.85 run."
    ),
    # "stage3" stood HELD here from [OP]'s GO on Option 2 until the merged manifest was signed off. LIFTED
    # Dec 7, 13:21 CT: [OP] signed the manifest (167 groups, sha256 f91c36c0…) and gave the
    # CONDITIONAL GO on Stage-3; its conditions — the 150 m timeout, training in the background under `wait` with
    # TERM/INT/HUP traps and a two-directory push (jobs/stage3.sh), and the reference keys in the readout — are
    # applied and rehearsed in the training image (rehearse_stage3_flow.sh: S0 control, S1-S4).
    # "eval_grpo" stood HELD here until Stage-3 had pushed both epoch checkpoints and the go was given. LIFTED
    # Dec 7, 17:32 CT, on the lead seat's dispatch (operator-authorized spend; the terms were
    # preflight_check + reserve on hf_jobs at h200 / 7200 s / $10.00 worst case, release with the Hub's exact wall
    # seconds, pull the paired results, and stop before any Stage-4 merge or export):
    #     [LEAD SEAT DISPATCH - SEAT 1: ft-meta eval_grpo] Operator authorized spend (yeah spend is fine). HF Jobs live floor is $25.56. SCOPE (EXECUTE NOW): launch your staged eval_grpo (base + grpo_ep1 checkpoint-77 + grpo_ep2 checkpoint-154 across BIRD dev / Spider / B4 v3 at 8192, 18 arms); monitor to terminal stage, release the BUDGET_LEDGER.json reservation with exact Hub wall_s, and pull full paired result JSONs locally; STOP before any Stage-4 merge/export. Operator's reply: go.
    # "stage4_export" stood HELD here until eval_grpo's ship-vs-pivot call. LIFTED
    # Dec 7, 20:35 CT on the lead seat's ship call of 18:59 CT (SHIP checkpoint-154, ep2; no Round-2 GRPO) and the
    # operator's GO (the terms: preflight_check + reserve on hf_jobs at h200 / 5400 s / $7.50 worst case, release
    # with the Hub's exact wall seconds, pull results/stage4_export and verify it; the pinned reasoning-effort
    # template stays the export's own chat_template.jinja):
    #     [OPERATOR GO - SEAT 1: ft-meta Stage-4 export] GO on Seat 1 (ft-meta) Stage-4 export for checkpoint-154
    #     (epoch 2) - KEEP the pinned reasoning-effort chat_template.jinja (d3b1ddb2...) as built. ... launch
    #     stage4_export --checkpoint 154 --go through budget_guard.py, watch to terminal stage, and release
    #     ft-meta-stage4_export in BUDGET_LEDGER.json with the Hub's exact durations.running_secs.
    # It ran once: job 6b176d16ee3e16bc21b3e57e, 284 s (≈$0.39), ERROR. Two findings, both in the team scratchpad
    # (Dec 7, after the 20:37 CT launch entry): the V12 gate FAILED on the real bf16 merge (max |dlogit| 6.89-10.62
    # on all 10 rows against the 0.0014 tolerance; top-1 agreement 0.990-0.996), and an export assertion refused the
    # push (the base's two weight shards had been copied into the export; fixed in pipeline/merge_parity_export.py
    # and held by test_merge_parity_units.py).
    "stage4_export": (
        "HELD FOR GOOD (Dec 8, 07:49 CT): the lead seat + operator decided to ship the EVALUATED ADAPTER "
        "(runs/stage3/checkpoint-154 over the pinned base with --enable-lora --max-lora-rank 64; "
        "competition/submission.yaml:105 permits an adapter) and not a merged export: a bf16 merge cannot carry this LoRA "
        "(measured at $0 on Dec 7: the delta is below the format's resolution), so the V12 gate fails by orders of magnitude "
        "and a relaunch would only push 60 GB to the quarantine prefix. No relaunch, no sync of the Stage-4 files; lift it "
        "only on a new decision that says why."
    ),
}

# Files a wrapper sources or invokes beside itself (jobs/ for *.sh, pipeline/ for *.py): a --go
# without them would die in-job after the container has started billing.
SUPPORT_FILES = {
    "sft": ("kit_overlay.lib.sh", "sft_length_preflight.py", "sft_adapter_root.py", "bucket_io.py"),
    "stage3": ("kit_overlay.lib.sh", "bucket_io.py"),
    "stage4_export": ("bucket_io.py", "sft_adapter_root.py", "merge_parity_export.py"),
    "bon": ("bon_sample.py", "eval_model_cli.py", "sql_verifier.py", "bucket_io.py"),
    "eval_sft1": ("reasoning_stats.py", "eval_model_cli.py", "sql_verifier.py", "sft_adapter_root.py", "bucket_io.py"),
    "eval_grpo": ("reasoning_stats.py", "eval_model_cli.py", "sql_verifier.py", "sft_adapter_root.py", "bucket_io.py"),
    "eval_seed2026": ("reasoning_stats.py", "eval_model_cli.py", "sql_verifier.py", "sft_adapter_root.py", "bucket_io.py", "lora_serve_probe.py"),
}
TRAIN_STAGES = ("sft", "stage3")

# The canary script: resolves ENTRYPOINT override-vs-append + image layout.
CANARY_SCRIPT = (
    "echo CANARY_START; pwd; ls /; "
    "ls /workspace 2>/dev/null || echo NO_/workspace; "
    "ls /jinja-templates 2>/dev/null || echo NO_/jinja-templates; "
    "find / -maxdepth 4 -name '*muse-glimmer*' 2>/dev/null | head -5; "
    "which vllm curl python3 bash; "
    "python3 -c 'import vllm; print(\"vllm\", vllm.__version__)' 2>/dev/null || echo NO_VLLM_IMPORT; "
    "python3 -c 'import transformers; print(\"transformers\", transformers.__version__)' 2>/dev/null || echo NO_TRANSFORMERS; "
    "python3 -c 'import sqlite3; print(\"sqlite\", sqlite3.sqlite_version)' 2>/dev/null || echo NO_SQLITE3; "
    "echo CANARY_END"
)

# Bucket + delivery TODOs (V13/V14, gated):
#   hf buckets create <lane-bucket> --private   (gated mutation, [OP] authorization)
#   stage: cp <repo>/{TEMPLATE_REPO_PATH} -> <bucket>/ft_meta/muse-glimmer-reasoning-effort.jinja
#   stage: lane configs/jobs/pipeline + frozen datasets under <bucket>/ft_meta/...
# Every command below assumes that mount at /outputs.

STAGES: dict[str, dict] = {
    "canary": {
        "image": IMAGE_SERVE,
        "flavor": "cpu-basic",  # ~$0.01/h; the probe of probes. Override with --flavor.
        "timeout": "15m",
        "purpose": (
            "resolve ENTRYPOINT override-vs-append semantics + serve-image layout "
            "(template paths, vllm/curl presence) BEFORE the $5 probe (audit blocker 5)"
        ),
        "command": ["bash", "-lc", CANARY_SCRIPT],
        "env": {},
        "notes": "read the CANARY_START..CANARY_END block; if the output shows 'vllm serve' prefixed to the script, run_job APPENDS to ENTRYPOINT — wrappers must then be invoked differently. No serve stage may run until this is read.",
    },
    "probe": {
        "image": IMAGE_SERVE,
        "flavor": FLAVOR,
        "timeout": "2h",
        "purpose": "serve BASE + eval CLI over the probe sets (~$5, §8) via jobs/probe.sh wrapper",
        "command": ["bash", "/outputs/ft_meta/jobs/probe.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "PREREQS (gated): canary read; template staged to "
        + TEMPLATE_BUCKET_PATH
        + "; probe dataset staged to /outputs/ft_meta/data/probe. Wrapper: serve -> /health wait -> client -> kill.",
    },
    "b4cal": {
        "image": IMAGE_SERVE,
        "flavor": FLAVOR,
        "timeout": "1h",
        "purpose": "B4-only calibration probe (design §16): serve BASE + parametric B4 slice, both locked arms",
        "command": ["bash", "/outputs/ft_meta/jobs/b4cal.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "wrapper: bucket_io preflight -> serve -> B4 sampled (seeds 42,137) + greedy -> ALWAYS push-dir results/b4cal (size-verified) -> readback; ~$0.60-1.20 ([OP]-cleared once the $0 gates pass). COMPLETED 654s ~$0.91 (design §16.6): v1 verdict ABOVE ceiling -> v2 recipe",
    },
    "b4cal_v2": {
        "image": IMAGE_SERVE,
        "flavor": FLAVOR,
        "timeout": "1h",
        "purpose": "B4 v2 complexity-upgraded recalibration probe ([OP] decision 1, design §17): serve BASE + the v2 slice (fanout/pipeline/temporal/reldiv/pairwise/setops), both locked arms",
        "command": ["bash", "/outputs/ft_meta/jobs/b4cal_v2.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "wrapper: bucket_io preflight -> serve -> B4v2 sampled (seeds 42,137) + greedy -> ALWAYS push-dir results/b4cal_v2 (size-verified) -> readback; ~$0.90 ([OP] decision 1: (a) build v2 + recal, cleared by 'go' after the $0 gates)",
    },
    "bird_probe": {
        "image": IMAGE_SERVE,
        "flavor": FLAVOR,
        "timeout": "1h",
        "purpose": "BIRD dev-1106 stratified 60-item real-DB probe ([OP] Path D approval, design §20): serve BASE + the challenging/moderate/simple slice, both locked arms",
        "command": ["bash", "/outputs/ft_meta/jobs/bird_probe.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "wrapper: bucket_io preflight -> serve (--max-model-len 16384, documented deviation: max prompt 19,004 chars ~6.3k tokens; model native context 131,072) -> BIRD sampled (seeds 42,137) + greedy -> ALWAYS push-dir results/bird_probe (size-verified) -> readback; ~$0.70-0.90 ([OP]-cleared after the two $0 pre-launch checks)",
    },
    "b4cal_v3": {
        "image": IMAGE_SERVE,
        "flavor": FLAVOR,
        "timeout": "1h",
        "purpose": "B4 v3 ceiling-guard base measurement ([OP] packet item 3, design §20.4/§21): serve BASE + the wording-fixed v3 set, both locked arms",
        "command": ["bash", "/outputs/ft_meta/jobs/b4cal_v3.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "wrapper: bucket_io preflight -> serve -> v3 sampled (seeds 42,137) + greedy -> ALWAYS push-dir results/b4cal_v3 (size-verified) -> readback; ~$0.85 — the v3 guard's base number, kept OUT of the BIRD-only Stage-1 budget per [OP]'s '~$0.70-$0.90 60-item probe'",
    },
    "sft": {
        "image": IMAGE_TRAIN,
        "flavor": FLAVOR,
        "timeout": "6h",
        "purpose": "Stage-1 LoRA SFT, 1x H200 (§6 Stage 1; [OP] packet item 3)",
        "command": ["bash", "/outputs/ft_meta/jobs/sft.sh"],
        "env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/tmp/hf"},
        "notes": "WRAPPER LANDED (jobs/sft.sh + kit_overlay.lib.sh): kit overlay (clone source @ KIT_COMMIT -> /tmp/kit; commit + sha256 manifest + template pin verified; live-import proven — the image's own /workspace predates Muse Glimmer) -> bucket_io preflight -> in-container REAL-tokenizer length preflight (pipeline/sft_length_preflight.py; fail-fast > max_length 8192: the trainer DROPS an over-length row) -> sft.py from the kit root (batch 1 x accum 32 = effective 32; gradient_checkpointing explicit; save_steps 100 -> checkpoint-100 + the final checkpoint; output_dir /tmp/runs/sft1 NVMe) -> pipeline/sft_adapter_root.py puts the FINAL adapter at the run root (bon.sh/stage3.sh read the root; the kit never writes it) -> verified push-dir runs/sft1 + results/sft1 + readback. Exit 4 = pushed but stale adapter. Dataset = build_sft_dataset.py output staged at /outputs/ft_meta/data/train/sft_train.jsonl; kit staged at ft_meta/kit (pipeline/stage_kit.py)",
    },
    "bon": {
        "image": IMAGE_SERVE,
        "flavor": FLAVOR,
        "timeout": "150m",
        "purpose": "Stage-2 Base-Arm Best-of-N ([OP] pivot, Dec 6; design §23): N=8 samples from the BASE model at an 8,192-token cap on a difficulty-selected BIRD-train prompt set, locked-verifier scoring, complete + mixed groups only. --bon-set selects the set: 1 = the Dec 7 run (400 prompts, COMPLETE), 2 = the top-up (462 prompts; [OP] GO on Option 2, Dec 7)",
        "command": ["bash", "/outputs/ft_meta/jobs/bon.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "WRAPPER LANDED (jobs/bon.sh + pipeline/bon_sample.py), parameterised by BON_SET: preflight -> the staged prompt set checked against its MANIFEST -> resume a checkpoint if one exists -> serve BASE (no LoRA; --max-model-len 16384) -> bon_sample.py (N=8, T=0.7/top_p 0.95/top_k 20, seed 42+i, --max-tokens 8192, 32 workers; database bytes verified before the first call; locked verify_item scoring; COMPLETE + MIXED groups only, 1<=passes<=7 of 8) -> push the dataset under data/stage3 + results -> readback. Money guards: a rolling checkpoint pushed every 10 min (a dead job resumes and makes only the missing calls), a 2 h sampler wall budget, and the 150 m job timeout (worst case $12.50). SET 1 (data/stage3/prompts, items_bon_base.jsonl, 400 prompts): COMPLETE Dec 7 — job 6b16491edccc34da945c9a56, 3,904 running s ~= $5.42, 3,200 samples at 1.10 s each, 9 truncated, 70 mixed groups; results/stage2_bon + data/stage3/offline_grpo_mixed.jsonl. SET 2 (data/stage3/prompts2, items_bon_base2.jsonl, 462 prompts, zero item overlap with set 1): results/stage2_bon2 + data/stage3/offline_grpo_mixed_set2.jsonl. ESTIMATE for set 2 from set 1's MEASURED pace: 3,696 samples x 1.10 s + ~8 min of startup, verification and pushes ~= 77 min ~= $6.4, and ~= 80 mixed groups at set 1's measured 17.5% — estimates, not measurements.",
    },
    "stage3": {
        "image": IMAGE_TRAIN,
        "flavor": FLAVOR,
        "timeout": "150m",
        "purpose": "offline-GRPO LoRA directly on the BASE model, strict binary rewards (§6 Stage 3; [OP] pivot recipe of Dec 6)",
        "command": ["bash", "/outputs/ft_meta/jobs/stage3.sh"],
        "env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/tmp/hf"},
        "notes": "WRAPPER LANDED (jobs/stage3.sh + kit_overlay.lib.sh): kit overlay (clone source @ KIT_COMMIT; the image's own /workspace predates Muse Glimmer) -> preflight -> the MERGED dataset checked against its MANIFEST on CPU BEFORE any GPU time (sha256, the kit's row contract, and a yaml that agrees with the manifest's plan) -> offline.py from the kit root on the lane yaml AS IS (the BASE + a fresh LoRA; the KL reference is the base with its adapters disabled) on NVMe /tmp/runs/stage3, checkpoints pushed every 10 min -> verified pushes + the per-epoch held-out separation readback + peak-alloc readback. [OP] recipe: dapo, constant min_log_prob -3.0, kl_beta 0.015, accum 16, lr 1.5e-5, max_completion_length 8192; 2 epochs ([OP] Dec 7), save_steps = eval_steps = steps per epoch so each epoch boundary is a checkpoint. Rows rehearsed through offline.py's own data path (pipeline/rehearse_stage3_rows.py). ESTIMATE: [OP]'s audit (Dec 7) puts the run at ~95-125 min ~= $8-10 — Stage-1's measured 1,943 attended tok/s over rows about 2.5x longer, plus 2,464 adapters-off reference forwards, the chunked 202k-vocab head over long completions, two held-out eval passes and ~6 min of startup and pushes; exact throughput is UNKNOWN until step 1. The 150 m timeout caps $12.50 ([OP]: raising it from 2 h costs nothing if training finishes sooner and removes a late-epoch-2 kill). GATED: launched only on [OP]'s go (given Dec 7 on the merged manifest).",
    },
    "eval_sft1": {
        "image": IMAGE_SERVE,
        "flavor": FLAVOR,
        "timeout": "3h",
        "purpose": "PAIRED post-Stage-1 eval (design §22; [OP] decision 4 + endorsement of Dec 6): base + the Stage-1 LoRA at checkpoint-100 and checkpoint-200 in ONE serve job on bird_probe + the Spider ood_real probe + B4 v3, with base@8192 on bird as the no-truncation control and the to=self reasoning-collapse watch on every arm",
        "command": ["bash", "/outputs/ft_meta/jobs/eval_sft1.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "WRAPPER LANDED (jobs/eval_sft1.sh): preflight -> PULL runs/sft1 -> serve base with --enable-lora --max-lora-rank 64 --lora-modules sft100=checkpoint-100 sft200=checkpoint-200 (--max-model-len 16384) -> per dataset block: base, sft100, sft200 x {sampled seeds 42,137; greedy}, each SFT arm paired vs base per (item, seed), + base@8192 on bird_probe (17/120 sampled + 7/60 greedy base rows ended finish_reason=length at the locked 4096 cap) -> push after EVERY block. Every arm logs mean/median to=self reasoning TOKENS (exact), stub share, pass rate by reasoning tercile + sample traces (pipeline/reasoning_stats.py). 1,818 calls; EXPECTED ~$5-8 — an ESTIMATE from measured anchors (bird_probe: 120 base calls in ~488 s after health; b4cal_v2: 144 calls in ~431 s); the 3h timeout caps $15. LIVE-UNPROVEN until it runs: vLLM multi-LoRA with this adapter is the first live use of the locked serve shape (a startup failure costs ~3 min). GATED: launches only on [OP]'s go.",
    },
    "stage4_export": {
        "image": IMAGE_TRAIN,
        "flavor": FLAVOR,
        "timeout": "90m",
        "purpose": "Stage-4 merged full-weight export (design §7 fix 5 / V12; the lead seat's dispatch of Dec 7): merge ONE Stage-3 epoch LoRA (--checkpoint 77 | 154) into the base with PEFT, gate it on the model's own BoN rows, save in small shards, push",
        "command": ["bash", "/outputs/ft_meta/jobs/stage4_export.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "WRAPPER LANDED (jobs/stage4_export.sh + pipeline/merge_parity_export.py): preflight -> the pinned template and the merged BoN dataset checked by sha256 -> PULL runs/stage3/<checkpoint> -> the resolver names it complete, at the step asked for, on the pinned base revision -> merge_parity_export.py in the background under `wait` with TERM/INT/HUP traps: the base loaded with its own architecture class (MuseGlimmerForConditionalGeneration), the V12 gate = max |logit diff| over EVERY position and the whole vocabulary on up to 12 of the model's own rows (adapter forward before the merge, merged forward after; float32), <= 0.0014 -> PEFT's merge_and_unload -> save_pretrained(max_shard_size=4GB) + the base's tokenizer/processor/template/license files -> output allow-list (no trainer card, resume, optimizer or trainer state) and a 5 GiB shard gate -> the export RELOADED from disk as the architecture class (no missing / unexpected keys; one forward reproduces the merged logits; the export's own tokenizer renders the measured rows to the gate's token ids) -> export_manifest.json with every file's size and sha256. THE TEMPLATE: the export ships the pinned one the gate measured with (the kit wrote the same file into the Stage-3 checkpoint), not the base's own default; both are recorded. Gate passed: runs/merged_export, synced as exactly one export (--delete, that prefix only), then the bucket's own tree read back against the manifest (the size of every file; the bucket's xet_hash recorded). Gate failed: runs/merged_export_QUARANTINE_parity_failed and exit 1. An export assertion failed: the export is not pushed (rc 3). h200 has 3,000 GB of disk. ESTIMATE (not a measurement): model download + 24 forwards + merge + save + sha256 + a ~60 GB bucket push ~= 20-40 min ~= $1.7-3.3; the 90 m timeout caps $7.50. RAN ONCE — job `6b176d16ee3e16bc21b3e57e` (284 s, ≈$0.39, ERROR): the V12 gate FAILED on the real bf16 merge (max |dlogit| 6.89-10.62 on all 10 rows against 0.0014) and an export assertion refused the push (the base's two weight shards had been copied into the export; fixed, with a regression test). HELD FOR GOOD by the lead seat's decision of Dec 7: ship the adapter.",
    },
    "eval_grpo": {
        "image": IMAGE_SERVE,
        "flavor": FLAVOR,
        "timeout": "2h",
        "purpose": "PAIRED post-GRPO eval ([OP] pivot, Dec 6 + GO on Option 2, Dec 7; design §23/§24): base and BOTH Stage-3 epoch adapters (grpo_ep1, grpo_ep2) in ONE serve job on bird_probe + the Spider ood_real probe + B4 v3, every arm at the same 8,192-token cap, each adapter arm paired per (item, seed) against base",
        "command": ["bash", "/outputs/ft_meta/jobs/eval_grpo.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "WRAPPER LANDED (jobs/eval_grpo.sh): preflight -> PULL runs/stage3 -> sft_adapter_root.py --list names every complete checkpoint; BOTH epoch checkpoints are required (exit 3 otherwise) -> serve base with --enable-lora --max-lora-rank 64 --max-loras 2 --lora-modules grpo_ep1=<ckpt S> grpo_ep2=<ckpt 2S> (the serve shape eval_sft1 proved live; --max-model-len 16384) -> per dataset block: base, grpo_ep1, grpo_ep2 x {sampled seeds 42,137; greedy} at --max-tokens 8192 for EVERY arm (base@8192 = 0.442 / 0.433 on BIRD, 0 truncations, measured Dec 6) -> push after every block. Item-level paired pass delta with CI against base for each adapter arm + the reasoning watch on every arm; the ep2-vs-ep1 pairing is computed offline from the verdicts. 18 arms / 1,638 calls at --workers 32. ESTIMATE ~$3-3.5 at 32 workers, ~$5.00-5.80 at the CLI's default 16 ([OP]'s correction of Dec 7: the Dec 6 eval's 40 min came mostly from 71-token SFT stubs, while all three arms here keep ~1-2k-token reasoning; the BoN measured 0.98-1.10 s/call at 32 workers with 0 HTTP errors, but multi-LoRA 32-worker throughput is UNKNOWN until live); the 2 h timeout caps $10. GATED: HELD until Stage-3 is complete and [OP] gives the go.",
    },
    "eval_seed2026": {
        "image": IMAGE_SERVE,
        "flavor": FLAVOR,
        "timeout": "60m",
        "purpose": "THE THIRD SEED (the lead seat's dispatch of Dec 8): seed 2026 sampled, base vs grpo_ep2 (runs/stage3/checkpoint-154) on bird_probe + the Spider ood_real probe + B4 v3 under the eval_grpo serve line, so seeds 42, 137 and 2026 make the competition's three seeds; then, on the warm server, a live check of how vLLM 0.32.0 takes a LoRA adapter",
        "command": ["bash", "/outputs/ft_meta/jobs/eval_seed2026.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "WRAPPER LANDED (jobs/eval_seed2026.sh + pipeline/lora_serve_probe.py): preflight -> PULL runs/stage3 -> exactly two complete checkpoints, at steps 77 and 154 -> the eval_grpo serve line byte for byte with ONE environment addition, VLLM_ALLOW_RUNTIME_LORA_UPDATING=True (it only exposes POST /v1/load_lora_adapter; no generation setting changes) -> per dataset block: base, then grpo_ep2 paired against it, seed 2026 at temperature 0.7 / top-p 0.95 / top-k 20 and --max-tokens 8192 -> push after every block -> on the warm server, lora_serve_probe.py: /v1/models; a greedy completion on grpo_ep2; the adapter loaded again under the name ft_meta from its LOCAL directory and the same completion (identical text expected); a load with a repo id that is not a local path (vLLM 0.32.0 goes to the Hub for it, vllm/lora/utils.py:357-380 — the Hub's own error line lands in vllm.log and is excerpted); a load with an absolute path that does not exist (never sent to the Hub). The check is informational and cannot fail the job. 6 arms / 384 calls at --workers 32; a soft wall budget skips a block that would start after 40 min. ESTIMATE (not a measurement): eval_grpo's sampled BIRD arms took 242-296 s each, so ~25-35 min in all ~= $2.1-2.9; the 60 m timeout caps $5.00. RAN on the lead seat's dispatch of Dec 8 (operator-authorized spend): job `6b184b746c8590431152124a` (17 m 42 s, ≈$1.47, rc 0; six arms rc 0; healthy after ~240 s). Three seeds (42, 137, 2026): with seed 2026 added, the competition's three sampled seeds give BIRD dev +0.0333 [+0.0056, +0.0722] (80/180 → 86/180), Spider ood_real +0.0533 [+0.0067, +0.1067] (122/150 → 130/150; McNemar p = 0.039) and B4 v3 +0.0046 [+0.0000, +0.0139] (215/216 → 216/216); intervals exclude zero on BIRD dev, Spider ood_real. The live check: a LOCAL adapter directory loads under any name; a LoRA path that is not local is resolved as a Hub repo id (the server called the Hub API for the probe id); the probe's text comparison was vacuous (256-token cap) and is fixed, not re-run.",
    },
    "eval": {
        "image": IMAGE_SERVE,
        "flavor": FLAVOR,
        "timeout": "3h",
        "purpose": "serve base AND the merged submission in the SAME job, 3 seeds (§7) via jobs/eval.sh wrapper",
        "command": ["bash", "/outputs/ft_meta/jobs/eval.sh"],
        "env": {"HF_HOME": "/tmp/hf"},
        "notes": "submission ships MERGED full-weight (fix 5; V12 parity <= 0.0014 proven first); base measured under identical conditions in the same job (F13 §3); paired delta CIs via --baseline-verdicts",
    },
}


PLACEHOLDER_BUCKET = "<lane-bucket:V13>"


def build_job(stage: str, flavor_override: str | None, bucket: str | None, env_extra: dict | None = None) -> dict:
    spec = STAGES[stage]
    token = os.environ.get("HF_TOKEN")
    # [OP] audit blocker fix: the canary carries NO bucket volume — the
    # placeholder source would crash run_job. Non-canary stages use --bucket;
    # main() refuses the placeholder on --go.
    if stage == "canary":
        volumes: list[dict] = []
    else:
        # read_only=True ([AGY-2] FUSE incident pattern): jobs write to /tmp and
        # upload via the HF API; the mount is never written through FUSE.
        volumes = [
            {
                "type": "bucket",
                "source": bucket or PLACEHOLDER_BUCKET,
                "mount_path": "/outputs",
                "read_only": True,
            }
        ]
    return {
        "image": spec["image"],
        "flavor": flavor_override or spec.get("flavor", FLAVOR),
        "timeout": spec["timeout"],
        "command": spec["command"],
        "env": {**spec["env"], **(env_extra or {})},
        "volumes": volumes,
        "secrets": {"HF_TOKEN": "<redacted>" if token else "<MISSING: set HF_TOKEN>"},
    }


def _stage_wrapper(stage: str) -> str | None:
    """The jobs/<name>.sh wrapper a stage's command references, if any."""
    for part in STAGES[stage]["command"]:
        if isinstance(part, str) and part.startswith("/outputs/ft_meta/jobs/"):
            return part.rsplit("/", 1)[-1]
    return None


def _support_file_present(name: str) -> bool:
    """A support file is where its wrapper looks for it: jobs/ for *.sh, pipeline/ for *.py."""
    lane = Path(__file__).resolve().parent
    folder = "jobs" if name.endswith(".sh") else "pipeline"
    return (lane / folder / name).is_file()


def _clone_head() -> str | None:
    """The kit clone's HEAD, or None when git cannot answer (never a guess)."""
    import subprocess

    try:
        proc = subprocess.run(
            ["git", "-C", str(KIT_REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def _timeout_secs(text: str) -> int:
    """Seconds in a job timeout, as the Hub parses it (_jobs_api: a number, optionally ended by s/m/h/d)."""
    m = re.fullmatch(r"(\d+)([smhd]?)", text.strip())
    if not m:
        raise ValueError(f"unparseable timeout {text!r}")
    return int(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]


def _load_budget_guard(path: Path):
    """The team's budget_guard.py as a module, or None when it is not where this seat keeps it."""
    import importlib.util

    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("halo_budget_guard", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _reservation_id(stage: str, bon_set: int | None) -> str:
    """`ft-meta-<stage>`, suffixed `-setN` for a BoN set ([OP]: reserve("hf_jobs", "ft-meta-bon-set2", ...))."""
    return f"ft-meta-{stage}" + (f"-set{bon_set}" if stage == "bon" and bon_set is not None else "")


def _held_reservation(guard, ledger_path: Path, rid: str) -> dict | None:
    """The in-flight reservation with this id, if any — a read, through the guard's own loader."""
    for entry in guard.load_ledger(ledger_path)["providers"][BUDGET_PROVIDER].get("in_flight_reservations", []):
        if entry.get("reservation_id") == rid:
            return entry
    return None


def _namespace_of(url: str | None) -> str | None:
    """The job's namespace, read from the URL the Hub returned (https://huggingface.co/jobs/<namespace>/<id>)."""
    parts = (url or "").rstrip("/").split("/")
    return parts[-2] if len(parts) >= 2 else None


def _submit(job: dict, name: str):
    from huggingface_hub import Volume, run_job  # huggingface_hub>=1.8 (F16); venv has 2.5.0

    volumes = None
    if job["volumes"]:
        volumes = [
            Volume(type=v["type"], source=v["source"], mount_path=v["mount_path"], read_only=v.get("read_only"))
            for v in job["volumes"]
        ]
    return run_job(
        image=job["image"],
        command=job["command"],
        flavor=job["flavor"],
        timeout=job["timeout"],
        name=name,
        env=job["env"],
        secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
        volumes=volumes,
    )


def _inspect(job_id: str, namespace: str | None):
    from huggingface_hub import inspect_job

    return inspect_job(job_id=job_id, namespace=namespace)


def _cancel(job_id: str, namespace: str | None) -> None:
    from huggingface_hub import cancel_job

    cancel_job(job_id=job_id, namespace=namespace)


def _job_logs(job_id: str, namespace: str | None) -> list[str]:
    from huggingface_hub import fetch_job_logs

    return [line.rstrip("\r\n") for line in fetch_job_logs(job_id=job_id, namespace=namespace)]


def _reserve_with_retry(guard, rid: str, *, attempts: int = 3, **kwargs) -> dict:
    """The guard's reserve, retried: a failed call never saved (its temp file is removed), and a retry
    replaces the same id — so a ledger write that blips once neither loses the reservation nor duplicates it."""
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            return guard.reserve(BUDGET_PROVIDER, rid, **kwargs)
        except Exception as exc:  # noqa: BLE001 — reported below, the caller decides
            last = exc
            if attempt < attempts - 1:
                time.sleep(2)
    assert last is not None
    raise last


def watch(args) -> int:
    """Poll a submitted job to a terminal stage, save its final log, and RELEASE its reservation.

    A failed poll is one UNKNOWN reading, never an answer (a DNS failure on this workstation ended the
    first Set-1 watcher early, while the job was running); a terminal stage counts only from two
    consecutive readings. The released figure is the Hub's own `durations.running_secs`, and the release
    is the guard's `release` — never a ledger edit.
    """
    guard = _load_budget_guard(Path(args.budget_guard))
    if guard is None:
        print(f"REFUSING: the budget guard is not at {args.budget_guard} (pass --budget-guard)", file=sys.stderr)
        return 4
    ledger = Path(args.ledger) if args.ledger else guard.DEFAULT_LEDGER
    held = _held_reservation(guard, ledger, args.reservation)
    if held is None:
        print(f"NOTE: no in-flight reservation '{args.reservation}' in {ledger} — nothing to release; still watching job {args.job}")
    else:
        print(f"watching job {args.job} (reservation '{args.reservation}', job {held.get('job_id')}, worst case ${held.get('worst_case_usd')})")
    deadline = time.monotonic() + args.max_hours * 3600
    terminal_seen, errors, polls, info = 0, 0, 0, None
    while time.monotonic() < deadline:
        stage = None
        try:
            info = _inspect(args.job, args.namespace)
            polls += 1
            stage = str(info.status.stage)
        except Exception as exc:  # noqa: BLE001 — a failed poll is UNKNOWN, not terminal
            errors += 1
            terminal_seen = 0  # "terminal" means two consecutive READINGS: an unknown one breaks the run
            print(f"  poll failed: {type(exc).__name__} (UNKNOWN, not terminal; {errors} so far)", flush=True)
        if stage is not None:
            running = info.durations.running_secs if info.durations else None
            terminal_seen = terminal_seen + 1 if stage in TERMINAL_STAGES else 0
            print(f"  {time.strftime('%H:%M:%S')} {stage} running_secs={running}", flush=True)
            if terminal_seen >= 2:
                break
        time.sleep(args.poll_secs)
    if terminal_seen < 2 or info is None:
        print(
            f"WATCH ENDED WITHOUT TWO TERMINAL READINGS (job {args.job}; {errors} failed polls) — reservation "
            f"'{args.reservation}' is LEFT IN PLACE: release it by hand once the job's stage is known.",
            file=sys.stderr,
        )
        return 6
    stage = str(info.status.stage)
    running = info.durations.running_secs if info.durations else None
    message = info.status.message
    print(f"job {args.job}: {stage}" + (f" ({message})" if message else "") + f" | running_secs={running} | polls={polls} failed_polls={errors}")
    if args.log:
        lines = []
        try:
            lines = _job_logs(args.job, args.namespace)
        except Exception as exc:  # noqa: BLE001 — the log is a convenience; the release is the point
            print(f"the final log could not be fetched ({type(exc).__name__}: {exc})")
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        Path(args.log).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        print(f"final log: {args.log} ({len(lines)} lines)")
    if running is None:
        print("the Hub gave no running_secs — NOT releasing automatically; reconcile the figure by hand", file=sys.stderr)
        return 5
    status = "completed" if stage == "COMPLETED" else stage.lower()
    try:
        result = guard.release(
            BUDGET_PROVIDER,
            args.reservation,
            actual_wall_s=float(running),
            ledger_path=ledger,
            status=status,
            notes=f"job {args.job} {stage} (watch)",
        )
    except Exception as exc:  # noqa: BLE001 — the reservation must stay; say so
        print(f"RELEASE FAILED for '{args.reservation}' ({type(exc).__name__}: {exc}) — it is still in the ledger; release it by hand", file=sys.stderr)
        return 5
    if result.get("released"):
        headroom = result["headroom"]
        print(
            f"RELEASED '{args.reservation}': actual_wall_s={running} est_usd={result['est_usd']} | {BUDGET_PROVIDER} headroom: "
            f"base={headroom['base']} completed={headroom['completed']} reserved={headroom['reserved']} buffer={headroom['buffer']} "
            f"effective={headroom['effective']}"
        )
    else:
        print(f"nothing to release: no reservation '{args.reservation}' in {ledger}")
    if stage != "COMPLETED":
        return 1
    return 0 if result.get("released") else 5  # completed, but no ledger entry was closed: reconcile by hand


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=sorted(STAGES) + ["watch"], help="a stage to launch, or `watch` (poll a job to a terminal stage and release its reservation)")
    ap.add_argument("--go", action="store_true", help="actually submit the job (default: dry-run print)")
    ap.add_argument("--name", default=None, help="job name override")
    ap.add_argument("--flavor", default=None, help="flavor override (canary defaults to cpu-basic)")
    ap.add_argument("--bucket", default=None, help="private bucket source for the /outputs volume mount (required for non-canary stages with --go)")
    ap.add_argument("--bon-set", type=int, choices=(1, 2), default=None, help="bon only: which prompt set to sample (required with --go)")
    ap.add_argument("--checkpoint", type=int, choices=(77, 154), default=None, help="stage4_export only: which Stage-3 epoch to merge (required with --go)")
    ap.add_argument("--budget-guard", default=str(DEFAULT_BUDGET_GUARD), help="the team's budget_guard.py (protocol #6: every --go goes through it)")
    ap.add_argument("--ledger", default=None, help="BUDGET_LEDGER.json path (default: the guard's own)")
    ap.add_argument("--job", default=None, help="watch: the job id")
    ap.add_argument("--reservation", default=None, help="watch: the reservation id to release")
    ap.add_argument("--namespace", default=None, help="watch: the job's namespace (default: the token's own)")
    ap.add_argument("--log", default=None, help="watch: write the job's final log here (UTF-8)")
    ap.add_argument("--poll-secs", type=int, default=60)
    ap.add_argument("--max-hours", type=float, default=4.0, help="watch: give up after this long, leaving the reservation in place")
    args = ap.parse_args(argv)

    if args.stage == "watch":
        if not args.job or not args.reservation:
            print("watch requires --job <id> and --reservation <rid>", file=sys.stderr)
            return 2
        return watch(args)
    if args.checkpoint is not None and args.stage != "stage4_export":
        print(f"--checkpoint applies to the stage4_export stage only (got stage '{args.stage}')", file=sys.stderr)
        return 3
    if args.bon_set is not None and args.stage != "bon":
        print(f"--bon-set applies to the bon stage only (got stage '{args.stage}')", file=sys.stderr)
        return 3
    if args.job or args.reservation or args.log:
        print("--job / --reservation / --log belong to `watch`", file=sys.stderr)
        return 3

    # Wrapper-dependent stages stay BLOCKED until their jobs/<wrapper>.sh exists
    # in this clone ([OP] fix #1: sft/stage3/bon must not launch while the
    # NVMe + verified-push wrappers are missing — the raw commands used to point
    # --output_dir straight at the now read-only /outputs mount).
    if args.go:
        wrapper = _stage_wrapper(args.stage)
        if wrapper and not (Path(__file__).resolve().parent / "jobs" / wrapper).exists():
            print(
                f"'{args.stage}' stage is BLOCKED-ON: ft_meta/jobs/{wrapper} does not exist yet",
                file=sys.stderr,
            )
            return 3
        # A stage [OP] has HELD never launches, wrapper or not (v10).
        held = DEFERRED_STAGES.get(args.stage)
        if held:
            print(f"'{args.stage}' stage is {held}", file=sys.stderr)
            return 3
        # The files its wrapper sources or invokes must be in this clone too (v10).
        missing = [name for name in SUPPORT_FILES.get(args.stage, ()) if not _support_file_present(name)]
        if missing:
            print(
                f"'{args.stage}' stage is BLOCKED-ON: support files missing under ft_meta/jobs or ft_meta/pipeline: {missing}",
                file=sys.stderr,
            )
            return 3
        # Train stages run the clone's source; the wrappers pin the commit the lane was verified at (v10).
        if args.stage in TRAIN_STAGES:
            head = _clone_head()
            if head != KIT_COMMIT:
                print(
                    f"'{args.stage}' --go refused: kit clone HEAD is {head!r}; the train wrappers pin "
                    f"KIT_COMMIT {KIT_COMMIT} and verify the staged source against it. Re-verify the lane at "
                    f"the new commit and move both pins, or check out {KIT_COMMIT}.",
                    file=sys.stderr,
                )
                return 3

    if args.go and args.stage != "canary" and (not args.bucket or args.bucket == PLACEHOLDER_BUCKET):
        print(
            f"--go for non-canary stage '{args.stage}' requires --bucket <real private bucket> "
            f"(the placeholder {PLACEHOLDER_BUCKET!r} would crash run_job)",
            file=sys.stderr,
        )
        return 3

    if args.go and args.stage == "stage4_export" and args.checkpoint is None:
        print("'stage4_export' --go requires --checkpoint {77,154}: the Stage-3 epoch the ship-vs-pivot call named.", file=sys.stderr)
        return 3
    if args.go and args.stage == "bon" and args.bon_set is None:
        print(
            "'bon' --go requires --bon-set {1,2}. Set 1 (400 prompts) is COMPLETE (job 6b16491edccc34da945c9a56, "
            "results/stage2_bon): a rerun would only resume its finished checkpoint. Set 2 is the 462-prompt top-up.",
            file=sys.stderr,
        )
        return 3

    job = build_job(
        args.stage,
        args.flavor,
        args.bucket,
        env_extra={"BON_SET": str(args.bon_set)}
        if args.bon_set is not None
        else ({"STAGE4_CHECKPOINT": f"checkpoint-{args.checkpoint}"} if args.checkpoint is not None else None),
    )
    print(
        json.dumps(
            {"stage": args.stage, "purpose": STAGES[args.stage]["purpose"], "job": job},
            indent=1,
            sort_keys=True,
        )
    )
    print("notes:", STAGES[args.stage]["notes"])
    print(f"template staging (gated): stage {TEMPLATE_REPO_PATH} -> bucket {TEMPLATE_BUCKET_PATH} before any serve stage")
    if args.stage in TRAIN_STAGES:
        print(
            f"kit source: the job runs the clone @ {KIT_COMMIT} (staged at ft_meta/kit by pipeline/stage_kit.py; "
            f"jobs/kit_overlay.lib.sh verifies commit + sha256 manifest + template pin). Clone HEAD here: "
            f"{_clone_head() or '<git unavailable>'}. The image's own /workspace is v1.3.0 @ 14a6ce319 and is NOT what trains."
        )
    if args.stage in DEFERRED_STAGES:
        print(f"HELD: {DEFERRED_STAGES[args.stage]}")

    # The cloud budget gate (protocol #6). Read-only here, so a dry-run shows exactly what --go checks.
    timeout_s = _timeout_secs(job["timeout"])
    rid = _reservation_id(args.stage, args.bon_set)
    guard = _load_budget_guard(Path(args.budget_guard))
    ledger = Path(args.ledger) if args.ledger else (guard.DEFAULT_LEDGER if guard else None)
    budget_ok = False
    if guard is None:
        print(f"BUDGET: UNKNOWN — the team's budget guard is not at {args.budget_guard} (pass --budget-guard).")
    else:
        try:
            worst_case, headroom, after = guard.preflight_check(BUDGET_PROVIDER, job["flavor"], timeout_s, ledger_path=ledger)
            budget_ok = True
            print(
                "BUDGET_PREFLIGHT: "
                + json.dumps(
                    {
                        "reservation": rid,
                        "flavor": job["flavor"],
                        "timeout_s": timeout_s,
                        "worst_case_usd": worst_case,
                        "headroom": headroom,
                        "headroom_after": after,
                    },
                    sort_keys=True,
                )
            )
            held = _held_reservation(guard, ledger, rid)
            if held is not None:
                print(
                    f"RESERVATION CONFLICT: '{rid}' is already in flight for job {held.get('job_id')} (started "
                    f"{held.get('started_at_utc')}). Reserving again would drop that job's worst case from the ledger: "
                    f"release it first — watch --job {held.get('job_id')} --reservation {rid}."
                )
                budget_ok = False
        except guard.BudgetExceededError as exc:
            print(f"BUDGET PREFLIGHT REFUSED: {exc}", file=sys.stderr)
    if not args.go:
        print("DRY-RUN: nothing submitted. Re-run with --go after [OP] authorization (no spend without it).")
        return 0 if budget_ok else 4
    if not budget_ok:
        print("nothing submitted: the budget gate did not pass.", file=sys.stderr)
        return 4

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN missing; refusing to submit.", file=sys.stderr)
        return 2
    name = args.name or f"ft-meta-{args.stage}" + (f"-set{args.bon_set}" if args.stage == "bon" and args.bon_set is not None else "")
    command = " ".join(job["command"])
    submitted = _submit(job, name)
    print(f"submitted job id={submitted.id} url={submitted.url}")
    try:
        result = _reserve_with_retry(
            guard,
            rid,
            job_id=submitted.id,
            seat=SEAT,
            track=TRACK,
            flavor=job["flavor"],
            timeout_s=timeout_s,
            ledger_path=ledger,
            notes=f"{name}: {command} on {args.bucket}; {job['timeout']} cap",
        )
    except Exception as exc:  # noqa: BLE001 — the job is RUNNING and unreserved: the ledger must never under-state live spend
        namespace = _namespace_of(submitted.url)
        print(f"RESERVATION FAILED for the SUBMITTED job {submitted.id} ({type(exc).__name__}: {exc})", file=sys.stderr)
        try:
            _cancel(submitted.id, namespace)
            print(f"cancelled job {submitted.id} (namespace {namespace}).", file=sys.stderr)
        except Exception as cancel_exc:  # noqa: BLE001 — a running unreserved job is the thing to shout about
            print(
                f"CANCEL ALSO FAILED ({type(cancel_exc).__name__}: {cancel_exc}) — job {submitted.id} may still be RUNNING: "
                f"cancel it by hand and reconcile the ledger.",
                file=sys.stderr,
            )
        return 5
    after = result["headroom_after"]
    namespace = _namespace_of(submitted.url)
    print(
        f"RESERVED '{rid}' for job {submitted.id}: worst case ${result['entry']['worst_case_usd']} | {BUDGET_PROVIDER} headroom now: "
        f"base={after['base']} completed={after['completed']} reserved={after['reserved']} buffer={after['buffer']} effective={after['effective']}"
    )
    print(
        "the reservation is released on a terminal stage — run: "
        f"py {Path(__file__).name} watch --job {submitted.id} --reservation {rid}"
        + (f" --namespace {namespace}" if namespace else "")
        + " --log <path>"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
