"""ft-meta lane: Stage-4 export — merge the Stage-3 LoRA into the base, gate it (V12 a + b), write SMALL shards.

IN-CONTAINER script (HF Jobs, the train image: torch / transformers 5.24.1 / peft 0.22.0 — the halo venv has none of
them, so every heavy import lives inside main()).

    python3 merge_parity_export.py --base <hub id> --base-revision <rev> --adapter <checkpoint dir> --out <dir>
        --parity-rows <offline-GRPO jsonl> --template <pinned chat template>
        [--max-parity-rows 12] [--parity-token-budget 40000] [--tolerance 0.0014]
        [--max-shard-size 4GB] [--shard-limit-bytes 5368709120] [--report-dir <dir>]

What it does, in order:
  1. Loads the base with its OWN architecture class (the config's `architectures[0]`,
     MuseGlimmerForConditionalGeneration — transformers 5.x has no AutoModelForConditionalGeneration), in the
     config's dtype, and the adapter with PEFT (PeftModelForCausalLM for this checkpoint's CAUSAL_LM LoRA).
  2. THE V12 PARITY GATE (design V12 b), on the model's OWN rows: for each chosen Best-of-N group the prompt and one
     of the model's own completions are rendered with the pinned chat template; that one row (batch size 1) is
     forwarded through the ADAPTER-loaded model and, after the merge, through the MERGED model. The gate is the
     largest absolute logit difference over EVERY position and the whole vocabulary, per row, <= the tolerance.
     Reported beside it: the largest absolute change in the log-probability of the row's own tokens, and the share
     of positions whose top-1 token is the same.
  3. Merges with PEFT's own `merge_and_unload()` on the LoRA tuner.
  4. Saves in SMALL shards (`--max-shard-size`, default 4GB) and REFUSES to continue if any shard exceeds
     `--shard-limit-bytes` (default 5 GiB). Why: the public publisher copies this model through a `cpu-basic` job
     with about 50 GB of disk, one shard at a time, and the base itself ships as a 49.95 GB shard.
  5. Writes ONLY the model and the base's own tokenizer / processor / license files into the export — never a model
     card, never resume, optimizer or trainer state — and checks the output against an allow-list. The base's files
     are selected from a directory listing BY NAME, with one filter whether --base is a directory or a Hub id. (The
     first version trusted a Hub download's allow_patterns to filter the listing; in job 6b176d16ee3e16bc21b3e57e
     the cache's snapshot directory also held the base's two weight shards, and 59.55 GB of them were copied into the
     export before the assertions refused it. On the real base the selection is exactly LICENSE, chat_template.jinja,
     processor_config.json, tokenizer.json, tokenizer_config.json beside the three config files.) THE TEMPLATE: the
     export ships the one the gate
     measured with — the pinned `--template`, the template this model was trained and evaluated with (the kit wrote
     that same file into the Stage-3 checkpoint) — in place of the base's own default; both are recorded.
  6. V12 a — RELOADS the export from disk as the architecture class and checks it: no missing / unexpected /
     mismatched keys, one forward on the measured row reproduces the merged logits (within the tolerance), and the
     export's own tokenizer renders the measured rows to the token ids the gate used. A file set nobody reloaded
     is not a verified export.
  7. Writes `parity_report.json` and `export_manifest.json` (every output file with its size and sha256) to
     `--report-dir`. Exit 0 = gates passed and export written; 1 = parity failed (the export is still written, for a
     quarantine push); 2 = refused — usage, a missing input, or too few parity rows to measure (nothing is written);
     3 = an export assertion failed.

PEFT stores the adapter in float32 beside a bf16 base and the sum is cast back to bf16 on merge, so the merged
forward is not bit-identical to the adapter forward: that rounding is exactly what the gate measures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
from fnmatch import fnmatchcase
from pathlib import Path

# --- pure, locally testable ------------------------------------------------------

MODEL_FILES = ("config.json", "generation_config.json", "model.safetensors", "model.safetensors.index.json")
AUX_NAMES = (  # tokenizer / processor / template / license files transformers writes or the Hub base carries
    "LICENSE",
    "LICENSE.md",
    "chat_template.jinja",
    "chat_template.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.model",
    "merges.txt",
    "vocab.json",
    "vocab.txt",
    "preprocessor_config.json",
    "processor_config.json",
    "processor.json",
    "feature_extractor.json",
    "image_processor.json",
    "image_processing.json",
    "video_processor.json",
    "video_processing.json",
    "audio_processor.json",
    "audio_processing.json",
)
# A shard: `model-N-of-M.safetensors`, or the single `model.safetensors` save_pretrained writes when nothing is split.
SHARD = re.compile(r"^model(?:-(\d+)-of-(\d+))?\.safetensors$")
NEVER_IN_EXPORT = ("README.md", "trainer_state.json", "scheduler.pt", "optimizer.pt", "training_args.bin", "adapter_config.json", "adapter_model.safetensors")
# The base's own auxiliary files as the Hub snapshot's allow_patterns select them: never weights, never its card.
BASE_FILE_PATTERNS = ("*.json", "*.jinja", "*.txt", "LICENSE*", "*.model")


def is_allowed_export_file(name: str) -> bool:
    """True for a file a merged export may contain: the model's own files and the tokenizer / processor / template /
    license files."""
    return name in MODEL_FILES or name in AUX_NAMES or SHARD.match(name) is not None


def is_base_aux_file(name: str) -> bool:
    """True for a top-level base file matching the Hub snapshot's allow_patterns (the same filter, for a directory)."""
    return "/" not in name and any(fnmatchcase(name, pattern) for pattern in BASE_FILE_PATTERNS)


def select_base_aux_files(names: list[str]) -> list[str]:
    """The base's auxiliary files among a directory listing — tokenizer / processor / template / license files ONLY — by
    ONE filter, whether --base is a directory or a Hub id. The first version trusted the download's allow_patterns to
    filter the listing; on the real job (6b176d16ee3e16bc21b3e57e) the cache's snapshot directory also held the base's
    two weight shards, put there by the model load, and 59.55 GB of them were copied into the export before the export
    assertions refused it."""
    return sorted(name for name in names if is_base_aux_file(name))


def max_abs_diff(adapter_logits: list[list[float]], merged_logits: list[list[float]]) -> float:
    """Max absolute elementwise difference between two equal-shape logit lists."""
    if len(adapter_logits) != len(merged_logits):
        raise ValueError("shape mismatch: prompt count differs")
    worst = 0.0
    for a, b in zip(adapter_logits, merged_logits):
        if len(a) != len(b):
            raise ValueError("shape mismatch: vocab width differs")
        for x, y in zip(a, b):
            d = abs(x - y)
            if d > worst:
                worst = d
    return worst


def parity_verdict(per_row_max: list[float], tolerance: float) -> dict:
    """V12 verdict: every row's micro-batch within tolerance (<= tolerance passes)."""
    if not per_row_max:
        return {"pass": False, "reason": "no parity rows"}
    worst = max(per_row_max)
    over = [i for i, d in enumerate(per_row_max) if d > tolerance]
    return {
        "pass": not over,
        "worst_max_abs_logit_diff": worst,
        "tolerance": tolerance,
        "rows": len(per_row_max),
        "rows_over_tolerance": len(over),
        "reason": "ok" if not over else f"{len(over)} row(s) over tolerance",
    }


def summarize_diffs(diffs: list[float]) -> dict:
    return {"n": len(diffs), "max": max(diffs) if diffs else None, "p50": sorted(diffs)[len(diffs) // 2] if diffs else None}


def parity_messages(row: dict, k: int = 0) -> list[dict]:
    """The kit's offline-GRPO row (a user message + one assistant message carrying reasoning and answer) as chat messages."""
    prompt = row["prompt"]
    user = prompt[0] if isinstance(prompt, list) and prompt else {"role": "user", "content": str(prompt)}
    comp = row["completions"][k]
    assistant = comp[0] if isinstance(comp, list) and comp else {"role": "assistant", "content": str(comp)}
    return [
        {"role": "user", "content": user["content"]},
        {"role": "assistant", "content": assistant.get("content") or "", **({"reasoning_content": assistant["reasoning_content"]} if assistant.get("reasoning_content") else {})},
    ]


def row_length_chars(row: dict, k: int = 0) -> int:
    msgs = parity_messages(row, k)
    return sum(len(m["content"]) + len(m.get("reasoning_content") or "") for m in msgs)


def pick_parity_rows(rows: list[dict], n: int = 12, token_budget: int | None = None, tokens_of=None) -> list[int]:
    """Indices of `n` rows that span the length range, longest included; with a token budget, the longest are dropped
    (shortest-first among the longest) until the selection fits. Deterministic: no randomness, ties by index."""
    if not rows:
        return []
    order = sorted(range(len(rows)), key=lambda i: (row_length_chars(rows[i]), i))
    n = min(n, len(order))
    picks = [order[(i * (len(order) - 1)) // (n - 1)] for i in range(n)] if n > 1 else [order[-1]]
    picks = sorted(set(picks), key=lambda i: (row_length_chars(rows[i]), i))
    if token_budget is not None and tokens_of is not None:
        while len(picks) > 1 and sum(tokens_of(i) for i in picks) > token_budget:
            # keep the longest row (the point of the gate's length coverage) and the short end; drop the next-longest
            picks.pop(-2)
    return picks


def shard_report(sizes: dict[str, int], limit_bytes: int) -> dict:
    """Every `model-N-of-M.safetensors` (or the single `model.safetensors`) with its size; the gate is: at least one
    shard, none over the limit, and the shard numbering complete (N = 1..M for one M)."""
    shards = sorted((name, size) for name, size in sizes.items() if SHARD.match(name))
    numbered = []
    for name, _ in shards:
        m = SHARD.match(name)
        numbered.append((int(m.group(2) or 1), int(m.group(1) or 1)))  # (of, n): the single file is 1 of 1
    complete = bool(shards) and len({total for total, _ in numbered}) == 1 and sorted(n for _, n in numbered) == list(range(1, numbered[0][0] + 1))
    over = sorted(name for name, size in shards if size > limit_bytes)
    return {
        "shards": len(shards),
        "bytes": sum(size for _, size in shards),
        "largest_bytes": max((size for _, size in shards), default=0),
        "limit_bytes": limit_bytes,
        "numbering_complete": complete,
        "over_limit": over,
        "pass": bool(shards) and complete and not over,
    }


def index_lists_every_shard(index_present: bool, index_shards: list[str], shard_names: list[str]) -> bool:
    """An index must list exactly the shard files; a single shard needs no index."""
    return (not index_present and len(shard_names) == 1) or (index_present and sorted(set(index_shards)) == sorted(shard_names))


def stray_export_files(names: list[str]) -> list[str]:
    """Output files that are not model / tokenizer files — a trainer card, resume or optimizer state, anything else."""
    return sorted(name for name in names if not is_allowed_export_file(name) or name in NEVER_IN_EXPORT)


def config_differences(base_cfg: dict, export_cfg: dict, prefix: str = "") -> dict:
    """Leaves whose value differs between the base's config and the export's, by dotted path (a report field, not a gate)."""
    diffs = {}
    for key in sorted(set(base_cfg) | set(export_cfg)):
        a, b = base_cfg.get(key, "<absent>"), export_cfg.get(key, "<absent>")
        if isinstance(a, dict) and isinstance(b, dict):
            diffs.update(config_differences(a, b, prefix + key + "."))
        elif a != b:
            diffs[prefix + key] = {"base": a, "export": b}
    return diffs


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# --- in-container main ------------------------------------------------------------

CHUNK = 1024  # positions per comparison step: the float32 work is bounded by ~0.8 GB at the 202,048-wide vocabulary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="base model id (or a directory)")
    ap.add_argument("--base-revision", default=None)
    ap.add_argument("--adapter", required=True, help="LoRA adapter dir (adapter_config.json + weights)")
    ap.add_argument("--out", required=True, help="merged export dir (empty or absent)")
    ap.add_argument("--parity-rows", type=Path, default=None, help="the offline-GRPO jsonl the model was trained on (its own rows)")
    ap.add_argument("--template", type=Path, default=None, help="pinned chat template")
    ap.add_argument("--max-parity-rows", type=int, default=12)
    ap.add_argument("--parity-token-budget", type=int, default=40000, help="adapter logits are held in float32 host memory: ~0.8 MB a token")
    ap.add_argument("--tolerance", type=float, default=0.0014)
    ap.add_argument("--max-shard-size", default="4GB")
    ap.add_argument("--shard-limit-bytes", dest="shard_limit_bytes", type=int, default=5_368_709_120)
    ap.add_argument("--report-dir", type=Path, default=None, help="where parity_report.json / export_manifest.json go (default: --out's parent)")
    ap.add_argument("--merge-only", action="store_true", help="skip the parity gate (NOT for the submission export)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        print(f"REFUSED: --out {out} is not empty", file=sys.stderr)
        return 2
    if not args.merge_only and (args.parity_rows is None or not args.parity_rows.is_file()):
        print("the parity gate needs --parity-rows (the offline-GRPO jsonl)", file=sys.stderr)
        return 2
    if not Path(args.adapter, "adapter_config.json").is_file():
        print(f"REFUSED: no adapter_config.json under {args.adapter}", file=sys.stderr)
        return 2
    report_dir = args.report_dir or out.parent
    report_dir.mkdir(parents=True, exist_ok=True)

    import torch  # noqa: PLC0415  (container-only)
    import transformers  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoConfig, AutoTokenizer, PreTrainedModel  # noqa: PLC0415

    hub_kwargs = {"revision": args.base_revision} if args.base_revision else {}
    config = AutoConfig.from_pretrained(args.base, **hub_kwargs)
    architecture = (config.architectures or [None])[0]
    model_class = getattr(transformers, architecture, None) if architecture else None
    if not isinstance(model_class, type) or not issubclass(model_class, PreTrainedModel):
        print(f"REFUSED: {architecture!r} is not a transformers PreTrainedModel in transformers {transformers.__version__}", file=sys.stderr)
        return 2
    dtype = getattr(torch, str(getattr(config, "dtype", None) or "bfloat16").split(".")[-1])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def free() -> None:
        if device == "cuda":
            torch.cuda.empty_cache()

    print(f"loading {architecture} from {args.base}@{args.base_revision or 'main'} in {dtype} onto {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base, **hub_kwargs)
    if args.template:
        tokenizer.chat_template = args.template.read_text(encoding="utf-8")
    # No name is kept for the bare base model: it, the PeftModel's `.model` and the merged model are ONE object, and it
    # must be freeable with a single `del` before the export is reloaded from disk.
    peft_model = PeftModel.from_pretrained(model_class.from_pretrained(args.base, dtype=dtype, **hub_kwargs).to(device).eval(), args.adapter)
    peft_model.eval()
    print(f"adapter loaded: {args.adapter} ({type(peft_model).__name__}); merge_and_unload available: {hasattr(peft_model, 'merge_and_unload')}", flush=True)

    # --- the adapter side of the gate, BEFORE the merge (merging rewrites the base weights in place) ------------
    chosen: list[int] = []
    adapter_logits: list = []
    gate: dict = {"skipped": True}
    if not args.merge_only:
        rows = [json.loads(line) for line in args.parity_rows.open(encoding="utf-8") if line.strip()]

        def flat_ids(ids) -> list[int]:
            if not isinstance(ids, list):  # a BatchEncoding (transformers 5.x): take the one input-ids list
                ids = list(ids["input_ids"])
            flat = ids[0] if ids and isinstance(ids[0], list) else ids
            return [int(t) for t in flat]

        def render(i: int, tok=None) -> list[int]:
            return flat_ids((tok or tokenizer).apply_chat_template(parity_messages(rows[i]), tokenize=True, return_dict=False))

        cache: dict[int, int] = {}

        def tokens_of(i: int) -> int:
            if i not in cache:
                cache[i] = len(render(i))
            return cache[i]

        chosen = pick_parity_rows(rows, args.max_parity_rows, args.parity_token_budget, tokens_of)
        print(f"parity rows: {len(chosen)} of {len(rows)} groups, {sum(tokens_of(i) for i in chosen)} tokens: {[tokens_of(i) for i in chosen]}", flush=True)
        if len(chosen) < 2:
            print(f"REFUSED: the parity gate needs at least 2 rows; {len(chosen)} could be selected from {args.parity_rows}", file=sys.stderr)
            return 2  # before the merge: an export nobody measured is not written
        for n, i in enumerate(chosen, 1):
            ids = torch.tensor([render(i)], dtype=torch.long, device=device)
            with torch.no_grad():
                logits = peft_model(input_ids=ids, use_cache=False).logits[0]
            if logits.shape[0] != ids.shape[1]:
                raise SystemExit(f"row {n}: {ids.shape[1]} input tokens but {logits.shape[0]} logit positions")
            adapter_logits.append(logits.detach().float().cpu())  # float32 in host memory: compared exactly, after the merge
            del logits
            free()
            print(f"  adapter forward {n}/{len(chosen)}: {ids.shape[1]} tokens", flush=True)

    # --- the merge -------------------------------------------------------------------------------------
    merged = peft_model.merge_and_unload()
    merged.eval()
    del peft_model  # the wrapper still points at the merged model
    print(f"merged: {type(merged).__name__}; adapters left on the model: {sum(1 for name, _ in merged.named_modules() if 'lora' in name)}", flush=True)

    # --- the merged side of the gate ---------------------------------------------------------------------
    last_ids = None
    last_merged_logits = None
    if not args.merge_only:

        def compare(m, ref, ids) -> tuple[float, float, float]:
            """(max |logit diff| over every position and the whole vocabulary; max |log-prob diff| of the row's own tokens;
            the share of positions with the same top-1 token). `m`: the merged logits [T, V] on the device, the model's
            dtype; `ref`: the adapter logits [T, V] in float32 on the host. Position by position along the sequence."""
            worst_logit, worst_logprob, same_top1 = 0.0, 0.0, 0
            targets = ids[0, 1:]
            for s in range(0, m.shape[0], CHUNK):
                e = min(s + CHUNK, m.shape[0])
                mf = m[s:e].float()
                rf = ref[s:e].to(mf.device)
                worst_logit = max(worst_logit, float((mf - rf).abs().max()))
                same_top1 += int((mf.argmax(dim=-1) == rf.argmax(dim=-1)).sum())
                e1 = min(e, m.shape[0] - 1)  # logits[i] predicts ids[i + 1]: the last position has no target
                if s < e1:
                    lp_m = torch.log_softmax(mf[: e1 - s], dim=-1).gather(1, targets[s:e1][:, None]).squeeze(1)
                    lp_r = torch.log_softmax(rf[: e1 - s], dim=-1).gather(1, targets[s:e1][:, None]).squeeze(1)
                    worst_logprob = max(worst_logprob, float((lp_m - lp_r).abs().max()))
                del mf, rf
            return worst_logit, worst_logprob, same_top1 / m.shape[0]

        per_row_max: list[float] = []
        per_row_logprob: list[float] = []
        per_row_top1: list[float] = []
        for n, i in enumerate(chosen, 1):
            ids = torch.tensor([render(i)], dtype=torch.long, device=device)
            with torch.no_grad():
                m = merged(input_ids=ids, use_cache=False).logits[0]
            d_logit, d_logprob, top1 = compare(m, adapter_logits[n - 1], ids)
            per_row_max.append(d_logit)
            per_row_logprob.append(d_logprob)
            per_row_top1.append(top1)
            if n == len(chosen):  # the longest chosen row: kept (on the host) for the reload check below
                last_ids, last_merged_logits = ids, m.detach().to("cpu")
            del m
            adapter_logits[n - 1] = None
            free()
            print(f"  merged forward {n}/{len(chosen)}: max |dlogit| {d_logit:.6f} | max |dlogprob| of the row's own tokens {d_logprob:.6f} | same top-1 {top1:.6f}", flush=True)
        over = [chosen[k] for k, d in enumerate(per_row_max) if d > args.tolerance]
        gate = dict(parity_verdict(per_row_max, args.tolerance), rows_over_tolerance_indices=over)
        gate["worst_max_abs_logprob_diff_own_tokens"] = max(per_row_logprob) if per_row_logprob else None
        gate["lowest_top1_agreement"] = min(per_row_top1) if per_row_top1 else None
        gate["rows"] = len(chosen)
        gate["tokens"] = [int(tokens_of(i)) for i in chosen]
        gate["per_row_max_abs_logit_diff"] = [round(d, 8) for d in per_row_max]
        gate["per_row_max_abs_logprob_diff"] = [round(d, 8) for d in per_row_logprob]
        gate["per_row_top1_agreement"] = [round(d, 8) for d in per_row_top1]
        print("V12_PARITY " + json.dumps({k: gate.get(k) for k in ("pass", "worst_max_abs_logit_diff", "tolerance", "rows", "rows_over_tolerance", "worst_max_abs_logprob_diff_own_tokens", "lowest_top1_agreement")}, sort_keys=True), flush=True)

    # --- save in small shards + the base's own auxiliary files -------------------------------------------
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out, max_shard_size=args.max_shard_size)
    aux: list[Path]
    if Path(args.base).is_dir():
        folder = Path(args.base)
    else:
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        folder = Path(snapshot_download(args.base, revision=args.base_revision, allow_patterns=list(BASE_FILE_PATTERNS)))
    aux = [folder / name for name in select_base_aux_files(os.listdir(folder)) if (folder / name).is_file()]
    copied = []
    for src in aux:
        if src.name in ("config.json", "generation_config.json", "model.safetensors.index.json"):
            continue  # save_pretrained wrote these
        if SHARD.match(src.name):
            continue  # weights never come from the base's folder (the filter above already excludes them)
        dst = out / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
            copied.append(src.name)
    base_own_template = next((p for p in aux if p.name == "chat_template.jinja"), None)
    template_record = {
        "file": "chat_template.jinja",
        "source": "the base's own template (none given)",
        "sha256": None,
        "bytes": None,
        "base_own_sha256": sha256_file(base_own_template) if base_own_template else None,
        "base_own_bytes": base_own_template.stat().st_size if base_own_template else None,
    }
    if args.template is not None:
        # The export ships the template the gate measured with — the pinned one this model was trained and evaluated
        # with (the kit wrote this same file into the Stage-3 checkpoint) — not the base's own default.
        shutil.copy2(args.template, out / "chat_template.jinja")
        template_record.update(source="the pinned --template, the one the gate measured with", sha256=sha256_file(args.template), bytes=args.template.stat().st_size)
        if "chat_template.jinja" in copied:
            copied.remove("chat_template.jinja")
    del merged
    free()

    # --- the export assertions: files -----------------------------------------------------------------------
    names = sorted(p.name for p in out.iterdir() if p.is_file())
    nested = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p.parent != out)
    strays = stray_export_files(names)
    shards = shard_report({p.name: p.stat().st_size for p in out.iterdir() if p.is_file()}, args.shard_limit_bytes)
    shard_names = sorted(n for n in names if SHARD.match(n))
    index_path = out / "model.safetensors.index.json"
    index_shards = sorted(set(json.loads(index_path.read_text(encoding="utf-8"))["weight_map"].values())) if index_path.is_file() else []
    forbidden = sorted(strays) + nested
    assertions = {
        "only_model_and_tokenizer_files": not forbidden,
        "shards_small_and_complete": shards["pass"],
        "index_lists_every_shard": index_lists_every_shard(index_path.is_file(), index_shards, shard_names),
        "no_trainer_card": "README.md" not in names,
        "no_training_sidecars": not any(n in names for n in NEVER_IN_EXPORT if n != "README.md"),
    }
    print("EXPORT_ASSERTIONS " + json.dumps({"shards": shards, "files": len(names), "forbidden": forbidden, "copied_from_base": copied, "shard_names": shard_names, **{k: bool(v) for k, v in assertions.items()}}, sort_keys=True), flush=True)

    # --- V12 a: reload the export from disk ------------------------------------------------------------------
    # The base's and the export's config side by side (reported, not gated: the export should differ from the base
    # repo in its weights only).
    config_vs_base = {}
    for name in ("config.json", "generation_config.json"):
        base_file = next((p for p in aux if p.name == name), None)
        if base_file is not None:
            config_vs_base[name] = config_differences(json.loads(base_file.read_text(encoding="utf-8")), json.loads((out / name).read_text(encoding="utf-8")))
    reload_check: dict = {"skipped": "a file-level assertion failed"}
    if all(assertions.values()):
        reloaded, loading_info = model_class.from_pretrained(out, dtype=dtype, output_loading_info=True)
        bad = {k: v for k, v in loading_info.items() if isinstance(v, (list, tuple, dict)) and len(v)}
        reload_check = {"missing_keys": len(loading_info.get("missing_keys", [])), "unexpected_keys": len(loading_info.get("unexpected_keys", [])), "other_nonempty": {k: len(v) for k, v in bad.items() if k not in ("missing_keys", "unexpected_keys")}, "max_abs_logit_diff_vs_merged": None}
        if not args.merge_only:
            reloaded.to(device).eval()
            with torch.no_grad():
                r = reloaded(input_ids=last_ids, use_cache=False).logits[0]
            worst = 0.0
            for s in range(0, r.shape[0], CHUNK):  # r is on the device; the kept merged logits are on the host
                worst = max(worst, float((r[s : s + CHUNK].float() - last_merged_logits[s : s + CHUNK].to(r.device).float()).abs().max()))
            reload_check["max_abs_logit_diff_vs_merged"] = worst
            reload_check["tokens"] = int(last_ids.shape[1])
            del r
            # the export's OWN tokenizer and template must render the measured rows to the token ids the gate used
            export_tokenizer = AutoTokenizer.from_pretrained(out)
            differently = [chosen[k] for k in range(len(chosen)) if render(chosen[k], export_tokenizer) != render(chosen[k])]
            reload_check["gate_rows_the_export_renders_differently"] = differently
            assertions["export_template_matches_gate"] = not differently
        del reloaded
        free()
        assertions["export_reloads_cleanly"] = not bad and (args.merge_only or reload_check["max_abs_logit_diff_vs_merged"] <= args.tolerance)
    print("RELOAD_CHECK " + json.dumps(reload_check, sort_keys=True), flush=True)

    # --- the reports ------------------------------------------------------------------------------------------
    manifest = {
        "base": args.base,
        "base_revision": args.base_revision,
        "architecture": architecture,
        "dtype": str(dtype).split(".")[-1],
        "adapter_dir": str(args.adapter),
        "adapter_config_sha256": sha256_file(Path(args.adapter, "adapter_config.json")),
        "adapter_weights": {p.name: {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in sorted(Path(args.adapter).glob("adapter_model*.safetensors"))},
        "max_shard_size": args.max_shard_size,
        "shard_limit_bytes": args.shard_limit_bytes,
        "shards": shards,
        "files": {p.relative_to(out).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in sorted(out.rglob("*")) if p.is_file()},
        "total_bytes": sum(p.stat().st_size for p in out.rglob("*") if p.is_file()),
        "copied_from_base": copied,
        "chat_template": template_record,
        "assertions": {k: bool(v) for k, v in assertions.items()},
    }
    (report_dir / "export_manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n")
    report = {
        "mode": "merge+parity" if not args.merge_only else "merge-only",
        "out": str(out),
        "tolerance": args.tolerance,
        "parity": gate,
        "shards": shards,
        "reload_check": reload_check,
        "config_vs_base": config_vs_base,
        "chat_template": template_record,
        "assertions": {k: bool(v) for k, v in assertions.items()},
    }
    (report_dir / "parity_report.json").write_text(json.dumps(report, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"reports: {report_dir / 'parity_report.json'} , {report_dir / 'export_manifest.json'}", flush=True)
    if not all(assertions.values()):
        print("EXPORT REFUSED: an export assertion failed — nothing here is safe to publish", file=sys.stderr)
        return 3
    if not args.merge_only and not gate["pass"]:
        print(f"V12 PARITY FAILED: worst {gate['worst_max_abs_logit_diff']} over the tolerance {args.tolerance}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
