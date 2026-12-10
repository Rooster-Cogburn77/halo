#!/usr/bin/env python3
"""Standalone HF Storage Bucket backup & SHA-256 eval manifest writer for ft-gpt-oss.

Invoked directly inside halo:hopper-1.3.0 with zero stdin heredoc dependency:
  python3 /workspace/ft_gpt_oss/bucket_backup.py --bucket RoosterCogburn77/halo-ft-gpt-oss --scratch /tmp/ft_gpt_oss

Exact Stage 6D/6E ordering invariant:
  1. Write SHA-256 MANIFEST.json across <scratch>/eval/
  2. Upload runs/arm_b_merged, runs/arm_b_adapter, runs/arm_a_adapter, runs/sft_adapter, eval, data
     to private HF bucket and verify every remote file size via list_bucket_tree()
  3. Write <scratch>/eval/BUCKET_BACKUP_RECEIPT.json
  4. Refresh <scratch>/eval/MANIFEST.json (now includes BUCKET_BACKUP_RECEIPT.json)
  5. Re-sync <scratch>/eval -> hf://buckets/<bucket>/eval and verify BOTH MANIFEST.json and
     BUCKET_BACKUP_RECEIPT.json remote byte sizes match locally!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
from typing import Any

UPLOAD_SPECS = (
    ("arm_b_merged", "runs/arm_b_merged"),
    ("grpo_arm_b_wc_guarded", "runs/arm_b_adapter"),
    ("grpo_arm_a_verifier", "runs/arm_a_adapter"),
    ("sft_lora", "runs/sft_adapter"),
    ("eval", "eval"),
    ("data", "data"),
)


def write_eval_manifest(eval_dir: pathlib.Path) -> dict[str, dict[str, Any]]:
    if not eval_dir.is_dir():
        raise RuntimeError(f"Missing eval directory: {eval_dir}")
    man: dict[str, dict[str, Any]] = {}
    for p in sorted(eval_dir.iterdir()):
        if p.is_file() and p.name != "MANIFEST.json":
            raw = p.read_bytes()
            man[p.name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    if not man:
        raise RuntimeError(f"No eval artifacts found in {eval_dir}")
    (eval_dir / "MANIFEST.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8", newline="\n")
    return man


def _remote_prefix_sizes(api: Any, bucket_id: str, prefix: str) -> dict[str, int]:
    head = f"{prefix.strip('/')}/"
    remote: dict[str, int] = {}
    for it in api.list_bucket_tree(bucket_id, prefix=prefix.strip("/"), recursive=True):
        if getattr(it, "type", "") != "file":
            continue
        fp = str(getattr(it, "path", "")).lstrip("/")
        if fp.startswith(head):
            remote[fp[len(head) :]] = int(getattr(it, "size", -1))
    return remote


def _sync_and_verify_dir(api: Any, bucket_id: str, local_dir: pathlib.Path, prefix: str) -> dict[str, int]:
    if not local_dir.is_dir():
        raise RuntimeError(f"Missing upload dir: {local_dir}")
    local_map = {
        p.relative_to(local_dir).as_posix(): p.stat().st_size
        for p in sorted(local_dir.rglob("*"))
        if p.is_file()
    }
    if not local_map:
        raise RuntimeError(f"Refusing to upload empty directory: {local_dir}")
    api.sync_bucket(str(local_dir), f"hf://buckets/{bucket_id}/{prefix}", quiet=True)
    remote = _remote_prefix_sizes(api, bucket_id, prefix)
    bad = [f"{rel}: local={sz} remote={remote.get(rel)}" for rel, sz in local_map.items() if remote.get(rel) != sz]
    if bad:
        raise RuntimeError(f"HF bucket verify mismatch under {prefix}: {bad[:10]}")
    return {"files": len(local_map), "bytes": sum(local_map.values())}


def backup_to_hf_bucket(
    bucket_id: str,
    scratch_dir: pathlib.Path,
    *,
    api: Any = None,
    token: str | None = None,
) -> dict[str, Any]:
    eval_dir = scratch_dir / "eval"
    # Step 1: Write initial MANIFEST.json across eval/ BEFORE initial upload
    write_eval_manifest(eval_dir)

    if api is None:
        from huggingface_hub import HfApi

        tok = (token or os.environ.get("HF_TOKEN") or "").strip()
        if not tok:
            raise RuntimeError("HF_TOKEN missing for private HF bucket backup")
        api = HfApi(token=tok)

    try:
        api.create_bucket(bucket_id, private=True, exist_ok=True)
    except TypeError:
        api.create_bucket(bucket_id.split("/")[-1], private=True, exist_ok=True)

    # Step 2: Upload all 6 directories and verify every file's byte size remotely
    receipt: dict[str, Any] = {"bucket": bucket_id, "prefixes": {}}
    for rel_dir, prefix in UPLOAD_SPECS:
        if rel_dir == "arm_b_merged" and not (scratch_dir / rel_dir).is_dir():
            receipt["prefixes"][prefix] = {"skipped": True, "reason": "option_d_single_adapter"}
            continue
        info = _sync_and_verify_dir(api, bucket_id, scratch_dir / rel_dir, prefix)
        receipt["prefixes"][prefix] = info
        print(f"[BUCKET_PUSH_OK] {bucket_id}/{prefix} files={info['files']} bytes={info['bytes']}", flush=True)

    # Step 3: Write BUCKET_BACKUP_RECEIPT.json into eval/
    receipt_p = eval_dir / "BUCKET_BACKUP_RECEIPT.json"
    receipt_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")

    # Step 4: Refresh eval/MANIFEST.json so it hashes BUCKET_BACKUP_RECEIPT.json too
    final_man = write_eval_manifest(eval_dir)

    # Step 5: Re-sync eval/ to bucket and explicitly verify MANIFEST.json + BUCKET_BACKUP_RECEIPT.json
    eval_sync = _sync_and_verify_dir(api, bucket_id, eval_dir, "eval")
    remote_eval = _remote_prefix_sizes(api, bucket_id, "eval")
    for must_have in ("MANIFEST.json", "BUCKET_BACKUP_RECEIPT.json"):
        local_sz = (eval_dir / must_have).stat().st_size
        if remote_eval.get(must_have) != local_sz:
            raise RuntimeError(
                f"Remote eval/{must_have} size mismatch: local={local_sz} remote={remote_eval.get(must_have)}"
            )

    receipt["prefixes"]["eval"] = eval_sync
    receipt["manifest_files"] = len(final_man)
    print(f"[BUCKET_FINAL_EVAL_SYNC_OK] {bucket_id}/eval files={eval_sync['files']} manifest_entries={len(final_man)}", flush=True)
    return receipt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default="/tmp/ft_gpt_oss")
    ap.add_argument("--bucket", default=os.environ.get("HF_BUCKET", "RoosterCogburn77/halo-ft-gpt-oss"))
    ap.add_argument("--manifest-only", action="store_true", help="Only write eval/MANIFEST.json without uploading")
    args = ap.parse_args(argv)

    scratch = pathlib.Path(args.scratch)
    if args.manifest_only:
        man = write_eval_manifest(scratch / "eval")
        print(json.dumps({"mode": "manifest_only", "files": len(man)}))
        return 0

    rec = backup_to_hf_bucket(args.bucket, scratch)
    print(json.dumps(rec, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
