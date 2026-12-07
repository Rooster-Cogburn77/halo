"""Synchronous HF Storage Bucket I/O + checkpoint weight_map verification.

Replaces unsafe direct writes onto the /outputs hf-mount FUSE mount (which silently dropped
os.replace renames and shards 2-13 during Stage 0B). All jobs write to local NVMe (/tmp/...)
and synchronously commit/pull/delete via HfApi bucket methods before exiting.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any


def _resolve_bucket(bucket_arg: str | None) -> str:
    b = (bucket_arg or os.environ.get("FT_NEMOTRON_BUCKET") or "").strip()
    if not b or "<" in b:
        raise SystemExit("ERROR: bucket not specified (pass --bucket or set FT_NEMOTRON_BUCKET)")
    return b


def _make_api() -> Any:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("ERROR: HF_TOKEN missing in environment")
    return HfApi(token=token)


def _norm_prefix(prefix: str) -> str:
    return prefix.strip().strip("/")


def _remote_file_map(api: Any, bucket_id: str, prefix: str) -> dict[str, int]:
    """Return {relative_posix_path_under_prefix: size_bytes} for all files under prefix."""
    p = _norm_prefix(prefix)
    head = f"{p}/" if p else ""
    out: dict[str, int] = {}
    try:
        items = list(api.list_bucket_tree(bucket_id, prefix=p or None, recursive=True))
    except Exception:
        return out
    for it in items:
        if getattr(it, "type", "") != "file":
            continue
        full = str(getattr(it, "path", "")).lstrip("/")
        size = int(getattr(it, "size", -1))
        if head and full.startswith(head):
            rel = full[len(head) :]
        elif not head:
            rel = full
        else:
            continue
        out[rel] = size
    return out


def verify_checkpoint_files(local_dir: Path, remote_sizes: dict[str, int] | None = None) -> dict[str, Any]:
    """Verify config.json, model.safetensors.index.json, and every shard in weight_map."""
    cfg_path = local_dir / "config.json"
    idx_path = local_dir / "model.safetensors.index.json"
    if not cfg_path.is_file() or cfg_path.stat().st_size == 0:
        raise RuntimeError(f"Checkpoint missing/empty config.json in {local_dir}")
    if not idx_path.is_file() or idx_path.stat().st_size == 0:
        raise RuntimeError(f"Checkpoint missing/empty model.safetensors.index.json in {local_dir}")

    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map = idx.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise RuntimeError(f"Invalid/empty weight_map in {idx_path}")

    shards = sorted(set(str(v) for v in weight_map.values()))
    required = ["config.json", "model.safetensors.index.json", *shards]
    total_bytes = 0
    for rel in required:
        fp = local_dir / rel
        if not fp.is_file() or fp.stat().st_size <= 0:
            raise RuntimeError(f"Missing or empty checkpoint file: {fp}")
        sz = fp.stat().st_size
        total_bytes += sz
        if remote_sizes is not None:
            r_sz = remote_sizes.get(rel)
            if r_sz != sz:
                raise RuntimeError(
                    f"Bucket size mismatch for {rel}: local={sz} vs remote={r_sz}"
                )

    bad_local = [p.name for p in local_dir.glob("model-streaming-*.safetensors")]
    if bad_local:
        raise RuntimeError(f"Leftover unrenamed streaming shards locally: {bad_local}")
    if remote_sizes is not None:
        bad_remote = [k for k in remote_sizes if "model-streaming-" in k]
        if bad_remote:
            raise RuntimeError(f"Leftover unrenamed streaming shards in bucket: {bad_remote}")

    return {
        "verified_checkpoint": True,
        "num_shards": len(shards),
        "num_tensors": len(weight_map),
        "required_bytes": total_bytes,
    }


def cmd_push_dir(args: argparse.Namespace) -> int:
    local_dir = Path(args.local).resolve()
    if not local_dir.is_dir():
        raise SystemExit(f"ERROR: local dir does not exist: {local_dir}")
    bucket_id = _resolve_bucket(args.bucket)
    prefix = _norm_prefix(args.prefix)
    api = _make_api()

    local_files = {
        p.relative_to(local_dir).as_posix(): p.stat().st_size
        for p in sorted(local_dir.rglob("*"))
        if p.is_file()
    }
    if not local_files:
        raise SystemExit(f"ERROR: refusing to push empty directory: {local_dir}")

    dest_uri = f"hf://buckets/{bucket_id}/{prefix}" if prefix else f"hf://buckets/{bucket_id}"
    plan = api.sync_bucket(str(local_dir), dest_uri, delete=args.delete, quiet=False)
    remote = _remote_file_map(api, bucket_id, prefix)

    mismatches: list[str] = []
    for rel, sz in local_files.items():
        if remote.get(rel) != sz:
            mismatches.append(f"{rel}: local={sz} remote={remote.get(rel)}")
    if mismatches:
        raise RuntimeError(f"Post-sync verification failed ({len(mismatches)} mismatches): {mismatches[:10]}")

    summary: dict[str, Any] = {
        "action": "push-dir",
        "bucket": bucket_id,
        "prefix": prefix,
        "local_files": len(local_files),
        "local_bytes": sum(local_files.values()),
        "sync_summary": plan.summary() if hasattr(plan, "summary") else str(plan),
    }
    if args.verify_checkpoint:
        summary["checkpoint"] = verify_checkpoint_files(local_dir, remote_sizes=remote)
    print("BUCKET_PUSH_OK:", json.dumps(summary, sort_keys=True), flush=True)
    return 0


def cmd_pull_dir(args: argparse.Namespace) -> int:
    local_dir = Path(args.local).resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    bucket_id = _resolve_bucket(args.bucket)
    prefix = _norm_prefix(args.prefix)
    api = _make_api()

    remote = _remote_file_map(api, bucket_id, prefix)
    if not remote:
        raise SystemExit(f"ERROR: remote prefix hf://buckets/{bucket_id}/{prefix} is empty or missing")

    src_uri = f"hf://buckets/{bucket_id}/{prefix}" if prefix else f"hf://buckets/{bucket_id}"
    plan = api.sync_bucket(src_uri, str(local_dir), quiet=False)

    mismatches: list[str] = []
    for rel, r_sz in remote.items():
        fp = local_dir / rel
        if not fp.is_file() or fp.stat().st_size != r_sz:
            mismatches.append(f"{rel}: remote={r_sz} local={fp.stat().st_size if fp.is_file() else None}")
    if mismatches:
        raise RuntimeError(f"Post-pull verification failed ({len(mismatches)} mismatches): {mismatches[:10]}")

    summary: dict[str, Any] = {
        "action": "pull-dir",
        "bucket": bucket_id,
        "prefix": prefix,
        "files": len(remote),
        "bytes": sum(remote.values()),
        "sync_summary": plan.summary() if hasattr(plan, "summary") else str(plan),
    }
    if args.verify_checkpoint:
        summary["checkpoint"] = verify_checkpoint_files(local_dir, remote_sizes=remote)
    print("BUCKET_PULL_OK:", json.dumps(summary, sort_keys=True), flush=True)
    return 0


def cmd_rm_prefix(args: argparse.Namespace) -> int:
    bucket_id = _resolve_bucket(args.bucket)
    prefix = _norm_prefix(args.prefix)
    if not prefix:
        raise SystemExit("ERROR: refusing to rm-prefix with empty prefix")
    api = _make_api()
    items = list(api.list_bucket_tree(bucket_id, prefix=prefix, recursive=True))
    file_paths = sorted(
        str(getattr(it, "path", "")).lstrip("/")
        for it in items
        if getattr(it, "type", "") == "file"
    )
    if file_paths:
        api.batch_bucket_files(bucket_id, delete=file_paths)
    after = _remote_file_map(api, bucket_id, prefix)
    if after:
        raise RuntimeError(f"rm-prefix left {len(after)} files under {prefix}: {sorted(after)[:10]}")
    print(
        "BUCKET_RM_OK:",
        json.dumps({"bucket": bucket_id, "prefix": prefix, "deleted": len(file_paths)}, sort_keys=True),
        flush=True,
    )
    return 0


def cmd_self_test(args: argparse.Namespace) -> int:
    import huggingface_hub

    bucket_id = _resolve_bucket(args.bucket)
    prefix = _norm_prefix(args.prefix)
    api = _make_api()

    payload = b"ft-nemotron synchronous sync_bucket roundtrip verification payload\n"
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "up"
        dst = Path(td) / "dn"
        src.mkdir()
        (src / "probe.txt").write_bytes(payload)

        api.sync_bucket(str(src), f"hf://buckets/{bucket_id}/{prefix}", quiet=True)
        remote = _remote_file_map(api, bucket_id, prefix)
        assert remote.get("probe.txt") == len(payload), f"Bad remote size after upload: {remote}"

        api.sync_bucket(f"hf://buckets/{bucket_id}/{prefix}", str(dst), quiet=True)
        assert (dst / "probe.txt").read_bytes() == payload, "Downloaded bytes mismatch!"

        api.batch_bucket_files(bucket_id, delete=[f"{prefix}/probe.txt"])
        after = _remote_file_map(api, bucket_id, prefix)
        assert not after, f"Delete failed, remaining: {after}"

    print(
        "BUCKET_SELFTEST_OK:",
        json.dumps(
            {
                "huggingface_hub": huggingface_hub.__version__,
                "bucket": bucket_id,
                "prefix": prefix,
                "roundtrip_bytes": len(payload),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Synchronous HF Storage Bucket I/O helper for ft-nemotron.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_push = sub.add_parser("push-dir")
    p_push.add_argument("--local", required=True)
    p_push.add_argument("--prefix", required=True)
    p_push.add_argument("--bucket", default=None)
    p_push.add_argument("--delete", action="store_true")
    p_push.add_argument("--verify-checkpoint", action="store_true")
    p_push.set_defaults(func=cmd_push_dir)

    p_pull = sub.add_parser("pull-dir")
    p_pull.add_argument("--prefix", required=True)
    p_pull.add_argument("--local", required=True)
    p_pull.add_argument("--bucket", default=None)
    p_pull.add_argument("--verify-checkpoint", action="store_true")
    p_pull.set_defaults(func=cmd_pull_dir)

    p_rm = sub.add_parser("rm-prefix")
    p_rm.add_argument("--prefix", required=True)
    p_rm.add_argument("--bucket", default=None)
    p_rm.set_defaults(func=cmd_rm_prefix)

    p_st = sub.add_parser("self-test")
    p_st.add_argument("--prefix", required=True)
    p_st.add_argument("--bucket", default=None)
    p_st.set_defaults(func=cmd_self_test)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
