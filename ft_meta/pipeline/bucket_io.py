"""ft-meta lane: synchronous HF Storage Bucket I/O via the Python API.

[OP] fix #1 (Dec 5) + [AGY-2]'s proven pattern (their ft-nemotron bucket_io.py,
read-only cross-lane reference): huggingface_hub's bucket APIs (``sync_bucket``
/ ``list_bucket_tree`` / ``batch_bucket_files``) are verified in BOTH images
(hopper-1.3.0: hub 1.33.0; vllm-0.32.0-1.3.0: hub 2.2.0), while the shell
``hf buckets sync`` subcommand's in-image status is UNKNOWN — and a bare
``command -v hf`` cannot detect a missing/changed subcommand. So every ft-meta
job writes to container-local NVMe (/tmp/...) and commits HERE, synchronously,
with post-transfer per-file size verification. /outputs stays read-only.

Commands:
    preflight --bucket B
        Import check + a one-file roundtrip (upload -> size verify -> download
        -> byte compare -> delete) under a temp prefix. Fails fast (~$0.004 of
        a cpu minute at worst, $0 API) BEFORE any GPU work starts.
    push-dir --local D --prefix P [--bucket B] [--delete]
        Upload D under the prefix, then verify every local file's size matches
        the remote tree; prints BUCKET_PUSH_OK <json> or raises.
    pull-dir --prefix P --local D [--bucket B]
        Download the prefix into D, then verify every remote file's size
        matches locally; prints BUCKET_PULL_OK <json> or raises.

HF_TOKEN must be in the environment (the jobs receive it as a secret); it is
never printed. Bucket id defaults to $FT_META_BUCKET.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_BUCKET_ENV = "FT_META_BUCKET"


def _resolve_bucket(bucket_arg: str | None) -> str:
    b = (bucket_arg or os.environ.get(DEFAULT_BUCKET_ENV) or "").strip()
    if not b or "<" in b:
        raise SystemExit(
            f"ERROR: bucket not specified (pass --bucket or set {DEFAULT_BUCKET_ENV})"
        )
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
    """{relative_posix_path_under_prefix: size_bytes} for all files under prefix."""
    p = _norm_prefix(prefix)
    head = f"{p}/" if p else ""
    out: dict[str, int] = {}
    items = list(api.list_bucket_tree(bucket_id, prefix=p or None, recursive=True))
    for it in items:
        if getattr(it, "type", "") != "file":
            continue
        full = str(getattr(it, "path", "")).lstrip("/")
        size = int(getattr(it, "size", -1))
        if head and full.startswith(head):
            out[full[len(head) :]] = size
        elif not head:
            out[full] = size
    return out


def cmd_preflight(args: argparse.Namespace) -> int:
    """Import check + one-file roundtrip under a throwaway prefix."""
    import huggingface_hub

    bucket_id = _resolve_bucket(args.bucket)
    api = _make_api()
    prefix = _norm_prefix(args.prefix) or "ft_meta_preflight_tmp"
    payload = b"ft-meta bucket_io preflight roundtrip payload\n"
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "up"
        dst = Path(td) / "dn"
        src.mkdir()
        (src / "preflight.txt").write_bytes(payload)
        api.sync_bucket(str(src), f"hf://buckets/{bucket_id}/{prefix}", quiet=True)
        remote = _remote_file_map(api, bucket_id, prefix)
        if remote.get("preflight.txt") != len(payload):
            raise RuntimeError(f"preflight upload size mismatch: {remote}")
        api.sync_bucket(f"hf://buckets/{bucket_id}/{prefix}", str(dst), quiet=True)
        if (dst / "preflight.txt").read_bytes() != payload:
            raise RuntimeError("preflight download bytes mismatch")
        api.batch_bucket_files(bucket_id, delete=[f"{prefix}/preflight.txt"])
        if _remote_file_map(api, bucket_id, prefix):
            raise RuntimeError("preflight delete failed")
    print(
        "BUCKET_PREFLIGHT_OK:",
        json.dumps(
            {
                "huggingface_hub": huggingface_hub.__version__,
                "bucket": bucket_id,
                "roundtrip_bytes": len(payload),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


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
    plan = api.sync_bucket(str(local_dir), dest_uri, delete=args.delete, quiet=True)
    remote = _remote_file_map(api, bucket_id, prefix)

    mismatches = [
        f"{rel}: local={sz} remote={remote.get(rel)}"
        for rel, sz in local_files.items()
        if remote.get(rel) != sz
    ]
    if mismatches:
        raise RuntimeError(f"Post-sync verification failed ({len(mismatches)}): {mismatches[:10]}")
    print(
        "BUCKET_PUSH_OK:",
        json.dumps(
            {
                "bucket": bucket_id,
                "prefix": prefix,
                "local_files": len(local_files),
                "local_bytes": sum(local_files.values()),
                "sync_summary": plan.summary() if hasattr(plan, "summary") else str(plan),
            },
            sort_keys=True,
        ),
        flush=True,
    )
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
    plan = api.sync_bucket(src_uri, str(local_dir), quiet=True)

    mismatches = []
    for rel, r_sz in remote.items():
        fp = local_dir / rel
        if not fp.is_file() or fp.stat().st_size != r_sz:
            mismatches.append(f"{rel}: remote={r_sz} local={fp.stat().st_size if fp.is_file() else None}")
    if mismatches:
        raise RuntimeError(f"Post-pull verification failed ({len(mismatches)}): {mismatches[:10]}")
    print(
        "BUCKET_PULL_OK:",
        json.dumps(
            {
                "bucket": bucket_id,
                "prefix": prefix,
                "files": len(remote),
                "bytes": sum(remote.values()),
                "sync_summary": plan.summary() if hasattr(plan, "summary") else str(plan),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Synchronous HF Storage Bucket I/O helper for ft-meta.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--bucket", default=None)
    p_pre.add_argument("--prefix", default="ft_meta_preflight_tmp")
    p_pre.set_defaults(func=cmd_preflight)

    p_push = sub.add_parser("push-dir")
    p_push.add_argument("--local", required=True)
    p_push.add_argument("--prefix", required=True)
    p_push.add_argument("--bucket", default=None)
    p_push.add_argument("--delete", action="store_true")
    p_push.set_defaults(func=cmd_push_dir)

    p_pull = sub.add_parser("pull-dir")
    p_pull.add_argument("--prefix", required=True)
    p_pull.add_argument("--local", required=True)
    p_pull.add_argument("--bucket", default=None)
    p_pull.set_defaults(func=cmd_pull_dir)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
