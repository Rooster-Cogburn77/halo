from __future__ import annotations
import argparse, hashlib, json, os
from pathlib import Path
from typing import Any


def write_eval_manifest(ev_dir: Path) -> dict[str, Any]:
    man: dict[str, Any] = {}
    for p in sorted(ev_dir.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.json":
            rel = p.relative_to(ev_dir).as_posix()
            raw = p.read_bytes()
            man[rel] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    assert man, f"No eval artifacts in {ev_dir}"
    (ev_dir / "MANIFEST.json").write_bytes((json.dumps(man, indent=2) + "\n").encode("utf-8"))
    return man


def backup_to_bucket(bucket_id: str, out_root: Path, data_dir: Path, *, api=None) -> dict[str, Any]:
    ev_dir = out_root / "eval"
    write_eval_manifest(ev_dir)
    if api is None:
        tok = os.environ.get("HF_TOKEN", "").strip()
        if not tok:
            return {"skipped": True, "reason": "HF_TOKEN unset"}
        from huggingface_hub import HfApi

        api = HfApi(token=tok)
    try:
        api.create_bucket(bucket_id, private=True, exist_ok=True)
    except Exception:
        pass
    uploads = [
        (out_root / "champion_merged", "runs/champion_merged"),
        (out_root / "grpo_r1", "runs/grpo_adapter"),
        (out_root / "sft1", "runs/sft1_adapter"),
        (ev_dir, "eval"),
        (data_dir, "data"),
    ]
    rec: dict[str, Any] = {"bucket": bucket_id, "prefixes": {}}
    for ldir, pref in uploads:
        assert ldir.is_dir(), f"Missing upload dir: {ldir}"
        lmap = {p.relative_to(ldir).as_posix(): p.stat().st_size for p in sorted(ldir.rglob("*")) if p.is_file()}
        assert lmap, f"Empty upload dir: {ldir}"
        api.sync_bucket(str(ldir), f"hf://buckets/{bucket_id}/{pref}", quiet=True)
        rem: dict[str, int] = {}
        hd = f"{pref}/"
        for it in api.list_bucket_tree(bucket_id, prefix=pref, recursive=True):
            if getattr(it, "type", "") == "file":
                fp = str(getattr(it, "path", "")).lstrip("/")
                if fp.startswith(hd):
                    rem[fp[len(hd) :]] = int(getattr(it, "size", -1))
        bad = [r for r, sz in lmap.items() if rem.get(r) != sz]
        if bad:
            raise RuntimeError(f"Bucket verify mismatch under {pref}: {bad[:10]}")
        rec["prefixes"][pref] = {"files": len(lmap), "bytes": sum(lmap.values())}
    (ev_dir / "BUCKET_BACKUP_RECEIPT.json").write_bytes((json.dumps(rec, indent=2) + "\n").encode("utf-8"))
    fman = write_eval_manifest(ev_dir)
    api.sync_bucket(str(ev_dir), f"hf://buckets/{bucket_id}/eval", quiet=True)
    lmap = {p.relative_to(ev_dir).as_posix(): p.stat().st_size for p in sorted(ev_dir.rglob("*")) if p.is_file()}
    rem: dict[str, int] = {}
    for it in api.list_bucket_tree(bucket_id, prefix="eval", recursive=True):
        if getattr(it, "type", "") == "file":
            fp = str(getattr(it, "path", "")).lstrip("/")
            if fp.startswith("eval/"): rem[fp[5:]] = int(getattr(it, "size", -1))
    bad = [r for r, sz in lmap.items() if rem.get(r) != sz]
    for req_f in ("MANIFEST.json", "BUCKET_BACKUP_RECEIPT.json"):
        if rem.get(req_f) != lmap.get(req_f): bad.append(req_f)
    if bad: raise RuntimeError(f"Final eval re-sync verify mismatch: {sorted(set(bad))[:10]}")
    rec["prefixes"]["eval"] = {"files": len(lmap), "bytes": sum(lmap.values())}
    rec["manifest_files"] = len(fman)
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--data-dir", required=True)
    a = ap.parse_args()
    print(json.dumps(backup_to_bucket(a.bucket, Path(a.out_root), Path(a.data_dir)), indent=2))
