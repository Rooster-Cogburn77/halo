"""Build the kit SOURCE staging dir the train jobs overlay onto the image (/outputs/ft_meta/kit -> /tmp/kit).

Why (Dec 6, design §22): `public.ecr.aws/whitecircle/halo:hopper-1.3.0` carries the kit at v1.3.0 @
14a6ce319 (image label org.opencontainers.image.revision; built 2026-12-01T00:51Z; manifest
sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5) — BEFORE Muse Glimmer support and
the pinned chat template existed (2026-12-02, dbfe106a / 21bab7db). The lane's config, recipe and template
were verified at the clone's commit; uv.lock and pyproject.toml are byte-identical v1.3.0..HEAD, so the
clone's unmodified source runs on the image's own dependency pins with nothing installed.

This writes the commit's OWN bytes (``git archive`` from the object store — never the working tree):
  halo/  scripts/training/  jinja-templates/  pyproject.toml
plus two readbacks beside them:
  KIT_COMMIT.txt      the full commit hash (the wrapper refuses any other)
  KIT_MANIFEST.sha256  ``sha256sum -c`` lines for every staged file (the wrapper verifies after copy)

``kit_modified`` guard: refuses when any tracked file under the staged paths or uv.lock differs from the
commit in the working tree. Local, $0, no network. ``scripts/benchmarks/reference/*`` is never read.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

PATHS = ("halo", "scripts/training", "jinja-templates", "pyproject.toml")
GUARD_PATHS = (*PATHS, "uv.lock")
TEMPLATE = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"


def _git(repo: Path, *args: str) -> bytes:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if proc.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed ({proc.returncode}): {proc.stderr.decode(errors='replace').strip()}")
    return proc.stdout


def build(repo: Path, commit: str, out: Path) -> dict:
    full = _git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()
    head = _git(repo, "rev-parse", "HEAD").decode().strip()
    dirty = _git(repo, "status", "--porcelain", "--", *GUARD_PATHS).decode()
    if dirty:
        raise SystemExit(
            "kit_modified guard: tracked files under the staged paths differ from the commit in the working tree:\n"
            + dirty
        )
    tag = _git(repo, "rev-parse", "--verify", "--quiet", "v1.3.0^{commit}").decode().strip()
    lock_same = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", tag, full, "--", "uv.lock", "pyproject.toml"]).returncode == 0

    archive = _git(repo, "archive", "--format=tar", full, *PATHS)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to write into a non-empty directory: {out}")

    files: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar.getmembers():
            if member.isdir():
                continue
            if not member.isfile():
                raise SystemExit(f"unexpected archive member type: {member.name}")
            name = member.name
            if name.startswith("/") or ".." in Path(name).parts:
                raise SystemExit(f"unsafe archive path: {name}")
            files[name] = tar.extractfile(member).read()

    worktree_differs = sorted(name for name, data in files.items() if not (repo / name).is_file() or (repo / name).read_bytes() != data)
    for name, data in files.items():
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    manifest = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items()))
    (out / "KIT_MANIFEST.sha256").write_text(manifest, encoding="utf-8", newline="\n")
    (out / "KIT_COMMIT.txt").write_text(full + "\n", encoding="utf-8", newline="\n")
    cr_files = sorted(name for name, data in files.items() if b"\r" in data and not name.endswith((".png", ".jpg", ".pt", ".bin")))
    return {
        "commit": full,
        "head": head,
        "commit_is_head": full == head,
        "paths": list(PATHS),
        "files": len(files),
        "bytes": sum(len(d) for d in files.values()),
        "worktree_differs_from_commit": worktree_differs,
        "files_containing_CR": cr_files,
        "lock_and_pyproject_identical_to_v1.3.0": lock_same,
        "template_sha256": hashlib.sha256(files[TEMPLATE]).hexdigest() if TEMPLATE in files else None,
        "manifest_sha256": hashlib.sha256(manifest.encode()).hexdigest(),
        "manifest_lines": len(files),
        "out": str(out),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage the clone's kit source for the HF Jobs overlay.")
    ap.add_argument("--repo", type=Path, required=True, help="kit clone (clean under the staged paths)")
    ap.add_argument("--commit", default="HEAD", help="commit to archive (default HEAD)")
    ap.add_argument("--out", type=Path, required=True, help="staging dir; must be empty or absent")
    args = ap.parse_args(argv)
    report = build(args.repo.resolve(), args.commit, args.out)
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
