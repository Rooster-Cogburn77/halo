"""ft-meta lane: stage the PUBLIC evaluation data under /tmp for the one-command evaluation: zero token, every file held
to a recorded sha256, nothing accepted that cannot be proved.

    python3 ft_meta/pipeline/prepare_public_eval_data.py --out-dir /tmp/ft_meta_eval/data
        [--dataset-repo RoosterCogburn77/ft-meta-grpo] [--suites bird,ood,b4v3]

For each suite, in this order:
  1. `MANIFEST.json` and the items file, from the PUBLIC dataset repo (https://huggingface.co/datasets/<repo>/resolve/main/…).
     No token is ever sent: this module builds its own requests and reads no credential.
  2. Every database the items name, written at `<suite>/dbs/<name>.sqlite`. ONE ROUTE PER FILE, and none falls back to
     another (the lead coordinator's decision of Dec 8, 2026):
       - `probe_b4_v3/dbs/*` (72 files): the dataset repo.
       - `bird_probe/dbs/card_games.sqlite`: the dataset repo. It is the lane's own normalized image, the one every lane
         score used (184,918,016 B, sha256 `ddd6c6c9…`). The official file is a WAL-mode image that the verifier cannot
         open in memory; `VACUUM INTO` on it does not write the same bytes on every SQLite build (measured on Dec 8:
         the lane's file is reproduced by SQLite 3.54.1 (the workstation build that made it) and NOT by the pinned serve
         image's 3.45.1 (`b1c06683…`: the same bytes count and the same rows, 63,075 bytes different), so it is shipped
         as it is and never re-derived here.
       - the other nine `bird_probe` databases: the official BIRD `dev.zip` and its inner `dev_20240627/dev_databases.zip`,
         the bytes copied as they are.
       - the twenty `probe_oodreal` databases: `spider_data.zip` of `HAL-9001/spider-databases` at commit `4a01bbac…`,
         the bytes copied as they are.
  3. Every archive is held to its pinned size and sha256 (the inner BIRD archive too); every items file and every database
     to the suite's `MANIFEST.json`; `card_games.sqlite` to its pinned sha256 as well. One check, one accepted value.
The output directory must sit strictly inside /tmp: absolute, no `..`, no symlink, not /tmp itself.
Exit 0 = staged and verified (a `PREP_SUMMARY.json` is written beside the suites); 2 = refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

TMP_ROOT = "/tmp"
DATASET_REPO_DEFAULT = "RoosterCogburn77/ft-meta-grpo"
HUB_BASE_DEFAULT = "https://huggingface.co"
READ_CHUNK = 1 << 22
USER_AGENT = "ft-meta-prepare-public-eval-data/1.0"

# suite -> where it lives in the dataset repo, the items file the evaluation scores, and the MANIFEST keys that hold
# its data hash (the evaluator's --data-sha256 accepts any of them)
SUITES = {
    "bird": {"dir": "bird_probe", "items": "items.jsonl", "sha_keys": ("dataset_sha256",)},
    "ood": {"dir": "probe_oodreal", "items": "items_probe.jsonl", "sha_keys": ("probe_sha256", "dataset_sha256")},
    "b4v3": {"dir": "probe_b4_v3", "items": "items.jsonl", "sha_keys": ("dataset_sha256",)},
}
SUITE_ORDER = ("bird", "ood", "b4v3")

# The official archives, pinned. dev.zip and its inner archive were hashed on Dec 8, 2026 (no earlier record exists);
# spider_data.zip carries the hash the dataset card states.
ARCHIVES_DEFAULT = {
    "bird": {
        "url": "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip",
        "bytes": 346207293,
        "sha256": "cdd6d19faeb45a23970b98d3ef6c40a87987c95459c2cf12076897a60cf5a630",
        "inner": "dev_20240627/dev_databases.zip",
        "inner_bytes": 345997266,
        "inner_sha256": "8132aacfe61ecec7198a62e93cb8512dac89b1d6b9922fe3c7bb94b13f317d8f",
        "member": "dev_databases/{db}/{db}.sqlite",
    },
    "ood": {
        "url": HUB_BASE_DEFAULT + "/datasets/HAL-9001/spider-databases/resolve/4a01bbac6520cd35b216db9e1724e5e1ada60aa4/spider_data.zip",
        "bytes": 205800266,
        "sha256": "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b",
        "member": "spider_data/database/{db}/{db}.sqlite",  # the archive carries a top-level spider_data/ folder (verified Dec 8)
    },
}

# Where each database comes from: the dataset repo ("repo") or a pinned archive ("archive:<name>"). One route per file.
ROUTES_DEFAULT = {
    "b4v3": {"default": "repo"},
    "bird": {"default": "archive:bird", "dbs/card_games.sqlite": "repo"},
    "ood": {"default": "archive:ood"},
}
# The lane's normalized card_games image: checked against this value beside the MANIFEST. Never re-derived.
CARD_GAMES = {"suite": "bird", "db_file": "dbs/card_games.sqlite", "sha256": "ddd6c6c93eade4d8233b50130a978cb7bd6f8b56f521aee27b7714112dc11e53"}


class Refused(Exception):
    """A check did not hold. Nothing unverified is left in place."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(READ_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def safe_out_dir(raw: str) -> Path:
    """The staging directory: absolute, no `..` part, no symlink anywhere in it, strictly inside /tmp."""
    given = Path(raw)
    if not given.is_absolute():
        raise Refused(f"--out-dir must be absolute and inside {TMP_ROOT}: {raw!r} is relative")
    if ".." in given.parts:
        raise Refused(f"--out-dir must not contain '..': {raw!r}")
    real = os.path.realpath(given)
    if real != os.path.normpath(given.as_posix()):
        raise Refused(f"--out-dir must contain no symlink: {raw!r} resolves to {real!r}")
    if real == TMP_ROOT or not real.startswith(TMP_ROOT + "/"):
        raise Refused(f"--out-dir must be strictly inside {TMP_ROOT}: {raw!r}")
    return Path(real)


def load_pins() -> dict:
    """The pinned sources. FT_META_EVAL_SOURCES_FILE replaces them for the offline test stand-in only; a real run never
    sets it. FT_META_EVAL_HUB_BASE_URL moves the Hub origin (the stand-in's local server in tests)."""
    pins = {
        "hub_base": os.environ.get("FT_META_EVAL_HUB_BASE_URL", HUB_BASE_DEFAULT).rstrip("/"),
        "archives": {name: dict(arc) for name, arc in ARCHIVES_DEFAULT.items()},
        "routes": {name: dict(route) for name, route in ROUTES_DEFAULT.items()},
        "card_games_sha256": CARD_GAMES["sha256"],
    }
    override = os.environ.get("FT_META_EVAL_SOURCES_FILE")
    if override:
        pins.update(json.loads(Path(override).read_text(encoding="utf-8")))
    return pins


def route_of(pins: dict, suite: str, db_file: str) -> str:
    routes = pins["routes"].get(suite) or {}
    return routes.get(db_file) or routes.get("default") or ""


# --- HTTP: no credential is ever read or sent -----------------------------------------------------------------------

def http_open(url: str, timeout: int = 600):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(request, timeout=timeout)  # redirects are followed (the Hub's resolve answers 302 to its CDN)


def fetch(url: str, tries: int = 4) -> bytes:
    """A whole file. A 404 is an answer and is raised as HTTPError at once; a transport fault is retried."""
    last: Exception | None = None
    for attempt in range(tries):
        try:
            with http_open(url) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise
            last = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last = exc
        time.sleep(2 * (attempt + 1))
    raise Refused(f"could not fetch {url} after {tries} tries: {type(last).__name__}: {last}")


def fetch_to(url: str, dest: Path, expect_sha256: str, expect_bytes: int | None) -> dict:
    """A large file, streamed to `<dest>.part`, hashed on the way, held to its pin, then renamed into place."""
    part = dest.with_name(dest.name + ".part")
    h, n = hashlib.sha256(), 0
    try:
        with http_open(url) as response, part.open("wb") as fh:
            while True:
                chunk = response.read(READ_CHUNK)
                if not chunk:
                    break
                fh.write(chunk)
                h.update(chunk)
                n += len(chunk)
        got = h.hexdigest()
        if (expect_bytes is not None and n != expect_bytes) or got != expect_sha256:
            raise Refused(f"{dest.name}: fetched {n:,} bytes with sha256 {got}; pinned {expect_bytes:,} bytes with sha256 {expect_sha256}")
        part.replace(dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return {"bytes": n, "sha256": got}


def from_repo(hub_base: str, repo: str, rel: str) -> bytes | None:
    """A file of the public dataset repo; None when the repo does not hold it (HTTP 404)."""
    url = f"{hub_base}/datasets/{repo}/resolve/main/{rel}"
    try:
        return fetch(url)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise Refused(f"{url}: HTTP {exc.code}") from exc


def need_repo(hub_base: str, repo: str, rel: str, why: str = "") -> bytes:
    data = from_repo(hub_base, repo, rel)
    if data is None:
        raise Refused(f"{rel} is not in the dataset repo {repo} (HTTP 404){why}")
    return data


# --- archives --------------------------------------------------------------------------------------------------------

def file_stamp(path: Path) -> dict:
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def holds(path: Path, expect_bytes: int | None, expect_sha256: str) -> bool:
    return path.is_file() and (expect_bytes is None or path.stat().st_size == expect_bytes) and sha256_file(path) == expect_sha256


def open_archive(name: str, arc: dict, cache_dir: Path) -> dict:
    """The verified archive (downloaded once into the staging area and re-used while its pin holds), inner archive included."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / Path(arc["url"].rstrip("/")).name
    if not holds(path, arc.get("bytes"), arc["sha256"]):
        fetch_to(arc["url"], path, arc["sha256"], arc.get("bytes"))
    ctx = {"path": path, "zip": zipfile.ZipFile(path), "inner": None, "archive": file_stamp(path), "inner_archive": None}
    if arc.get("inner"):
        inner_path = cache_dir / Path(arc["inner"]).name
        if not holds(inner_path, arc.get("inner_bytes"), arc["inner_sha256"]):
            part = inner_path.with_name(inner_path.name + ".part")
            with ctx["zip"].open(arc["inner"]) as src, part.open("wb") as dst:
                shutil.copyfileobj(src, dst, READ_CHUNK)
            if not holds(part, arc.get("inner_bytes"), arc["inner_sha256"]):
                part.unlink(missing_ok=True)
                raise Refused(f"{path.name}: the inner archive {arc['inner']} does not match its pin (sha256 {arc['inner_sha256']})")
            part.replace(inner_path)
        ctx["inner"] = zipfile.ZipFile(inner_path)
        ctx["inner_archive"] = file_stamp(inner_path)
    return ctx


def read_member(ctx: dict, arc: dict, db: str) -> bytes:
    member = arc["member"].format(db=db)
    try:
        with (ctx["inner"] or ctx["zip"]).open(member) as fh:
            chunks = []
            while True:
                chunk = fh.read(READ_CHUNK)
                if not chunk:
                    break
                chunks.append(chunk)
    except KeyError as exc:
        raise Refused(f"{Path(ctx['path']).name}: no member {member!r}") from exc
    return b"".join(chunks)


# --- one suite ------------------------------------------------------------------------------------------------------

def stage_suite(name: str, spec: dict, out: Path, repo: str, pins: dict, archives_open: dict) -> dict:
    hub = pins["hub_base"]
    sdir = out / spec["dir"]
    (sdir / "dbs").mkdir(parents=True, exist_ok=True)
    manifest_bytes = need_repo(hub, repo, f"{spec['dir']}/MANIFEST.json")
    manifest = json.loads(manifest_bytes)
    files = manifest.get("files") or {}
    report: dict = {"dir": spec["dir"], "items_file": spec["items"], "sha_keys": {k: manifest.get(k) for k in spec["sha_keys"]}, "databases": {}}

    items_bytes = need_repo(hub, repo, f"{spec['dir']}/{spec['items']}")
    want = files.get(spec["items"])
    if not want:
        raise Refused(f"{spec['dir']}/MANIFEST.json records no sha256 for {spec['items']}")
    if sha256_bytes(items_bytes) != want:
        raise Refused(f"{spec['dir']}/{spec['items']}: sha256 {sha256_bytes(items_bytes)}; the MANIFEST records {want}")
    (sdir / spec["items"]).write_bytes(items_bytes)
    (sdir / "MANIFEST.json").write_bytes(manifest_bytes)  # the dataset repo's own bytes
    report["items"] = {"bytes": len(items_bytes), "sha256": want}

    needed = sorted({item["db_file"] for item in (json.loads(line) for line in items_bytes.decode("utf-8").splitlines() if line.strip())})
    for rel in needed:
        parts = Path(rel).parts
        if len(parts) != 2 or parts[0] != "dbs" or ".." in parts or not parts[1].endswith(".sqlite"):
            raise Refused(f"{spec['dir']}: an item names its database as {rel!r}; expected dbs/<name>.sqlite")
        want = files.get(rel)
        if not want:
            raise Refused(f"{spec['dir']}/MANIFEST.json records no sha256 for {rel}")
        route = route_of(pins, name, rel)
        if route == "repo":
            why = ""
            if name == CARD_GAMES["suite"] and rel == CARD_GAMES["db_file"]:
                why = f". It is the lane's normalized image (sha256 {pins['card_games_sha256']}), shipped as it is because VACUUM INTO on the official file does not reproduce it inside the pinned image"
            data = need_repo(hub, repo, f"{spec['dir']}/{rel}", why)
            source = "dataset-repo"
        elif route.startswith("archive:"):
            archive_name = route[len("archive:"):]
            arc = pins["archives"].get(archive_name)
            if arc is None:
                raise Refused(f"{spec['dir']}/{rel}: its route names archive {archive_name!r}, which is not pinned")
            if archive_name not in archives_open:
                archives_open[archive_name] = open_archive(archive_name, arc, out / "_archives")
            data = read_member(archives_open[archive_name], arc, parts[1][: -len(".sqlite")])
            source = Path(arc["url"].rstrip("/")).name
        else:
            raise Refused(f"{spec['dir']}/{rel}: no route says where this database comes from")
        got = sha256_bytes(data)
        if got != want:
            raise Refused(f"{spec['dir']}/{rel} from {source}: sha256 {got}, {len(data):,} bytes; the MANIFEST records {want}")
        if name == CARD_GAMES["suite"] and rel == CARD_GAMES["db_file"] and got != pins["card_games_sha256"]:
            raise Refused(f"{spec['dir']}/{rel}: sha256 {got}; pinned {pins['card_games_sha256']}")
        (sdir / rel).write_bytes(data)
        report["databases"][rel] = {"bytes": len(data), "sha256": got, "source": source}
    return report


def run(out: Path, repo: str, suites: list[str], pins: dict) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    archives_open: dict = {}
    reports = {}
    for name in SUITE_ORDER:
        if name in suites:
            reports[name] = stage_suite(name, SUITES[name], out, repo, pins, archives_open)
    for ctx in archives_open.values():
        ctx["zip"].close()
        if ctx["inner"] is not None:
            ctx["inner"].close()
    summary = {
        "dataset_repo": repo,
        "sqlite_version": sqlite3.sqlite_version,
        "suites": reports,
        "archives": {name: {"archive": ctx["archive"], "inner_archive": ctx["inner_archive"]} for name, ctx in archives_open.items()},
        "token_sent": False,
    }
    (out / "PREP_SUMMARY.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", required=True, help=f"the staging directory, strictly inside {TMP_ROOT}")
    ap.add_argument("--dataset-repo", default=DATASET_REPO_DEFAULT)
    ap.add_argument("--suites", default="bird,ood,b4v3")
    args = ap.parse_args(argv)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    unknown = sorted(set(suites) - set(SUITES))
    if unknown or not suites:
        print(f"REFUSED: --suites names suites that do not exist: {unknown or '(none)'}; known: {', '.join(SUITE_ORDER)}", file=sys.stderr)
        return 2
    try:
        out = safe_out_dir(args.out_dir)
        summary = run(out, args.dataset_repo, suites, load_pins())
    except Refused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except urllib.error.HTTPError as exc:
        print(f"REFUSED: HTTP {exc.code} for {exc.url}", file=sys.stderr)
        return 2
    except zipfile.BadZipFile as exc:
        print(f"REFUSED: an archive is not a zip file: {exc}", file=sys.stderr)
        return 2
    print("PREP_SUMMARY " + json.dumps({"out": str(out), "suites": {k: {"items": v["items"], "databases": len(v["databases"]), "sources": sorted({d["source"] for d in v["databases"].values()})} for k, v in summary["suites"].items()}, "archives": sorted(summary["archives"]), "sqlite_version": summary["sqlite_version"]}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
