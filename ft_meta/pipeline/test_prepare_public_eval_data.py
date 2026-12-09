"""Unit tests for prepare_public_eval_data.py: a stand-in world served over local HTTP (the dataset tree, a nested BIRD-style
archive, a Spider-style archive, tiny databases) with true hashes everywhere, and a refusal for every check the helper
makes.

POSIX only (the helper stages strictly inside /tmp): run it inside the Halo serve image.
    docker run --rm -v <checkout>/ft_meta:/ft_meta:ro -w /tmp --entrypoint python3 \
        public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -B /ft_meta/pipeline/test_prepare_public_eval_data.py
Exit 0 = all pass (or SKIPPED on a system without /tmp), 1 = any failure. No network beyond 127.0.0.1.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import sqlite3
import sys
import tempfile
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_public_eval_data as prep  # noqa: E402

FAILURES: list[str] = []
REPO = "stand-in/ft-meta-grpo"


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"test {name} {'PASS' if ok else 'FAIL'} {detail}".rstrip())
    if not ok:
        FAILURES.append(name)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- the stand-in world ---------------------------------------------------------------------------------------------

GOLD_SQL = "SELECT id, name FROM t ORDER BY id"
GOLD_ROWS = [[1, "a"], [2, "b"]]


def make_db(path: Path, tag: str) -> None:
    """A tiny database, unique per tag (a metadata row names it), so no two stand-in files share bytes or a hash."""
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT)")
    con.executemany("INSERT INTO t VALUES (?, ?)", GOLD_ROWS)
    con.execute("CREATE TABLE meta (tag TEXT)")
    con.execute("INSERT INTO meta VALUES (?)", (tag,))
    con.commit()
    con.close()


def item(item_id: str, suite: str, db_file: str, prompt: str) -> dict:
    return {"item_id": item_id, "suite": suite, "prompt": prompt, "db_file": db_file, "gold_sql": GOLD_SQL, "gold_rows": GOLD_ROWS, "ordered": True}


def zip_bytes(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    return buf.getvalue()


class World:
    """Everything the helper fetches, served from one local origin: /datasets/<repo>/resolve/main/<rel> and /archives/<name>."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.tree = root / "tree"
        self.archives = root / "archives"
        self.overrides: dict[str, bytes] = {}
        self.hits: list[str] = []
        self.auth_headers_seen = 0
        work = root / "work"
        for d in (self.tree, self.archives, work):
            d.mkdir(parents=True)
        dbs = {}
        for name in ("california_schools", "card_games", "b4-1", "pets_1"):
            make_db(work / f"{name}.sqlite", name)
            dbs[name] = (work / f"{name}.sqlite").read_bytes()
        self.db_bytes = dbs
        check("the_stand_in_databases_are_all_different", len({sha(b) for b in dbs.values()}) == 4)
        self.bird_items = "".join(json.dumps(r) + "\n" for r in (item("bird-1", "bird", "dbs/california_schools.sqlite", "Q one"), item("bird-2", "bird", "dbs/card_games.sqlite", "Q two"))).encode()
        self.ood_items = (json.dumps(item("ood-1", "probe", "dbs/pets_1.sqlite", "Q three")) + "\n").encode()
        self.b4_items = (json.dumps(item("b4-1", "probe", "dbs/b4-1.sqlite", "Q four")) + "\n").encode()
        self.bird_manifest = self.manifest({"items.jsonl": sha(self.bird_items), "dbs/california_schools.sqlite": sha(dbs["california_schools"]), "dbs/card_games.sqlite": sha(dbs["card_games"])}, suite="bird")
        self.put("bird_probe/items.jsonl", self.bird_items)
        self.put("bird_probe/MANIFEST.json", self.bird_manifest)
        self.put("bird_probe/dbs/card_games.sqlite", dbs["card_games"])  # the lane's normalized image ships in the repo
        self.put("probe_oodreal/items_probe.jsonl", self.ood_items)
        self.put("probe_oodreal/MANIFEST.json", self.manifest({"items_probe.jsonl": sha(self.ood_items), "dbs/pets_1.sqlite": sha(dbs["pets_1"])}, suite="ood_real"))
        self.put("probe_b4_v3/items.jsonl", self.b4_items)
        self.put("probe_b4_v3/dbs/b4-1.sqlite", dbs["b4-1"])
        self.put("probe_b4_v3/MANIFEST.json", self.manifest({"items.jsonl": sha(self.b4_items), "dbs/b4-1.sqlite": sha(dbs["b4-1"])}, suite="probe"))
        self.inner = zip_bytes({"dev_databases/california_schools/california_schools.sqlite": dbs["california_schools"], "dev_databases/card_games/card_games.sqlite": b"the official WAL image, never read"})
        self.dev_zip = zip_bytes({"dev_20240627/dev_databases.zip": self.inner})
        self.spider_zip = zip_bytes({"spider_data/database/pets_1/pets_1.sqlite": dbs["pets_1"]})  # the real archive's layout: a top-level spider_data/ folder
        (self.archives / "dev.zip").write_bytes(self.dev_zip)
        (self.archives / "spider_data.zip").write_bytes(self.spider_zip)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self.handler())
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def handler(self):
        world = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):  # noqa: N802
                if self.headers.get("Authorization"):
                    world.auth_headers_seen += 1
                world.hits.append(self.path)
                data, status = None, 404
                m = re.fullmatch(rf"/datasets/[^/]+/[^/]+/resolve/main/(.+)", self.path)
                if m:
                    path = m.group(1)
                    if path in world.overrides:
                        data, status = world.overrides[path], 200
                    else:
                        f = world.tree / path
                        if f.is_file():
                            data, status = f.read_bytes(), 200
                elif self.path.startswith("/archives/"):
                    f = world.archives / self.path[len("/archives/"):]
                    if f.is_file():
                        data, status = f.read_bytes(), 200
                body = data or b""
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        return H

    def put(self, rel: str, data: bytes) -> None:
        f = self.tree / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)

    def drop(self, rel: str) -> None:
        (self.tree / rel).unlink(missing_ok=True)

    def manifest(self, files: dict[str, str], suite: str = "") -> bytes:
        # the real suites' MANIFESTs carry a suite label; the evaluator finds the Spider corpus by it (suite "ood_real")
        return json.dumps({"files": files, "suite": suite, "dataset_sha256": files.get("items.jsonl", "0" * 64), "probe_sha256": files.get("items_probe.jsonl", "0" * 64)}).encode()

    def pins(self, **changes) -> dict:
        return {
            "hub_base": self.base,
            "card_games_sha256": sha(self.db_bytes["card_games"]),
            "archives": {
                "bird": {"url": f"{self.base}/archives/dev.zip", "bytes": len(self.dev_zip), "sha256": sha(self.dev_zip), "inner": "dev_20240627/dev_databases.zip", "inner_bytes": len(self.inner), "inner_sha256": sha(self.inner), "member": "dev_databases/{db}/{db}.sqlite"},
                "ood": {"url": f"{self.base}/archives/spider_data.zip", "bytes": len(self.spider_zip), "sha256": sha(self.spider_zip), "member": prep.ARCHIVES_DEFAULT["ood"]["member"]},
            },
            "routes": {k: dict(v) for k, v in prep.ROUTES_DEFAULT.items()},
            **changes,
        }

    def archive_hits(self) -> int:
        return sum(1 for p in self.hits if p.startswith("/archives/"))

    def fetched_from_repo(self, rel: str) -> bool:
        return f"/datasets/{REPO}/resolve/main/{rel}" in self.hits

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def run(world: World, out: Path, pins: dict) -> tuple[int, str, Path]:
    pins_file = world.root / "pins.json"
    pins_file.write_text(json.dumps(pins), encoding="utf-8")
    saved = {k: os.environ.get(k) for k in ("FT_META_EVAL_SOURCES_FILE", "FT_META_EVAL_HUB_BASE_URL")}
    os.environ["FT_META_EVAL_SOURCES_FILE"], os.environ["FT_META_EVAL_HUB_BASE_URL"] = str(pins_file), ""
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            rc = prep.main(["--out-dir", str(out), "--dataset-repo", REPO])
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return rc, err.getvalue(), out


# --- the tests -------------------------------------------------------------------------------------------------------

def test_path_safety() -> None:
    base = Path(tempfile.mkdtemp(prefix="ft_meta_prep_paths_", dir="/tmp"))
    (base / "real").mkdir()
    os.symlink("/var/tmp", base / "link_out")
    os.symlink(str(base / "real"), base / "link_in")
    for label, raw in (("relative", "ft_meta/data"), ("dotdot", "/tmp/a/../b"), ("tmp_itself", "/tmp"), ("outside_tmp", "/var/tmp/x"), ("symlink_outside", str(base / "link_out") + "/x"), ("symlink_inside", str(base / "link_in") + "/x"), ("trailing_dotdot", "/tmp/a/b/..")):
        try:
            prep.safe_out_dir(raw)
            check(f"path_refuses_{label}", False, raw)
        except prep.Refused:
            check(f"path_refuses_{label}", True)
    got = prep.safe_out_dir(str(base / "ok" / "data") + "/")
    check("path_accepts_a_plain_dir_under_tmp", got == base / "ok" / "data", str(got))


def test_happy_path(world: World) -> None:
    out = world.root / "out_happy"
    rc, err, out = run(world, out, world.pins())
    check("happy_exit_0", rc == 0, err[-300:])
    s = json.loads((out / "PREP_SUMMARY.json").read_text(encoding="utf-8"))["suites"]
    check("happy_every_file_matches_its_manifest", all(sha((out / v["dir"] / f).read_bytes()) == h for v in s.values() for f, h in ([(v["items_file"], v["items"]["sha256"])] + [(d, m["sha256"]) for d, m in v["databases"].items()])))
    check("happy_card_games_comes_from_the_dataset_repo", s["bird"]["databases"]["dbs/card_games.sqlite"]["source"] == "dataset-repo" and world.fetched_from_repo("bird_probe/dbs/card_games.sqlite"))
    check("happy_the_other_bird_database_is_raw_archive_bytes", (out / "bird_probe/dbs/california_schools.sqlite").read_bytes() == world.db_bytes["california_schools"] and s["bird"]["databases"]["dbs/california_schools.sqlite"]["source"] == "dev.zip")
    check("happy_spider_databases_are_raw_archive_bytes", (out / "probe_oodreal/dbs/pets_1.sqlite").read_bytes() == world.db_bytes["pets_1"] and s["ood"]["databases"]["dbs/pets_1.sqlite"]["source"] == "spider_data.zip")
    check("happy_b4_databases_come_from_the_dataset_repo", (out / "probe_b4_v3/dbs/b4-1.sqlite").read_bytes() == world.db_bytes["b4-1"] and s["b4v3"]["databases"]["dbs/b4-1.sqlite"]["source"] == "dataset-repo")
    check("happy_manifests_are_the_repos_own_bytes", (out / "bird_probe/MANIFEST.json").read_bytes() == world.bird_manifest)
    check("happy_archives_cached_and_verified", sorted(p.name for p in (out / "_archives").iterdir()) == ["dev.zip", "dev_databases.zip", "spider_data.zip"] and sha((out / "_archives/dev_databases.zip").read_bytes()) == sha(world.inner))
    check("happy_no_authorization_header_was_ever_sent", world.auth_headers_seen == 0)
    check("happy_no_part_file_left", not list(out.rglob("*.part")))
    hits = world.archive_hits()
    rc2, err2, _ = run(world, out, world.pins())
    check("happy_a_second_run_reuses_the_verified_archives", rc2 == 0 and world.archive_hits() == hits, err2[-200:])


def test_routes_are_fixed(world: World) -> None:
    world.put("bird_probe/dbs/california_schools.sqlite", b"not a database")  # a plain BIRD database is never read from the repo
    try:
        out = world.root / "out_fixed"
        rc, err, out = run(world, out, world.pins())
        check("a_plain_bird_database_still_comes_from_its_archive", rc == 0 and not world.fetched_from_repo("bird_probe/dbs/california_schools.sqlite") and (out / "bird_probe/dbs/california_schools.sqlite").read_bytes() == world.db_bytes["california_schools"], err[-200:])
    finally:
        world.drop("bird_probe/dbs/california_schools.sqlite")


def refuses(label: str, world: World, pins: dict, needle: str) -> tuple[int, str, Path]:
    out = world.root / ("out_" + label)
    rc, err, out = run(world, out, pins)
    check(f"refuses_{label}", rc == 2 and needle in err, err[-280:].replace("\n", " "))
    check(f"refuses_{label}_leaves_no_part_file", not list(out.rglob("*.part")) if out.exists() else True)
    return rc, err, out


def test_refusals(world: World) -> None:
    world.overrides["bird_probe/items.jsonl"] = world.bird_items + b"\n"
    refuses("items_hash_mismatch", world, world.pins(), "bird_probe/items.jsonl: sha256")
    del world.overrides["bird_probe/items.jsonl"]

    corrupted = bytearray(world.dev_zip)
    corrupted[-1] ^= 0xFF
    (world.archives / "dev.zip").write_bytes(bytes(corrupted))
    refuses("archive_hash_mismatch", world, world.pins(), "pinned")
    (world.archives / "dev.zip").write_bytes(world.dev_zip)

    pins = world.pins()
    pins["archives"]["bird"]["inner_sha256"] = "0" * 64
    refuses("inner_archive_hash_mismatch", world, pins, "inner archive")

    pins = world.pins()
    pins["archives"]["bird"]["member"] = "dev_databases/{db}/missing.sqlite"
    refuses("a_member_the_archive_does_not_hold", world, pins, "no member")

    world.overrides["bird_probe/MANIFEST.json"] = world.manifest({"items.jsonl": sha(world.bird_items), "dbs/california_schools.sqlite": "1" * 64, "dbs/card_games.sqlite": sha(world.db_bytes["card_games"])})
    _rc, _err, out = refuses("an_extracted_database_with_another_hash", world, world.pins(), "dbs/california_schools.sqlite from dev.zip: sha256")
    check("a_refused_database_is_not_written", not (out / "bird_probe/dbs/california_schools.sqlite").exists())
    del world.overrides["bird_probe/MANIFEST.json"]

    pins = world.pins(archives={**world.pins()["archives"], "bird": {**world.pins()["archives"]["bird"], "url": f"{world.base}/archives/not_there.zip"}})
    refuses("a_missing_archive", world, pins, "HTTP 404")

    # the one database that ships in the dataset repo: absent, wrong against the MANIFEST, wrong against its own pin
    world.drop("bird_probe/dbs/card_games.sqlite")
    _rc, err, _out = refuses("card_games_missing_from_the_dataset_repo", world, world.pins(), "lane's normalized image")
    check("card_games_missing_names_the_pinned_hash", "ddd6c6c9" not in err and sha(world.db_bytes["card_games"]) in err)
    world.put("bird_probe/dbs/card_games.sqlite", world.db_bytes["b4-1"])
    refuses("card_games_with_another_hash_than_the_manifest", world, world.pins(), "dbs/card_games.sqlite from dataset-repo: sha256")
    world.put("bird_probe/dbs/card_games.sqlite", world.db_bytes["card_games"])
    refuses("card_games_matching_the_manifest_but_not_its_pin", world, world.pins(card_games_sha256="4" * 64), "pinned " + "4" * 64)

    world.drop("probe_b4_v3/dbs/b4-1.sqlite")
    refuses("a_b4_database_missing_from_the_repo", world, world.pins(), "probe_b4_v3/dbs/b4-1.sqlite is not in the dataset repo")
    world.put("probe_b4_v3/dbs/b4-1.sqlite", world.db_bytes["b4-1"])

    odd = (json.dumps(item("odd-1", "bird", "../etc/passwd", "Q")) + "\n").encode()
    world.overrides["bird_probe/items.jsonl"] = odd
    world.overrides["bird_probe/MANIFEST.json"] = world.manifest({"items.jsonl": sha(odd)})
    refuses("a_db_file_outside_dbs", world, world.pins(), "expected dbs/<name>.sqlite")
    del world.overrides["bird_probe/items.jsonl"], world.overrides["bird_probe/MANIFEST.json"]

    world.overrides["probe_oodreal/MANIFEST.json"] = world.manifest({"items_probe.jsonl": sha(world.ood_items)})
    refuses("a_manifest_without_a_database_hash", world, world.pins(), "records no sha256 for dbs/pets_1.sqlite")
    del world.overrides["probe_oodreal/MANIFEST.json"]

    world.drop("probe_b4_v3/MANIFEST.json")
    refuses("a_manifest_missing_from_the_repo", world, world.pins(), "probe_b4_v3/MANIFEST.json is not in the dataset repo")
    world.put("probe_b4_v3/MANIFEST.json", world.manifest({"items.jsonl": sha(world.b4_items), "dbs/b4-1.sqlite": sha(world.db_bytes["b4-1"])}, suite="probe"))

    refuses("a_database_no_route_names", world, world.pins(routes={"bird": {}, "ood": {}, "b4v3": {}}), "no route says where this database comes from")
    refuses("an_archive_route_that_is_not_pinned", world, world.pins(routes={"bird": {"default": "archive:nowhere"}}), "which is not pinned")


def test_usage(world: World) -> None:
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        rc = prep.main(["--out-dir", str(world.root / "x"), "--suites", "bird,nope"])
    check("an_unknown_suite_is_refused_before_any_fetch", rc == 2 and "nope" in err.getvalue())
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        rc = prep.main(["--out-dir", "/var/tmp/ft_meta_prep_should_refuse"])
    check("an_output_directory_outside_tmp_is_refused", rc == 2 and "strictly inside /tmp" in err.getvalue())
    check("the_real_pins_name_the_decided_routes", prep.ROUTES_DEFAULT["bird"]["dbs/card_games.sqlite"] == "repo" and prep.ROUTES_DEFAULT["b4v3"]["default"] == "repo" and prep.ROUTES_DEFAULT["ood"]["default"] == "archive:ood" and prep.ROUTES_DEFAULT["bird"]["default"] == "archive:bird" and prep.CARD_GAMES["sha256"].startswith("ddd6c6c93eade4d8"))
    check("the_real_member_pins_carry_the_archives_root_folders", prep.ARCHIVES_DEFAULT["ood"]["member"] == "spider_data/database/{db}/{db}.sqlite" and prep.ARCHIVES_DEFAULT["bird"]["member"] == "dev_databases/{db}/{db}.sqlite")


def main() -> int:
    if os.name != "posix" or not Path("/tmp").is_dir():
        print("SKIPPED: the helper stages strictly inside /tmp; run this file inside the serve image")
        return 0
    test_path_safety()
    world = World(Path(tempfile.mkdtemp(prefix="ft_meta_prep_world_", dir="/tmp")))
    try:
        test_happy_path(world)
        test_routes_are_fixed(world)
        test_refusals(world)
        test_usage(world)
    finally:
        world.close()
    print(f"SUMMARY failures={len(FAILURES)}" + (f" tests={FAILURES}" if FAILURES else ""))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
