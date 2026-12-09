"""ft-meta lane: BIRD-train ingest ([OP] packet item 2, design §21).

$0 local staging for the Stage-1 SFT mixture. Stages:

1. **extract** — stream the 69 official train `.sqlite` files out of
   `train.zip`'s nested `train_databases.zip` (skipping `__MACOSX`) into
   `--work-dir/official_dbs/`.
2. **normalize** — WAL-mode DBs (header `write_ver == 2`, the card_games defect
   class, design §20.1) are converted with file-open + `VACUUM INTO` from an
   UNMUTATED copy into `--work-dir/dbs/`; non-WAL DBs are copied through. Both
   SHAs are recorded in the report. (Train measured: 0 WAL DBs.)
3. **zero-overlap (HARD ASSERTS, fail-fast)** — every train `db_id` outside
   DEV_11; every normalized question absent from dev-1106 AND Spider ood_real.
   Any hit aborts (exit 2).
4. **QA — ONE SUBPROCESS PER DB, shard files + resume.** The locked
   `execute_readonly` deserializes the WHOLE image privately (peak ≈ 2x DB
   size), and this box runs with ~12 GB free — the 5.2 GB bike_share DB killed
   the first monolithic run (MemoryError at deserialize). Each DB therefore gets
   a fresh subprocess (OS reclaims everything on exit; retry once; on second
   failure the DB's items are EXCLUDED and the reason recorded). Schema/samples
   come from a read-only FILE connection (no second in-memory copy). Every
   golden runs through the locked `execute_readonly` (authorizer whitelist, 5e7
   VM budget, 10k row cap). **Time-dependent golds are HARD-EXCLUDED**
   (`scan_timed_gold` — the bird-707-0007 defect class, design §20.6): training
   targets must be wall-clock-stable.
5. **render + cap** — the SAME locked probe-contract rendering
   (`ingest_bird.render_item_prompt`) per item; `prompt_chars` recorded;
   `over_cap` flagged above `--prompt-char-cap` (the builder excludes; dev is
   never touched). Exact tokenized lengths need the Muse-Glimmer tokenizer —
   NOT local and HF API calls are out of bounds while `[OP]` is away — so the
   report carries the conservative estimator (chars / 3.0) and `--tokenizer-dir`
   is wired for the exact measurement once `[OP]` authorizes the read-only fetch
   (design §21, flagged decision). The in-container sft.sh preflight enforces
   lengths with the REAL tokenizer at job time.

Output: `--out/items_train.jsonl` (deterministic sort by (db_id, question); no
wall-clock fields) + `--out/ingest_report.json` (counts, exclusions, WAL
normalizations + SHAs, overlap results, per-DB shard status incl. any excluded
DBs, length stats). Shards live in `--out/shards/` and make the run resumable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path

from ingest_bird import render_item_prompt, scan_timed_gold
from sql_verifier import execute_readonly

DEV_11 = frozenset(
    {
        "california_schools", "financial", "toxicology", "card_games", "codebase_community",
        "superhero", "formula_1", "european_football_2", "thrombosis_prediction",
        "student_club", "debit_card_specializing",
    }
)

CHARS_PER_TOKEN_CONSERVATIVE = 3.0  # overestimates tokens (SQL/BPE ~3.2-4.0 chars/token)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def norm_question(q: str) -> str:
    return " ".join(str(q).split()).lower()


def extract_official(train_zip: Path, work_dir: Path) -> None:
    official = work_dir / "official_dbs"
    official.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(train_zip) as outer:
        if "train/train.json" in outer.namelist():
            tj = outer.extract("train/train.json", work_dir)
            extracted = Path(tj)
            final = work_dir / "train.json"
            if extracted != final:
                shutil.move(str(extracted), str(final))
        inner_names = [n for n in outer.namelist() if n.lower().endswith(".zip") and "__MACOSX" not in n]
        if len(inner_names) != 1:
            raise SystemExit(f"expected exactly one nested zip, got {inner_names}")
        with outer.open(inner_names[0]) as raw:
            with zipfile.ZipFile(raw) as inner:
                entries = [n for n in inner.namelist() if n.lower().endswith(".sqlite") and "__MACOSX" not in n]
                print(f"inner sqlite entries: {len(entries)}", flush=True)
                done = 0
                for n in sorted(entries):
                    target = official / Path(n).name
                    if target.exists() and target.stat().st_size == inner.getinfo(n).file_size:
                        done += 1
                        continue
                    with inner.open(n) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=1 << 22)
                    done += 1
                    if done % 10 == 0:
                        print(f"extracted {done}/{len(entries)}", flush=True)


def write_ver(path: Path) -> int:
    with open(path, "rb") as fh:
        return fh.read(32)[18]


def normalize_one(work_dir: Path, db_id: str) -> dict | None:
    """official -> dbs for ONE db; returns provenance when WAL-normalized."""
    official = work_dir / "official_dbs" / f"{db_id}.sqlite"
    dest = work_dir / "dbs" / f"{db_id}.sqlite"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return None
    if write_ver(official) == 2:
        with tempfile.TemporaryDirectory() as td:
            copy = Path(td) / official.name
            shutil.copyfile(official, copy)
            con = sqlite3.connect(f"file:{copy}?mode=rw", uri=True)
            con.execute("VACUUM INTO '{}'".format(str(dest).replace("'", "''")))
            con.close()
        return {"official_sha256": sha256_bytes(official.read_bytes()), "normalized_sha256": sha256_bytes(dest.read_bytes())}
    shutil.copyfile(official, dest)
    return None


def qa_one_db(args: argparse.Namespace) -> int:
    """Subprocess entry: QA every item of ONE db -> shard jsonl + meta.
    Exit 0 = ok; 3 = MemoryError (caller retries, then excludes)."""
    db_id = args.qa_one_db
    work_dir = args.work_dir
    out_dir = args.out
    shards = out_dir / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    shard_path = shards / f"{db_id}.jsonl"
    meta_path = shards / f"{db_id}.meta.json"

    train = json.load(open(work_dir / "train.json", encoding="utf-8"))
    rows = [r for r in train if r["db_id"] == db_id]
    rows.sort(key=lambda r: norm_question(r["question"]))

    db_path = work_dir / "dbs" / f"{db_id}.sqlite"
    # schema + samples via a read-only FILE connection (no second in-memory copy)
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    ddls = [
        (name, sql)
        for name, sql in con.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]
    samples: dict[str, list[tuple]] = {}
    colnames: dict[str, list[str]] = {}
    for name, _sql in ddls:
        cur = con.execute(f'SELECT * FROM "{name}" LIMIT 3')
        colnames[name] = [d[0] for d in cur.description] if cur.description else []
        samples[name] = cur.fetchall()
    con.close()

    data = db_path.read_bytes()
    db_sha = hashlib.sha256(data).hexdigest()

    items: list[dict] = []
    reasons: Counter = Counter()
    timed = 0
    t0 = time.time()
    try:
        for r in rows:
            if scan_timed_gold(r["SQL"]):
                timed += 1
                reasons["timed-gold-excluded"] += 1
                continue
            v = execute_readonly(data, r["SQL"])
            if not v.passed:
                reasons[v.reason] += 1
                continue
            if not v.rows:
                reasons["empty-result"] += 1
                continue
            evidence = str(r.get("evidence") or "").strip()
            prompt = render_item_prompt(ddls, samples, colnames, evidence, r["question"])
            items.append(
                {
                    "suite": "bird_train",
                    "band": "bird",
                    "db_id": db_id,
                    "domain": f"bird:{db_id}",
                    "question": r["question"],
                    "evidence": evidence,
                    "prompt": prompt,
                    "prompt_chars": len(prompt),
                    "over_cap": len(prompt) > args.prompt_char_cap,
                    "gold_sql": r["SQL"],
                    "gold_rows": [list(row) for row in v.rows],
                    "ordered": False,
                    "tables": [name for name, _sql in ddls],
                    "db_file": f"{db_id}.sqlite",
                    "db_sha256": db_sha,
                }
            )
    except MemoryError:
        meta = {"db": db_id, "done": False, "error": "MemoryError", "n_source": len(rows), "qa_secs": round(time.time() - t0, 1)}
        meta_path.write_text(json.dumps(meta, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"[{db_id}] MemoryError after {len(items)} items", flush=True)
        return 3
    meta = {
        "db": db_id,
        "done": True,
        "n_source": len(rows),
        "n_items": len(items),
        "timed_gold_excluded": timed,
        "exclusions": dict(reasons),
        "db_sha256": db_sha,
        "qa_secs": round(time.time() - t0, 1),
    }
    with shard_path.open("w", encoding="utf-8", newline="\n") as fh:
        for it in items:
            fh.write(json.dumps(it, sort_keys=True, ensure_ascii=False) + "\n")
    meta_path.write_text(json.dumps(meta, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[{db_id}] ok: {len(items)}/{len(rows)} items, excl={dict(reasons)} timed={timed} ({meta['qa_secs']}s)", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train-zip", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dev-json", type=Path, required=True)
    ap.add_argument("--spider-items", type=Path, required=True)
    ap.add_argument("--prompt-char-cap", type=int, default=14000)
    ap.add_argument("--tokenizer-dir", type=Path, default=None)
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--qa-one-db", default=None, help=argparse.SUPPRESS)  # subprocess entry
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)

    # --- subprocess mode: one DB, shard out ---------------------------------------
    if args.qa_one_db:
        return qa_one_db(args)

    report: dict = {"prompt_char_cap": args.prompt_char_cap, "tokenizer": "ESTIMATOR(chars/3.0) — exact pending [OP]"}
    t_start = time.time()

    # --- 1. extract + 2. normalize (all DBs; normalize is a fast no-op when done) ---
    if not args.skip_extract:
        extract_official(args.train_zip, args.work_dir)
    (args.work_dir / "dbs").mkdir(parents=True, exist_ok=True)
    wal = {}
    for src in sorted((args.work_dir / "official_dbs").glob("*.sqlite")):
        prov = normalize_one(args.work_dir, src.stem)
        if prov:
            wal[src.stem] = prov
    report["wal_normalized_dbs"] = wal
    print(f"WAL normalizations: {len(wal)}", flush=True)

    train = json.load(open(args.work_dir / "train.json", encoding="utf-8"))
    print(f"train items: {len(train)}", flush=True)

    # --- 3. zero-overlap HARD ASSERTS ------------------------------------------------
    dev = json.load(open(args.dev_json, encoding="utf-8"))
    spider_items = [json.loads(l) for l in open(args.spider_items, encoding="utf-8") if l.strip()]
    dev_q = {norm_question(r["question"]) for r in dev}
    spider_q = {norm_question(r["question"]) for r in spider_items}
    dev_db = {r["db_id"] for r in dev}
    overlap = Counter()
    hits = []
    for r in train:
        nq = norm_question(r["question"])
        if nq in dev_q:
            overlap["dev_questions"] += 1
            hits.append(("dev_question", r["db_id"], r["question"][:80]))
        if nq in spider_q:
            overlap["spider_questions"] += 1
            hits.append(("spider_question", r["db_id"], r["question"][:80]))
        if r["db_id"] in dev_db or r["db_id"] in DEV_11:
            overlap["dev_dbs"] += 1
            hits.append(("dev_db", r["db_id"], ""))
    report["zero_overlap"] = dict(overlap)
    if overlap:
        report["overlap_hits_sample"] = hits[:20]
        (args.out / "ingest_report.json").write_text(json.dumps(report, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"FATAL zero-overlap violation: {dict(overlap)}; sample: {hits[:5]}", file=sys.stderr)
        return 2
    print(f"zero-overlap: CLEAN (dev_q={len(dev_q)} spider_q={len(spider_q)} dev_dbs={len(dev_db)})", flush=True)

    # --- 4. per-DB subprocess QA with resume + retry ----------------------------------
    db_ids = sorted({r["db_id"] for r in train})
    shards = args.out / "shards"
    shards.mkdir(exist_ok=True)
    db_status: dict[str, dict] = {}
    for db_id in db_ids:
        meta_path = shards / f"{db_id}.meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("done"):
                db_status[db_id] = meta
                print(f"[{db_id}] shard exists, skipping", flush=True)
                continue
        rc = subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--qa-one-db", db_id]).returncode
        if rc == 3:
            # one retry in a fresh process; then exclude the DB (recorded)
            print(f"[{db_id}] MemoryError — retrying once in a fresh process", flush=True)
            rc = subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--qa-one-db", db_id]).returncode
        if rc != 0:
            db_status[db_id] = {"db": db_id, "done": False, "error": f"exit {rc}", "excluded_items": sum(1 for r in train if r["db_id"] == db_id)}
            print(f"[{db_id}] EXCLUDED (exit {rc})", flush=True)
            continue
        db_status[db_id] = json.loads(meta_path.read_text(encoding="utf-8"))

    # --- 5. aggregate shards -----------------------------------------------------------
    items: list[dict] = []
    for db_id in db_ids:
        shard = shards / f"{db_id}.jsonl"
        if shard.exists():
            items.extend(json.loads(l) for l in shard.open(encoding="utf-8") if l.strip())
    items.sort(key=lambda it: (it["db_id"], norm_question(it["question"])))
    for i, it in enumerate(items):
        it["item_id"] = f"birdtrain-{i:05d}"

    length_chars = sorted(it["prompt_chars"] for it in items)

    def pct(p: float) -> int:
        return length_chars[min(int(len(length_chars) * p), len(length_chars) - 1)] if length_chars else 0

    over_cap = sum(1 for it in items if it["over_cap"])
    exclusions = Counter()
    timed_total = 0
    for st in db_status.values():
        if st.get("done"):
            exclusions.update(st.get("exclusions", {}))
            timed_total += st.get("timed_gold_excluded", 0)
        else:
            exclusions["db-excluded:" + st.get("error", "?")] += st.get("excluded_items", 0)

    report.update(
        {
            "n_train": len(train),
            "n_items": len(items),
            "n_over_cap": over_cap,
            "timed_gold_excluded": timed_total,
            "qa_exclusions": dict(exclusions),
            "db_status": {k: {"done": v.get("done"), "n_items": v.get("n_items"), "error": v.get("error")} for k, v in sorted(db_status.items())},
            "prompt_chars": {"min": length_chars[0] if length_chars else 0, "p50": pct(0.5), "p90": pct(0.9), "max": pct(1.0)},
            "est_tokens_cons": {"p50": round(pct(0.5) / CHARS_PER_TOKEN_CONSERVATIVE), "p90": round(pct(0.9) / CHARS_PER_TOKEN_CONSERVATIVE), "max": round((length_chars[-1] if length_chars else 0) / CHARS_PER_TOKEN_CONSERVATIVE)},
        }
    )
    items_path = args.out / "items_train.jsonl"
    with items_path.open("w", encoding="utf-8", newline="\n") as fh:
        for it in items:
            fh.write(json.dumps(it, sort_keys=True, ensure_ascii=False) + "\n")
    report["qa_wall_secs_total"] = round(time.time() - t_start, 1)  # report-only
    (args.out / "ingest_report.json").write_text(json.dumps(report, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in ("n_train", "n_items", "n_over_cap", "timed_gold_excluded", "qa_exclusions", "prompt_chars")}, sort_keys=True))
    print(f"report: {args.out / 'ingest_report.json'} | items: {items_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
