"""Extract the per-step trainer metrics from a Halo online-GRPO trainer log into a small JSON artifact (AGENTS.md:103: a file
over 10 MB is left out of the App's copy and still counts toward the 100 MB cap, so the 27 MB logs are not committed).
Each step's metric line is a Python dict literal printed by the trainer; it is parsed literally and kept whole."""
import ast, hashlib, json, pathlib, re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
P = pathlib.Path(__file__).resolve().parent.parent / "pipeline" / "results"
RUNS = {"grpo_det-v3-test_trainer_6b108aa8.log": ("grpo-det-v3-light12-v2", "6b108aa8", "grpo_v3v2_trainer_metrics.json"),
        "grpo_smoke_trainer_6b0fb20c.log": ("grpo-det-smoke-light12-v2", "6b0fb20c", "grpo_smoke_v2_trainer_metrics.json")}
for log, (run, job, out) in RUNS.items():
    p = P / log
    if not p.exists(): print(f"  [absent] {log}"); continue
    steps = []
    with open(p, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.search(r"(\{'loss':.*?\})", line)
            if m:
                try: steps.append(ast.literal_eval(m.group(1)))
                except Exception as ex: print(f"  [skip] unparsable metric line in {log}: {type(ex).__name__}")
    doc = {"run": run, "trainer_job": job, "source_log": log, "source_log_bytes": p.stat().st_size, "source_log_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
           "note": "the per-step metric records exactly as the trainer printed them; the full log is not committed (AGENTS.md:103, 10 MB)", "steps": steps}
    (P / out).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    keys = sorted(steps[0]) if steps else []
    print(f"  {out}: {len(steps)} steps, {(P / out).stat().st_size:,} B | source {log} {p.stat().st_size:,} B | metric keys {len(keys)}: {keys[:8]}...")
