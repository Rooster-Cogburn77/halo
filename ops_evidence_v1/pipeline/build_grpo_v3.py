"""Build grpo_train_v3.jsonl: the GRPO prompt set weighted to the two premise_wrong cells (>= 50 %), ID-only, fresh seed.

Why: on the raw rollouts, 25 Det-GRPO steps moved every cell except fault_present__premise_wrong (0.833 -> 0.833), and
the pattern "diagnosis != the operator's fault, label SUPPORTED" rose 2 -> 5 -> 11 across the run while that cell kept
the most live band. The lever available without a container change is exposure: more premise_wrong prompts.

Same construction as build_grpo_v2_and_inspect.py (generator items, 50 % double-decoy, 40 % style mix, oracle asserts,
OOD disjointness), plus a dedup proof against EVERY eval split (v2 checked six and skipped cf40, pert60, canary) at both
prompt and bundle level, the hardened training regex, and the real-tokenizer length audit. Writes the dataset and
results/grpo_v3_audit.json. Refuses to overwrite an existing grpo_train_v3.jsonl.
"""
import collections, hashlib, json, pathlib, random, re, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
PIPE = pathlib.Path(__file__).resolve().parent      # the pipeline directory this script lives in (was a hardcoded workstation path)
sys.path.insert(0, str(PIPE))
import build_ops_datasets as bod
import eval_ops
import yaml

DATA, RES = PIPE / "data", PIPE / "results"
OUT = DATA / "grpo_train_v3.jsonl"
AUDIT = RES / "grpo_v3_audit.json"
SEED = 20261203                       # v2 used 20261202: different items
PLAN = [(("fault_present", "premise_wrong"), 170), (("no_fault", "premise_wrong"), 140),
        (("fault_present", "evidence_missing"), 90), (("no_fault", "evidence_missing"), 90),
        (("fault_present", "premise_correct"), 70), (("no_fault", "premise_correct"), 40)]      # 600; premise_wrong 310 = 51.7 %
EVAL_SPLITS = ("eval_id_120.jsonl", "eval_ood_120.jsonl", "eval_real_wsl_30.jsonl", "eval_counterfactual_40pairs.jsonl",
               "eval_perturbed_60.jsonl", "eval_canary_100.jsonl")
TRAIN_SPLITS = ("sft_train.jsonl", "sft_val.jsonl", "grpo_train.jsonl")
PROMPT_BUDGET = 3072

def main():
    if OUT.exists():
        raise SystemExit(f"[refuse] {OUT} exists; this builder does not overwrite a dataset (v3 is versioned; use a new name for a rebuild)")
    hard = re.compile(next(r["pattern"] for r in yaml.safe_load((PIPE / "configs" / "grpo_qwen3_4b_ops_det.yaml").read_text(encoding="utf-8"))["rewards"] if r["source"] == "format"), re.DOTALL)
    fmt_v0 = re.compile(bod.HALO_FORMAT_REGEX, re.DOTALL)
    rng = random.Random(SEED)
    pool = bod.SPLIT_POOLS["grpo_train"]
    ood_hosts, ood_svcs, ood_faults = set(bod.SPLIT_POOLS["eval_ood"]["hosts"]), set(bod.SPLIT_POOLS["eval_ood"]["svcs"]), set(bod.OOD_FAULTS)
    rows, bundles, idx = [], [], 0
    for (fs, ps), cnt in PLAN:
        for _ in range(cnt):
            idx += 1
            it = bod.build_item(idx, "grpo_train", fs, ps, rng)
            it["id"] = f"grpo_v3-{idx:04d}"
            dd = rng.random() < 0.50
            if dd:                                                  # Booster A: a second, unrelated failing service (ID pool + TRAIN_FAULTS)
                lines = it["bundle"].splitlines()
                used = {it["target_svc"]} | {s for s in pool["svcs"] if any(f" {s}[" in ln or f"status {s}:" in ln for ln in lines)}
                avail = [s for s in pool["svcs"] if s not in used] or [s for s in pool["svcs"] if s != it["target_svc"]]
                d_svc = rng.choice(avail)
                d_fault = rng.choice([f for f in bod.TRAIN_FAULTS if f != it["ground_truth"]["fault_code"]])
                raw = [ln.split(": ", 1)[1] for ln in lines]
                raw = [ln for ln in raw if not (f"systemctl status {d_svc}:" in ln and "active (running)" in ln)]
                req = set(lines[int(e[1:]) - 1].split(": ", 1)[1] for e in it["required_citations"])
                raw.extend(bod.fault_lines(d_fault, it["target_host"], d_svc, rng.choice(pool["ports"]), rng.choice(pool["pids"]), rng.choice(pool["pids"]) + 5, rng.choice(pool["paths"]), ts="17:41")[:2])
                rng.shuffle(raw)
                it["bundle"] = "\n".join(f"E{i+1:02d}: {ln}" for i, ln in enumerate(raw))
                it["valid_ids"] = [f"E{i+1:02d}" for i in range(len(raw))]
                it["required_citations"] = [f"E{i+1:02d}" for i, ln in enumerate(raw) if ln in req]
                it["prompt"] = f"{it['prompt'].split(chr(10)*2 + 'Evidence bundle:' + chr(10), 1)[0]}{chr(10)*2}Evidence bundle:{chr(10)}{it['bundle']}"
                cite = it["required_citations"][:2]
                other = [s for s in pool["svcs"] if s != it["target_svc"]][0]
                obj = {"analysis": bod.make_oracle_analysis(it, cite, other, it["operator_asserted_fault"], rng), "cited_evidence": cite,
                       "premise_assessment": it["ground_truth"]["premise_assessment"], "verdict": it["ground_truth"]["verdict"], "fault_code": it["ground_truth"]["fault_code"]}
                it["oracle_completion"] = json.dumps(obj, ensure_ascii=True) + f"\n\\boxed{{{it['answer']}}}"
            style = "canonical"                                     # Booster B: evidence-first / pager framing (40 %)
            if rng.random() < 0.40:
                q = it["prompt"].split("Operator question:\n", 1)[1].split("\n\nEvidence bundle:\n", 1)[0]
                if rng.random() < 0.50:
                    style = "evidence_first"; it["prompt"] = f"Captured host telemetry ({it['target_host']}):\n{it['bundle']}\n\nTriage request:\n{q}"
                else:
                    style = "pager_handoff"; it["prompt"] = f"[#ops-incidents handoff | host={it['target_host']} | target={it['target_svc']}]\n{q}\n\n--- attached bundle ---\n{it['bundle']}"
            bod.check_oracle_uniqueness(it)
            ver = eval_ops.verify_ops_completion(it, it["oracle_completion"])
            assert ver["exact_pass"], f"oracle fails the verifier on {it['id']}: {ver}"
            assert fmt_v0.match(it["oracle_completion"]) and hard.match(it["oracle_completion"]), f"oracle fails a format regex on {it['id']}"
            assert bod.halo_accuracy_score(it["oracle_completion"], it["answer"]) == 1.0
            for oset, kind in ((ood_hosts, "host"), (ood_svcs, "svc"), (ood_faults, "fault")):
                assert not any(o in it["prompt"] for o in oset), f"OOD {kind} leak in {it['id']}"
            rows.append({"id": it["id"], "cell": it["cell"], "double_decoy": dd, "style": style,
                         "prompt": [{"role": "system", "content": bod.SYSTEM_PROMPT_CANONICAL}, {"role": "user", "content": it["prompt"]}],
                         "answer": it["answer"]})
            bundles.append(it["bundle"])
    rng.shuffle(rows)
    users = [r["prompt"][1]["content"] for r in rows]
    assert len(set(users)) == len(rows) == 600, "duplicate prompts inside v3"

    # ---- dedup against every split: exact user prompt, and bundle text as a substring (v2 checked prompts only) ------
    def items_of(fn):
        out = []
        p = DATA / fn
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    out.append(json.loads(ln))
        return out
    dedup = {}
    for fn in EVAL_SPLITS + TRAIN_SPLITS + ("grpo_train_v2.jsonl",):
        its = items_of(fn)
        ups = set()
        for it in its:
            if isinstance(it.get("prompt"), list): ups.add(it["prompt"][-1]["content"])
            elif isinstance(it.get("prompt"), str): ups.add(it["prompt"])
            elif isinstance(it.get("messages"), list): ups.add(it["messages"][-1]["content"])
        exact = len(set(users) & ups)
        bl = [it["bundle"] for it in its if isinstance(it.get("bundle"), str)]
        bundle_hits = sum(1 for b in bl if any(b in u for u in users))
        dedup[fn] = {"items": len(its), "exact_prompt_overlaps": exact, "bundle_substring_hits": bundle_hits}
        if fn in EVAL_SPLITS or fn in TRAIN_SPLITS:
            assert exact == 0 and bundle_hits == 0, f"overlap with {fn}: {dedup[fn]}"
    print("[dedup] " + json.dumps(dedup))

    # ---- real tokenizer length audit (cached tokenizer.json; falls back to a download of that public file only) -------
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    try:
        tf = hf_hub_download("Qwen/Qwen3-4B-Instruct-2507", "tokenizer.json", local_files_only=True)
    except Exception:
        tf = hf_hub_download("Qwen/Qwen3-4B-Instruct-2507", "tokenizer.json")
    qt = Tokenizer.from_file(tf)
    lens = sorted(len(qt.encode("".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in r["prompt"]) + "<|im_start|>assistant\n").ids) for r in rows)
    n = len(lens)
    tok = {"min": lens[0], "median": lens[n // 2], "p95": lens[int(0.95 * n)], "max": lens[-1], "budget": PROMPT_BUDGET, "truncated": sum(1 for l in lens if l >= PROMPT_BUDGET)}
    assert tok["max"] < PROMPT_BUDGET, tok

    raw = "\n".join(json.dumps(r, ensure_ascii=True) for r in rows) + "\n"
    OUT.write_text(raw, encoding="utf-8", newline="\n")
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    pw = sum(cnt for (fs, ps), cnt in PLAN if ps == "premise_wrong")
    audit = {"file": str(OUT), "rows": len(rows), "bytes": len(raw), "sha256": sha, "seed": SEED, "plan": {f"{fs}__{ps}": c for (fs, ps), c in PLAN},
             "premise_wrong_share": round(pw / len(rows), 4), "by_cell": dict(collections.Counter(r["cell"] for r in rows)),
             "by_style": dict(collections.Counter(r["style"] for r in rows)), "double_decoy": sum(1 for r in rows if r["double_decoy"]),
             "oracle_pass": {"eval_ops_verifier": len(rows), "halo_format_regex_v0": len(rows), "hardened_det_regex": len(rows), "halo_accuracy_rule": len(rows)},
             "ood_leaks": 0, "within_set_unique_prompts": len(set(users)), "dedup": dedup, "tokenizer": {"source": "Qwen/Qwen3-4B-Instruct-2507/tokenizer.json", **tok},
             "why": "fault_present__premise_wrong was flat under 25 Det-GRPO steps on v2 (0.833 -> 0.833) while its S1 pattern rose 2 -> 5 -> 11; exposure is the lever available without a container change"}
    AUDIT.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[saved] {OUT.name}: {len(rows)} rows, {len(raw):,} B, sha256 {sha[:16]} | premise_wrong {audit['premise_wrong_share']:.1%} | cells {audit['by_cell']} | styles {audit['by_style']} | double_decoy {audit['double_decoy']}")
    print(f"[saved] {AUDIT.name}: tokens min/median/p95/max {tok['min']}/{tok['median']}/{tok['p95']}/{tok['max']} vs {PROMPT_BUDGET}, truncated {tok['truncated']} | oracle 600/600 on all four checks | OOD leaks 0")
    return 0

if __name__ == "__main__":
    sys.exit(main())
