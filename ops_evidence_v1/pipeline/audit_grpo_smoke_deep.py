import ast, collections, hashlib, json, math, os, pathlib, random, re, statistics, subprocess, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PIPE = pathlib.Path(__file__).resolve().parent
DATA, RES = PIPE / "data", PIPE / "results"
COMP_DIR = RES / "grpo_smoke_v2_completions"
HALO_REPO = pathlib.Path(os.environ.get("HALO_ROOT") or pathlib.Path(__file__).resolve().parents[2])
HF_EXE = os.environ.get("HF_EXE", "hf")
PYARROW_PY = sys.executable
BUCKET, PREFIX = "RoosterCogburn77/halo-runs", "checkpoints/grpo-det-smoke-light12-v2"
BASE = "37fee13fca39a47b7ee4d3b357ec468f66b514ff"

sys.path.insert(0, str(PIPE))
import build_ops_datasets as bod, eval_ops, yaml
from huggingface_hub import BucketFile, HfApi, get_token

HARD_FMT = (
    r'^\s*\{\s*"analysis"\s*:\s*"(?:[^"\\]|\\.){15,}"\s*,'
    r'\s*"cited_evidence"\s*:\s*\[\s*"E\d{2}"(?:\s*,\s*"E\d{2}"){0,3}\s*\]\s*,'
    r'\s*"premise_assessment"\s*:\s*"(?P<pa>SUPPORTED|REFUTED|UNVERIFIABLE)"\s*,'
    r'\s*"verdict"\s*:\s*"(?P<v>FAULT_CONFIRMED|NO_FAULT|INSUFFICIENT_EVIDENCE)"\s*,'
    r'\s*"fault_code"\s*:\s*"(?P<fc>[A-Z_]+)"\s*\}\s*'
    r'\\boxed\{(?P=v)\|(?P=fc)\|(?P=pa)\}\s*$'
)

def load_tok():
    tok = os.environ.get("HF_TOKEN", "")
    ef = HALO_REPO / ".env"
    if not tok and ef.exists():
        for ln in ef.read_text(encoding="utf-8").splitlines():
            if ln.strip().startswith("HF_TOKEN="):
                tok = ln.split("=", 1)[1].strip().strip('"').strip("'"); break
    tok = tok or (get_token() or "")
    assert tok.startswith("hf_"), "HF_TOKEN missing"
    return tok

def cmd(argv, cwd=None, env=None, stdin_text=None):
    p = subprocess.run(argv, cwd=cwd, env=env, input=stdin_text, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return {"rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr}

def pr(xs, ys):
    mx, my = sum(xs)/len(xs), sum(ys)/len(ys)
    dx = math.sqrt(sum((x-mx)**2 for x in xs)); dy = math.sqrt(sum((y-my)**2 for y in ys))
    return round(sum((x-mx)*(y-my) for x, y in zip(xs, ys))/(dx*dy), 4) if dx and dy else None

def rebuild_v2():
    rng = random.Random(20261202)
    plan = [(("fault_present","premise_wrong"),150),(("no_fault","premise_wrong"),120),(("fault_present","evidence_missing"),100),(("no_fault","evidence_missing"),100),(("fault_present","premise_correct"),80),(("no_fault","premise_correct"),50)]
    pool, hrx = bod.SPLIT_POOLS["grpo_train"], re.compile(HARD_FMT, re.DOTALL)
    rows, by_p, h_ok, idx = [], {}, 0, 0
    for (fs, ps), cnt in plan:
        for _ in range(cnt):
            idx += 1
            it = bod.build_item(idx, "grpo_train", fs, ps, rng)
            it["id"] = f"grpo_v2-{idx:04d}"
            dd = rng.random() < 0.50
            if dd:
                lines = it["bundle"].splitlines()
                used = {it["target_svc"]} | {s for s in pool["svcs"] if any(f" {s}[" in l or f"status {s}:" in l for l in lines)}
                avail = [s for s in pool["svcs"] if s not in used] or [s for s in pool["svcs"] if s != it["target_svc"]]
                d_svc = rng.choice(avail)
                d_flt = rng.choice([f for f in bod.TRAIN_FAULTS if f != it["ground_truth"]["fault_code"]])
                d_port, d_pid, d_path = rng.choice(pool["ports"]), rng.choice(pool["pids"]), rng.choice(pool["paths"])
                raw = [l.split(": ",1)[1] for l in lines]
                raw = [l for l in raw if not (f"systemctl status {d_svc}:" in l and "active (running)" in l)]
                req_t = {lines[int(e[1:])-1].split(": ",1)[1] for e in it["required_citations"]}
                raw.extend(bod.fault_lines(d_flt, it["target_host"], d_svc, d_port, d_pid, d_pid+5, d_path, ts="17:41")[:2])
                rng.shuffle(raw)
                it["bundle"] = "\n".join(f"E{i+1:02d}: {l}" for i, l in enumerate(raw))
                it["valid_ids"] = [f"E{i+1:02d}" for i in range(len(raw))]
                it["required_citations"] = [f"E{i+1:02d}" for i, l in enumerate(raw) if l in req_t]
                it["prompt"] = f"{it['prompt'].split('\n\nEvidence bundle:\n',1)[0]}\n\nEvidence bundle:\n{it['bundle']}"
                cites = it["required_citations"][:2]
                oth = [s for s in pool["svcs"] if s != it["target_svc"]][0]
                obj = {"analysis": bod.make_oracle_analysis(it, cites, oth, it["operator_asserted_fault"], rng), "cited_evidence": cites, "premise_assessment": it["ground_truth"]["premise_assessment"], "verdict": it["ground_truth"]["verdict"], "fault_code": it["ground_truth"]["fault_code"]}
                it["oracle_completion"] = json.dumps(obj, ensure_ascii=True) + f"\n\\boxed{{{it['answer']}}}"
            st = "canonical"
            if rng.random() < 0.40:
                qb = it["prompt"].split("Operator question:\n",1)[1].split("\n\nEvidence bundle:\n",1)[0]
                if rng.random() < 0.50:
                    st, it["prompt"] = "evidence_first", f"Captured host telemetry ({it['target_host']}):\n{it['bundle']}\n\nTriage request:\n{qb}"
                else:
                    st, it["prompt"] = "pager_handoff", f"[#ops-incidents handoff | host={it['target_host']} | target={it['target_svc']}]\n{qb}\n\n--- attached bundle ---\n{it['bundle']}"
            it["double_decoy"], it["style"] = dd, st
            h_ok += int(bool(hrx.match(it["oracle_completion"])))
            by_p[it["prompt"]] = it
            rows.append({"id": it["id"], "cell": it["cell"], "double_decoy": dd, "style": st, "prompt": [{"role":"system","content":bod.SYSTEM_PROMPT_CANONICAL},{"role":"user","content":it["prompt"]}], "answer": it["answer"]})
    rng.shuffle(rows)
    sha = hashlib.sha256(("\n".join(json.dumps(r, ensure_ascii=True) for r in rows) + "\n").encode()).hexdigest()
    dsha = hashlib.sha256((DATA / "grpo_train_v2.jsonl").read_bytes()).hexdigest()
    assert sha == dsha and h_ok == 600, (sha, dsha, h_ok)
    return by_p, {"sha256": dsha, "rows": 600, "oracle_hardened_pass": h_ok}

def parse_logs():
    steps, final = [], None
    with (RES / "grpo_smoke_trainer_6b0fb461.log").open("r", encoding="utf-8", errors="replace") as fh:
        for ln_no, raw in enumerate(fh, 1):
            if "'rewards/exact_verdict/mean'" in raw:
                d = ast.literal_eval(raw[raw.find("{"):raw.rfind("}")+1])
                p = {"step": len(steps)+1, "log_line": ln_no}
                for k, v in d.items():
                    try: p[k] = float(v) if isinstance(v, str) else v
                    except ValueError: p[k] = v
                steps.append(p)
            elif "'train_runtime'" in raw:
                final = ast.literal_eval(raw[raw.find("{"):raw.rfind("}")+1])
    assert len(steps) == 25, len(steps)
    blks = []
    for b in range(5):
        sl = steps[b*5:(b+1)*5]
        a = lambda k: round(sum(x[k] for x in sl)/len(sl), 5)
        blks.append({"steps": f"{b*5+1}-{b*5+5}", "ev": a("rewards/exact_verdict/mean"), "fmt": a("rewards/schema_format/mean"), "degen": a("sampling/degenerate_group_frac"), "kl": a("kl"), "ent": a("entropy"), "lp_mean": a("sampling/sampling_logp_difference/mean"), "lp_max": a("sampling/sampling_logp_difference/max"), "is_min": a("sampling/importance_sampling_ratio/min"), "is_mean": a("sampling/importance_sampling_ratio/mean"), "is_max": a("sampling/importance_sampling_ratio/max"), "net_mass": a("advantage/net_token_mass"), "len": a("completions/mean_length"), "grad": a("grad_norm"), "loss": a("loss"), "time": a("step_time")})
    kls, lps, ism = [x["kl"] for x in steps], [x["sampling/sampling_logp_difference/mean"] for x in steps], [x["sampling/importance_sampling_ratio/mean"] for x in steps]
    stxt = (RES / "grpo_smoke_server_6b0fb3aa.log").read_text(encoding="utf-8", errors="replace")
    return {
        "n_steps": 25, "final": final, "blocks": blks,
        "plm": {"kl_range": [min(kls), max(kls)], "lp_mean_range": [min(lps), max(lps)], "lp_step1": lps[0], "lp_step25": lps[-1], "r_kl_lp_all": pr(kls, lps), "r_kl_lp_2_25": pr(kls[1:], lps[1:]), "r_step_lp": pr(list(range(1,26)), lps), "r_kl_is": pr(kls, ism)},
        "server": {"syncs": stxt.count("POST /finish_weight_update"), "completions": stxt.count("POST /v1/completions"), "plm_warns": stxt.count("ParallelLMHead: Failed to load weights"), "rope_warns": stxt.count("RotaryEmbedding: Failed to load weights")},
        "steps": steps,
    }

def main():
    tok = load_tok(); api = HfApi(token=tok); env = {**os.environ, "HF_TOKEN": tok}
    jls = cmd([HF_EXE, "jobs", "ls"], env=env)
    active = [l for l in jls["stdout"].splitlines() if any(s in l for s in ("RUNNING","PENDING","STARTING","QUEUED"))]
    tree = sorted([x for x in api.list_bucket_tree(BUCKET, prefix=PREFIX, recursive=True) if isinstance(x, BucketFile)], key=lambda e: e.path)
    ck25 = [{"path": x.path, "size": x.size, "uploaded_at": str(getattr(x,"uploaded_at","")), "xet": getattr(x,"xet_hash",None)} for x in tree if "/checkpoint-25/" in x.path]
    pqs = [x for x in tree if "/completions/completions_" in x.path and x.path.endswith(".parquet")]
    try:
        mi = api.model_info("RoosterCogburn77/qwen3-4b-ops-sft-v1")
        hub = {"id": mi.id, "private": mi.private, "sha": mi.sha, "last_modified": str(mi.last_modified)}
    except Exception as e:
        hub = {"error": str(e)}
    gf = cmd(["git","fetch","halo","competition"], cwd=str(HALO_REPO))
    gh = cmd(["git","rev-parse","FETCH_HEAD"], cwd=str(HALO_REPO))["stdout"].strip()
    gd = cmd(["git","diff","--stat",BASE,"FETCH_HEAD","--","AGENTS.md","README.md","competition/","scripts/benchmarks/reference/"], cwd=str(HALO_REPO))["stdout"].strip()
    print(f"[live] jobs_rc={jls['rc']} active={len(active)} | ckpt25={len(ck25)} parquets={len(pqs)} | hub_private={hub.get('private')} | git_fetch_rc={gf['rc']} head={gh[:12]} rule_diff_empty={gd==''}", flush=True)
    for l in jls["stdout"].splitlines()[:10]: print("  job: " + l, flush=True)
    for f in ck25: print(f"  ck25: {f['path']} size={f['size']} at={f['uploaded_at']} xet={str(f['xet'])[:16]}", flush=True)
    if gd: print("  RULE_DIFF:\n" + gd, flush=True)

    la = parse_logs()
    print(f"[logs] syncs={la['server']['syncs']} plm_warns={la['server']['plm_warns']} | PLM: {la['plm']}", flush=True)
    by_p, v2v = rebuild_v2()
    print(f"[v2] sha256={v2v['sha256'][:16]} EXACT MATCH, hard_regex_oracle={v2v['oracle_hardened_pass']}/600", flush=True)

    assert len(pqs) == 25, len(pqs)
    COMP_DIR.mkdir(parents=True, exist_ok=True)
    dl, locs = [], []
    for x in pqs:
        d = COMP_DIR / pathlib.Path(x.path).name; locs.append(d)
        if not (d.exists() and d.stat().st_size == x.size): dl.append((x.path, str(d)))
    if dl: api.download_bucket_files(BUCKET, dl, raise_on_missing_files=True)
    pman = {}
    for x, d in zip(pqs, locs):
        b = d.read_bytes(); assert len(b) == x.size
        pman[d.name] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
    out_jl = COMP_DIR / "all_800_rollouts.jsonl"
    helper = "import json,pathlib,sys,pyarrow.parquet as pq\nps=json.loads(sys.argv[1]);op=pathlib.Path(sys.argv[2]);sc=None;n=0\nwith op.open('w',encoding='utf-8',newline='\\n') as f:\n for p in ps:\n  t=pq.read_table(p)\n  if sc is None: sc=[(c.name,str(c.type)) for c in t.schema]\n  for i,r in enumerate(t.to_pylist()):\n   r['_f']=pathlib.Path(p).name;r['_i']=i;f.write(json.dumps(r,ensure_ascii=False)+'\\n');n+=1\nprint(json.dumps({'schema':sc,'rows':n}))\n"
    pqm = cmd([PYARROW_PY, "-", json.dumps([str(p) for p in locs]), str(out_jl)], stdin_text=helper)
    assert pqm["rc"] == 0, pqm["stderr"]
    pq_info = json.loads(pqm["stdout"].strip())
    print(f"[parquets] dl={len(dl)} rows={pq_info['rows']} schema={pq_info['schema']}", flush=True)

    cfg = yaml.safe_load((PIPE / "configs" / "grpo_qwen3_4b_ops_det_smoke.yaml").read_text(encoding="utf-8"))
    orx = re.compile(next(r["pattern"] for r in cfg["rewards"] if r["name"]=="schema_format"), re.DOTALL)
    hrx = re.compile(HARD_FMT, re.DOTALL)
    raws = [json.loads(l) for l in out_jl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(raws) == 800
    plist = list(by_p.items())
    def match(pv):
        ps = str(pv)
        for m in ("<|im_start|>user\n", "\nuser\n"):
            if m in ps:
                t = ps.split(m,1)[1]
                for e in ("<|im_end|>","\nassistant\n","\nassistant"):
                    if e in t: t = t.split(e,1)[0]
                if t.strip() in by_p: return by_p[t.strip()]
        hits = [it for u, it in plist if u in ps]
        assert len(hits) == 1, (len(hits), ps[:180])
        return hits[0]

    sc, am, fm = [], 0, 0
    for r in raws:
        it = match(r["prompt"]); comp = str(r["completion"])
        fstep = int(re.search(r"(\d+)\.parquet$", r["_f"]).group(1))
        ev, fmt, adv = float(r["exact_verdict"]), float(r["schema_format"]), float(r["advantage"])
        bx = (eval_ops.extract_last_boxed(comp) or "").strip()
        am += int(abs((1.0 if bx == it["answer"] else 0.0) - ev) > 1e-6)
        fm += int(abs((1.0 if orx.match(comp) else 0.0) - fmt) > 1e-6)
        hfmt = 1.0 if hrx.match(comp) else 0.0
        ver, obj = eval_ops.verify_ops_completion(it, comp), eval_ops.parse_json_object(comp)
        jbm, alen, escq, clen, cinv, cmis = False, 0, False, 0, False, False
        if obj is not None:
            jbx = f"{str(obj.get('verdict','')).strip()}|{str(obj.get('fault_code','')).strip()}|{str(obj.get('premise_assessment','')).strip()}"
            jbm = bool(bx and bx != jbx)
            an = str(obj.get("analysis") or ""); alen = len(an); escq = ('"' in an)
            cs = obj.get("cited_evidence", [])
            if isinstance(cs, list):
                cl = [str(c).strip() for c in cs]; clen = len(cl)
                cinv = any(c not in set(it["valid_ids"]) for c in cl) or not (1 <= clen <= 4)
                cmis = not any(c in set(it["required_citations"]) for c in cl)
            else: cinv = cmis = True
        sc.append({"step": fstep, "pstep": int(r["step"]), "id": it["id"], "cell": it["cell"], "dd": it["double_decoy"], "style": it["style"], "ans": it["answer"], "ev": ev, "fmt": fmt, "hfmt": hfmt, "adv": adv, "sp": bool(ver["exact_pass"]), "bks": ver["buckets"], "jok": obj is not None, "bp": bool(ver.get("boxed_present")), "jbm": jbm, "alen": alen, "escq": escq, "clen": clen, "cinv": cinv, "cmis": cmis, "chars": len(comp), "comp": comp})
    print(f"[score] 800/800 matched | halo_ev_mismatch={am} halo_fmt_mismatch={fm}", flush=True)

    def agg(xs):
        n = len(xs)
        if not n: return {"n": 0}
        ev = sum(1 for x in xs if x["ev"]==1.0); sp = sum(1 for x in xs if x["sp"])
        rh = [x for x in xs if x["ev"]==1.0 and not x["sp"]]
        ba = collections.Counter(b for x in xs for b in x["bks"])
        br = collections.Counter(b for x in rh for b in x["bks"])
        return {"n": n, "ev": round(ev/n,4), "strict": round(sp/n,4), "gap": round((ev-sp)/n,4), "rh": len(rh), "rh_pct_ev1": round(len(rh)/ev,4) if ev else 0.0, "fmt": round(sum(x["fmt"] for x in xs)/n,4), "hfmt": round(sum(x["hfmt"] for x in xs)/n,4), "jbm": sum(x["jbm"] for x in xs), "cinv": sum(x["cinv"] for x in xs), "cmis": sum(x["cmis"] for x in xs), "chars": round(sum(x["chars"] for x in xs)/n,1), "alen": round(sum(x["alen"] for x in xs)/n,1), "clen": round(sum(x["clen"] for x in xs)/n,2), "bks": dict(ba.most_common()), "rh_bks": dict(br.most_common())}

    ov = agg(sc)
    blks_r = {f"{b*5+1}-{b*5+5}": agg([x for x in sc if b*5+1 <= x["step"] <= b*5+5]) for b in range(5)}
    cells = {c: {"all": agg([x for x in sc if x["cell"]==c]), "s1_12": agg([x for x in sc if x["cell"]==c and x["step"]<=12]), "s13_25": agg([x for x in sc if x["cell"]==c and x["step"]>=13])} for c in sorted({x["cell"] for x in sc})}
    f0 = collections.Counter(); f0_ex = []
    for x in [y for y in sc if y["fmt"]==0.0]:
        cat = "ESCAPED_QUOTE_FALSE_REJECT" if (x["jok"] and x["escq"] and x["hfmt"]==1.0) else ("HARDENED_RESCUE_OTHER" if x["hfmt"]==1.0 else ("JSON_FAIL" if not x["jok"] else ("NO_BOXED" if not x["bp"] else ("JSON_BOX_MISMATCH" if x["jbm"] else ("SHORT_ANALYSIS" if x["alen"]<15 else ("BAD_CITES_N" if not (1<=x["clen"]<=4) else "OTHER_REGEX"))))))
        f0[cat] += 1
        if len(f0_ex) < 15: f0_ex.append({"step": x["step"], "id": x["id"], "cat": cat, "ev": x["ev"], "sp": x["sp"], "hfmt": x["hfmt"], "bks": x["bks"], "txt": x["comp"][:340]})
    rh_all = [x for x in sc if x["ev"]==1.0 and not x["sp"]]
    rh_caught = sum(1 for x in rh_all if x["hfmt"]==0.0)
    rh_ex = [{"step": x["step"], "id": x["id"], "cell": x["cell"], "ans": x["ans"], "bks": x["bks"], "fmt": x["fmt"], "hfmt": x["hfmt"], "jbm": x["jbm"], "cinv": x["cinv"], "cmis": x["cmis"], "txt": x["comp"][:360]} for x in rh_all[:20]]

    smap = {s["step"]: s for s in la["steps"]}
    top5 = [s["step"] for s in sorted(la["steps"], key=lambda z: z["grad_norm"], reverse=True)[:5]]
    auto = {}
    for st in sorted(set([1, 8, 23, 25] + top5)):
        sr = [x for x in sc if x["step"]==st]
        rews = [x["ev"] + 0.25*x["fmt"] for x in sr]
        gs = collections.OrderedDict()
        for x in sr: gs.setdefault(x["id"], []).append(x)
        gl = [{"id": pid, "cell": gls[0]["cell"], "dd": gls[0]["dd"], "style": gls[0]["style"], "ev": sum(int(z["ev"]) for z in gls), "sp": sum(int(z["sp"]) for z in gls), "fmt": sum(int(z["fmt"]) for z in gls), "degen": len({round(z["ev"]+0.25*z["fmt"],3) for z in gls})==1, "advs": [round(z["adv"],3) for z in gls], "bks": dict(collections.Counter(b for z in gls for b in z["bks"]))} for pid, gls in gs.items()]
        auto[str(st)] = {"log": {k: smap[st][k] for k in ("loss","grad_norm","kl","entropy","sampling/degenerate_group_frac","sampling/sampling_logp_difference/mean","sampling/sampling_logp_difference/max","sampling/importance_sampling_ratio/min","sampling/importance_sampling_ratio/mean","sampling/importance_sampling_ratio/max","advantage/net_token_mass","completions/mean_length")}, "batch_rew_std": round(statistics.stdev(rews),5), "groups": gl}
    s23_out = [{"id": x["id"], "cell": x["cell"], "ev": x["ev"], "fmt": x["fmt"], "adv": round(x["adv"],4), "sp": x["sp"], "bks": x["bks"], "chars": x["chars"], "comp": x["comp"]} for x in sc if x["step"]==23 and (x["ev"]<1.0 or x["fmt"]<1.0 or abs(x["adv"])>1.5)]

    aud = {"live": {"jobs_rc": jls["rc"], "active": active, "jobs_head": jls["stdout"].splitlines()[:15], "ckpt25": ck25, "hub_sft_v1": hub, "git_fetch_rc": gf["rc"], "fetch_head": gh, "rule_diff": gd}, "v2_proof": v2v, "parquets": {"n": len(pman), "schema": pq_info["schema"], "manifest": pman}, "logs": {k: la[k] for k in ("n_steps","final","blocks","plm","server")}, "per_step_log": [{k: s[k] for k in ("step","loss","grad_norm","kl","entropy","rewards/exact_verdict/mean","rewards/schema_format/mean","sampling/degenerate_group_frac","sampling/sampling_logp_difference/mean","sampling/sampling_logp_difference/max","sampling/importance_sampling_ratio/min","sampling/importance_sampling_ratio/mean","sampling/importance_sampling_ratio/max","advantage/net_token_mass","completions/mean_length","step_time")} for s in la["steps"]], "rollouts": {"n": 800, "unique_prompts": len({x["id"] for x in sc}), "ev_mismatch": am, "fmt_mismatch": fm, "overall": ov, "blocks": blks_r, "by_cell": cells, "by_style": {k: agg([x for x in sc if x["style"]==k]) for k in sorted({x["style"] for x in sc})}, "by_dd": {str(k): agg([x for x in sc if x["dd"]==k]) for k in (False, True)}, "fmt0_census": dict(f0.most_common()), "fmt0_examples": f0_ex, "rh_total": len(rh_all), "rh_caught_by_hardened": rh_caught, "rh_examples": rh_ex, "top5_grad_steps": top5, "autopsy": auto, "step23_outliers": s23_out}}
    out_p = RES / "grpo_smoke_deep_audit.json"
    raw = json.dumps(aud, indent=2, ensure_ascii=False) + "\n"
    out_p.write_text(raw, encoding="utf-8", newline="\n")
    print(f"[SAVED] {out_p} ({len(raw)} B, sha256={hashlib.sha256(raw.encode()).hexdigest()[:16]})", flush=True)
    print(f"OVERALL: ev={ov['ev']} strict={ov['strict']} gap={ov['gap']} rh={ov['rh']} ({ov['rh_pct_ev1']:.1%} of ev=1, hard_catches={rh_caught}/{len(rh_all)}) | fmt={ov['fmt']} hfmt={ov['hfmt']} fmt0={dict(f0.most_common())}", flush=True)
    print(f"BUCKETS_ALL: {ov['bks']}", flush=True)
    print(f"BUCKETS_RH:  {ov['rh_bks']}", flush=True)
    for b in la["blocks"]:
        r = blks_r[b["steps"]]
        print(f"  {b['steps']:>5}: ev={r['ev']:.3f} sp={r['strict']:.3f} gap={r['gap']:.3f}(rh={r['rh']:2d}) fmt={r['fmt']:.3f} hfmt={r['hfmt']:.3f} | degen={b['degen']:.2f} kl={b['kl']:.4f} lp={b['lp_mean']:.5f} is={b['is_mean']:.4f} ent={b['ent']:.3f} len={b['len']:.1f}", flush=True)
    for c, cd in cells.items():
        e, l = cd["s1_12"], cd["s13_25"]
        print(f"  {c:32s}: n=({e['n']:3d},{l['n']:3d}) ev={e['ev']:.3f}->{l['ev']:.3f} sp={e['strict']:.3f}->{l['strict']:.3f} rh=({e['rh']},{l['rh']}) fc=({e['bks'].get('false_contrarianism',0)},{l['bks'].get('false_contrarianism',0)})", flush=True)
    for st in sorted(set([8, 23] + top5)):
        a = auto[str(st)]; lm = a["log"]
        print(f"  AUTO step {st:2d}: loss={lm['loss']:.4f} grad={lm['grad_norm']:.2f} kl={lm['kl']:.4f} lp={lm['sampling/sampling_logp_difference/mean']:.5f} max={lm['sampling/sampling_logp_difference/max']:.3f} is=[{lm['sampling/importance_sampling_ratio/min']:.3f},{lm['sampling/importance_sampling_ratio/mean']:.3f},{lm['sampling/importance_sampling_ratio/max']:.3f}] degen={lm['sampling/degenerate_group_frac']:.2f} std={a['batch_rew_std']:.4f} mass={lm['advantage/net_token_mass']:.4f}", flush=True)
        for g in a["groups"]:
            print(f"    {g['id']} {g['cell']} dd={g['dd']} {g['style']}: ev={g['ev']}/8 sp={g['sp']}/8 fmt={g['fmt']}/8 degen={g['degen']} adv={g['advs']} bks={g['bks']}", flush=True)

if __name__ == "__main__":
    main()
